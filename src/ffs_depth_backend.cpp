#include "composite_sensing/ffs_depth_backend.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <NvInfer.h>
#include <opencv2/imgproc.hpp>

#include "composite_sensing/disparity_to_depth.hpp"

namespace composite_sensing {
namespace {

class TrtLogger : public nvinfer1::ILogger
{
public:
  void log(Severity severity, const char * msg) noexcept override
  {
    if (severity <= Severity::kWARNING) {
      std::fprintf(stderr, "ffs-trt: %s\n", msg);
    }
  }
};

void cuda_check(cudaError_t e, const char * what)
{
  if (e != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
  }
}

int elem_size(nvinfer1::DataType t)
{
  if (t == nvinfer1::DataType::kHALF) {
    return 2;
  }
  if (t == nvinfer1::DataType::kFLOAT) {
    return 4;
  }
  throw std::runtime_error("FFS tensor dtype is not fp16 or fp32");
}

constexpr float kMean[3] = {0.485f, 0.456f, 0.406f};
constexpr float kInvStd[3] = {1.f / 0.229f, 1.f / 0.224f, 1.f / 0.225f};

}  // namespace

struct FfsDepthBackend::Impl {
  TrtLogger logger;
  nvinfer1::IRuntime * runtime{nullptr};
  nvinfer1::ICudaEngine * engine{nullptr};
  nvinfer1::IExecutionContext * context{nullptr};
  cudaStream_t stream{};
  bool dynamic_batch{false};
  int batch{1};
  int in_h{0};
  int in_w{0};
  nvinfer1::DataType in_type{nvinfer1::DataType::kFLOAT};
  nvinfer1::DataType disp_type{nvinfer1::DataType::kFLOAT};
  void * d_left{nullptr};
  void * d_right{nullptr};
  void * d_disp{nullptr};
  std::vector<float> host_left;
  std::vector<float> host_right;
  std::vector<uint16_t> host_half;
  std::vector<float> host_disp;
  float max_disparity_px{192.f};

  ~Impl()
  {
    if (stream) {
      cudaStreamDestroy(stream);
    }
    cudaFree(d_left);
    cudaFree(d_right);
    cudaFree(d_disp);
    delete context;
    delete engine;
    delete runtime;
  }
};

FfsDepthBackend::FfsDepthBackend(const std::string & engine_path, float max_disparity_px)
: impl_(std::make_unique<Impl>())
{
  impl_->max_disparity_px = max_disparity_px;
  if (engine_path.empty()) {
    throw std::runtime_error("FFS requires an engine path (no silent fallback)");
  }
  std::ifstream in(engine_path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("FFS engine not found at " + engine_path);
  }
  std::vector<char> blob((std::istreambuf_iterator<char>(in)), {});
  impl_->runtime = nvinfer1::createInferRuntime(impl_->logger);
  if (!impl_->runtime) {
    throw std::runtime_error("createInferRuntime failed");
  }
  impl_->engine = impl_->runtime->deserializeCudaEngine(blob.data(), blob.size());
  if (!impl_->engine) {
    throw std::runtime_error("deserializeCudaEngine failed");
  }
  impl_->context = impl_->engine->createExecutionContext();
  if (!impl_->context) {
    throw std::runtime_error("createExecutionContext failed");
  }

  const nvinfer1::Dims in_dims = impl_->engine->getTensorShape("left_image");
  const nvinfer1::Dims right_dims = impl_->engine->getTensorShape("right_image");
  if (in_dims.nbDims != 4 || right_dims.nbDims != 4) {
    throw std::runtime_error("FFS input is not NCHW");
  }
  if (in_dims.d[1] != 3 && in_dims.d[1] != -1) {
    throw std::runtime_error("FFS input channels are not 3");
  }
  const nvinfer1::Dims opt = impl_->engine->getProfileShape(
    "left_image", 0, nvinfer1::OptProfileSelector::kOPT);
  const nvinfer1::Dims maxd = impl_->engine->getProfileShape(
    "left_image", 0, nvinfer1::OptProfileSelector::kMAX);
  impl_->dynamic_batch = in_dims.d[0] < 0;
  impl_->batch = impl_->dynamic_batch ? maxd.d[0] : in_dims.d[0];
  impl_->in_h = in_dims.d[2] > 0 ? in_dims.d[2] : opt.d[2];
  impl_->in_w = in_dims.d[3] > 0 ? in_dims.d[3] : opt.d[3];
  if (impl_->batch < 1 || impl_->in_h < 1 || impl_->in_w < 1) {
    throw std::runtime_error("FFS engine profile has no usable batch or HxW");
  }
  if (impl_->in_h % 32 != 0 || impl_->in_w % 32 != 0) {
    throw std::runtime_error("FFS HxW must be multiples of 32");
  }
  batch_ = impl_->batch;

  impl_->in_type = impl_->engine->getTensorDataType("left_image");
  impl_->disp_type = impl_->engine->getTensorDataType("disparity");
  const int pixels = impl_->in_h * impl_->in_w;
  const int slots = impl_->batch * 3 * pixels;
  const size_t in_bytes = static_cast<size_t>(slots) * elem_size(impl_->in_type);
  const size_t disp_bytes =
    static_cast<size_t>(impl_->batch * pixels) * elem_size(impl_->disp_type);
  cuda_check(cudaMalloc(&impl_->d_left, in_bytes), "cudaMalloc left");
  cuda_check(cudaMalloc(&impl_->d_right, in_bytes), "cudaMalloc right");
  cuda_check(cudaMalloc(&impl_->d_disp, disp_bytes), "cudaMalloc disp");
  cuda_check(cudaStreamCreate(&impl_->stream), "cudaStreamCreate");
  impl_->host_left.resize(static_cast<size_t>(slots));
  impl_->host_right.resize(static_cast<size_t>(slots));
  impl_->host_half.resize(static_cast<size_t>(slots));
  impl_->host_disp.resize(static_cast<size_t>(impl_->batch * pixels));
  if (!impl_->context->setTensorAddress("left_image", impl_->d_left) ||
    !impl_->context->setTensorAddress("right_image", impl_->d_right) ||
    !impl_->context->setTensorAddress("disparity", impl_->d_disp))
  {
    throw std::runtime_error("setTensorAddress failed");
  }
  std::fprintf(
    stderr,
    "FFS engine %dx%d batch=%d (short groups repeat the last real pair; copies are not returned)\n",
    impl_->in_w, impl_->in_h, impl_->batch);
}

FfsDepthBackend::~FfsDepthBackend() = default;

void FfsDepthBackend::infer(
  const std::vector<StereoDepthPair> & pairs, std::vector<StereoDepthResult> & out)
{
  out.clear();
  out.reserve(pairs.size());
  if (pairs.empty()) {
    return;
  }
  const int B = impl_->batch;
  const int model_h = impl_->in_h;
  const int model_w = impl_->in_w;
  const int pixels = model_h * model_w;

  auto pack = [&](const StereoDepthPair & pair, float * slot, int & keep_h, float & sx, float & sy) {
    if (!pair.left || pair.width < 1 || pair.height < 1) {
      throw std::runtime_error("FFS pair has no pixels");
    }
    const int stride = pair.stride > 0 ? pair.stride : pair.width;
    cv::Mat gray(pair.height, pair.width, CV_8UC1, const_cast<uint8_t *>(pair.left), stride);
    cv::Mat canvas;
    // Pad only the few rows needed to reach a multiple of 32. A taller model is a resize.
    if (pair.width == model_w && pair.height <= model_h && model_h - pair.height < 32) {
      cv::copyMakeBorder(
        gray, canvas, 0, model_h - pair.height, 0, 0, cv::BORDER_REPLICATE);
      keep_h = pair.height;
      sx = 1.f;
      sy = 1.f;
    } else {
      cv::resize(gray, canvas, cv::Size(model_w, model_h), 0, 0, cv::INTER_LINEAR);
      keep_h = model_h;
      sx = static_cast<float>(model_w) / static_cast<float>(pair.width);
      sy = static_cast<float>(model_h) / static_cast<float>(pair.height);
    }
    // ImageNet norm. IR is mono; each RGB channel gets its own mean/std.
    for (int c = 0; c < 3; ++c) {
      float * dst = slot + static_cast<size_t>(c) * pixels;
      for (int i = 0; i < pixels; ++i) {
        const float x = static_cast<float>(canvas.data[i]) / 255.f;
        dst[i] = (x - kMean[c]) * kInvStd[c];
      }
    }
  };

  for (size_t base = 0; base < pairs.size(); base += static_cast<size_t>(B)) {
    const int n = std::min(B, static_cast<int>(pairs.size() - base));
    // Myelin on this TRT faults unless the runtime batch is the opt batch.
    // Short groups repeat the last real pair. Those copies are not returned.
    const int slots = B;
    if (impl_->dynamic_batch) {
      nvinfer1::Dims4 shape{slots, 3, model_h, model_w};
      if (!impl_->context->setInputShape("left_image", shape) ||
        !impl_->context->setInputShape("right_image", shape))
      {
        throw std::runtime_error("FFS setInputShape failed");
      }
    }
    const nvinfer1::Dims od = impl_->context->getTensorShape("disparity");
    int64_t disp_count = 1;
    for (int i = 0; i < od.nbDims; ++i) {
      if (od.d[i] < 0) {
        throw std::runtime_error("FFS disparity shape is still dynamic");
      }
      disp_count *= od.d[i];
    }
    if (disp_count != static_cast<int64_t>(slots) * pixels) {
      throw std::runtime_error("FFS disparity size does not match the batch");
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int> keep_h(static_cast<size_t>(n));
    std::vector<float> sx(static_cast<size_t>(n)), sy(static_cast<size_t>(n));
    auto fill = [&](bool right, float * host) {
      for (int s = 0; s < slots; ++s) {
        const int src = std::min(s, n - 1);
        StereoDepthPair pair = pairs[base + static_cast<size_t>(src)];
        if (right) {
          pair.left = pair.right;
        }
        int kh = 0;
        float ssx = 1.f;
        float ssy = 1.f;
        pack(pair, host + static_cast<size_t>(s) * 3 * pixels, kh, ssx, ssy);
        if (!right && s < n) {
          keep_h[static_cast<size_t>(s)] = kh;
          sx[static_cast<size_t>(s)] = ssx;
          sy[static_cast<size_t>(s)] = ssy;
        }
      }
    };
    fill(false, impl_->host_left.data());
    fill(true, impl_->host_right.data());

    auto upload = [&](float * host, void * device) {
      const size_t nfloat = static_cast<size_t>(slots) * 3 * pixels;
      if (impl_->in_type == nvinfer1::DataType::kHALF) {
        for (size_t i = 0; i < nfloat; ++i) {
          impl_->host_half[i] = __half_as_ushort(__float2half(host[i]));
        }
        cuda_check(
          cudaMemcpyAsync(
            device, impl_->host_half.data(), nfloat * sizeof(uint16_t),
            cudaMemcpyHostToDevice, impl_->stream),
          "H2D half");
      } else {
        cuda_check(
          cudaMemcpyAsync(
            device, host, nfloat * sizeof(float), cudaMemcpyHostToDevice, impl_->stream),
          "H2D float");
      }
    };
    upload(impl_->host_left.data(), impl_->d_left);
    if (impl_->in_type == nvinfer1::DataType::kHALF) {
      cuda_check(cudaStreamSynchronize(impl_->stream), "sync left");
    }
    upload(impl_->host_right.data(), impl_->d_right);
    cuda_check(cudaStreamSynchronize(impl_->stream), "sync inputs");
    if (!impl_->context->enqueueV3(impl_->stream)) {
      throw std::runtime_error("FFS enqueueV3 failed");
    }

    const int out_n = slots * pixels;
    if (impl_->disp_type == nvinfer1::DataType::kHALF) {
      cuda_check(
        cudaMemcpyAsync(
          impl_->host_half.data(), impl_->d_disp,
          static_cast<size_t>(out_n) * sizeof(uint16_t),
          cudaMemcpyDeviceToHost, impl_->stream),
        "D2H half");
      cuda_check(cudaStreamSynchronize(impl_->stream), "sync");
      for (int i = 0; i < out_n; ++i) {
        impl_->host_disp[static_cast<size_t>(i)] =
          __half2float(__ushort_as_half(impl_->host_half[static_cast<size_t>(i)]));
      }
    } else {
      cuda_check(
        cudaMemcpyAsync(
          impl_->host_disp.data(), impl_->d_disp,
          static_cast<size_t>(out_n) * sizeof(float),
          cudaMemcpyDeviceToHost, impl_->stream),
        "D2H float");
      cuda_check(cudaStreamSynchronize(impl_->stream), "sync");
    }

    const double ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - t0).count();
    for (int s = 0; s < n; ++s) {
      const StereoDepthPair & pair = pairs[base + static_cast<size_t>(s)];
      const int kh = keep_h[static_cast<size_t>(s)];
      const int out_w = (sx[static_cast<size_t>(s)] == 1.f) ? pair.width : model_w;
      StereoDepthResult result;
      result.camera_id = pair.camera_id;
      result.timestamp_ns = pair.timestamp_ns;
      result.ros_stamp_ns = pair.ros_stamp_ns;
      result.frame_id = pair.frame_id;
      result.width = out_w;
      result.height = kh;
      result.fx = pair.fx * sx[static_cast<size_t>(s)];
      result.fy = pair.fy * sy[static_cast<size_t>(s)];
      result.cx = pair.cx * sx[static_cast<size_t>(s)];
      result.cy = pair.cy * sy[static_cast<size_t>(s)];
      result.depth_m.resize(static_cast<size_t>(out_w) * kh);
      const float * disp_s = impl_->host_disp.data() + static_cast<size_t>(s) * pixels;
      for (int y = 0; y < kh; ++y) {
        for (int x = 0; x < out_w; ++x) {
          const float disp = disp_s[y * model_w + x];
          result.depth_m[static_cast<size_t>(y * out_w + x)] = disparity_to_depth_m(
            disp, result.fx, pair.baseline_m, impl_->max_disparity_px);
        }
      }
      result.infer_ms = ms / n;
      out.push_back(std::move(result));
    }
  }
}

}  // namespace composite_sensing
