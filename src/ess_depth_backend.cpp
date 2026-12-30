#include "composite_sensing/ess_depth_backend.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <utility>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <NvInfer.h>
#include <NvInferPlugin.h>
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
      std::fprintf(stderr, "ess-trt: %s\n", msg);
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
  throw std::runtime_error("ESS tensor dtype is not fp16 or fp32");
}

}  // namespace

struct EssDepthBackend::Impl {
  TrtLogger logger;
  void * plugin{nullptr};
  nvinfer1::IRuntime * runtime{nullptr};
  nvinfer1::ICudaEngine * engine{nullptr};
  nvinfer1::IExecutionContext * context{nullptr};
  cudaStream_t stream{};
  int batch{1};
  int in_h{0};
  int in_w{0};
  int in_c{0};
  nvinfer1::DataType in_type{nvinfer1::DataType::kFLOAT};
  nvinfer1::DataType disp_type{nvinfer1::DataType::kFLOAT};
  nvinfer1::DataType conf_type{nvinfer1::DataType::kFLOAT};
  void * d_left{nullptr};
  void * d_right{nullptr};
  void * d_disp{nullptr};
  void * d_conf{nullptr};
  std::vector<float> host_nchw;
  std::vector<uint16_t> host_half;
  std::vector<float> host_disp;
  std::vector<float> host_conf;
  float conf_threshold{0.35f};
  float max_disparity_px{10000.f};

  ~Impl()
  {
    if (stream) {
      cudaStreamDestroy(stream);
    }
    cudaFree(d_left);
    cudaFree(d_right);
    cudaFree(d_disp);
    cudaFree(d_conf);
    delete context;
    delete engine;
    delete runtime;
    if (plugin) {
      dlclose(plugin);
    }
  }
};

EssDepthBackend::EssDepthBackend(
  const std::string & engine_path, const std::string & plugin_path,
  float conf_threshold, float max_disparity_px)
: impl_(std::make_unique<Impl>())
{
  impl_->conf_threshold = conf_threshold;
  impl_->max_disparity_px = max_disparity_px;
  if (plugin_path.empty() || engine_path.empty()) {
    throw std::runtime_error(
      "ESS requires ess_plugin and ess_engine paths (no silent fallback)");
  }
  impl_->plugin = dlopen(plugin_path.c_str(), RTLD_NOW | RTLD_GLOBAL);
  if (!impl_->plugin) {
    throw std::runtime_error(
      std::string("dlopen ESS plugin failed: ") + dlerror());
  }
  initLibNvInferPlugins(&impl_->logger, "");

  std::ifstream in(engine_path, std::ios::binary);
  if (!in) {
    throw std::runtime_error(
      "ESS engine not found at " + engine_path +
      ". Build it with: trtexec --onnx=<ess.onnx> --saveEngine=" + engine_path +
      " --fp16 --staticPlugins=" + plugin_path);
  }
  std::vector<char> blob((std::istreambuf_iterator<char>(in)), {});
  impl_->runtime = nvinfer1::createInferRuntime(impl_->logger);
  if (!impl_->runtime) {
    throw std::runtime_error("createInferRuntime failed");
  }
  impl_->engine = impl_->runtime->deserializeCudaEngine(blob.data(), blob.size());
  if (!impl_->engine) {
    throw std::runtime_error(
      "deserializeCudaEngine failed (plugin/TRT version must match the engine)");
  }
  impl_->context = impl_->engine->createExecutionContext();
  if (!impl_->context) {
    throw std::runtime_error("createExecutionContext failed");
  }

  const nvinfer1::Dims in_dims = impl_->engine->getTensorShape("input_left");
  const nvinfer1::Dims right_dims = impl_->engine->getTensorShape("input_right");
  const nvinfer1::Dims disp_dims = impl_->engine->getTensorShape("output_left");
  const nvinfer1::Dims conf_dims = impl_->engine->getTensorShape("output_conf");
  if (in_dims.nbDims != 4 || right_dims.nbDims != 4 || disp_dims.nbDims < 2) {
    throw std::runtime_error("unexpected ESS tensor rank");
  }
  if (in_dims.d[0] < 1 || in_dims.d[0] != right_dims.d[0]) {
    throw std::runtime_error("ESS engine batch is missing or left/right disagree");
  }
  impl_->batch = in_dims.d[0];
  batch_ = impl_->batch;
  impl_->in_c = in_dims.d[1];
  impl_->in_h = in_dims.d[2];
  impl_->in_w = in_dims.d[3];
  if (impl_->in_c != 3 || impl_->in_h < 1 || impl_->in_w < 1) {
    throw std::runtime_error("ESS input is not 1x3xHxW");
  }
  const int disp_n = disp_dims.d[disp_dims.nbDims - 2] * disp_dims.d[disp_dims.nbDims - 1];
  if (disp_n != impl_->in_h * impl_->in_w) {
    throw std::runtime_error("ESS disparity size does not match input HxW");
  }
  (void)conf_dims;

  impl_->in_type = impl_->engine->getTensorDataType("input_left");
  impl_->disp_type = impl_->engine->getTensorDataType("output_left");
  impl_->conf_type = impl_->engine->getTensorDataType("output_conf");
  const int pixels = impl_->in_h * impl_->in_w;
  const int slots = impl_->batch * 3 * pixels;
  const size_t in_bytes = static_cast<size_t>(slots) * elem_size(impl_->in_type);
  const size_t disp_bytes =
    static_cast<size_t>(impl_->batch * pixels) * elem_size(impl_->disp_type);
  const size_t conf_bytes =
    static_cast<size_t>(impl_->batch * pixels) * elem_size(impl_->conf_type);
  cuda_check(cudaMalloc(&impl_->d_left, in_bytes), "cudaMalloc left");
  cuda_check(cudaMalloc(&impl_->d_right, in_bytes), "cudaMalloc right");
  cuda_check(cudaMalloc(&impl_->d_disp, disp_bytes), "cudaMalloc disp");
  cuda_check(cudaMalloc(&impl_->d_conf, conf_bytes), "cudaMalloc conf");
  cuda_check(cudaStreamCreate(&impl_->stream), "cudaStreamCreate");
  impl_->host_nchw.resize(static_cast<size_t>(slots));
  impl_->host_half.resize(static_cast<size_t>(slots));
  impl_->host_disp.resize(static_cast<size_t>(impl_->batch * pixels));
  impl_->host_conf.resize(static_cast<size_t>(impl_->batch * pixels));
  if (!impl_->context->setTensorAddress("input_left", impl_->d_left) ||
    !impl_->context->setTensorAddress("input_right", impl_->d_right) ||
    !impl_->context->setTensorAddress("output_left", impl_->d_disp) ||
    !impl_->context->setTensorAddress("output_conf", impl_->d_conf))
  {
    throw std::runtime_error("setTensorAddress failed");
  }
  std::fprintf(
    stderr,
    "ESS engine %dx%d batch=%d dtype_in=%d (short batches repeat the last real pair)\n",
    impl_->in_w, impl_->in_h, impl_->batch, static_cast<int>(impl_->in_type));
}

EssDepthBackend::~EssDepthBackend() = default;

void EssDepthBackend::infer(
  const std::vector<StereoDepthPair> & pairs, std::vector<StereoDepthResult> & out)
{
  out.clear();
  out.reserve(pairs.size());
  if (pairs.empty()) {
    return;
  }
  const int B = impl_->batch;
  const int pixels = impl_->in_h * impl_->in_w;
  const size_t plane_bytes = static_cast<size_t>(pixels) * sizeof(float);

  auto pack = [&](const StereoDepthPair & pair, float * slot) {
    if (!pair.left || !pair.right || pair.width < 1 || pair.height < 1) {
      throw std::runtime_error("ESS pair has no pixels");
    }
    const int stride = pair.stride > 0 ? pair.stride : pair.width;
    cv::Mat gray(
      pair.height, pair.width, CV_8UC1, const_cast<uint8_t *>(pair.left), stride);
    // Caller passes left or right by swapping the pointer before the call.
    cv::Mat plane(impl_->in_h, impl_->in_w, CV_32F, slot);
    cv::Mat resized;
    cv::resize(gray, resized, cv::Size(impl_->in_w, impl_->in_h), 0, 0, cv::INTER_LINEAR);
    // (gray/255 - 0.5) / 0.5, replicated to 3 NCHW planes. IR is mono8.
    resized.convertTo(plane, CV_32F, 2.0 / 255.0, -1.0);
    std::memcpy(slot + pixels, slot, plane_bytes);
    std::memcpy(slot + 2 * pixels, slot, plane_bytes);
  };

  for (size_t base = 0; base < pairs.size(); base += static_cast<size_t>(B)) {
    const int n = std::min(B, static_cast<int>(pairs.size() - base));
    const auto t0 = std::chrono::steady_clock::now();
    auto fill = [&](bool right, float * host) {
      for (int s = 0; s < B; ++s) {
        const int src = std::min(s, n - 1);
        StereoDepthPair pair = pairs[base + static_cast<size_t>(src)];
        if (right) {
          pair.left = pair.right;
        }
        pack(pair, host + static_cast<size_t>(s) * 3 * pixels);
      }
    };
    fill(false, impl_->host_nchw.data());
    auto upload = [&](float * host, void * device) {
      const size_t nfloat = static_cast<size_t>(B) * 3 * pixels;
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
            device, host, nfloat * sizeof(float),
            cudaMemcpyHostToDevice, impl_->stream),
          "H2D float");
      }
    };
    upload(impl_->host_nchw.data(), impl_->d_left);
    cuda_check(cudaStreamSynchronize(impl_->stream), "sync left");
    fill(true, impl_->host_nchw.data());
    upload(impl_->host_nchw.data(), impl_->d_right);
    cuda_check(cudaStreamSynchronize(impl_->stream), "sync right");
    if (!impl_->context->enqueueV3(impl_->stream)) {
      throw std::runtime_error("ESS enqueueV3 failed");
    }

    const int out_n = B * pixels;
    auto download = [&](void * device, nvinfer1::DataType type, std::vector<float> & host) {
      if (type == nvinfer1::DataType::kHALF) {
        cuda_check(
          cudaMemcpyAsync(
            impl_->host_half.data(), device,
            static_cast<size_t>(out_n) * sizeof(uint16_t),
            cudaMemcpyDeviceToHost, impl_->stream),
          "D2H half");
        cuda_check(cudaStreamSynchronize(impl_->stream), "sync");
        for (int i = 0; i < out_n; ++i) {
          host[static_cast<size_t>(i)] =
            __half2float(__ushort_as_half(impl_->host_half[static_cast<size_t>(i)]));
        }
      } else {
        cuda_check(
          cudaMemcpyAsync(
            host.data(), device, static_cast<size_t>(out_n) * sizeof(float),
            cudaMemcpyDeviceToHost, impl_->stream),
          "D2H float");
        cuda_check(cudaStreamSynchronize(impl_->stream), "sync");
      }
    };
    download(impl_->d_disp, impl_->disp_type, impl_->host_disp);
    download(impl_->d_conf, impl_->conf_type, impl_->host_conf);

    const double ms = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - t0).count();
    for (int s = 0; s < n; ++s) {
      const StereoDepthPair & pair = pairs[base + static_cast<size_t>(s)];
      const float sx = static_cast<float>(impl_->in_w) / static_cast<float>(pair.width);
      const float sy = static_cast<float>(impl_->in_h) / static_cast<float>(pair.height);
      StereoDepthResult result;
      result.camera_id = pair.camera_id;
      result.timestamp_ns = pair.timestamp_ns;
      result.ros_stamp_ns = pair.ros_stamp_ns;
      result.frame_id = pair.frame_id;
      result.width = impl_->in_w;
      result.height = impl_->in_h;
      result.fx = pair.fx * sx;
      result.fy = pair.fy * sy;
      result.cx = pair.cx * sx;
      result.cy = pair.cy * sy;
      result.depth_m.resize(static_cast<size_t>(pixels));
      const float * disp_s = impl_->host_disp.data() + static_cast<size_t>(s) * pixels;
      const float * conf_s = impl_->host_conf.data() + static_cast<size_t>(s) * pixels;
      for (int i = 0; i < pixels; ++i) {
        float disp = disp_s[i];
        if (!std::isfinite(conf_s[i]) || conf_s[i] < impl_->conf_threshold) {
          disp = 0.f;
        }
        result.depth_m[static_cast<size_t>(i)] = disparity_to_depth_m(
          disp, result.fx, pair.baseline_m, impl_->max_disparity_px);
      }
      result.infer_ms = ms / n;
      out.push_back(std::move(result));
    }
  }
}

}  // namespace composite_sensing
