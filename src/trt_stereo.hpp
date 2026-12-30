#pragma once
// TensorRT and disparity steps shared by the ESS and FFS stereo backends.

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <NvInfer.h>

namespace composite_sensing
{

class TrtLogger : public nvinfer1::ILogger
{
public:
  void log(Severity severity, const char * msg) noexcept override
  {
    if (severity <= Severity::kWARNING) {
      std::fprintf(stderr, "stereo-trt: %s\n", msg);
    }
  }
};

inline void cuda_check(cudaError_t e, const char * what)
{
  if (e != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
  }
}

inline size_t elem_size(nvinfer1::DataType t)
{
  if (t == nvinfer1::DataType::kHALF) {
    return 2;
  }
  if (t == nvinfer1::DataType::kFLOAT) {
    return 4;
  }
  throw std::runtime_error("stereo engine tensor dtype is not fp16 or fp32");
}

struct TrtEngine
{
  TrtLogger logger;
  nvinfer1::IRuntime * runtime{nullptr};
  nvinfer1::ICudaEngine * engine{nullptr};
  nvinfer1::IExecutionContext * context{nullptr};

  void load(const std::string & path)
  {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
      throw std::runtime_error("stereo engine not found: " + path);
    }
    const std::vector<char> blob((std::istreambuf_iterator<char>(in)), {});
    runtime = nvinfer1::createInferRuntime(logger);
    engine = runtime ? runtime->deserializeCudaEngine(blob.data(), blob.size()) : nullptr;
    context = engine ? engine->createExecutionContext() : nullptr;
    if (!context) {
      throw std::runtime_error(path + ": cannot load (built for another TensorRT or plugin version?)");
    }
  }
  ~TrtEngine()
  {
    delete context;
    delete engine;
    delete runtime;
  }
};

/** Copies n floats to the device as type; done on return. half is scratch, at least n long. */
inline void to_device(
  const float * host, void * device, size_t n, nvinfer1::DataType type, std::vector<uint16_t> & half,
  cudaStream_t stream)
{
  const void * src = host;
  if (type == nvinfer1::DataType::kHALF) {
    for (size_t i = 0; i < n; ++i) {
      half[i] = __half_as_ushort(__float2half(host[i]));
    }
    src = half.data();
  }
  cuda_check(
    cudaMemcpyAsync(device, src, n * elem_size(type), cudaMemcpyHostToDevice, stream), "to device");
  cuda_check(cudaStreamSynchronize(stream), "to device");
}

inline void to_host(
  const void * device, float * host, size_t n, nvinfer1::DataType type, std::vector<uint16_t> & half,
  cudaStream_t stream)
{
  const bool is_half = type == nvinfer1::DataType::kHALF;
  void * dst = is_half ? static_cast<void *>(half.data()) : host;
  cuda_check(
    cudaMemcpyAsync(dst, device, n * elem_size(type), cudaMemcpyDeviceToHost, stream), "to host");
  cuda_check(cudaStreamSynchronize(stream), "to host");
  for (size_t i = 0; is_half && i < n; ++i) {
    host[i] = __half2float(__ushort_as_half(half[i]));
  }
}

}  // namespace composite_sensing
