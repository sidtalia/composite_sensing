#pragma once

#include <memory>
#include <string>

#include "composite_sensing/stereo_depth_backend.hpp"

namespace composite_sensing {

/**
 * Fast-FoundationStereo (TAO bp2 ONNX, no custom plugins).
 * Disparity is in the model pixel grid. IR is mono8, replicated to RGB,
 * then ImageNet-normalized. A fixed engine batch repeats the last real
 * pair; a dynamic batch enqueues the real count. Copies are not returned.
 */
class FfsDepthBackend : public StereoDepthBackend
{
public:
  FfsDepthBackend(const std::string & engine_path, float max_disparity_px);
  ~FfsDepthBackend() override;

  int max_batch() const override { return batch_; }
  void infer(
    const std::vector<StereoDepthPair> & pairs,
    std::vector<StereoDepthResult> & out) override;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  int batch_{1};
};

}  // namespace composite_sensing
