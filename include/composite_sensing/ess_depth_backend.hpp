#pragma once

#include <memory>
#include <string>

#include "composite_sensing/stereo_depth_backend.hpp"

namespace composite_sensing {

/**
 * NVIDIA ESS 4.1 via a standalone TensorRT engine + ess_plugins.so.
 * No Isaac ROS. Spatial size is 960x576. The engine batch is fixed
 * (3 for ess_b3). Fewer real pairs repeat the last pair to fill the batch;
 * those copies are not returned.
 */
class EssDepthBackend : public StereoDepthBackend
{
public:
  EssDepthBackend(
    const std::string & engine_path, const std::string & plugin_path,
    float conf_threshold, float max_disparity_px);
  ~EssDepthBackend() override;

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
