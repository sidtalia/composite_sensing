#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "composite_sensing/ess_depth_backend.hpp"
#include "composite_sensing/ffs_depth_backend.hpp"

// Inference-only. Does not run cuVSLAM or cameras.
int main(int argc, char ** argv)
{
  if (argc < 3) {
    std::cerr << "usage: ess_bench <engine> <plugin|ffs> [iters]\n";
    return 2;
  }
  const int iters = argc > 3 ? std::atoi(argv[3]) : 20;
  const bool ffs = std::string(argv[2]) == "ffs";
  std::unique_ptr<composite_sensing::StereoDepthBackend> backend =
    ffs ? std::unique_ptr<composite_sensing::StereoDepthBackend>(
      new composite_sensing::FfsDepthBackend(argv[1], 192.f))
    : std::unique_ptr<composite_sensing::StereoDepthBackend>(
      new composite_sensing::EssDepthBackend(argv[1], argv[2], 0.35f, 10000.f));
  std::vector<uint8_t> left(640 * 360, 40);
  std::vector<uint8_t> right(640 * 360, 50);
  for (int batch : {1, 2, 3}) {
    double sum = 0;
    int counted = 0;
    for (int i = 0; i < iters; ++i) {
      std::vector<composite_sensing::StereoDepthPair> pairs(static_cast<size_t>(batch));
      for (int b = 0; b < batch; ++b) {
        auto & p = pairs[static_cast<size_t>(b)];
        p.camera_id = "cam" + std::to_string(b);
        p.timestamp_ns = 1000 + b;
        p.ros_stamp_ns = 2000 + b;
        p.frame_id = static_cast<uint64_t>(i);
        p.left = left.data();
        p.right = right.data();
        p.width = 640;
        p.height = 360;
        p.stride = 640;
        p.fx = 300.f;
        p.fy = 300.f;
        p.cx = 320.f;
        p.cy = 180.f;
        p.baseline_m = 0.05f;
      }
      std::vector<composite_sensing::StereoDepthResult> out;
      backend->infer(pairs, out);
      if (static_cast<int>(out.size()) != batch) {
        std::cerr << "batch size mismatch\n";
        return 1;
      }
      for (int b = 0; b < batch; ++b) {
        if (out[static_cast<size_t>(b)].ros_stamp_ns != 2000 + b ||
          out[static_cast<size_t>(b)].camera_id != pairs[static_cast<size_t>(b)].camera_id)
        {
          std::cerr << "result identity mismatch\n";
          return 1;
        }
        if (i == 0) {
          continue;
        }
        sum += out[static_cast<size_t>(b)].infer_ms;
        ++counted;
      }
    }
    const double per = sum / counted;
    const double wall = per * batch;
    std::cout << "measured pairs=" << batch
              << " mean_pair_ms=" << per
              << " batch_wall_ms=" << wall
              << " each_cam_hz_if_all_due=" << (1000.0 / wall)
              << " (inference+preprocess only, cuVSLAM not running)\n";
  }
  return 0;
}
