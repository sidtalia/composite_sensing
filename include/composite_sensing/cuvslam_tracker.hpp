#pragma once

#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

#include <librealsense2/rs.hpp>

#include "cuvslam/cuvslam2.h"
#include "composite_sensing/frame_conventions.hpp"

namespace composite_sensing {

/** Column-major rs2 rotation + translation → cuvslam Pose (rig_from_camera). */
inline cuvslam::Pose rs_extrinsics_to_pose(const rs2_extrinsics & ex)
{
  // Librealsense rotation is column-major; convert to row-major for quat helper.
  std::array<double, 9> R = {
    ex.rotation[0], ex.rotation[3], ex.rotation[6],
    ex.rotation[1], ex.rotation[4], ex.rotation[7],
    ex.rotation[2], ex.rotation[5], ex.rotation[8]};
  std::array<double, 4> q{};
  rotation_matrix_to_quat_xyzw(R, q);

  cuvslam::Pose pose;
  pose.rotation = {
    static_cast<float>(q[0]), static_cast<float>(q[1]),
    static_cast<float>(q[2]), static_cast<float>(q[3])};
  pose.translation = {ex.translation[0], ex.translation[1], ex.translation[2]};
  return pose;
}

inline void fill_mono_image(
  cuvslam::Image & image,
  const void * pixels,
  int width,
  int height,
  int64_t timestamp_ns,
  uint32_t camera_index)
{
  image.pixels = pixels;
  image.width = width;
  image.height = height;
  image.pitch = width;  // contiguous Y8
  image.encoding = cuvslam::ImageData::Encoding::MONO;
  image.data_type = cuvslam::ImageData::DataType::UINT8;
  image.is_gpu_mem = false;
  image.timestamp_ns = timestamp_ns;
  image.camera_index = camera_index;
}

}  // namespace composite_sensing
