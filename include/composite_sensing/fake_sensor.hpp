#pragma once
// Stand-ins for the lidar and camera drivers (lidar_backend / camera_backend: fake). They read dora inputs, so a
// recording, a translated ROS bag or a simulator can drive the real nodes. fcu/fake_fcu.hpp does it for the flight
// controller. The sender keeps the time: stamps must look live, i.e. near now (dora/play.py does this).

#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "composite_sensing/camera_device.hpp"
#include "composite_sensing/dora_io.hpp"
#include "composite_sensing/lidar_device.hpp"

namespace composite_sensing
{

/** Both IR images of one shot and the calibration, for recording. The other direction is FakeCamera. */
inline dm::ArrPtr dora_encode_stereo(const StereoFrame & s, const StereoCalibration & c)
{
  const auto image = [&s](const uint8_t * px) {
      if (s.stride != s.width) {
        throw dm::Error("stereo_frame: images must have no row padding");
      }
      return dm::arr_nd(px, static_cast<size_t>(s.width) * s.height, {s.height, s.width}, "|u1");
    };
  const auto lens = [](const CameraIntrinsics & k) {
      const std::array<double, 9> v{k.fx, k.fy, k.cx, k.cy, k.coeffs[0], k.coeffs[1], k.coeffs[2], k.coeffs[3], k.coeffs[4]};
      return arr_f64s(v);
    };
  std::array<double, 12> T{};
  std::copy(c.right_rotation_colmajor.begin(), c.right_rotation_colmajor.end(), T.begin());
  std::copy(c.right_translation.begin(), c.right_translation.end(), T.begin() + 9);
  return dm::encode(
    "stereo_frame", {{"stamp_ns", dm::arr_i64(s.timestamp_ns)}, {"left", image(s.left_pixels)},
      {"right", image(s.right_pixels)}, {"left_lens", lens(c.left)}, {"right_lens", lens(c.right)},
      {"left_to_right", arr_f64s(T)}});
}

/** Inputs "raw_lidar" (lidar_scan, as the output lidar_raw) and "raw_imu" (imu). Give the node deskew.wire_latency_ms 0. */
class FakeLidar : public LidarDevice
{
public:
  void open(const LidarOpenConfig & config) override
  {
    frame_id_ = config.frame_id;
    cloud_in_ = DoraIo::get().on("raw_lidar", [this](const dm::Message & m) {on_cloud(m);});
    imu_in_ = DoraIo::get().on("raw_imu", [this](const dm::Message & m) {on_imu(m);});
  }

  bool wait_cloud(LidarFrame & out, int timeout_ms) override
  {
    std::unique_lock<std::mutex> lk(mu_);
    if (!cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [this] {return !clouds_.empty();})) {
      return false;
    }
    out = std::move(clouds_.front());
    clouds_.pop_front();
    return true;
  }

  void stop() override
  {
    cloud_in_.reset();
    imu_in_.reset();
  }

  void drain_imu(std::vector<LidarImuSample> & out) override
  {
    std::lock_guard<std::mutex> lk(mu_);
    out.swap(imu_);
    imu_.clear();
  }

private:
  void on_cloud(const dm::Message & m)
  {
    sensor_msgs::msg::PointCloud2 msg;
    dora_decode(m, msg);
    LidarFrame f;
    f.timestamp_ns = to_ns(msg.header.stamp);
    f.frame_id = frame_id_;
    f.points.resize(msg.width);
    const float * p = reinterpret_cast<const float *>(msg.data.data());
    for (auto & q : f.points) {
      q.x = p[0];
      q.y = p[1];
      q.z = p[2];
      q.intensity = p[3];
      q.time_offset_s = p[4];
      p += 5;
    }
    std::lock_guard<std::mutex> lk(mu_);
    f.seq = ++seq_;
    if (clouds_.size() == 5) {  // the node is 0.5 s behind; a real driver drops too
      clouds_.pop_front();
    }
    clouds_.push_back(std::move(f));
    cv_.notify_one();
  }

  void on_imu(const dm::Message & m)
  {
    sensor_msgs::msg::Imu i;
    dora_decode(m, i);
    LidarImuSample s;
    s.timestamp_ns = to_ns(i.header.stamp);
    s.gx = static_cast<float>(i.angular_velocity.x);
    s.gy = static_cast<float>(i.angular_velocity.y);
    s.gz = static_cast<float>(i.angular_velocity.z);
    s.ax = static_cast<float>(i.linear_acceleration.x);
    s.ay = static_cast<float>(i.linear_acceleration.y);
    s.az = static_cast<float>(i.linear_acceleration.z);
    std::lock_guard<std::mutex> lk(mu_);
    imu_.push_back(s);
  }

  std::string frame_id_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<LidarFrame> clouds_;
  std::vector<LidarImuSample> imu_;
  uint32_t seq_{0};
  std::shared_ptr<void> cloud_in_, imu_in_;
};

/**
 * Inputs "raw_ir" (stereo_frame), "raw_color" and "raw_depth" (camera_frame), "raw_static_tf" (the camera's own
 * transforms), as the camera node sends them. open() waits for one of each stream it needs: they carry the calibration.
 */
class FakeCamera : public CameraDevice
{
public:
  void open(const CameraOpenConfig & config) override
  {
    const bool ir = config.infra_fps > 0;
    in_.push_back(
      DoraIo::get().on(
        "raw_ir", [this](const dm::Message & m) {
          expect(m, "stereo_frame");
          std::lock_guard<std::mutex> lk(mu_);
          read_calibration(m.body);
          have_ir_ = true;
          ir_.push_back(m);
          if (ir_.size() > 4) {
            ir_.pop_front();
          }
          cv_.notify_all();
        }));
    const auto image = [this](const char * id, Image & slot) {
        in_.push_back(
          DoraIo::get().on(
            id, [this, &slot](const dm::Message & m) {
              sensor_msgs::msg::Image im;
              sensor_msgs::msg::CameraInfo info;
              dora_decode_frame(m, im, info);
              std::lock_guard<std::mutex> lk(mu_);
              slot.next.push_back(std::move(im));
              if (slot.next.size() > slot.keep) {
                slot.next.pop_front();
              }
              slot.info = info;
              slot.seen = true;
              cv_.notify_all();
            }));
      };
    image("raw_color", color_);
    image("raw_depth", depth_);
    in_.push_back(
      DoraIo::get().on(
        "raw_static_tf", [this](const dm::Message & m) {
          std::lock_guard<std::mutex> lk(mu_);
          tfs_ = dora_decode_tf(m);
          cv_.notify_all();
        }));
    caps_ = {ir, config.enable_color, config.enable_depth, config.enable_depth && config.align_depth};
    std::unique_lock<std::mutex> lk(mu_);
    const auto ready = [&] {
        return (!ir || have_ir_) && (!config.enable_color || color_.seen) && (!config.enable_depth || depth_.seen) &&
               !tfs_.empty();
      };
    if (!cv_.wait_for(lk, std::chrono::seconds(60), ready)) {
      throw std::runtime_error(
              std::string("fake camera: in 60 s no") + (ir && !have_ir_ ? " raw_ir" : "") +
              (config.enable_color && !color_.seen ? " raw_color" : "") +
              (config.enable_depth && !depth_.seen ? " raw_depth" : "") + (tfs_.empty() ? " raw_static_tf" : ""));
    }
  }

  StreamCaps caps() const override {return caps_;}
  StereoCalibration stereo_calibration() const override {return cal_;}
  sensor_msgs::msg::CameraInfo color_camera_info() const {return color_.info;}
  sensor_msgs::msg::CameraInfo depth_camera_info() const {return depth_.info;}
  std::vector<geometry_msgs::msg::TransformStamped> static_camera_tfs() const {return tfs_;}

  bool wait_stereo(StereoFrame & out, int timeout_ms) override
  {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait_for(  // without infrared the caller's loop runs at the pace of the color images
      lk, std::chrono::milliseconds(timeout_ms), [this] {
        return !ir_.empty() || (!caps_.stereo && !color_.next.empty());
      });
    if (ir_.empty()) {
      return false;
    }
    shown_ir_ = std::move(ir_.front());  // keeps the pixels alive until the next call
    ir_.pop_front();
    const auto & b = shown_ir_.body;
    const dm::Nd l = b["left"].nd(), r = b["right"].nd();
    if (l.shape.size() != 2 || r.shape != l.shape || l.dtype != "|u1") {
      throw dm::Error("stereo_frame: left and right must be u8 images of one size");
    }
    out = {l.data, r.data, static_cast<int>(l.shape[1]), static_cast<int>(l.shape[0]), static_cast<int>(l.shape[1]),
      b["stamp_ns"].i64(), 0};
    return true;
  }

  bool poll_color(ColorFrame & out) override
  {
    if (!take(color_)) {
      return false;
    }
    out = {color_.shown.data.data(), static_cast<int>(color_.shown.width), static_cast<int>(color_.shown.height),
      static_cast<int>(color_.shown.step), to_ns(color_.shown.header.stamp)};
    return true;
  }

  bool poll_depth(DepthFrame & out) override
  {
    if (!take(depth_)) {
      return false;
    }
    if (depth_.shown.encoding != "16UC1") {
      throw dm::Error("raw_depth must have the encoding 16UC1");
    }
    out = {depth_.shown.data.data(), static_cast<int>(depth_.shown.width), static_cast<int>(depth_.shown.height),
      static_cast<int>(depth_.shown.step), to_ns(depth_.shown.header.stamp)};
    return true;
  }

  void stop() override {in_.clear();}

private:
  struct Image
  {
    size_t keep;
    std::deque<sensor_msgs::msg::Image> next;
    sensor_msgs::msg::Image shown;
    sensor_msgs::msg::CameraInfo info;
    bool seen{false};
  };

  bool take(Image & s)
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (s.next.empty()) {
      return false;
    }
    s.shown = std::move(s.next.front());
    s.next.pop_front();
    return true;
  }

  void read_calibration(const dm::View & b)
  {
    if (have_ir_) {
      return;  // the node reads it once
    }
    const dm::Nd im = b["left"].nd();
    const auto lens = [&](const char * key, CameraIntrinsics & k) {
        std::array<double, 9> v{};
        read_f64s(b, key, v.data(), 9);
        k.height = static_cast<int>(im.shape.at(0));
        k.width = static_cast<int>(im.shape.at(1));
        k.fx = static_cast<float>(v[0]);
        k.fy = static_cast<float>(v[1]);
        k.cx = static_cast<float>(v[2]);
        k.cy = static_cast<float>(v[3]);
        for (size_t i = 0; i < 5; ++i) {
          k.coeffs[i] = static_cast<float>(v[4 + i]);
        }
      };
    lens("left_lens", cal_.left);
    lens("right_lens", cal_.right);
    std::array<double, 12> T{};
    read_f64s(b, "left_to_right", T.data(), 12);
    for (size_t i = 0; i < 9; ++i) {
      cal_.right_rotation_colmajor[i] = static_cast<float>(T[i]);
    }
    for (size_t i = 0; i < 3; ++i) {
      cal_.right_translation[i] = static_cast<float>(T[9 + i]);
    }
  }

  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<dm::Message> ir_;
  dm::Message shown_ir_;
  bool have_ir_{false};
  Image color_{4}, depth_{1};  // the node counts the color frames and asks for the newest depth
  StereoCalibration cal_;
  StreamCaps caps_;
  std::vector<geometry_msgs::msg::TransformStamped> tfs_;
  std::vector<std::shared_ptr<void>> in_;
};

}  // namespace composite_sensing
