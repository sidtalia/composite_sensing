#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>

#include "composite_sensing/ess_depth_backend.hpp"
#include "composite_sensing/ffs_depth_backend.hpp"
#include "composite_sensing/health.hpp"
#include "composite_sensing/stereo_pair_shm.hpp"

namespace composite_sensing {
namespace {

rclcpp::QoS sensor_qos()
{
  return rclcpp::SensorDataQoS().keep_last(5);
}

class EssDepthNode : public rclcpp::Node
{
public:
  explicit EssDepthNode(const rclcpp::NodeOptions & options = rclcpp::NodeOptions())
  : Node("ess_depth", options)
  {
    const auto names = declare_parameter<std::vector<std::string>>(
      "camera_names", std::vector<std::string>{});
    const auto which = declare_parameter<std::string>("depth_backend", "ess");
    const auto engine = declare_parameter<std::string>("engine_path", "");
    const auto plugin = declare_parameter<std::string>("plugin_path", "");
    const float conf = static_cast<float>(declare_parameter<double>("conf_threshold", 0.35));
    const float max_disp = static_cast<float>(
      declare_parameter<double>("max_disparity_px", which == "ffs" ? 192.0 : 10000.0));
    if (names.empty()) {
      throw std::runtime_error("ess_depth: camera_names is empty");
    }
    if (which == "ffs") {
      backend_ = std::make_unique<FfsDepthBackend>(engine, max_disp);
    } else if (which == "ess") {
      backend_ = std::make_unique<EssDepthBackend>(engine, plugin, conf, max_disp);
    } else {
      throw std::runtime_error("ess_depth: depth_backend must be ess or ffs");
    }
    cams_ = std::vector<Cam>(names.size());
    for (size_t i = 0; i < names.size(); ++i) {
      const std::string & name = names[i];
      Cam & cam = cams_[i];
      cam.name = name;
      cam.image_pub = create_publisher<sensor_msgs::msg::Image>(
        "/" + name + "/nn_depth/image_rect_raw", sensor_qos());
      cam.info_pub = create_publisher<sensor_msgs::msg::CameraInfo>(
        "/" + name + "/nn_depth/camera_info", sensor_qos());
    }
    RCLCPP_INFO(
      get_logger(),
      "nn_depth (%s): %zu cameras, engine batch=%d. "
      "native depth stays on /<cam>/depth. nn depth on /<cam>/nn_depth.",
      which.c_str(),
      cams_.size(), backend_->max_batch());
    health_ = std::make_unique<HealthPublisher>(*this, "nn_depth", [this] {return health();});
    running_ = true;
    thread_ = std::thread([this] { loop(); });
  }

  ~EssDepthNode() override
  {
    running_ = false;
    if (thread_.joinable()) {
      thread_.join();
    }
  }

private:
  struct Cam {
    std::string name;
    StereoPairShm shm;
    bool shm_open{false};
    uint64_t last_seq{0};
    RateGate gate;
    std::atomic<int64_t> last_out_ns{0};  // steady clock
    uint64_t published{0};
    double sum_infer_ms{0};
    double sum_age_ms{0};
    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr image_pub;
    rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr info_pub;
  };

  static int64_t steady_ns()
  {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
  }

  std::string health()
  {
    std::string missing;
    for (const Cam & cam : cams_) {
      if (steady_ns() - cam.last_out_ns > 1000000000LL) {
        missing += " " + cam.name;
      }
    }
    if (missing.empty()) {
      return "";
    }
    std::lock_guard<std::mutex> lk(error_mu_);
    return "no depth for 1 s:" + missing + (error_.empty() ? "" : ", last error: " + error_);
  }

  void loop()
  {
    auto stats_t0 = std::chrono::steady_clock::now();
    while (running_ && rclcpp::ok()) {
      std::vector<StereoDepthPair> batch;
      std::vector<size_t> batch_index;
      held_.clear();
      held_.reserve(cams_.size());
      for (size_t i = 0; i < cams_.size(); ++i) {
        Cam & cam = cams_[i];
        if (!cam.shm_open) {
          cam.shm_open = cam.shm.open_existing(stereo_shm_name(cam.name));
          if (!cam.shm_open) {
            continue;
          }
        }
        StereoPairShm::Copy copy;
        if (!cam.shm.read_latest(cam.last_seq, copy)) {
          continue;
        }
        const double hz = copy.nn_depth_hz > 0.f ? copy.nn_depth_hz : 30.f;
        const int64_t period = static_cast<int64_t>(1e9 / hz);
        cam.last_seq = copy.seq;
        if (!cam.gate.due(copy.ros_stamp_ns, period)) {
          continue;
        }

        StereoDepthPair pair;
        pair.camera_id = cam.name;
        pair.timestamp_ns = copy.timestamp_ns;
        pair.ros_stamp_ns = copy.ros_stamp_ns;
        pair.frame_id = copy.frame_id;
        pair.width = copy.width;
        pair.height = copy.height;
        pair.stride = copy.width;
        pair.fx = copy.fx;
        pair.fy = copy.fy;
        pair.cx = copy.cx;
        pair.cy = copy.cy;
        pair.baseline_m = copy.baseline_m;
        held_.push_back(std::move(copy));
        pair.left = held_.back().left.data();
        pair.right = held_.back().right.data();
        batch.push_back(pair);
        batch_index.push_back(i);
      }

      if (batch.empty()) {
        held_.clear();
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
      } else {
        try {
          std::vector<StereoDepthResult> results;
          backend_->infer(batch, results);
          const int64_t now_ns = this->get_clock()->now().nanoseconds();
          for (size_t k = 0; k < results.size() && k < batch_index.size(); ++k) {
            publish(cams_[batch_index[k]], results[k], now_ns);
          }
        } catch (const std::exception & e) {
          RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 2000, "nn_depth infer: %s", e.what());
          std::lock_guard<std::mutex> lk(error_mu_);
          error_ = e.what();
        }
        held_.clear();
      }

      const auto now = std::chrono::steady_clock::now();
      if (now - stats_t0 >= std::chrono::seconds(2)) {
        const double dt = std::chrono::duration<double>(now - stats_t0).count();
        for (Cam & cam : cams_) {
          const double n = static_cast<double>(cam.published);
          RCLCPP_INFO(
            get_logger(),
            "nn_depth measured cam=%s out=%.2f Hz infer_mean=%.1f ms age_mean=%.1f ms",
            cam.name.c_str(), n / dt,
            n > 0 ? cam.sum_infer_ms / n : 0.0,
            n > 0 ? cam.sum_age_ms / n : 0.0);
          cam.published = 0;
          cam.sum_infer_ms = 0;
          cam.sum_age_ms = 0;
        }
        stats_t0 = now;
      }
    }
  }

  void publish(Cam & cam, const StereoDepthResult & result, int64_t now_ns)
  {
    sensor_msgs::msg::Image img;
    img.header.stamp = rclcpp::Time(result.ros_stamp_ns, RCL_ROS_TIME);
    img.header.frame_id = cam.name + "_depth_optical_frame";
    img.height = static_cast<uint32_t>(result.height);
    img.width = static_cast<uint32_t>(result.width);
    img.encoding = "32FC1";
    img.is_bigendian = 0;
    img.step = static_cast<uint32_t>(result.width * static_cast<int>(sizeof(float)));
    img.data.resize(result.depth_m.size() * sizeof(float));
    std::memcpy(img.data.data(), result.depth_m.data(), img.data.size());

    sensor_msgs::msg::CameraInfo info;
    info.header = img.header;
    info.width = img.width;
    info.height = img.height;
    info.distortion_model = "plumb_bob";
    info.d = {0, 0, 0, 0, 0};
    info.k = {result.fx, 0, result.cx, 0, result.fy, result.cy, 0, 0, 1};
    info.r = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    info.p = {result.fx, 0, result.cx, 0, 0, result.fy, result.cy, 0, 0, 0, 1, 0};
    cam.image_pub->publish(img);
    cam.info_pub->publish(info);
    cam.published += 1;
    cam.last_out_ns = steady_ns();
    cam.sum_infer_ms += result.infer_ms;
    cam.sum_age_ms += static_cast<double>(now_ns - result.ros_stamp_ns) * 1e-6;
  }

  std::unique_ptr<StereoDepthBackend> backend_;
  std::vector<Cam> cams_;
  std::vector<StereoPairShm::Copy> held_;
  std::atomic<bool> running_{false};
  std::thread thread_;
  std::mutex error_mu_;
  std::string error_;
  std::unique_ptr<HealthPublisher> health_;
};

}  // namespace
}  // namespace composite_sensing

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<composite_sensing::EssDepthNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
