#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Vector3.h>
#include <tf2/exceptions.h>
#include <tf2/time.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

namespace {

bool color_uv(
  float x, float y, float z,
  float fx, float fy, float cx, float cy,
  int width, int height, int & u, int & v)
{
  if (!(z > 0.f) || !(fx > 0.f) || !(fy > 0.f)) {
    return false;
  }
  u = static_cast<int>(std::lround(static_cast<double>(fx) * x / z + cx));
  v = static_cast<int>(std::lround(static_cast<double>(fy) * y / z + cy));
  return u >= 0 && v >= 0 && u < width && v < height;
}

bool self_check()
{
  int u = 0;
  int v = 0;
  if (!color_uv(0.f, 0.f, 1.f, 100.f, 100.f, 50.f, 40.f, 100, 80, u, v) || u != 50 || v != 40) {
    return false;
  }
  if (color_uv(0.f, 0.f, -1.f, 100.f, 100.f, 50.f, 40.f, 100, 80, u, v)) {
    return false;
  }
  if (color_uv(1.f, 0.f, 1.f, 100.f, 100.f, 50.f, 40.f, 100, 80, u, v)) {
    return false;
  }
  return true;
}

class DepthCloudNode : public rclcpp::Node
{
public:
  explicit DepthCloudNode(const rclcpp::NodeOptions & options = rclcpp::NodeOptions())
  : Node("depth_cloud", options)
  {
    depth_topic_ = declare_parameter<std::string>("depth_topic", "/camera/depth/image_rect_raw");
    info_topic_ = declare_parameter<std::string>("info_topic", "/camera/depth/camera_info");
    cloud_topic_ = declare_parameter<std::string>("cloud_topic", "/camera/depth/points");
    color_topic_ = declare_parameter<std::string>("color_topic", "");
    color_info_topic_ = declare_parameter<std::string>("color_info_topic", "");
    cloud_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(cloud_topic_, rclcpp::SensorDataQoS());
    info_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(
      info_topic_, rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr msg) { info_ = *msg; have_info_ = true; });
    depth_sub_ = create_subscription<sensor_msgs::msg::Image>(
      depth_topic_, rclcpp::SensorDataQoS(),
      [this](sensor_msgs::msg::Image::ConstSharedPtr msg) { on_depth(msg); });
    if (!color_topic_.empty() && !color_info_topic_.empty()) {
      tf_buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
      tf_listener_ = std::make_unique<tf2_ros::TransformListener>(*tf_buffer_);
      const auto color_qos = rclcpp::QoS(rclcpp::KeepLast(5)).reliable();
      color_info_sub_ = create_subscription<sensor_msgs::msg::CameraInfo>(
        color_info_topic_, color_qos,
        [this](sensor_msgs::msg::CameraInfo::ConstSharedPtr msg) {
          std::lock_guard<std::mutex> lock(color_mu_);
          color_info_ = msg;
        });
      color_sub_ = create_subscription<sensor_msgs::msg::Image>(
        color_topic_, color_qos,
        [this](sensor_msgs::msg::Image::ConstSharedPtr msg) {
          std::lock_guard<std::mutex> lock(color_mu_);
          color_ = msg;
        });
    }
  }

private:
  void on_depth(const sensor_msgs::msg::Image::ConstSharedPtr & msg)
  {
    if (!have_info_ || info_.width != msg->width || info_.height != msg->height) {
      return;
    }
    const float fx = static_cast<float>(info_.k[0]);
    const float fy = static_cast<float>(info_.k[4]);
    const float cx = static_cast<float>(info_.k[2]);
    const float cy = static_cast<float>(info_.k[5]);
    if (!(fx > 0.f) || !(fy > 0.f)) {
      return;
    }
    const bool z16 = msg->encoding == "16UC1";
    const bool f32 = msg->encoding == "32FC1";
    if (!z16 && !f32) {
      RCLCPP_WARN_THROTTLE(
        get_logger(), *get_clock(), 2000, "unsupported depth encoding %s", msg->encoding.c_str());
      return;
    }

    sensor_msgs::msg::Image::ConstSharedPtr color;
    sensor_msgs::msg::CameraInfo::ConstSharedPtr color_info;
    {
      std::lock_guard<std::mutex> lock(color_mu_);
      color = color_;
      color_info = color_info_;
    }
    bool use_color = color && color_info &&
      color->width == color_info->width && color->height == color_info->height &&
      (color->encoding == "rgb8" || color->encoding == "bgr8");
    tf2::Matrix3x3 R(1, 0, 0, 0, 1, 0, 0, 0, 1);
    tf2::Vector3 t(0, 0, 0);
    if (use_color && color->header.frame_id != msg->header.frame_id) {
      try {
        const auto tf = tf_buffer_->lookupTransform(
          color->header.frame_id, msg->header.frame_id, tf2::TimePointZero);
        tf2::Quaternion q(
          tf.transform.rotation.x, tf.transform.rotation.y,
          tf.transform.rotation.z, tf.transform.rotation.w);
        R = tf2::Matrix3x3(q);
        t = tf2::Vector3(
          tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z);
      } catch (const tf2::TransformException & ex) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "color TF: %s", ex.what());
        use_color = false;
      }
    }

    std::vector<float> xyz;
    std::vector<uint8_t> rgb;
    xyz.reserve(static_cast<size_t>(msg->width) * msg->height);
    const float cfx = use_color ? static_cast<float>(color_info->k[0]) : 0.f;
    const float cfy = use_color ? static_cast<float>(color_info->k[4]) : 0.f;
    const float ccx = use_color ? static_cast<float>(color_info->k[2]) : 0.f;
    const float ccy = use_color ? static_cast<float>(color_info->k[5]) : 0.f;
    const bool bgr = use_color && color->encoding == "bgr8";
    for (uint32_t v = 0; v < msg->height; ++v) {
      const uint8_t * row = msg->data.data() + static_cast<size_t>(v) * msg->step;
      for (uint32_t u = 0; u < msg->width; ++u) {
        float z = 0.f;
        if (z16) {
          uint16_t raw = 0;
          std::memcpy(&raw, row + static_cast<size_t>(u) * 2, 2);
          if (raw == 0) {
            continue;
          }
          z = static_cast<float>(raw) * 0.001f;
        } else {
          std::memcpy(&z, row + static_cast<size_t>(u) * 4, 4);
          if (!std::isfinite(z) || !(z > 0.f)) {
            continue;
          }
        }
        const float x = (static_cast<float>(u) - cx) * z / fx;
        const float y = (static_cast<float>(v) - cy) * z / fy;
        xyz.push_back(x);
        xyz.push_back(y);
        xyz.push_back(z);
        uint8_t r = 0;
        uint8_t g = 0;
        uint8_t b = 0;
        if (use_color) {
          const tf2::Vector3 pc = R * tf2::Vector3(x, y, z) + t;
          int cu = 0;
          int cv = 0;
          if (color_uv(
              static_cast<float>(pc.x()), static_cast<float>(pc.y()), static_cast<float>(pc.z()),
              cfx, cfy, ccx, ccy,
              static_cast<int>(color->width), static_cast<int>(color->height), cu, cv))
          {
            const uint8_t * px = color->data.data() +
              static_cast<size_t>(cv) * color->step + static_cast<size_t>(cu) * 3;
            r = bgr ? px[2] : px[0];
            g = px[1];
            b = bgr ? px[0] : px[2];
          }
        }
        rgb.push_back(r);
        rgb.push_back(g);
        rgb.push_back(b);
      }
    }
    sensor_msgs::msg::PointCloud2 cloud;
    cloud.header = msg->header;
    sensor_msgs::PointCloud2Modifier mod(cloud);
    if (color_topic_.empty()) {
      mod.setPointCloud2FieldsByString(1, "xyz");
    } else {
      mod.setPointCloud2FieldsByString(2, "xyz", "rgb");
    }
    const size_t n = xyz.size() / 3;
    mod.resize(n);
    sensor_msgs::PointCloud2Iterator<float> ix(cloud, "x");
    sensor_msgs::PointCloud2Iterator<float> iy(cloud, "y");
    sensor_msgs::PointCloud2Iterator<float> iz(cloud, "z");
    for (size_t i = 0; i < n; ++i, ++ix, ++iy, ++iz) {
      *ix = xyz[i * 3];
      *iy = xyz[i * 3 + 1];
      *iz = xyz[i * 3 + 2];
    }
    if (!color_topic_.empty()) {
      sensor_msgs::PointCloud2Iterator<uint8_t> ir(cloud, "r");
      sensor_msgs::PointCloud2Iterator<uint8_t> ig(cloud, "g");
      sensor_msgs::PointCloud2Iterator<uint8_t> ib(cloud, "b");
      for (size_t i = 0; i < n; ++i, ++ir, ++ig, ++ib) {
        *ir = rgb[i * 3];
        *ig = rgb[i * 3 + 1];
        *ib = rgb[i * 3 + 2];
      }
    }
    cloud_pub_->publish(cloud);
  }

  std::string depth_topic_;
  std::string info_topic_;
  std::string cloud_topic_;
  std::string color_topic_;
  std::string color_info_topic_;
  sensor_msgs::msg::CameraInfo info_;
  bool have_info_{false};
  std::mutex color_mu_;
  sensor_msgs::msg::Image::ConstSharedPtr color_;
  sensor_msgs::msg::CameraInfo::ConstSharedPtr color_info_;
  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_pub_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr info_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr depth_sub_;
  rclcpp::Subscription<sensor_msgs::msg::CameraInfo>::SharedPtr color_info_sub_;
  rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr color_sub_;
};

}  // namespace

int main(int argc, char ** argv)
{
  if (argc > 1 && std::string(argv[1]) == "--selfcheck") {
    return self_check() ? 0 : 1;
  }
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<DepthCloudNode>());
  rclcpp::shutdown();
  return 0;
}
