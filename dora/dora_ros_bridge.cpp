// Temporary: every dora message this node gets, as the ROS topic it stands for, for the nodes that still read ROS.
// Connect any output of the composite_sensing nodes to any input id; the message names its topic. A message without
// one goes to /dora/<input id>. Images and clouds are converted only while somebody subscribes.
#include <map>
#include <memory>
#include <string>

#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <rclcpp/generic_publisher.hpp>
#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_broadcaster.h>

#include "composite_sensing/dora_io.hpp"

using namespace composite_sensing;

class Bridge : public rclcpp::Node
{
public:
  Bridge()
  : Node("dora_ros_bridge"), tf_(*this), static_tf_(*this)
  {
    in_ = DoraIo::get().on("*", [this](const dm::Message & m) {on_message(m);});
  }

private:
  void on_message(const dm::Message & m)
  {
    const auto & b = m.body;
    const std::string topic = b.has("topic") ? b["topic"].str() : "/dora/" + m.type;
    if (m.type == "ros") {
      auto & pub = pubs_[topic];
      if (!pub) {
        rclcpp::QoS qos(10);
        if (b["latched"].boolean()) {
          qos = rclcpp::QoS(1).transient_local();
        }
        pub = create_generic_publisher(topic, b["ros_type"].str(), qos);
      }
      std::static_pointer_cast<rclcpp::GenericPublisher>(pub)->publish(dora_cdr(b));
    } else if (m.type == "odometry") {
      forward<nav_msgs::msg::Odometry>(m, topic);
    } else if (m.type == "imu") {
      forward<sensor_msgs::msg::Imu>(m, topic);
    } else if (m.type == "gps_fix") {
      forward<sensor_msgs::msg::NavSatFix>(m, topic);
    } else if (m.type == "lidar_scan") {
      forward<sensor_msgs::msg::PointCloud2>(m, topic);
    } else if (m.type == "f64_array") {
      forward<std_msgs::msg::Float64MultiArray>(m, topic);
    } else if (m.type == "diagnostics") {
      forward<diagnostic_msgs::msg::DiagnosticArray>(m, topic);
    } else if (m.type == "u8") {
      forward<std_msgs::msg::UInt8>(m, topic);
    } else if (m.type == "path") {
      nav_msgs::msg::Path p;
      dora_decode(m, p);
      publisher<nav_msgs::msg::Path>(topic, m.body.has("latched") && m.body["latched"].boolean())->publish(p);
    } else if (m.type == "camera_frame") {
      if (b.has("valid") && !b["valid"].boolean()) {
        return;  // a blank image: ROS has no flag to say so
      }
      auto image = publisher<sensor_msgs::msg::Image>(topic);
      auto info = publisher<sensor_msgs::msg::CameraInfo>(b["info_topic"].str());
      if (image->get_subscription_count() + info->get_subscription_count() > 0) {
        sensor_msgs::msg::Image im;
        sensor_msgs::msg::CameraInfo ci;
        dora_decode_frame(m, im, ci);
        image->publish(im);
        info->publish(ci);
      }
    } else if (m.type == "tf") {
      tf_.sendTransform(dora_decode_tf(m));
    } else if (m.type == "static_tf") {
      static_tf_.sendTransform(dora_decode_tf(m));
    } else if (m.type == "transform") {  // mesh_pf's map <- odom
      geometry_msgs::msg::TransformStamped tf;
      tf.header.frame_id = b["parent"].str();
      tf.child_frame_id = b["child"].str();
      std::array<double, 7> p{};
      read_f64s(b, "pose", p.data(), 7);
      pose7(p, tf.transform.translation, tf.transform.rotation);
      static_tf_.sendTransform(tf);
    } else if (m.type == "pose_with_covariance") {  // mesh_pf
      geometry_msgs::msg::PoseWithCovarianceStamped p;
      dora_head(b, p.header);
      std::array<double, 7> v{};
      read_f64s(b, "pose", v.data(), 7);
      pose7(v, p.pose.pose.position, p.pose.pose.orientation);
      read_f64s(b, "covariance", p.pose.covariance.data(), 36);
      publisher<geometry_msgs::msg::PoseWithCovarianceStamped>(topic)->publish(p);
    } else {
      throw dm::Error("no ROS form for " + m.type);
    }
  }

  template<class M>
  std::shared_ptr<rclcpp::Publisher<M>> publisher(const std::string & topic, bool latched = false)
  {
    auto & pub = pubs_[topic];
    if (!pub) {
      pub = create_publisher<M>(topic, latched ? rclcpp::QoS(1).transient_local() : rclcpp::QoS(10));
    }
    return std::static_pointer_cast<rclcpp::Publisher<M>>(pub);
  }

  template<class M>
  void forward(const dm::Message & m, const std::string & topic)
  {
    const auto pub = publisher<M>(topic);
    if (pub->get_subscription_count() > 0) {
      M msg;
      dora_decode(m, msg);
      pub->publish(msg);
    }
  }

  tf2_ros::TransformBroadcaster tf_;
  tf2_ros::StaticTransformBroadcaster static_tf_;
  std::map<std::string, std::shared_ptr<rclcpp::PublisherBase>> pubs_;  // a topic has one type
  std::shared_ptr<void> in_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  {
    auto node = std::make_shared<Bridge>();
    rclcpp::spin(node);
  }
  rclcpp::shutdown();
  return 0;
}
