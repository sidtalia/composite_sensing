#pragma once
// A node's outputs and inputs. When dora started the process they are dora messages, otherwise ROS topics.
// dora message formats: dora/README.md. A message carries its ROS topic for dora_ros_bridge.

#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <geometry_msgs/msg/transform_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_broadcaster.h>

#ifdef HAVE_DORA
#include "composite_sensing/dora_io.hpp"
#endif

namespace composite_sensing
{

/**
 * Connects to dora on the first call. Every main() calls it before anything that can fail or take long: dora starts no
 * node before all have connected, and a node that ends before that stops them all.
 */
inline bool started_by_dora()
{
  static const bool yes = [] {
      const bool dora = std::getenv("DORA_NODE_CONFIG") != nullptr;
#ifndef HAVE_DORA
      if (dora) {
        throw std::runtime_error("started by dora, but built without it: see 'dora' in the composite_sensing README");
      }
#else
      if (dora) {
        DoraIo::get();
      }
#endif
      return dora;
    }();
  return yes;
}

/** One output: rclcpp's publish() on a dora output or a ROS topic. */
template<class M>
class Out
{
public:
  using Ptr = std::shared_ptr<Out<M>>;

  Out(rclcpp::Node & node, std::string id, const std::string & topic, const rclcpp::QoS & qos)
  : id_(std::move(id)), topic_(node.get_node_topics_interface()->resolve_topic_name(topic)),
    latched_(qos.durability() == rclcpp::DurabilityPolicy::TransientLocal)
  {
    if (!started_by_dora()) {
      pub_ = node.create_publisher<M>(topic, qos);
    }
  }

  void publish(const M & msg)
  {
    if (pub_) {
      pub_->publish(msg);
      return;
    }
#ifdef HAVE_DORA
    DoraIo::get().send(id_, dora_encode(msg, topic_, latched_));
#endif
  }

  const char * get_topic_name() const {return topic_.c_str();}

private:
  std::string id_, topic_;
  bool latched_;
  typename rclcpp::Publisher<M>::SharedPtr pub_;
};

template<class M>
typename Out<M>::Ptr make_out(
  rclcpp::Node & node, const std::string & id, const std::string & topic, const rclcpp::QoS & qos)
{
  return std::make_shared<Out<M>>(node, id, topic, qos);
}

/** An image with its camera_info: two ROS topics, one dora camera_frame. */
class FrameOut
{
public:
  using Ptr = std::shared_ptr<FrameOut>;

  FrameOut(
    rclcpp::Node & node, std::string id, std::string camera, const std::string & image_topic,
    const std::string & info_topic, const rclcpp::QoS & qos)
  : id_(std::move(id)), camera_(std::move(camera)), image_topic_(image_topic), info_topic_(info_topic)
  {
    if (!started_by_dora()) {
      image_pub_ = node.create_publisher<sensor_msgs::msg::Image>(image_topic, qos);
      info_pub_ = node.create_publisher<sensor_msgs::msg::CameraInfo>(info_topic, qos);
    }
  }

  void publish(const sensor_msgs::msg::Image & image, const sensor_msgs::msg::CameraInfo & info)
  {
    if (image_pub_) {
      image_pub_->publish(image);
      info_pub_->publish(info);
      return;
    }
#ifdef HAVE_DORA
    DoraIo::get().send(id_, dora_encode_frame(image, info, camera_, image_topic_, info_topic_));
#endif
  }

  /** dora only: a black image marked "valid": false. YOLOE needs one image of every camera to run at all. */
  void publish_blank(const std_msgs::msg::Header & header, int width, int height)
  {
#ifdef HAVE_DORA
    if (started_by_dora()) {
      sensor_msgs::msg::Image im;
      im.header = header;
      im.width = static_cast<uint32_t>(width);
      im.height = static_cast<uint32_t>(height);
      im.encoding = "rgb8";
      im.step = im.width * 3;
      im.data.assign(static_cast<size_t>(im.step) * im.height, 0);
      DoraIo::get().send(
        id_, dora_encode_frame(im, sensor_msgs::msg::CameraInfo(), camera_, image_topic_, info_topic_, false));
    }
#else
    (void)header, (void)width, (void)height;
#endif
  }

private:
  std::string id_, camera_, image_topic_, info_topic_;
  rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr image_pub_;
  rclcpp::Publisher<sensor_msgs::msg::CameraInfo>::SharedPtr info_pub_;
};

/** Transforms: /tf or /tf_static, or the dora outputs "tf" and "static_tf". */
class TfOut
{
public:
  TfOut(rclcpp::Node & node, bool is_static)
  : static_(is_static)
  {
    if (started_by_dora()) {
      return;
    }
    if (static_) {
      static_pub_ = std::make_unique<tf2_ros::StaticTransformBroadcaster>(node);
    } else {
      pub_ = std::make_unique<tf2_ros::TransformBroadcaster>(node);
    }
  }

  void sendTransform(const std::vector<geometry_msgs::msg::TransformStamped> & tfs)
  {
    if (static_pub_) {
      static_pub_->sendTransform(tfs);
    } else if (pub_) {
      pub_->sendTransform(tfs);
    } else {
#ifdef HAVE_DORA
      DoraIo::get().send(static_ ? "static_tf" : "tf", dora_encode_tf(tfs, static_));
#endif
    }
  }
  void sendTransform(const geometry_msgs::msg::TransformStamped & tf)
  {
    sendTransform(std::vector<geometry_msgs::msg::TransformStamped>{tf});
  }

private:
  bool static_;
  std::unique_ptr<tf2_ros::StaticTransformBroadcaster> static_pub_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> pub_;
};

/**
 * One input: the dora input `id` or a ROS topic. Keep the result: the callback runs while it lives. ROS calls it on the
 * node's executor, dora on one input thread, so the callback must lock what it shares.
 */
template<class M>
std::shared_ptr<void> make_in(
  rclcpp::Node & node, [[maybe_unused]] const std::string & id, const std::string & topic, const rclcpp::QoS & qos,
  std::function<void(std::shared_ptr<M>)> callback)
{
  if (!started_by_dora()) {
    return node.create_subscription<M>(topic, qos, callback);
  }
#ifdef HAVE_DORA
  return DoraIo::get().on(
    id, [callback](const hound_mapping::dora_msg::Message & m) {
      auto msg = std::make_shared<M>();
      dora_decode(m, *msg);
      callback(msg);
    });
#else
  return nullptr;
#endif
}

}  // namespace composite_sensing
