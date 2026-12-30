#pragma once

#include <chrono>
#include <cmath>
#include <memory>
#include <string>

#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/nav_sat_fix.hpp>

#include "composite_sensing/health.hpp"
#include "composite_sensing/lio_slam.hpp"

namespace composite_sensing
{

/** GPS into LioSlam; its map status out as a DiagnosticArray at 1 Hz and its health. slam must outlive this.
 *  The GPS topic is the EKF's position by default. With EKF GPS fusion off that topic is silent: give the
 *  receiver's own /hound_fcu_control/gps/fix instead. */
class LioSlamRos
{
public:
  LioSlamRos(rclcpp::Node & node, LioSlam & slam)
  : health_(node, "lidar_slam", [&slam] {return slam.status().error;})
  {
    gps_sub_ = node.create_subscription<sensor_msgs::msg::NavSatFix>(
      node.declare_parameter<std::string>("fast_lio.gps_topic", "/hound_fcu_control/gps/fused"),
      rclcpp::QoS(50),
      [&slam](sensor_msgs::msg::NavSatFix::ConstSharedPtr m) {
        // The FCU node repeats its last fix at 50 Hz with that fix's stamp, so a dead GPS shows up as
        // an old stamp. The covariance is in m^2, 0 = not known.
        slam.push_gps(
          {rclcpp::Time(m->header.stamp).nanoseconds(), m->latitude, m->longitude, m->altitude,
            m->position_covariance[0] > 0.0 ? std::sqrt(m->position_covariance[0]) : 99.0,
            m->status.status >= 0});
      });
    pub_ = node.create_publisher<diagnostic_msgs::msg::DiagnosticArray>(
      node.declare_parameter<std::string>(
        "fast_lio.map_status_topic", "/lidar_inertial/map_status"), 10);
    timer_ = node.create_wall_timer(
      std::chrono::seconds(1), [this, &node, &slam] {publish(node, slam.status());});
  }

private:
  void publish(rclcpp::Node & node, const LioSlamStatus & s)
  {
    if (s.locate != last_locate_ || s.save != last_save_) {
      RCLCPP_INFO(
        node.get_logger(), "lio map: %s (%s), save: %s", s.locate.c_str(), s.map_file.c_str(),
        s.save.c_str());
      last_locate_ = s.locate;
      last_save_ = s.save;
    }
    diagnostic_msgs::msg::DiagnosticArray msg;
    msg.header.stamp = node.now();
    msg.status.resize(1);
    auto & d = msg.status[0];
    d.name = "lio_slam_map";
    d.level = s.locate == "located" || s.locate == "no map" ? d.OK : d.WARN;
    d.message = s.locate;
    const auto add = [&d](const char * key, const std::string & value) {
        diagnostic_msgs::msg::KeyValue kv;
        kv.key = key;
        kv.value = value;
        d.values.push_back(kv);
      };
    add("map_file", s.map_file);
    add("map_keyframes", std::to_string(s.map_keyframes));
    add("loaded_keyframes", std::to_string(s.loaded_keyframes));
    add("matched_keyframe", std::to_string(s.matched_keyframe));
    add("inlier_ratio", std::to_string(s.inlier_ratio));
    add("inlier_rms_m", std::to_string(s.inlier_rms));
    add("searched_m", std::to_string(s.searched_m));
    add("save", s.save);
    add("gps_keyframes", std::to_string(s.geo.n));
    add("gps_fit_rms_m", std::to_string(s.geo.rms_m));
    add("gps_heading_sigma_deg", std::to_string(s.geo.yaw_sigma_deg));
    add("error", s.error);
    pub_->publish(msg);
  }

  HealthPublisher health_;
  std::string last_locate_;
  std::string last_save_;
  rclcpp::Subscription<sensor_msgs::msg::NavSatFix>::SharedPtr gps_sub_;
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr pub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace composite_sensing
