#pragma once

#include <array>
#include <chrono>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/empty.hpp>
#include <std_srvs/srv/empty.hpp>
#include <tf2/LinearMath/Transform.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_msgs/msg/tf_message.hpp>

#include "composite_sensing/health.hpp"
#include "composite_sensing/mesh_localizer_backend.hpp"
#include "composite_sensing/mushr_pf_general_backend.hpp"
#include "composite_sensing/odom_steps.hpp"
#include "composite_sensing/map_odom_lowpass.hpp"

namespace composite_sensing
{

/** mushr PF against a prior mesh (Vulkan RT): ROS 2 front end. */
class MeshPfNode : public rclcpp::Node
{
public:
  explicit MeshPfNode(const rclcpp::NodeOptions & options = rclcpp::NodeOptions());

private:
  void declare_params();
  std::string health() const;
  void cloud_callback(const sensor_msgs::msg::PointCloud2::SharedPtr msg);
  void reset_wait();
  void on_hunting(const std_msgs::msg::Bool::SharedPtr msg);
  void on_map_odom_pose(const geometry_msgs::msg::PoseStamped::SharedPtr msg);
  bool try_seed(const rclcpp::Time & stamp);
  bool seed_from_map_odom(const tf2::Transform & T_map_odom, const rclcpp::Time & stamp);
  bool lookup_odom_base(const rclcpp::Time & stamp, geometry_msgs::msg::TransformStamped & out);
  std::vector<OdomStep> lookup_odom_steps(const rclcpp::Time & stamp);
  void publish_pose(const PoseMap & pose, const rclcpp::Time & stamp);
  void publish_map_odom(const PoseMap & pose, const rclcpp::Time & stamp);
  MeshLocalizerConfig fill_localizer_config() const;

  std::string cloud_topic_{"/livox/cloud"};
  std::string pose_topic_{"/localization/mesh_pose"};
  std::string map_file_;
  std::string map_frame_{"map"};
  std::string odom_frame_{"odom"};
  std::string base_frame_{"base_link"};
  bool publish_tf_{true};
  bool init_from_tf_{false};
  std::string init_tf_parent_{"map"};
  std::string init_tf_child_{"odom"};
  double init_tf_trans_std_m_{0.2};
  double init_tf_rot_std_rad_{0.05235987755982988};
  double init_tf_timeout_s_{10.0};
  bool wait_for_aruco_hunt_{false};
  std::string trigger_topic_{"/aruco_registration/trigger"};
  std::string hunting_topic_{"/aruco_registration/hunting"};
  std::string map_odom_pose_topic_{"/aruco_registration/map_odom"};
  double t_x_{0}, t_y_{0}, t_z_{0.1};
  double q_x_{0}, q_y_{0}, q_z_{0}, q_w_{1};
  double localize_hz_{10.0};
  int num_particles_{1024};
  int beam_samples_{1024};
  double max_ray_range_m_{0.0};
  bool global_init_on_start_{true};
  std::array<double, 6> init_bb_{-20, -20, 0, 20, 20, 2};
  MushrPfParams mushr_{};

  MushrPfGeneralBackend pf_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
  rclcpp::Publisher<geometry_msgs::msg::PoseWithCovarianceStamped>::SharedPtr pose_pub_;
  rclcpp::Service<std_srvs::srv::Empty>::SharedPtr global_srv_;
  rclcpp::Service<std_srvs::srv::Empty>::SharedPtr reset_srv_;
  rclcpp::Subscription<std_msgs::msg::Empty>::SharedPtr trigger_sub_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr hunting_sub_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr map_odom_pose_sub_;
  std::unique_ptr<tf2_ros::Buffer> tf_buffer_;
  std::unique_ptr<tf2_ros::TransformListener> tf_listener_;
  std::unique_ptr<tf2_ros::StaticTransformBroadcaster> tf_static_;

  std::mutex rate_mu_;
  rclcpp::Time last_localize_time_{0, 0, RCL_ROS_TIME};
  bool seeded_{true};
  bool seed_wait_started_{false};
  std::chrono::steady_clock::time_point seed_wait_start_{};
  bool have_last_odom_{false};
  tf2::Transform last_odom_base_{};
  int64_t last_odom_ns_{0};
  MapOdomLowpass map_odom_lp_;  // map_odom_lowpass_tau_s: low-pass on the published map<-odom
  OdomStampQueue odom_stamps_;  // odom<-base stamps seen on /tf (for the per-odom-step motion model)
  rclcpp::Subscription<tf2_msgs::msg::TFMessage>::SharedPtr odom_stamp_sub_;
  bool waiting_for_hunt_{false};
  bool saw_hunt_{false};
  bool ready_to_seed_{false};
  bool have_map_odom_pose_{false};
  std::string start_error_;  // set: the filter is not running, health says why
  std::chrono::steady_clock::time_point last_cloud_{};
  std::unique_ptr<HealthPublisher> health_;
  tf2::Transform last_map_odom_pose_{};
};

}  // namespace composite_sensing
