#pragma once

#include <atomic>
#include <chrono>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <Eigen/Geometry>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/msg/temperature.hpp>
#include <tf2_ros/static_transform_broadcaster.h>

#include "composite_sensing/fast_lio_odometry.hpp"
#include "composite_sensing/health.hpp"
#include "composite_sensing/lio_slam.hpp"
#include "composite_sensing/lio_slam_ros.hpp"
#include "composite_sensing/lidar_device.hpp"

namespace composite_sensing
{

/**
 * In-process lidar SDK + static base→lidar TF + FAST-LIO, which deskews each scan with the lidar's own IMU.
 * Publishes the deskewed PointCloud2 on cloud_topic (canonical /livox/cloud) once FAST-LIO has a pose, and
 * base_link in a level frame that starts at the robot: smooth on /lidar_inertial/odom, loop-closed on slam_odom.
 * Mesh particle filter lives in mesh_pf_node.
 * Health component "lidar": the low-level controller holds the car when it is not ok.
 */
class LidarMeshCompositeNode : public rclcpp::Node
{
public:
  explicit LidarMeshCompositeNode(
    const rclcpp::NodeOptions & options = rclcpp::NodeOptions());
  ~LidarMeshCompositeNode() override;

private:
  void declare_params();
  void start_pipeline();
  void capture_loop();
  std::string health();
  void publish_static_lidar_tf();
  void publish_imu();
  void publish_cloud(
    const LidarFrame & cloud,
    const rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr & pub);
  void publish_temperatures();
  void emit_lio(const std::vector<FastLioScan> & scans);
  void publish_slam_path();

  std::string lidar_backend_{"livox"};
  std::string lidar_ip_;
  std::string local_ip_;
  uint16_t lidar_port_{0};
  uint16_t local_port_{0};
  std::string config_path_;
  int frame_time_ms_{100};
  std::string lidar_frame_{"livox_frame"};
  std::string base_frame_{"base_link"};
  std::string parent_frame_{"base_link"};
  double t_x_{0}, t_y_{0}, t_z_{0.1};
  double q_x_{0}, q_y_{0}, q_z_{0}, q_w_{1};
  float range_min_{0.4f};
  float range_max_{kLidarRangeMaxM};
  bool publish_cloud_{true};
  std::string cloud_topic_{"/livox/cloud"};
  std::string imu_frame_{"livox_imu"};
  std::string imu_topic_{"/livox/imu"};
  double imu_x_{0.011}, imu_y_{0.02329}, imu_z_{-0.04412};
  double imu_qx_{0}, imu_qy_{0}, imu_qz_{0}, imu_qw_{1};
  bool publish_raw_cloud_{false};
  std::string raw_cloud_topic_{"/livox/cloud_raw"};
  std::string core_temp_topic_{"/livox/core_temp"};
  std::string environment_temp_topic_{"/livox/environment_temp"};
  double temp_query_period_s_{2.0};
  double core_temp_warn_c_{55.0};
  double status_log_period_s_{60.0};

  bool deskew_enable_{true};
  int64_t deskew_wire_latency_ns_{0};
  std::string fast_lio_odom_topic_{"/lidar_inertial/odom"};
  std::string fast_lio_odom_frame_{"lidar_inertial"};

  // Assume base_link → lidar is fixed (rigid mount). From SSoT xyz/rpy, not TF.
  Eigen::Isometry3d T_base_lidar_{Eigen::Isometry3d::Identity()};
  Eigen::Isometry3d T_base_imu_{Eigen::Isometry3d::Identity()};
  Eigen::Isometry3d T_level_lio_{Eigen::Isometry3d::Identity()};  // set at the first pose

  std::unique_ptr<LidarDevice> lidar_;
  std::unique_ptr<tf2_ros::StaticTransformBroadcaster> static_tf_;

  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr raw_cloud_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Imu>::SharedPtr imu_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Temperature>::SharedPtr core_temp_pub_;
  rclcpp::Publisher<sensor_msgs::msg::Temperature>::SharedPtr environment_temp_pub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr lio_odom_pub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr slam_path_pub_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr slam_odom_pub_;
  std::unique_ptr<FastLioOdometry> fast_lio_;

  std::atomic<bool> running_{false};
  std::thread capture_thread_;

  uint64_t clouds_published_{0};
  uint64_t points_published_{0};
  size_t last_cloud_points_{0};
  std::chrono::steady_clock::time_point last_status_log_{};
  bool core_temp_high_warned_{false};
  bool lio_announced_{false};
  bool slam_announced_{false};
  std::mutex slam_mu_;
  std::vector<SlamPose> slam_poses_;
  bool slam_poses_new_{false};
  std::mutex health_mu_;
  std::string lio_problem_;  // written by the capture thread at every cloud
  std::chrono::steady_clock::time_point last_cloud_steady_{};
  std::unique_ptr<LioSlam> slam_;
  std::unique_ptr<LioSlamRos> slam_ros_;
  std::unique_ptr<HealthPublisher> health_pub_;
};

}  // namespace composite_sensing
