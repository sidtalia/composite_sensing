#include "composite_sensing/lidar_mesh_composite_node.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <stdexcept>
#include <utility>

#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2_eigen/tf2_eigen.hpp>

#if defined(HOUND_HAVE_LIVOX_SDK) && HOUND_HAVE_LIVOX_SDK
#include "composite_sensing/livox_lidar_device.hpp"
#endif

namespace composite_sensing
{

namespace
{

void rpy_deg_to_quat(
  double roll_deg, double pitch_deg, double yaw_deg,
  double & qx, double & qy, double & qz, double & qw)
{
  tf2::Quaternion q;
  q.setRPY(
    roll_deg * M_PI / 180.0,
    pitch_deg * M_PI / 180.0,
    yaw_deg * M_PI / 180.0);
  qx = q.x();
  qy = q.y();
  qz = q.z();
  qw = q.w();
}

}  // namespace

LidarMeshCompositeNode::LidarMeshCompositeNode(const rclcpp::NodeOptions & options)
: Node("lidar_mesh_composite", options)
{
  declare_params();
  start_pipeline();
}

LidarMeshCompositeNode::~LidarMeshCompositeNode()
{
  running_.store(false);
  if (capture_thread_.joinable()) {
    capture_thread_.join();
  }
  if (lidar_) {
    lidar_->stop();
  }
}

void LidarMeshCompositeNode::declare_params()
{
  lidar_backend_ = declare_parameter<std::string>("lidar_backend", "livox");
  port_ = declare_parameter<std::string>("port", "/dev/ttyUSB0");
  lidar_ip_ = declare_parameter<std::string>("lidar_ip", "");
  local_ip_ = declare_parameter<std::string>("local_ip", "");
  lidar_port_ = static_cast<uint16_t>(declare_parameter<int>("lidar_port", 0));
  local_port_ = static_cast<uint16_t>(declare_parameter<int>("local_port", 0));
  config_path_ = declare_parameter<std::string>("config_path", "");
  frame_time_ms_ = declare_parameter<int>("frame_time_ms", 100);
  lidar_frame_ = declare_parameter<std::string>("lidar_frame", "unilidar_lidar");
  base_frame_ = declare_parameter<std::string>("base_frame", "base_link");
  parent_frame_ = declare_parameter<std::string>("parent_frame", "base_link");
  t_x_ = declare_parameter<double>("xyz.x", 0.0);
  t_y_ = declare_parameter<double>("xyz.y", 0.0);
  t_z_ = declare_parameter<double>("xyz.z", 0.1);
  {
    const double r = declare_parameter<double>("rpy.roll", 180.0);
    const double p = declare_parameter<double>("rpy.pitch", -15.0);
    const double y = declare_parameter<double>("rpy.yaw", 0.0);
    rpy_deg_to_quat(r, p, y, q_x_, q_y_, q_z_, q_w_);
  }
  if (declare_parameter<bool>("use_quat_extrinsic", false)) {
    q_x_ = declare_parameter<double>("quat.x", 0.0);
    q_y_ = declare_parameter<double>("quat.y", 0.0);
    q_z_ = declare_parameter<double>("quat.z", 0.0);
    q_w_ = declare_parameter<double>("quat.w", 1.0);
  }
  range_min_ = static_cast<float>(declare_parameter<double>("range_min", 0.4));
  range_max_ = static_cast<float>(declare_parameter<double>("range_max", kLidarRangeMaxM));
  cloud_scan_num_ = declare_parameter<int>("cloud_scan_num", 18);
  publish_cloud_ = declare_parameter<bool>("publish_cloud", true);
  cloud_topic_ = declare_parameter<std::string>("cloud_topic", "/unilidar/cloud");
  imu_frame_ = declare_parameter<std::string>("imu_frame", "livox_imu");
  imu_topic_ = declare_parameter<std::string>("imu_topic", "/livox/imu");
  imu_x_ = declare_parameter<double>("imu_xyz.x", 0.011);
  imu_y_ = declare_parameter<double>("imu_xyz.y", 0.02329);
  imu_z_ = declare_parameter<double>("imu_xyz.z", -0.04412);
  {
    const double r = declare_parameter<double>("imu_rpy.roll", 0.0);
    const double p = declare_parameter<double>("imu_rpy.pitch", 0.0);
    const double y = declare_parameter<double>("imu_rpy.yaw", 0.0);
    rpy_deg_to_quat(r, p, y, imu_qx_, imu_qy_, imu_qz_, imu_qw_);
  }
  publish_raw_cloud_ = declare_parameter<bool>("publish_raw_cloud", false);
  raw_cloud_topic_ = declare_parameter<std::string>("raw_cloud_topic", "/livox/cloud_raw");
  core_temp_topic_ = declare_parameter<std::string>(
    "core_temp_topic", "/livox/core_temp");
  environment_temp_topic_ = declare_parameter<std::string>(
    "environment_temp_topic", "/livox/environment_temp");
  temp_query_period_s_ = declare_parameter<double>("temp_query_period_s", 2.0);
  core_temp_warn_c_ = declare_parameter<double>("core_temp_warn_c", 55.0);
  cloud_stale_warn_s_ = declare_parameter<double>("cloud_stale_warn_s", 5.0);
  status_log_period_s_ = declare_parameter<double>("status_log_period_s", 60.0);

  // FAST-LIO deskews to the scan end. false: the cloud is already deskewed (a recorded /livox/cloud).
  deskew_enable_ = declare_parameter<bool>("deskew.enable", true);
  {
    const double wire_ms = std::max(
      0.0, declare_parameter<double>("deskew.wire_latency_ms", 20.0));
    deskew_wire_latency_ns_ =
      static_cast<int64_t>(std::llround(wire_ms * 1e6));
  }
  fast_lio_odom_topic_ = declare_parameter<std::string>(
    "fast_lio.odom_topic", "/lidar_inertial/odom");
  fast_lio_odom_frame_ = declare_parameter<std::string>(
    "fast_lio.odom_frame", "lidar_inertial");

  // Assume base_link → lidar is fixed (rigid mount). T_base_lidar comes from
  // SSoT lidar xyz/rpy, not from TF. Do not look this up per scan.
  T_base_lidar_ = Eigen::Isometry3d::Identity();
  T_base_lidar_.translation() = Eigen::Vector3d(t_x_, t_y_, t_z_);
  T_base_lidar_.linear() =
    Eigen::Quaterniond(q_w_, q_x_, q_y_, q_z_).normalized().toRotationMatrix();
}

void LidarMeshCompositeNode::start_pipeline()
{
  if (lidar_backend_ == "unitree") {
    throw std::runtime_error(
      "lidar_backend=unitree: FAST-LIO needs the lidar's IMU and UnilidarLidarDevice does not read it");
  } else if (lidar_backend_ == "livox") {
#if defined(HOUND_HAVE_LIVOX_SDK) && HOUND_HAVE_LIVOX_SDK
    auto livox = std::make_unique<LivoxLidarDevice>();
    if (!config_path_.empty()) {
      livox->set_config_path(config_path_);
    }
    livox->set_frame_time_ms(frame_time_ms_);
    lidar_ = std::move(livox);
#else
    throw std::runtime_error(
      "lidar_backend=livox but composite_sensing was built without Livox-SDK2");
#endif
  } else if (lidar_backend_ == "ouster") {
    throw std::runtime_error(
      "lidar_backend=ouster adapter not implemented yet");
  } else {
    throw std::runtime_error("Unknown lidar_backend: " + lidar_backend_);
  }

  LidarOpenConfig lcfg;
  lcfg.backend = lidar_backend_;
  lcfg.port = port_;
  lcfg.cloud_scan_num = static_cast<uint16_t>(cloud_scan_num_);
  lcfg.range_min = range_min_;
  lcfg.range_max = range_max_;
  lcfg.frame_id = lidar_frame_;
  lcfg.lidar_ip = lidar_ip_;
  lcfg.local_ip = local_ip_;
  lcfg.lidar_port = lidar_port_;
  lcfg.local_port = local_port_;
  lcfg.config_path = config_path_;
  lcfg.frame_time_ms = frame_time_ms_;
  lcfg.temp_query_period_s = temp_query_period_s_;
  lcfg.enable_imu = true;  // FAST-LIO needs it
  lidar_->open(lcfg);

  static_tf_ = std::make_unique<tf2_ros::StaticTransformBroadcaster>(this);
  publish_static_lidar_tf();

  {
    FastLioConfig lio_cfg;
    Eigen::Isometry3d T_lidar_imu = Eigen::Isometry3d::Identity();
    T_lidar_imu.translation() = Eigen::Vector3d(imu_x_, imu_y_, imu_z_);
    T_lidar_imu.linear() =
      Eigen::Quaterniond(imu_qw_, imu_qx_, imu_qy_, imu_qz_)
      .normalized()
      .toRotationMatrix();
    const Eigen::Isometry3d T_imu_lidar = T_lidar_imu.inverse();
    T_base_imu_ = T_base_lidar_ * T_lidar_imu;
    lio_cfg.lidar_T_wrt_imu = T_imu_lidar.translation();
    lio_cfg.lidar_R_wrt_imu = T_imu_lidar.linear();
    lio_cfg.deskew = deskew_enable_;
    lio_cfg.point_noise_std_m = static_cast<float>(
      declare_parameter<double>("fast_lio.point_noise_std_m", 0.0));
    lio_cfg.point_noise_seed = static_cast<uint32_t>(
      declare_parameter<int>("fast_lio.point_noise_seed", 1));
    fast_lio_ = std::make_unique<FastLioOdometry>(lio_cfg);
    if (lio_cfg.point_noise_std_m > 0.f) {
      RCLCPP_WARN(
        get_logger(), "lidar point noise on: N(0, %.4f m), seed %u",
        lio_cfg.point_noise_std_m, lio_cfg.point_noise_seed);
    }
    lio_odom_pub_ = create_publisher<nav_msgs::msg::Odometry>(
      fast_lio_odom_topic_, 10);
    slam_path_pub_ = create_publisher<nav_msgs::msg::Path>(
      declare_parameter<std::string>(
        "fast_lio.slam_path_topic", "/lidar_inertial/slam_path"),
      10);
    slam_odom_pub_ = create_publisher<nav_msgs::msg::Odometry>(
      declare_parameter<std::string>(
        "fast_lio.slam_odom_topic", "/lidar_inertial/slam_odom"),
      10);
    slam_ = std::make_unique<LioSlam>(
      T_imu_lidar,
      [this](const std::vector<SlamPose> & poses) {
        std::vector<Eigen::Isometry3d> T(poses.size());
        std::transform(
          poses.begin(), poses.end(), T.begin(), [](const auto & p) {return p.T_world_imu;});
        fast_lio_->correct(T);
        std::lock_guard<std::mutex> lk(slam_mu_);
        slam_poses_ = poses;
      },
      declare_parameter<std::string>("fast_lio.map_dir", ""));
    slam_ros_ = std::make_unique<LioSlamRos>(*this, *slam_);
  }

  if (publish_cloud_) {
    cloud_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(cloud_topic_, 2);
  }
  if (publish_raw_cloud_) {
    raw_cloud_pub_ = create_publisher<sensor_msgs::msg::PointCloud2>(
      raw_cloud_topic_, 2);
  }
  if (!imu_topic_.empty()) {
    imu_pub_ = create_publisher<sensor_msgs::msg::Imu>(
      imu_topic_, rclcpp::SensorDataQoS());
  }
  if (!core_temp_topic_.empty()) {
    core_temp_pub_ = create_publisher<sensor_msgs::msg::Temperature>(
      core_temp_topic_, 10);
  }
  if (!environment_temp_topic_.empty()) {
    environment_temp_pub_ = create_publisher<sensor_msgs::msg::Temperature>(
      environment_temp_topic_, 10);
  }

  running_.store(true);
  capture_thread_ = std::thread([this]() { capture_loop(); });

  RCLCPP_INFO(
    get_logger(),
    "lidar_mesh_composite up: backend=%s lidar_ip=%s cloud=%s imu=%s deskew=%s "
    "odom=%s (%s) wire_latency_ms=%.1f (output=%s)",
    lidar_backend_.c_str(),
    lidar_ip_.empty() ? "(n/a)" : lidar_ip_.c_str(),
    cloud_topic_.c_str(),
    imu_topic_.c_str(),
    deskew_enable_ ? "fast_lio" : "off (cloud already deskewed)",
    fast_lio_odom_topic_.c_str(),
    fast_lio_odom_frame_.c_str(),
    static_cast<double>(deskew_wire_latency_ns_) * 1e-6,
    lidar_frame_.c_str());
}

void LidarMeshCompositeNode::publish_static_lidar_tf()
{
  std::vector<geometry_msgs::msg::TransformStamped> tfs;
  geometry_msgs::msg::TransformStamped tf;
  tf.header.stamp = now();
  tf.header.frame_id = parent_frame_;
  tf.child_frame_id = lidar_frame_;
  tf.transform.translation.x = t_x_;
  tf.transform.translation.y = t_y_;
  tf.transform.translation.z = t_z_;
  tf.transform.rotation.x = q_x_;
  tf.transform.rotation.y = q_y_;
  tf.transform.rotation.z = q_z_;
  tf.transform.rotation.w = q_w_;
  tfs.push_back(tf);

  if (imu_frame_ != lidar_frame_) {
    geometry_msgs::msg::TransformStamped imu_tf;
    imu_tf.header.stamp = tf.header.stamp;
    imu_tf.header.frame_id = lidar_frame_;
    imu_tf.child_frame_id = imu_frame_;
    imu_tf.transform.translation.x = imu_x_;
    imu_tf.transform.translation.y = imu_y_;
    imu_tf.transform.translation.z = imu_z_;
    imu_tf.transform.rotation.x = imu_qx_;
    imu_tf.transform.rotation.y = imu_qy_;
    imu_tf.transform.rotation.z = imu_qz_;
    imu_tf.transform.rotation.w = imu_qw_;
    tfs.push_back(imu_tf);
  }
  static_tf_->sendTransform(tfs);
}

void LidarMeshCompositeNode::publish_imu()
{
  std::vector<LidarImuSample> samples;
  lidar_->drain_imu(samples);
  for (const auto & s : samples) {
    sensor_msgs::msg::Imu msg;
    msg.header.stamp = rclcpp::Time(s.timestamp_ns);
    msg.header.frame_id = imu_frame_;
    msg.orientation.w = 1.0;
    msg.orientation_covariance[0] = -1.0;
    msg.angular_velocity.x = s.gx;
    msg.angular_velocity.y = s.gy;
    msg.angular_velocity.z = s.gz;
    msg.linear_acceleration.x = s.ax;
    msg.linear_acceleration.y = s.ay;
    msg.linear_acceleration.z = s.az;
    if (imu_pub_) {
      imu_pub_->publish(msg);
    }
  }
  emit_lio(fast_lio_->push_imu(samples));
}

void LidarMeshCompositeNode::publish_cloud(
  const LidarFrame & cloud,
  const rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr & pub)
{
  if (!pub) {
    return;
  }
  sensor_msgs::msg::PointCloud2 msg;
  msg.header.stamp = rclcpp::Time(cloud.timestamp_ns);
  msg.header.frame_id = cloud.frame_id.empty() ? lidar_frame_ : cloud.frame_id;
  msg.height = 1;
  msg.width = static_cast<uint32_t>(cloud.points.size());
  msg.is_dense = false;
  msg.is_bigendian = false;
  sensor_msgs::PointCloud2Modifier mod(msg);
  // "time" = seconds relative to header stamp (scan start). Kept for debug /
  // legacy consumers; with in-process deskew, mapper MC should be off.
  mod.setPointCloud2Fields(
    5,
    "x", 1, sensor_msgs::msg::PointField::FLOAT32,
    "y", 1, sensor_msgs::msg::PointField::FLOAT32,
    "z", 1, sensor_msgs::msg::PointField::FLOAT32,
    "intensity", 1, sensor_msgs::msg::PointField::FLOAT32,
    "time", 1, sensor_msgs::msg::PointField::FLOAT32);
  sensor_msgs::PointCloud2Iterator<float> iter_x(msg, "x");
  sensor_msgs::PointCloud2Iterator<float> iter_y(msg, "y");
  sensor_msgs::PointCloud2Iterator<float> iter_z(msg, "z");
  sensor_msgs::PointCloud2Iterator<float> iter_i(msg, "intensity");
  sensor_msgs::PointCloud2Iterator<float> iter_t(msg, "time");
  for (const auto & p : cloud.points) {
    *iter_x = p.x;
    *iter_y = p.y;
    *iter_z = p.z;
    *iter_i = p.intensity;
    *iter_t = p.time_offset_s;
    ++iter_x;
    ++iter_y;
    ++iter_z;
    ++iter_i;
    ++iter_t;
  }
  pub->publish(msg);
}

void LidarMeshCompositeNode::publish_temperatures()
{
  if (!lidar_) {
    return;
  }
  lidar_->request_status_update();
  const LidarDeviceStatus st = lidar_->get_status();
  const auto stamp = now();

  if (st.core_temp_valid && core_temp_pub_) {
    sensor_msgs::msg::Temperature msg;
    msg.header.stamp = stamp;
    msg.header.frame_id = lidar_frame_;
    msg.temperature = static_cast<double>(st.core_temp_c);
    msg.variance = 0.0;
    core_temp_pub_->publish(msg);

    if (st.core_temp_c >= static_cast<float>(core_temp_warn_c_)) {
      if (!core_temp_high_warned_) {
        RCLCPP_WARN(
          get_logger(),
          "Livox core_temp high: %.1f C (warn >= %.1f C)",
          st.core_temp_c, core_temp_warn_c_);
        core_temp_high_warned_ = true;
      } else {
        RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 30000,
          "Livox core_temp high: %.1f C (warn >= %.1f C)",
          st.core_temp_c, core_temp_warn_c_);
      }
    } else if (core_temp_high_warned_) {
      RCLCPP_INFO(
        get_logger(),
        "Livox core_temp recovered: %.1f C", st.core_temp_c);
      core_temp_high_warned_ = false;
    }
  }
  if (st.environment_temp_valid && environment_temp_pub_) {
    sensor_msgs::msg::Temperature msg;
    msg.header.stamp = stamp;
    msg.header.frame_id = lidar_frame_;
    msg.temperature = static_cast<double>(st.environment_temp_c);
    msg.variance = 0.0;
    environment_temp_pub_->publish(msg);
  }
}

void LidarMeshCompositeNode::capture_loop()
{
  last_status_log_ = std::chrono::steady_clock::now();
  last_cloud_steady_ = last_status_log_;
  bool saw_first_cloud = false;

  while (running_.load(std::memory_order_relaxed)) {
    const auto now_tp = std::chrono::steady_clock::now();

    LidarFrame cloud;
    publish_imu();
    if (!lidar_->wait_cloud(cloud, 20)) {  // ms: the IMU queue is drained between waits
      publish_imu();
      publish_temperatures();
      if (cloud_stale_warn_s_ > 0.0 &&
          (now_tp - last_cloud_steady_) >=
            std::chrono::duration<double>(cloud_stale_warn_s_))
      {
        if (!cloud_stale_warned_) {
          RCLCPP_WARN(
            get_logger(),
            "no lidar cloud for >%.1f s (topic %s)%s",
            cloud_stale_warn_s_, cloud_topic_.c_str(),
            saw_first_cloud ? "" : " — never received first cloud");
          cloud_stale_warned_ = true;
        }
      }
    } else {
      if (cloud_stale_warned_) {
        RCLCPP_INFO(get_logger(), "lidar cloud resumed (%zu points)", cloud.points.size());
        cloud_stale_warned_ = false;
      } else if (!saw_first_cloud) {
        RCLCPP_INFO(
          get_logger(), "lidar cloud online: %zu points → %s",
          cloud.points.size(), cloud_topic_.c_str());
      }
      saw_first_cloud = true;
      last_cloud_steady_ = now_tp;
      last_cloud_points_ = cloud.points.size();
      publish_imu();
      publish_temperatures();

      // The driver stamps with the receive time, and clouds arrive this much later than IMU packets (bags of
      // 2026-08-30). Without it the scan is late against the IMU and every reader of the cloud.
      cloud.timestamp_ns -= deskew_wire_latency_ns_;
      publish_cloud(cloud, raw_cloud_pub_);
      const auto scans = fast_lio_->push_cloud(cloud);
      if (scans.empty() && !fast_lio_->initialized()) {
        RCLCPP_INFO_THROTTLE(
          get_logger(), *get_clock(), 2000, "fast-lio initializing: no deskewed cloud yet");
      } else if (scans.empty() && fast_lio_->pending_scans() > 0) {
        RCLCPP_WARN_THROTTLE(
          get_logger(), *get_clock(), 2000,
          "fast-lio waiting on imu (%zu scans)", fast_lio_->pending_scans());
      }
      emit_lio(scans);
    }

    if (status_log_period_s_ > 0.0 &&
        (now_tp - last_status_log_) >=
          std::chrono::duration<double>(status_log_period_s_))
    {
      const double dt = std::chrono::duration<double>(
        now_tp - last_status_log_).count();
      const LidarDeviceStatus st = lidar_ ? lidar_->get_status() : LidarDeviceStatus{};
      if (st.core_temp_valid) {
        RCLCPP_INFO(
          get_logger(),
          "lidar ok: %.1f Hz cloud, last %zu pts, core_temp=%.1f C",
          clouds_published_ / std::max(dt, 1e-3),
          last_cloud_points_, st.core_temp_c);
      } else {
        RCLCPP_INFO(
          get_logger(),
          "lidar ok: %.1f Hz cloud, last %zu pts (no core_temp yet)",
          clouds_published_ / std::max(dt, 1e-3),
          last_cloud_points_);
      }
      clouds_published_ = 0;
      points_published_ = 0;
      last_status_log_ = now_tp;
    }
  }
}

void LidarMeshCompositeNode::emit_lio(const std::vector<FastLioScan> & scans)
{
  for (const auto & scan : scans) {
    if (publish_cloud_) {
      publish_cloud(scan.cloud, cloud_pub_);
      ++clouds_published_;
      points_published_ += scan.cloud.points.size();
      last_cloud_points_ = scan.cloud.points.size();
    }
    if (slam_ && scan.odom.valid) {
      slam_->push(scan);
    }
    if (!scan.odom.valid) {
      continue;
    }
    const Eigen::Isometry3d T_lio = iso_pose(scan.odom.position, scan.odom.orientation);
    if (!lio_announced_) {
      T_level_lio_ = level_start(T_lio, scan.odom.gravity, T_base_imu_);
    }
    nav_msgs::msg::Odometry msg;
    msg.header.stamp = rclcpp::Time(scan.odom.stamp_ns);
    msg.header.frame_id = fast_lio_odom_frame_;
    msg.child_frame_id = base_frame_;
    msg.pose.pose = tf2::toMsg(lio_base_in_odom(T_level_lio_, T_lio, T_base_imu_));
    // The IMU's velocity in base_link axes (no lever arm).
    const Eigen::Vector3d v = T_base_imu_.linear() * scan.odom.vel_body;
    msg.twist.twist.linear.x = v.x();
    msg.twist.twist.linear.y = v.y();
    msg.twist.twist.linear.z = v.z();
    msg.pose.covariance = scan.odom.pose_cov;
    msg.twist.covariance = scan.odom.twist_cov;
    rotate_cov6(msg.twist.covariance, T_base_imu_.linear());
    lio_odom_pub_->publish(msg);
    // Same scan in the loop-closed map: steps at loop closures.
    msg.pose.pose = tf2::toMsg(lio_base_in_odom(T_level_lio_, scan.odom.T_map_imu, T_base_imu_));
    msg.pose.covariance[0] = -1.0;  // unknown: pose_cov is for the smooth pose
    slam_odom_pub_->publish(msg);
    publish_slam_path();
    if (!lio_announced_) {
      RCLCPP_INFO(
        get_logger(), "fast-lio odom on %s (%s → %s)",
        fast_lio_odom_topic_.c_str(), fast_lio_odom_frame_.c_str(),
        base_frame_.c_str());
      lio_announced_ = true;
    }
  }
}

void LidarMeshCompositeNode::publish_slam_path()
{
  std::vector<SlamPose> poses;
  {
    std::lock_guard<std::mutex> lk(slam_mu_);
    poses = slam_poses_;
  }
  if (poses.empty() || !slam_path_pub_) {
    return;
  }
  nav_msgs::msg::Path path;
  path.header.stamp = rclcpp::Time(poses.back().stamp_ns);
  path.header.frame_id = fast_lio_odom_frame_;
  path.poses.reserve(poses.size());
  for (const auto & sp : poses) {
    geometry_msgs::msg::PoseStamped ps;
    ps.header = path.header;
    ps.header.stamp = rclcpp::Time(sp.stamp_ns);  // each keyframe's own time (the path header is the newest)
    ps.pose = tf2::toMsg(lio_base_in_odom(T_level_lio_, sp.T_world_imu, T_base_imu_));
    path.poses.push_back(ps);
  }
  slam_path_pub_->publish(path);
  if (!slam_announced_) {
    RCLCPP_INFO(
      get_logger(), "fast-lio slam path on %s (%zu keyframes, frame %s)",
      slam_path_pub_->get_topic_name(), poses.size(),
      fast_lio_odom_frame_.c_str());
    slam_announced_ = true;
  }
}

}  // namespace composite_sensing
