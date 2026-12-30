#include "composite_sensing/mesh_pf_node.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>

#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <rclcpp/qos.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/empty.hpp>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Transform.h>
#include <tf2/exceptions.h>

#include "composite_sensing/mushr_pf_params.hpp"
#include "composite_sensing/lidar_device.hpp"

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

bool pointcloud_to_lidar_frame(
  const sensor_msgs::msg::PointCloud2 & msg,
  LidarFrame & out)
{
  out.points.clear();
  out.frame_id = msg.header.frame_id;
  out.timestamp_ns = rclcpp::Time(msg.header.stamp).nanoseconds();
  if (msg.width == 0 || msg.height == 0) {
    return false;
  }
  try {
    sensor_msgs::PointCloud2ConstIterator<float> iter_x(msg, "x");
    sensor_msgs::PointCloud2ConstIterator<float> iter_y(msg, "y");
    sensor_msgs::PointCloud2ConstIterator<float> iter_z(msg, "z");
    const bool has_i = msg.fields.end() !=
      std::find_if(msg.fields.begin(), msg.fields.end(),
        [](const auto & f) { return f.name == "intensity"; });
    const bool has_t = msg.fields.end() !=
      std::find_if(msg.fields.begin(), msg.fields.end(),
        [](const auto & f) { return f.name == "time"; });

    std::unique_ptr<sensor_msgs::PointCloud2ConstIterator<float>> iter_i;
    std::unique_ptr<sensor_msgs::PointCloud2ConstIterator<float>> iter_t;
    if (has_i) {
      iter_i = std::make_unique<sensor_msgs::PointCloud2ConstIterator<float>>(
        msg, "intensity");
    }
    if (has_t) {
      iter_t = std::make_unique<sensor_msgs::PointCloud2ConstIterator<float>>(
        msg, "time");
    }

    const size_t n = static_cast<size_t>(msg.width) * msg.height;
    out.points.reserve(n);
    for (size_t i = 0; i < n; ++i, ++iter_x, ++iter_y, ++iter_z) {
      LidarPoint p;
      p.x = *iter_x;
      p.y = *iter_y;
      p.z = *iter_z;
      if (iter_i) {
        p.intensity = **iter_i;
        ++(*iter_i);
      }
      if (iter_t) {
        p.time_offset_s = **iter_t;
        ++(*iter_t);
      }
      out.points.push_back(p);
    }
  } catch (const std::exception &) {
    return false;
  }
  return !out.points.empty();
}

tf2::Transform stamped_to_tf(const geometry_msgs::msg::TransformStamped & ts)
{
  const auto & t = ts.transform;
  return tf2::Transform(
    tf2::Quaternion(t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w),
    tf2::Vector3(t.translation.x, t.translation.y, t.translation.z));
}

bool lookup_tf(
  tf2_ros::Buffer & buf,
  const std::string & parent,
  const std::string & child,
  const rclcpp::Time & stamp,
  geometry_msgs::msg::TransformStamped & out)
{
  try {
    out = buf.lookupTransform(
      parent, child, stamp, rclcpp::Duration::from_seconds(0.05));
    return true;
  } catch (const tf2::TransformException &) {
    try {
      out = buf.lookupTransform(parent, child, tf2::TimePointZero);
      return true;
    } catch (const tf2::TransformException &) {
      return false;
    }
  }
}
}  // namespace

MeshLocalizerConfig MeshPfNode::fill_localizer_config() const
{
  MeshLocalizerConfig mcfg;
  mcfg.map_file = map_file_;
  mcfg.t_base_lidar = {t_x_, t_y_, t_z_};
  mcfg.q_base_lidar = {q_x_, q_y_, q_z_, q_w_};
  mcfg.num_particles = num_particles_;
  mcfg.beam_samples = beam_samples_;
  mcfg.max_ray_range_m = max_ray_range_m_;
  mcfg.localize_hz = localize_hz_;
  mcfg.init_bb = init_bb_;
  mcfg.mushr = mushr_;
  return mcfg;
}

MeshPfNode::MeshPfNode(const rclcpp::NodeOptions & options)
: Node("mesh_pf", options)
{
  declare_params();
  health_ = std::make_unique<HealthPublisher>(*this, "mesh_pf", [this] {return health();});
  // Without a map the node stays up to say so.
  try {
    if (map_file_.empty()) {
      throw std::runtime_error("no map: map_file is empty");
    }
    pf_.configure(fill_localizer_config());
  } catch (const std::exception & e) {
    start_error_ = e.what();
    RCLCPP_ERROR(get_logger(), "mesh_pf is not running: %s", e.what());
    return;
  }

  if (init_from_tf_ && init_tf_child_.empty()) {
    init_tf_child_ = odom_frame_;
  }
  if (global_init_on_start_ && !init_from_tf_ && !wait_for_aruco_hunt_) {
    pf_.global_init();
  } else {
    seeded_ = false;
  }
  if (wait_for_aruco_hunt_) {
    waiting_for_hunt_ = true;
    pf_.reset();
  }

  tf_buffer_ = std::make_unique<tf2_ros::Buffer>(get_clock());
  tf_listener_ = std::make_unique<tf2_ros::TransformListener>(*tf_buffer_);
  odom_stamp_sub_ = create_subscription<tf2_msgs::msg::TFMessage>(
    "/tf", rclcpp::QoS(100),
    [this](const tf2_msgs::msg::TFMessage::SharedPtr m) {
      for (const auto & t : m->transforms) {
        if (t.header.frame_id == odom_frame_ && t.child_frame_id == base_frame_) {
          odom_stamps_.push(rclcpp::Time(t.header.stamp).nanoseconds());
        }
      }
    });
  if (publish_tf_) {
    tf_static_ = std::make_unique<tf2_ros::StaticTransformBroadcaster>(*this);
  }

  pose_pub_ = create_publisher<geometry_msgs::msg::PoseWithCovarianceStamped>(
    pose_topic_, 10);
  cloud_sub_ = create_subscription<sensor_msgs::msg::PointCloud2>(
    cloud_topic_, rclcpp::SensorDataQoS(),
    std::bind(&MeshPfNode::cloud_callback, this, std::placeholders::_1));

  global_srv_ = create_service<std_srvs::srv::Empty>(
    "~/global_localization",
    [this](
      const std::shared_ptr<std_srvs::srv::Empty::Request>,
      std::shared_ptr<std_srvs::srv::Empty::Response>)
    {
      pf_.global_init();
      seeded_ = true;
      waiting_for_hunt_ = false;
      ready_to_seed_ = false;
      saw_hunt_ = false;
      have_last_odom_ = false;
      map_odom_lp_.reset();
      RCLCPP_INFO(get_logger(), "mesh_pf: global_init() (particle filter)");
    });
  reset_srv_ = create_service<std_srvs::srv::Empty>(
    "~/reset",
    [this](
      const std::shared_ptr<std_srvs::srv::Empty::Request>,
      std::shared_ptr<std_srvs::srv::Empty::Response>)
    {
      reset_wait();
    });

  const auto latch = rclcpp::QoS(1).transient_local().reliable();
  if (wait_for_aruco_hunt_) {
    trigger_sub_ = create_subscription<std_msgs::msg::Empty>(
      trigger_topic_, 10,
      [this](const std_msgs::msg::Empty::SharedPtr) { reset_wait(); });
    hunting_sub_ = create_subscription<std_msgs::msg::Bool>(
      hunting_topic_, latch,
      std::bind(&MeshPfNode::on_hunting, this, std::placeholders::_1));
    map_odom_pose_sub_ = create_subscription<geometry_msgs::msg::PoseStamped>(
      map_odom_pose_topic_, latch,
      std::bind(&MeshPfNode::on_map_odom_pose, this, std::placeholders::_1));
  }

  const std::string seed_note = init_from_tf_
    ? (" seed=" + init_tf_parent_ + "←" + init_tf_child_)
    : "";
  RCLCPP_INFO(
    get_logger(),
    "mesh_pf up: cloud=%s map=%s pose=%s hz=%.1f particles=%d beams=%d triangles=%zu tf=%s→%s%s%s%s",
    cloud_topic_.c_str(), map_file_.c_str(), pose_topic_.c_str(),
    localize_hz_, num_particles_, beam_samples_, pf_.triangle_count(),
    map_frame_.c_str(), odom_frame_.c_str(),
    publish_tf_ ? " /tf_static" : " (off)",
    seed_note.c_str(),
    wait_for_aruco_hunt_ ? " wait_aruco" : "");
}

std::string MeshPfNode::health() const
{
  if (!start_error_.empty()) {
    return start_error_;
  }
  if (waiting_for_hunt_) {
    return "waiting for the ArUco registration";
  }
  const double age = std::chrono::duration<double>(std::chrono::steady_clock::now() - last_cloud_).count();
  if (age > 1.0) {
    return "no cloud on " + cloud_topic_;
  }
  if (!seeded_) {
    return "waiting for a start pose (" + init_tf_parent_ + " <- " + init_tf_child_ + ")";
  }
  if (!have_last_odom_) {
    return "no odometry (" + odom_frame_ + " <- " + base_frame_ + ")";
  }
  const auto t = pf_.last_timing();
  if (t.relocalizing) {
    return "lost, searching the map";
  }
  if (t.log_conf_per_beam < mushr_.kidnap_log_conf_per_beam) {  // the filter's own lost threshold
    char text[96];
    std::snprintf(
      text, sizeof(text), "poor match to the map: %.2f per beam, limit %.2f", t.log_conf_per_beam,
      mushr_.kidnap_log_conf_per_beam);
    return text;
  }
  return "";
}

void MeshPfNode::declare_params()
{
  cloud_topic_ = declare_parameter<std::string>("cloud_topic", "/livox/cloud");
  pose_topic_ = declare_parameter<std::string>(
    "pose_topic", "/localization/mesh_pose");
  map_file_ = declare_parameter<std::string>("map_file", "");
  map_frame_ = declare_parameter<std::string>("map_frame", "map");
  odom_frame_ = declare_parameter<std::string>("odom_frame", "odom");
  base_frame_ = declare_parameter<std::string>("base_frame", "base_link");
  publish_tf_ = declare_parameter<bool>("publish_tf", true);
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
  localize_hz_ = declare_parameter<double>("localize_hz", 10.0);
  num_particles_ = declare_parameter<int>("num_particles", 1024);
  beam_samples_ = declare_parameter<int>("beam_samples", 1024);
  max_ray_range_m_ = declare_parameter<double>("max_ray_range_m", kLidarRangeMaxM);
  global_init_on_start_ = declare_parameter<bool>("global_init_on_start", true);
  init_bb_ = {
    declare_parameter<double>("init_bb.xmin", -20.0),
    declare_parameter<double>("init_bb.ymin", -20.0),
    declare_parameter<double>("init_bb.zmin", 0.0),
    declare_parameter<double>("init_bb.xmax", 20.0),
    declare_parameter<double>("init_bb.ymax", 20.0),
    declare_parameter<double>("init_bb.zmax", 2.0)};
  init_from_tf_ = declare_parameter<bool>("init_from_tf", false);
  init_tf_parent_ = declare_parameter<std::string>("init_tf_parent", "map");
  init_tf_child_ = declare_parameter<std::string>("init_tf_child", "odom");
  init_tf_trans_std_m_ = declare_parameter<double>("init_tf_trans_std_m", 0.2);
  init_tf_rot_std_rad_ = declare_parameter<double>("init_tf_rot_std_deg", 3.0) * M_PI / 180.0;
  init_tf_timeout_s_ = declare_parameter<double>("init_tf_timeout_s", 10.0);
  wait_for_aruco_hunt_ = declare_parameter<bool>("wait_for_aruco_hunt", false);
  trigger_topic_ = declare_parameter<std::string>(
    "trigger_topic", "/aruco_registration/trigger");
  hunting_topic_ = declare_parameter<std::string>(
    "hunting_topic", "/aruco_registration/hunting");
  map_odom_pose_topic_ = declare_parameter<std::string>(
    "map_odom_pose_topic", "/aruco_registration/map_odom");
  read_mushr_pf_params(
    mushr_,
    [this](const char * n, double v) { return declare_parameter<double>(n, v); },
    [this](const char * n, int v) { return static_cast<int>(declare_parameter<int>(n, v)); },
    [this](const char * n, bool v) { return declare_parameter<bool>(n, v); });
  map_odom_lp_.set_tau(declare_parameter<double>("map_odom_lowpass_tau_s", 0.0));
}

void MeshPfNode::reset_wait()
{
  seeded_ = false;
  waiting_for_hunt_ = true;
  saw_hunt_ = false;
  ready_to_seed_ = false;
  seed_wait_started_ = false;
  have_last_odom_ = false;
  map_odom_lp_.reset();
  pf_.reset();
  RCLCPP_INFO(
    get_logger(),
    "mesh_pf: reset — waiting for ArUco hunt on %s",
    hunting_topic_.c_str());
}

void MeshPfNode::on_hunting(const std_msgs::msg::Bool::SharedPtr msg)
{
  if (!msg) {
    return;
  }
  if (msg->data) {
    if (!waiting_for_hunt_) {
      reset_wait();
    }
    saw_hunt_ = true;
    RCLCPP_INFO(get_logger(), "mesh_pf: ArUco hunt started — holding");
    return;
  }
  if (!saw_hunt_) {
    return;
  }
  waiting_for_hunt_ = false;
  ready_to_seed_ = true;
  RCLCPP_INFO(get_logger(), "mesh_pf: ArUco hunt done — seeding from map←odom");
  try_seed(now());
}

void MeshPfNode::on_map_odom_pose(
  const geometry_msgs::msg::PoseStamped::SharedPtr msg)
{
  if (!msg) {
    return;
  }
  last_map_odom_pose_ = tf2::Transform(
    tf2::Quaternion(
      msg->pose.orientation.x, msg->pose.orientation.y,
      msg->pose.orientation.z, msg->pose.orientation.w),
    tf2::Vector3(
      msg->pose.position.x, msg->pose.position.y, msg->pose.position.z));
  have_map_odom_pose_ = true;
}

bool MeshPfNode::try_seed(const rclcpp::Time & stamp)
{
  // The map<-odom TF (init_tf_parent <- init_tf_child), else the last map_odom pose message.
  geometry_msgs::msg::TransformStamped parent_child;
  if (lookup_tf(*tf_buffer_, init_tf_parent_, init_tf_child_, stamp, parent_child)) {
    return seed_from_map_odom(stamped_to_tf(parent_child), stamp);
  }
  RCLCPP_WARN_THROTTLE(
    get_logger(), *get_clock(), 2000,
    "mesh_pf: waiting for seed TF %s←%s",
    init_tf_parent_.c_str(), init_tf_child_.c_str());
  return have_map_odom_pose_ && seed_from_map_odom(last_map_odom_pose_, stamp);
}

bool MeshPfNode::seed_from_map_odom(
  const tf2::Transform & T_map_odom, const rclcpp::Time & stamp)
{
  geometry_msgs::msg::TransformStamped odom_base;
  if (!lookup_odom_base(stamp, odom_base)) {
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 2000,
      "mesh_pf: waiting for %s←%s to compose seed pose",
      odom_frame_.c_str(), base_frame_.c_str());
    return false;
  }
  const tf2::Transform T_map_base = T_map_odom * stamped_to_tf(odom_base);
  const tf2::Vector3 p = T_map_base.getOrigin();
  const tf2::Quaternion q = T_map_base.getRotation();
  pf_.seed_from_pose({p.x(), p.y(), p.z()}, {q.x(), q.y(), q.z(), q.w()}, init_tf_trans_std_m_, init_tf_rot_std_rad_);
  seeded_ = true;
  waiting_for_hunt_ = false;
  ready_to_seed_ = false;
  have_last_odom_ = false;
  map_odom_lp_.reset();
  RCLCPP_INFO(
    get_logger(),
    "mesh_pf: tracking seed from %s←%s ∘ %s←%s  base=(%.2f, %.2f, %.2f) σ_t=%.2fm σ_r=%.1fdeg",
    init_tf_parent_.c_str(), init_tf_child_.c_str(),
    odom_frame_.c_str(), base_frame_.c_str(),
    p.x(), p.y(), p.z(),
    init_tf_trans_std_m_,
    init_tf_rot_std_rad_ * 180.0 / M_PI);
  return true;
}

bool MeshPfNode::lookup_odom_base(
  const rclcpp::Time & stamp, geometry_msgs::msg::TransformStamped & out)
{
  const auto t0 = std::chrono::steady_clock::now();
  const bool ok = lookup_tf(*tf_buffer_, odom_frame_, base_frame_, stamp, out);
  const double ms = std::chrono::duration<double, std::milli>(
    std::chrono::steady_clock::now() - t0).count();
  if (ms > 10.0) {
    RCLCPP_WARN(
      get_logger(),
      "mesh_pf: TF %s←%s lookup %.1f ms%s",
      odom_frame_.c_str(), base_frame_.c_str(), ms,
      ok ? "" : " (failed)");
  }
  return ok;
}

std::vector<OdomStep> MeshPfNode::lookup_odom_steps(const rclcpp::Time & stamp)
{
  // Every odom message between the last scan and this one (exact samples, no interpolation).
  std::vector<OdomStep> out;
  geometry_msgs::msg::TransformStamped odom_base;
  if (!lookup_odom_base(stamp, odom_base)) {
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 2000,
      "mesh_pf: no %s←%s for tracking motion",
      odom_frame_.c_str(), base_frame_.c_str());
    return out;
  }
  const tf2::Transform T_curr = stamped_to_tf(odom_base);
  if (have_last_odom_) {
    out = odom_steps(
      odom_stamps_, last_odom_ns_, last_odom_base_, stamp.nanoseconds(), T_curr,
      [this](int64_t ns, tf2::Transform & T) {
        try {
          T = stamped_to_tf(tf_buffer_->lookupTransform(odom_frame_, base_frame_, rclcpp::Time(ns, RCL_ROS_TIME)));
        } catch (const tf2::TransformException &) {
          return false;
        }
        return true;
      });
  }
  odom_stamps_.prune(stamp.nanoseconds());
  last_odom_base_ = T_curr;
  last_odom_ns_ = stamp.nanoseconds();
  have_last_odom_ = true;
  return out;
}

void MeshPfNode::cloud_callback(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
{
  last_cloud_ = std::chrono::steady_clock::now();
  if (!msg || waiting_for_hunt_) {
    return;
  }

  if (!seeded_ && (init_from_tf_ || ready_to_seed_)) {
    if (wait_for_aruco_hunt_ && !ready_to_seed_) {
      return;
    }
    if (!seed_wait_started_) {
      seed_wait_start_ = std::chrono::steady_clock::now();
      seed_wait_started_ = true;
    }
    const rclcpp::Time stamp(msg->header.stamp);
    if (!try_seed(stamp)) {
      const bool allow_bbox =
        !wait_for_aruco_hunt_ && init_tf_timeout_s_ > 0.0;
      const double waited = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - seed_wait_start_).count();
      if (allow_bbox && waited >= init_tf_timeout_s_) {
        pf_.global_init();
        seeded_ = true;
        have_last_odom_ = false;
        map_odom_lp_.reset();
        RCLCPP_WARN(
          get_logger(),
          "mesh_pf: no %s←%s after %.1fs, falling back to init_bb",
          init_tf_parent_.c_str(), init_tf_child_.c_str(), waited);
      } else {
        return;
      }
    }
  }

  const double min_dt = 1.0 / std::max(1.0, localize_hz_);
  {
    std::lock_guard<std::mutex> lock(rate_mu_);
    const auto stamp = rclcpp::Time(msg->header.stamp);
    if (last_localize_time_.nanoseconds() > 0 &&
        (stamp - last_localize_time_).seconds() < min_dt)
    {
      return;
    }
    last_localize_time_ = stamp;
  }

  LidarFrame cloud;
  if (!pointcloud_to_lidar_frame(*msg, cloud)) {
    return;
  }
  const std::vector<OdomStep> odom = lookup_odom_steps(rclcpp::Time(msg->header.stamp));
  auto pose = pf_.localize(cloud, odom);
  const auto t = pf_.last_timing();
  if (t.relocalizing) {
    map_odom_lp_.reset();  // the search's result is taken as is, then smoothed again
  }
  RCLCPP_INFO_THROTTLE(
    get_logger(), *get_clock(), 2000,
    "mesh_pf infer: mode=%s particles=%zu beams=%zu conf=%.3f odom_steps=%zu motion=%.2fms raycast=%.2fms "
    "fill=%.2fms weight=%.2fms localize=%.2fms rays=%zu",
    t.relocalizing ? "relocalizing" : (pf_.tracking() ? "tracking" : "global"),
    pf_.particle_count(), t.n_beams, t.log_conf_per_beam, odom.size(),
    t.motion_ms, t.raycast_ms, t.fill_ms, t.weight_ms, t.localize_ms, t.n_rays);
  if (pose && pose->valid) {
    const rclcpp::Time stamp(msg->header.stamp);
    publish_pose(*pose, stamp);
    publish_map_odom(*pose, stamp);
  }
}

void MeshPfNode::publish_pose(const PoseMap & pose, const rclcpp::Time & stamp)
{
  geometry_msgs::msg::PoseWithCovarianceStamped msg;
  msg.header.stamp = stamp;
  msg.header.frame_id = map_frame_;
  msg.pose.pose.position.x = pose.translation[0];
  msg.pose.pose.position.y = pose.translation[1];
  msg.pose.pose.position.z = pose.translation[2];
  msg.pose.pose.orientation.x = pose.rotation[0];
  msg.pose.pose.orientation.y = pose.rotation[1];
  msg.pose.pose.orientation.z = pose.rotation[2];
  msg.pose.pose.orientation.w = pose.rotation[3];
  for (int i = 0; i < 36; ++i) {
    msg.pose.covariance[i] = pose.covariance[static_cast<size_t>(i)];
  }
  pose_pub_->publish(msg);
}

void MeshPfNode::publish_map_odom(const PoseMap & pose, const rclcpp::Time & stamp)
{
  if (!publish_tf_ || !seeded_ || waiting_for_hunt_ || !tf_static_) {
    return;
  }
  geometry_msgs::msg::TransformStamped odom_base;
  if (!lookup_odom_base(stamp, odom_base)) {
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 2000,
      "mesh_pf: no %s←%s for map←odom",
      odom_frame_.c_str(), base_frame_.c_str());
    return;
  }
  const tf2::Transform T_map_base(
    tf2::Quaternion(
      pose.rotation[0], pose.rotation[1], pose.rotation[2], pose.rotation[3]),
    tf2::Vector3(
      pose.translation[0], pose.translation[1], pose.translation[2]));
  const tf2::Transform T_odom_base = stamped_to_tf(odom_base);
  const tf2::Transform T_map_odom =
    map_odom_lp_.update(T_map_base * T_odom_base.inverse(), T_odom_base, stamp.nanoseconds());

  geometry_msgs::msg::TransformStamped out;
  out.header.stamp = rclcpp::Time(0, 0, get_clock()->get_clock_type());
  out.header.frame_id = map_frame_;
  out.child_frame_id = odom_frame_;
  const tf2::Vector3 p = T_map_odom.getOrigin();
  const tf2::Quaternion q = T_map_odom.getRotation();
  out.transform.translation.x = p.x();
  out.transform.translation.y = p.y();
  out.transform.translation.z = p.z();
  out.transform.rotation.x = q.x();
  out.transform.rotation.y = q.y();
  out.transform.rotation.z = q.z();
  out.transform.rotation.w = q.w();
  tf_static_->sendTransform(out);
}

}  // namespace composite_sensing
