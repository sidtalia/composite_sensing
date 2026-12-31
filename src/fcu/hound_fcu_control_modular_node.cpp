#include "composite_sensing/fcu/hound_fcu_control_modular_node.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <utility>
#include <vector>

#include <geometry_msgs/msg/transform_stamped.hpp>
#include "composite_sensing/timings.hpp"

namespace composite_sensing::fcu
{
namespace
{

constexpr uint16_t kNavWaypoint = 16;
constexpr uint16_t kNavSplineWaypoint = 82;

/** WGS84 lat/lon/alt → local ENU meters about (lat0, lon0, alt0). */
void wgs84_to_enu(
  double lat_deg, double lon_deg, double alt_m,
  double lat0_deg, double lon0_deg, double alt0_m,
  double & east_m, double & north_m, double & up_m)
{
  constexpr double kEarthRadiusM = 6378137.0;
  const double dlat = (lat_deg - lat0_deg) * M_PI / 180.0;
  const double dlon = (lon_deg - lon0_deg) * M_PI / 180.0;
  const double cos_lat0 = std::cos(lat0_deg * M_PI / 180.0);
  north_m = dlat * kEarthRadiusM;
  east_m = dlon * kEarthRadiusM * cos_lat0;
  up_m = alt_m - alt0_m;
}

bool is_global_frame(uint8_t frame)
{
  // MAV_FRAME_GLOBAL* — lat/lon in degrees after INT scale.
  switch (frame) {
    case 0:   // GLOBAL
    case 3:   // GLOBAL_RELATIVE_ALT
    case 5:   // GLOBAL_INT
    case 6:   // GLOBAL_RELATIVE_ALT_INT
    case 10:  // GLOBAL_TERRAIN_ALT
    case 11:  // GLOBAL_TERRAIN_ALT_INT
      return true;
    default:
      return false;
  }
}

}  // namespace

HoundFcuControlModularNode::HoundFcuControlModularNode(const rclcpp::NodeOptions & options)
: Node("hound_fcu_control", options)
{
  declare_params();

  imu_pub_ = make_out<sensor_msgs::msg::Imu>(
    *this, "imu", "~/imu", rclcpp::SensorDataQoS());
  mag_pub_ = make_out<sensor_msgs::msg::MagneticField>(
    *this, "mag", "~/mag", rclcpp::SensorDataQoS());
  baro_pub_ = make_out<sensor_msgs::msg::FluidPressure>(
    *this, "baro", "~/baro", rclcpp::SensorDataQoS());
  gps_pub_ = make_out<sensor_msgs::msg::NavSatFix>(
    *this, "gps", "~/gps/fix", 10);
  fused_gps_pub_ = make_out<sensor_msgs::msg::NavSatFix>(
    *this, "gps_fused", "~/gps/fused", 200);
  ekf_odom_pub_ = make_out<nav_msgs::msg::Odometry>(
    *this, "odometry", ekf_odom_topic_, 10);
  ap_odom_pub_ = make_out<nav_msgs::msg::Odometry>(
    *this, "ap_odometry", "~/ap/local_odometry", 10);
  mission_pub_ = make_out<nav_msgs::msg::Path>(
    *this, "mission_path", "~/mission/path", 1);
  {
    rclcpp::QoS gps_mission_qos(1);
    gps_mission_qos.transient_local();
    gps_mission_qos.reliable();
    mission_gps_pub_ = make_out<nav_msgs::msg::Path>(
    *this, "mission_gps", "~/mission/gps", gps_mission_qos);
  }
  armed_pub_ = make_out<std_msgs::msg::Bool>(
    *this, "armed", "~/state/armed", 10);
  rc_pub_ = make_out<std_msgs::msg::UInt16MultiArray>(
    *this, "rc", "~/rc/in", 10);
  gps_sats_pub_ = make_out<std_msgs::msg::UInt8>(
    *this, "gps_satellites", "~/gps/satellites", 10);
  gps_fix_type_pub_ = make_out<std_msgs::msg::UInt8>(
    *this, "gps_fix_type", "~/gps/fix_type", 10);
  gps_h_acc_pub_ = make_out<std_msgs::msg::UInt32>(
    *this, "gps_h_acc", "~/gps/h_acc_mm", 10);
  diag_pub_ = make_out<diagnostic_msgs::msg::DiagnosticArray>(
    *this, "diagnostics", "/low_level_diagnostics", 1);
  // BeamNG 17-vector: pos,rpy,vel,A,G,steer,wheelspeed — synced in ll_worker.
  control_state_pub_ = make_out<std_msgs::msg::Float64MultiArray>(
    *this, "control_state", "~/control_state", rclcpp::SensorDataQoS());

  vision_sub_ = make_in<nav_msgs::msg::Odometry>(
    *this, "vslam_odometry", vision_odom_topic_, rclcpp::SensorDataQoS(),
    std::bind(&HoundFcuControlModularNode::vision_cb, this, std::placeholders::_1));
  if (!lio_odom_topic_.empty()) {
    lio_sub_ = make_in<nav_msgs::msg::Odometry>(
      *this, "lio_odometry", lio_odom_topic_, rclcpp::SensorDataQoS(),
      std::bind(&HoundFcuControlModularNode::lio_cb, this, std::placeholders::_1));
  }
  play_tune_sub_ = make_in<std_msgs::msg::String>(
    *this, "play_tune", "~/play_tune", 10,
    std::bind(&HoundFcuControlModularNode::play_tune_cb, this, std::placeholders::_1));

  MavlinkBridge::Config bridge_cfg;
  bridge_cfg.fcu_url = fcu_url_;
  bridge_cfg.gcs_url = gcs_url_;
  bridge_cfg.gcs_block_stream_requests = gcs_block_stream_requests_;
  bridge_cfg.gcs_throttle_hz = gcs_throttle_hz_;
  bridge_cfg.gcs_throttle_msgids = gcs_throttle_msgids_;
  bridge_cfg.send_vision_to_fcu = send_vision_to_fcu_;
  bridge_cfg.publish_raw = publish_raw_;
  bridge_cfg.fcu_params = fcu_params_;
  bridge_cfg.system_id = system_id_;
  bridge_cfg.component_id = component_id_;
  bridge_cfg.target_system = target_system_;
  bridge_cfg.target_component = target_component_;

  bridge_ = std::make_unique<MavlinkBridge>(
    bridge_cfg, get_logger(), get_clock());
  bridge_->start(bus_);

  if (enable_ekf_) {
    EkfRunner::Config ekf_cfg;
    ekf_cfg.enable_baro = enable_baro_;
    ekf_cfg.enable_mag = enable_mag_;
    ekf_cfg.enable_gps = enable_gps_;
    ekf_cfg.fuse_mag = fuse_mag_;
    ekf_cfg.fuse_gps = fuse_gps_;
    ekf_cfg.ekf_odom_hz = ekf_odom_hz_;
    ekf_cfg.mag_max_hz = mag_max_hz_;
    ekf_cfg.baro_max_hz = baro_max_hz_;
    ekf_cfg.gps_pos_delay_ms = gps_pos_delay_ms_;
    ekf_cfg.gps_vel_delay_ms = gps_vel_delay_ms_;
    ekf_cfg.vslam_pos_delay_ms = vslam_pos_delay_ms_;
    ekf_cfg.vslam_vel_delay_ms = vslam_vel_delay_ms_;
    ekf_cfg.vslam_yaw_delay_ms = vslam_yaw_delay_ms_;
    ekf_cfg.fuse_lio = !lio_odom_topic_.empty();
    ekf_cfg.baro_delay_ms = baro_delay_ms_;
    ekf_cfg.mag_delay_ms = mag_delay_ms_;
    ekf_cfg.baro_sigma_m = static_cast<float>(baro_sigma_m_);
    ekf_cfg.vslam_pos_sigma_m = static_cast<float>(vslam_pos_sigma_m_);
    ekf_cfg.vslam_yaw_sigma_rad = static_cast<float>(vslam_yaw_sigma_rad_);
    ekf_cfg.vslam_vel_sigma_mps = static_cast<float>(vslam_vel_sigma_mps_);
    ekf_cfg.mag_sigma = static_cast<float>(mag_sigma_);
    ekf_cfg.mag_interference_gain = static_cast<float>(mag_interference_gain_);
    ekf_cfg.ext_nav_align = ext_nav_align_;
    ekf_cfg.ext_nav_sticky_gate_nsigma = static_cast<float>(ext_nav_sticky_gate_nsigma_);
    ekf_cfg.ext_nav_origin_lat = ext_nav_origin_lat_;
    ekf_cfg.ext_nav_origin_lon = ext_nav_origin_lon_;
    ekf_cfg.ext_nav_origin_hgt = ext_nav_origin_hgt_;
    ekf_cfg.odom_frame = ekf_odom_frame_;
    ekf_cfg.base_frame = ekf_base_frame_;
    ekf_cfg.ekf_cpu = ekf_cpu_;

    if (publish_ekf_tf_) {
      tf_broadcaster_ = std::make_unique<TfOut>(*this, false);
    }
    ekf_runner_ = std::make_unique<EkfRunner>(get_logger());
    ekf_runner_->start(
      bus_, ekf_cfg,
      [this](const nav_msgs::msg::Odometry & odom) {
        ekf_odom_pub_->publish(odom);
        if (!tf_broadcaster_) {
          return;
        }
        geometry_msgs::msg::TransformStamped tf;
        tf.header = odom.header;
        tf.child_frame_id = odom.child_frame_id;
        tf.transform.translation.x = odom.pose.pose.position.x;
        tf.transform.translation.y = odom.pose.pose.position.y;
        tf.transform.translation.z = odom.pose.pose.position.z;
        tf.transform.rotation = odom.pose.pose.orientation;
        tf_broadcaster_->sendTransform(tf);
      },
      [this](const sensor_msgs::msg::NavSatFix & fix) {fused_gps_pub_->publish(fix);});
    ekf_reset_sub_ = make_in<std_msgs::msg::Empty>(
      *this, "ekf_reset", ekf_reset_topic_, 1,
      std::bind(&HoundFcuControlModularNode::ekf_reset_cb, this, std::placeholders::_1));
  }

  if (enable_ll_) {
    auto entry = LlControllerRegistry::create(ll_controller_name_, *this, *bridge_);
    ll_controller_ = std::move(entry.controller);
    entry.setup_subscriptions(*this);
    ll_runner_ = std::make_unique<LlRunner>(get_logger());
    ll_runner_->start(
      bus_, *ll_controller_, ll_cpu_,
      [this](const diagnostic_msgs::msg::DiagnosticArray & dia) {
        diag_pub_->publish(dia);
      });
  }

  if (vesc_enabled_) {
    vesc_pub_ = make_out<vesc_msgs::msg::VescStateStamped>(
    *this, "vesc", "/sensors/core", rclcpp::SensorDataQoS());
    VescRunner::Config vesc_cfg;
    vesc_cfg.port = vesc_port_;
    vesc_cfg.telemetry_hz = vesc_telemetry_hz_;
    vesc_runner_ = std::make_unique<VescRunner>(get_logger());
    vesc_runner_->start(bus_, vesc_cfg);
  }

  if (ntrip_enabled_) {
    rtcm_pub_ = make_out<std_msgs::msg::UInt8MultiArray>(
    *this, "rtcm", ntrip_rtcm_topic_, rclcpp::SensorDataQoS());
    ntrip_runner_ = std::make_unique<NtripRunner>(get_logger());
    ntrip_runner_->start(bus_, ntrip_cfg_);
  }

  const auto edge_period = std::chrono::duration<double>(1.0 / std::max(1.0, ros_publish_hz_));
  edge_timer_ = create_wall_timer(
    std::chrono::duration_cast<std::chrono::nanoseconds>(edge_period),
    std::bind(&HoundFcuControlModularNode::ros_edge_timer, this));
  hb_timer_ = create_wall_timer(
    std::chrono::seconds(1),
    [this]() {bridge_->send_heartbeat();});
  boot_timer_ = create_wall_timer(
    std::chrono::seconds(2),
    [this]() {
      if (bridge_->fcu_seen() && !bridge_->boot_done()) {
        bridge_->boot_configure();
      }
    });

  health_ = std::make_unique<HealthPublisher>(*this, "fcu", [this] {return health_text();});

  aux_running_.store(true);
  aux_thread_ = std::thread([this]() {aux_loop();});

  RCLCPP_INFO(
    get_logger(),
    "hound_fcu_control (modular) up: fcu=%s gcs=%s ekf=%d ll=%d controller=%s "
    "vesc=%d ntrip=%d ros_hz=%.1f aux_hz=%.1f align=%s ekf_pose=%s ekf_odom_hz=%d tf=%s→%s",
    fcu_url_.c_str(), gcs_url_.empty() ? "(none)" : gcs_url_.c_str(),
    static_cast<int>(enable_ekf_), static_cast<int>(enable_ll_),
    ll_controller_name_.c_str(), static_cast<int>(vesc_enabled_),
    static_cast<int>(ntrip_enabled_),
    ros_publish_hz_, aux_publish_hz_,
    ext_nav_align_.c_str(),
    lio_odom_topic_.empty() ? vision_odom_topic_.c_str() : lio_odom_topic_.c_str(), ekf_odom_hz_,
    publish_ekf_tf_ ? ekf_odom_frame_.c_str() : "(off)",
    publish_ekf_tf_ ? ekf_base_frame_.c_str() : "");
}

HoundFcuControlModularNode::~HoundFcuControlModularNode()
{
  if (ll_runner_) {
    ll_runner_->stop();  // first: the threads below can take seconds to join
  }
  aux_running_.store(false);
  if (aux_thread_.joinable()) {
    aux_thread_.join();
  }
  if (ntrip_runner_) {
    ntrip_runner_->stop();
  }
  if (vesc_runner_) {
    vesc_runner_->stop();
  }
  {
    std::lock_guard<std::mutex> lock(ekf_lifecycle_mutex_);
    if (ekf_runner_) {
      ekf_runner_->stop();
    }
  }
  bus_.imu.cv.notify_all();
  if (bridge_) {
    bridge_->stop();
  }
}

std::string HoundFcuControlModularNode::health_text()
{
  if (!bridge_->fcu_seen()) {
    return "no message from the FCU on " + fcu_url_;
  }
  std::string text;
  const auto add = [&text](const std::string & s) {
      if (!s.empty()) {
        text += (text.empty() ? "" : "; ") + s;
      }
    };
  EkfNavSample nav;
  if (enable_ekf_ && !bus_.ekf_nav.copy_latest(nav)) {
    add("EKF not initialized");
  }
  if (ll_controller_) {
    add(ll_controller_->health());
  }
  return text;
}

void HoundFcuControlModularNode::declare_params()
{
  fcu_url_ = declare_parameter<std::string>("fcu_url", "/dev/ttyACM1:921600");
  gcs_url_ = declare_parameter<std::string>("gcs_url", "");
  ros_publish_hz_ = declare_parameter<double>("ros_publish_hz", 50.0);
  aux_publish_hz_ = declare_parameter<double>("aux_publish_hz", 10.0);
  gcs_block_stream_requests_ = declare_parameter<bool>("gcs_block_stream_requests", true);
  gcs_throttle_hz_ = declare_parameter<double>("gcs_throttle_hz", 10.0);
  gcs_throttle_msgids_ = declare_parameter<std::vector<int64_t>>(
    "gcs_throttle_msgids", {26, 30, 31, 32, 33, 65});
  send_vision_to_fcu_ = declare_parameter<bool>("send_vision_to_fcu", true);
  // Every MAVLink packet from the FCU on the dora output "mavlink", for recording.
  publish_raw_ = declare_parameter<bool>("publish_raw", false);
  if (publish_raw_ && !started_by_dora()) {
    RCLCPP_WARN(get_logger(), "publish_raw works only inside a dora dataflow: no raw MAVLink");
    publish_raw_ = false;
  }
  enable_ekf_ = declare_parameter<bool>("enable_ekf", true);
  enable_ll_ = declare_parameter<bool>("enable_ll", true);
  enable_baro_ = declare_parameter<bool>("enable_baro", true);
  enable_mag_ = declare_parameter<bool>("enable_mag", true);
  enable_gps_ = declare_parameter<bool>("enable_gps", true);
  fuse_mag_ = declare_parameter<bool>("fuse_mag", true);
  fuse_gps_ = declare_parameter<bool>("fuse_gps", false);
  ekf_odom_hz_ = declare_parameter<int>("ekf_odom_hz", 50);
  {
    static constexpr int kAllowed[] = {200, 100, 50, 25, 10};
    bool ok = false;
    for (int a : kAllowed) {
      if (ekf_odom_hz_ == a) {
        ok = true;
        break;
      }
    }
    if (!ok) {
      RCLCPP_WARN(
        get_logger(),
        "ekf_odom_hz=%d not in {200,100,50,25,10}; using 50", ekf_odom_hz_);
      ekf_odom_hz_ = 50;
    }
  }
  mag_max_hz_ = declare_parameter<double>("mag_max_hz", 20.0);
  baro_max_hz_ = declare_parameter<double>("baro_max_hz", 20.0);
  baro_sigma_m_ = declare_parameter<double>("baro_sigma_m", 1.0);
  vslam_pos_sigma_m_ = declare_parameter<double>("vslam_pos_sigma_m", 0.1);
  vslam_yaw_sigma_rad_ = declare_parameter<double>("vslam_yaw_sigma_rad", 0.1);
  vslam_vel_sigma_mps_ = declare_parameter<double>("vslam_vel_sigma_mps", 0.2);
  mag_sigma_ = declare_parameter<double>("mag_sigma", 0.5);
  mag_interference_gain_ = declare_parameter<double>("mag_interference_gain", 0.0);
  gps_pos_delay_ms_ = static_cast<uint32_t>(
    declare_parameter<int64_t>("delays.gps_pos_ms", 200));
  gps_vel_delay_ms_ = static_cast<uint32_t>(
    declare_parameter<int64_t>("delays.gps_vel_ms", 200));
  vslam_pos_delay_ms_ = static_cast<uint32_t>(
    declare_parameter<int64_t>("delays.vslam_pos_ms", 100));
  vslam_vel_delay_ms_ = static_cast<uint32_t>(
    declare_parameter<int64_t>("delays.vslam_vel_ms", 100));
  vslam_yaw_delay_ms_ = static_cast<uint32_t>(
    declare_parameter<int64_t>("delays.vslam_yaw_ms", 100));
  baro_delay_ms_ = static_cast<uint32_t>(
    declare_parameter<int64_t>("delays.baro_ms", 50));
  mag_delay_ms_ = static_cast<uint32_t>(
    declare_parameter<int64_t>("delays.mag_ms", 25));
  ext_nav_align_ = declare_parameter<std::string>("ext_nav_align", "gps_compass");
  if (ext_nav_align_ != "gps_compass" && ext_nav_align_ != "lidar_icp") {
    RCLCPP_WARN(
      get_logger(), "ext_nav_align=%s unknown; using gps_compass",
      ext_nav_align_.c_str());
    ext_nav_align_ = "gps_compass";
  }
  ext_nav_sticky_gate_nsigma_ = declare_parameter<double>(
    "ext_nav_sticky_gate_nsigma", 5.0);
  vision_odom_topic_ = declare_parameter<std::string>(
    "vision_odom_topic", "/visual_slam/tracking/odometry");
  // The EKF's pose source. Empty (no lidar): the pose comes from vision_odom_topic instead.
  lio_odom_topic_ = declare_parameter<std::string>("lio_odom_topic", "/lidar_inertial/odom");
  ekf_odom_topic_ = declare_parameter<std::string>("ekf_odom_topic", "ekf/odometry");
  ekf_reset_topic_ = declare_parameter<std::string>("ekf_reset_topic", "~/ekf_reset");
  publish_ekf_tf_ = declare_parameter<bool>("publish_ekf_tf", true);
  ekf_odom_frame_ = declare_parameter<std::string>("ekf_odom_frame", "odom");
  ekf_base_frame_ = declare_parameter<std::string>("ekf_base_frame", "base_link");
  ext_nav_origin_lat_ = declare_parameter<double>("ext_nav_origin.lat", 37.8715);
  ext_nav_origin_lon_ = declare_parameter<double>("ext_nav_origin.lon", -122.2730);
  ext_nav_origin_hgt_ = declare_parameter<double>("ext_nav_origin.hgt", 0.0);
  ekf_cpu_ = declare_parameter<int>("ekf_cpu", 2);
  ll_cpu_ = declare_parameter<int>("ll_cpu", 3);
  system_id_ = static_cast<uint8_t>(declare_parameter<int>("system_id", 255));
  component_id_ = static_cast<uint8_t>(declare_parameter<int>("component_id", 191));
  target_system_ = static_cast<uint8_t>(declare_parameter<int>("target_system", 1));
  target_component_ = static_cast<uint8_t>(declare_parameter<int>("target_component", 1));
  ll_controller_name_ = declare_parameter<std::string>("ll_controller", "ackermann");
  vesc_enabled_ = declare_parameter<bool>("vesc_enabled", false);
  vesc_port_ = declare_parameter<std::string>("vesc_port", "/dev/ttyACM0");
  vesc_telemetry_hz_ = declare_parameter<double>("vesc_telemetry_hz", 200.0);
  ntrip_enabled_ = declare_parameter<bool>("ntrip_enabled", false);
  ntrip_cfg_.server = declare_parameter<std::string>("ntrip_server", "");
  ntrip_cfg_.user = declare_parameter<std::string>("ntrip_user", "");
  ntrip_cfg_.password = declare_parameter<std::string>("ntrip_password", "");
  ntrip_cfg_.mountpoint = declare_parameter<std::string>("ntrip_mountpoint", "");
  ntrip_cfg_.gga = declare_parameter<std::string>("ntrip_gga", "bus");
  ntrip_cfg_.static_gga = declare_parameter<std::string>("ntrip_static_gga", "");
  ntrip_cfg_.gga_period_s = declare_parameter<double>("ntrip_gga_period_s", 10.0);
  ntrip_cfg_.reconnect_s = declare_parameter<double>("ntrip_reconnect_s", 2.0);
  ntrip_rtcm_topic_ = declare_parameter<std::string>("ntrip_rtcm_topic", "~/rtcm");
  ntrip_cfg_.origin_lat = ext_nav_origin_lat_;
  ntrip_cfg_.origin_lon = ext_nav_origin_lon_;
  ntrip_cfg_.origin_alt = ext_nav_origin_hgt_;
  if (ntrip_cfg_.gga != "bus" && ntrip_cfg_.gga != "static" && ntrip_cfg_.gga != "none") {
    RCLCPP_WARN(
      get_logger(), "ntrip_gga=%s unknown; using bus", ntrip_cfg_.gga.c_str());
    ntrip_cfg_.gga = "bus";
  }

  const int sr0_extra1 = declare_parameter<int>("fcu_params.SR0_EXTRA1", 200);
  const int sr0_raw = declare_parameter<int>("fcu_params.SR0_RAW_SENS", 200);
  fcu_params_["SR0_EXTRA1"] = static_cast<double>(sr0_extra1);
  fcu_params_["SR0_RAW_SENS"] = static_cast<double>(sr0_raw);
}

namespace
{
ExtNavSample nav_sample(const nav_msgs::msg::Odometry & msg)
{
  ExtNavSample s;
  s.stamp = msg.header.stamp;
  const auto & p = msg.pose.pose.position;
  const auto & q = msg.pose.pose.orientation;
  const auto & v = msg.twist.twist.linear;
  s.pos_enu[0] = static_cast<float>(p.x);
  s.pos_enu[1] = static_cast<float>(p.y);
  s.pos_enu[2] = static_cast<float>(p.z);
  s.vel_body[0] = static_cast<float>(v.x);
  s.vel_body[1] = static_cast<float>(v.y);
  s.vel_body[2] = static_cast<float>(v.z);
  s.quat_wxyz[0] = static_cast<float>(q.w);
  s.quat_wxyz[1] = static_cast<float>(q.x);
  s.quat_wxyz[2] = static_cast<float>(q.y);
  s.quat_wxyz[3] = static_cast<float>(q.z);
  return s;
}
}  // namespace

void HoundFcuControlModularNode::lio_cb(const nav_msgs::msg::Odometry::SharedPtr msg)
{
  ExtNavSample s = nav_sample(*msg);
  s.pos_sigma_m = static_cast<float>(std::sqrt(msg->pose.covariance[0]));
  s.yaw_sigma_rad = static_cast<float>(std::sqrt(msg->pose.covariance[35]));
  if (!(s.pos_sigma_m > 0.0f && s.yaw_sigma_rad > 0.0f)) {
    RCLCPP_WARN_THROTTLE(
      get_logger(), *get_clock(), 5000, "%s has no pose covariance: not used", lio_odom_topic_.c_str());
    return;
  }
  bus_.lio.write(s);
}

void HoundFcuControlModularNode::vision_cb(const nav_msgs::msg::Odometry::SharedPtr msg)
{
  const int64_t stamp_ns = static_cast<int64_t>(msg->header.stamp.sec) * 1000000000LL +
    static_cast<int64_t>(msg->header.stamp.nanosec);
  if (stamp_ns == last_ext_nav_stamp_ns_) {
    return;
  }
  last_ext_nav_stamp_ns_ = stamp_ns;

  ExtNavSample s = nav_sample(*msg);
  const auto & c = msg->twist.covariance;
  if (c[0] > 0.0) {
    s.has_vel = true;
    s.vel_sigma_mps = static_cast<float>(vslam_vel_sigma(std::sqrt(0.5 * (c[0] + c[7]))));
  } else {
    // No covariance: recorded data, or the first frame after a loss, which has no velocity yet (exact zeros).
    s.has_vel = s.vel_body[0] != 0.0f || s.vel_body[1] != 0.0f || s.vel_body[2] != 0.0f;
  }
  bus_.ext_nav.write(s);
  bridge_->send_vision(s);
}

void HoundFcuControlModularNode::play_tune_cb(const std_msgs::msg::String::SharedPtr msg)
{
  if (!msg || msg->data.empty() || !bridge_) {
    return;
  }
  bridge_->send_play_tune(msg->data);
}

void HoundFcuControlModularNode::ekf_reset_cb(const std_msgs::msg::Empty::SharedPtr /*msg*/)
{
  std::lock_guard<std::mutex> lock(ekf_lifecycle_mutex_);
  if (!ekf_runner_) {
    return;
  }
  // Kill the worker thread (stack estimator_ekf goes with it) and relaunch —
  // same idea as stopping and ros-launching the EKF again.
  ekf_runner_->hard_restart(bus_);
}

nav_msgs::msg::Path HoundFcuControlModularNode::mission_to_path(
  const std::vector<MissionItem> & items) const
{
  nav_msgs::msg::Path path;
  path.header.stamp = now();
  path.header.frame_id = "map";
  path.poses.reserve(items.size());

  for (const auto & it : items) {
    if (it.command != kNavWaypoint && it.command != kNavSplineWaypoint) {
      continue;
    }
    geometry_msgs::msg::PoseStamped pose;
    pose.header = path.header;
    pose.pose.orientation.w = 1.0;

    if (is_global_frame(it.frame)) {
      double e = 0, n = 0, u = 0;
      wgs84_to_enu(
        it.x_lat, it.y_long, it.z_alt,
        ext_nav_origin_lat_, ext_nav_origin_lon_, ext_nav_origin_hgt_,
        e, n, u);
      pose.pose.position.x = e;
      pose.pose.position.y = n;
      pose.pose.position.z = u;
    } else {
      // Local frames: treat x/y/z as meters (ENU-ish local).
      pose.pose.position.x = it.x_lat;
      pose.pose.position.y = it.y_long;
      pose.pose.position.z = it.z_alt;
    }
    path.poses.push_back(pose);
  }
  return path;
}

nav_msgs::msg::Path HoundFcuControlModularNode::mission_to_gps_path(
  const std::vector<MissionItem> & items) const
{
  nav_msgs::msg::Path path;
  path.header.stamp = now();
  path.header.frame_id = "wgs84";
  path.poses.reserve(items.size());

  for (const auto & it : items) {
    if (it.command != kNavWaypoint && it.command != kNavSplineWaypoint) {
      continue;
    }
    if (!is_global_frame(it.frame)) {
      continue;
    }
    geometry_msgs::msg::PoseStamped pose;
    pose.header = path.header;
    pose.pose.orientation.w = 1.0;
    pose.pose.position.x = it.x_lat;
    pose.pose.position.y = it.y_long;
    pose.pose.position.z = it.z_alt;
    path.poses.push_back(pose);
  }
  return path;
}

void HoundFcuControlModularNode::aux_loop()
{
  const auto period = std::chrono::duration<double>(1.0 / std::max(1.0, aux_publish_hz_));
  while (aux_running_.load(std::memory_order_relaxed)) {
    const auto t0 = std::chrono::steady_clock::now();

    FcuStateSample state;
    if (bus_.state.copy_latest(state)) {
      std_msgs::msg::Bool m;
      m.data = state.armed;
      armed_pub_->publish(m);
    }

    RcSample rc;
    if (bus_.rc.copy_latest(rc)) {
      std_msgs::msg::UInt16MultiArray m;
      const size_t n = std::min<size_t>(rc.nchan, rc.channels.size());
      m.data.resize(n);
      for (size_t i = 0; i < n; ++i) {
        const float v = rc.channels[i];
        m.data[i] = static_cast<uint16_t>(
          std::clamp(v, 0.0f, 65535.0f));
      }
      rc_pub_->publish(m);
    }

    GpsSample gps;
    if (bus_.gps.copy_latest(gps)) {
      std_msgs::msg::UInt8 sats;
      sats.data = gps.satellites_visible;
      gps_sats_pub_->publish(sats);

      std_msgs::msg::UInt32 h_acc;
      const double mm = static_cast<double>(gps.eph_m) * 1000.0;
      h_acc.data = static_cast<uint32_t>(std::max(0.0, std::min(mm, 4.0e9)));
      gps_h_acc_pub_->publish(h_acc);
    }

    double jump_s = 0.0;
    if (bridge_ && bridge_->take_clock_reset(jump_s)) {
      diagnostic_msgs::msg::DiagnosticArray dia;
      dia.header.stamp = now();
      dia.status.resize(1);
      dia.status[0].name = "fcu_clock";
      dia.status[0].level = diagnostic_msgs::msg::DiagnosticStatus::WARN;
      dia.status[0].message =
        "FCU clock offset reset, jump " + std::to_string(jump_s) + " s (FCU reboot or host clock step)";
      diag_pub_->publish(dia);
    }

    std::vector<MissionItem> items;
    if (bridge_ && bridge_->take_mission(items)) {
      mission_pub_->publish(mission_to_path(items));
      mission_gps_pub_->publish(mission_to_gps_path(items));
    }

    const auto elapsed = std::chrono::steady_clock::now() - t0;
    hound_mapping::Timings::get().add("10 Hz sender", std::chrono::duration<double, std::milli>(elapsed).count());
    if (elapsed < period) {
      std::this_thread::sleep_for(period - elapsed);
    }
  }
}

void HoundFcuControlModularNode::ros_edge_timer()
{
  const hound_mapping::Timed timed("50 Hz sender");
  if (ntrip_enabled_ && bridge_) {
    std::vector<uint8_t> frame;
    int drained = 0;
    while (drained < 16 && bus_.rtcm.pop(frame)) {
      if (rtcm_pub_) {
        std_msgs::msg::UInt8MultiArray out;
        out.data = frame;
        rtcm_pub_->publish(out);
      }
      bridge_->send_gps_rtcm(frame.data(), frame.size());
      ++drained;
    }
  }

  ImuSample imu;
  if (bus_.imu.copy_latest(imu)) {
    sensor_msgs::msg::Imu m;
    m.header.stamp = imu.stamp;
    m.header.frame_id = "base_link";
    m.angular_velocity.x = imu.gx;
    m.angular_velocity.y = imu.gy;
    m.angular_velocity.z = imu.gz;
    m.linear_acceleration.x = imu.ax;
    m.linear_acceleration.y = imu.ay;
    m.linear_acceleration.z = imu.az;
    if (imu.has_orientation) {
      m.orientation.w = imu.qw;
      m.orientation.x = imu.qx;
      m.orientation.y = imu.qy;
      m.orientation.z = imu.qz;
    } else {
      m.orientation_covariance[0] = -1.0;
    }
    imu_pub_->publish(m);
  }

  MagSample mag;
  if (bus_.mag.copy_latest(mag)) {
    sensor_msgs::msg::MagneticField m;
    m.header.stamp = mag.stamp;
    m.header.frame_id = "base_link";
    m.magnetic_field.x = mag.mx;
    m.magnetic_field.y = mag.my;
    m.magnetic_field.z = mag.mz;
    mag_pub_->publish(m);
  }

  BaroSample baro;
  if (bus_.baro.copy_latest(baro)) {
    sensor_msgs::msg::FluidPressure m;
    m.header.stamp = baro.stamp;
    m.fluid_pressure = baro.pressure_pa;
    baro_pub_->publish(m);
  }

  GpsSample gps;
  if (bus_.gps.copy_latest(gps)) {
    sensor_msgs::msg::NavSatFix m;
    m.header.stamp = gps.stamp;
    m.header.frame_id = "gps";
    m.latitude = gps.lat_deg;
    m.longitude = gps.lon_deg;
    m.altitude = gps.alt_m;
    m.status.status = (gps.fix_type >= 3) ?
      sensor_msgs::msg::NavSatStatus::STATUS_FIX :
      sensor_msgs::msg::NavSatStatus::STATUS_NO_FIX;
    m.position_covariance[0] = gps.eph_m * gps.eph_m;
    m.position_covariance[4] = gps.eph_m * gps.eph_m;
    m.position_covariance[8] = gps.epv_m * gps.epv_m;
    m.position_covariance_type = sensor_msgs::msg::NavSatFix::COVARIANCE_TYPE_APPROXIMATED;
    gps_pub_->publish(m);

    std_msgs::msg::UInt8 ft;
    ft.data = gps.fix_type;
    gps_fix_type_pub_->publish(ft);
  }

  ApLocalPoseSample ap;
  if (bus_.ap_local.copy_latest(ap)) {
    nav_msgs::msg::Odometry o;
    o.header.stamp = ap.stamp;
    o.header.frame_id = "map";
    o.child_frame_id = "base_link";
    o.pose.pose.position.x = ap.x;
    o.pose.pose.position.y = ap.y;
    o.pose.pose.position.z = ap.z;
    o.pose.pose.orientation.w = ap.qw;
    o.pose.pose.orientation.x = ap.qx;
    o.pose.pose.orientation.y = ap.qy;
    o.pose.pose.orientation.z = ap.qz;
    o.twist.twist.linear.x = ap.vx;
    o.twist.twist.linear.y = ap.vy;
    o.twist.twist.linear.z = ap.vz;
    ap_odom_pub_->publish(o);
  }

  if (vesc_pub_) {
    VescSample vesc;
    if (bus_.vesc.copy_latest(vesc)) {
      vesc_msgs::msg::VescStateStamped m;
      m.header.stamp = vesc.stamp;
      m.state.voltage_input = vesc.voltage_input;
      m.state.temperature_pcb = vesc.temperature_pcb;
      m.state.current_motor = vesc.current_motor;
      m.state.current_input = vesc.current_input;
      m.state.speed = vesc.speed;
      m.state.duty_cycle = vesc.duty_cycle;
      m.state.charge_drawn = vesc.charge_drawn;
      m.state.charge_regen = vesc.charge_regen;
      m.state.energy_drawn = vesc.energy_drawn;
      m.state.energy_regen = vesc.energy_regen;
      m.state.displacement = vesc.displacement;
      m.state.distance_traveled = vesc.distance_traveled;
      m.state.fault_code = vesc.fault_code;
      vesc_pub_->publish(m);
    }
  }

  ControlStateSample cs;
  if (bus_.control_state.copy_latest(cs)) {
    std_msgs::msg::Float64MultiArray m;
    m.layout.dim.resize(1);
    m.layout.dim[0].label = "pos_rpy_vel_A_G_st_th";
    m.layout.dim[0].size = ControlStateSample::kDim;
    m.layout.dim[0].stride = ControlStateSample::kDim;
    m.layout.data_offset = 0;
    m.data.assign(cs.x.begin(), cs.x.end());
    control_state_pub_->publish(m);
  }
}

}  // namespace composite_sensing::fcu
