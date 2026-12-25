// mesh_pf as a dora node: src/mesh_pf_node.cpp with ROS replaced at the edges only.
//
// The localizer backends (MicpLBackend, ConstantTwistMeshPfBackend) and their raycasters are used unchanged, and the
// node logic below follows MeshPfNode line by line (same state machine, same defaults, same tf2 math: tf2::BufferCore
// for odom<-base lookups and tf2 LinearMath for the compositions). What changed:
//   ROS parameters        -> a params YAML ($MESH_PF_CONFIG; ROS params-file layout or flat keys, same names)
//   /livox/cloud          -> input "lidar"     (lidar_scan: stamp_ns, frame_id, points f32 [N,3], optional time f32 [N])
//   /tf odom<-base        -> input "odom"      (odometry: stamp_ns, pose f64 [7] = x y z qw qx qy qz), fed to the BufferCore
//   /tf(_static) map<-odom-> input "map_odom_tf" (transform: stamp_ns, pose [7], optional "static" bool, default true)
//   aruco trigger/hunting/map_odom -> inputs "trigger", "hunting" ({data: bool}), "map_odom" (pose [7])
//   ~/global_localization, ~/reset services -> inputs of the same names (any message)
//   /localization/mesh_pose -> output "mesh_pose" (pose_with_covariance: stamp_ns, frame_id, pose [7], covariance [36])
//   /tf_static map<-odom  -> output "map_odom" (transform: stamp_ns, parent, child, pose [7]); also kept in the node's
//                            own BufferCore, as the ROS node's listener receives its own /tf_static
//   (new) output "status"  one per cloud handled (lockstep for tests): stamp_ns, localized, published, mode, inliers, localize_ms
//   ros now() (sim time)  -> the newest stamp seen on "lidar" / "odom"
//   lookupTransform(..., timeout 0.05 s) -> a cloud waits (<= 50 ms wall, input "tick" drives the check) until odom
//                            reaches its stamp, then the same lookup / fall-back-to-latest as the ROS node.
// HOUND_DUMP_PARAMS=file writes every parameter read (key, value) at the end, for diffing against `ros2 param dump`.
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <limits>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <geometry_msgs/msg/transform_stamped.hpp>
#include <tf2/LinearMath/Quaternion.hpp>
#include <tf2/LinearMath/Transform.hpp>
#include <tf2/buffer_core.hpp>
#include <tf2/exceptions.hpp>

#include "composite_sensing/odom_steps.hpp"
#include "composite_sensing/map_odom_lowpass.hpp"
#include "composite_sensing/constant_twist_mesh_pf_backend.hpp"
#include "composite_sensing/mushr_pf_general_backend.hpp"
#include "composite_sensing/mushr_pf_params.hpp"
#include "composite_sensing/lidar_device.hpp"
#include "composite_sensing/mesh_localizer_backend.hpp"
#include "composite_sensing/micp_l_backend.hpp"
#include "dora_msg.hpp"

namespace dm = hound_mapping::dora_msg;

namespace composite_sensing
{
namespace
{
using Clock = std::chrono::steady_clock;

// ------------------------------------------------------------------------------------------------ logging
void logf(const char * level, const char * fmt, ...)
{
  std::fprintf(stderr, "[%s] [mesh_pf] ", level);
  va_list ap;
  va_start(ap, fmt);
  std::vfprintf(stderr, fmt, ap);
  va_end(ap);
  std::fprintf(stderr, "\n");
  std::fflush(stderr);
}
#define LOG_INFO(...) logf("INFO", __VA_ARGS__)
#define LOG_WARN(...) logf("WARN", __VA_ARGS__)
#define LOG_ERROR(...) logf("ERROR", __VA_ARGS__)

/** RCLCPP_*_THROTTLE stand-in (wall clock). */
struct Throttle
{
  Clock::time_point last{};
  bool ok(double period_ms)
  {
    const auto t = Clock::now();
    if (last.time_since_epoch().count() != 0 &&
      std::chrono::duration<double, std::milli>(t - last).count() < period_ms)
    {
      return false;
    }
    last = t;
    return true;
  }
};

// ------------------------------------------------------------------------------------------------ params
/** Flattened YAML: nested maps become dotted keys ("init_bb.xmin"). A "ros__parameters" map is unwrapped. */
class Params
{
public:
  explicit Params(const std::string & path)
  {
    if (!path.empty()) {
      flatten(unwrap(YAML::LoadFile(path)), "");
    }
  }
  double d(const std::string & k, double def) const
  {
    auto it = scalars_.find(k);
    const double v = it == scalars_.end() ? def : std::stod(it->second);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.17g", v);
    used_[k] = buf;
    return v;
  }
  int i(const std::string & k, int def) const
  {
    auto it = scalars_.find(k);
    const int v = it == scalars_.end() ? def : static_cast<int>(std::stoll(it->second));
    used_[k] = std::to_string(v);
    return v;
  }
  bool b(const std::string & k, bool def) const
  {
    auto it = scalars_.find(k);
    const bool v = it == scalars_.end() ? def :
      (it->second == "true" || it->second == "True" || it->second == "1");
    used_[k] = v ? "true" : "false";
    return v;
  }
  std::string s(const std::string & k, const std::string & def) const
  {
    auto it = scalars_.find(k);
    const std::string v = it == scalars_.end() ? def : it->second;
    used_[k] = v;
    return v;
  }
  void dump_used(const std::string & path) const
  {
    std::ofstream o(path);
    for (const auto & kv : used_) {
      o << kv.first << "\t" << kv.second << "\n";
    }
  }

private:
  static YAML::Node unwrap(const YAML::Node & n)
  {
    YAML::Node f = find(n);
    return f.IsDefined() ? f : n;
  }
  static YAML::Node find(const YAML::Node & n)
  {
    if (!n.IsMap()) {
      return YAML::Node(YAML::NodeType::Undefined);
    }
    if (n["ros__parameters"]) {
      return n["ros__parameters"];
    }
    for (auto it = n.begin(); it != n.end(); ++it) {
      YAML::Node r = find(it->second);
      if (r.IsDefined()) {
        return r;
      }
    }
    return YAML::Node(YAML::NodeType::Undefined);
  }
  void flatten(const YAML::Node & n, const std::string & prefix)
  {
    for (auto it = n.begin(); it != n.end(); ++it) {
      const std::string key = prefix + it->first.as<std::string>();
      if (it->second.IsMap()) {
        flatten(it->second, key + ".");
      } else if (it->second.IsScalar()) {
        scalars_[key] = it->second.as<std::string>();
      }
    }
  }
  std::map<std::string, std::string> scalars_;
  mutable std::map<std::string, std::string> used_;
};

// ------------------------------------------------------------------------------------------------ helpers
using TransformStamped = geometry_msgs::msg::TransformStamped;

tf2::TimePoint tp(int64_t ns) {return tf2::TimePoint(std::chrono::nanoseconds(ns));}

void set_stamp(TransformStamped & ts, int64_t ns)
{
  ts.header.stamp.sec = static_cast<int32_t>(ns / 1000000000LL);
  ts.header.stamp.nanosec = static_cast<uint32_t>(ns % 1000000000LL);
}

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

/** pointcloud_to_lidar_frame of the ROS node, from a dora lidar_scan (points kept as sent, NaNs included). */
bool scan_to_lidar_frame(const dm::View & body, LidarFrame & out)
{
  out.points.clear();
  out.frame_id = body.has("frame_id") ? body["frame_id"].str() : "";
  out.timestamp_ns = body["stamp_ns"].i64();
  const dm::Nd pts = body["points"].nd();
  if (pts.dtype != "<f4" || pts.shape.size() != 2 || pts.shape[1] != 3) {
    return false;
  }
  const size_t n = static_cast<size_t>(pts.shape[0]);
  if (n == 0) {
    return false;
  }
  const float * p = pts.as<float>();
  std::optional<dm::Nd> inten, tim;
  if (body.has("intensity")) {inten = body["intensity"].nd();}
  if (body.has("time")) {tim = body["time"].nd();}
  const bool has_i = inten && inten->dtype == "<f4" && inten->count() == n;
  const bool has_t = tim && tim->dtype == "<f4" && tim->count() == n;
  out.points.reserve(n);
  for (size_t k = 0; k < n; ++k) {
    LidarPoint q;
    q.x = p[3 * k];
    q.y = p[3 * k + 1];
    q.z = p[3 * k + 2];
    if (has_i) {q.intensity = inten->as<float>()[k];}
    if (has_t) {q.time_offset_s = tim->as<float>()[k];}
    out.points.push_back(q);
  }
  return !out.points.empty();
}

/** pose [7] = x y z qw qx qy qz -> tf2::Transform (quaternion as given, like the ROS message path). */
tf2::Transform pose7_to_tf(const dm::Nd & nd)
{
  if (nd.dtype != "<f8" || nd.count() != 7) {
    throw dm::Error("pose: expected f64 [7] (x y z qw qx qy qz)");
  }
  const double * v = nd.as<double>();
  return tf2::Transform(tf2::Quaternion(v[4], v[5], v[6], v[3]), tf2::Vector3(v[0], v[1], v[2]));
}

TransformStamped pose7_to_ts(
  const dm::Nd & nd, const std::string & parent, const std::string & child, int64_t ns)
{
  if (nd.dtype != "<f8" || nd.count() != 7) {
    throw dm::Error("pose: expected f64 [7] (x y z qw qx qy qz)");
  }
  const double * v = nd.as<double>();
  TransformStamped ts;
  set_stamp(ts, ns);
  ts.header.frame_id = parent;
  ts.child_frame_id = child;
  ts.transform.translation.x = v[0];
  ts.transform.translation.y = v[1];
  ts.transform.translation.z = v[2];
  ts.transform.rotation.w = v[3];
  ts.transform.rotation.x = v[4];
  ts.transform.rotation.y = v[5];
  ts.transform.rotation.z = v[6];
  return ts;
}

tf2::Transform stamped_to_tf(const TransformStamped & ts)
{
  const auto & t = ts.transform;
  return tf2::Transform(
    tf2::Quaternion(t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w),
    tf2::Vector3(t.translation.x, t.translation.y, t.translation.z));
}

/** lookup_tf of the ROS node without the 50 ms wait (the caller holds the cloud until odom reaches its stamp). */
bool lookup_tf(
  tf2::BufferCore & buf, const std::string & parent, const std::string & child, int64_t stamp_ns,
  TransformStamped & out)
{
  try {
    out = buf.lookupTransform(parent, child, tp(stamp_ns));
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

// ------------------------------------------------------------------------------------------------ node
class MeshPfDoraNode
{
public:
  MeshPfDoraNode(const Params & P, dm::Node * io)
  : P_(P), io_(io)
  {
    declare_params();
    if (map_file_.empty()) {
      throw std::runtime_error("mesh_pf: map_file is required");
    }

    if (tracking_backend_ == "micp") {
      ensure_micp();
      active_ = micp_.get();
    } else {
      ensure_pf();
      active_ = pf_.get();
    }
    if (global_init_on_start_ && !init_from_tf_ && !wait_for_aruco_hunt_) {
      ensure_pf();
      pf_->global_init();
      active_ = pf_.get();
      seeded_ = true;
    }

    if (init_from_tf_ && init_tf_child_.empty()) {
      init_tf_child_ = odom_frame_;
    }
    if (wait_for_aruco_hunt_ || init_from_tf_) {
      seeded_ = false;
    }
    if (wait_for_aruco_hunt_) {
      waiting_for_hunt_ = true;
      if (active_) {
        active_->reset();
      }
    }

    if (publish_tf_ || init_from_tf_ || tracking_use_odom_tf_ || wait_for_aruco_hunt_) {
      tf_buffer_ = std::make_unique<tf2::BufferCore>();
    }

    const std::string ray_name = micp_
      ? micp_->raycast_backend_used()
      : (pf_ ? pf_->raycast_backend_used() : "?");
    const size_t tris = micp_
      ? micp_->triangle_count()
      : (pf_ ? pf_->triangle_count() : 0ul);
    const std::string seed_note = init_from_tf_
      ? (" seed=" + init_tf_parent_ + "←" + init_tf_child_)
      : "";
    LOG_INFO(
      "mesh_pf up (dora): map=%s hz=%.1f tracking_backend=%s "
      "particles=%d tracking=%d backend=%s triangles=%zu tf=%s→%s%s%s "
      "odom_tf=%s motion=%s%s",
      map_file_.c_str(),
      localize_hz_, tracking_backend_.c_str(),
      num_particles_, tracking_particles_,
      ray_name.c_str(), tris,
      map_frame_.c_str(), odom_frame_.c_str(),
      publish_tf_ ? " map_odom" : " (off)",
      seed_note.c_str(),
      tracking_use_odom_tf_ ? "on" : "off",
      tracking_motion_.c_str(),
      wait_for_aruco_hunt_ ? " wait_aruco" : "");
    if (tracking_motion_ == "still") {
      LOG_WARN(
        "mesh_pf: tracking_motion=still — motion prior Δ=0, sample around "
        "last pose (process noise only). odom not used as a prior.");
    }
    if (debug_odom_drift_) {
      warn_debug_odom_drift();
    }
  }

  // ---------------------------------------------------------------------------------------------- dora edges
  void on_input(const std::string & id, const dm::Message & msg)
  {
    const dm::View & b = msg.body;
    if (id == "odom") {
      const int64_t ns = b["stamp_ns"].i64();
      if (tf_buffer_) {
        tf_buffer_->setTransform(
          pose7_to_ts(b["pose"].nd(), odom_frame_, base_frame_, ns), "dora", false);
      }
      // The PF steps through every odom message; a gap means dropped samples (dora queue_size default 10 at
      // 200 Hz): set the odom input's queue_size to 1000 in the dataflow.
      if (latest_odom_ns_ > 0 && ns - latest_odom_ns_ > 50'000'000 && thr_odom_gap_.ok(5000)) {
        LOG_WARN(
          "mesh_pf: odom gap %.1f ms (dropped odom? set the odom input queue_size to 1000)",
          (ns - latest_odom_ns_) * 1e-6);
      }
      odom_stamps_.push(ns);
      latest_odom_ns_ = std::max(latest_odom_ns_, ns);
      have_odom_ = true;
      bump_now(ns);
      drain_pending(false);
    } else if (id == "lidar") {
      if (pending_) {           // a newer cloud: the older one has waited long enough
        drain_pending(true);
      }
      bump_now(b["stamp_ns"].i64());
      pending_ = msg;
      pending_since_ = Clock::now();
      drain_pending(false);
    } else if (id == "map_odom_tf") {
      if (tf_buffer_) {
        const bool is_static = b.has("static") ? b["static"].boolean() : true;
        const int64_t ns = b.has("stamp_ns") ? b["stamp_ns"].i64() : 0;
        tf_buffer_->setTransform(
          pose7_to_ts(b["pose"].nd(), init_tf_parent_, init_tf_child_, is_static ? 0 : ns),
          "dora", is_static);
      }
    } else if (id == "map_odom" || id == "hunting" || id == "trigger") {
      if (!wait_for_aruco_hunt_) {   // ROS subscribes to these three only when wait_for_aruco_hunt
        return;
      }
      if (id == "map_odom") {
        on_map_odom_pose(pose7_to_tf(b["pose"].nd()));
      } else if (id == "hunting") {
        on_hunting(b["data"].boolean());
      } else {
        reset_wait();
      }
    } else if (id == "global_localization") {
      ensure_pf();
      pf_->global_init();
      active_ = pf_.get();
      seeded_ = true;
      waiting_for_hunt_ = false;
      ready_to_seed_ = false;
      saw_hunt_ = false;
      have_last_odom_ = false;
      map_odom_lp_.reset();
      LOG_INFO("mesh_pf: global_init() (particle filter)");
    } else if (id == "reset") {
      reset_wait();
    } else if (id == "tick") {
      drain_pending(false);
    }
  }

  void finish() {drain_pending(true);}

private:
  void bump_now(int64_t ns) {now_ns_ = std::max(now_ns_, ns);}

  /** Hold a cloud until odom reaches its stamp (ROS: lookupTransform timeout 0.05 s), then run the ROS callback. */
  void drain_pending(bool force)
  {
    if (!pending_) {
      return;
    }
    const int64_t ns = pending_->body["stamp_ns"].i64();
    const bool odom_ready = !tf_buffer_ || !have_odom_ || latest_odom_ns_ >= ns;
    const double waited_ms =
      std::chrono::duration<double, std::milli>(Clock::now() - pending_since_).count();
    if (!force && !odom_ready && waited_ms < 50.0) {
      return;
    }
    dm::Message m = std::move(*pending_);
    pending_.reset();
    st_ = Status{};
    particles_buf_.clear();
    cloud_callback(m.body);
    if (debug_particles_n_ > 0 && !particles_buf_.empty()) {   // debug viz only; off in live dataflows
      const int64_t np = static_cast<int64_t>(particles_buf_.size() / 4);
      io_->send(
        "particles", dm::encode(
          "mesh_pf_particles", {
            {"stamp_ns", dm::arr_i64(m.body["stamp_ns"].i64())},
            {"xyzyaw", dm::arr_nd(particles_buf_.data(), particles_buf_.size() * sizeof(float), {np, 4}, "<f4")}}));
    }
    io_->send(
      "status", dm::encode(
        "mesh_pf_status", {
          {"stamp_ns", dm::arr_i64(m.body["stamp_ns"].i64())},
          {"localized", dm::arr_bool(st_.localized)},
          {"published", dm::arr_bool(st_.published)},
          {"mode", dm::arr_str(st_.mode)},
          {"inliers", dm::arr_i64(static_cast<int64_t>(st_.inliers))},
          {"localize_ms", dm::arr_f64(st_.localize_ms)},
          {"h_eig", dm::arr_nd(st_.h_eig.data(), sizeof(st_.h_eig), {6}, "<f8")},
          {"h_weak", dm::arr_nd(st_.h_weak.data(), sizeof(st_.h_weak), {6}, "<f8")},
          {"lever_m", dm::arr_f64(st_.lever_m)},
          {"select_ms", dm::arr_f64(st_.select_ms)},
          {"conf", dm::arr_f64(st_.conf)},
          {"reloc", dm::arr_f64(st_.reloc ? 1.0 : 0.0)},
          {"motion_ms", dm::arr_f64(st_.motion_ms)},
          {"sensor_ms", dm::arr_f64(st_.sensor_ms)},
          {"resample_ms", dm::arr_f64(st_.resample_ms)}}));
  }

  // ---------------------------------------------------------------------------------------------- MeshPfNode logic
  MeshLocalizerConfig fill_localizer_config() const
  {
    MeshLocalizerConfig mcfg;
    mcfg.map_file = map_file_;
    mcfg.map_frame = map_frame_;
    mcfg.base_frame = base_frame_;
    mcfg.t_base_lidar = {t_x_, t_y_, t_z_};
    mcfg.q_base_lidar = {q_x_, q_y_, q_z_, q_w_};
    mcfg.num_particles = num_particles_;
    mcfg.tracking_particles = tracking_particles_;
    mcfg.beam_samples = beam_samples_;
    mcfg.max_ray_range_m = max_ray_range_m_;
    mcfg.localize_hz = localize_hz_;
    mcfg.global_init_on_start = false;
    mcfg.init_bb = init_bb_;
    mcfg.init_roll = init_roll_;
    mcfg.init_pitch = init_pitch_;
    mcfg.init_yaw = init_yaw_;
    mcfg.still_trans_noise_m = still_trans_noise_m_;
    mcfg.still_rp_noise_rad = still_rp_noise_rad_;
    mcfg.still_yaw_noise_rad = still_yaw_noise_rad_;
    mcfg.dist_noise_gain = dist_noise_gain_;
    mcfg.rot_rp_noise_gain = rot_rp_noise_gain_;
    mcfg.rot_yaw_noise_gain = rot_yaw_noise_gain_;
    mcfg.tracking_still_trans_noise_m = tracking_still_trans_noise_m_;
    mcfg.tracking_still_rp_noise_rad = tracking_still_rp_noise_rad_;
    mcfg.tracking_still_yaw_noise_rad = tracking_still_yaw_noise_rad_;
    mcfg.tracking_dist_noise_gain = tracking_dist_noise_gain_;
    mcfg.tracking_rot_rp_noise_gain = tracking_rot_rp_noise_gain_;
    mcfg.tracking_rot_yaw_noise_gain = tracking_rot_yaw_noise_gain_;
    mcfg.tracking_motion = tracking_motion_;
    mcfg.raycast_backend = raycast_backend_;
    mcfg.tracking_backend = tracking_backend_;
    mcfg.micp_iterations = micp_iterations_;
    mcfg.micp_samples = micp_samples_;
    mcfg.micp_max_dist_m = micp_max_dist_m_;
    mcfg.micp_adaptive_max_dist_min_m = micp_adaptive_max_dist_min_m_;
    mcfg.micp_sampling = micp_sampling_;
    mcfg.micp_pool = micp_pool_;
    mcfg.micp_stable_length_m = micp_stable_length_m_;
    mcfg.pf_model = pf_model_;
    mcfg.mushr = mushr_;
    return mcfg;
  }

  void ensure_pf()
  {
    if (pf_) {
      return;
    }
    if (pf_model_ == "mushr") {
      pf_ = std::make_unique<MushrPfGeneralBackend>();
    } else {
      pf_ = std::make_unique<ConstantTwistMeshPfBackend>();
    }
    auto mcfg = fill_localizer_config();
    mcfg.global_init_on_start =
      global_init_on_start_ && !init_from_tf_ && !wait_for_aruco_hunt_;
    pf_->configure(mcfg);
  }

  void ensure_micp()
  {
    if (micp_) {
      return;
    }
    micp_ = std::make_unique<MicpLBackend>();
    micp_->configure(fill_localizer_config());
  }

  void declare_params()
  {
    map_file_ = P_.s("map_file", "");
    map_frame_ = P_.s("map_frame", "map");
    odom_frame_ = P_.s("odom_frame", "odom");
    base_frame_ = P_.s("base_frame", "base_link");
    publish_tf_ = P_.b("publish_tf", true);
    t_x_ = P_.d("xyz.x", 0.0);
    t_y_ = P_.d("xyz.y", 0.0);
    t_z_ = P_.d("xyz.z", 0.1);
    {
      const double r = P_.d("rpy.roll", 180.0);
      const double p = P_.d("rpy.pitch", -15.0);
      const double y = P_.d("rpy.yaw", 0.0);
      rpy_deg_to_quat(r, p, y, q_x_, q_y_, q_z_, q_w_);
    }
    if (P_.b("use_quat_extrinsic", false)) {
      q_x_ = P_.d("quat.x", 0.0);
      q_y_ = P_.d("quat.y", 0.0);
      q_z_ = P_.d("quat.z", 0.0);
      q_w_ = P_.d("quat.w", 1.0);
    }
    localize_hz_ = P_.d("localize_hz", 10.0);
    num_particles_ = P_.i("num_particles", 100000);
    tracking_particles_ = P_.i("tracking_particles", 10000);
    beam_samples_ = P_.i("beam_samples", 64);
    max_ray_range_m_ = P_.d("max_ray_range_m", 50.0);
    debug_particles_n_ = P_.i("debug_particles_n", 0);
    map_odom_lp_.set_tau(P_.d("map_odom_lowpass_tau_s", 0.0));
    global_init_on_start_ = P_.b("global_init_on_start", true);
    raycast_backend_ = P_.s("raycast_backend", "auto");
    init_bb_ = {
      P_.d("init_bb.xmin", -20.0),
      P_.d("init_bb.ymin", -20.0),
      P_.d("init_bb.zmin", 0.0),
      P_.d("init_bb.xmax", 20.0),
      P_.d("init_bb.ymax", 20.0),
      P_.d("init_bb.zmax", 2.0)};
    init_roll_ = {
      P_.d("init_roll.min", -M_PI / 4.0),
      P_.d("init_roll.max", M_PI / 4.0)};
    init_pitch_ = {
      P_.d("init_pitch.min", -M_PI / 4.0),
      P_.d("init_pitch.max", M_PI / 4.0)};
    init_yaw_ = {
      P_.d("init_yaw.min", -3.14159265358979323846),
      P_.d("init_yaw.max", 3.14159265358979323846)};
    init_from_tf_ = P_.b("init_from_tf", false);
    init_tf_parent_ = P_.s("init_tf_parent", "map");
    init_tf_child_ = P_.s("init_tf_child", "odom");
    init_tf_trans_std_m_ = P_.d("init_tf_trans_std_m", 1.0);
    {
      const double deg = P_.d("init_tf_rot_std_deg", 10.0);
      init_tf_rot_std_rad_ = deg * M_PI / 180.0;
    }
    init_tf_timeout_s_ = P_.d("init_tf_timeout_s", 10.0);
    wait_for_aruco_hunt_ = P_.b("wait_for_aruco_hunt", false);
    tracking_use_odom_tf_ = P_.b("tracking_use_odom_tf", true);
    tracking_motion_ = P_.s("tracking_motion", "");
    for (char & c : tracking_motion_) {
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (tracking_motion_.empty()) {
      tracking_motion_ = tracking_use_odom_tf_ ? "odom" : "twist";
    }
    if (tracking_motion_ != "odom" && tracking_motion_ != "twist" &&
      tracking_motion_ != "still")
    {
      tracking_motion_ = tracking_use_odom_tf_ ? "odom" : "twist";
    }
    still_trans_noise_m_ = P_.d("still_trans_noise_m", 0.05);
    dist_noise_gain_ = P_.d("dist_noise_gain", 0.1);
    tracking_still_trans_noise_m_ = P_.d("tracking_still_trans_noise_m", 0.01);
    tracking_dist_noise_gain_ = P_.d("tracking_dist_noise_gain", 0.02);
    {
      const double kDeg = M_PI / 180.0;
      const double still_rot_deg = P_.d("still_rot_noise_deg", 3.0);
      const double track_rot_deg = P_.d("tracking_still_rot_noise_deg", 0.5);
      still_rp_noise_rad_ = P_.d("still_rp_noise_deg", still_rot_deg) * kDeg;
      still_yaw_noise_rad_ = P_.d("still_yaw_noise_deg", still_rot_deg) * kDeg;
      tracking_still_rp_noise_rad_ = P_.d("tracking_still_rp_noise_deg", track_rot_deg) * kDeg;
      tracking_still_yaw_noise_rad_ = P_.d("tracking_still_yaw_noise_deg", track_rot_deg) * kDeg;
      const double rot_gain = P_.d("rot_noise_gain", 0.2);
      rot_rp_noise_gain_ = P_.d("rot_rp_noise_gain", rot_gain);
      rot_yaw_noise_gain_ = P_.d("rot_yaw_noise_gain", rot_gain);
      const double track_rot_gain = P_.d("tracking_rot_noise_gain", 0.05);
      tracking_rot_rp_noise_gain_ = P_.d("tracking_rot_rp_noise_gain", track_rot_gain);
      tracking_rot_yaw_noise_gain_ = P_.d("tracking_rot_yaw_noise_gain", track_rot_gain);
    }
    tracking_backend_ = P_.s("tracking_backend", "micp");
    for (char & c : tracking_backend_) {
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    if (tracking_backend_ != "micp" && tracking_backend_ != "pf") {
      tracking_backend_ = "micp";
    }
    micp_iterations_ = P_.i("micp_iterations", 5);
    micp_samples_ = P_.i("micp_samples", 1024);
    micp_max_dist_m_ = P_.d("micp_max_dist_m", 0.5);
    micp_adaptive_max_dist_min_m_ = P_.d("micp_adaptive_max_dist_min_m", 0.05);
    micp_sampling_ = P_.s("micp_sampling", "random");
    if (micp_sampling_ != "random" && micp_sampling_ != "stable") {
      micp_sampling_ = "random";
    }
    micp_pool_ = P_.i("micp_pool", 4096);
    micp_stable_length_m_ = P_.d("micp_stable_length_m", 0.0);
    read_mushr_pf_params(
      pf_model_, mushr_,
      [this](const char * n, double v) { return P_.d(n, v); },
      [this](const char * n, int v) { return P_.i(n, v); },
      [this](const char * n, const std::string & v) { return P_.s(n, v); },
      [this](const char * n, bool v) { return P_.b(n, v); });
    micp_pf_handoff_ = P_.b("micp_pf_handoff", false);
    handoff_seed_trans_std_m_ = P_.d("handoff_seed_trans_std_m", 1.0);
    handoff_seed_rot_std_rad_ = P_.d("handoff_seed_rot_std_deg", 5.0) * M_PI / 180.0;
    handoff_std_m_ = P_.d("handoff_std_m", 0.1);
    handoff_yaw_std_rad_ = P_.d("handoff_yaw_std_deg", 1.0) * M_PI / 180.0;
    handoff_min_scans_ = P_.i("handoff_min_scans", 10);
    handoff_max_scans_ = P_.i("handoff_max_scans", 150);
    debug_odom_drift_ = P_.b("debug_odom_drift", false);
    debug_odom_drift_trans_std_m_ = P_.d("debug_odom_drift_trans_std_m", 0.005);
    debug_odom_drift_z_std_m_ = P_.d("debug_odom_drift_z_std_m", 0.001);
    {
      const double deg = P_.d("debug_odom_drift_rot_std_deg", 0.05);
      debug_odom_drift_rot_std_rad_ = deg * M_PI / 180.0;
    }
  }

  void reset_wait()
  {
    seeded_ = false;
    handing_off_ = false;
    waiting_for_hunt_ = true;
    saw_hunt_ = false;
    ready_to_seed_ = false;
    seed_wait_started_ = false;
    have_last_odom_ = false;
    map_odom_lp_.reset();
    debug_odom_drift_tx_ = 0.0;
    debug_odom_drift_ty_ = 0.0;
    debug_odom_drift_tz_ = 0.0;
    debug_odom_drift_yaw_ = 0.0;
    if (active_) {
      active_->reset();
    }
    if (tracking_backend_ == "micp") {
      ensure_micp();
      active_ = micp_.get();
    }
    LOG_INFO("mesh_pf: reset — waiting for ArUco hunt (input hunting)");
  }

  void on_hunting(bool data)
  {
    if (data) {
      if (!waiting_for_hunt_) {
        reset_wait();
      }
      saw_hunt_ = true;
      LOG_INFO("mesh_pf: ArUco hunt started — holding");
      return;
    }
    if (!saw_hunt_) {
      return;
    }
    waiting_for_hunt_ = false;
    ready_to_seed_ = true;
    LOG_INFO("mesh_pf: ArUco hunt done — seeding from map←odom");
    try_seed(now_ns_);
  }

  void on_map_odom_pose(const tf2::Transform & T)
  {
    last_map_odom_pose_ = T;
    have_map_odom_pose_ = true;
  }

  bool try_seed(int64_t stamp)
  {
    if (try_seed_from_tf(stamp)) {
      return true;
    }
    return try_seed_from_pose_msg(stamp);
  }

  bool seed_from_map_odom(const tf2::Transform & T_map_odom, int64_t stamp)
  {
    if (!tf_buffer_) {
      return false;
    }
    // micp_pf_handoff: a seed starts the particle filter (wide σ), which hands over to MICP-L once converged.
    const bool handoff = tracking_backend_ == "micp" && micp_pf_handoff_;
    if (tracking_backend_ == "micp" && !handoff) {
      ensure_micp();
      active_ = micp_.get();
    } else {
      ensure_pf();
      active_ = pf_.get();
    }
    if (!active_) {
      return false;
    }
    handing_off_ = handoff;
    handoff_scans_ = 0;
    handoff_good_ = 0;
    const double seed_t = handoff ? handoff_seed_trans_std_m_ : init_tf_trans_std_m_;
    const double seed_r = handoff ? handoff_seed_rot_std_rad_ : init_tf_rot_std_rad_;
    TransformStamped odom_base;
    if (!lookup_odom_base(stamp, odom_base)) {
      if (thr_seed_odom_.ok(2000)) {
        LOG_WARN(
          "mesh_pf: waiting for %s←%s to compose seed pose",
          odom_frame_.c_str(), base_frame_.c_str());
      }
      return false;
    }
    const tf2::Transform T_map_base = T_map_odom * stamped_to_tf(odom_base);
    const tf2::Vector3 p = T_map_base.getOrigin();
    const tf2::Quaternion q = T_map_base.getRotation();
    active_->seed_from_pose(
      {p.x(), p.y(), p.z()},
      {q.x(), q.y(), q.z(), q.w()},
      seed_t,
      seed_r);
    seeded_ = true;
    waiting_for_hunt_ = false;
    ready_to_seed_ = false;
    have_last_odom_ = false;
    map_odom_lp_.reset();
    debug_odom_drift_tx_ = 0.0;
    debug_odom_drift_ty_ = 0.0;
    debug_odom_drift_tz_ = 0.0;
    debug_odom_drift_yaw_ = 0.0;
    LOG_INFO(
      "mesh_pf: tracking seed (%s) from %s←%s ∘ %s←%s  base=(%.2f, %.2f, %.2f) "
      "σ_t=%.2fm σ_r=%.1fdeg",
      handoff ? "pf -> micp" : tracking_backend_.c_str(),
      init_tf_parent_.c_str(), init_tf_child_.c_str(),
      odom_frame_.c_str(), base_frame_.c_str(),
      p.x(), p.y(), p.z(),
      seed_t,
      seed_r * 180.0 / M_PI);
    return true;
  }

  void maybe_handoff(const PoseMap & pose)
  {
    // PF -> MICP-L once the particle spread is below handoff_std_m / handoff_yaw_std_deg for handoff_min_scans scans
    // in a row (or after handoff_max_scans regardless). MICP starts from the PF mean; odom deltas continue unchanged.
    if (!handing_off_ || active_ != pf_.get()) {
      return;
    }
    ++handoff_scans_;
    const double yaw_std = std::sqrt(std::max(0.0, pose.covariance[35]));
    const bool tight = pose.position_stddev_m <= handoff_std_m_ && yaw_std <= handoff_yaw_std_rad_;
    handoff_good_ = tight ? handoff_good_ + 1 : 0;
    const bool timeout = handoff_scans_ >= handoff_max_scans_;
    if (handoff_good_ < handoff_min_scans_ && !timeout) {
      return;
    }
    ensure_micp();
    micp_->seed_from_pose(pose.translation, pose.rotation, init_tf_trans_std_m_, init_tf_rot_std_rad_);
    active_ = micp_.get();
    handing_off_ = false;
    LOG_INFO(
      "mesh_pf: handoff pf -> micp after %d scans%s  base=(%.2f, %.2f, %.2f) σ_xy=%.3fm σ_yaw=%.2fdeg",
      handoff_scans_, timeout && handoff_good_ < handoff_min_scans_ ? " (handoff_max_scans, not converged)" : "",
      pose.translation[0], pose.translation[1], pose.translation[2], pose.position_stddev_m,
      yaw_std * 180.0 / M_PI);
  }

  bool try_seed_from_tf(int64_t stamp)
  {
    if (!tf_buffer_) {
      return false;
    }
    TransformStamped parent_child;
    if (!lookup_tf(*tf_buffer_, init_tf_parent_, init_tf_child_, stamp, parent_child)) {
      if (thr_seed_tf_.ok(2000)) {
        LOG_WARN(
          "mesh_pf: waiting for seed TF %s←%s",
          init_tf_parent_.c_str(), init_tf_child_.c_str());
      }
      return false;
    }
    return seed_from_map_odom(stamped_to_tf(parent_child), stamp);
  }

  bool try_seed_from_pose_msg(int64_t stamp)
  {
    if (!have_map_odom_pose_) {
      return false;
    }
    return seed_from_map_odom(last_map_odom_pose_, stamp);
  }

  void warn_debug_odom_drift() const
  {
    LOG_ERROR(
      "DEBUG ODOM DRIFT ENABLED — fake integrating odom←base "
      "(σ_xy=%.4fm σ_z=%.4fm σ_yaw=%.3fdeg/step)  NOT FOR REAL RUNS  "
      "accum xyz=(%.3f, %.3f, %.3f) yaw=%.2fdeg",
      debug_odom_drift_trans_std_m_, debug_odom_drift_z_std_m_,
      debug_odom_drift_rot_std_rad_ * 180.0 / M_PI,
      debug_odom_drift_tx_, debug_odom_drift_ty_, debug_odom_drift_tz_,
      debug_odom_drift_yaw_ * 180.0 / M_PI);
  }

  void step_debug_odom_drift()
  {
    if (!debug_odom_drift_) {
      return;
    }
    std::normal_distribution<double> nxy(0.0, debug_odom_drift_trans_std_m_);
    std::normal_distribution<double> nz(0.0, debug_odom_drift_z_std_m_);
    std::normal_distribution<double> nyaw(0.0, debug_odom_drift_rot_std_rad_);
    debug_odom_drift_tx_ += nxy(debug_odom_rng_);
    debug_odom_drift_ty_ += nxy(debug_odom_rng_);
    debug_odom_drift_tz_ += nz(debug_odom_rng_);
    debug_odom_drift_yaw_ += nyaw(debug_odom_rng_);
    if (thr_drift_.ok(2000)) {
      LOG_ERROR(
        "DEBUG ODOM DRIFT ON  accum xyz=(%.3f, %.3f, %.3f) m  yaw=%.2f deg — NOT FOR REAL RUNS",
        debug_odom_drift_tx_, debug_odom_drift_ty_, debug_odom_drift_tz_,
        debug_odom_drift_yaw_ * 180.0 / M_PI);
    }
  }

  void apply_debug_odom_drift(TransformStamped * ts) const
  {
    if (!debug_odom_drift_ || ts == nullptr) {
      return;
    }
    ts->transform.translation.x += debug_odom_drift_tx_;
    ts->transform.translation.y += debug_odom_drift_ty_;
    ts->transform.translation.z += debug_odom_drift_tz_;
    tf2::Quaternion q_yaw;
    q_yaw.setRPY(0.0, 0.0, debug_odom_drift_yaw_);
    const tf2::Quaternion q(
      ts->transform.rotation.x, ts->transform.rotation.y,
      ts->transform.rotation.z, ts->transform.rotation.w);
    const tf2::Quaternion qn = (q_yaw * q).normalized();
    ts->transform.rotation.x = qn.x();
    ts->transform.rotation.y = qn.y();
    ts->transform.rotation.z = qn.z();
    ts->transform.rotation.w = qn.w();
  }

  bool lookup_odom_base(int64_t stamp, TransformStamped & out)
  {
    if (!tf_buffer_) {
      return false;
    }
    const auto t0 = Clock::now();
    const bool ok = lookup_tf(*tf_buffer_, odom_frame_, base_frame_, stamp, out);
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    if (ms > 10.0) {
      LOG_WARN(
        "mesh_pf: TF %s←%s lookup %.1f ms%s",
        odom_frame_.c_str(), base_frame_.c_str(), ms, ok ? "" : " (failed)");
    }
    return ok;
  }

  OdomDelta lookup_odom_delta(int64_t stamp)
  {
    OdomDelta out;
    if (tracking_motion_ != "odom" || !tf_buffer_) {
      return out;
    }
    TransformStamped odom_base;
    if (!lookup_odom_base(stamp, odom_base)) {
      if (thr_delta_.ok(2000)) {
        LOG_WARN(
          "mesh_pf: no %s←%s for tracking motion", odom_frame_.c_str(), base_frame_.c_str());
      }
      return out;
    }
    apply_debug_odom_drift(&odom_base);
    const tf2::Transform T_curr = stamped_to_tf(odom_base);
    if (have_last_odom_) {
      const tf2::Transform T_delta = last_odom_base_.inverse() * T_curr;
      const tf2::Vector3 p = T_delta.getOrigin();
      const tf2::Quaternion q = T_delta.getRotation();
      out.translation = {p.x(), p.y(), p.z()};
      out.rotation_xyzw = {q.x(), q.y(), q.z(), q.w()};
      out.valid = true;
      // Every odom message between the two scans (exact samples, no interpolation), for the per-step motion model.
      out.steps = odom_steps(
        odom_stamps_, last_odom_ns_, last_odom_base_, stamp, T_curr,
        [this](int64_t ns, tf2::Transform & T) {
          TransformStamped ts;
          try {
            ts = tf_buffer_->lookupTransform(odom_frame_, base_frame_, tp(ns));
          } catch (const tf2::TransformException &) {
            return false;
          }
          apply_debug_odom_drift(&ts);
          T = stamped_to_tf(ts);
          return true;
        });
    }
    odom_stamps_.prune(stamp);
    last_odom_base_ = T_curr;
    last_odom_ns_ = stamp;
    have_last_odom_ = true;
    return out;
  }

  void cloud_callback(const dm::View & body)
  {
    if (!active_) {
      return;
    }

    if (waiting_for_hunt_) {
      return;
    }

    const int64_t stamp = body["stamp_ns"].i64();
    if (!seeded_ && (init_from_tf_ || ready_to_seed_)) {
      if (wait_for_aruco_hunt_ && !ready_to_seed_) {
        return;
      }
      if (!seed_wait_started_) {
        seed_wait_start_ = Clock::now();
        seed_wait_started_ = true;
      }
      if (!try_seed(stamp)) {
        const bool allow_bbox =
          !wait_for_aruco_hunt_ && init_tf_timeout_s_ > 0.0;
        const double waited = std::chrono::duration<double>(Clock::now() - seed_wait_start_).count();
        if (allow_bbox && waited >= init_tf_timeout_s_) {
          ensure_pf();
          pf_->global_init();
          active_ = pf_.get();
          seeded_ = true;
          have_last_odom_ = false;
          map_odom_lp_.reset();
          LOG_WARN(
            "mesh_pf: no %s←%s after %.1fs, falling back to init_bb",
            init_tf_parent_.c_str(), init_tf_child_.c_str(), waited);
        } else {
          return;
        }
      }
    }

    // (stamp - last).seconds() of rclcpp::Duration: std::chrono::duration<double> of the ns difference
    const double min_dt = 1.0 / std::max(1.0, localize_hz_);
    if (last_localize_ns_ > 0 &&
      std::chrono::duration<double>(std::chrono::nanoseconds(stamp - last_localize_ns_)).count() < min_dt)
    {
      return;
    }
    last_localize_ns_ = stamp;

    LidarFrame cloud;
    if (!scan_to_lidar_frame(body, cloud)) {
      return;
    }
    step_debug_odom_drift();
    const OdomDelta odom = lookup_odom_delta(stamp);
    auto pose = active_->localize(cloud, odom);
    std::string mode = "?";
    size_t inliers = 0;
    double pf_conf = std::numeric_limits<double>::quiet_NaN();
    bool pf_reloc = false;
    double localize_ms = 0.0;
    MicpLBackend::Timing mt{};
    ParticleFilterBackend::Timing pf_tm{};
    if (const auto * micp = dynamic_cast<MicpLBackend *>(active_)) {
      const auto t = micp->last_timing();
      mt = t;
      mode = "micp";
      inliers = t.n_inliers;
      localize_ms = t.localize_ms;
      if (thr_infer_.ok(2000)) {
        LOG_INFO(
          "mesh_pf infer: mode=micp odom_tf=%d inliers=%zu/%zu iter=%d "
          "raycast=%.2fms fill=%.2fms solve=%.2fms localize=%.2fms backend=%s sampling=%s select=%.2fms "
          "pool=%zu h_eig=[%.3g %.3g .. %.3g] L=%.1fm",
          odom.valid ? 1 : 0, t.n_inliers,
          t.iterations > 0 ? t.n_rays / static_cast<size_t>(t.iterations) : t.n_rays,
          t.iterations, t.raycast_ms, t.fill_ms, t.solve_ms, t.localize_ms,
          micp->raycast_backend_used().c_str(), micp_sampling_.c_str(), t.select_ms, t.n_pool,
          t.h_eig[0], t.h_eig[1], t.h_eig[5], t.lever_m);
      }
    } else if (const auto * pf_backend = dynamic_cast<ParticleFilterBackend *>(active_)) {
      const auto t = pf_backend->last_timing();
      pf_tm = t;
      mode = t.relocalizing ? "relocalizing" : (pf_backend->tracking() ? "tracking" : "global");
      localize_ms = t.localize_ms;
      inliers = t.n_beams;
      particles_buf_.clear();
      if (debug_particles_n_ > 0) {
        pf_backend->snapshot(static_cast<size_t>(debug_particles_n_), particles_buf_);
      }
      pf_conf = t.log_conf_per_beam;
      pf_reloc = t.relocalizing;
      if (t.relocalizing) {
        map_odom_lp_.reset();  // the search's result is taken as is, then smoothed again
      }
      if (thr_infer_.ok(2000)) {
        LOG_INFO(
          "mesh_pf infer: mode=%s pf_model=%s particles=%zu beams=%zu conf=%.3f odom_tf=%d raycast=%.2fms "
          "fill=%.2fms weight=%.2fms localize=%.2fms rays=%zu backend=%s",
          mode.c_str(), pf_backend->model_name(),
          pf_backend->particle_count(), t.n_beams, t.log_conf_per_beam,
          odom.valid ? 1 : 0,
          t.raycast_ms, t.fill_ms, t.weight_ms, t.localize_ms, t.n_rays,
          pf_backend->raycast_backend_used().c_str());
      }
    }
    st_ = Status{true, pose && pose->valid, mode, inliers, localize_ms, mt.h_eig, mt.h_weak, mt.lever_m,
                 mt.select_ms, pf_conf, pf_reloc, pf_tm.motion_ms, pf_tm.sensor_ms, pf_tm.resample_ms};
    if (pose && pose->valid) {
      const int64_t stamp_out = stamp;
      publish_pose(*pose, stamp_out);
      publish_map_odom(*pose, stamp_out);
      maybe_handoff(*pose);
    }
  }

  void publish_pose(const PoseMap & pose, int64_t stamp)
  {
    const double p[7] = {
      pose.translation[0], pose.translation[1], pose.translation[2],
      pose.rotation[3], pose.rotation[0], pose.rotation[1], pose.rotation[2]};
    io_->send(
      "mesh_pose", dm::encode(
        "pose_with_covariance", {
          {"stamp", dm::arr_f64(static_cast<double>(stamp) * 1e-9)},
          {"stamp_ns", dm::arr_i64(stamp)},
          {"frame_id", dm::arr_str(map_frame_)},
          {"pose", dm::arr_nd(p, sizeof(p), {7}, "<f8")},
          {"covariance", dm::arr_nd(pose.covariance.data(), 36 * sizeof(double), {36}, "<f8")}}));
  }

  void publish_map_odom(const PoseMap & pose, int64_t stamp)
  {
    if (!publish_tf_ || !seeded_ || waiting_for_hunt_ || !tf_buffer_) {
      return;
    }
    TransformStamped odom_base;
    if (!lookup_odom_base(stamp, odom_base)) {
      if (thr_map_odom_.ok(2000)) {
        LOG_WARN("mesh_pf: no %s←%s for map←odom", odom_frame_.c_str(), base_frame_.c_str());
      }
      return;
    }
    apply_debug_odom_drift(&odom_base);

    const tf2::Transform T_map_base(
      tf2::Quaternion(pose.rotation[0], pose.rotation[1], pose.rotation[2], pose.rotation[3]),
      tf2::Vector3(pose.translation[0], pose.translation[1], pose.translation[2]));
    const auto & t = odom_base.transform;
    const tf2::Transform T_odom_base(
      tf2::Quaternion(t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w),
      tf2::Vector3(t.translation.x, t.translation.y, t.translation.z));
    const tf2::Transform T_map_odom = map_odom_lp_.update(T_map_base * T_odom_base.inverse(), T_odom_base, stamp);

    TransformStamped out;
    set_stamp(out, 0);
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
    // ROS: StaticTransformBroadcaster -> /tf_static, which this node's own listener also receives.
    tf_buffer_->setTransform(out, "mesh_pf", true);
    const double v[7] = {p.x(), p.y(), p.z(), q.w(), q.x(), q.y(), q.z()};
    io_->send(
      "map_odom", dm::encode(
        "transform", {
          {"stamp_ns", dm::arr_i64(stamp)},
          {"parent", dm::arr_str(map_frame_)},
          {"child", dm::arr_str(odom_frame_)},
          {"pose", dm::arr_nd(v, sizeof(v), {7}, "<f8")}}));
  }

  const Params & P_;
  dm::Node * io_;

  std::string map_file_;
  std::string map_frame_{"map"};
  std::string odom_frame_{"odom"};
  std::string base_frame_{"base_link"};
  std::string raycast_backend_{"auto"};
  bool publish_tf_{true};
  bool init_from_tf_{false};
  std::string init_tf_parent_{"map"};
  std::string init_tf_child_{"odom"};
  double init_tf_trans_std_m_{1.0};
  double init_tf_rot_std_rad_{0.17453292519943295};
  double init_tf_timeout_s_{10.0};
  bool wait_for_aruco_hunt_{false};
  bool tracking_use_odom_tf_{true};
  std::string tracking_motion_{"odom"};
  int tracking_particles_{10000};
  double still_trans_noise_m_{0.05};
  double still_rp_noise_rad_{0.05};
  double still_yaw_noise_rad_{0.05};
  double dist_noise_gain_{0.1};
  double rot_rp_noise_gain_{0.2};
  double rot_yaw_noise_gain_{0.2};
  double tracking_still_trans_noise_m_{0.01};
  double tracking_still_rp_noise_rad_{0.008726646259971648};
  double tracking_still_yaw_noise_rad_{0.008726646259971648};
  double tracking_dist_noise_gain_{0.02};
  double tracking_rot_rp_noise_gain_{0.05};
  double tracking_rot_yaw_noise_gain_{0.05};
  double t_x_{0}, t_y_{0}, t_z_{0.1};
  double q_x_{0}, q_y_{0}, q_z_{0}, q_w_{1};
  double localize_hz_{10.0};
  int num_particles_{100000};
  int beam_samples_{64};
  double max_ray_range_m_{50.0};
  MapOdomLowpass map_odom_lp_;       // map_odom_lowpass_tau_s: low-pass on the published map<-odom
  int debug_particles_n_{0};          // > 0: send that many PF particles per scan on "particles" (debug viz)
  std::vector<float> particles_buf_;
  bool global_init_on_start_{true};
  std::array<double, 6> init_bb_{-20, -20, 0, 20, 20, 2};
  std::array<double, 2> init_roll_{-0.7853981633974483, 0.7853981633974483};
  std::array<double, 2> init_pitch_{-0.7853981633974483, 0.7853981633974483};
  std::array<double, 2> init_yaw_{-3.14159265358979323846, 3.14159265358979323846};

  std::string tracking_backend_{"micp"};
  int micp_iterations_{5};
  int micp_samples_{1024};
  double micp_max_dist_m_{0.5};
  double micp_adaptive_max_dist_min_m_{0.05};
  std::string micp_sampling_{"random"};
  int micp_pool_{4096};
  double micp_stable_length_m_{0.0};
  bool micp_pf_handoff_{false};
  double handoff_seed_trans_std_m_{1.0};
  double handoff_seed_rot_std_rad_{0.08726646259971647};
  double handoff_std_m_{0.1};
  double handoff_yaw_std_rad_{0.017453292519943295};
  int handoff_min_scans_{10};
  int handoff_max_scans_{150};
  bool handing_off_{false};
  int handoff_scans_{0};
  int handoff_good_{0};
  std::string pf_model_{"mesh"};
  MushrPfParams mushr_{};
  std::unique_ptr<ParticleFilterBackend> pf_;
  std::unique_ptr<MicpLBackend> micp_;
  MeshLocalizerBackend * active_{nullptr};
  std::unique_ptr<tf2::BufferCore> tf_buffer_;

  int64_t last_localize_ns_{0};
  bool seeded_{true};
  bool seed_wait_started_{false};
  Clock::time_point seed_wait_start_{};
  bool have_last_odom_{false};
  tf2::Transform last_odom_base_{};
  int64_t last_odom_ns_{0};
  OdomStampQueue odom_stamps_;
  bool waiting_for_hunt_{false};
  bool saw_hunt_{false};
  bool ready_to_seed_{false};
  bool have_map_odom_pose_{false};
  tf2::Transform last_map_odom_pose_{};

  bool debug_odom_drift_{false};
  double debug_odom_drift_trans_std_m_{0.005};
  double debug_odom_drift_z_std_m_{0.001};
  double debug_odom_drift_rot_std_rad_{0.0008726646259971648};
  double debug_odom_drift_tx_{0};
  double debug_odom_drift_ty_{0};
  double debug_odom_drift_tz_{0};
  double debug_odom_drift_yaw_{0};
  std::mt19937 debug_odom_rng_{std::random_device{}()};

  // dora edges
  struct Status
  {
    bool localized{false};   // the cloud reached localize()
    bool published{false};   // a pose came out
    std::string mode{""};
    size_t inliers{0};
    double localize_ms{0.0};
    std::array<double, 6> h_eig{};    // MICP: Hessian eigenvalues (ascending, rotation scaled by lever_m)
    std::array<double, 6> h_weak{};   // eigenvector of the smallest
    double lever_m{0.0};
    double select_ms{0.0};
    double conf{std::numeric_limits<double>::quiet_NaN()};  // mushr PF: log_conf_per_beam (kidnap confidence)
    bool reloc{false};                                         // mushr PF: regional global localization running
    double motion_ms{0.0}, sensor_ms{0.0}, resample_ms{0.0};   // mushr PF: localize() breakdown
  };
  Status st_{};
  int64_t now_ns_{0};
  int64_t latest_odom_ns_{0};
  bool have_odom_{false};
  std::optional<dm::Message> pending_;
  Clock::time_point pending_since_{};
  Throttle thr_seed_odom_, thr_seed_tf_, thr_drift_, thr_delta_, thr_infer_, thr_map_odom_, thr_odom_gap_;
};

}  // namespace composite_sensing

int main()
{
  const char * cfg = std::getenv("MESH_PF_CONFIG");
  composite_sensing::Params P(cfg ? cfg : "");
  dm::Node io;
  composite_sensing::MeshPfDoraNode node(P, &io);
  std::string id;
  dm::Message msg;
  for (;;) {
    dm::Node::Ev ev;
    id.clear();
    try {
      ev = io.next(&id, &msg);
    } catch (const dm::Error &) {
      if (id != "tick") {        // dora/timer sends a bare (non-message) array; anything else is a bug
        throw;
      }
      node.on_input(id, dm::Message{});
      continue;
    }
    if (ev == dm::Node::Ev::Stop) {
      break;
    }
    if (ev != dm::Node::Ev::Input) {
      continue;
    }
    if (id == "done") {          // test harness: the fake sensor is finished (dora/timer would keep us alive)
      break;
    }
    node.on_input(id, msg);
  }
  node.finish();
  if (const char * dump = std::getenv("HOUND_DUMP_PARAMS")) {
    P.dump_used(dump);
  }
  return 0;
}
