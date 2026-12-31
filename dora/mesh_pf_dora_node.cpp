// mesh_pf as a dora node: src/mesh_pf_node.cpp with ROS replaced at the edges only.
//
// The localizer (MushrPfGeneralBackend, Vulkan RT) is used unchanged, and the node logic below follows MeshPfNode
// line by line (same state machine, same defaults, same tf2 math: tf2::BufferCore for odom<-base lookups and tf2
// LinearMath for the compositions). What changed:
//   ROS parameters        -> a params YAML ($MESH_PF_CONFIG; ROS params-file layout or flat keys, same names)
//   /livox/cloud          -> input "lidar"     (lidar_scan: stamp_ns, frame_id, points f32 [N,3], optional time f32 [N])
//   /tf odom<-base        -> input "odom"      (odometry: stamp_ns, pose f64 [7] = x y z qw qx qy qz), fed to the BufferCore
//   /tf(_static) map<-odom-> input "map_odom_tf" (transform: stamp_ns, pose [7], optional "static" bool, default true)
//   aruco trigger/hunting/map_odom -> inputs "trigger", "hunting" ({data: bool}), "map_odom" (pose [7])
//   ~/global_localization, ~/reset services -> inputs of the same names (any message)
//   /localization/mesh_pose -> output "mesh_pose" (pose_with_covariance: stamp_ns, frame_id, pose [7], covariance [36])
//   /tf_static map<-odom  -> output "map_odom" (transform: stamp_ns, parent, child, pose [7]); also kept in the node's
//                            own BufferCore, as the ROS node's listener receives its own /tf_static
//   (new) output "status"  one per cloud handled (lockstep for tests): stamp_ns, localized, published, mode, beams, ms
//   (new) output "health" 2 Hz while clouds come: "diagnostics" with p50 and p95 of the steps
//   ros now() (sim time)  -> the newest stamp seen on "lidar" / "odom"
//   lookupTransform(..., timeout 0.05 s) -> a cloud waits (<= 50 ms wall, input "tick" drives the check) until odom
//                            reaches its stamp, then the same lookup / fall-back-to-latest as the ROS node.
// HOUND_DUMP_PARAMS=file writes every parameter read (key, value) at the end, for diffing against `ros2 param dump`.
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <limits>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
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
#include "composite_sensing/mushr_pf_general_backend.hpp"
#include "composite_sensing/mushr_pf_params.hpp"
#include "composite_sensing/timings.hpp"
#include "composite_sensing/lidar_device.hpp"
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
    pf_.configure(fill_localizer_config());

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

    const std::string seed_note = init_from_tf_
      ? (" seed=" + init_tf_parent_ + "←" + init_tf_child_)
      : "";
    LOG_INFO(
      "mesh_pf up (dora): map=%s hz=%.1f particles=%d beams=%d triangles=%zu tf=%s→%s%s%s%s",
      map_file_.c_str(), localize_hz_, num_particles_, beam_samples_, pf_.triangle_count(),
      map_frame_.c_str(), odom_frame_.c_str(),
      publish_tf_ ? " map_odom" : " (off)",
      seed_note.c_str(),
      wait_for_aruco_hunt_ ? " wait_aruco" : "");
  }

  // ---------------------------------------------------------------------------------------------- dora edges
  void on_input(const std::string & id, const dm::Message & msg)
  {
    const dm::View & b = msg.body;
    if (id == "odom") {
      const int64_t ns = b["stamp_ns"].i64();
      tf_buffer_.setTransform(pose7_to_ts(b["pose"].nd(), odom_frame_, base_frame_, ns), "dora", false);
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
      const bool is_static = b.has("static") ? b["static"].boolean() : true;
      const int64_t ns = b.has("stamp_ns") ? b["stamp_ns"].i64() : 0;
      tf_buffer_.setTransform(
        pose7_to_ts(b["pose"].nd(), init_tf_parent_, init_tf_child_, is_static ? 0 : ns), "dora", is_static);
    } else if (id == "map_odom" || id == "hunting" || id == "trigger") {
      if (!wait_for_aruco_hunt_) {   // ROS subscribes to these three only when wait_for_aruco_hunt
        return;
      }
      if (id == "map_odom") {
        last_map_odom_pose_ = pose7_to_tf(b["pose"].nd());
        have_map_odom_pose_ = true;
      } else if (id == "hunting") {
        on_hunting(b["data"].boolean());
      } else {
        reset_wait();
      }
    } else if (id == "global_localization") {
      pf_.global_init();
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
    const bool odom_ready = !have_odom_ || latest_odom_ns_ >= ns;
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
    if (st_.localized) {
      auto & times = hound_mapping::Timings::get();
      times.add("scan, all of it", st_.t.localize_ms);
      times.add("move the particles", st_.t.motion_ms);
      times.add("ray casting", st_.t.raycast_ms);
      times.add("weights", st_.t.weight_ms);
      times.add("resample", st_.t.resample_ms);
    }
    if (thr_health_.ok(500)) {
      const bool lost = st_.localized && !st_.t.found;
      io_->send(
        "health", dm::encode(
          "diagnostics", {
            {"topic", dm::arr_str("/composite_sensing/health")},
            {"stamp_ns", dm::arr_i64(now_ns_)},
            {"status", dm::arr_list({dm::arr_status(
              "mesh_pf", lost ? 1 : 0, lost ? "searches its position" : "ok", hound_mapping::Timings::get().values())})}}));
    }
    io_->send(
      "status", dm::encode(
        "mesh_pf_status", {
          {"stamp_ns", dm::arr_i64(m.body["stamp_ns"].i64())},
          {"localized", dm::arr_bool(st_.localized)},
          {"published", dm::arr_bool(st_.published)},
          {"mode", dm::arr_str(st_.mode)},
          {"inliers", dm::arr_i64(static_cast<int64_t>(st_.beams))},
          {"localize_ms", dm::arr_f64(st_.t.localize_ms)},
          {"conf", dm::arr_f64(st_.t.log_conf_per_beam)},
          {"reloc", dm::arr_f64(st_.t.relocalizing ? 1.0 : 0.0)},
          {"found", dm::arr_f64(st_.t.found ? 1.0 : 0.0)},
          {"n_eff", dm::arr_f64(st_.t.n_eff)},
          {"motion_ms", dm::arr_f64(st_.t.motion_ms)},
          {"sensor_ms", dm::arr_f64(st_.t.sensor_ms)},
          {"resample_ms", dm::arr_f64(st_.t.resample_ms)}}));
  }

  // ---------------------------------------------------------------------------------------------- MeshPfNode logic
  MeshLocalizerConfig fill_localizer_config() const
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
    num_particles_ = P_.i("num_particles", 1024);
    beam_samples_ = P_.i("beam_samples", 1024);
    max_ray_range_m_ = P_.d("max_ray_range_m", composite_sensing::kLidarRangeMaxM);
    debug_particles_n_ = P_.i("debug_particles_n", 0);
    map_odom_lp_.set_tau(P_.d("map_odom_lowpass_tau_s", 0.0));
    global_init_on_start_ = P_.b("global_init_on_start", true);
    init_bb_ = {
      P_.d("init_bb.xmin", -20.0),
      P_.d("init_bb.ymin", -20.0),
      P_.d("init_bb.zmin", 0.0),
      P_.d("init_bb.xmax", 20.0),
      P_.d("init_bb.ymax", 20.0),
      P_.d("init_bb.zmax", 2.0)};
    init_from_tf_ = P_.b("init_from_tf", false);
    init_tf_parent_ = P_.s("init_tf_parent", "map");
    init_tf_child_ = P_.s("init_tf_child", "odom");
    init_tf_trans_std_m_ = P_.d("init_tf_trans_std_m", 0.2);
    init_tf_rot_std_rad_ = P_.d("init_tf_rot_std_deg", 3.0) * M_PI / 180.0;
    init_tf_timeout_s_ = P_.d("init_tf_timeout_s", 10.0);
    wait_for_aruco_hunt_ = P_.b("wait_for_aruco_hunt", false);
    read_mushr_pf_params(
      mushr_,
      [this](const char * n, double v) { return P_.d(n, v); },
      [this](const char * n, int v) { return P_.i(n, v); },
      [this](const char * n, bool v) { return P_.b(n, v); });
  }

  void reset_wait()
  {
    seeded_ = false;
    waiting_for_hunt_ = true;
    saw_hunt_ = false;
    ready_to_seed_ = false;
    seed_wait_started_ = false;
    have_last_odom_ = false;
    map_odom_lp_.reset();
    pf_.reset();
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

  /** Seed from the map<-odom TF (init_tf_parent <- init_tf_child), else from the last map_odom pose message. */
  bool try_seed(int64_t stamp)
  {
    TransformStamped parent_child;
    if (lookup_tf(tf_buffer_, init_tf_parent_, init_tf_child_, stamp, parent_child)) {
      return seed_from_map_odom(stamped_to_tf(parent_child), stamp);
    }
    if (thr_seed_tf_.ok(2000)) {
      LOG_WARN("mesh_pf: waiting for seed TF %s←%s", init_tf_parent_.c_str(), init_tf_child_.c_str());
    }
    return have_map_odom_pose_ && seed_from_map_odom(last_map_odom_pose_, stamp);
  }

  bool seed_from_map_odom(const tf2::Transform & T_map_odom, int64_t stamp)
  {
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
    pf_.seed_from_pose({p.x(), p.y(), p.z()}, {q.x(), q.y(), q.z(), q.w()}, init_tf_trans_std_m_, init_tf_rot_std_rad_);
    seeded_ = true;
    waiting_for_hunt_ = false;
    ready_to_seed_ = false;
    have_last_odom_ = false;
    map_odom_lp_.reset();
    LOG_INFO(
      "mesh_pf: tracking seed from %s←%s ∘ %s←%s  base=(%.2f, %.2f, %.2f) σ_t=%.2fm σ_r=%.1fdeg",
      init_tf_parent_.c_str(), init_tf_child_.c_str(),
      odom_frame_.c_str(), base_frame_.c_str(),
      p.x(), p.y(), p.z(),
      init_tf_trans_std_m_,
      init_tf_rot_std_rad_ * 180.0 / M_PI);
    return true;
  }

  bool lookup_odom_base(int64_t stamp, TransformStamped & out)
  {
    const auto t0 = Clock::now();
    const bool ok = lookup_tf(tf_buffer_, odom_frame_, base_frame_, stamp, out);
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    if (ms > 10.0) {
      LOG_WARN(
        "mesh_pf: TF %s←%s lookup %.1f ms%s",
        odom_frame_.c_str(), base_frame_.c_str(), ms, ok ? "" : " (failed)");
    }
    return ok;
  }

  /** Every odom message between the last scan and this one (exact samples, no interpolation). */
  std::vector<OdomStep> lookup_odom_steps(int64_t stamp)
  {
    std::vector<OdomStep> out;
    TransformStamped odom_base;
    if (!lookup_odom_base(stamp, odom_base)) {
      if (thr_delta_.ok(2000)) {
        LOG_WARN(
          "mesh_pf: no %s←%s for tracking motion", odom_frame_.c_str(), base_frame_.c_str());
      }
      return out;
    }
    const tf2::Transform T_curr = stamped_to_tf(odom_base);
    if (have_last_odom_) {
      out = odom_steps(
        odom_stamps_, last_odom_ns_, last_odom_base_, stamp, T_curr,
        [this](int64_t ns, tf2::Transform & T) {
          try {
            T = stamped_to_tf(tf_buffer_.lookupTransform(odom_frame_, base_frame_, tp(ns)));
          } catch (const tf2::TransformException &) {
            return false;
          }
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
          pf_.global_init();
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
    const std::vector<OdomStep> odom = lookup_odom_steps(stamp);
    auto pose = pf_.localize(cloud, odom);
    const auto t = pf_.last_timing();
    const std::string mode = t.relocalizing ? "relocalizing" : (pf_.tracking() ? "tracking" : "global");
    if (debug_particles_n_ > 0) {
      pf_.snapshot(static_cast<size_t>(debug_particles_n_), particles_buf_);
    }
    if (!t.found) {
      map_odom_lp_.reset();  // the next good pose is taken as is, then smoothed again
    }
    if (thr_infer_.ok(2000)) {
      LOG_INFO(
        "mesh_pf infer: mode=%s particles=%zu beams=%zu conf=%.3f odom_steps=%zu motion=%.2fms raycast=%.2fms "
        "fill=%.2fms weight=%.2fms localize=%.2fms rays=%zu",
        mode.c_str(), pf_.particle_count(), t.n_beams, t.log_conf_per_beam, odom.size(),
        t.motion_ms, t.raycast_ms, t.fill_ms, t.weight_ms, t.localize_ms, t.n_rays);
    }
    st_ = Status{true, pose && pose->valid, mode, t.n_beams, t};
    if (pose && pose->valid) {
      publish_pose(*pose, stamp);
      if (t.found) {  // lost: readers of map_odom see it go stale
        publish_map_odom(*pose, stamp);
      }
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
          {"topic", dm::arr_str("/localization/mesh_pose")},
          {"pose", dm::arr_nd(p, sizeof(p), {7}, "<f8")},
          {"covariance", dm::arr_nd(pose.covariance.data(), 36 * sizeof(double), {36}, "<f8")}}));
  }

  void publish_map_odom(const PoseMap & pose, int64_t stamp)
  {
    if (!publish_tf_ || !seeded_ || waiting_for_hunt_) {
      return;
    }
    TransformStamped odom_base;
    if (!lookup_odom_base(stamp, odom_base)) {
      if (thr_map_odom_.ok(2000)) {
        LOG_WARN("mesh_pf: no %s←%s for map←odom", odom_frame_.c_str(), base_frame_.c_str());
      }
      return;
    }
    const tf2::Transform T_map_base(
      tf2::Quaternion(pose.rotation[0], pose.rotation[1], pose.rotation[2], pose.rotation[3]),
      tf2::Vector3(pose.translation[0], pose.translation[1], pose.translation[2]));
    const tf2::Transform T_odom_base = stamped_to_tf(odom_base);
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
    tf_buffer_.setTransform(out, "mesh_pf", true);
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
  bool publish_tf_{true};
  bool init_from_tf_{false};
  std::string init_tf_parent_{"map"};
  std::string init_tf_child_{"odom"};
  double init_tf_trans_std_m_{0.2};
  double init_tf_rot_std_rad_{0.05235987755982988};
  double init_tf_timeout_s_{10.0};
  bool wait_for_aruco_hunt_{false};
  double t_x_{0}, t_y_{0}, t_z_{0.1};
  double q_x_{0}, q_y_{0}, q_z_{0}, q_w_{1};
  double localize_hz_{10.0};
  int num_particles_{1024};
  int beam_samples_{1024};
  double max_ray_range_m_{0.0};
  MapOdomLowpass map_odom_lp_;       // map_odom_lowpass_tau_s: low-pass on the published map<-odom
  int debug_particles_n_{0};          // > 0: send that many PF particles per scan on "particles" (debug viz)
  std::vector<float> particles_buf_;
  bool global_init_on_start_{true};
  std::array<double, 6> init_bb_{-20, -20, 0, 20, 20, 2};
  MushrPfParams mushr_{};
  MushrPfGeneralBackend pf_;
  tf2::BufferCore tf_buffer_;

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

  // dora edges
  struct Status
  {
    bool localized{false};   // the cloud reached localize()
    bool published{false};   // a pose came out
    std::string mode{""};
    size_t beams{0};
    MushrPfGeneralBackend::Timing t{};
  };
  Status st_{};
  int64_t now_ns_{0};
  int64_t latest_odom_ns_{0};
  bool have_odom_{false};
  std::optional<dm::Message> pending_;
  Clock::time_point pending_since_{};
  Throttle thr_seed_odom_, thr_seed_tf_, thr_delta_, thr_infer_, thr_map_odom_, thr_odom_gap_, thr_health_;
};

}  // namespace composite_sensing

int main()
{
  const char * cfg = std::getenv("MESH_PF_CONFIG");
  composite_sensing::Params P(cfg ? cfg : "");
  dm::Node io;
  // Without a usable map the node stays up to say so, like the ROS node.
  std::unique_ptr<composite_sensing::MeshPfDoraNode> node;
  std::string start_error;
  try {
    node = std::make_unique<composite_sensing::MeshPfDoraNode>(P, &io);
  } catch (const std::exception & e) {
    start_error = std::string("NOT RUNNING: ") + e.what();
    std::fprintf(stderr, "[mesh_pf] %s\n", start_error.c_str());
  }
  composite_sensing::Throttle thr_error;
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
      if (node) {
        node->on_input(id, dm::Message{});
      } else if (thr_error.ok(500)) {
        const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::system_clock::now().time_since_epoch()).count();
        io.send(
          "health", dm::encode(
            "diagnostics", {
              {"topic", dm::arr_str("/composite_sensing/health")},
              {"stamp_ns", dm::arr_i64(now_ns)},
              {"status", dm::arr_list({dm::arr_status("mesh_pf", 2, start_error, {})})}}));
      }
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
    if (node) {
      node->on_input(id, msg);
    }
  }
  if (node) {
    node->finish();
  }
  if (const char * dump = std::getenv("HOUND_DUMP_PARAMS")) {
    P.dump_used(dump);
  }
  return 0;
}
