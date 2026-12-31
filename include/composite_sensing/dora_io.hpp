#pragma once
// The dora side of io.hpp: one dora node per process, and ROS messages to and from the dora formats in dora/README.md.

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <ackermann_msgs/msg/ackermann_drive_stamped.hpp>
#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <geometry_msgs/msg/transform_stamped.hpp>
#include <geometry_msgs/msg/twist.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp/serialization.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/nav_sat_fix.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <sensor_msgs/point_cloud2_iterator.hpp>
#include <std_msgs/msg/empty.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_msgs/msg/u_int8.hpp>

#include "dora_msg.hpp"

namespace composite_sensing
{

namespace dm = hound_mapping::dora_msg;

/** The process's dora node. Its thread hands inputs to their handlers and shuts rclcpp down when dora says stop. */
class DoraIo
{
public:
  using Handler = std::function<void(const dm::Message &)>;

  static DoraIo & get()
  {
    static DoraIo * io = new DoraIo;  // never destroyed: its thread waits inside dora until the process ends
    return *io;
  }

  void send(const std::string & id, const dm::ArrPtr & msg)
  {
    try {
      node_.send(id, msg);
    } catch (const std::exception & e) {  // while dora stops the graph; must not take a sensor thread down
      static rclcpp::Clock clock(RCL_STEADY_TIME);
      RCLCPP_WARN_THROTTLE(rclcpp::get_logger("dora"), clock, 2000, "output %s: %s", id.c_str(), e.what());
    }
  }

  /** Until the result is dropped. id "*": every input without its own handler. */
  std::shared_ptr<void> on(const std::string & id, Handler handler)
  {
    std::lock_guard<std::mutex> lk(mu_);
    if (!handlers_.emplace(id, std::move(handler)).second) {
      throw std::runtime_error("dora input " + id + " has two readers");
    }
    return std::shared_ptr<void>(
      nullptr, [this, id](void *) {
        std::lock_guard<std::mutex> lock(mu_);
        handlers_.erase(id);
      });
  }

private:
  DoraIo()
  {
    std::thread([this] {loop();}).detach();
  }

  void loop()
  {
    std::string id;
    dm::Message msg;
    for (;;) {
      id.clear();
      try {
        const auto ev = node_.next(&id, &msg);
        // Also when all inputs are closed: every node needs a dora/timer input (dora/dataflow.py adds "tick").
        if (ev == dm::Node::Ev::Stop) {
          break;
        }
        if (ev != dm::Node::Ev::Input) {
          continue;
        }
        std::lock_guard<std::mutex> lk(mu_);
        auto h = handlers_.find(id);
        if (h == handlers_.end()) {
          h = handlers_.find("*");
        }
        if (h != handlers_.end()) {
          h->second(msg);
        }
      } catch (const std::exception & e) {
        if (id != "tick") {  // a dora timer sends no message
          RCLCPP_ERROR(rclcpp::get_logger("dora"), "input %s: %s", id.c_str(), e.what());
        }
      }
    }
    rclcpp::shutdown();
  }

  dm::Node node_;
  std::mutex mu_;
  std::map<std::string, Handler> handlers_;
};

// ---------------------------------------------------------------------------------------------------- helpers
inline int64_t to_ns(const builtin_interfaces::msg::Time & t)
{
  return static_cast<int64_t>(t.sec) * 1000000000LL + t.nanosec;
}
inline builtin_interfaces::msg::Time from_ns(int64_t ns)
{
  builtin_interfaces::msg::Time t;
  t.sec = static_cast<int32_t>(ns / 1000000000LL);
  t.nanosec = static_cast<uint32_t>(ns % 1000000000LL);
  return t;
}

inline std::vector<dm::Field> dora_head(const std_msgs::msg::Header & h, const std::string & topic)
{
  const int64_t ns = to_ns(h.stamp);
  return {{"stamp", dm::arr_f64(static_cast<double>(ns) * 1e-9)}, {"stamp_ns", dm::arr_i64(ns)},
    {"frame_id", dm::arr_str(h.frame_id)}, {"topic", dm::arr_str(topic)}};
}
inline void dora_head(const dm::View & b, std_msgs::msg::Header & h)
{
  h.stamp = from_ns(b["stamp_ns"].i64());
  h.frame_id = b.has("frame_id") ? b["frame_id"].str() : "";
}

inline dm::ArrPtr arr_f64s(const double * v, int64_t n) {return dm::arr_nd(v, n * sizeof(double), {n}, "<f8");}
template<size_t N>
dm::ArrPtr arr_f64s(const std::array<double, N> & v) {return arr_f64s(v.data(), N);}

/** N doubles of field `key`; false when the message does not have it. */
inline bool read_f64s(const dm::View & b, const std::string & key, double * out, size_t n)
{
  if (!b.has(key)) {
    return false;
  }
  const dm::Nd a = b[key].nd();
  if (a.dtype != "<f8" || a.count() != n) {
    throw dm::Error(key + ": expected " + std::to_string(n) + " doubles");
  }
  std::memcpy(out, a.data, n * sizeof(double));
  return true;
}

template<class T>
std::array<double, 7> pose7(const T & p, const geometry_msgs::msg::Quaternion & q)
{
  return {p.x, p.y, p.z, q.w, q.x, q.y, q.z};
}
template<class T>
void pose7(const std::array<double, 7> & v, T & p, geometry_msgs::msg::Quaternion & q)
{
  p.x = v[0];
  p.y = v[1];
  p.z = v[2];
  q.w = v[3];
  q.x = v[4];
  q.y = v[5];
  q.z = v[6];
}

// ---------------------------------------------------------------------------------------------------- formats
/**
 * Any other ROS message: its CDR bytes. shortcut: only ROS-aware readers understand these (the bridge, Python's
 * rosbags); give a type its own format here when a dora node must read it.
 */
template<class M>
dm::ArrPtr dora_encode(const M & msg, const std::string & topic, bool latched)
{
  static const rclcpp::Serialization<M> ser;
  rclcpp::SerializedMessage raw;
  ser.serialize_message(&msg, &raw);
  const auto & r = raw.get_rcl_serialized_message();
  const int64_t n = static_cast<int64_t>(r.buffer_length);
  return dm::encode(
    "ros", {{"topic", dm::arr_str(topic)}, {"ros_type", dm::arr_str(rosidl_generator_traits::name<M>())},
      {"latched", dm::arr_bool(latched)}, {"data", dm::arr_nd(r.buffer, r.buffer_length, {n}, "|u1")}});
}
inline rclcpp::SerializedMessage dora_cdr(const dm::View & b)
{
  const dm::Nd d = b["data"].nd();
  rclcpp::SerializedMessage raw(d.nbytes);
  auto & r = raw.get_rcl_serialized_message();
  std::memcpy(r.buffer, d.data, d.nbytes);
  r.buffer_length = d.nbytes;
  return raw;
}
template<class M>
void dora_decode(const dm::Message & m, M & msg)
{
  if (m.type != "ros" || m.body["ros_type"].str() != rosidl_generator_traits::name<M>()) {
    throw dm::Error(std::string("expected a ") + rosidl_generator_traits::name<M>() + ", got " + m.type);
  }
  static const rclcpp::Serialization<M> ser;
  const auto raw = dora_cdr(m.body);
  ser.deserialize_message(&raw, &msg);
}

inline void expect(const dm::Message & m, const char * type)
{
  if (m.type != type) {
    throw dm::Error(std::string("expected a ") + type + ", got " + m.type);
  }
}

inline dm::ArrPtr dora_encode(const nav_msgs::msg::Odometry & m, const std::string & topic, bool)
{
  auto f = dora_head(m.header, topic);
  const auto & v = m.twist.twist;
  const std::array<double, 6> twist{v.linear.x, v.linear.y, v.linear.z, v.angular.x, v.angular.y, v.angular.z};
  f.push_back({"child_frame_id", dm::arr_str(m.child_frame_id)});
  f.push_back({"pose", arr_f64s(pose7(m.pose.pose.position, m.pose.pose.orientation))});
  f.push_back({"pose_covariance", arr_f64s(m.pose.covariance)});
  f.push_back({"twist", arr_f64s(twist)});
  f.push_back({"twist_covariance", arr_f64s(m.twist.covariance)});
  return dm::encode("odometry", f);
}
inline void dora_decode(const dm::Message & m, nav_msgs::msg::Odometry & msg)
{
  expect(m, "odometry");
  const auto & b = m.body;
  dora_head(b, msg.header);
  msg.child_frame_id = b.has("child_frame_id") ? b["child_frame_id"].str() : "";
  std::array<double, 7> p{};
  if (!read_f64s(b, "pose", p.data(), 7)) {
    throw dm::Error("odometry without pose");
  }
  pose7(p, msg.pose.pose.position, msg.pose.pose.orientation);
  std::array<double, 6> t{};
  read_f64s(b, "twist", t.data(), 6);
  auto & v = msg.twist.twist;
  v.linear.x = t[0];
  v.linear.y = t[1];
  v.linear.z = t[2];
  v.angular.x = t[3];
  v.angular.y = t[4];
  v.angular.z = t[5];
  msg.pose.covariance[0] = msg.twist.covariance[0] = -1.0;  // unknown
  read_f64s(b, "pose_covariance", msg.pose.covariance.data(), 36);
  read_f64s(b, "twist_covariance", msg.twist.covariance.data(), 36);
}

inline dm::ArrPtr dora_encode(const sensor_msgs::msg::Imu & m, const std::string & topic, bool)
{
  auto f = dora_head(m.header, topic);
  const auto & a = m.linear_acceleration;
  const auto & g = m.angular_velocity;
  const auto & q = m.orientation;
  f.push_back({"accel", arr_f64s(std::array<double, 3>{a.x, a.y, a.z})});
  f.push_back({"gyro", arr_f64s(std::array<double, 3>{g.x, g.y, g.z})});
  f.push_back({"orientation", arr_f64s(std::array<double, 4>{q.w, q.x, q.y, q.z})});
  f.push_back({"orientation_covariance", arr_f64s(m.orientation_covariance)});
  return dm::encode("imu", f);
}
inline void dora_decode(const dm::Message & m, sensor_msgs::msg::Imu & msg)
{
  expect(m, "imu");
  dora_head(m.body, msg.header);
  std::array<double, 3> a{}, g{};
  std::array<double, 4> q{1, 0, 0, 0};
  if (!read_f64s(m.body, "accel", a.data(), 3) || !read_f64s(m.body, "gyro", g.data(), 3)) {
    throw dm::Error("imu without accel or gyro");
  }
  msg.linear_acceleration.x = a[0];
  msg.linear_acceleration.y = a[1];
  msg.linear_acceleration.z = a[2];
  msg.angular_velocity.x = g[0];
  msg.angular_velocity.y = g[1];
  msg.angular_velocity.z = g[2];
  if (!read_f64s(m.body, "orientation", q.data(), 4)) {
    msg.orientation_covariance[0] = -1.0;  // unknown
  }
  msg.orientation.w = q[0];
  msg.orientation.x = q[1];
  msg.orientation.y = q[2];
  msg.orientation.z = q[3];
  read_f64s(m.body, "orientation_covariance", msg.orientation_covariance.data(), 9);
}

inline dm::ArrPtr dora_encode(const sensor_msgs::msg::NavSatFix & m, const std::string & topic, bool)
{
  auto f = dora_head(m.header, topic);
  f.push_back({"lat", dm::arr_f64(m.latitude)});
  f.push_back({"lon", dm::arr_f64(m.longitude)});
  f.push_back({"alt", dm::arr_f64(m.altitude)});
  f.push_back({"status", dm::arr_i64(m.status.status)});
  f.push_back({"service", dm::arr_i64(m.status.service)});
  f.push_back({"covariance", arr_f64s(m.position_covariance)});
  f.push_back({"covariance_type", dm::arr_i64(m.position_covariance_type)});
  return dm::encode("gps_fix", f);
}
inline void dora_decode(const dm::Message & m, sensor_msgs::msg::NavSatFix & msg)
{
  expect(m, "gps_fix");
  const auto & b = m.body;
  dora_head(b, msg.header);
  msg.latitude = b["lat"].f64();
  msg.longitude = b["lon"].f64();
  msg.altitude = b["alt"].f64();
  msg.status.status = static_cast<int8_t>(b["status"].i64());
  msg.status.service = b.has("service") ? static_cast<uint16_t>(b["service"].i64()) : 0;
  read_f64s(b, "covariance", msg.position_covariance.data(), 9);
  msg.position_covariance_type = b.has("covariance_type") ? static_cast<uint8_t>(b["covariance_type"].i64()) : 0;
}

/** Health and diagnostics. hardware_id is not sent. */
inline dm::ArrPtr dora_encode(const diagnostic_msgs::msg::DiagnosticArray & m, const std::string & topic, bool)
{
  auto f = dora_head(m.header, topic);
  std::vector<dm::ArrPtr> status;
  for (const auto & s : m.status) {
    std::vector<std::pair<std::string, std::string>> values;
    for (const auto & kv : s.values) {
      values.emplace_back(kv.key, kv.value);
    }
    status.push_back(dm::arr_status(s.name, s.level, s.message, values));
  }
  f.push_back({"status", dm::arr_list(status)});
  return dm::encode("diagnostics", f);
}
inline void dora_decode(const dm::Message & m, diagnostic_msgs::msg::DiagnosticArray & msg)
{
  expect(m, "diagnostics");
  dora_head(m.body, msg.header);
  const auto status = m.body["status"];
  msg.status.resize(status.list_size());
  for (size_t i = 0; i < msg.status.size(); ++i) {
    const auto s = status.at(i);
    msg.status[i].name = s["name"].str();
    msg.status[i].level = static_cast<uint8_t>(s["level"].i64());
    msg.status[i].message = s["message"].str();
    const auto values = s["values"];
    msg.status[i].values.resize(values.list_size());
    for (size_t k = 0; k < msg.status[i].values.size(); ++k) {
      msg.status[i].values[k].key = values.at(k)["key"].str();
      msg.status[i].values[k].value = values.at(k)["value"].str();
    }
  }
}

/** The FCU node's control state. The layout's labels are not sent. */
inline dm::ArrPtr dora_encode(const std_msgs::msg::Float64MultiArray & m, const std::string & topic, bool)
{
  return dm::encode(
    "f64_array", {{"topic", dm::arr_str(topic)},
      {"data", arr_f64s(m.data.data(), static_cast<int64_t>(m.data.size()))}});
}
inline void dora_decode(const dm::Message & m, std_msgs::msg::Float64MultiArray & msg)
{
  expect(m, "f64_array");
  msg.data.resize(m.body["data"].nd().count());
  read_f64s(m.body, "data", msg.data.data(), msg.data.size());
}

inline dm::ArrPtr dora_encode(const std_msgs::msg::UInt8 & m, const std::string & topic, bool)
{
  return dm::encode("u8", {{"topic", dm::arr_str(topic)}, {"data", dm::arr_i64(m.data)}});
}
inline void dora_decode(const dm::Message & m, std_msgs::msg::UInt8 & msg)
{
  expect(m, "u8");
  msg.data = static_cast<uint8_t>(m.body["data"].i64());
}

/** A mission: poses f64 [N,7]. The poses' own headers are not sent. */
inline dm::ArrPtr dora_encode(const nav_msgs::msg::Path & m, const std::string & topic, bool latched)
{
  std::vector<double> v;
  for (const auto & p : m.poses) {
    const auto a = pose7(p.pose.position, p.pose.orientation);
    v.insert(v.end(), a.begin(), a.end());
  }
  v.reserve(1);  // an empty path still needs an address
  auto f = dora_head(m.header, topic);
  f.push_back({"latched", dm::arr_bool(latched)});
  f.push_back({"poses", dm::arr_nd(v.data(), v.size() * sizeof(double), {static_cast<int64_t>(m.poses.size()), 7}, "<f8")});
  return dm::encode("path", f);
}
inline void dora_decode(const dm::Message & m, nav_msgs::msg::Path & msg)
{
  expect(m, "path");
  dora_head(m.body, msg.header);
  const dm::Nd a = m.body["poses"].nd();
  if (a.dtype != "<f8" || a.shape.size() != 2 || a.shape[1] != 7) {
    throw dm::Error("path: poses must be f64 [N,7]");
  }
  msg.poses.resize(static_cast<size_t>(a.shape[0]));
  for (size_t i = 0; i < msg.poses.size(); ++i) {
    std::array<double, 7> v{};
    std::memcpy(v.data(), a.as<double>() + i * 7, sizeof(v));
    msg.poses[i].header = msg.header;
    pose7(v, msg.poses[i].pose.position, msg.poses[i].pose.orientation);
  }
}

// Commands to the FCU node. Nothing in C++ sends them.
inline void dora_decode(const dm::Message & m, ackermann_msgs::msg::AckermannDriveStamped & msg)
{
  expect(m, "drive_command");
  dora_head(m.body, msg.header);
  msg.drive.steering_angle = static_cast<float>(m.body["steering_angle"].f64());
  msg.drive.speed = static_cast<float>(m.body["speed"].f64());
}
inline void dora_decode(const dm::Message & m, geometry_msgs::msg::Twist & msg)
{
  expect(m, "twist_command");
  msg.linear.x = m.body["vx"].f64();
  msg.linear.y = m.body["vy"].f64();
  msg.angular.z = m.body["wz"].f64();
}
inline void dora_decode(const dm::Message & m, std_msgs::msg::Empty &) {expect(m, "empty");}
inline void dora_decode(const dm::Message & m, std_msgs::msg::String & msg)
{
  expect(m, "text");
  msg.data = m.body["text"].str();
}

/** Fields x, y, z, intensity and time (seconds after the stamp), all float32, as the lidar node writes them. */
inline dm::ArrPtr dora_encode(const sensor_msgs::msg::PointCloud2 & m, const std::string & topic, bool)
{
  const size_t n = static_cast<size_t>(m.width) * m.height;
  std::vector<float> xyz(n * 3), intensity(n), time(n);
  sensor_msgs::PointCloud2ConstIterator<float> x(m, "x"), y(m, "y"), z(m, "z"), c(m, "intensity"), t(m, "time");
  for (size_t i = 0; i < n; ++i, ++x, ++y, ++z, ++c, ++t) {
    xyz[i * 3] = *x;
    xyz[i * 3 + 1] = *y;
    xyz[i * 3 + 2] = *z;
    intensity[i] = *c;
    time[i] = *t;
  }
  const int64_t k = static_cast<int64_t>(n);
  auto f = dora_head(m.header, topic);
  f.push_back({"points", dm::arr_nd(xyz.data(), n * 12, {k, 3}, "<f4")});
  f.push_back({"intensity", dm::arr_nd(intensity.data(), n * 4, {k}, "<f4")});
  f.push_back({"time", dm::arr_nd(time.data(), n * 4, {k}, "<f4")});
  return dm::encode("lidar_scan", f);
}
inline void dora_decode(const dm::Message & m, sensor_msgs::msg::PointCloud2 & msg)
{
  expect(m, "lidar_scan");
  const auto & b = m.body;
  dora_head(b, msg.header);
  const dm::Nd p = b["points"].nd();
  if (p.dtype != "<f4" || p.shape.size() != 2 || p.shape[1] != 3) {
    throw dm::Error("lidar_scan: points must be f32 [N,3]");
  }
  const size_t n = static_cast<size_t>(p.shape[0]);
  const auto extra = [&b, n](const char * key, dm::Nd & a) -> const float * {
      if (!b.has(key)) {
        return nullptr;
      }
      a = b[key].nd();
      if (a.dtype != "<f4" || a.count() != n) {
        throw dm::Error(std::string("lidar_scan: ") + key + " must be f32 [N]");
      }
      return a.as<float>();
    };
  dm::Nd ia, ta;
  const float * xyz = p.as<float>(), * intensity = extra("intensity", ia), * time = extra("time", ta);
  msg.height = 1;
  msg.width = static_cast<uint32_t>(n);
  msg.is_dense = false;
  sensor_msgs::PointCloud2Modifier mod(msg);
  using F = sensor_msgs::msg::PointField;
  mod.setPointCloud2Fields(
    5, "x", 1, F::FLOAT32, "y", 1, F::FLOAT32, "z", 1, F::FLOAT32, "intensity", 1, F::FLOAT32, "time", 1, F::FLOAT32);
  float * out = reinterpret_cast<float *>(msg.data.data());
  for (size_t i = 0; i < n; ++i, out += 5) {
    std::memcpy(out, xyz + i * 3, 12);
    out[3] = intensity ? intensity[i] : 0.f;
    out[4] = time ? time[i] : 0.f;
  }
}

/** Depth goes out as metres (0 = no depth), color as RGB. Not valid: a blank image of a camera that gives none. */
inline dm::ArrPtr dora_encode_frame(
  const sensor_msgs::msg::Image & im, const sensor_msgs::msg::CameraInfo & info, const std::string & camera,
  const std::string & image_topic, const std::string & info_topic, bool valid = true)
{
  const int64_t h = im.height, w = im.width;
  auto f = dora_head(im.header, image_topic);
  f.push_back({"info_topic", dm::arr_str(info_topic)});
  f.push_back({"name", dm::arr_str(camera)});
  f.push_back({"valid", dm::arr_bool(valid)});
  f.push_back({"encoding", dm::arr_str(im.encoding)});
  f.push_back({"intrinsics", dm::arr_nd(info.k.data(), 9 * sizeof(double), {3, 3}, "<f8")});
  f.push_back({"distortion_model", dm::arr_str(info.distortion_model)});
  f.push_back({"distortion", arr_f64s(info.d.data(), static_cast<int64_t>(info.d.size()))});
  if (im.encoding == "16UC1") {
    std::vector<float> m(static_cast<size_t>(h * w));
    for (int64_t y = 0; y < h; ++y) {
      const auto * row = reinterpret_cast<const uint16_t *>(im.data.data() + y * im.step);
      for (int64_t x = 0; x < w; ++x) {
        m[static_cast<size_t>(y * w + x)] = static_cast<float>(row[x]) * 0.001f;
      }
    }
    f.push_back({"depth", dm::arr_nd(m.data(), m.size() * 4, {h, w}, "<f4")});
  } else if (im.encoding == "32FC1" && im.step == w * 4) {
    f.push_back({"depth", dm::arr_nd(im.data.data(), im.data.size(), {h, w}, "<f4")});
  } else if (im.encoding == "rgb8" && im.step == w * 3) {
    f.push_back({"rgb", dm::arr_nd(im.data.data(), im.data.size(), {h, w, 3}, "|u1")});
  } else {
    throw dm::Error("camera_frame: cannot send " + im.encoding + " with step " + std::to_string(im.step));
  }
  return dm::encode("camera_frame", f);
}
inline void dora_decode_frame(
  const dm::Message & m, sensor_msgs::msg::Image & im, sensor_msgs::msg::CameraInfo & info)
{
  expect(m, "camera_frame");
  const auto & b = m.body;
  dora_head(b, im.header);
  const bool depth = b.has("depth");
  const dm::Nd px = b[depth ? "depth" : "rgb"].nd();
  if (px.shape.size() < 2) {
    throw dm::Error("camera_frame: bad image shape");
  }
  im.height = static_cast<uint32_t>(px.shape[0]);
  im.width = static_cast<uint32_t>(px.shape[1]);
  im.encoding = b.has("encoding") ? b["encoding"].str() : (depth ? "32FC1" : "rgb8");
  if (im.encoding == "16UC1") {  // as the camera gave it
    im.step = im.width * 2;
    im.data.resize(static_cast<size_t>(im.step) * im.height);
    auto * mm = reinterpret_cast<uint16_t *>(im.data.data());
    const float * d = px.as<float>();
    for (size_t i = 0; i < px.count(); ++i) {
      mm[i] = static_cast<uint16_t>(std::lround(d[i] * 1000.f));
    }
  } else {
    im.step = static_cast<uint32_t>(px.nbytes / im.height);
    im.data.assign(px.data, px.data + px.nbytes);
  }
  info.header = im.header;
  info.width = im.width;
  info.height = im.height;
  read_f64s(b, "intrinsics", info.k.data(), 9);
  info.distortion_model = b.has("distortion_model") ? b["distortion_model"].str() : "plumb_bob";
  info.d.assign(b.has("distortion") ? b["distortion"].nd().count() : 5, 0.0);
  read_f64s(b, "distortion", info.d.data(), info.d.size());
  info.r = {1, 0, 0, 0, 1, 0, 0, 0, 1};
  info.p = {info.k[0], 0, info.k[2], 0, 0, info.k[4], info.k[5], 0, 0, 0, 1, 0};
}

inline dm::ArrPtr dora_encode_tf(const std::vector<geometry_msgs::msg::TransformStamped> & tfs, bool is_static)
{
  std::vector<dm::Field> items;
  for (const auto & t : tfs) {
    items.push_back(
      {"i" + std::to_string(items.size()), dm::arr_struct(
          {{"parent", dm::arr_str(t.header.frame_id)}, {"child", dm::arr_str(t.child_frame_id)},
            {"stamp_ns", dm::arr_i64(to_ns(t.header.stamp))},
            {"pose", arr_f64s(pose7(t.transform.translation, t.transform.rotation))}})});
  }
  return dm::encode(
    is_static ? "static_tf" : "tf",
    {{"transforms", dm::arr_struct({{"__list__", dm::arr_bool(true)}, {"items", dm::arr_struct(items)}})}});
}
inline std::vector<geometry_msgs::msg::TransformStamped> dora_decode_tf(const dm::Message & m)
{
  std::vector<geometry_msgs::msg::TransformStamped> out;
  const auto list = m.body["transforms"];
  for (size_t i = 0; i < list.list_size(); ++i) {
    const auto t = list.at(i);
    geometry_msgs::msg::TransformStamped tf;
    tf.header.frame_id = t["parent"].str();
    tf.child_frame_id = t["child"].str();
    tf.header.stamp = from_ns(t.has("stamp_ns") ? t["stamp_ns"].i64() : 0);
    std::array<double, 7> p{};
    read_f64s(t, "pose", p.data(), 7);
    pose7(p, tf.transform.translation, tf.transform.rotation);
    out.push_back(tf);
  }
  return out;
}

}  // namespace composite_sensing
