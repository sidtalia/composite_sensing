// Every message format, ROS -> dora -> ROS: all that the message can hold must come back. No dora graph needed.
#include <cstdio>
#include <numeric>

#include <diagnostic_msgs/msg/diagnostic_array.hpp>

#include "composite_sensing/fake_sensor.hpp"
#include "composite_sensing/timings.hpp"

using namespace composite_sensing;

namespace
{
int failures = 0;

void check(bool ok, const char * what)
{
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  failures += !ok;
}

std_msgs::msg::Header header()
{
  std_msgs::msg::Header h;
  h.stamp.sec = 1798547391;
  h.stamp.nanosec = 123456789;  // a double would lose the last digits
  h.frame_id = "frame";
  return h;
}

template<class M>
void round_trip(const M & in, const char * what)
{
  const auto m = dm::decode(dora_encode(in, "/a/topic", false));
  M out;
  dora_decode(m, out);
  check(out == in && m.body["topic"].str() == "/a/topic", what);
}

void frame(const std::string & encoding, size_t pixel_bytes, const char * what)
{
  sensor_msgs::msg::Image im, im2;
  sensor_msgs::msg::CameraInfo info, info2;
  im.header = info.header = header();
  im.width = info.width = 6;
  im.height = info.height = 4;
  im.encoding = encoding;
  im.step = static_cast<uint32_t>(6 * pixel_bytes);
  im.data.resize(im.step * 4);
  std::iota(im.data.begin(), im.data.end(), 1);
  info.k = {500, 0, 3, 0, 501, 2, 0, 0, 1};
  info.d = {.1, .2, .3, .4, .5};
  info.distortion_model = "plumb_bob";
  dora_decode_frame(dm::decode(dora_encode_frame(im, info, "front", "/i", "/c")), im2, info2);
  const auto blank = dm::decode(dora_encode_frame(im, info, "front", "/i", "/c", false));
  check(!blank.body["valid"].boolean(), "a blank frame says that it is not valid");
  check(im2 == im && info2.k == info.k && info2.d == info.d && info2.width == 6 && info2.header == info.header, what);
}
}  // namespace

int main()
{
  nav_msgs::msg::Odometry o;
  o.header = header();
  o.child_frame_id = "base";
  o.pose.pose.position.x = 1.5;
  o.pose.pose.orientation.w = .6;
  o.pose.pose.orientation.z = .8;
  o.twist.twist.linear.y = -2;
  o.twist.twist.angular.z = .3;
  std::iota(o.pose.covariance.begin(), o.pose.covariance.end(), 1.);
  std::iota(o.twist.covariance.begin(), o.twist.covariance.end(), 50.);
  round_trip(o, "odometry");

  sensor_msgs::msg::Imu i;
  i.header = header();
  i.linear_acceleration.z = 9.8;
  i.angular_velocity.x = .1;
  i.orientation.w = 1;
  i.orientation_covariance[0] = -1;
  round_trip(i, "imu");

  sensor_msgs::msg::NavSatFix g;
  g.header = header();
  g.latitude = 47.123456789;
  g.longitude = -122.3;
  g.altitude = 60;
  g.status.status = 2;
  g.status.service = 1;
  g.position_covariance = {1, 0, 0, 0, 2, 0, 0, 0, 3};
  g.position_covariance_type = 2;
  round_trip(g, "gps_fix");

  using hound_mapping::Timings;
  for (int k = 1; k <= 100; ++k) {
    Timings::get().add("part", k);
  }
  check(Timings::get().values()[0].second == "p50 51.000 p95 95.000 n 100", "p50 and p95 of 1 to 100");
  for (int k = 0; k < 500; ++k) {
    Timings::get().add("part", 7);
  }
  check(Timings::get().values()[0].second == "p50 7.000 p95 7.000 n 600", "only the last 500 runs count");

  diagnostic_msgs::msg::DiagnosticArray d;
  d.header = header();
  round_trip(d, "diagnostics without a status");
  d.status.resize(2);
  d.status[1].name = "node";
  d.status[1].level = 2;
  d.status[1].message = "words";
  d.status[1].values.resize(2);
  d.status[1].values[0].key = Timings::get().values()[0].first;
  d.status[1].values[0].value = Timings::get().values()[0].second;
  round_trip(d, "diagnostics");

  round_trip(header(), "any other ROS message");  // no own format: CDR

  sensor_msgs::msg::PointCloud2 c;
  c.header = header();
  c.height = 1;
  c.width = 3;
  sensor_msgs::PointCloud2Modifier mod(c);
  using F = sensor_msgs::msg::PointField;
  mod.setPointCloud2Fields(
    5, "x", 1, F::FLOAT32, "y", 1, F::FLOAT32, "z", 1, F::FLOAT32, "intensity", 1, F::FLOAT32, "time", 1, F::FLOAT32);
  std::iota(reinterpret_cast<float *>(c.data.data()), reinterpret_cast<float *>(c.data.data()) + 15, .5f);
  round_trip(c, "lidar_scan");
  sensor_msgs::msg::PointCloud2 empty = c;
  empty.width = 0;
  empty.row_step = 0;
  empty.data.clear();
  round_trip(empty, "lidar_scan without points");

  frame("rgb8", 3, "color");
  frame("16UC1", 2, "depth in mm, every value");
  frame("32FC1", 4, "depth in m");

  geometry_msgs::msg::TransformStamped t;
  t.header = header();
  t.child_frame_id = "child";
  t.transform.translation.y = 3;
  t.transform.rotation.w = 1;
  const std::vector<geometry_msgs::msg::TransformStamped> tfs{t, t};
  check(dora_decode_tf(dm::decode(dora_encode_tf(tfs, true))) == tfs, "transforms");

  bool threw = false;
  try {
    dora_decode(dm::decode(dora_encode(i, "/t", false)), o);
  } catch (const dm::Error &) {
    threw = true;
  }
  check(threw, "a message of the wrong type is an error");
  return failures != 0;
}
