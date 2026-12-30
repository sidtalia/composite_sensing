// The messages between the FCU node and the planner: what the ROS message holds must come back, and commands decode.
#include <cstdio>

#include "composite_sensing/dora_io.hpp"

using namespace composite_sensing;

namespace
{
int failures = 0;

void check(bool ok, const char * what)
{
  std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
  failures += !ok;
}

template<class M>
void round_trip(const M & in, const char * what)
{
  const auto m = dm::decode(dora_encode(in, "/a/topic", false));
  M out;
  dora_decode(m, out);
  check(out == in && m.body["topic"].str() == "/a/topic", what);
}

template<class M>
M command(const std::string & type, const std::vector<dm::Field> & body)
{
  M out;
  dora_decode(dm::decode(dm::encode(type, body)), out);
  return out;
}
}  // namespace

int main()
{
  std_msgs::msg::Float64MultiArray state;
  state.data = {1.5, -2, 3};
  round_trip(state, "f64_array");
  std_msgs::msg::UInt8 fix_type;
  fix_type.data = 6;
  round_trip(fix_type, "u8");

  nav_msgs::msg::Path path;
  path.header.stamp.sec = 1798547391;
  path.header.stamp.nanosec = 123456789;
  path.header.frame_id = "wgs84";
  round_trip(path, "path without poses");
  path.poses.resize(2);
  path.poses[0].header = path.poses[1].header = path.header;
  path.poses[1].pose.position.x = 47.123456789;
  path.poses[1].pose.orientation.z = .5;
  round_trip(path, "path");

  const auto drive = command<ackermann_msgs::msg::AckermannDriveStamped>(
    "drive_command", {{"stamp_ns", dm::arr_i64(5)}, {"steering_angle", dm::arr_f64(-.25)}, {"speed", dm::arr_f64(1.5)}});
  check(drive.drive.steering_angle == -.25f && drive.drive.speed == 1.5f, "drive_command");
  const auto twist = command<geometry_msgs::msg::Twist>(
    "twist_command", {{"vx", dm::arr_f64(1)}, {"vy", dm::arr_f64(2)}, {"wz", dm::arr_f64(3)}});
  check(twist.linear.x == 1 && twist.linear.y == 2 && twist.angular.z == 3, "twist_command");
  check(command<std_msgs::msg::String>("text", {{"text", dm::arr_str("MFT200")}}).data == "MFT200", "text");

  bool threw = false;
  try {
    command<ackermann_msgs::msg::AckermannDriveStamped>("twist_command", {{"vx", dm::arr_f64(1)}});
  } catch (const dm::Error &) {
    threw = true;
  }
  check(threw, "a drive command of the wrong type is an error");
  return failures != 0;
}
