#include <gtest/gtest.h>

#include <chrono>
#include <limits>
#include <thread>

#include <rclcpp/rclcpp.hpp>

#include "composite_sensing/fcu/ackermann_ll_controller.hpp"
#include "composite_sensing/fcu/mavlink_bridge.hpp"

using namespace composite_sensing::fcu;  // NOLINT
using std::chrono::milliseconds;

// The bridge has no link, so it swallows what the controller sends; the status says what it did.
class AckermannTest : public ::testing::Test
{
protected:
  void make(bool auto_resume)
  {
    AckermannLlController::Params p;
    p.hold.auto_resume = auto_resume;
    p.hold.resume_after_s = 0.05;
    p.lidar_timeout_s = 0.15;
    ctrl = std::make_unique<AckermannLlController>(bridge, p);
    imu.az = 9.81f;
  }

  void mode(bool guided)
  {
    FcuStateSample st;
    st.armed = true;
    st.guided = guided;
    ctrl->update_mode(st);
  }

  void rc(float mode_pwm)
  {
    RcSample s;
    s.nchan = 8;
    s.channels.fill(1500.0f);
    s.channels[2] = 2000.0f;
    s.channels[4] = mode_pwm;
    ctrl->update_rc(s);
  }

  /// ms of 5 ms ticks with every input good, except what the arguments leave out.
  LlStatus run(int ms, bool cmd = true, bool vesc = true, bool lidar = true)
  {
    LlStatus st;
    for (int t = 0; t < ms; t += 5) {
      std::this_thread::sleep_for(milliseconds(5));
      if (cmd) {ctrl->update_auto(0.1f, 1.0f);}
      if (vesc) {ctrl->update_vesc(VescSample{});}
      if (lidar) {ctrl->update_lidar_ok();}
      rc(switch_pwm);
      st = ctrl->tick_imu(imu);
    }
    return st;
  }

  MavlinkBridge bridge{
    MavlinkBridge::Config{}, rclcpp::get_logger("test"), std::make_shared<rclcpp::Clock>()};
  std::unique_ptr<AckermannLlController> ctrl;
  ImuSample imu;
  float switch_pwm{1900.0f};
};

TEST_F(AckermannTest, StaleCommandHoldsAndResumes)
{
  make(true);
  mode(true);
  EXPECT_TRUE(run(20).active);
  LlStatus st = run(150, false);
  EXPECT_TRUE(st.hold);
  EXPECT_FALSE(st.active);
  EXPECT_EQ(st.hold_reason, "stale_command");
  EXPECT_TRUE(run(20).hold);  // fresh again, but not for long enough
  // Good for long enough, but the last heartbeat is from before the hold: neutral, not driving.
  st = run(80);
  EXPECT_FALSE(st.hold);
  EXPECT_FALSE(st.active);
  mode(false);  // ArduPilot reports HOLD
  EXPECT_FALSE(run(10).active);
  mode(true);
  EXPECT_TRUE(run(10).active);
}

TEST_F(AckermannTest, SwitchRecovery)
{
  make(false);
  mode(true);
  EXPECT_TRUE(run(20).active);
  EXPECT_EQ(run(150, true, false).hold_reason, "no_vesc");
  EXPECT_TRUE(run(150).hold);
  switch_pwm = 1000.0f;
  EXPECT_FALSE(run(10).hold);
  switch_pwm = 1900.0f;
  EXPECT_TRUE(run(10).active);
}

TEST_F(AckermannTest, NanAndSilence)
{
  make(true);
  mode(true);
  EXPECT_TRUE(run(20).active);
  ctrl->update_auto(std::numeric_limits<float>::quiet_NaN(), 1.0f);
  EXPECT_EQ(ctrl->tick_imu(imu).hold_reason, "nan_command");
  run(80);
  mode(true);
  EXPECT_TRUE(run(10).active);
  imu.gx = std::numeric_limits<float>::quiet_NaN();
  EXPECT_EQ(ctrl->tick_imu(imu).hold_reason, "nan_sensor");
  imu.gx = 0.0f;
  run(80);
  mode(true);
  EXPECT_TRUE(run(10).active);  // the NaN did not stay in the filtered acceleration
  EXPECT_EQ(ctrl->tick_no_imu().hold_reason, "stale_imu");
  run(80);
  mode(true);
  EXPECT_TRUE(run(10).active);
  EXPECT_EQ(run(250, true, true, false).hold_reason, "lidar_unhealthy");
}

TEST_F(AckermannTest, LostEkfHoldsInAutoOnly)
{
  make(true);
  mode(true);
  EXPECT_TRUE(run(20).active);
  ctrl->update_ekf_lost(true);
  EXPECT_EQ(run(100).hold_reason, "ekf_lost");
  ctrl->update_ekf_lost(false);  // after a reset
  run(80);
  mode(true);
  EXPECT_TRUE(run(10).active);
  switch_pwm = 1500.0f;  // semi: the driver steers, no EKF needed
  ctrl->update_ekf_lost(true);
  EXPECT_FALSE(run(20).hold);
}

TEST_F(AckermannTest, NotEngagedDoesNothing)
{
  make(true);
  mode(false);  // disarmed or not GUIDED
  LlStatus st = run(20, false);
  EXPECT_FALSE(st.hold);
  EXPECT_FALSE(st.active);
  EXPECT_NE(ctrl->health().find("stale_command"), std::string::npos);
}

int main(int argc, char ** argv)
{
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
