#include "composite_sensing/fcu/ackermann_ll_controller.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>

#include "composite_sensing/fcu/ll_controller_registry.hpp"
#include "composite_sensing/fcu/mavlink_bridge.hpp"
#include "composite_sensing/health.hpp"

namespace composite_sensing::fcu
{
namespace
{

constexpr uint32_t kRoverHold = 4;
constexpr uint32_t kRoverGuided = 15;
constexpr double kHeartbeatTimeoutS = 3.0;  // ArduPilot sends it at 1 Hz

}  // namespace

AckermannLlController::AckermannLlController(MavlinkBridge & bridge, const Params & params)
: bridge_(bridge), p_(params), throttle_slew_(params.throttle_delta), hold_(params.hold)
{
  max_rated_speed_ = 2.0f * p_.kv_correction_factor * p_.motor_kv * p_.nominal_voltage /
    std::fabs(p_.erpm_gain);
}

void AckermannLlController::lpf(const Vec3 & measurement, Vec3 & estimate)
{
  estimate.x = p_.LPF_tau * measurement.x + (1.0f - p_.LPF_tau) * estimate.x;
  estimate.y = p_.LPF_tau * measurement.y + (1.0f - p_.LPF_tau) * estimate.y;
  estimate.z = p_.LPF_tau * measurement.z + (1.0f - p_.LPF_tau) * estimate.z;
}

double AckermannLlController::steady_s()
{
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void AckermannLlController::update_vesc(const VescSample & vesc)
{
  std::lock_guard<std::mutex> lock(mu_);
  vesc_t_ = steady_s();
  vesc_nan_ = !std::isfinite(
    vesc.speed + vesc.voltage_input + vesc.duty_cycle + vesc.current_input);
  if (vesc_nan_) {
    return;  // K_drag_ is a running mean: one NaN would stay in it
  }
  wheelspeed_ = vesc.speed / p_.erpm_gain;
  voltage_input_ = vesc.voltage_input;
  const float power_applied = std::fabs(vesc.duty_cycle * vesc.current_input);
  const float Kd_meas = power_applied / std::max(1.0f, fabs(wheelspeed_ * wheelspeed_));
  K_drag_ = std::min(1.0f, std::max(0.0f,
    p_.kd_alpha * Kd_meas + (1.0f - p_.kd_alpha) * K_drag_));
}

void AckermannLlController::update_rc(const RcSample & rc)
{
  if (rc.nchan < 5) {
    return;
  }
  const float * channels = rc.channels.data();
  std::lock_guard<std::mutex> lock(mu_);
  semi_steering_ = p_.steering_max * ((channels[0] - 1500.0f) / 500.0f);
  float throttle_span = p_.throttle_pwm_full - p_.throttle_pwm_zero;
  if (std::fabs(throttle_span) < 1.0f) {
    throttle_span = 1000.0f;
  }
  const float throttle_frac = std::clamp(
    (channels[2] - p_.throttle_pwm_zero) / throttle_span, -1.0f, 1.0f);
  semi_wheelspeed_ = p_.wheelspeed_max * throttle_frac;
  // Auto cap is forward-only: stick at/below trim → 0, full → wheelspeed_max.
  auto_wheelspeed_limit_ = p_.wheelspeed_max * std::max(0.0f, throttle_frac);
  rc_t_ = steady_s();

  const int mode_switch = static_cast<int>(channels[4]);
  if (mode_switch < 1200) {
    switch_pos_ = 0;
  } else if (mode_switch > 1200 && mode_switch < 1800) {
    switch_pos_ = 1;
  } else if (mode_switch > 1800) {
    switch_pos_ = 2;
  } else {
    switch_pos_ = 0;
  }

  if (limits_pub_) {
    ackermann_msgs::msg::AckermannDriveStamped limits;
    limits.header.stamp = rc.stamp;
    limits.drive.speed = auto_wheelspeed_limit_;
    limits_pub_->publish(limits);
  }
}

void AckermannLlController::update_mode(const FcuStateSample & state)
{
  std::lock_guard<std::mutex> lock(mu_);
  state_t_ = steady_s();
  guided_ = state.guided && state.armed;
}

void AckermannLlController::update_auto(float steering_rad, float speed_mps)
{
  std::lock_guard<std::mutex> lock(mu_);
  auto_t_ = steady_s();
  auto_nan_ = !std::isfinite(steering_rad) || !std::isfinite(speed_mps);
  auto_steering_ = steering_rad;
  auto_wheelspeed_ = speed_mps;
}

void AckermannLlController::update_lidar_ok()
{
  std::lock_guard<std::mutex> lock(mu_);
  lidar_ok_t_ = steady_s();
}

void AckermannLlController::update_ekf_lost(bool lost)
{
  std::lock_guard<std::mutex> lock(mu_);
  ekf_lost_ = lost;
}

bool AckermannLlController::update_hold(const ImuSample * imu, double now_s)
{
  const bool imu_nan = imu != nullptr && !std::isfinite(
    imu->ax + imu->ay + imu->az + imu->gx + imu->gy + imu->gz +
    imu->qw + imu->qx + imu->qy + imu->qz);
  hold_.set(HoldReason::kNanCommand, auto_nan_);
  hold_.set(HoldReason::kStaleCommand, now_s - auto_t_ > p_.input_timeout_s);
  hold_.set(
    HoldReason::kLidarUnhealthy,
    p_.lidar_timeout_s > 0.0 && now_s - lidar_ok_t_ > p_.lidar_timeout_s);
  hold_.set(HoldReason::kEkfLost, ekf_lost_);
  hold_.set(HoldReason::kNanSensor, imu_nan || vesc_nan_);
  hold_.set(HoldReason::kStaleImu, imu == nullptr);
  hold_.set(HoldReason::kStaleRc, now_s - rc_t_ > p_.rc_timeout_s);
  hold_.set(HoldReason::kNoFcu, now_s - state_t_ > kHeartbeatTimeoutS);
  hold_.set(HoldReason::kNoVesc, now_s - vesc_t_ > p_.input_timeout_s);
  if (imu != nullptr && !imu_nan) {
    lpf({imu->ax, imu->ay, imu->az}, acc_bf_);
    rot_bf_ = {imu->gx, imu->gy, imu->gz};
    if (imu->has_orientation) {
      roll_ = roll_from_quat(imu->qw, imu->qx, imu->qy, imu->qz);
    }
  }
  // ArduPilot leaves GUIDED when we put it in HOLD, so hold_requested_ stands in for guided_ then.
  const bool engaged = switch_pos_ >= 1 && (guided_ || hold_requested_);
  return hold_.update(
    now_s, !engaged ? HoldMode::Drive::kManual :
    switch_pos_ == 1 ? HoldMode::Drive::kSemi : HoldMode::Drive::kAuto);
}

LlStatus AckermannLlController::hold_status(double now_s) const
{
  LlStatus status;
  status.hold = true;
  status.hold_reason = hold_.reason();
  status.diagnostics.push_back({"hold_s", std::to_string(hold_.held_for(now_s))});
  status.diagnostics.push_back({"flags_now", hold_.flags_text()});
  status.diagnostics.push_back(
    {"ends", p_.hold.auto_resume ?
      "after " + std::to_string(p_.hold.resume_after_s) + " s of good inputs" :
      "when the switch goes to manual and back"});
  return status;
}

std::string AckermannLlController::health() const
{
  std::lock_guard<std::mutex> lock(mu_);
  return hold_.held() ? "hold: " + hold_.reason() : hold_.flags_text();
}

void AckermannLlController::send(float steering_norm, float throttle_duty)
{
  ManualControlCmd mc;
  mc.x = 1000.0f;
  mc.y = -steering_norm * 1000.0f;
  mc.z = std::max(0.0f, throttle_duty * 1000.0f);
  mc.r = 1000.0f;
  bridge_.send_manual_control(mc);
}

LlStatus AckermannLlController::tick(const ImuSample * imu, double now_s)
{
  enum class Do {kNothing, kRelease, kNeutral, kDrive} todo = Do::kNothing;
  std::optional<uint32_t> mode;
  LlStatus status;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (switch_pos_ == 0) {
      hold_requested_ = false;  // the driver has the car; the switch sets ArduPilot's mode
    }
    if (update_hold(imu, now_s)) {
      status = hold_status(now_s);
      todo = Do::kNeutral;
      mode = kRoverHold;
      hold_requested_ = true;
      held_t_ = now_s;
    } else if (switch_pos_ >= 1 && hold_requested_ && !(guided_ && state_t_ > held_t_)) {
      // Neutral until a heartbeat from after the hold says GUIDED: an older one may predate our HOLD.
      todo = Do::kNeutral;
      mode = kRoverGuided;
    } else if (switch_pos_ >= 1 && guided_) {
      todo = Do::kDrive;
      hold_requested_ = false;
    } else if (overriding_) {
      todo = Do::kRelease;
    }
    if (todo != Do::kDrive) {
      throttle_slew_.reset();
      speed_integral_ = 0.0f;
      last_steering_rad_ = 0.0f;
    }
    overriding_ = todo == Do::kDrive || todo == Do::kNeutral;
  }
  if (mode) {
    bridge_.request_mode(*mode);
  }
  if (todo == Do::kNeutral) {
    send(0.0f, 0.0f);
  } else if (todo == Do::kRelease) {
    // ArduPilot drops an override at once on INT16_MAX; without this it keeps the last one for
    // RC_OVERRIDE_TIME (3 s).
    constexpr float kIgnore = std::numeric_limits<int16_t>::max();
    bridge_.send_manual_control({kIgnore, kIgnore, kIgnore, kIgnore, 0});
  }
  if (todo != Do::kDrive) {
    return status;
  }

  const ManualCommand cmd = compute();
  send(cmd.steering_norm, cmd.throttle_duty);
  status.active = true;
  status.intervention = cmd.intervention;
  status.diagnostics.push_back({"intervention", std::to_string(cmd.intervention)});
  status.diagnostics.push_back({"wheelspeed_setpoint", std::to_string(cmd.wheelspeed_setpoint)});
  status.diagnostics.push_back({"steering_setpoint", std::to_string(cmd.steering_setpoint)});
  status.diagnostics.push_back({"K_drag", std::to_string(cmd.k_drag)});
  status.diagnostics.push_back(
      {"wheelspeed_error", std::to_string(cmd.wheelspeed_error)});
  return status;
}

// Only with every input fresh and finite: tick() holds otherwise.
AckermannLlController::ManualCommand AckermannLlController::compute()
{
  ManualCommand out;
  float wheelspeed_setpoint = 0.0f;
  float steering_setpoint = 0.0f;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (switch_pos_ == 1) {
      wheelspeed_setpoint = semi_wheelspeed_;
      steering_setpoint = semi_steering_;
    } else {
      wheelspeed_setpoint = std::min(auto_wheelspeed_, auto_wheelspeed_limit_);
      steering_setpoint = auto_steering_;
    }
  }

  if (p_.safe_mode) {
    steering_setpoint = steering_limiter(steering_setpoint, out.intervention);
  }
  out.throttle_duty = speed_controller(wheelspeed_setpoint);

  {
    std::lock_guard<std::mutex> lock(mu_);
    last_steering_rad_ = steering_setpoint;
    out.k_drag = K_drag_;
    out.wheelspeed_error = wheelspeed_setpoint - wheelspeed_;
  }
  out.steering_norm = std::clamp(
    (steering_setpoint - p_.steering_offset) / p_.steering_max, -1.0f, 1.0f);
  out.wheelspeed_setpoint = wheelspeed_setpoint;
  out.steering_setpoint = steering_setpoint;
  return out;
}

bool AckermannLlController::plant_feedback(
  float & steering_rad, float & wheelspeed_mps) const
{
  std::lock_guard<std::mutex> lock(mu_);
  if (vesc_t_ == kNever) {
    return false;
  }
  steering_rad = last_steering_rad_;
  wheelspeed_mps = wheelspeed_;
  return true;
}

float AckermannLlController::speed_controller(float wheelspeed_setpoint)
{
  std::lock_guard<std::mutex> lock(mu_);
  const float speed_error = (wheelspeed_setpoint - wheelspeed_) / max_rated_speed_;
  const float Kp_speed_error = p_.speed_control_kp * speed_error;
  const float Ki_speed_error_dt = p_.speed_control_ki * speed_error * p_.control_dt;

  speed_proportional_ = std::min(std::max(-0.1f, Kp_speed_error), 0.1f);
  speed_integral_ = std::min(
    std::max(-0.025f, Ki_speed_error_dt + speed_integral_), 0.025f);

  const float voltage_gain = p_.nominal_voltage / std::max(1.0f, voltage_input_);
  if (std::fabs(wheelspeed_setpoint) < 0.1f * p_.wheelspeed_max) {
    speed_integral_ = 0.0f;
    speed_proportional_ = 0.0f;
  }

  float throttle_duty = voltage_gain * (
    (1.0f + K_drag_) * (wheelspeed_setpoint / max_rated_speed_) + speed_proportional_ +
    speed_integral_);
  throttle_duty = std::clamp(throttle_duty, -1.0f, 1.0f);
  throttle_duty = throttle_slew_.apply(throttle_duty);
  return throttle_duty;
}

float AckermannLlController::steering_limiter(float steering_setpoint, bool & intervention)
{
  std::lock_guard<std::mutex> lock(mu_);
  intervention = false;
  float whspd2 = std::max(1.0f, wheelspeed_);
  whspd2 *= whspd2;

  float Aylim = p_.track_width * 0.5f * std::max(1.0f, std::fabs(acc_bf_.z)) / p_.cg_height;
  if (p_.liftoff_oversteer) {
    Aylim = std::sqrt(std::max(Aylim * Aylim - acc_bf_.x * acc_bf_.x, 0.0f));
  }

  const float steering_input_temp = steering_setpoint;
  const float steering_limit_max =
    std::atan2(p_.wheelbase * (Aylim - 9.81f * std::sin(roll_)), whspd2) +
    p_.steer_slack * p_.steering_max;
  const float steering_limit_min =
    -std::atan2(p_.wheelbase * (Aylim + 9.81f * std::sin(roll_)), whspd2) -
    p_.steer_slack * p_.steering_max;

  steering_setpoint = std::min(
    steering_limit_max, std::max(steering_limit_min, steering_setpoint));
  if (std::fabs(steering_setpoint - steering_input_temp) > 0.01f) {
    intervention = true;
  }

  const float Ay = acc_bf_.y;
  if (std::fabs(Ay) > Aylim) {
    intervention = true;
    float Ay_error = 0.0f;
    float delta_steering = 0.0f;
    if (Ay >= 0.0f) {
      Ay_error = Aylim - Ay;
      delta_steering =
        (p_.accel_gain * Ay_error - p_.roll_gain * rot_bf_.x * std::fabs(acc_bf_.z)) *
        std::cos(steering_setpoint) * std::cos(steering_setpoint) * p_.wheelbase / whspd2;
      delta_steering = std::min(delta_steering, 0.0f);
    } else {
      Ay_error = -Aylim - Ay;
      delta_steering =
        (p_.accel_gain * Ay_error - p_.roll_gain * rot_bf_.x * std::fabs(acc_bf_.z)) *
        std::cos(steering_setpoint) * std::cos(steering_setpoint) * p_.wheelbase / whspd2;
      delta_steering = std::max(delta_steering, 0.0f);
    }
    steering_setpoint += delta_steering;
  }
  return steering_setpoint;
}

void AckermannLlController::setup_subscriptions(rclcpp::Node & node)
{
  const std::string cmd_topic = node.declare_parameter<std::string>(
    "ll.cmd_topic", "/hound_nav/cmd_ackermann");
  auto_sub_ = make_in<ackermann_msgs::msg::AckermannDriveStamped>(
    node, "drive_command", cmd_topic, rclcpp::SensorDataQoS(),
    [this](std::shared_ptr<ackermann_msgs::msg::AckermannDriveStamped> msg) {
      update_auto(
        static_cast<float>(msg->drive.steering_angle),
        static_cast<float>(msg->drive.speed));
    });
  health_sub_ = make_in<diagnostic_msgs::msg::DiagnosticArray>(
    node, "lidar_health", kHealthTopic, 10,
    [this](std::shared_ptr<diagnostic_msgs::msg::DiagnosticArray> msg) {
      for (const auto & s : msg->status) {
        if (s.name == "lidar" && s.level == s.OK) {
          update_lidar_ok();
        }
      }
    });
  limits_pub_ = make_out<ackermann_msgs::msg::AckermannDriveStamped>(
    node, "control_limits", "/control_limits", 1);
}

namespace
{

AckermannLlController::Params params_from_node(rclcpp::Node & node)
{
  AckermannLlController::Params lp;
  lp.erpm_gain = static_cast<float>(node.declare_parameter("ll.erpm_gain", 3166.6));
  lp.steering_max = static_cast<float>(node.declare_parameter("ll.steering_max", 0.488));
  lp.steering_offset = static_cast<float>(node.declare_parameter("ll.steering_offset", 0.0));
  lp.wheelbase = static_cast<float>(node.declare_parameter("ll.wheelbase", 0.29));
  lp.cg_height = static_cast<float>(node.declare_parameter("ll.cg_height", 0.125));
  lp.wheelspeed_max = static_cast<float>(node.declare_parameter("ll.wheelspeed_max", 17.0));
  lp.nominal_voltage = static_cast<float>(node.declare_parameter("ll.nominal_voltage", 14.8));
  lp.motor_kv = static_cast<float>(node.declare_parameter("ll.motor_kv", 3930.0));
  lp.kv_correction_factor =
    static_cast<float>(node.declare_parameter("ll.kv_correction_factor", 0.69));
  lp.kd_alpha = static_cast<float>(node.declare_parameter("ll.kd_alpha", 0.2));
  lp.speed_control_kp = static_cast<float>(node.declare_parameter("ll.speed_control_kp", 1.0));
  lp.speed_control_ki = static_cast<float>(node.declare_parameter("ll.speed_control_ki", 1.0));
  lp.safe_mode = node.declare_parameter("ll.safe_mode", true);
  lp.track_width = static_cast<float>(node.declare_parameter("ll.track_width", 0.25));
  lp.accel_gain = static_cast<float>(node.declare_parameter("ll.accel_gain", 1.0));
  lp.roll_gain = static_cast<float>(node.declare_parameter("ll.roll_gain", 0.33));
  lp.steer_slack = static_cast<float>(node.declare_parameter("ll.steer_slack", 0.4));
  lp.LPF_tau = static_cast<float>(node.declare_parameter("ll.LPF_tau", 0.2));
  lp.throttle_delta = static_cast<float>(node.declare_parameter("ll.throttle_delta", 0.02));
  lp.liftoff_oversteer = node.declare_parameter("ll.liftoff_oversteer", true);
  lp.control_dt = static_cast<float>(node.declare_parameter("ll.control_dt", 0.02));
  lp.throttle_pwm_zero =
    static_cast<float>(node.declare_parameter("ll.throttle_pwm_zero", 1500.0));
  lp.throttle_pwm_full =
    static_cast<float>(node.declare_parameter("ll.throttle_pwm_full", 2000.0));
  lp.input_timeout_s = node.declare_parameter("ll.input_timeout_s", 0.1);
  lp.rc_timeout_s = node.declare_parameter("ll.rc_timeout_s", 0.5);
  lp.lidar_timeout_s = node.declare_parameter("ll.lidar_timeout_s", 1.0);
  // false: the driver has to switch to manual and back to auto to end a hold.
  lp.hold.auto_resume = node.declare_parameter("ll.hold.auto_resume", true);
  lp.hold.resume_after_s = node.declare_parameter("ll.hold.resume_after_s", 1.0);
  return lp;
}

LlControllerEntry make_ackermann(rclcpp::Node & node, MavlinkBridge & bridge)
{
  auto controller = std::make_unique<AckermannLlController>(bridge, params_from_node(node));
  AckermannLlController * raw = controller.get();
  LlControllerEntry entry;
  entry.controller = std::move(controller);
  entry.setup_subscriptions = [raw](rclcpp::Node & n) {raw->setup_subscriptions(n);};
  return entry;
}

}  // namespace

HOUND_REGISTER_LL_CONTROLLER("ackermann", make_ackermann)

}  // namespace composite_sensing::fcu
