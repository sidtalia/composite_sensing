#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <string>

namespace composite_sensing::fcu
{

/** Why the car must not move. */
enum class HoldReason : std::size_t
{
  // These count only while the planner drives (switch in auto).
  kNanCommand,
  kStaleCommand,
  kLidarUnhealthy,
  kEkfLost,
  // These count whenever the low-level controller drives (semi and auto).
  kNanSensor,
  kStaleImu,
  kStaleRc,
  kNoFcu,
  kNoVesc,
  kCount
};

/**
 * Hold: the car stands still while an input is bad.
 * Every reason has its own flag, set and cleared by its input alone, whatever ends the hold.
 * The hold ends when the switch goes to manual, or, with auto_resume, once no flag that counts was set
 * for resume_after_s.
 */
class HoldMode
{
public:
  struct Params
  {
    bool auto_resume{true};
    double resume_after_s{1.0};
  };

  enum class Drive {kManual, kSemi, kAuto};

  explicit HoldMode(const Params & params)
  : p_(params) {}

  void set(HoldReason r, bool bad) {flags_[static_cast<std::size_t>(r)] = bad;}
  bool flag(HoldReason r) const {return flags_[static_cast<std::size_t>(r)];}

  static const char * name(HoldReason r)
  {
    static constexpr const char * kNames[] = {
      "nan_command", "stale_command", "lidar_unhealthy", "ekf_lost", "nan_sensor", "stale_imu", "stale_rc",
      "no_fcu", "no_vesc"};
    static_assert(sizeof(kNames) / sizeof(kNames[0]) == static_cast<std::size_t>(HoldReason::kCount));
    return kNames[static_cast<std::size_t>(r)];
  }

  /** Every tick, after the flags. True = send neutral. now_s: any clock that only moves forward. */
  bool update(double now_s, Drive drive)
  {
    if (drive == Drive::kManual) {
      held_ = false;
      return false;
    }
    std::string bad;
    const std::size_t first = drive == Drive::kAuto ? 0 : static_cast<std::size_t>(HoldReason::kNanSensor);
    for (std::size_t i = first; i < flags_.size(); ++i) {
      if (flags_[i]) {
        bad += (bad.empty() ? "" : ", ") + std::string(name(static_cast<HoldReason>(i)));
      }
    }
    if (!bad.empty()) {
      if (!held_) {
        since_ = now_s;
      }
      held_ = true;
      last_bad_ = now_s;
      reason_ = bad;
    } else if (held_ && p_.auto_resume && now_s - last_bad_ >= p_.resume_after_s) {
      held_ = false;
    }
    return held_;
  }

  /** Every flag that is set now, whether it counts for this switch position or not. */
  std::string flags_text() const
  {
    std::string out;
    for (std::size_t i = 0; i < flags_.size(); ++i) {
      if (flags_[i]) {
        out += (out.empty() ? "" : ", ") + std::string(name(static_cast<HoldReason>(i)));
      }
    }
    return out;
  }

  bool held() const {return held_;}
  /** The flags that were last set, kept while the hold waits to end. */
  const std::string & reason() const {return reason_;}
  double held_for(double now_s) const {return held_ ? now_s - since_ : 0.0;}

private:
  Params p_;
  std::array<bool, static_cast<std::size_t>(HoldReason::kCount)> flags_{};
  bool held_{false};
  double since_{0.0};
  double last_bad_{0.0};
  std::string reason_;
};

/** Roll (rad, left side up is positive) of an FLU body in a z-up world. */
inline float roll_from_quat(float w, float x, float y, float z)
{
  return std::atan2(2.0f * (w * x + y * z), 1.0f - 2.0f * (x * x + y * y));
}

}  // namespace composite_sensing::fcu
