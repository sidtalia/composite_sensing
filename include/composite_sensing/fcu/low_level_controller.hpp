#pragma once

#include <string>
#include <utility>
#include <vector>

#include "composite_sensing/fcu/fcu_slots.hpp"

namespace composite_sensing::fcu
{

struct LlStatus
{
  bool active{false};
  bool intervention{false};
  /** Standing still on purpose; hold_reason says why. */
  bool hold{false};
  std::string hold_reason;
  /** Generic k/v pairs published on /low_level_diagnostics. */
  std::vector<std::pair<std::string, std::string>> diagnostics;
};

/**
 * Pluggable low-level controller. Controllers self-actuate via their own
 * MavlinkBridge reference inside tick_imu — the runner never sees command types.
 */
class LowLevelController
{
public:
  virtual ~LowLevelController() = default;
  virtual void update_rc(const RcSample & rc) {(void)rc;}
  virtual void update_mode(const FcuStateSample & state) {(void)state;}
  virtual void update_vesc(const VescSample & vesc) {(void)vesc;}
  virtual void update_ekf_lost(bool lost) {(void)lost;}
  /**
   * Measured plant feedback for control_state packing.
   * @return false if not yet valid (e.g. no VESC).
   */
  virtual bool plant_feedback(float & steering_rad, float & wheelspeed_mps) const
  {
    (void)steering_rad;
    (void)wheelspeed_mps;
    return false;
  }
  virtual LlStatus tick_imu(const ImuSample & imu) = 0;
  /** Instead of tick_imu when no IMU sample came for LlRunner::kImuTimeout. */
  virtual LlStatus tick_no_imu() {return {};}
  /** What stops this controller from driving, in a few words; empty = nothing. */
  virtual std::string health() const {return {};}
};

}  // namespace composite_sensing::fcu
