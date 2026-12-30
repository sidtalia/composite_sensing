#pragma once

#include "composite_sensing/fcu/fcu_slots.hpp"

namespace composite_sensing::fcu
{

/**
 * Proprioception seam: writes IMU / mag / baro / GPS / RC / state / AP local
 * (and any future board sensors) into FcuBus. First adapter is MAVLink FCU.
 */
class SensorBoard
{
public:
  virtual ~SensorBoard() = default;

  /** Begin producing samples into `bus`. Safe to call once. */
  virtual void start(FcuBus & bus) = 0;

  /** Stop I/O and release hardware. Idempotent. */
  virtual void stop() = 0;
};

}  // namespace composite_sensing::fcu
