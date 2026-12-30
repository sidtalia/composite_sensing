// Plain asserts, no ROS: g++ -std=c++17 -Iinclude test/test_hold_mode.cpp && ./a.out
#undef NDEBUG
#include <cassert>
#include <cstdio>

#include "composite_sensing/fcu/hold_mode.hpp"

using composite_sensing::fcu::HoldMode;
using composite_sensing::fcu::HoldReason;
using composite_sensing::fcu::roll_from_quat;
using Drive = HoldMode::Drive;

int main()
{
  {  // auto_resume: needs a full second without a flag, and a relapse restarts it
    HoldMode h({true, 1.0});
    assert(!h.update(0.0, Drive::kAuto));
    h.set(HoldReason::kStaleCommand, true);
    assert(h.update(0.1, Drive::kAuto) && h.reason() == "stale_command");
    h.set(HoldReason::kStaleCommand, false);
    assert(h.update(0.9, Drive::kAuto) && h.reason() == "stale_command");
    h.set(HoldReason::kNanCommand, true);
    assert(h.update(1.0, Drive::kAuto) && h.reason() == "nan_command");
    h.set(HoldReason::kNanCommand, false);
    assert(h.update(1.99, Drive::kAuto));
    assert(!h.update(2.0, Drive::kAuto));
  }
  {  // switch recovery: good inputs alone never end it, manual does, semi does not
    HoldMode h({false, 1.0});
    h.set(HoldReason::kNoVesc, true);
    assert(h.update(0.0, Drive::kAuto));
    h.set(HoldReason::kNoVesc, false);
    assert(h.update(100.0, Drive::kAuto));
    assert(h.update(100.1, Drive::kSemi));
    assert(!h.update(100.2, Drive::kManual));
    assert(!h.update(100.3, Drive::kAuto));
    // Still bad after the switch cycle: held again.
    h.set(HoldReason::kNoVesc, true);
    assert(!h.update(100.4, Drive::kManual));
    assert(h.flag(HoldReason::kNoVesc));  // manual clears the hold, not the flag
    assert(h.update(100.5, Drive::kAuto));
  }
  {  // semi: the planner and the lidar do not matter, the VESC does
    HoldMode h({true, 1.0});
    h.set(HoldReason::kStaleCommand, true);
    h.set(HoldReason::kLidarUnhealthy, true);
    assert(!h.update(0.0, Drive::kSemi));
    h.set(HoldReason::kNoVesc, true);
    assert(h.update(0.1, Drive::kSemi) && h.reason() == "no_vesc");
  }
  // 20 deg about x, y and z in turn: only the first is roll.
  const float s = std::sin(0.1745329f), c = std::cos(0.1745329f);
  assert(std::fabs(roll_from_quat(c, s, 0, 0) - 0.3490659f) < 1e-5f);
  assert(std::fabs(roll_from_quat(c, 0, s, 0)) < 1e-6f);
  assert(std::fabs(roll_from_quat(c, 0, 0, s)) < 1e-6f);
  std::puts("ok");
}
