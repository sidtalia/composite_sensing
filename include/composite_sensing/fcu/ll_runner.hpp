#pragma once

#include <chrono>
#include <functional>
#include <memory>

#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <rclcpp/logger.hpp>

#include "composite_sensing/fcu/fcu_slots.hpp"
#include "composite_sensing/fcu/imu_paced_worker.hpp"
#include "composite_sensing/fcu/low_level_controller.hpp"

namespace composite_sensing::fcu
{

/** Generic IMU-paced LL worker over any LowLevelController. */
class LlRunner
{
public:
  using DiagCallback = std::function<void (const diagnostic_msgs::msg::DiagnosticArray &)>;

  static constexpr std::chrono::milliseconds kImuTimeout{100};

  explicit LlRunner(rclcpp::Logger logger);
  ~LlRunner();

  LlRunner(const LlRunner &) = delete;
  LlRunner & operator=(const LlRunner &) = delete;

  void start(
    FcuBus & bus, LowLevelController & controller, int ll_cpu = 3,
    DiagCallback diag_cb = {});
  void stop();

private:
  void loop(FcuBus & bus, std::atomic<bool> & running);

  rclcpp::Logger logger_;
  LowLevelController * controller_{nullptr};
  DiagCallback diag_cb_;
  bool was_held_{false};
  ImuPacedWorker worker_;
};

}  // namespace composite_sensing::fcu
