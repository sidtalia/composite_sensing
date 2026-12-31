#pragma once

#include <chrono>
#include <functional>
#include <string>
#include <utility>

#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <rclcpp/rclcpp.hpp>

#include "composite_sensing/io.hpp"
#include "composite_sensing/timings.hpp"

namespace composite_sensing
{

constexpr char kHealthTopic[] = "/composite_sensing/health";

/** Component health, 2 Hz. check() says in a few words what is missing or wrong; empty = healthy.
 *  Its values are the timings of the process (timings.hpp).
 *  Runs on the node's executor: a node that hangs goes silent, and silence is a failure to readers. */
class HealthPublisher
{
public:
  HealthPublisher(rclcpp::Node & node, std::string component, std::function<std::string()> check)
  {
    pub_ = make_out<diagnostic_msgs::msg::DiagnosticArray>(node, "health", kHealthTopic, 10);
    const bool timings = component != "lidar_slam";  // the lidar's message has them, for the whole process
    timer_ = node.create_wall_timer(
      std::chrono::milliseconds(500),
      [this, &node, timings, component = std::move(component), check = std::move(check)] {
        const std::string problem = check();
        diagnostic_msgs::msg::DiagnosticArray msg;
        msg.header.stamp = node.now();
        msg.status.resize(1);
        auto & s = msg.status[0];
        s.name = component;
        s.level = problem.empty() ? s.OK : s.ERROR;
        s.message = problem.empty() ? "ok" : problem;
        if (timings) {
          for (const auto & [key, value] : hound_mapping::Timings::get().values()) {
            diagnostic_msgs::msg::KeyValue kv;
            kv.key = key;
            kv.value = value;
            s.values.push_back(kv);
          }
        }
        if (problem != last_) {
          if (problem.empty()) {
            RCLCPP_INFO(node.get_logger(), "health: %s ok", component.c_str());
          } else {
            RCLCPP_WARN(node.get_logger(), "health: %s: %s", component.c_str(), problem.c_str());
          }
          last_ = problem;
        }
        pub_->publish(msg);
      });
  }

private:
  Out<diagnostic_msgs::msg::DiagnosticArray>::Ptr pub_;
  rclcpp::TimerBase::SharedPtr timer_;
  std::string last_;
};

}  // namespace composite_sensing
