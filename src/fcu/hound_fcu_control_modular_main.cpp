#include "composite_sensing/fcu/hound_fcu_control_modular_node.hpp"
#include "composite_sensing/io.hpp"

#include <memory>

#include <rclcpp/rclcpp.hpp>

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  composite_sensing::started_by_dora();
  auto node = std::make_shared<composite_sensing::fcu::HoundFcuControlModularNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
