#include "composite_sensing/io.hpp"
#include "composite_sensing/stereo_composite_modular_node.hpp"

#include <cstdio>
#include <memory>

#include <rclcpp/rclcpp.hpp>

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  try {
    composite_sensing::started_by_dora();
    auto node = std::make_shared<composite_sensing::StereoCompositeModularNode>();
    rclcpp::spin(node);
  } catch (const std::exception & e) {
    fprintf(stderr, "[stereo_composite_modular_node] fatal: %s\n", e.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
