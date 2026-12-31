cmake_minimum_required(VERSION 3.8)
project(composite_sensing)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(ament_cmake_python REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(realsense2 REQUIRED)
find_package(std_srvs REQUIRED)
find_package(assimp REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgcodecs imgproc)

include_directories(include)

# Livox-SDK2 (Mid-360 / Mid-360S). Built separately under ../Livox-SDK2/build.
set(LIVOX_SDK_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../Livox-SDK2")
set(LIVOX_SDK_INCLUDE "${LIVOX_SDK_ROOT}/include")
set(LIVOX_SDK_LIB "${LIVOX_SDK_ROOT}/build/sdk_core/liblivox_lidar_sdk_static.a")
if(NOT EXISTS "${LIVOX_SDK_LIB}")
  set(LIVOX_SDK_LIB "${LIVOX_SDK_ROOT}/build/sdk_core/liblivox_lidar_sdk_shared.so")
endif()
if(EXISTS "${LIVOX_SDK_LIB}" AND EXISTS "${LIVOX_SDK_INCLUDE}/livox_lidar_api.h")
  set(HAVE_LIVOX_SDK ON)
  message(STATUS "Livox-SDK2: ${LIVOX_SDK_LIB}")
else()
  set(HAVE_LIVOX_SDK OFF)
  message(WARNING
    "Livox-SDK2 not found (expected ${LIVOX_SDK_ROOT}/build/sdk_core/liblivox*). "
    "Build Livox-SDK2 first; the lidar node is not built without it.")
endif()

# The nodes talk dora when dora starts them (include/composite_sensing/io.hpp). Same two options as hound_mapping:
#   --cmake-args -DHOUND_DORA_ROOT=<dora v0.5.0 checkout with cargo build -p dora-node-api-cxx --release done>
#     -DHOUND_ARROW_DIR=<dir with include/ and libarrow.so.*, for example the pyarrow package>
# Without them the nodes are ROS only.
set(DORA_IO "")
if(HOUND_DORA_ROOT)
  set(DORA_BRIDGE ${HOUND_DORA_ROOT}/target/cxxbridge/dora-node-api-cxx/install)
  file(GLOB ARROW_LIB ${HOUND_ARROW_DIR}/libarrow.so.[0-9]*)
  if(NOT ARROW_LIB)
    message(FATAL_ERROR "HOUND_ARROW_DIR: no libarrow.so.* in '${HOUND_ARROW_DIR}'")
  endif()
  list(GET ARROW_LIB 0 ARROW_LIB)
  add_library(dora_io STATIC ${DORA_BRIDGE}/dora-node-api.cc)
  target_include_directories(dora_io SYSTEM PUBLIC ${DORA_BRIDGE} ${HOUND_ARROW_DIR}/include)
  target_include_directories(dora_io PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/dora>)
  target_compile_definitions(dora_io PUBLIC HAVE_DORA)
  target_compile_options(dora_io PRIVATE -w)
  find_package(ackermann_msgs REQUIRED)
  find_package(std_msgs REQUIRED)
  ament_target_dependencies(dora_io PUBLIC ackermann_msgs diagnostic_msgs geometry_msgs nav_msgs std_msgs)  # message types of dora_io.hpp
  target_compile_features(dora_io PUBLIC cxx_std_17)
  target_link_libraries(dora_io PUBLIC ${HOUND_DORA_ROOT}/target/release/libdora_node_api_cxx.a ${ARROW_LIB} pthread dl z)
  set(DORA_IO dora_io)
  list(APPEND CMAKE_BUILD_RPATH ${HOUND_ARROW_DIR})
  list(APPEND CMAKE_INSTALL_RPATH ${HOUND_ARROW_DIR})
  add_executable(dora_ros_bridge dora/dora_ros_bridge.cpp)
  ament_target_dependencies(dora_ros_bridge rclcpp sensor_msgs geometry_msgs nav_msgs tf2_ros)
  target_link_libraries(dora_ros_bridge dora_io)
  install(TARGETS dora_ros_bridge DESTINATION lib/${PROJECT_NAME})
  if(BUILD_TESTING)
    add_executable(test_dora_io test/test_dora_io.cpp)
    target_include_directories(test_dora_io PRIVATE include)
    ament_target_dependencies(test_dora_io rclcpp sensor_msgs geometry_msgs nav_msgs diagnostic_msgs)
    target_link_libraries(test_dora_io dora_io)
    add_test(NAME dora_io COMMAND test_dora_io)
    add_executable(test_dora_nav_io test/test_dora_nav_io.cpp)
    target_include_directories(test_dora_nav_io PRIVATE include)
    ament_target_dependencies(test_dora_nav_io rclcpp sensor_msgs geometry_msgs nav_msgs)
    target_link_libraries(test_dora_nav_io dora_io)
    add_test(NAME dora_nav_io COMMAND test_dora_nav_io)
    add_test(NAME dataflow COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/test/test_dataflow.py)
    add_test(NAME dataflow_nav COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/test/test_dataflow_nav.py)
  endif()
  install(PROGRAMS dora/dataflow.py dora/static_tf.py dora/record.py dora/play.py dora/from_ros_bag.py DESTINATION lib/${PROJECT_NAME})
  install(FILES dora/recording.py DESTINATION lib/${PROJECT_NAME})
endif()

# Prefer official NVIDIA cuVSLAM SDK under /opt/cuvslam; fall back to Isaac ROS.
if(DEFINED ENV{CUVSLAM_INCLUDE_DIR} AND DEFINED ENV{CUVSLAM_LIB})
  set(CUVSLAM_INCLUDE_DIR "$ENV{CUVSLAM_INCLUDE_DIR}")
  set(CUVSLAM_LIB "$ENV{CUVSLAM_LIB}")
elseif(EXISTS "/opt/cuvslam/include/cuvslam/cuvslam2.h" AND EXISTS "/opt/cuvslam/lib/libcuvslam.so")
  set(CUVSLAM_INCLUDE_DIR "/opt/cuvslam/include")
  set(CUVSLAM_LIB "/opt/cuvslam/lib/libcuvslam.so")
elseif(EXISTS "/opt/ros/jazzy/share/isaac_ros_nitros/cuvslam/include/cuvslam/cuvslam2.h"
    AND EXISTS "/opt/ros/jazzy/lib/libcuvslam.so")
  set(CUVSLAM_INCLUDE_DIR "/opt/ros/jazzy/share/isaac_ros_nitros/cuvslam/include")
  set(CUVSLAM_LIB "/opt/ros/jazzy/lib/libcuvslam.so")
else()
  message(FATAL_ERROR
    "cuVSLAM not found. Install official SDK to /opt/cuvslam, or Isaac ROS "
    "(isaac_ros_nitros + libcuvslam.so), or set CUVSLAM_INCLUDE_DIR and CUVSLAM_LIB.")
endif()
message(STATUS "cuVSLAM include: ${CUVSLAM_INCLUDE_DIR}")
message(STATUS "cuVSLAM lib:     ${CUVSLAM_LIB}")

# Self-check of the VO twist and its covariance (not installed): exit 0 = pass.
add_executable(vo_twist_self_check src/vo_twist_self_check.cpp)
target_include_directories(vo_twist_self_check PRIVATE include ${CUVSLAM_INCLUDE_DIR})
ament_target_dependencies(vo_twist_self_check geometry_msgs)
target_link_libraries(vo_twist_self_check Eigen3::Eigen)
target_compile_features(vo_twist_self_check PRIVATE cxx_std_17)

add_executable(stereo_composite_modular_node
  src/stereo_composite_modular_main.cpp
  src/stereo_composite_modular_node.cpp
  src/realsense_camera_device.cpp
  src/dataset_camera_device.cpp
  src/cuvslam_backend.cpp
)
target_include_directories(stereo_composite_modular_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  ${CUVSLAM_INCLUDE_DIR}
  ${realsense2_INCLUDE_DIR}
  ${OpenCV_INCLUDE_DIRS}
)
ament_target_dependencies(stereo_composite_modular_node
  rclcpp
  diagnostic_msgs
  sensor_msgs
  geometry_msgs
  nav_msgs
  tf2
  tf2_ros
)
target_link_libraries(stereo_composite_modular_node
  ${DORA_IO}
  Eigen3::Eigen
  ${realsense2_LIBRARY}
  ${CUVSLAM_LIB}
  ${OpenCV_LIBS}
)
target_compile_features(stereo_composite_modular_node PUBLIC cxx_std_17)

find_library(NVINFER_LIB nvinfer)
find_library(NVINFER_PLUGIN_LIB nvinfer_plugin)
find_library(CUDART_LIB cudart PATHS /usr/local/cuda/lib64 /usr/local/cuda/targets/aarch64-linux/lib)
find_path(CUDA_INCLUDE_DIR cuda_runtime.h PATHS /usr/local/cuda/include)
if(NOT NVINFER_LIB OR NOT NVINFER_PLUGIN_LIB OR NOT CUDART_LIB OR NOT CUDA_INCLUDE_DIR)
  message(FATAL_ERROR
    "ESS depth needs libnvinfer, libcudart, and cuda_runtime.h. "
    "Install TensorRT and CUDA. Refusing to build without them.")
endif()
message(STATUS "ESS TensorRT: ${NVINFER_LIB}")

add_library(ess_depth_backend STATIC src/ess_depth_backend.cpp src/ffs_depth_backend.cpp)
target_include_directories(ess_depth_backend PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  ${CUDA_INCLUDE_DIR}
  ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(ess_depth_backend PUBLIC
  ${NVINFER_LIB}
  ${NVINFER_PLUGIN_LIB}
  ${CUDART_LIB}
  ${OpenCV_LIBS}
  dl
)
target_compile_features(ess_depth_backend PUBLIC cxx_std_17)

add_executable(ess_depth_node src/ess_depth_node.cpp)
ament_target_dependencies(ess_depth_node rclcpp diagnostic_msgs sensor_msgs geometry_msgs nav_msgs tf2_ros)
target_link_libraries(ess_depth_node ess_depth_backend ${DORA_IO})
target_compile_features(ess_depth_node PUBLIC cxx_std_17)

add_executable(ess_bench src/ess_bench.cpp)
target_link_libraries(ess_bench ess_depth_backend)
target_compile_features(ess_bench PUBLIC cxx_std_17)

add_executable(depth_cloud_node src/depth_cloud_node.cpp)
ament_target_dependencies(depth_cloud_node rclcpp sensor_msgs tf2 tf2_ros)
target_compile_features(depth_cloud_node PUBLIC cxx_std_17)

add_executable(test_stereo_depth src/test_stereo_depth.cpp)
target_include_directories(test_stereo_depth PRIVATE include)
target_compile_features(test_stereo_depth PRIVATE cxx_std_17)
find_package(Threads REQUIRED)
target_link_libraries(test_stereo_depth Threads::Threads)

add_executable(test_hold_mode test/test_hold_mode.cpp)
target_compile_features(test_hold_mode PRIVATE cxx_std_17)

if(BUILD_TESTING)
  add_test(NAME stereo_depth COMMAND test_stereo_depth)
  add_test(NAME hold_mode COMMAND test_hold_mode)
  add_test(NAME vo_twist COMMAND vo_twist_self_check)
endif()

# --- Lidar composite (SDK + static TF + FAST-LIO) --------------------
set(BUILD_LIDAR_MESH_COMPOSITE OFF)
if(HAVE_LIVOX_SDK)
  set(BUILD_LIDAR_MESH_COMPOSITE ON)
  set(LIDAR_MESH_SRCS
    src/lidar_mesh_composite_main.cpp
    src/lidar_mesh_composite_node.cpp
    src/livox_lidar_device.cpp
  )
  find_package(PCL REQUIRED COMPONENTS common filters registration)
  find_path(GTSAM_INCLUDE_DIRS gtsam/geometry/Pose3.h
    HINTS /usr/local/include /usr/include)
  find_library(GTSAM_LIB NAMES gtsam HINTS /usr/local/lib /usr/lib)
  find_library(TBB_LIB NAMES tbb HINTS /usr/lib /usr/local/lib)
  if(NOT GTSAM_LIB OR NOT GTSAM_INCLUDE_DIRS)
    message(FATAL_ERROR
      "GTSAM not found. In-process FAST-LIO loop closure needs libgtsam.")
  endif()
  # GPU VGICP for loop verification: koide3/fast_gicp (0e7ec14) in the colcon src, with
  # patches/fast_gicp_cuda13.patch on CUDA 13, built with
  # --cmake-args -DBUILD_VGICP_CUDA=ON -DBUILD_apps=OFF -DCUDA_NVCC_FLAGS=-arch=sm_87
  #   -DCMAKE_CXX_FLAGS=-I/usr/local/cuda/include/cccl
  find_package(fast_gicp REQUIRED)
  include_directories(${fast_gicp_INCLUDE_DIRS})
  set(LIO_SLAM_LIBS ${GTSAM_LIB} ${fast_gicp_LIBRARIES})
  if(TBB_LIB)
    list(APPEND LIO_SLAM_LIBS ${TBB_LIB})
  endif()
  find_package(OpenMP)
  set(FAST_LIO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../FAST_LIO")
  if(NOT EXISTS "${FAST_LIO_ROOT}/include/ikd-Tree/ikd_Tree.cpp")
    message(FATAL_ERROR
      "FAST-LIO ikd-Tree missing at ${FAST_LIO_ROOT}/include/ikd-Tree. "
      "Clone https://github.com/hku-mars/ikd-Tree branch fast_lio there.")
  endif()
  list(APPEND LIDAR_MESH_SRCS
    src/fast_lio_odometry.cpp
    src/lio_slam.cpp
    ${FAST_LIO_ROOT}/include/ikd-Tree/ikd_Tree.cpp
  )
  add_executable(lidar_mesh_composite_node ${LIDAR_MESH_SRCS})
  target_include_directories(lidar_mesh_composite_node PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    ${LIVOX_SDK_INCLUDE}
    ${PCL_INCLUDE_DIRS}
    ${GTSAM_INCLUDE_DIRS}
    ${FAST_LIO_ROOT}/include
    ${FAST_LIO_ROOT}/include/ikd-Tree
  )
  ament_target_dependencies(lidar_mesh_composite_node
    rclcpp
    diagnostic_msgs
    sensor_msgs
    geometry_msgs
    nav_msgs
    tf2
    tf2_eigen
    tf2_ros
  )
  target_link_libraries(lidar_mesh_composite_node
    ${DORA_IO}
    ${PCL_LIBRARIES}
    ${LIO_SLAM_LIBS}
    Eigen3::Eigen
    pthread
  )
  if(OpenMP_CXX_FOUND)
    target_link_libraries(lidar_mesh_composite_node OpenMP::OpenMP_CXX)
  endif()
  set_source_files_properties(
    ${FAST_LIO_ROOT}/include/ikd-Tree/ikd_Tree.cpp
    PROPERTIES COMPILE_OPTIONS "-w"
  )
  add_executable(fast_lio_self_check
    src/fast_lio_self_check.cpp
    src/fast_lio_odometry.cpp
    src/lio_slam.cpp
    ${FAST_LIO_ROOT}/include/ikd-Tree/ikd_Tree.cpp
  )
  target_include_directories(fast_lio_self_check PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${PCL_INCLUDE_DIRS}
    ${GTSAM_INCLUDE_DIRS}
    ${FAST_LIO_ROOT}/include
    ${FAST_LIO_ROOT}/include/ikd-Tree
  )
  target_link_libraries(fast_lio_self_check
    ${PCL_LIBRARIES}
    ${LIO_SLAM_LIBS}
    Eigen3::Eigen
    pthread
  )
  if(OpenMP_CXX_FOUND)
    target_link_libraries(fast_lio_self_check OpenMP::OpenMP_CXX)
  endif()
  target_compile_features(fast_lio_self_check PUBLIC cxx_std_17)
  if(BUILD_TESTING)
    add_test(NAME fast_lio COMMAND fast_lio_self_check)
  endif()
  add_executable(fast_lio_replay
    src/fast_lio_replay_node.cpp
    src/fast_lio_odometry.cpp
    src/lio_slam.cpp
    ${FAST_LIO_ROOT}/include/ikd-Tree/ikd_Tree.cpp
  )
  target_include_directories(fast_lio_replay PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${PCL_INCLUDE_DIRS}
    ${GTSAM_INCLUDE_DIRS}
    ${FAST_LIO_ROOT}/include
    ${FAST_LIO_ROOT}/include/ikd-Tree
  )
  ament_target_dependencies(fast_lio_replay
    rclcpp
    diagnostic_msgs
    sensor_msgs
    geometry_msgs
    nav_msgs
    tf2_ros
  )
  target_link_libraries(fast_lio_replay
    ${PCL_LIBRARIES}
    ${LIO_SLAM_LIBS}
    Eigen3::Eigen
    pthread
  )
  if(OpenMP_CXX_FOUND)
    target_link_libraries(fast_lio_replay OpenMP::OpenMP_CXX)
  endif()
  target_compile_features(fast_lio_replay PUBLIC cxx_std_17)
  target_link_libraries(lidar_mesh_composite_node ${LIVOX_SDK_LIB} pthread)
  # Livox vendors spdlog. Static-linking it into this executable exports
  # weak spdlog symbols that interpose ROS rcl_logging_spdlog and abort at
  # rclcpp::init (~periodic_worker mutex EINVAL / "Invalid argument").
  if(LIVOX_SDK_LIB MATCHES "\\.a$")
    target_link_options(lidar_mesh_composite_node PRIVATE
      "LINKER:--exclude-libs,liblivox_lidar_sdk_static.a")
  endif()
  target_compile_features(lidar_mesh_composite_node PUBLIC cxx_std_17)
  set_target_properties(
    lidar_mesh_composite_node fast_lio_replay fast_lio_self_check
    PROPERTIES BUILD_RPATH "/usr/local/lib;${HOUND_ARROW_DIR}" INSTALL_RPATH "/usr/local/lib;${HOUND_ARROW_DIR}")
else()
  message(WARNING
    "lidar_mesh_composite DISABLED (need Livox-SDK2)")
endif()

# --- mesh PF (mushr PF on a prior mesh, Vulkan ray query) ---------------------
set(BUILD_MESH_PF OFF)
find_package(Vulkan QUIET)
find_program(GLSLANG_VALIDATOR glslangValidator)
if(Vulkan_FOUND AND GLSLANG_VALIDATOR)
  set(BUILD_MESH_PF ON)
  set(MESH_PF_SPV_HEADER "${CMAKE_CURRENT_BINARY_DIR}/mesh_rayquery.spv.h")
  add_custom_command(
    OUTPUT "${MESH_PF_SPV_HEADER}"
    COMMAND ${GLSLANG_VALIDATOR} -V
      "${CMAKE_CURRENT_SOURCE_DIR}/shaders/mesh_rayquery.comp"
      --target-env vulkan1.2
      --vn kMeshRayquerySpv
      -o "${MESH_PF_SPV_HEADER}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/mesh_rayquery.comp"
    COMMENT "SPIR-V: mesh_rayquery.comp"
    VERBATIM
  )
  set(MESH_PF_WEIGHTS_SPV_HEADER "${CMAKE_CURRENT_BINARY_DIR}/mesh_pf_weights.spv.h")
  add_custom_command(
    OUTPUT "${MESH_PF_WEIGHTS_SPV_HEADER}"
    COMMAND ${GLSLANG_VALIDATOR} -V
      "${CMAKE_CURRENT_SOURCE_DIR}/shaders/mesh_pf_weights.comp"
      --target-env vulkan1.2
      --vn kMeshPfWeightsSpv
      -o "${MESH_PF_WEIGHTS_SPV_HEADER}"
    DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/shaders/mesh_pf_weights.comp"
    COMMENT "SPIR-V: mesh_pf_weights.comp"
    VERBATIM
  )
  list(APPEND MESH_PF_SPV_HEADER "${MESH_PF_WEIGHTS_SPV_HEADER}")
  set_source_files_properties(
    src/vulkan_mesh_raycaster.cpp
    PROPERTIES
      OBJECT_DEPENDS "${MESH_PF_SPV_HEADER}"
      COMPILE_FLAGS "-Wno-missing-field-initializers"
  )
  add_custom_target(mesh_pf_rayquery_spv DEPENDS ${MESH_PF_SPV_HEADER})
  set(MESH_PF_SRCS
    src/mushr_pf_general_backend.cpp
    src/assimp_mesh_load.cpp
    src/vulkan_mesh_raycaster.cpp
    src/traversable.cpp
  )

  add_executable(make_traversable
    src/make_traversable.cpp
    src/traversable.cpp
    src/assimp_mesh_load.cpp
    src/vulkan_mesh_raycaster.cpp
  )
  target_include_directories(make_traversable PRIVATE include ${CMAKE_CURRENT_BINARY_DIR})
  target_link_libraries(make_traversable assimp::assimp Eigen3::Eigen Vulkan::Vulkan)
  target_compile_features(make_traversable PRIVATE cxx_std_17)
  add_dependencies(make_traversable mesh_pf_rayquery_spv)
  install(TARGETS make_traversable DESTINATION lib/${PROJECT_NAME})
  if(BUILD_TESTING)
    add_executable(test_traversable
      test/test_traversable.cpp
      src/traversable.cpp
      src/assimp_mesh_load.cpp
      src/vulkan_mesh_raycaster.cpp
    )
    target_include_directories(test_traversable PRIVATE include ${CMAKE_CURRENT_BINARY_DIR})
    target_link_libraries(test_traversable assimp::assimp Eigen3::Eigen Vulkan::Vulkan)
    target_compile_features(test_traversable PRIVATE cxx_std_17)
    add_dependencies(test_traversable mesh_pf_rayquery_spv)
    add_test(NAME traversable COMMAND test_traversable)

    add_executable(test_pf_start test/test_pf_start.cpp ${MESH_PF_SRCS})
    target_include_directories(test_pf_start PRIVATE include ${CMAKE_CURRENT_BINARY_DIR})
    target_link_libraries(test_pf_start assimp::assimp Eigen3::Eigen Vulkan::Vulkan)
    target_compile_features(test_pf_start PRIVATE cxx_std_17)
    add_dependencies(test_pf_start mesh_pf_rayquery_spv)
    add_test(NAME pf_start COMMAND test_pf_start)
  endif()

  add_executable(mesh_pf_node
    src/mesh_pf_main.cpp
    src/mesh_pf_node.cpp
    ${MESH_PF_SRCS}
  )
  target_include_directories(mesh_pf_node PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  )
  target_include_directories(mesh_pf_node PRIVATE
    ${CMAKE_CURRENT_BINARY_DIR}
  )
  ament_target_dependencies(mesh_pf_node
    rclcpp
    diagnostic_msgs
    sensor_msgs
    geometry_msgs
    std_srvs
    std_msgs
    tf2
    tf2_ros
  )
  target_link_libraries(mesh_pf_node
    assimp::assimp
    Eigen3::Eigen
    Vulkan::Vulkan
  )
  target_compile_features(mesh_pf_node PUBLIC cxx_std_17)
  add_dependencies(mesh_pf_node mesh_pf_rayquery_spv)

  # mesh_pf as a dora node (dora/mesh_pf_dora_node.cpp): same backend, ROS replaced at the edges.
  if(DORA_IO)
    find_package(yaml-cpp REQUIRED)
    add_executable(mesh_pf_dora dora/mesh_pf_dora_node.cpp ${MESH_PF_SRCS})
    target_include_directories(mesh_pf_dora PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_BINARY_DIR})
    # tf2 (BufferCore + LinearMath) and the geometry_msgs structs only: no rclcpp, no DDS.
    ament_target_dependencies(mesh_pf_dora tf2 geometry_msgs)
    target_link_libraries(mesh_pf_dora dora_io assimp::assimp Eigen3::Eigen Vulkan::Vulkan yaml-cpp)
    add_dependencies(mesh_pf_dora mesh_pf_rayquery_spv)
    install(TARGETS mesh_pf_dora DESTINATION lib/${PROJECT_NAME})
  endif()
else()
  message(WARNING
    "mesh_pf DISABLED (need libvulkan-dev and glslangValidator). "
    "Vulkan_FOUND=${Vulkan_FOUND} glslangValidator=${GLSLANG_VALIDATOR}")
endif()

# --- FCU node: MAVLink + EKF + low-level control + VESC + NTRIP (moved from hound_core) ---
# The EKF, frame conversion and VESC sources are compiled from the sibling repos, not copied here.
set(BUILD_FCU_CONTROL OFF)
if(NOT DEFINED INERTIAL_NAV_SHIM)
  set(INERTIAL_NAV_SHIM "${CMAKE_CURRENT_SOURCE_DIR}/../Inertial_nav_shim")
endif()
set(INERTIAL_NAV_ROS2 "${CMAKE_CURRENT_SOURCE_DIR}/../inertial_nav_ros2")
set(VESC_DRIVER_SRC "${CMAKE_CURRENT_SOURCE_DIR}/../vesc_ros2/vesc_driver")
if(EXISTS "${INERTIAL_NAV_SHIM}/nav_filter" AND EXISTS "${INERTIAL_NAV_ROS2}/src" AND EXISTS "${VESC_DRIVER_SRC}/src")
  set(BUILD_FCU_CONTROL ON)
  find_package(std_msgs REQUIRED)
  find_package(vesc_msgs REQUIRED)
  find_package(ackermann_msgs REQUIRED)
  find_package(libmavconn REQUIRED)
  find_package(tf2_geometry_msgs REQUIRED)
  find_package(mavlink REQUIRED)
  find_package(serial_driver REQUIRED)
  find_package(io_context REQUIRED)
  # vesc_interface uses Boost (bind, shared_ptr, crc, function).
  find_package(Boost REQUIRED COMPONENTS system)
  add_executable(hound_fcu_control_modular_node
    src/fcu/hound_fcu_control_modular_main.cpp
    src/fcu/hound_fcu_control_modular_node.cpp
    src/fcu/mavlink_bridge.cpp
    src/fcu/ekf_runner.cpp
    src/fcu/ll_runner.cpp
    src/fcu/vesc_runner.cpp
    src/fcu/ntrip_runner.cpp
    src/fcu/ll_controller_registry.cpp
    src/fcu/pid.cpp
    src/fcu/ackermann_ll_controller.cpp
    src/fcu/holonomic_ll_controller.cpp
    ${VESC_DRIVER_SRC}/src/vesc_interface.cpp
    ${VESC_DRIVER_SRC}/src/vesc_packet.cpp
    ${VESC_DRIVER_SRC}/src/vesc_packet_factory.cpp
    ${INERTIAL_NAV_SHIM}/nav_filter/estimator_22states.cpp
    ${INERTIAL_NAV_SHIM}/nav_filter/estimator_utilities.cpp
    ${INERTIAL_NAV_SHIM}/nav_filter/ekf_time.cpp
    ${INERTIAL_NAV_SHIM}/nav_filter/yaw_fusion.cpp
    ${INERTIAL_NAV_SHIM}/nav_filter/wmt_shim.cpp
    ${INERTIAL_NAV_ROS2}/src/frame_conversions.cpp
  )
  target_include_directories(hound_fcu_control_modular_node PRIVATE
    ${INERTIAL_NAV_SHIM}/nav_filter
    ${INERTIAL_NAV_ROS2}/include
    ${VESC_DRIVER_SRC}/include
    ${mavlink_INCLUDE_DIRS}
  )
  target_compile_definitions(hound_fcu_control_modular_node PRIVATE
    NOMINMAX
    BOOST_BIND_GLOBAL_PLACEHOLDERS
  )
  target_compile_options(hound_fcu_control_modular_node PRIVATE
    -Wno-unused-parameter
    -Wno-reorder
    -Wno-class-memaccess
  )
  ament_target_dependencies(hound_fcu_control_modular_node
    rclcpp
    sensor_msgs
    geometry_msgs
    nav_msgs
    diagnostic_msgs
    std_msgs
    vesc_msgs
    ackermann_msgs
    libmavconn
    tf2
    tf2_ros
    tf2_geometry_msgs
    serial_driver
    io_context
  )
  target_link_libraries(hound_fcu_control_modular_node ${DORA_IO} Boost::system)
  target_compile_features(hound_fcu_control_modular_node PUBLIC cxx_std_17)

  if(BUILD_TESTING)
    find_package(ament_cmake_gtest REQUIRED)
    ament_add_gtest(test_pid_safety test/test_pid_safety.cpp)
    target_compile_features(test_pid_safety PUBLIC cxx_std_17)
    ament_target_dependencies(test_pid_safety rclcpp)

    add_executable(test_ekf_runner
      test/test_ekf_runner.cpp
      src/fcu/ekf_runner.cpp
      ${INERTIAL_NAV_SHIM}/nav_filter/estimator_22states.cpp
      ${INERTIAL_NAV_SHIM}/nav_filter/estimator_utilities.cpp
      ${INERTIAL_NAV_SHIM}/nav_filter/ekf_time.cpp
      ${INERTIAL_NAV_SHIM}/nav_filter/yaw_fusion.cpp
      ${INERTIAL_NAV_SHIM}/nav_filter/wmt_shim.cpp
      ${INERTIAL_NAV_ROS2}/src/frame_conversions.cpp
    )
    target_include_directories(test_ekf_runner PRIVATE
      include ${INERTIAL_NAV_SHIM}/nav_filter ${INERTIAL_NAV_ROS2}/include)
    target_compile_definitions(test_ekf_runner PRIVATE NOMINMAX)
    target_compile_options(test_ekf_runner PRIVATE -Wno-unused-parameter -Wno-reorder -Wno-class-memaccess)
    ament_target_dependencies(test_ekf_runner rclcpp sensor_msgs geometry_msgs nav_msgs tf2)
    target_compile_features(test_ekf_runner PRIVATE cxx_std_17)
    add_test(NAME ekf_runner COMMAND test_ekf_runner)
    ament_add_gtest(test_holonomic_ll_controller
      test/test_holonomic_ll_controller.cpp
      src/fcu/holonomic_ll_controller.cpp
      src/fcu/ll_controller_registry.cpp
      src/fcu/mavlink_bridge.cpp
    )
    target_include_directories(test_holonomic_ll_controller PRIVATE ${mavlink_INCLUDE_DIRS})
    target_compile_features(test_holonomic_ll_controller PUBLIC cxx_std_17)
    target_compile_definitions(test_holonomic_ll_controller PRIVATE NOMINMAX)
    ament_target_dependencies(test_holonomic_ll_controller
      rclcpp
      sensor_msgs
      geometry_msgs
      nav_msgs
      diagnostic_msgs
      std_msgs
      libmavconn
      tf2
      tf2_ros
      tf2_geometry_msgs
    )

    ament_add_gtest(test_ackermann_ll_controller
      test/test_ackermann_ll_controller.cpp
      src/fcu/ackermann_ll_controller.cpp
      src/fcu/ll_controller_registry.cpp
      src/fcu/mavlink_bridge.cpp
    )
    target_include_directories(test_ackermann_ll_controller PRIVATE ${mavlink_INCLUDE_DIRS})
    target_compile_features(test_ackermann_ll_controller PUBLIC cxx_std_17)
    target_compile_definitions(test_ackermann_ll_controller PRIVATE NOMINMAX)
    ament_target_dependencies(test_ackermann_ll_controller
      rclcpp
      ackermann_msgs
      diagnostic_msgs
      sensor_msgs
      geometry_msgs
      tf2_ros
      libmavconn
    )
  endif()
else()
  message(WARNING
    "hound_fcu_control DISABLED (need Inertial_nav_shim, inertial_nav_ros2 and vesc_ros2 next to this package).")
endif()

install(TARGETS
  stereo_composite_modular_node
  ess_depth_node
  ess_bench
  depth_cloud_node
  DESTINATION lib/${PROJECT_NAME}
)
if(BUILD_LIDAR_MESH_COMPOSITE)
  install(TARGETS lidar_mesh_composite_node fast_lio_replay
    DESTINATION lib/${PROJECT_NAME}
  )
endif()
if(BUILD_MESH_PF)
  install(TARGETS mesh_pf_node
    DESTINATION lib/${PROJECT_NAME}
  )
endif()
if(BUILD_FCU_CONTROL)
  install(TARGETS hound_fcu_control_modular_node
    DESTINATION lib/${PROJECT_NAME}
  )
endif()

install(DIRECTORY include/
  DESTINATION include
)

ament_python_install_package(${PROJECT_NAME}
  SCRIPTS_DESTINATION lib/${PROJECT_NAME}
)

install(PROGRAMS
  scripts/install_deps.sh
  scripts/multicam_rail_replay
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
