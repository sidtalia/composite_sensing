# composite_sensing

Stereo + lidar composite sensing for HOUND.

- **`CameraDevice` / `RealsenseCameraDevice` / `DatasetCameraDevice`** — transport-agnostic stereo/color/depth (RealSense or rail-sim PNG dataset)
- **`VslamBackend` / `CuvslamBackend`** — VO/SLAM from stereo frames (Isaac `libcuvslam`)
- **`LidarDevice` / `LivoxLidarDevice`** — Livox Mid-360(S) (SDK2)
- **`FastLioOdometry` / `LioSlam`** — lidar-inertial odometry and deskewing; loop closure and saved maps
- **`MushrPfGeneralBackend`** — mesh localization: mushr_pf's particle filter in 6-DoF against a prior mesh, one motion step per odom message, sensor update as one Vulkan `rayQuery` pass (particles × beams). Seeded from ArUco / a TF, or global init over drivable cells.
- **Nodes:** `stereo_composite_modular_node`, `ess_depth_node` (learned stereo depth, ESS or FFS), `lidar_mesh_composite_node`, `fast_lio_replay`, `mesh_pf_node`, `hound_fcu_control_modular_node`, `multicam_rail_replay`

## Health

Every node publishes its components on `/composite_sensing/health` (`DiagnosticArray`, 2 Hz): name, OK or ERROR, and a few words on what is missing. Components: the camera names, `nn_depth`, `lidar`, `lidar_slam`, `mesh_pf`, `fcu`. Watch it with `ros2 topic echo /composite_sensing/health`.

## Hold mode (Ackermann low-level controller)

The car gets neutral commands and ArduPilot is put in HOLD while a reason is set: `nan_command`, `stale_command`, `lidar_unhealthy`, `ekf_lost` (these four in auto only), `nan_sensor`, `stale_imu`, `stale_rc`, `no_fcu`, `no_vesc`. The reasons and the time are on `/low_level_diagnostics`.

| Parameter | Default | |
|---|---|---|
| `ll.input_timeout_s` | 0.1 | a drive command or IMU sample older than this is stale |
| `ll.rc_timeout_s` | 0.5 | the same for the RC |
| `ll.lidar_timeout_s` | 1.0 | without a healthy `lidar` for this long, hold. 0: do not ask (no lidar on the car) |
| `ll.hold.auto_resume` | true | true: drive on once all reasons are gone for `resume_after_s`. false: wait until the driver leaves auto and comes back |
| `ll.hold.resume_after_s` | 1.0 | |

## Lidar node

FAST-LIO deskews every scan with the lidar's own IMU. Outputs: the deskewed cloud on `/livox/cloud`, the smooth pose on `/lidar_inertial/odom`, the loop-closed pose on `/lidar_inertial/slam_odom`, the keyframe path on `/lidar_inertial/slam_path`, the map status on `/lidar_inertial/map_status`.

| Parameter | Default | |
|---|---|---|
| `deskew.enable` | true | false: the cloud is already deskewed |
| `fast_lio.map_dir` | empty | directory of the saved map (`map.points`, `map.index`). Empty: neither load nor save |
| `fast_lio.map_radius_m` | 100 | keyframes this close are in memory, the others on disk |
| `fast_lio.gps_topic` | `/hound_fcu_control/gps/fused` | the EKF's position, only published with `fuse_gps`. Otherwise use `/hound_fcu_control/gps/fix` |

One map file holds all drives. At start the keyframes around the GPS position are loaded and searched. A drive is added to it only while its path fits good GPS fixes.

## Learned stereo depth

`ess_depth_node` runs an engine file that loads only in the TensorRT version that built it. After a TensorRT update, build the Fast-FoundationStereo engine again with `scripts/build_ffs_engine.py` (its header has the steps, about 10 minutes on the Orin).

Time per camera in the node on an AGX Orin (TensorRT 11.4, fp16), cameras run one after the other:

| Input | Iterations | ms |
|---|---|---|
| 640x384 | 8 | 148 |
| 640x384 | 4 | 129 |
| 512x288 | 8 | 86 |
| 512x288 | 4 | 75 |

## Known limitation: cuVSLAM

cuVSLAM can be **overconfident** after large motions: tracking continues in a new attitude reference while reported confidence stays high. With a single VSLAM source into the EKF, glitches are hard to detect (tilt re-align is a partial mitigation). Prefer multi-cam VSLAM or an independent absolute pose (GPS / mesh_pf / mocap). GPS should make disagreement easier to spot; mocap validation is planned. See `hound_core/config/SSoT.yaml` (`stereo_composite` header) and `hound_core/docs/context.md`.

`mesh_pf_node` publishes `/localization/mesh_pose` (`PoseWithCovarianceStamped`) as a map-absolute aid for the EKF. Relocalize: `ros2 service call /mesh_pf/global_localization std_srvs/srv/Empty {}`.

## Install dependencies

From a fresh container / host (needs `sudo` or root for apt):

```bash
bash /root/colcon_ws/src/composite_sensing/scripts/install_deps.sh
```

Or after the package is built/installed:

```bash
ros2 run composite_sensing install_deps.sh
```

The script installs apt packages (`libassimp-dev`, `libvulkan-dev`,
`glslang-tools`, `libeigen3-dev`, …), checks RealSense + Livox-SDK2 +
cuVSLAM paths, and exits non-zero if anything required is missing.
`mesh_pf_node` / `mesh_pf_dora` need `libvulkan-dev` and `glslangValidator`
at configure time (the shaders are compiled to SPIR-V) and a GPU with
Vulkan ray query at run time; without them CMake skips the mesh PF. Run
this script **before** the first `colcon build` of this package
(`hound_core/scripts/build_hound_stack.sh` does). After installing missing packages:
`colcon build --packages-select composite_sensing --cmake-force-configure`.

| Env | Effect |
|-----|--------|
| `SKIP_APT=1` | Verify only; do not run `apt-get` |
| `CUVSLAM_INCLUDE_DIR` / `CUVSLAM_LIB` | Override cuVSLAM discovery |

cuVSLAM resolution order: env overrides → `/opt/cuvslam` → Isaac ROS Jazzy (`isaac_ros_nitros` + `libcuvslam.so`).

Workspace siblings expected for lidar: `../Livox-SDK2` (built in `build/`), `../FAST_LIO` and `../fast_gicp`, both with their patch from `patches/`. `hound_core/scripts/clone_hound_stack.sh` gets and patches them.

## Build

```bash
source /opt/ros/jazzy/setup.bash
cd /root/colcon_ws
colcon build --packages-select composite_sensing
source install/setup.bash
```

## Run

Prefer launching via `hound_core` SSoT (`stereo_composite:` / `lidar.composite:`). Manual:

```bash
ros2 run composite_sensing stereo_composite_modular_node --ros-args \
  -p serial_number:=030422250301 -p enable_color:=true

# DatasetCameraDevice (rail sim) via the same modular node:
ros2 run composite_sensing stereo_composite_modular_node --ros-args \
  -p camera_backend:=dataset \
  -p dataset_path:=/path/to/rail_sim/race-2_multicam \
  -p dataset_view:=front \
  -p dataset_rate_hz:=10.0 \
  -p enable_vslam:=false \
  -p warmup_frames:=0 \
  -p enable_color:=true -p enable_depth:=true \
  -p camera_name:=front -p base_frame:=front_link

ros2 run composite_sensing lidar_mesh_composite_node --ros-args \
  -p lidar_ip:=192.168.1.138 -p local_ip:=192.168.1.50
```

## EKF inputs

`hound_fcu_control_modular_node` takes the pose from FAST-LIO (`lio_odom_topic`) and only the body velocity from cuVSLAM. With `lio_odom_topic: ""` it takes the cuVSLAM pose instead.

The filter starts with the first pose, or at once with `fuse_gps`. It takes the start speed and tilt from that pose message and the heading from the compass, so it can also start or be reset while driving. cuVSLAM velocity counts from the 20th FAST-LIO pose on (2 s).

After 1 s with neither a pose nor a velocity the EKF counts as lost, also when they come back: the car holds in auto until an `ekf_reset` (the alias of `hound_dora send ekf_reset`; in the ROS launch `clear_state`). An EKF that has not started counts as lost too.

## dora

The nodes also run in a dora dataflow, with recording of the raw sensor data and replay through the real nodes: [dora/README.md](dora/README.md).

## mesh_pf

`mesh_pf_node` (SSoT `mesh_pf:`) and `mesh_pf_dora` run the mushr PF against a triangle map (Vulkan ray query).

The map needs its `.traversable` file next to it: which triangles the robot can drive on. Without it the filter
does not run, and its health says so. Make it once per map, from the mesh alone:

```bash
ros2 run composite_sensing make_traversable /path/to/map.dae
```

It takes the ground (open to the sky, nothing below) and everything the robot can drive to from it: no step above
0.2 m, no slope above 30 deg, no wall in between, 0.5 m of headroom. Check the printed area and height. For
floors that the ground does not lead to, or an indoor map, add `--seed X Y Z` with a point on the floor.

### Example maps

Four PF meshes of the swamp area east of the UW campus, with their `.traversable` files. They are attached to the
`swamp-maps-v1` release, not in the repo (1.8 GB compressed). All use one frame: x east, y north of 47.656002, -122.298107,
z NAVD88.

```bash
scripts/get_swamp_maps.sh ~/maps nw     # nw (400 MB unpacked), ne, trailm, trails; none named = all
```

| Map | x (m) | y (m) |
|---|---|---|
| `nw` | -90..40 | 160..252 |
| `ne` | 50..105 | 40..195 |
| `trailm` | 25..100 | -150..45 |
| `trails` | -110..60 | -255..-145 |

Made from USGS 3DEP lidar (King County 2021), stereo from robot drives in August 2023, and OpenStreetMap
(© OpenStreetMap contributors, ODbL). Tall grass and reeds are missing.

`map←odom` is latched on `/tf_static` (same pattern as ArUco) so RViz can
look up `livox_frame→map` at the cloud stamp. A second static map←odom
(bag ArUco) will fight it.

```bash
ros2 run composite_sensing mesh_pf_node --ros-args \
  -p map_file:=/path/to/map.dae \
  -p cloud_topic:=/livox/cloud
```
