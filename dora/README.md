# The nodes in a dora dataflow

Every node of this package works both ways. dora starts it: its inputs and outputs are dora messages. Anything else starts it: they are ROS topics, as before. `include/composite_sensing/io.hpp` decides, by the variable `DORA_NODE_CONFIG`.

In dora the nodes still use rclcpp for parameters and logs, but nothing goes over ROS. On the robot, hound_core's `scripts/hound_dora` starts everything with the settings of the SSoT; this file is about the parts.

## Build

Needs the dora v0.5.0 sources, with `cargo build -p dora-node-api-cxx --release` done, and pyarrow:

```bash
colcon build --packages-select composite_sensing --cmake-args \
  -DHOUND_DORA_ROOT=/root/colcon_ws/third_party/dora-0.5.0 \
  -DHOUND_ARROW_DIR=/usr/local/lib/python3.12/dist-packages/pyarrow
```

Without these two options the package builds as before, ROS only.

## Run

```bash
ros2 run composite_sensing dataflow.py config.json out/ && dora run out/dataflow.yml
```

`dataflow.py` connects the nodes and writes their parameter files. Example, the lidar alone:

```json
{"nodes": {"lidar": {"kind": "lidar", "params": {"lidar_ip": "192.168.1.138", "local_ip": "192.168.1.50"}}}}
```

- **Bridge to ROS** (temporary): on by default. `dora_ros_bridge` publishes every output on the topic it has without dora, and `/tf`. It converts images and clouds only while somebody subscribes.
- **Record**: `"record": "/a/new/dir"`. One switch: the nodes send their raw data and `record.py` writes it.
- **Replay**: `"play": {"path": "/a/recording"}`. One switch: the nodes read `play.py` instead of the sensors.
- **An old ROS bag**: `from_ros_bag.py` turns its lidar, IMU and camera topics into a recording. The FCU node needs `/mavlink/from`, which only bags recorded with mavros have. Its EKF needs the IMU at 200 Hz, as the node asks of a real FCU: with the 50 Hz of a 2023 bag the pose ran away.

## Perception and mapping

`dataflow.py` also starts YOLOE (perception_models) and hound_mapping, and connects them. `params` is each node's own config:

```json
{"nodes": {"front": {"kind": "camera", "params": {"camera_name": "camera_front"}},
           "lidar": {"kind": "lidar", "params": {}},
           "fcu": {"kind": "fcu", "params": {}},
           "yoloe": {"kind": "yoloe", "path": ".../perception_models/scripts/dora_yoloe", "params": {"outputs": ["mask_bits"]}},
           "mapping": {"kind": "mapping", "path": ".../hound_mapping_dora", "params": {"use_mask_maps": true}}},
 "mounts": {"camera_front_link": {"parent": "base_link", "xyz": [0.12, 0.05, 0.05], "rpy": [0.8, 1.5, 0.8]}}}
```

- **mounts**: in ROS the camera mounts come from `static_transform_publisher`. Here `static_tf.py` adds them to the transforms of the sensor nodes and sends all of them as one message, because the mapper has one input for them. Without its mount a camera's depth and masks do not get into the map.
- The first camera leads: YOLOE runs when its image arrives, with the newest one of the others. Its engine is built for a fixed number of cameras.
- The mapper's `use_lidar_motion_compensation` must stay off: the cloud is already deskewed.
- With a `mesh_pf` node its `map_odom` goes to the mapper too. It places the mapper's prior map and no-go zones, so these and the PF's mesh must be in one frame.
- **PF start**: the first scan weighs `mushr_init_samples` (65536) Halton samples of x, y and heading on the drivable ground of `init_bb`, about 40 ms once. 4096 particles go on for 3 s, then `num_particles`. In a 30 x 30 m box about 9 of 10 starts end right; keep the box small, since similar-looking places stay possible.
- **Lost PF**: the PF judges its own fit to the mesh, averaged over 3 s. Below `mushr_kidnap_log_conf_per_beam` (-5.65) it is lost and searches `init_bb` again (about 13 s). It sends `map_odom` only after the fit was above `mushr_found_log_conf_per_beam` (-5.1); `status.found` says so. `init_bb` must cover the whole drive.
- dora starts no node before all have connected, and a node that ends before that stops them all, the FCU node too. So every node connects first, and loads its model or opens its device after that. YOLOE and the mapper are started again when they crash; the others run on meanwhile.
- `local_map` has no ROS form yet, so a planner that reads the ROS topic does not see this map.

## Planner and operator

`{"kind": "nav", "path": ".../src/hound_nav", "params": {the SSoT's nav block}}` starts hound_nav's four nodes: mission (waypoints to goal), manager (keeps the path), planner (IGHA*) and controller (MPPI). It needs an `fcu` and a `mapping` node. The controller's `drive_command` goes to the FCU node, which holds the car when no command comes, so a crash in these nodes stops the car.

`{"kind": "commands", "path": ".../hound_core/scripts/dora_commands"}` passes on what an operator types: `ekf_reset`, `play_tune`, `map_clear`, `save_layer_cake`, `global_localization` (the particle filter) and `goal`.

## Raw data

| Node | Output | What |
|---|---|---|
| lidar | `lidar_raw`, `imu` | the cloud before deskewing, and the lidar's IMU |
| camera | `ir`, `color`, `depth`, `static_tf` | every IR pair with its calibration, the images as the camera gave them |
| fcu | `mavlink` | every packet from the flight controller |

Clouds, IMU and MAVLink are stored exactly, depth is packed without loss, IR and color become H.265 on the Jetson's encoder. Each sensor node has its own low-priority recorder process and folder; the sensor nodes do not wait for it. A recorder that cannot keep up loses messages. It reports those it drops itself, but not those dora drops from a full input queue: compare the counts it prints at the end.

Lidar, FCU and three cameras (IR 640x480 at 30 fps) on the Jetson: no lidar scan or MAVLink packet lost, one IR pair of 3102 missing, about 2 cores, 22 MB/s = 80 GB an hour. The lidar pose comes 7 ms later than without recording, the cuVSLAM pose 2 ms. Not measured: IR at 60 fps.

The video costs accuracy when cuVSLAM runs again on it. One camera, 36 s, 40 m, against unpacked images (which repeat within 0.05 m):

| `BITS_PER_PIXEL` in `recording.py` | Size, with color and depth | IR quality | cuVSLAM moves by (median) |
|---|---|---|---|
| IR unpacked | 781 MB | exact | 0 |
| 1.0 (default) | 277 MB | 51.7 dB | 0.29 m |
| 0.3 | 197 MB | 48.4 dB | 0.75 m |

## Fake sensors

`lidar_backend: fake`, `camera_backend: fake` and `fcu_url: fake` replace the drivers with dora inputs, so the rest of the node runs as on the robot. A simulator can send them too:

| Node | Input | Type |
|---|---|---|
| lidar | `raw_lidar`, `raw_imu` | `lidar_scan`, `imu` |
| camera | `raw_ir`, `raw_color`, `raw_depth`, `raw_static_tf` | `stereo_frame`, `camera_frame` (two), `static_tf` |
| fcu | `raw_mavlink` | `mavlink`. The node's own packets, drive commands included, are on the output `mavlink_tx` |

The nodes use the host clock, so stamps must be near now. `play.py` moves all recorded stamps by one amount. The camera node starts only when it has one message of each stream that is on, because they hold the calibration.

## Messages

The format is that of `perception_models/dora_io.py` and hound_mapping: a one-element Arrow struct `{_type, _v: 1, body}`. `dora_msg.hpp` is a copy of hound_mapping's, keep them the same. Every body has `stamp_ns` (i64), and those with a ROS topic also `stamp` (f64 s), `frame_id` and `topic`. Poses are `x y z qw qx qy qz`.

| Type | Body |
|---|---|
| `odometry` | `child_frame_id`, `pose` f64[7], `twist` f64[6] (body frame), `pose_covariance`, `twist_covariance` f64[36]; first element -1: unknown |
| `imu` | `accel`, `gyro` f64[3], `orientation` f64[4], `orientation_covariance` f64[9] |
| `gps_fix` | `lat`, `lon`, `alt`, `status`, `service`, `covariance` f64[9], `covariance_type` |
| `lidar_scan` | `points` f32[N,3], `intensity` f32[N], `time` f32[N] seconds after the stamp |
| `camera_frame` | `name`, `valid` (false: a black image, the camera gives none; pass it on, use nothing of it), `rgb` u8[H,W,3] or `depth` f32[H,W] in m, `encoding`, `intrinsics` f64[3,3], `distortion_model`, `distortion`, `info_topic` |
| `stereo_frame` | `left`, `right` u8[H,W], `left_lens`, `right_lens` f64[9] = fx fy cx cy k1 k2 p1 p2 k3, `left_to_right` f64[12] = rotation by columns, translation |
| `mavlink` | `msgid`, `data` u8[N], one packet as on the wire. A replay adds `shift_ns` |
| `tf`, `static_tf` | `transforms`: list of `parent`, `child`, `stamp_ns`, `pose` |
| `f64_array`, `u8` | `data`: the control state (f64[N]), the GPS fix type (i64) |
| `path` | `poses` f64[N,7], `latched`: a mission or a plan. In a GPS mission x, y, z are lat, lon, alt |
| `drive_command` | `steering_angle` rad, `speed` m/s. For the holonomic base `twist_command`: `vx`, `vy`, `wz` |
| `goal` | from the mission node: `id`, `pose` f64[3] = x y yaw in odom, empty = stop. From the operator: `action` = goal, cancel or mission, `pose`, `frame` |
| `text`, `empty` | `text`: a tune. `empty`: the other commands |
| `ros` | any other ROS message: `ros_type`, `latched`, `data` = its CDR bytes. Only ROS-aware readers understand it |

Every node needs the input `tick` from a dora timer: without it dora ends a node whose inputs are closed or missing. `dataflow.py` adds it.
