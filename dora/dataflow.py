#!/usr/bin/env python3
"""Write a dora dataflow of the composite_sensing nodes.

  dataflow.py CONFIG.json OUT_DIR && dora run OUT_DIR/dataflow.yml

CONFIG.json:
  nodes   {id: {"kind": camera | lidar | fcu | nn_depth | mesh_pf, "params": {ROS parameters}, "name": ROS node name}}
          {id: {"kind": yoloe | mapping, "path": perception_models' scripts/dora_yoloe | hound_mapping_dora, "params": {its config}}}
          {id: {"kind": nav, "path": hound_nav's checkout, "params": {its config}}}: four nodes, ID_mission (waypoints -> goal),
          ID_manager, ID_planner, ID_controller; the drive command goes to the FCU node
          {id: {"kind": commands, "path": hound_core's scripts/dora_commands}}: what an operator types, to the node it is for;
          it also reads the health of all nodes
  mounts  {child frame: {"parent", "xyz" (m), "rpy" (deg)}}: where the cameras sit; the lidar node knows its own mount
  bridge  true (default): every output also as its ROS topic (dora_ros_bridge)
  record  a new directory: the nodes send their raw sensor data and a record.py per node writes it there
  play    {"path": a recording, ...}: play.py feeds the nodes instead of the sensors (its docstring has the options)
  extra   more dora nodes, copied as they are
The nodes are connected by kind: the FCU node reads the lidar node and the camera with enable_vslam, yoloe reads the color of
all cameras, mapping reads the pose (of the first there is: FCU, lidar, cuVSLAM), clouds, depth and masks, and so on.
"""
import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
KINDS = {  # executable, default ROS name, outputs
    "camera": ("stereo_composite_modular_node", "stereo_composite_node",
               ["odometry", "gt_odometry", "color", "depth", "ir", "color_raw", "depth_raw", "tf", "static_tf", "health"]),
    "lidar": ("lidar_mesh_composite_node", "lidar_mesh_composite",
              ["odometry", "slam_path", "slam_odometry", "lidar", "lidar_raw", "imu", "core_temp", "environment_temp",
               "map_status", "health", "static_tf"]),
    "fcu": ("hound_fcu_control_modular_node", "hound_fcu_control",
            ["imu", "mag", "baro", "gps", "gps_fused", "odometry", "ap_odometry", "mission_path", "mission_gps", "armed",
             "rc", "gps_satellites", "gps_fix_type", "gps_h_acc", "diagnostics", "control_state", "control_limits", "vesc",
             "rtcm", "tf", "health", "mavlink", "mavlink_tx"]),
    "nn_depth": ("ess_depth_node", "ess_depth", ["health"]),
    "mesh_pf": ("mesh_pf_dora", "mesh_pf", ["mesh_pose", "map_odom", "status", "particles", "health"]),
}
OTHER = {"yoloe": ["masks", "soft_maps", "mask_bits", "health"],  # other packages
         "mapping": ["local_map", "mask_map", "feature_map", "health"],
         "nav": [], "commands": ["ekf_reset", "play_tune", "map_clear", "save_layer_cake", "goal",
                                  "global_localization"]}
NOT_ROS = {"ir", "color_raw", "depth_raw", "mavlink", "mavlink_tx", "status", "particles"}  # no ROS form
# Raw data: {output: the node's input that takes it in a replay}, and the parameters that switch each side on.
RAW = {"camera": {"ir": "raw_ir", "color_raw": "raw_color", "depth_raw": "raw_depth", "static_tf": "raw_static_tf"},
       "lidar": {"lidar_raw": "raw_lidar", "imu": "raw_imu"}, "fcu": {"mavlink": "raw_mavlink"}}
RAW_ON = {"camera": {"publish_raw": True}, "lidar": {"publish_raw_cloud": True}, "fcu": {"publish_raw": True}}
# A recorded cloud's stamp already has the wire latency taken off.
FAKE = {"camera": {"camera_backend": "fake"}, "lidar": {"lidar_backend": "fake", "deskew.wire_latency_ms": 0.0},
        "fcu": {"fcu_url": "fake"}}


def queue(output, big=4):
    """dora drops the oldest message of a full queue: a short one for images and clouds, a long one for the rest."""
    return big if output.startswith(("color", "depth", "ir", "lidar")) else 1000


def build(cfg, out_dir, lib_dir):
    """The dataflow as a dict; writes the nodes' parameter files into out_dir."""
    nodes, flow, outputs = cfg["nodes"], [], {}

    def one(kind):
        ids = [i for i, n in nodes.items() if n["kind"] == kind]
        if len(ids) > 1:
            raise ValueError(f"more than one {kind} node: {ids}")
        return ids[0] if ids else None

    def edge(node, output, big=4):
        return {"source": f"{node}/{output}", "queue_size": queue(output, big)}

    for i, n in nodes.items():
        if n["kind"] not in KINDS and n["kind"] not in OTHER:
            raise ValueError(f"{i}: kind must be one of {[*KINDS, *OTHER]}")
    lidar, fcu, nn_depth, yoloe = one("lidar"), one("fcu"), one("nn_depth"), one("yoloe")
    mapping, nav, commands = one("mapping"), one("nav"), one("commands")
    if nav and not (fcu and mapping):
        raise ValueError("nav needs an fcu and a mapping node")

    def command(name):
        return {name: edge(commands, name)} if commands else {}
    cams = {n.get("params", {}).get("camera_name", "camera"): i for i, n in nodes.items() if n["kind"] == "camera"}
    mesh_pf = one("mesh_pf")
    vslam = [i for i, n in nodes.items() if n["kind"] == "camera" and n.get("params", {}).get("enable_vslam", True)]
    if fcu and len(vslam) > 1:
        raise ValueError(f"the FCU node takes cuVSLAM from one camera, but enable_vslam is on for {vslam}")

    for i, n in nodes.items():
        kind, params = n["kind"], dict(n.get("params", {}))
        if kind in OTHER:
            continue
        exe, name, outs = KINDS[kind]
        if kind == "nn_depth":
            outs = outs + [f"depth_{c}" for c in params["camera_names"]]
        outputs[i] = outs
        if kind == "fcu" and not lidar:
            params["lio_odom_topic"] = ""  # the EKF takes its pose from cuVSLAM then
        params.update(RAW_ON.get(kind, {}) if cfg.get("record") else {})
        params.update(FAKE.get(kind, {}) if cfg.get("play") else {})
        file = out_dir / f"{i}.yaml"
        file.write_text(yaml.safe_dump({"/**": {"ros__parameters": params}}))
        inputs = {"tick": "dora/timer/millis/100"}  # keeps a node without inputs alive, and tells it when dora stops
        if kind == "fcu":
            if vslam:
                inputs["vslam_odometry"] = edge(vslam[0], "odometry")
            if lidar:
                inputs.update(lio_odometry=edge(lidar, "odometry"), lidar_health=edge(lidar, "health"))
            if nav:
                inputs["drive_command"] = {"source": f"{nav}_controller/drive_command", "queue_size": 1}
            inputs |= command("ekf_reset") | command("play_tune")
        elif kind == "lidar" and fcu:
            fused = params.get("fast_lio.gps_topic", "fused").endswith("fused")
            inputs["gps"] = edge(fcu, "gps_fused" if fused else "gps")
        elif kind == "mesh_pf":
            if not (lidar and fcu):
                raise ValueError("mesh_pf needs a lidar and an fcu node")
            inputs = {"tick": "dora/timer/millis/10", "lidar": edge(lidar, "lidar"), "odom": edge(fcu, "odometry"),
                      **command("global_localization")}
        if cfg.get("play"):
            for out, raw in RAW.get(kind, {}).items():
                inputs[raw] = {"source": f"play/{i}_{out}", "queue_size": queue(out)}
        node = {"id": i, "path": str(lib_dir / exe), "inputs": inputs, "outputs": outs}
        if kind == "mesh_pf":
            # Vulkan, not CUDA: without this each start uses up one of the 32 share keys of the MPS server for good.
            node["env"] = {"MESH_PF_CONFIG": str(file), "CUDA_MPS_PIPE_DIRECTORY": "/nonexistent"}
        else:
            node["args"] = f"--ros-args -r __node:={n.get('name', name)} --params-file {file}"
        flow.append(node)

    tick = {"tick": "dora/timer/millis/100"}
    tf_from = [i for i in outputs if "static_tf" in outputs[i]]
    flow.append({"id": "static_tf", "path": str(HERE / "static_tf.py"), "env": {"MOUNTS": json.dumps(cfg.get("mounts", {}))},
                 "inputs": tick | {f"{i}_static_tf": edge(i, "static_tf") for i in tf_from}, "outputs": ["static_tf"]})
    for i, n in nodes.items():
        params = dict(n.get("params", {}))
        if n["kind"] == "yoloe":
            inputs = {f"image_{c}": edge(node, "color", big=1) for c, node in cams.items()}
            file = out_dir / f"{i}.json"
            file.write_text(json.dumps(params | {"camera_inputs": list(inputs)}))
            env = {"HOUND_SEG_CONFIG": str(file)}
        elif n["kind"] == "mapping":
            pose = fcu or lidar or next(iter(vslam), None)
            if not pose:
                raise ValueError("mapping needs the pose of an fcu or a lidar node, or of a camera with enable_vslam")
            inputs = {"static_tf": edge("static_tf", "static_tf"), "odometry": edge(pose, "odometry")}
            if lidar:
                inputs["lidar"] = edge(lidar, "lidar")
            for c, node in cams.items():
                inputs[f"depth_{c}"] = edge(nn_depth, f"depth_{c}") if nn_depth else edge(node, "depth")
            if yoloe:
                inputs["mask_bits"] = {"source": f"{yoloe}/mask_bits", "queue_size": 2}
            if mesh_pf:
                inputs["map_odom"] = edge(mesh_pf, "map_odom")  # places the prior map and the no-go zones
            inputs |= command("map_clear") | command("save_layer_cake")
            file = out_dir / f"{i}.yaml"
            file.write_text(yaml.safe_dump({"/**": {"ros__parameters": params}}))
            env = {"HOUND_MAPPING_CONFIG": str(file)}
        elif n["kind"] == "nav":
            file = out_dir / f"{i}.json"
            file.write_text(json.dumps(params))

            def newest(source):
                return {"source": source, "queue_size": 1}

            state = newest(f"{fcu}/control_state")
            period = f"dora/timer/millis/{max(10, round(1000 / params.get('control_rate_hz', 20)))}"
            slow = {"tick": "dora/timer/millis/100"}
            mission = {"tick": "dora/timer/millis/50", "control_state": state, "gps": edge(fcu, "gps"),
                       "gps_fix_type": edge(fcu, "gps_fix_type"), "mission_gps": edge(fcu, "mission_gps"), **command("goal")}
            if mesh_pf:
                mission["map_odom"] = edge(mesh_pf, "map_odom")
            manager = {"tick": period, "control_state": state, "local_map": newest(f"{mapping}/local_map"),
                       "goal": edge(f"{i}_mission", "goal"), "plan": newest(f"{i}_planner/plan")}
            for part, script, inputs, outs in (
                    ("mission", "noros/mission.py", mission, ["goal", "waypoints"]),
                    ("manager", "noros/manager.py", manager, ["pdef", "map", "track", "path"]),
                    ("planner", "planner_dora_node.py", {**slow, "pdef": newest(f"{i}_manager/pdef")}, ["plan"]),
                    ("controller", "noros/controller.py",
                     {**slow, "map": newest(f"{i}_manager/map"), "track": newest(f"{i}_manager/track")}, ["drive_command"])):
                flow.append({"id": f"{i}_{part}", "path": f"{n['path']}/hound_nav/{script}",
                             "env": {"HOUND_NAV_CONFIG": str(file)}, "inputs": inputs, "outputs": outs + ["health"],
                             "restart_policy": "on-failure"})  # the FCU node stops the car while no command comes
            continue
        elif n["kind"] == "commands":
            healthy = [k for k, m in nodes.items() if m["kind"] in KINDS or m["kind"] in ("yoloe", "mapping")]
            healthy += [f"{nav}_{part}" for part in ("mission", "manager", "planner", "controller")] if nav else []
            inputs, env = tick | {f"health_{k}": edge(k, "health") for k in healthy}, {}
        else:
            continue
        flow.append({"id": i, "path": n["path"], "env": env, "inputs": inputs, "outputs": OTHER[n["kind"]],
                     "restart_policy": "on-failure"})  # the sensor and FCU nodes run on without it
    raw = {f"{i}_{o}": edge(i, o, big=30) for i, n in nodes.items() for o in RAW.get(n["kind"], {})}
    if cfg.get("bridge", True):
        flow.append({"id": "ros_bridge", "path": str(lib_dir / "dora_ros_bridge"), "inputs": tick | {
            "mounts": edge("static_tf", "static_tf"),
            **{f"{i}_{o}": edge(i, o) for i, outs in outputs.items() for o in outs if o not in NOT_ROS},
            **({"nav_path": edge(f"{nav}_manager", "path"), "nav_waypoints": edge(f"{nav}_mission", "waypoints")} if nav else {})}})
    if cfg.get("record"):
        for i, n in nodes.items():  # a process each: one Python process is too slow for all, and dora then drops silently
            if n["kind"] in RAW:
                flow.append({"id": f"record_{i}", "path": str(HERE / "record.py"),
                             "env": {"RECORD_DIR": str(Path(cfg["record"]) / i)},
                             "inputs": tick | {k: v for k, v in raw.items() if v["source"].startswith(f"{i}/")}})
    if cfg.get("play"):
        flow.append({"id": "play", "path": str(HERE / "play.py"), "env": {"PLAY": json.dumps(cfg["play"])},
                     "inputs": tick, "outputs": list(raw)})
    return {"nodes": flow + cfg.get("extra", [])}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    from ament_index_python.packages import get_package_prefix
    out = Path(sys.argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    lib = Path(get_package_prefix("composite_sensing")) / "lib" / "composite_sensing"
    flow = build(json.loads(Path(sys.argv[1]).read_text()), out, lib)
    (out / "dataflow.yml").write_text(yaml.safe_dump(flow, sort_keys=False))
    print(out / "dataflow.yml")
