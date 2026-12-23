"""Fake-sensor timeline shared by the ROS and the dora player: the same steps in the same order on both sides.

Step kinds:
  ("odom", i)          odom<-base sample i (ROS: /tf; dora: input "odom")
  ("cloud", j)         scan j (ROS: /livox/cloud PointCloud2 x y z float32; dora: input "lidar"); the players wait for
                       the node's answer before the next step (lockstep)
  ("seed_tf", pose7)   static <init_tf_parent> <- odom (ROS: /tf_static; dora: input "map_odom_tf")
  ("hunting", bool)    ROS: /aruco_registration/hunting; dora: input "hunting"
  ("map_odom", pose7)  ROS: /aruco_registration/map_odom; dora: input "map_odom"
  ("trigger", None)    ROS: /aruco_registration/trigger; dora: input "trigger"
Odom samples with stamp <= cloud stamp + ODOM_LEAD_NS go before the cloud, so the node's lookup at the cloud stamp is
an interpolation between two samples on both sides. "now" (ROS /clock, dora: newest stamp seen) = newest stamp sent.

Scenarios:
  tf    init_from_tf from a static aruco_map<-odom TF; trigger at scan 60, hunt 62..65 -> re-seed from the TF
  pose  wait_for_aruco_hunt: hunt + map_odom pose at scans 2..4; trigger + hunt + a perturbed pose at 70..74 (the node
        then finds its own map<-odom on /tf_static first, as the ROS node does)
"""
import numpy as np

ODOM_LEAD_NS = 15_000_000
IDENTITY = np.array([0, 0, 0, 1, 0, 0, 0], np.float64)          # x y z qw qx qy qz


def yaw_pose(x, y, z, yaw):
    return np.array([x, y, z, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)], np.float64)


SCENARIOS = {
    "tf": {"params": {"init_from_tf": True, "wait_for_aruco_hunt": False, "init_tf_parent": "aruco_map"},
           "start": [("seed_tf", IDENTITY)],
           "before_cloud": {60: [("trigger", None)], 62: [("hunting", True)], 65: [("hunting", False)]}},
    "pose": {"params": {"init_from_tf": False, "wait_for_aruco_hunt": True, "init_tf_parent": "map"},
             "start": [],
             "before_cloud": {2: [("hunting", True), ("map_odom", IDENTITY)], 4: [("hunting", False)],
                              70: [("trigger", None), ("hunting", True)],
                              72: [("map_odom", yaw_pose(0.3, -0.2, 0.0, np.deg2rad(4.0)))],
                              74: [("hunting", False)]}},
}


def steps(inp, scenario):
    sc = SCENARIOS[scenario]
    out = list(sc["start"])
    os_, cs = inp["odom_stamp_ns"], inp["cloud_stamp_ns"]
    i = 0
    for j, c in enumerate(cs):
        while i < len(os_) and os_[i] <= c + ODOM_LEAD_NS:
            out.append(("odom", i))
            i += 1
        out += sc["before_cloud"].get(j, [])
        out.append(("cloud", j))
    return out


def stamp_of(inp, step):
    k, a = step
    if k == "odom":
        return int(inp["odom_stamp_ns"][a])
    if k == "cloud":
        return int(inp["cloud_stamp_ns"][a])
    return None


def params(inp, scenario, map_file, extra=None):
    """mesh_pf params (ROS params-file layout; the dora node reads the same file)."""
    q = inp["lidar_xyzw"]
    t = inp["lidar_xyz"]
    p = {"map_file": map_file, "map_frame": "map", "odom_frame": "odom", "base_frame": "base_link",
         "publish_tf": True, "tracking_backend": "micp", "micp_iterations": 10, "micp_samples": int(inp["cloud_pts"].shape[1]),
         "micp_max_dist_m": 0.5, "micp_adaptive_max_dist_min_m": 0.05, "localize_hz": 10.0,
         "global_init_on_start": False, "raycast_backend": "embree", "tracking_motion": "odom",
         "init_tf_trans_std_m": 0.2, "init_tf_rot_std_deg": 3.0, "init_tf_timeout_s": 0.0,
         "xyz": {"x": float(t[0]), "y": float(t[1]), "z": float(t[2])},
         "use_quat_extrinsic": True, "quat": {"x": float(q[0]), "y": float(q[1]), "z": float(q[2]), "w": float(q[3])}}
    p.update(SCENARIOS[scenario]["params"])
    p.update(extra or {})
    return {"mesh_pf": {"ros__parameters": p}}


def record(path, stamps, results):
    """results: stamp -> dict(pose7 x y z qx qy qz qw, cov36, map_odom7 x y z qx qy qz qw or None)."""
    K = len(stamps)
    has_pose, has_mo = np.zeros(K, bool), np.zeros(K, bool)
    pose, cov, mo = np.full((K, 7), np.nan), np.full((K, 36), np.nan), np.full((K, 7), np.nan)
    for k, s in enumerate(stamps):
        r = results.get(int(s))
        if r is None:
            continue
        if r.get("pose") is not None:
            has_pose[k], pose[k], cov[k] = True, r["pose"], r["cov"]
        if r.get("map_odom") is not None:
            has_mo[k], mo[k] = True, r["map_odom"]
    np.savez(path, stamp_ns=np.asarray(stamps, np.int64), has_pose=has_pose, pose=pose, cov=cov, has_map_odom=has_mo,
             map_odom=mo)
