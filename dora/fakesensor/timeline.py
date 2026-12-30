"""Fake-sensor timeline for the mesh_pf player (fake_sensor_dora.py); the ROS names are given for reference.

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

Scenarios (seeds: inp["seed_pose7"] if present, else identity; "seed_perturbed" = seed * (0.3, -0.2, 0, yaw 4 deg);
"seed_kidnapped" = seed * (6, -4, 0, yaw 40 deg); "seed_turned" = seed * yaw 180 deg). All run the node defaults; PF_EXTRA_FILE overrides params.
  tf / pose   the seeding paths (short inputs):
              tf    init_from_tf from a static aruco_map<-odom TF; trigger at scan 60, hunt 62..65 -> re-seed from the TF
              pose  wait_for_aruco_hunt: hunt + map_odom pose at scans 2..4; trigger + hunt + a perturbed pose at 70..74
  def_pf      seed TF from the inputs, nothing else: a full-bag track
  def_gps     global init in the input's init_bb6 box (a GPS fix +- 2 m), unknown heading
  def_cal_ok / def_cal_bad      kidnap detection off, normal vs kidnapped seed: read the confidence statistic
  def_cal_turned / def_kid_turned  the same with the seed facing backwards: the wrong pose that fits best
  def_kid_none / _start / _mid  kidnap detection on: no kidnap; kidnapped seed; re-seeded wrong by the ArUco path at 60 s
  *_viz       the same with 256 particles per scan dumped for the video
"""
import numpy as np

ODOM_LEAD_NS = 15_000_000
IDENTITY = np.array([0, 0, 0, 1, 0, 0, 0], np.float64)          # x y z qw qx qy qz


def compose(a, b):
    """pose7 a * b (x y z qw qx qy qz)."""
    qa, qb = a[3:], b[3:]
    w1, x1, y1, z1 = qa
    w2, x2, y2, z2 = qb
    q = np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                  w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])
    v = np.r_[0.0, b[:3]]
    qc = qa * np.array([1, -1, -1, -1])

    def mul(p, r):
        return np.array([p[0] * r[0] - p[1] * r[1] - p[2] * r[2] - p[3] * r[3],
                         p[0] * r[1] + p[1] * r[0] + p[2] * r[3] - p[3] * r[2],
                         p[0] * r[2] - p[1] * r[3] + p[2] * r[0] + p[3] * r[1],
                         p[0] * r[3] + p[1] * r[2] - p[2] * r[1] + p[3] * r[0]])
    t = mul(mul(qa, v), qc)[1:] + a[:3]
    return np.r_[t, q]


def yaw_pose(x, y, z, yaw):
    return np.array([x, y, z, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)], np.float64)


_TRACK = {"params": {"init_from_tf": True, "wait_for_aruco_hunt": False, "init_tf_parent": "aruco_map"},
          "start": [("seed_tf", "seed")], "before_cloud": {}}
_GLOBAL = {"init_from_tf": False, "wait_for_aruco_hunt": False, "global_init_on_start": True}
# Search box (bag 0830, prior frame); the limits are the node defaults.
_KID = {"mushr_kidnap_detect": True,
        "init_bb": {"xmin": 18.0, "ymin": 64.0, "zmin": 30.0, "xmax": 62.0, "ymax": 108.0, "zmax": 46.0}}
_CAL = {**_TRACK, "params": {**_TRACK["params"], "mushr_kidnap_detect": False}}

SCENARIOS = {
    "tf": {"params": {"init_from_tf": True, "wait_for_aruco_hunt": False, "init_tf_parent": "aruco_map"},
           "start": [("seed_tf", "seed")],
           "before_cloud": {60: [("trigger", None)], 62: [("hunting", True)], 65: [("hunting", False)]}},
    "pose": {"params": {"init_from_tf": False, "wait_for_aruco_hunt": True, "init_tf_parent": "map"},
             "start": [],
             "before_cloud": {2: [("hunting", True), ("map_odom", "seed")], 4: [("hunting", False)],
                              70: [("trigger", None), ("hunting", True)],
                              72: [("map_odom", "seed_perturbed")],
                              74: [("hunting", False)]}},
    "def_pf": _TRACK,
    "def_gps": {"params": _GLOBAL, "start": [], "before_cloud": {}},
    "def_cal_ok": _CAL,
    "def_cal_bad": {**_CAL, "start": [("seed_tf", "seed_kidnapped")]},
    "def_cal_turned": {**_CAL, "start": [("seed_tf", "seed_turned")]},
    "def_kid_turned": {**_TRACK, "params": {**_TRACK["params"], **_KID}, "start": [("seed_tf", "seed_turned")]},
    "def_kid_none": {**_TRACK, "params": {**_TRACK["params"], **_KID}},
    "def_kid_start": {**_TRACK, "params": {**_TRACK["params"], **_KID}, "start": [("seed_tf", "seed_kidnapped")]},
    "def_kid_mid": {"params": {"init_from_tf": False, "wait_for_aruco_hunt": True, "init_tf_parent": "aruco_map", **_KID},
                    "start": [],
                    "before_cloud": {2: [("hunting", True), ("map_odom", "seed")], 4: [("hunting", False)],
                                     598: [("trigger", None)], 600: [("hunting", True), ("map_odom", "seed_kidnapped")],
                                     602: [("hunting", False)]}},
}
for _s in ("def_pf", "def_gps"):
    SCENARIOS[f"{_s}_viz"] = {**SCENARIOS[_s], "params": {**SCENARIOS[_s]["params"], "debug_particles_n": 256}}


def steps(inp, scenario):
    sc = SCENARIOS[scenario]
    seed = np.asarray(inp["seed_pose7"], np.float64) if "seed_pose7" in inp else IDENTITY
    token = {"seed": seed, "seed_perturbed": compose(seed, yaw_pose(0.3, -0.2, 0.0, np.deg2rad(4.0))),
             "seed_kidnapped": compose(seed, yaw_pose(6.0, -4.0, 0.0, np.deg2rad(40.0))),
             "seed_turned": compose(seed, yaw_pose(0.0, 0.0, 0.0, np.pi))}

    def sub(v):
        return token[v] if isinstance(v, str) else v
    out = [(k, sub(v)) for k, v in sc["start"]]
    os_, cs = inp["odom_stamp_ns"], inp["cloud_stamp_ns"]
    i = 0
    for j, c in enumerate(cs):
        while i < len(os_) and os_[i] <= c + ODOM_LEAD_NS:
            out.append(("odom", i))
            i += 1
        out += [(k, sub(v)) for k, v in sc["before_cloud"].get(j, [])]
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
    """mesh_pf params (ROS params-file layout; the dora node reads the same file). PF params: the node defaults."""
    q = inp["lidar_xyzw"]
    t = inp["lidar_xyz"]
    p = {"map_file": map_file, "map_frame": "map", "odom_frame": "odom", "base_frame": "base_link",
         "publish_tf": True, "localize_hz": 10.0, "global_init_on_start": False, "init_tf_timeout_s": 0.0,
         "xyz": {"x": float(t[0]), "y": float(t[1]), "z": float(t[2])},
         "use_quat_extrinsic": True, "quat": {"x": float(q[0]), "y": float(q[1]), "z": float(q[2]), "w": float(q[3])}}
    p.update(SCENARIOS[scenario]["params"])
    p.update(extra or {})
    if "init_bb6" in inp and not p.get("init_from_tf", False):   # per-input search box (e.g. a GPS fix +- 2 m)
        b = [float(v) for v in inp["init_bb6"]]
        p["init_bb"] = dict(zip(("xmin", "ymin", "zmin", "xmax", "ymax", "zmax"), b))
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
