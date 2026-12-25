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
  (seeds: inp["seed_pose7"] if present, else identity; "seed_perturbed" = seed * (0.3, -0.2, 0, yaw 4 deg))
  tf    init_from_tf from a static aruco_map<-odom TF; trigger at scan 60, hunt 62..65 -> re-seed from the TF
  pose  wait_for_aruco_hunt: hunt + map_odom pose at scans 2..4; trigger + hunt + a perturbed pose at 70..74 (the node
        then finds its own map<-odom on /tf_static first, as the ROS node does)
  tf_stable  tf with micp_sampling stable (256 of 1024 points)
  track seed TF from the inputs (seed_pose7), nothing else: a real run over a long input set
  pf    tf with tracking_backend pf: statistical comparison (pf_compare.py), not bitwise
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
}
# Real run on a full bag: seed <init_tf_parent> <- odom from the inputs (inp["seed_pose7"], e.g. prior <- odom), no
# trigger / hunt; tracking from there.
SCENARIOS["track"] = {"params": {"init_from_tf": True, "wait_for_aruco_hunt": False, "init_tf_parent": "aruco_map",
                                 "micp_samples": 1024},
                      "start": [("seed_tf", "seed")], "before_cloud": {}}
SCENARIOS["track_stable"] = {**SCENARIOS["track"], "params": {**SCENARIOS["track"]["params"],
                                                              "micp_sampling": "stable", "micp_pool": 4096}}
# PF -> MICP-L handoff (the recommended use of the framework): seed with σ 1 m / 5 deg, the PF converges, then MICP.
SCENARIOS["track_handoff"] = {**SCENARIOS["track"], "params": {**SCENARIOS["track"]["params"], "micp_pf_handoff": True}}
# Live SSoT settings (hound_core SSoT mesh_pf): GPU ray casting (auto = Vulkan RT, else Embree), 1024 x 1024 PF.
LIVE = {"raycast_backend": "auto", "num_particles": 1024, "tracking_particles": 1024, "beam_samples": 1024}
SCENARIOS["pf_live"] = {**SCENARIOS["tf"], "params": {**SCENARIOS["tf"]["params"], "tracking_backend": "pf", **LIVE}}
SCENARIOS["tf_live"] = {**SCENARIOS["tf"], "params": {**SCENARIOS["tf"]["params"], **LIVE}}
SCENARIOS["pf_live_embree"] = {**SCENARIOS["pf_live"],
                               "params": {**SCENARIOS["pf_live"]["params"], "raycast_backend": "embree"}}
# MICP-L on the GPU (Vulkan RT via raycast_backend auto) with more points: track_vk<N> = N micp_samples.
for _n in (1024, 4096, 11264):
    SCENARIOS[f"track_vk{_n}"] = {**SCENARIOS["track"], "params": {**SCENARIOS["track"]["params"],
                                                                   "raycast_backend": "auto", "micp_samples": _n}}
    SCENARIOS[f"track_emb{_n}"] = {**SCENARIOS["track"], "params": {**SCENARIOS["track"]["params"],
                                                                    "micp_samples": _n}}
# MICP with geometrically stable sampling: 256 of the 1024 points (pool = the whole cloud, so deterministic).
SCENARIOS["tf_stable"] = {**SCENARIOS["tf"], "params": {**SCENARIOS["tf"]["params"], "micp_sampling": "stable",
                                                        "micp_samples": 256, "micp_pool": 1024}}
# Particle filter (random_device seeded, so not bitwise): the tf timeline with tracking_backend pf. pf_compare.py.
SCENARIOS["pf"] = {**SCENARIOS["tf"], "params": {**SCENARIOS["tf"]["params"], "tracking_backend": "pf"}}

def steps(inp, scenario):
    sc = SCENARIOS[scenario]
    seed = np.asarray(inp["seed_pose7"], np.float64) if "seed_pose7" in inp else IDENTITY
    pert = yaw_pose(0.3, -0.2, 0.0, np.deg2rad(4.0))
    # Kidnapped: the seed moved 6 m / -4 m and turned 40 deg (in the odom frame).
    token = {"seed": seed, "seed_perturbed": compose(seed, pert),
             "seed_kidnapped": compose(seed, yaw_pose(6.0, -4.0, 0.0, np.deg2rad(40.0)))}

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
# tf timeline with MICP on Vulkan RT (ROS vs dora parity under the GPU caster).
SCENARIOS["tf_vk"] = {**SCENARIOS["tf"], "params": {**SCENARIOS["tf"]["params"], "raycast_backend": "auto"}}
# A/B: mesh PF vs mushr PF general (pf_model), live PF size (1024 x 1024, Vulkan). Hound: wheelbase 0.552 m,
# base_link 0.42 m above the ground (dbxle_2_0.xml). mushr60: mushr_pf's ray count (~60).
# mushr_squash_ref_beams 0 pins these scenarios to the literal squash they were run with (the default is now 60).
HOUND_MUSHR = {"pf_model": "mushr", "mushr_base_height_m": 0.42,
               "mushr_squash_ref_beams": 0.0}
SCENARIOS["track_pf_mesh"] = {**SCENARIOS["track"], "params": {**SCENARIOS["track"]["params"],
                                                                "tracking_backend": "pf", **LIVE}}
SCENARIOS["track_pf_mushr"] = {**SCENARIOS["track_pf_mesh"], "params": {**SCENARIOS["track_pf_mesh"]["params"],
                                                                        **HOUND_MUSHR}}
SCENARIOS["track_pf_mushr60"] = {**SCENARIOS["track_pf_mushr"], "params": {**SCENARIOS["track_pf_mushr"]["params"],
                                                                           "beam_samples": 60}}
SCENARIOS["track_handoff_mesh"] = {**SCENARIOS["track_handoff"], "params": {**SCENARIOS["track_handoff"]["params"],
                                                                            **LIVE}}
SCENARIOS["track_handoff_mushr"] = {**SCENARIOS["track_handoff_mesh"],
                                    "params": {**SCENARIOS["track_handoff_mesh"]["params"], **HOUND_MUSHR}}


# ---- mushr PF: global init and kidnap recovery (bag 0830, prior frame; start base ~ (42.6, 94.1, 37.9)).
def _bb(r, x=42.6, y=94.1):
    return {"init_bb": {"xmin": x - r, "ymin": y - r, "zmin": 30.0, "xmax": x + r, "ymax": y + r, "zmax": 46.0}}


_MUSHR = SCENARIOS["track_pf_mushr"]["params"]
for _r in (10, 30):
    for _n in (1024, 4096, 16384):
        SCENARIOS[f"global_r{_r}_n{_n}"] = {
            "params": {**_MUSHR, "init_from_tf": False, "wait_for_aruco_hunt": False, "global_init_on_start": True,
                       "num_particles": _n, **_bb(_r)},
            "start": [], "before_cloud": {}}
_KD = {**_MUSHR, "mushr_kidnap_detect": True, "mushr_kidnap_log_conf_per_beam": -5.2, **_bb(22, 40.0, 86.0)}
# Calibration (detection off): normal seed vs kidnapped seed, to read the confidence.
SCENARIOS["kid_cal_ok"] = {**SCENARIOS["track"], "params": {**_MUSHR}}
SCENARIOS["kid_cal_bad"] = {**SCENARIOS["track"], "params": {**_MUSHR}, "start": [("seed_tf", "seed_kidnapped")]}
# Detection on: false alarms on a normal run; kidnapped from the start; re-seeded wrong at 60 s (aruco hunt path).
SCENARIOS["kid_none"] = {**SCENARIOS["track"], "params": _KD}
SCENARIOS["kid_start"] = {**SCENARIOS["track"], "params": _KD, "start": [("seed_tf", "seed_kidnapped")]}
SCENARIOS["kid_mid"] = {"params": {**_KD, "init_from_tf": False, "wait_for_aruco_hunt": True,
                                   "init_tf_parent": "aruco_map"},
                        "start": [],
                        "before_cloud": {2: [("hunting", True), ("map_odom", "seed")], 4: [("hunting", False)],
                                         598: [("trigger", None)], 600: [("hunting", True), ("map_odom", "seed_kidnapped")],
                                         602: [("hunting", False)]}}
# Weight sharpness: "b60" = mushr's ~60 rays at squash 0.2; "ref60" = 1024 beams, squash scaled to 0.2 * 60 / beams.
_SHARP = {"b60": {"beam_samples": 60}, "ref60": {"mushr_squash_ref_beams": 60.0}}
for _k, _v in _SHARP.items():
    for _r, _n in ((10, 1024), (10, 4096), (30, 4096)):
        _g = SCENARIOS[f"global_r{_r}_n{_n}"]
        SCENARIOS[f"global_r{_r}_n{_n}_{_k}"] = {**_g, "params": {**_g["params"], **_v}}
    for _s in ("kid_cal_ok", "kid_cal_bad", "kid_none", "kid_start", "kid_mid"):
        SCENARIOS[f"{_s}_{_k}"] = {**SCENARIOS[_s], "params": {**SCENARIOS[_s]["params"], **_v}}
# Global init by regional search over the +-30 m box; kidnap runs with the threshold calibrated per sharpness.
for _k in ("b60", "ref60"):
    for _n in (1024, 4096):
        _g = SCENARIOS[f"global_r30_n4096_{_k}"]
        SCENARIOS[f"global_r30_n{_n}_{_k}_reg"] = {**_g, "params": {**_g["params"], "num_particles": _n,
                                                                    "mushr_global_regional": True}}
for _s in ("kid_none", "kid_start", "kid_mid"):
    SCENARIOS[f"{_s}_ref60"]["params"]["mushr_kidnap_log_conf_per_beam"] = -5.5
# GPS-style start: the input carries init_bb6 (a +-2 m box around a fix ~1 m off); global init, unknown heading.
for _k, _v in {"lit": {}, "b60": {"beam_samples": 60}, "ref60": {"mushr_squash_ref_beams": 60.0}}.items():
    SCENARIOS[f"gps_{_k}"] = {"params": {**_MUSHR, "init_from_tf": False, "wait_for_aruco_hunt": False,
                                         "global_init_on_start": True, "num_particles": 1024, **_v},
                              "start": [], "before_cloud": {}}
# Same GPS-style starts with 256 particles per scan dumped for the video (debug_particles_n).
for _k in ("lit", "b60", "ref60"):
    SCENARIOS[f"gps_{_k}_viz"] = {**SCENARIOS[f"gps_{_k}"],
                                  "params": {**SCENARIOS[f"gps_{_k}"]["params"], "debug_particles_n": 256}}

# ---- mushr PF, per-odom-step motion model (6-DoF twist noise + fixed noise per odom message), ref60 default.
# odom_pf = seeded full-bag track; odom_gps = +-2 m GPS-box start. Noise sweep: one parameter at a time around the
# defaults (twist v/w 0.02, xy 0.03, theta 0.05, z 0.03, rp 0.01 per odom step); name = base + "__" + key + "_" + value.
_PFD = {**SCENARIOS["track_pf_mesh"]["params"], "pf_model": "mushr", "mushr_base_height_m": 0.42}  # node defaults
# Stage-1/2 base: the noise defaults those sweeps ran with (pinned; the defaults changed after stage 3).
_PFO = {**_PFD, "mushr_theta_fix_noise": 0.05, "mushr_z_fix_noise": 0.03, "mushr_rp_fix_noise": 0.01,
        "mushr_anneal_tau_s": 0.0}
SCENARIOS["odom_pf"] = {**SCENARIOS["track"], "params": _PFO}
SCENARIOS["odom_gps"] = {"params": {**_PFO, "init_from_tf": False, "wait_for_aruco_hunt": False,
                                    "global_init_on_start": True, "num_particles": 1024},
                         "start": [], "before_cloud": {}}
NOISE_SWEEP = {"xy_fix_noise": (0.0075, 0.015, 0.06, 0.12), "theta_fix_noise": (0.0125, 0.025, 0.1, 0.2),
               "z_fix_noise": (0.0075, 0.015, 0.06, 0.12), "rp_fix_noise": (0.0025, 0.005, 0.02, 0.04),
               "twist_v_noise": (0.09, 0.5), "twist_w_noise": (0.008, 0.2)}
for _b in ("odom_pf", "odom_gps"):
    for _p, _vals in NOISE_SWEEP.items():
        for _x in _vals:
            SCENARIOS[f"{_b}__{_p}_{_x:g}"] = {**SCENARIOS[_b], "params": {**SCENARIOS[_b]["params"], f"mushr_{_p}": _x}}
# Stage 2: joint grid over theta / rp / z fixed noise (xy 0.03); name odom_{pf,gps}__j_t<theta>_rp<rp>_z<z>.
for _b in ("odom_pf", "odom_gps"):
    for _t in (0.003, 0.006, 0.0125):
        for _rp in (0.0025, 0.005):
            for _z in (0.0075, 0.015):
                SCENARIOS[f"{_b}__j_t{_t:g}_rp{_rp:g}_z{_z:g}"] = {
                    **SCENARIOS[_b], "params": {**SCENARIOS[_b]["params"], "mushr_theta_fix_noise": _t,
                                                "mushr_rp_fix_noise": _rp, "mushr_z_fix_noise": _z}}
# Stage 3: annealing. Fixed noise starts at the init set (xy 0.03, theta 0.05, z 0.03, rp 0.01) after every
# (re)initialisation and decays to the tracking set with tau; a<tau> = anneal tau s, a0 = off. xy 0.03 throughout.
for _b in ("odom_pf", "odom_gps"):
    for _t in (0.003, 0.006):
        for _tau in (0, 1, 3):
            SCENARIOS[f"{_b}__k_t{_t:g}_a{_tau}"] = {
                **SCENARIOS[_b], "params": {**SCENARIOS[_b]["params"], "mushr_theta_fix_noise": _t,
                                            "mushr_rp_fix_noise": 0.0025, "mushr_z_fix_noise": 0.0075,
                                            "mushr_anneal_tau_s": float(_tau)}}

# ---- Defaults (theta 0.003, rp 0.0025, z 0.0075, xy 0.03 per odom step; anneal tau 3 s from the init set).
SCENARIOS["def_pf"] = {**SCENARIOS["track"], "params": _PFD}
SCENARIOS["def_gps"] = {"params": {**_PFD, "init_from_tf": False, "wait_for_aruco_hunt": False,
                                   "global_init_on_start": True, "num_particles": 1024},
                        "start": [], "before_cloud": {}}
SCENARIOS["def_gps_viz"] = {**SCENARIOS["def_gps"], "params": {**SCENARIOS["def_gps"]["params"], "debug_particles_n": 256}}
# Kidnap threshold calibration (detection off: read the statistic) and checks (detection on, threshold below).
DEF_KIDNAP_THR = -5.35  # def_cal_ok min -5.30 (3 runs), def_cal_bad median -5.38
SCENARIOS["def_cal_ok"] = {**SCENARIOS["track"], "params": _PFD}
SCENARIOS["def_cal_bad"] = {**SCENARIOS["track"], "params": _PFD, "start": [("seed_tf", "seed_kidnapped")]}
_DKD = {**_PFD, "mushr_kidnap_detect": True, "mushr_kidnap_log_conf_per_beam": DEF_KIDNAP_THR, **_bb(22, 40.0, 86.0)}
SCENARIOS["def_kid_none"] = {**SCENARIOS["kid_none"], "params": _DKD}
SCENARIOS["def_kid_start"] = {**SCENARIOS["kid_start"], "params": _DKD}
SCENARIOS["def_kid_mid"] = {**SCENARIOS["kid_mid"], "params": {**_DKD, "init_from_tf": False, "wait_for_aruco_hunt": True,
                                                                 "init_tf_parent": "aruco_map"}}
# Output low-pass on the published map<-odom (the PF does not see it), on the defaults: odom_{pf,gps}__lp<tau>.
for _tau in (0.5, 1, 2):
    SCENARIOS[f"odom_pf__lp{_tau:g}"] = {**SCENARIOS["def_pf"],
                                        "params": {**SCENARIOS["def_pf"]["params"], "map_odom_lowpass_tau_s": float(_tau)}}
    SCENARIOS[f"odom_gps__lp{_tau:g}"] = {**SCENARIOS["def_gps"],
                                         "params": {**SCENARIOS["def_gps"]["params"], "map_odom_lowpass_tau_s": float(_tau)}}
# Stage 4: sigma_hit (range bins of 0.05 m; default 8 = 0.4 m) on the defaults: odom_{pf,gps}__sh<px>.
for _sh in (1, 2, 4, 16):
    for _b, _d in (("odom_pf", "def_pf"), ("odom_gps", "def_gps")):
        SCENARIOS[f"{_b}__sh{_sh}"] = {**SCENARIOS[_d], "params": {**SCENARIOS[_d]["params"], "mushr_sigma_hit_px": float(_sh)}}
# Stage 5: beam count on the defaults (squash_ref_beams 60 keeps the total sharpness): odom_{pf,gps}__nb<beams>.
for _nb in (64, 128, 256, 512, 1024, 2048, 4096):  # 1024 = default, named so a prefix sweep includes it
    for _b, _d in (("odom_pf", "def_pf"), ("odom_gps", "def_gps")):
        SCENARIOS[f"{_b}__nb{_nb}"] = {**SCENARIOS[_d], "params": {**SCENARIOS[_d]["params"], "beam_samples": _nb}}
# Fused GPU sensor update (one pass, particles x beams): fz_check also runs the CPU path and prints the difference;
# fz_cpu<nb> / fz_gpu<nb> = timing at each beam count with the old CPU path vs the fused pass.
SCENARIOS["fz_check"] = {**SCENARIOS["def_pf"], "params": {**_PFD, "mushr_gpu_fused_check": True}}
for _nb in (64, 256, 1024, 2048, 4096):
    for _n, _on in (("cpu", False), ("gpu", True)):
        SCENARIOS[f"fz_{_n}{_nb}"] = {**SCENARIOS["def_pf"],
                                      "params": {**_PFD, "beam_samples": _nb, "mushr_gpu_fused": _on}}
