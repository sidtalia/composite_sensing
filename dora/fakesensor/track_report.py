#!/usr/bin/env python3
"""Summary of a `track` run: map<-odom over time vs its seed (a good run keeps map<-odom near constant; drift = odom
error + matcher error), and the MICP Hessian report from <run>_status.npz.
usage: track_report.py RUN.npz INPUTS.npz [label]"""
import sys

import numpy as np
from scipy.spatial.transform import Rotation as R

D = np.load(sys.argv[1])
seed = np.load(sys.argv[2])["seed_pose7"]                       # x y z qw qx qy qz
label = sys.argv[3] if len(sys.argv) > 3 else sys.argv[1]
t = (D["stamp_ns"] - D["stamp_ns"][0]) / 1e9
h = D["has_map_odom"].astype(bool)
mo = D["map_odom"]                                                # x y z qx qy qz qw
rot = R.from_quat(np.where(h[:, None], mo[:, 3:7], [0, 0, 0, 1]))
r0 = R.from_quat([seed[4], seed[5], seed[6], seed[3]])
drot = (r0.inv() * rot).as_euler("zyx", degrees=True)            # yaw pitch roll of map_odom vs seed
dxyz = mo[:, :3] - seed[:3]
print(f"== {label}: map<-odom on {h.sum()}/{len(h)} scans")
print("  window      |dxy| med   dz med   dyaw med  |roll,pitch| max")
for a, b in [(0, 30), (30, 60), (60, 90), (90, 120), (120, 150), (150, 180)]:
    w = h & (t >= a) & (t < b)
    if w.any():
        print(f"  {a:3d}-{b:3d} s   {np.median(np.hypot(dxyz[w, 0], dxyz[w, 1])):7.3f} m  {np.median(dxyz[w, 2]):+7.3f} m"
              f"  {np.median(drot[w, 0]):+7.2f} deg  {np.abs(drot[w, 1:]).max():6.2f} deg")
try:
    S = np.load(sys.argv[1][:-4] + "_status.npz")
except FileNotFoundError:
    sys.exit(0)
e = S["h_eig"]
ok = np.isfinite(e).all(1) & (e[:, 5] > 0)
if ok.any():
    v = S["h_weak"][ok]
    tr = np.linalg.norm(v[:, :3], axis=1) ** 2                     # share of the weakest direction in translation
    wv = v[:, :3] / np.maximum(np.linalg.norm(v[:, :3], axis=1, keepdims=True), 1e-9)
    print(f"  Hessian (unit weights, rotation * L, L med {np.nanmedian(S['lever_m']):.1f} m): "
          f"lambda_min med {np.median(e[ok, 0]):.3g}  p10 {np.percentile(e[ok, 0], 10):.3g}  "
          f"lambda_max/min med {np.median(e[ok, 5] / np.maximum(e[ok, 0], 1e-9)):.3g}")
    print(f"  weakest direction: translation share med {np.median(tr):.2f};  of that |z| med "
          f"{np.median(np.abs(wv[:, 2])):.2f} (1 = vertical, 0 = horizontal)")
    print(f"  inliers med {np.nanmedian(S['inliers']):.0f}  localize med {np.nanmedian(S['localize_ms']):.2f} ms  "
          f"select med {np.nanmedian(S['select_ms']):.2f} ms")
