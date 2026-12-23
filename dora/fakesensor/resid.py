#!/usr/bin/env python3
"""Scan-to-mesh agreement of a run: rays from the run's map<-odom * odom<-base * base<-lidar through every 10th
scan's points; score = mean of min(|t_cast - r|, 1 m) (misses = 1 m).
  resid.py rays INPUTS RUN.npz OUT_rays.bin          (writes rays + OUT_rays.bin.r ranges + .idx scan times)
  resid.py score OUT_rays.bin                         (after the Jetson cast wrote OUT_rays.bin.t)"""
import sys
import numpy as np
from scipy.spatial.transform import Rotation as R
if sys.argv[1] == "rays":
    d, D, out = np.load(sys.argv[2]), np.load(sys.argv[3]), sys.argv[4]
    rl, tl = R.from_quat(d["lidar_xyzw"]), d["lidar_xyz"]
    h = D["has_map_odom"].astype(bool); mo = D["map_odom"]
    t0 = d["cloud_stamp_ns"][0]
    rays, rng, ts = [], [], []
    for j in range(0, len(d["cloud_stamp_ns"]), 10):
        k = np.searchsorted(D["stamp_ns"], d["cloud_stamp_ns"][j])
        if k >= len(h) or D["stamp_ns"][k] != d["cloud_stamp_ns"][j] or not h[k]:
            continue
        rm, tm = R.from_quat(mo[k, 3:7]), mo[k, :3]
        i = min(np.searchsorted(d["odom_stamp_ns"], d["cloud_stamp_ns"][j]), len(d["odom_stamp_ns"]) - 1)
        op = d["odom_pose"][i]; ro, to = R.from_quat([op[4], op[5], op[6], op[3]]), op[:3]
        r = rm * ro * rl; o = rm.apply(ro.apply(tl) + to) + tm
        p = d["cloud_pts"][j].astype(np.float64); n = np.linalg.norm(p, axis=1)
        ray = np.zeros((len(p), 8), np.float32); ray[:, :3] = o; ray[:, 4:7] = r.apply(p / n[:, None]); ray[:, 7] = 100
        rays.append(ray); rng.append(n.astype(np.float32)); ts.append(np.full(len(p), (d["cloud_stamp_ns"][j] - t0) / 1e9))
    np.concatenate(rays).tofile(out); np.concatenate(rng).tofile(out + ".r"); np.concatenate(ts).astype(np.float32).tofile(out + ".s")
else:
    b = sys.argv[2]; t = np.fromfile(b + ".t", np.float32); r = np.fromfile(b + ".r", np.float32); s = np.fromfile(b + ".s", np.float32)
    e = np.where(t < 0, 1.0, np.minimum(np.abs(t - r), 1.0))
    w = [e[(s >= a) & (s < c)].mean() for a, c in [(0, 60), (60, 120), (120, 1e9)]]
    print(f"{b.split('/')[-1][:-4]:24s} resid all {e.mean():.3f}  0-60 {w[0]:.3f}  60-120 {w[1]:.3f}  120+ {w[2]:.3f}  <10cm {np.mean(e < 0.1):.2f}")
