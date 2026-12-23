#!/usr/bin/env python3
"""Statistical comparison of particle-filter recordings: N ROS runs vs M dora runs of the same fake-sensor scenario.
usage: pf_compare.py ros_1.npz ... -- dora_1.npz ...
Per scan and per DoF (x, y, z, yaw) the two ensemble means are compared with a Welch z score (dora mean inside the ROS
confidence interval), and the run-to-run spread of both ensembles is compared. Exit 0 when
  - pose presence is the same on every run (excluding scans where the ROS runs disagree among themselves),
  - at most 1% of (scan, DoF) pairs have |z| > 3.5,
  - the spread ratio (dora RMS deviation / ROS RMS deviation from their own means) is within [0.67, 1.5]."""
import sys

import numpy as np

args = sys.argv[1:]
cut = args.index("--")
R = [np.load(p) for p in args[:cut]]
D = [np.load(p) for p in args[cut + 1:]]


def dof(run):
    p = run["pose"]                              # x y z qx qy qz qw
    qx, qy, qz, qw = p[:, 3], p[:, 4], p[:, 5], p[:, 6]
    yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    return np.stack([p[:, 0], p[:, 1], p[:, 2], yaw], 1), run["has_pose"].astype(bool)


xr, hr = zip(*(dof(r) for r in R))
xd, hd = zip(*(dof(d) for d in D))
xr, hr, xd, hd = np.stack(xr), np.stack(hr), np.stack(xd), np.stack(hd)      # [runs, K, 4], [runs, K]
ros_agree = hr.all(0) | ~hr.any(0)
pres_bad = ros_agree & ((hd.all(0) & ~hr.all(0)) | (~hd.all(0) & hr.all(0)) | (hd.any(0) != hd.all(0)))
both = hr.all(0) & hd.all(0)
print(f"runs ROS {len(R)} dora {len(D)}  scans {hr.shape[1]}  with pose on every run {int(both.sum())}  "
      f"presence mismatches {int(pres_bad.sum())} (ROS self-disagreement on {int((~ros_agree).sum())})")
a, b = xr[:, both], xd[:, both]
a[..., 3] = np.unwrap(a[..., 3], axis=0)
b[..., 3] = a[..., 3].mean(0) + np.angle(np.exp(1j * (b[..., 3] - a[..., 3].mean(0))))
ma, mb = a.mean(0), b.mean(0)
va, vb = a.var(0, ddof=1), b.var(0, ddof=1)
z = (mb - ma) / np.sqrt(va / len(R) + vb / len(D) + 1e-300)
frac = float((np.abs(z) > 3.5).mean())
names = ["x", "y", "z", "yaw"]
for i, n in enumerate(names):
    s = 1e3 if n != "yaw" else np.rad2deg(1) * 1e3
    u = "mm" if n != "yaw" else "mdeg"
    print(f"{n:3s}  ROS spread {s * np.sqrt(va[:, i].mean()):8.3f} {u}  dora spread {s * np.sqrt(vb[:, i].mean()):8.3f} {u}  "
          f"|mean diff| med {s * np.median(np.abs(mb - ma)[:, i]):8.3f} max {s * np.abs(mb - ma)[:, i].max():8.3f} {u}  "
          f"|z|>3.5 on {int((np.abs(z[:, i]) > 3.5).sum())}/{len(z)}")
ratio = float(np.sqrt(vb.mean() / va.mean()))
print(f"spread ratio dora/ROS {ratio:.3f}   |z|>3.5 fraction {frac:.4f}")
ok = pres_bad.sum() == 0 and frac <= 0.01 and 0.67 <= ratio <= 1.5
print("STATISTICALLY_EQUAL" if ok else "DIFFERENT")
sys.exit(0 if ok else 1)
