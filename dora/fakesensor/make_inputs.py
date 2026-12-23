#!/usr/bin/env python3
"""Fake-sensor input set for mesh_pf (ROS node vs dora node), cut from a rosbag.

usage: make_inputs.py BAG OUT.npz [--start-s 60] [--scans 150] [--points 1024] [--odom-margin-s 0.5]

Writes:
  cloud_stamp_ns int64 [K]       lidar header stamps
  cloud_pts      float32 [K,P,3] P finite points per scan, picked at evenly spaced indices (deterministic). P must equal
                                 the node's micp_samples: then MicpLBackend uses every point and never draws from its
                                 random_device-seeded RNG, so two runs (ROS or dora) give bitwise the same answer.
  odom_stamp_ns  int64 [M], odom_pose float64 [M,7] (x y z qw qx qy qz)   /ekf/odometry in the window +- margin
  lidar_xyz float64 [3], lidar_xyzw float64 [4], lidar_frame str          base_link -> lidar from the bag's /tf_static
Needs rosbags (no ROS install)."""
import argparse

import numpy as np
from rosbags.highlevel import AnyReader
from pathlib import Path


def stamp_ns(h):
    return int(h.stamp.sec) * 1_000_000_000 + int(h.stamp.nanosec)


def cloud_xyz(m):
    f = {x.name: x.offset for x in m.fields}
    n = m.width * m.height
    buf = np.frombuffer(m.data, dtype=np.uint8).reshape(n, m.point_step)
    col = lambda name: np.ascontiguousarray(buf[:, f[name]: f[name] + 4]).view("<f4")[:, 0]
    return np.stack([col("x"), col("y"), col("z")], 1).astype(np.float32)


ap = argparse.ArgumentParser()
ap.add_argument("bag"), ap.add_argument("out")
ap.add_argument("--start-s", type=float, default=60.0)
ap.add_argument("--scans", type=int, default=150)
ap.add_argument("--points", type=int, default=1024)
ap.add_argument("--odom-margin-s", type=float, default=0.5)
ap.add_argument("--lidar-topic", default="/livox/cloud"), ap.add_argument("--odom-topic", default="/ekf/odometry")
ap.add_argument("--base-frame", default="base_link")
a = ap.parse_args()

with AnyReader([Path(a.bag)]) as r:
    t0 = r.start_time + int(a.start_s * 1e9)
    ext = None
    for c, t, raw in r.messages(connections=[c for c in r.connections if c.topic == "/tf_static"]):
        for tr in r.deserialize(raw, c.msgtype).transforms:
            if tr.header.frame_id == a.base_frame and ext is None and "livox" in tr.child_frame_id:
                T, R = tr.transform.translation, tr.transform.rotation
                ext = (tr.child_frame_id, [T.x, T.y, T.z], [R.x, R.y, R.z, R.w])
    if ext is None:
        raise SystemExit("no base_link -> livox transform in /tf_static")
    stamps, pts = [], []
    for c, t, raw in r.messages(connections=[c for c in r.connections if c.topic == a.lidar_topic], start=t0):
        m = r.deserialize(raw, c.msgtype)
        p = cloud_xyz(m)
        p = p[np.isfinite(p).all(1) & (np.linalg.norm(p, axis=1) > 0.2)]
        if len(p) < a.points:
            continue
        idx = np.linspace(0, len(p) - 1, a.points).round().astype(np.int64)
        stamps.append(stamp_ns(m.header)), pts.append(p[idx])
        if len(stamps) == a.scans:
            break
    lo, hi = min(stamps) - int(a.odom_margin_s * 1e9), max(stamps) + int(a.odom_margin_s * 1e9)
    os_, op = [], []
    for c, t, raw in r.messages(connections=[c for c in r.connections if c.topic == a.odom_topic],
                                start=lo - int(2e9), stop=hi + int(2e9)):
        m = r.deserialize(raw, c.msgtype)
        s = stamp_ns(m.header)
        if lo <= s <= hi:
            p, q = m.pose.pose.position, m.pose.pose.orientation
            os_.append(s), op.append([p.x, p.y, p.z, q.w, q.x, q.y, q.z])

o = np.argsort(os_, kind="stable")
os_, op = np.array(os_, np.int64)[o], np.array(op, np.float64)[o]
keep = np.concatenate([[True], np.diff(os_) > 0])            # tf2 rejects repeated stamps the same way on both sides
np.savez(a.out, cloud_stamp_ns=np.array(stamps, np.int64), cloud_pts=np.stack(pts).astype(np.float32),
         odom_stamp_ns=os_[keep], odom_pose=op[keep], lidar_frame=ext[0],
         lidar_xyz=np.array(ext[1], np.float64), lidar_xyzw=np.array(ext[2], np.float64))
d = np.diff(stamps) * 1e-9
print(f"{a.out}: {len(stamps)} scans x {a.points} pts, scan dt {d.min():.4f}..{d.max():.4f} s, "
      f"{keep.sum()} odom ({(np.diff(os_[keep]) * 1e-9).mean() * 1e3:.1f} ms), lidar {ext[0]} {ext[1]} {ext[2]}")
