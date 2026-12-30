#!/usr/bin/env python3
"""Fake sensor for the dora mesh_pf node: plays a timeline.py scenario, lockstep, and records the answers.

dora node; env FAKE_INPUTS (npz), FAKE_SCENARIO, FAKE_OUT (npz). Needs perception_models.dora_io on PYTHONPATH.
Outputs odom, lidar, map_odom_tf, hunting, map_odom_pose, trigger; inputs status, mesh_pose, map_odom (from mesh_pf).
Per cloud: send it, then read events until the node's status for that stamp (mesh_pose / map_odom come before it)."""
import os
import sys
import time
from pathlib import Path

import numpy as np
from dora import Node

sys.path.insert(0, str(Path(__file__).resolve().parent))
import timeline as tl  # noqa: E402
from perception_models.dora_io import decode, encode  # noqa: E402

inp = dict(np.load(os.environ["FAKE_INPUTS"]))
scenario, out = os.environ["FAKE_SCENARIO"], os.environ["FAKE_OUT"]
node = Node()
time.sleep(float(os.environ.get("FAKE_START_DELAY_S", "3")))   # mesh_pf loads the mesh in its constructor


def send(oid, typ, body):
    node.send_output(oid, encode(typ, body))


results = {}
status = {}                                   # stamp -> PF status (beams, conf, timings), saved next to FAKE_OUT
parts = {}                                    # stamp -> PF particles (debug_particles_n > 0)
first_cloud_done = False
for step in tl.steps(inp, scenario):
    kind, arg = step
    s = tl.stamp_of(inp, step)
    if kind == "odom":
        send("odom", "odometry", {"stamp": s * 1e-9, "stamp_ns": s, "pose": inp["odom_pose"][arg].astype(np.float64)})
    elif kind == "seed_tf":
        send("map_odom_tf", "transform", {"stamp_ns": 0, "static": True, "pose": np.asarray(arg, np.float64)})
        time.sleep(0.05)
    elif kind == "hunting":
        time.sleep(0.05)
        send("hunting", "bool", {"data": bool(arg)})
        time.sleep(0.05)
    elif kind == "map_odom":
        send("map_odom_pose", "pose", {"pose": np.asarray(arg, np.float64)})
        time.sleep(0.05)
    elif kind == "trigger":
        send("trigger", "empty", {"data": True})
        time.sleep(0.05)
    elif kind == "cloud":
        time.sleep(0.01)
        send("lidar", "lidar_scan", {"stamp": s * 1e-9, "stamp_ns": s, "frame_id": str(inp["lidar_frame"]),
                                     "points": np.ascontiguousarray(inp["cloud_pts"][arg], np.float32)})
        r = {}
        t0 = time.time()
        # the first scan also waits for the node's start-up (a 12 M-triangle mesh takes ~12 s to build on the Orin)
        tmo = 10.0 if first_cloud_done else float(os.environ.get("FAKE_STARTUP_TIMEOUT_S", "120"))
        first_cloud_done = True
        while True:
            ev = node.next(timeout=tmo)
            if ev is None or time.time() - t0 > tmo:
                raise SystemExit(f"[fake_dora] no status for scan {arg}")
            if ev["type"] != "INPUT":
                continue
            typ, b = decode(ev["value"])
            if ev["id"] == "mesh_pose" and int(b["stamp_ns"]) == s:
                p = np.asarray(b["pose"], np.float64)                        # x y z qw qx qy qz
                r["pose"] = np.array([p[0], p[1], p[2], p[4], p[5], p[6], p[3]])
                r["cov"] = np.asarray(b["covariance"], np.float64)
            elif ev["id"] == "map_odom" and int(b["stamp_ns"]) == s:
                p = np.asarray(b["pose"], np.float64)
                r["map_odom"] = np.array([p[0], p[1], p[2], p[4], p[5], p[6], p[3]])
            elif ev["id"] == "particles":   # no ordering across outputs: may come after that scan's status
                parts[int(b["stamp_ns"])] = np.asarray(b["xyzyaw"], np.float32).reshape(-1, 4)
            elif ev["id"] == "status" and int(b["stamp_ns"]) == s:
                st = {k: np.asarray(b[k], np.float64) for k in ("inliers", "conf", "reloc", "found", "n_eff",
                                                                 "localize_ms", "motion_ms", "sensor_ms", "resample_ms") if k in b}
                status[s] = st
                break
            else:
                print(f"[fake_dora] scan {arg}: unmatched {ev['id']} stamp {int(b['stamp_ns'])} (cloud {s})", flush=True)
        results[s] = r
        if arg % 25 == 0:
            print(f"[fake_dora] scan {arg}: pose {'yes' if 'pose' in r else 'no'}", flush=True)

tl.record(out, inp["cloud_stamp_ns"], results)
if parts:   # debug_particles_n > 0: [scans, n, 4] x y z yaw, NaN where none
    n = max(len(v) for v in parts.values())
    arr = np.full((len(inp["cloud_stamp_ns"]), n, 4), np.nan, np.float32)
    for i, st in enumerate(inp["cloud_stamp_ns"]):
        if int(st) in parts:
            arr[i, :len(parts[int(st)])] = parts[int(st)]
    np.savez(out[:-4] + "_particles.npz", stamp_ns=inp["cloud_stamp_ns"], xyzyaw=arr)
if status:
    keys = sorted({k for v in status.values() for k in v})
    K = len(inp["cloud_stamp_ns"])
    arrs = {}
    for k in keys:
        shp = next(np.shape(v[k]) for v in status.values() if k in v)
        a = np.full((K,) + shp, np.nan)
        for i, st in enumerate(inp["cloud_stamp_ns"]):
            if int(st) in status and k in status[int(st)]:
                a[i] = status[int(st)][k]
        arrs[k] = a
    np.savez(out[:-4] + "_status.npz", stamp_ns=inp["cloud_stamp_ns"], **arrs)
print(f"[fake_dora] {out}: poses {sum(1 for r in results.values() if 'pose' in r)} / {len(results)}", flush=True)
send("done", "empty", {"data": True})   # mesh_pf exits (its dora/timer input would otherwise keep the dataflow up)
