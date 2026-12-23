#!/usr/bin/env python3
"""Bitwise comparison of two fake-sensor recordings (fake_sensor_ros.py / fake_sensor_dora.py output).
usage: compare.py A.npz B.npz      exit 0 when every field is bitwise equal on every scan, 1 otherwise"""
import sys

import numpy as np

A, B = (np.load(p) for p in sys.argv[1:3])
ok = bool((A["stamp_ns"] == B["stamp_ns"]).all())
print(f"scans {len(A['stamp_ns'])}  stamps equal {ok}")
for flag, field in (("has_pose", "pose"), ("has_pose", "cov"), ("has_map_odom", "map_odom")):
    fa, fb = A[flag], B[flag]
    same_flag = (fa == fb)
    both = fa & fb
    bits = (A[field][both].view(np.uint64) == B[field][both].view(np.uint64)).all(1)
    nd = int((~bits).sum())
    err = np.abs(A[field][both] - B[field][both]).max() if both.any() else 0.0
    print(f"{field:9s} present A {int(fa.sum())} B {int(fb.sum())}  presence differs on {int((~same_flag).sum())} scans  "
          f"bitwise equal {int(bits.sum())}/{int(both.sum())}  max |diff| {err:.3g}")
    if nd:
        print(f"          first differing scans: {np.flatnonzero(both)[~bits][:10].tolist()}")
    ok &= bool(same_flag.all()) and nd == 0
print("BITWISE_EQUAL" if ok else "DIFFERENT")
sys.exit(0 if ok else 1)
