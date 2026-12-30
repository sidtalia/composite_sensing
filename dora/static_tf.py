#!/usr/bin/env python3
"""dora node: one output static_tf with every static transform, for readers with a single static_tf input (hound_mapping).
Inputs: the static_tf outputs of the sensor nodes. MOUNTS (JSON): {child frame: {"parent", "xyz" (m), "rpy" (deg)}}, the camera
mounts, which in ROS are static_transform_publisher nodes. Sent when a transform is new or changed, and once a second for a
reader that dora restarted."""
import json
import os

import numpy as np
from dora import Node
from scipy.spatial.transform import Rotation

from perception_models.dora_io import decode, encode


def mount(child, m):
    x, y, z, w = Rotation.from_euler("xyz", m["rpy"], degrees=True).as_quat()  # Rz(yaw) Ry(pitch) Rx(roll), as in ROS
    return {"parent": m["parent"], "child": child, "stamp_ns": 0, "pose": np.array([*m["xyz"], w, x, y, z], np.float64)}


def update(known, transforms):
    """True when a transform is new or changed."""
    new = {t["child"]: {"parent": t["parent"], "child": t["child"], "stamp_ns": 0, "pose": np.array(t["pose"], np.float64)}
           for t in transforms}
    changed = any(c not in known or known[c]["parent"] != t["parent"] or not np.array_equal(known[c]["pose"], t["pose"])
                  for c, t in new.items())
    known.update(new)
    return changed


if __name__ == "__main__":
    node, known, ticks = Node(), {}, 0  # tick: 10 Hz
    changed = update(known, [mount(c, m) for c, m in json.loads(os.environ.get("MOUNTS", "{}")).items()])
    for ev in node:
        if ev["type"] == "STOP":
            break
        if ev["type"] != "INPUT":
            continue
        if ev["id"] == "tick":
            ticks += 1
        else:
            changed |= update(known, decode(ev["value"])[1]["transforms"])
        if known and (changed or ticks >= 10):
            node.send_output("static_tf", encode("static_tf", {"transforms": list(known.values())}))
            changed, ticks = False, 0
