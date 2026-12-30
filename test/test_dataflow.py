"""The wiring that dora/dataflow.py makes. A wrong edge fails silently: dora sends to nobody."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dora"))
from dataflow import build  # noqa: E402


def cam(name, vslam=False):
    return {"kind": "camera", "params": {"camera_name": name, "enable_vslam": vslam}}


def inputs(nodes, **more):
    with tempfile.TemporaryDirectory() as d:
        flow = {n["id"]: n for n in build({"nodes": nodes, **more}, Path(d), Path("/lib"))["nodes"]}
        seg = json.loads(Path(flow["yoloe"]["env"]["HOUND_SEG_CONFIG"]).read_text())
    for n in flow.values():  # every edge must start at an output that exists
        for v in n["inputs"].values():
            source = v if isinstance(v, str) else v["source"]
            node, out = source.split("/", 1)
            assert node == "dora" or out in flow[node]["outputs"], source
    return {i: {k: v if isinstance(v, str) else v["source"] for k, v in n["inputs"].items()} for i, n in flow.items()}, seg


ai = {"yoloe": {"kind": "yoloe", "path": "y"}, "map": {"kind": "mapping", "path": "m"}}
cams = {"f": cam("camera_front", True), "l": cam("camera_left")}

got, seg = inputs({**cams, "lidar": {"kind": "lidar"}, "fcu": {"kind": "fcu"}, **ai})
assert got["map"] == {"static_tf": "static_tf/static_tf", "odometry": "fcu/odometry", "lidar": "lidar/lidar",
                      "depth_camera_front": "f/depth", "depth_camera_left": "l/depth", "mask_bits": "yoloe/mask_bits"}
assert got["yoloe"] == {"image_camera_front": "f/color", "image_camera_left": "l/color"}
assert seg["camera_inputs"] == ["image_camera_front", "image_camera_left"]
assert {"f_static_tf", "l_static_tf", "lidar_static_tf"} < set(got["static_tf"])

got, _ = inputs({**cams, "lidar": {"kind": "lidar"}, "fcu": {"kind": "fcu"}, "pf": {"kind": "mesh_pf"}, **ai})
assert got["map"]["map_odom"] == "pf/map_odom"
got, _ = inputs({**cams, "lidar": {"kind": "lidar"}, **ai})
assert got["map"]["odometry"] == "lidar/odometry"
got, _ = inputs({**cams, "nn": {"kind": "nn_depth", "params": {"camera_names": ["camera_front", "camera_left"]}}, **ai})
assert got["map"]["odometry"] == "f/odometry" and got["map"]["depth_camera_left"] == "nn/depth_camera_left"
try:
    inputs({"l": cam("camera_left"), **ai})
    raise SystemExit("mapping without a pose was accepted")
except ValueError:
    pass
print("ok")
