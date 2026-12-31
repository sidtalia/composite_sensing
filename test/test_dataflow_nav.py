"""The wiring of the planner and the operator's commands in dora/dataflow.py. A wrong edge fails silently: dora sends to
nobody."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "dora"))
from dataflow import build  # noqa: E402

nodes = {"lidar": {"kind": "lidar"}, "fcu": {"kind": "fcu"}, "pf": {"kind": "mesh_pf"}, "map": {"kind": "mapping", "path": "m"},
         "nav": {"kind": "nav", "path": "/nav", "params": {"control_rate_hz": 50.0, "x": 1}},
         "op": {"kind": "commands", "path": "c"}}


def flow(nodes):
    with tempfile.TemporaryDirectory() as d:
        out = {n["id"]: n for n in build({"nodes": nodes}, Path(d), Path("/lib"))["nodes"]}
        assert json.loads(Path(out["nav_planner"]["env"]["HOUND_NAV_CONFIG"]).read_text())["x"] == 1
    for n in out.values():
        for v in n["inputs"].values():
            node, output = (v if isinstance(v, str) else v["source"]).split("/", 1)
            assert node == "dora" or output in out[node]["outputs"], v
    return out


def source(node, name):
    return node["inputs"][name]["source"]


got = flow(nodes)
assert source(got["fcu"], "drive_command") == "nav_controller/drive_command"
assert got["fcu"]["inputs"]["drive_command"]["queue_size"] == 1  # an old command must not wait behind a new one
assert source(got["fcu"], "ekf_reset") == "op/ekf_reset" and source(got["map"], "map_clear") == "op/map_clear"
assert source(got["nav_mission"], "map_odom") == "pf/map_odom" and source(got["nav_mission"], "goal") == "op/goal"
assert source(got["nav_manager"], "goal") == "nav_mission/goal"
assert source(got["nav_manager"], "local_map") == "map/local_map"
assert source(got["nav_manager"], "control_state") == "fcu/control_state"
assert got["nav_manager"]["inputs"]["tick"] == "dora/timer/millis/20"
assert source(got["ros_bridge"], "nav_path") == "nav_manager/path"
assert {k for k in got["op"]["inputs"] if k.startswith("health_")} == {f"health_{n}" for n in (
    "lidar", "fcu", "pf", "map", "nav_mission", "nav_manager", "nav_planner", "nav_controller")}
got = flow({i: n for i, n in nodes.items() if i not in ("op", "pf")})
assert "goal" not in got["nav_mission"]["inputs"] and "map_odom" not in got["nav_mission"]["inputs"]
assert "ekf_reset" not in got["fcu"]["inputs"]
for missing in ("fcu", "map"):
    try:
        flow({i: n for i, n in nodes.items() if i not in (missing, "pf")})
        raise SystemExit(f"nav without {missing} was accepted")
    except ValueError:
        pass
print("ok")
