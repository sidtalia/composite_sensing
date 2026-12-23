#!/bin/bash
# ros2 param dump of mesh_pf_node vs the dora node used-param dump (HOUND_DUMP_PARAMS), per scenario. In the container.
#   INSTALL=... param_check.sh RUN_DIR   (RUN_DIR = run_compare.sh OUT_DIR)
INSTALL=${INSTALL:?INSTALL}; RUN=${1:?run dir from run_compare.sh}
source /opt/ros/jazzy/setup.bash; source $INSTALL/setup.bash
export ROS_DOMAIN_ID=77
for sc in tf pose; do
  D=$RUN/$sc
  $INSTALL/composite_sensing/lib/composite_sensing/mesh_pf_node --ros-args --params-file $D/params.yaml -p use_sim_time:=true > $D/pdump.node.log 2>&1 &
  NP=$!
  for i in $(seq 60); do ros2 node list 2>/dev/null | grep -q mesh_pf && break; sleep 1; done
  sleep 2
  ros2 param dump /mesh_pf > $D/ros.params.yaml
  kill -INT $NP; wait $NP
  python3 - $D/ros.params.yaml $D/dora.params.tsv <<'PY'
import sys, yaml
ros = yaml.safe_load(open(sys.argv[1]))
ros = next(iter(ros.values()))["ros__parameters"]
def flat(d, p=""):
    for k, v in d.items():
        if isinstance(v, dict): yield from flat(v, p + k + ".")
        else: yield p + k, v
ros = dict(flat(ros))
dora = {}
for line in open(sys.argv[2]):
    k, _, v = line.rstrip("\n").partition("\t"); dora[k] = v
def norm(v):
    if isinstance(v, bool): return "true" if v else "false"
    if isinstance(v, float): return repr(v)
    if isinstance(v, list): return "[" + ", ".join(norm(x) for x in v) + "]"
    return str(v)
def normd(s):
    try: return repr(float(s)) if any(c in s for c in ".eE") or s.lstrip("-").isdigit() and False else s
    except ValueError: return s
bad = 0
for k in sorted(dora):
    if k not in ros: print("dora-only", k, dora[k]); bad += 1; continue
    a, b = norm(ros[k]), dora[k]
    try: same = float(a) == float(b)
    except (ValueError, TypeError): same = a == b
    if not same: print("DIFF", k, "ros", a, "dora", b); bad += 1
missing = sorted(set(ros) - set(dora) - {"use_sim_time", "start_type_description_service", "qos_overrides./parameter_events.publisher.depth", "qos_overrides./parameter_events.publisher.durability", "qos_overrides./parameter_events.publisher.history", "qos_overrides./parameter_events.publisher.reliability"})
print(sys.argv[2].split("/")[-2], "params compared", len(dora), "mismatches", bad, "ros-only", missing)
PY
done
