#!/usr/bin/env bash
# ROS mesh_pf_node vs dora mesh_pf on the fake sensor, bitwise. Run inside the container (ROS sourced by this script).
#   run_compare.sh INPUTS.npz MAP.obj OUT_DIR [SCENARIOS="tf pose"] [RUNS="ros_a dora ros_b"]
# Each run writes OUT_DIR/<scenario>/<run>.npz (+ .log); compare.py then checks ros_a vs dora and ros_a vs ros_b.
# pf scenarios: RUNS="ros_1 .. ros_N dora_1 .. dora_N"; pf_compare.py compares the two ensembles.
# Env: INSTALL (colcon install dir with mesh_pf_node + mesh_pf_dora), PYTHONPATH_DORA_IO (perception_models checkout),
#      PF_EXTRA_FILE (optional JSON {param: value}: overrides on top of the scenario params).
set -euo pipefail
INPUTS=$(realpath "${1:?inputs}"); MAP=${2:?map}; OUT=${3:?out}; SCENARIOS=${SCENARIOS:-tf pose}; RUNS=${RUNS:-ros_a dora ros_b}
S=$(cd "$(dirname "$0")" && pwd)
: "${INSTALL:?INSTALL}" "${PYTHONPATH_DORA_IO:?PYTHONPATH_DORA_IO}"
set +u; source /opt/ros/jazzy/setup.bash; source "$INSTALL/setup.bash"; set -u
BIN=$INSTALL/composite_sensing/lib/composite_sensing
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
for sc in $SCENARIOS; do
  D=$OUT/$sc; mkdir -p "$D"
  python3 -c "import sys, yaml, numpy as np; sys.path.insert(0, '$S'); import timeline as tl; \
inp = dict(np.load('$INPUTS')); import json, os; ex = os.environ.get('PF_EXTRA_FILE'); \
yaml.safe_dump(tl.params(inp, '$sc', '$MAP', json.load(open(ex)) if ex else None), open('$D/params.yaml', 'w'), sort_keys=False)"
  for run in $RUNS; do
    if [[ $run == ros* ]]; then
      export ROS_DOMAIN_ID=$((40 + RANDOM % 50))
      "$BIN/mesh_pf_node" --ros-args --params-file "$D/params.yaml" -p use_sim_time:=true > "$D/$run.node.log" 2>&1 &
      NP=$!
      python3 "$S/fake_sensor_ros.py" "$INPUTS" "$sc" "$D/$run.npz" > "$D/$run.log" 2>&1 || echo "fake_ros exit $?"
      kill -INT $NP; wait $NP || true
    else
      sed -e "s#__FAKE__#$S/fake_sensor_dora.py#" -e "s#__NODE__#$BIN/mesh_pf_dora#" "$S/fake_dataflow.yml" > "$D/dataflow.yml"
      ( cd "$D" && FAKE_INPUTS=$INPUTS FAKE_SCENARIO=$sc FAKE_OUT=$D/$run.npz MESH_PF_CONFIG=$D/params.yaml \
        HOUND_DUMP_PARAMS=$D/$run.params.tsv PYTHONPATH=$PYTHONPATH_DORA_IO timeout ${DORA_TIMEOUT:-600} dora run "$D/dataflow.yml" > "$D/$run.log" 2>&1 ) || echo "dora exit $?"
    fi
    tail -1 "$D/$run.log"
  done
  if [[ $sc == pf* ]]; then
    echo "=== $sc: ROS runs vs dora runs (statistical)"; python3 "$S/pf_compare.py" "$D"/ros*.npz -- "$D"/dora*.npz || true
  else
    echo "=== $sc: ros_a vs dora"; python3 "$S/compare.py" "$D/ros_a.npz" "$D/dora.npz" || true
    echo "=== $sc: ros_a vs ros_b"; python3 "$S/compare.py" "$D/ros_a.npz" "$D/ros_b.npz" || true
  fi
done
