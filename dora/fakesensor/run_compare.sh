#!/usr/bin/env bash
# dora mesh_pf on the fake sensor. Run inside the container (ROS sourced by this script: the node links tf2).
#   run_compare.sh INPUTS.npz MAP.obj OUT_DIR [SCENARIOS="def_pf"] [RUNS="dora"]
# Each run writes OUT_DIR/<scenario>/<run>.npz (+ .log).
# Env: INSTALL (colcon install dir with mesh_pf_dora), PYTHONPATH_DORA_IO (perception_models checkout),
#      PF_EXTRA_FILE (optional JSON {param: value}: overrides on top of the scenario params).
set -euo pipefail
INPUTS=$(realpath "${1:?inputs}"); MAP=${2:?map}; OUT=${3:?out}; SCENARIOS=${SCENARIOS:-def_pf}; RUNS=${RUNS:-dora}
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
    sed -e "s#__FAKE__#$S/fake_sensor_dora.py#" -e "s#__NODE__#$BIN/mesh_pf_dora#" "$S/fake_dataflow.yml" > "$D/dataflow.yml"
    ( cd "$D" && FAKE_INPUTS=$INPUTS FAKE_SCENARIO=$sc FAKE_OUT=$D/$run.npz MESH_PF_CONFIG=$D/params.yaml \
      HOUND_DUMP_PARAMS=$D/$run.params.tsv PYTHONPATH=$PYTHONPATH_DORA_IO timeout ${DORA_TIMEOUT:-600} dora run "$D/dataflow.yml" > "$D/$run.log" 2>&1 ) || echo "dora exit $?"
    tail -1 "$D/$run.log"
  done
done
