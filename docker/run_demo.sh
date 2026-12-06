#!/usr/bin/env bash
# Offline replication demo of cloudgripper/autograsper (ICRA 2024, CloudGripper).
#  1. pytest: upstream client / vision / order / file-manager code against the local API mock
#  2. stacking data-collection loop (coordinator + recorder + state machine) against the mock
#  3. (DEMO_DATASET=1, needs internet) validate the public sample dataset via HTTP Range reads
# Env: DEMO_EPISODES [5]  MOCK_FAIL_GRASPS [3]  DEMO_DATASET [0]  DATASET_EXTRACT [3]
set -u
cd "$(dirname "$(readlink -f "$0")")/.."
rc=0
echo "[demo] === 1/3 pytest (docker/tests) ==="
python -m pytest -q docker/tests -p no:cacheprovider || rc=1
echo "[demo] === 2/3 stacking autograsper vs CloudGripper API mock ==="
MOCK_FAIL_GRASPS="${MOCK_FAIL_GRASPS:-3}" python docker/run_stacking_demo.py --episodes "${DEMO_EPISODES:-5}" 2>&1 \
  | grep -v -E 'Robot coordinates \(new calc\)|^/app$|INFO werkzeug'
[ "${PIPESTATUS[0]}" = 0 ] || rc=1
if [ "${DEMO_DATASET:-0}" = 1 ]; then
  echo "[demo] === 3/3 public sample dataset ==="
  python docker/dataset_summary.py --extract "${DATASET_EXTRACT:-3}" || rc=1
else
  echo "[demo] === 3/3 dataset check skipped (set DEMO_DATASET=1) ==="
fi
echo "[demo] RESULT: $([ $rc = 0 ] && echo PASS || echo FAIL)"
exit $rc
