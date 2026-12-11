#!/bin/bash
# Smoke demo: decode a small subset of the mounted CloudGripper-Push-1K Cube/Single data (/data),
# train VOT-MaxViT for 2 epochs on GPU and report the test Prediction Error.
# Override with env: DATA (default /data/Cube/Single), WORK (/work/smoke), NTRAIN (200), NTEST (50), EPOCHS (2)
set -e
DATA=${DATA:-/data/Cube/Single}; WORK=${WORK:-/work/smoke}
if [ ! -d "$DATA" ]; then echo "[demo] no data at $DATA (run docker/fetch_cube_single.sh first)"; echo "[demo] RESULT: FAIL"; exit 1; fi
python /opt/osrr/train_vot.py --data "$DATA" --work "$WORK" --max_train ${NTRAIN:-200} --max_test ${NTEST:-50} \
  --epochs ${EPOCHS:-2} --batch_size 4 --pass_rule finite
