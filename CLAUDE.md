# CLAUDE.md

## What this is

`autograsper` is the CloudGripper data-collection toolkit (KTH): Python scripts that drive a remote
CloudGripper cell through its HTTP API (needs `CLOUDGRIPPER_TOKEN`), run scripted episodes
(stacking/destacking, pushing), and record camera images and robot state. It is the code URL listed
for the IROS 2024 paper "How Physics and Background Attributes Impact Video Transformers in Robotic
Manipulation: A Case Study on Planar Pushing" (arXiv 2310.02044), but the paper's results come from
training video transformers (VOT) on the CloudGripper-Push-1K dataset. That training code lives in the
companion repo https://github.com/cloudgripper/cloudgripper-push-1k (commit c698c28), and the
dataset is served publicly at https://cloudgripper.eecs.kth.se:8443/dataset/cloudgripper-push-1k/.

## Layout

- `autograsper/`: `main.py` (entry), `grasper.py` (`AutograsperBase` state machine), `coordinator.py`
  (`DataCollectionCoordinator`, Flask feed), `recording.py`, `custom_graspers/`, `library/` (object
  tracking, calibration, camera-to-robot mapping), `my_config.yaml`.
- `client/cloudgripper_client.py`: thin client for the CloudGripper REST API (token required).
- `tools/`: dataset conversion (mp4 to hdf5, trajectories to pkl), SLURM helpers.

## Run (robot side, not replicated)

`pip install -r requirements.txt`, put `CLOUDGRIPPER_TOKEN` in `.env`, `python autograsper/main.py`.
Without a CloudGripper account nothing can run against a robot.

## Docker (OSRR replication)

The replication trains the paper's VOT model instead (GPU):

- `Dockerfile`: `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` + the few packages VOT imports
  (beartype, einops, classifier-free-guidance-pytorch, opencv), clones cloudgripper-push-1k at c698c28
  into `/opt/push1k`.
- `docker/fetch_cube_single.sh <data> [n_train] [n_test]`: downloads a random subset of the Cube/Single
  sub-dataset (host side, curl).
- `docker/train_vot.py`: single-GPU resumable version of upstream `train.py` (same model hyper-parameters,
  preprocessing, MSE loss, Prediction Error metric); caches decoded clips in a uint8 memmap in `--work`,
  checkpoints `last.ckpt` every epoch, prints trivial-predictor baselines and `[demo] RESULT: PASS|FAIL`.
- `docker/run_demo.sh` (default CMD): 2-epoch smoke run on 200/50 clips.

```
docker build -t osrr/cloudgripper__autograsper:demo .
docker/fetch_cube_single.sh <data> 4000 600
docker run --rm --gpus all --shm-size 8g -v <data>:/data -v <work>:/work osrr/cloudgripper__autograsper:demo
docker run --rm --gpus all --shm-size 8g -v <data>:/data -v <work>:/work osrr/cloudgripper__autograsper:demo \
  python /opt/osrr/train_vot.py --data /data/Cube/Single --work /work/full \
  --train_list /data/lists/train.txt --test_list /data/lists/test.txt --epochs 12
```
