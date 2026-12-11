---
venue: IROS
year: 2024
repo: cloudgripper__autograsper
url: https://github.com/cloudgripper/autograsper
commit: 630d2a1
paper: "How Physics and Background Attributes Impact Video Transformers in Robotic Manipulation: A Case Study on Planar Pushing"
languages: Python
ros: none
upstream_docker: "none (only a .devcontainer)"
replication_files: CLAUDE.md, Dockerfile, docker/train_vot.py, docker/run_demo.sh, docker/fetch_cube_single.sh
base_image: pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
gpu_required: "yes"
data: "downloaded CloudGripper-Push-1K Cube/Single subset (3000 train + 600 test clips, ~9.6 GB; public HTTP index)"
demo: VOT-MaxViT (companion repo cloudgripper-push-1k @ c698c28) trained from scratch on Cube/Single, test Prediction Error (PE) vs the paper's Table II
run_command: "docker build -t osrr/cloudgripper__autograsper:demo . && docker/fetch_cube_single.sh <data> 3000 600 && docker run --rm --gpus all --shm-size 8g -v <data>:/data -v <work>:/work osrr/cloudgripper__autograsper:demo python /opt/osrr/train_vot.py --data /data/Cube/Single --work /work/run --train_list /data/lists/train.txt --test_list /data/lists/test.txt --epochs 28 --eval_every 2"
result: partial
result_detail: "VOT-MaxViT (51.5 M params, paper 52 M) trained 20 epochs (2.9 h, batch 4 bf16) on 3000 Cube/Single clips of CloudGripper-Push-1K: test PE 38.2 on 600 test clips vs paper 15 (100 epochs, ~20k clips, 8 A100); trivial baselines 464 mean-map, 729 all-zeros; still falling at the cap"
fixes: training code is in companion repo cloudgripper-push-1k, not in autograsper; requirements pinned torch 2.0.1+cu117 and pulled latest torch via classifier-free-guidance-pytorch (constrained to base image torch 2.5.1); single-GPU resumable trainer replaces torchrun/DDP + wandb; decoded clips cached in a uint8 memmap instead of RAM (20k clips would need ~75 GB RAM)
image_size: 7.0 GB
build_minutes: 4
work_minutes: 75
date: "2026-12-11"
---

## Summary

The earlier run (2026-12-06) logged this repo as `skipped_nn` because the paper's claims need video-transformer
training; this machine allows training, so it was redone.

The listed repository (`autograsper`) is only the CloudGripper data-collection toolkit (needs a CloudGripper
token; not used). The paper's code is public in the companion repo
[cloudgripper/cloudgripper-push-1k](https://github.com/cloudgripper/cloudgripper-push-1k) (commit c698c28: VOT
models + `train.py`), and the full 1.4 TB CloudGripper-Push-1K dataset is served without login at
`https://cloudgripper.eecs.kth.se:8443/dataset/cloudgripper-push-1k/` (although cloudgripper.org still says to
email for access). The Docker image clones the companion repo and trains VOT-MaxViT on a reduced subset of the
Cube/Single sub-dataset, reporting the paper's Prediction Error (PE = MSE between the 16x12 predicted map and the
ground-truth trajectory map, both scaled by 255, as in `train.py`). Paper Table II: VOT-MaxViT Cube Single PE 15
(MaxViT-2 20, Swin-T 23).

Reduced schedule: 3000 of the ~21,860 training clips and 600 of the 1,889 test clips (random, seed 0), batch 4,
Adam lr 1e-4 (paper settings for MaxViT), bf16 autocast, one RTX 3080 Laptop (16 GB, ~15.9 GB used at batch 4),
~8 min/epoch, capped at 2.9 h (~20 epochs) instead of 100 epochs on ~20k clips on 8 A100 (12 h).

## Repository

autograsper HEAD 630d2a1: autograsper/ (grasper state machine, coordinator, recording), client/ (CloudGripper REST
client), tools/ (dataset conversion), requirements.txt, uv.lock. No training code, no Dockerfile (a .devcontainer only).
Companion repo cloudgripper-push-1k c698c28: `VOT/` (MaxViT, MaxViT-2, Swin-T spatial encoders + causal temporal
transformer with TokenLearner), `data_loader.py`, `train.py` (torchrun DDP, wandb), `example.sh`.

## Steps

1. Read the previous log, the README and the paper (arXiv 2310.02044 v4): the paper says code and data are at
   cloudgripper.org. The GitHub org lists `cloudgripper-push-1k` ("Code and dataset for ... IROS 2024"), whose
   README links the full dataset over plain HTTP (nginx autoindex: Ball, Ball_green, Cube, Foam, Ico; each
   Single/Double/Triple/Quadruple_dynamic/...; `<date>/robot5/{Video,Position,Test/{Video,Position}}`).
   Cube/Single = 3 sessions, 21,860 train + 1,889 test clips, ~2.7 MB each (1280x720, 50 frames at 5 fps).
2. Download: the server gives ~3-4 MB/s in total regardless of parallelism, so the full Cube/Single (~60 GB)
   would take ~5 h. Fetched 600 test + 3000 train clips (~9.6 GB, ~35 min). One stale parallel download failed
   (outside the selected lists after reshuffling); 2999/3000 train clips were complete.
3. Docker: `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` + beartype 0.14, einops 0.6.1,
   classifier-free-guidance-pytorch 0.2.2 (imported by the VOT temporal transformer), open-clip 2.20,
   transformers 4.29.2, opencv-headless. First build attempt started downloading torch 2.15 (pulled by
   classifier-free-guidance-pytorch); fixed with a pip constraints file pinning the base image's torch/torchvision.
4. `docker/train_vot.py`: imports `VOT` and `data_loader.map_generator` unchanged; builds VOT-MaxViT with the exact
   `train.py` hyper-parameters (51.5 M params); same preprocessing (every 2nd frame -> 25, 224x224, BGR raw
   0-255 floats; every 2nd position line -> 16x12 binary map) and loss/metric (`MSE(out*255, map*255)`).
   Single GPU (no DDP/wandb), decoded clips cached as a uint8 memmap, `last.ckpt` saved each epoch (resumable),
   time limit, and two trivial baselines for context (all-zeros map, train-mean map).
5. Smoke demo (default CMD, 94/50 clips, 2 epochs): `[demo] RESULT: PASS`, pipeline OK.
6. Full reduced run (background, log `~/osrr_scratch/cloudgripper__autograsper/train.log`):
   epoch 0 train loss 311 (7.3 min); epoch 1 train loss 116, **test PE 83.1** (8.4 min/epoch, the laptop GPU
   runs at 85 C and 100 %). The run stopped at the 2.9 h cap after 20 epochs (0-19) and wrote
   `work/cube_single_3000/results.json` (final PE added after the agent's hand-off).

## Result

```
[cache] train: 2999 clips (0 not 50 frames, padded/truncated)
[cache] test: 600 clips (0 not 50 frames, padded/truncated)
[baseline] test PE all-zeros 728.7; train-mean map 463.9
[model] VOT-maxvit: 51.5 M params
[epoch] {"epoch": 0, "train_loss": 311.07, "epoch_min": 7.31}
[epoch] {"epoch": 1, "train_loss": 116.15, "epoch_min": 8.35, "test_pe": 83.06}
...
[epoch] {"epoch": 19, "train_loss": 14.83, "epoch_min": 8.55, "test_pe": 38.25}
[demo] final test PE 38.2 (best 38.2); baselines zeros 728.7, mean-map 463.9
[demo] RESULT: PASS (learned PE below the train-mean-map baseline)
```

Test PE every 2 epochs: 83.1, 86.5, 74.2, 62.9, 51.8, 48.9, 46.2, 48.7, 49.4, 38.2 (epochs 1-19).

| model / data | epochs | test PE |
|---|---|---|
| paper VOT-MaxViT, Cube Single, ~20k clips | 100 | 15 |
| this run, 3000 clips (600-clip test subset) | 2 | 83.1 |
| this run, 3000 clips (600-clip test subset) | 20 | 38.2 |
| train-mean map baseline | - | 463.9 |
| all-zeros baseline | - | 728.7 |

The model learns the task: after 20 epochs the PE is 38.2, 12x below the mean-map baseline, and it was still
falling at the time cap. It remains 2.5x the paper's 15, which used 5x the epochs and ~7x the training clips, so
the paper's number is not reproduced at this budget. Result `partial`.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/cloudgripper__autograsper.git
cd cloudgripper__autograsper
docker build -t osrr/cloudgripper__autograsper:demo .
docker/fetch_cube_single.sh <data> 3000 600          # ~9.6 GB, ~35-45 min (server ~3-4 MB/s)
docker run --rm --gpus all --shm-size 8g -v <data>:/data -v <work>:/work osrr/cloudgripper__autograsper:demo   # smoke
docker run --rm --gpus all --shm-size 8g -v <data>:/data -v <work>:/work osrr/cloudgripper__autograsper:demo \
  python /opt/osrr/train_vot.py --data /data/Cube/Single --work /work/run \
  --train_list /data/lists/train.txt --test_list /data/lists/test.txt --epochs 28 --eval_every 2 --time_limit_h 2.9
```

Rerunning the same command resumes from `<work>/run/last.ckpt`.

## Limitations / notes

- Reduced: 14 % of the training clips, a 600-clip test subset, ~20 epochs instead of 100, one setting (Cube,
  Single background, VOT-MaxViT) out of the paper's 17 datasets x 3 encoders; no zero-shot / fine-tuning
  experiments (generalisation gap, Tables III-IV, Fig. 4).
- Differences from upstream training: single GPU instead of DDP (paper: 8 A100, effective batch larger),
  bf16 autocast, no wandb. Model, preprocessing, loss and metric are the upstream ones.
- The autograsper toolkit itself (robot control) was not run: it needs a CloudGripper token, which was not
  requested.
- Dataset download is the bottleneck (~3-4 MB/s from the KTH server).
