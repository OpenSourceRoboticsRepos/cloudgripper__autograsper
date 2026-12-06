---
venue: ICRA
year: 2024
repo: cloudgripper__autograsper
url: https://github.com/cloudgripper/autograsper
commit: 630d2a1
paper: "CloudGripper: An Open Source Cloud Robotics Testbed for Robotic Manipulation Research, Benchmarking and Data Collection at Scale"
languages: Python
ros: none
upstream_docker: .devcontainer/Dockerfile works (base env only, deps installed by postCreateCommand)
replication_files: CLAUDE.md, docker/Dockerfile.demo, docker/run_demo.sh, docker/mock_cloudgripper.py, docker/stacking_grasper.py, docker/run_stacking_demo.py, docker/demo_config.yaml, docker/tests/, docker/dataset_summary.py, docker/remote_zip.py
base_image: osrr/cloudgripper__autograsper:devcontainer (python:3.12-slim from .devcontainer/Dockerfile)
gpu_required: "no"
data: "synthetic (local CloudGripper API mock) + downloaded Autograsper sample dataset partially via HTTP Range (archive 2.38 GB > budget; ~84 MB fetched: full metadata of 206 episodes + 3 full episodes)"
demo: pytest of upstream client/vision/order code vs a local REST mock; 5-episode stack/destack data-collection loop (unmodified coordinator/recorder/state machine) with injected grasp slip and recovery; sample dataset validation
run_command: docker build -t osrr/cloudgripper__autograsper:devcontainer -f .devcontainer/Dockerfile . && docker build -t osrr/cloudgripper__autograsper:demo -f docker/Dockerfile.demo . && docker run --rm --name osrr_autograsper -e DEMO_DATASET=1 osrr/cloudgripper__autograsper:demo
result: partial
result_detail: pytest 12 passed; mock loop 5 episodes (4 stacked+destacked, 1 injected slip -> fail -> recovered), 419 frames/419 states/102 orders recorded, 9/9 checks; sample dataset 206 episodes, 32331 states, 4100 orders, 15741 actions, 3 episodes decoded; real robot/benchmarks not reproducible
fixes: no tests upstream and stacking grasper git-ignored -> re-implemented StackingGrasper on AutograsperBase; REST mock + GripperRobot.api_address_robots patch (no token); synthetic fisheye frames consistent with robot23 calibration; red hue offset to avoid HSV 0/180 wrap artefacts in object_tracking blur; deps from uv.lock + libgl1/libglib2.0-0; draining coordinator ui_queue (unbounded upstream); dataset > 2 GB -> HTTP Range zip reader
image_size: 1.78 GB
build_minutes: 9
work_minutes: 80
date: "2026-12-06"
---

## Summary

Autograsper is the data-collection toolkit of the CloudGripper cloud robot farm (KTH). Users write a
"grasper" that runs a manipulation task in a loop on a remote gripper cell through a REST API, while the toolkit
records camera frames, robot states and orders as an episode dataset. The real API needs a CloudGripper account
and token, which was not requested. Everything else was run offline in Docker, CPU only:
(1) 12 pytest tests of the upstream client, vision (undistort, HSV tracking, camera-to-robot homography),
order execution and file manager against a local HTTP mock of the API;
(2) a 5-episode stack/destack data-collection run with the **unmodified** `DataCollectionCoordinator`,
`Recorder`, `GripperRobot` client and `AutograsperBase` state machine. A grasp slip is injected to exercise the failure and
`recover_after_fail()` path;
(3) validation of the public sample dataset (206 episodes), read with HTTP Range requests because the zip is
2.38 GB. Result: **partial**. The toolkit's loop, recording and recovery logic work end to end, but the real robot,
the paper's benchmarks and its large-scale data collection need testbed access.

## Repository

- One commit (630d2a1, shallow). Python only: `client/cloudgripper_client.py` (REST client), `autograsper/`
  (state machine, coordinator, recorder, Flask MJPEG viewer, colour tracking, calibration), `tools/` (dataset
  converters). Deps: `pyproject.toml` + `uv.lock` (Python >= 3.11), looser `requirements.txt`.
- Upstream Docker: `.devcontainer/Dockerfile` (python:3.12-slim + ffmpeg + build-essential; deps from
  `postCreateCommand pip install -r requirements.txt`). No root Dockerfile, so the replication image is
  `docker/Dockerfile.demo` layered on it.
- No tests. The `stacking_autograsper.py` that produced the paper's dataset is listed in `.gitignore` and not
  published. Only `my_custom_grasper.py` (a README example that only detects a cube), manual and calibrate
  graspers are included.

## Steps

1. Read README/code. The client hardcodes `api_address_robots` (`robot1..32` on cloudgripper.eecs.kth.se). All
   modules import `GripperRobot` from `client.cloudgripper_client`, so replacing that class attribute redirects
   everything to a local server without touching tracked files.
2. Built the upstream devcontainer image (works, ~5 min, slow Debian mirror). `docker/Dockerfile.demo` adds
   `libgl1 libglib2.0-0` (needed by opencv-python), installs the exact `uv.lock` set (`uv export --frozen` and pip; evdev
   builds with build-essential), plus h5py for the tools. Build ~4 min, image 1.78 GB.
3. Wrote `docker/mock_cloudgripper.py`: a Flask mock that serves the same endpoints and JSON fields
   (getState, gcode/x/y, up_down/z, grip/a, rotate/a, calibrate, getImageBase/Top, getAllStates with base64 JPEG)
   and requires an `apiKey` header. It simulates a gripper, two cubes (red, green), grasp, carry, release and stacking.
   The base camera looks up through the floor, as on CloudGripper, so a stacked cube is hidden. Frames are
   drawn in the processed image space using the robot23 homography from `Camera2Robot.py`, then warped back
   through the inverse of the toolkit's `undistort()` (rotate, flip, fisheye distortion with the config K/D), so the
   upstream vision pipeline recovers cube positions with less than 0.02 error (pytest). `MOCK_FAIL_GRASPS` injects slips.
4. Wrote `docker/stacking_grasper.py`, which re-implements the paper's stack/destack task on `AutograsperBase`
   as the README prescribes. The task puts green on red. Success means red is visible and green is hidden in the
   base camera. Reset destacks green to a random free position with `utils.pick_random_positions`. Recovery opens
   the gripper, lifts, re-detects and separates the cubes.
   `docker/run_stacking_demo.py` runs the coordinator (as `main.py` does), fetches one frame from `main.py`'s
   Flask MJPEG route, and validates the recorded `recorded_data/<name>/<id>/{task,restore}` sessions.
5. First run: the loop, recording and recovery worked, but all 5 episodes failed with "top cube still visible".
   Cause: `object_tracking()` applies a GaussianBlur to the **HSV** image. With pure red (hue 0), JPEG noise gives
   hues near 179, and blurring across the 0/180 wrap creates hue values around 60-90, which fall in the "green"
   range and form a blob on the red cube. This is an upstream quirk that a real red cube could also trigger.
   Fix in the mock: render red at hue about 4. After the fix, 4 of 5 episodes succeed and the injected slip is
   recovered.
6. Upstream gotcha: the coordinator pushes every frame copy into `ui_queue` for the Flask viewer. Without a
   consumer it grows without limit (about 1 MB per frame at 10 Hz). The demo drains it, as a connected browser would.
7. Dataset: the README sample zip is 2.38 GB (HEAD Content-Length 2375560074), which is over the 2 GB budget. The
   server supports Range requests, so `docker/remote_zip.py` gives zipfile a seekable HTTP file. The script reads
   the central directory and the status/states/orders/actions of all episodes, and fully extracts 3 episodes. The
   first version used small 64 KB blocks for the video members and timed out. Using 8 MB blocks for extraction fixed it.

## Result

```
[demo] === 1/3 pytest (docker/tests) ===
12 passed, 294 warnings in 8.53s
[demo] mock CloudGripper API on 127.0.0.1:18080, injected grasp slips: (3,)
[demo] Flask video route: 200 OK, first part 36369 bytes, JPEG=True
[demo] loop finished=True in 98.1s, 975 API requests, 10 grasp attempts
[demo] mock event: ('grasp_slip', 'green', 3)
[demo] grasper results: [(1, 'success', 'stacked'), (2, 'fail', 'top cube still visible'), (3, 'success', 'stacked'), (4, 'success', 'stacked'), (5, 'success', 'stacked')]
[demo] resets=4 recoveries=1
[demo] episode 2 | fail | task: 40 bottom/40 top frames, 39 states, 10 orders | restore: 49 bottom/49 top frames, 50 states, 12 orders
[demo] check OK   ... (9/9)
[demo] SUMMARY: 5 episodes (4 success, 1 fail+recovered), 419 bottom frames, 419 states, 102 orders recorded under /app/autograsper/recorded_data/stacking_mock
[demo] RESULT: PASS
[dataset] archive size 2.38 GB (> 2 GB: streaming members with HTTP Range requests, not downloading whole)
[dataset] central directory: 5943 entries, 206 episodes (ids 1..206), uncompressed 2.44 GB
[dataset] status.txt: {'success': 205, 'missing': 1}
[dataset] states (task+restore): total 32331, mean 156.9/episode; keys ['claw_current', 'claw_norm', 'rotation', 'rotation_current', 'time', 'x_norm', 'y_norm', 'z_current', 'z_norm']
[dataset] task orders: total 4100, mean 19.9/episode; types {'MOVE_Z': 1845, 'MOVE_XY': 1025, 'GRIPPER_OPEN': 820, 'GRIPPER_CLOSE': 410}
[dataset] task actions: total 15741, mean 76.4/episode; keys [... *_diff ...]
[dataset] episodes with empty/missing task states or orders: [206]
[dataset] episode 2/task: top frames 78, bottom frames 78, states 78, final images 1 (decodable=True), streams [('Bottom_Video', 480, 640, 3.0), ('Video', 1280, 720, 3.0)]
[dataset] extracted 3 episodes to /data/autograsper_sample; total fetched 83.6 MB of 2376 MB in 490s
[dataset] RESULT: PASS
[demo] RESULT: PASS
```

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/cloudgripper__autograsper.git
cd cloudgripper__autograsper
docker build --progress=plain -t osrr/cloudgripper__autograsper:devcontainer -f .devcontainer/Dockerfile .
docker build --progress=plain -t osrr/cloudgripper__autograsper:demo -f docker/Dockerfile.demo .
docker run --rm --name osrr_autograsper osrr/cloudgripper__autograsper:demo                    # offline, ~2 min
docker run --rm --name osrr_autograsper -e DEMO_DATASET=1 osrr/cloudgripper__autograsper:demo   # + dataset, ~10 min
```
Env: `DEMO_EPISODES` (5), `MOCK_FAIL_GRASPS` (3), `DATASET_EXTRACT` (3). Build logs:
`/data/ecervera/replication_scratch/cloudgripper__autograsper/`.

## Limitations / notes

- No access to the real CloudGripper farm, so the paper's hardware results (benchmarks, large-scale
  collection, latency) are not reproduced. No token was requested or used.
- The stacking grasper is a re-implementation, because the original is git-ignored. Mock physics and images are
  synthetic. The mock implements the API surface the client uses and was not checked against the server's full
  response schema (the dataset's state keys include `claw_current`, `z_current` and `rotation_current`, which the
  mock omits).
- In the dataset, episode 206 lacks status.txt and task/orders.json. Some videos are empty stubs, for example
  episode 1 task Bottom_Video/video_0.mp4 is 258 bytes, giving 46 bottom vs 77 top frames. All 205 status files say
  "success". The dataset layout (Video/, Bottom_Video/, Final_Image/, actions.json) differs from what
  `tools/load_experiment_data.py` expects (`extracted_*` files), so that loader was not used.
- The full metadata pass is latency-bound (~2.3 s per episode on the KTH server).
- CPU only. No GPU is needed by the code.
