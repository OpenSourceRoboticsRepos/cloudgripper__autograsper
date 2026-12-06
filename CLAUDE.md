# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Autograsper: the data-collection toolkit of **CloudGripper** (ICRA 2024), a cloud robot farm of 32 low-cost
gripper cells at KTH that are driven through a REST web API (`https://cloudgripper.eecs.kth.se:8443/robot<N>/api/v1.1/robot/...`,
authenticated with an `apiKey` header = `CLOUDGRIPPER_TOKEN` from `.env`). A user-written "grasper" runs a task
(e.g. stack / destack cubes) in a loop while the toolkit records camera frames, robot states and issued orders
into an episode dataset. Pure Python, no deep learning. Real use requires a CloudGripper account; the repo has no
tests and the stacking grasper used for the paper's dataset is git-ignored (not published).

## Architecture

```
client/cloudgripper_client.py   GripperRobot: GET wrappers for getState, gcode/x/y, up_down/z, grip/a, rotate/a,
                                calibrate, getImageBase/Top, getAllStates (base64 JPEG -> np image)
autograsper/
  main.py            loads autograsper/my_config.yaml (cwd = repo root), builds MyCustomGrasper +
                     DataCollectionCoordinator, serves MJPEG of the base camera on Flask :3000 (route "/")
  grasper.py         AutograsperBase: state machine STARTUP -> ACTIVE (perform_task) -> RESETTING
                     (reset_task | recover_after_fail if self.failed) -> STARTUP ...; FINISHED ends it.
                     queue_orders() -> library.utils.execute_order(); orders.json only written if output_dir passed
  coordinator.py     threads: grasper.run_grasping, _monitor_state (pushes recorder frames into grasper.bottom_image and
                     ui_queue), _process_messages (on ACTIVE creates recorded_data/<name>/<id>/{task,restore},
                     on RESETTING writes status.txt success|fail and switches recording to restore/)
  recording.py       Recorder: polls getAllStates + getImageBase (undistorted via library.calibration.undistort:
                     fisheye remap -> flip(0) -> rotate 90 => 480x640), saves Images/Bottom_Images jpegs or mp4 + states.json
  library/rgb_object_tracker.py  HSV colour tracking (color_config.ini: red, green, orange)
  library/Camera2Robot.py        per-robot 4-corner homography pixel -> normalised robot command coords
  custom_graspers/   my_custom_grasper.py (README example), manual_grasper.py, calibrate_grasper.py
tools/               dataset post-processing (load_experiment_data, mp4/dataset -> hdf5, keyframes, traj2pkl, sbatch)
```

Gotchas: `ui_queue` grows unbounded if nobody consumes the Flask stream; `load_color_ranges()` prints cwd on every
call; `GripperRobot.get_all_states()` returns 4 values (6 on failure); robot names must be `robot1..robot32`.

## Build / run (upstream)

`uv sync && uv run autograsper/main.py` (or `pip install -r requirements.txt`), with `CLOUDGRIPPER_TOKEN` in `.env`.

## Docker (replication, offline)

Files added for the replication (all untracked): `docker/Dockerfile.demo` (layered on the upstream
`.devcontainer/Dockerfile`, deps from `uv.lock`), `docker/mock_cloudgripper.py` (local Flask mock of the REST API
with a simulated gripper + cubes, synthetic fisheye base camera consistent with robot23 calibration, grasp-slip
injection), `docker/stacking_grasper.py` (re-implemented stack/destack grasper), `docker/run_stacking_demo.py`,
`docker/tests/` (pytest), `docker/dataset_summary.py` + `docker/remote_zip.py` (public sample dataset via HTTP
Range requests), `docker/run_demo.sh`.

```
docker build --progress=plain -t osrr/cloudgripper__autograsper:devcontainer -f .devcontainer/Dockerfile .
docker build --progress=plain -t osrr/cloudgripper__autograsper:demo -f docker/Dockerfile.demo .
docker run --rm --name osrr_autograsper osrr/cloudgripper__autograsper:demo                  # pytest + mock loop
docker run --rm --name osrr_autograsper -e DEMO_DATASET=1 osrr/cloudgripper__autograsper:demo # + sample dataset
```

The mock is wired in by replacing `GripperRobot.api_address_robots` with `http://127.0.0.1:<port>/robot<N>/...`;
all upstream modules run unmodified. CPU only.
