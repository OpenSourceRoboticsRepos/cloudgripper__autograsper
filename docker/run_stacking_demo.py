"""Headless end-to-end demo of the Autograsper data-collection loop against the
local CloudGripper API mock.

Runs the *unmodified* upstream DataCollectionCoordinator + Recorder + GripperRobot
client + AutograsperBase state machine with the StackingGrasper for N
episodes, with injected grasp slips (MOCK_FAIL_GRASPS) to exercise the
failure -> recover_after_fail() path, fetches one MJPEG frame from main.py's
Flask video route, then validates the recorded dataset on disk.

Prints `[demo] RESULT: PASS|FAIL` (exit code 0|1).
"""
import argparse
import glob
import json
import logging
import os
import shutil
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
sys.path[:0] = [HERE, os.path.join(REPO, "autograsper"), REPO]

os.environ.setdefault("CLOUDGRIPPER_TOKEN", "mock-token-not-a-real-credential")

import yaml  # noqa: E402

import mock_cloudgripper as mock  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("demo")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.path.join(HERE, "demo_config.yaml"))
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--port", type=int, default=int(os.environ.get("MOCK_PORT", "18080")))
    ap.add_argument("--timeout", type=float, default=600)
    args = ap.parse_args()

    fail_grasps = mock.fail_grasps_from_env() if "MOCK_FAIL_GRASPS" in os.environ else (3,)
    world = mock.MockWorld(fail_grasps=fail_grasps)
    srv = mock.start_server(world, args.port)
    mock.patch_client_addresses(args.port)
    print(f"[demo] mock CloudGripper API on 127.0.0.1:{args.port}, injected grasp slips: {fail_grasps}")

    with open(args.config) as f:
        config = yaml.safe_load(f)
    if args.episodes:
        config["stacking"]["episodes"] = args.episodes

    # upstream modules (imported after the client address patch)
    from coordinator import DataCollectionCoordinator
    from stacking_grasper import StackingGrasper
    import main as upstream_main   # Flask app with the MJPEG video route

    out_root = os.path.join(REPO, "autograsper", "recorded_data", config["experiment"]["name"])
    shutil.rmtree(out_root, ignore_errors=True)

    shutdown = threading.Event()
    grasper = StackingGrasper(config, shutdown_event=shutdown)
    coord = DataCollectionCoordinator(config, grasper, shutdown)
    upstream_main.global_coordinator = coord
    t0 = time.time()
    coord.start()

    # grab one frame from the upstream Flask MJPEG route while the loop runs
    mjpeg_ok = False
    try:
        time.sleep(3)
        client = upstream_main.app.test_client()
        resp = client.get("/", buffered=False)
        chunk = next(iter(resp.response))
        mjpeg_ok = resp.mimetype.startswith("multipart/x-mixed-replace") and b"\xff\xd8" in chunk
        print(f"[demo] Flask video route: {resp.status}, first part {len(chunk)} bytes, JPEG={mjpeg_ok}")
        resp.close()
    except Exception as e:
        print(f"[demo] Flask video route check failed: {e}")

    # the upstream monitor pushes every frame to coord.ui_queue for the Flask
    # viewer; drain it like a connected browser would (otherwise it grows unbounded)
    def _drain():
        while not shutdown.is_set():
            coord.get_ui_update(timeout=0.2)
    threading.Thread(target=_drain, daemon=True).start()

    finished = grasper.all_done.wait(timeout=args.timeout)
    time.sleep(2.0)     # let the coordinator see FINISHED and stop the recorder
    shutdown.set()
    coord.join()
    srv.shutdown()
    elapsed = time.time() - t0

    # ---------------------------------------------------------------- validation
    w = world.world()
    print(f"[demo] loop finished={finished} in {elapsed:.1f}s, {w['n_requests']} API requests, "
          f"{w['grasp_attempts']} grasp attempts")
    for ev in w["events"]:
        if ev[0] in ("grasp_slip", "grasp_blocked", "grasp_miss"):
            print(f"[demo] mock event: {ev}")
    print(f"[demo] grasper results: {grasper.results}")
    print(f"[demo] resets={grasper.resets} recoveries={grasper.recoveries}")
    print(f"[demo] final world: { {n: (round(c['x'], 3), round(c['y'], 3), c['level']) for n, c in w['cubes'].items()} } held={w['held']}")

    sessions = sorted((d for d in glob.glob(os.path.join(out_root, "*")) if os.path.basename(d).isdigit()),
                      key=lambda d: int(os.path.basename(d)))
    statuses, frames, n_states, n_orders = [], 0, 0, 0
    complete = True
    for s in sessions:
        st_file = os.path.join(s, "status.txt")
        st = open(st_file).read().strip() if os.path.exists(st_file) else None
        statuses.append(st)
        row = [os.path.basename(s), st]
        for part in ("task", "restore"):
            imgs = glob.glob(os.path.join(s, part, "Bottom_Images", "*.jpeg"))
            tops = glob.glob(os.path.join(s, part, "Images", "*.jpeg"))
            states = json.load(open(os.path.join(s, part, "states.json"))) if os.path.exists(os.path.join(s, part, "states.json")) else []
            orders = json.load(open(os.path.join(s, part, "orders.json"))) if os.path.exists(os.path.join(s, part, "orders.json")) else []
            frames += len(imgs)
            n_states += len(states)
            n_orders += len(orders)
            row.append(f"{part}: {len(imgs)} bottom/{len(tops)} top frames, {len(states)} states, {len(orders)} orders")
            if len(imgs) == 0 or len(states) == 0 or (part == "task" and len(orders) == 0):
                complete = False
        print("[demo] episode " + " | ".join(str(r) for r in row))

    expected = [r[1] for r in grasper.results]
    n_exp = config["stacking"]["episodes"]
    checks = {
        "loop finished all episodes": finished and len(grasper.results) == n_exp,
        "one recorded session per episode": len(sessions) == n_exp,
        "status.txt matches grasper outcome": statuses == expected,
        "every session has frames/states/orders": complete,
        "injected slip -> fail -> recovered": ("fail" in statuses) and grasper.recoveries == statuses.count("fail"),
        "other episodes stacked successfully": statuses.count("success") == n_exp - len([e for e in w["events"] if e[0] == "grasp_slip"]),
        "successful episodes were destacked": grasper.resets >= statuses.count("success"),
        "scene restored (cubes separated, none held)": w["held"] is None and all(c["level"] == 0 for c in w["cubes"].values()),
        "Flask MJPEG route served a JPEG": mjpeg_ok,
    }
    for k, v in checks.items():
        print(f"[demo] check {'OK  ' if v else 'FAIL'} {k}")
    print(f"[demo] SUMMARY: {len(sessions)} episodes ({statuses.count('success')} success, "
          f"{statuses.count('fail')} fail+recovered), {frames} bottom frames, {n_states} states, "
          f"{n_orders} orders recorded under {out_root}")
    ok = all(checks.values())
    print(f"[demo] RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
