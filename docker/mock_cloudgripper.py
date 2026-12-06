"""Local mock of the CloudGripper REST API (robot farm at cloudgripper.eecs.kth.se).

It serves the same endpoints the upstream client (client/cloudgripper_client.py,
GripperRobot) calls under  /robot<N>/api/v1.1/robot/ :

    getState, gcode/<x>/<y>, up_down/<z>, grip/<a>, rotate/<a>, calibrate,
    getImageBase, getImageTop, getAllStates

so the *unmodified* client, Recorder, DataCollectionCoordinator and
AutograsperBase state machine run against it once
GripperRobot.api_address_robots is pointed at this server (see
patch_client_addresses()).  No credential is needed; any apiKey is accepted.

Simulated world (normalised robot command coordinates, as in the real API):
  * a gripper with x, y, z in [0, 1], rotation (deg) and claw in [0, 1]
    (0 = closed, 1 = open),
  * coloured cubes (default red + green) that can be grasped when the gripper
    closes at low z over a cube, carried, released and stacked (a released
    cube that lands on another cube goes to level 1),
  * synthetic camera frames: the base camera looks *up* through the
    transparent floor (as on CloudGripper), so a cube stacked on another one is
    occluded by the lower cube.  The base frame is rendered in the
    "processed" image space that the toolkit's undistort() + cam_to_robot()
    pipeline expects (robot23 homography), and then warped back through the
    inverse rotate/flip/fisheye distortion so that undistort() recovers it.
  * failure injection: MOCK_FAIL_GRASPS="3,8" makes the 3rd and 8th grasp
    attempts slip (cube is not picked up), to exercise recover_after_fail().
"""
import base64
import os
import threading
import time

import cv2
import numpy as np
from flask import Flask, jsonify, request

# --- camera model (same values as autograsper/my_config.yaml) ----------------
K = np.array([[505.245, 0.0, 324.509], [0.0, 505.645, 233.541], [0.0, 0.0, 1.0]])
D = np.array([-0.077, -0.047, 0.121, -0.096])
RAW_W, RAW_H = 640, 480          # raw base-camera frame
PROC_W, PROC_H = 480, 640        # after undistort -> flip(0) -> rotate(90)

# robot23 calibration corners from autograsper/library/Camera2Robot.py
# (pixel (col,row) = (b, a)) -> robot (0,0), (0,1), (1,0), (1,1)
_R23 = {"a1": 592, "b1": 46, "a3": 151, "b3": 40, "a2": 589, "b2": 482,
        "a4": 149, "b4": 475}
_PIX = np.array([(_R23["b1"], _R23["a1"]), (_R23["b3"], _R23["a3"]),
                 (_R23["b2"], _R23["a2"]), (_R23["b4"], _R23["a4"])], np.float64)
_ROB = np.array([(0, 0), (0, 1), (1, 0), (1, 1)], np.float64)
H_ROBOT_TO_PIX, _ = cv2.findHomography(_ROB, _PIX)

# red hue kept at ~4 (not 0) so JPEG noise never wraps it to ~179: object_tracking() blurs
# the HSV image, and blurring hues across the 0/180 wrap creates spurious "green" blobs.
COLORS_BGR = {"red": (20, 45, 215), "green": (40, 170, 40), "orange": (20, 130, 240)}
CUBE = 0.08          # cube edge in normalised workspace units
GRASP_Z = 0.25       # gripper must be at/below this z to grasp a ground cube
GRASP_R = 0.045      # xy tolerance for a grasp
STACK_R = 0.045      # xy tolerance for landing on top of another cube


def _build_distort_maps():
    """remap() maps from the undistorted (but un-flipped/un-rotated) image to the raw one."""
    u, v = np.meshgrid(np.arange(RAW_W, dtype=np.float64), np.arange(RAW_H, dtype=np.float64))
    pts = np.stack([u.ravel(), v.ravel()], axis=1).reshape(-1, 1, 2)
    und = cv2.fisheye.undistortPoints(pts, K, D, R=np.eye(3), P=K).reshape(RAW_H, RAW_W, 2)
    return und[..., 0].astype(np.float32), und[..., 1].astype(np.float32)


_MAPX, _MAPY = _build_distort_maps()


def robot_to_pixel(x, y):
    p = H_ROBOT_TO_PIX @ np.array([x, y, 1.0])
    return p[:2] / p[2]


def processed_to_raw(img_proc):
    """Inverse of calibration.undistort(): rotate(-90) -> flip(0) -> fisheye distort."""
    img = cv2.rotate(img_proc, cv2.ROTATE_90_COUNTERCLOCKWISE)   # 640x480
    img = cv2.flip(img, 0)
    return cv2.remap(img, _MAPX, _MAPY, interpolation=cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


def _encode(img):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return base64.b64encode(buf.tobytes()).decode("latin1")


class MockWorld:
    def __init__(self, cubes=None, fail_grasps=(), seed=0):
        self.lock = threading.RLock()
        self.rng = np.random.default_rng(seed)
        self.gripper = {"x": 0.5, "y": 0.5, "z": 1.0, "rotation": 0, "claw": 1.0}
        self.cubes = cubes or {
            "red": {"x": 0.35, "y": 0.40, "level": 0},
            "green": {"x": 0.65, "y": 0.62, "level": 0},
        }
        self.held = None
        self.grasp_attempts = 0
        self.fail_grasps = set(fail_grasps)
        self.events = []
        self.n_requests = 0

    # ---------------- commands ----------------
    def move_xy(self, x, y):
        with self.lock:
            self.gripper["x"], self.gripper["y"] = float(np.clip(x, 0, 1)), float(np.clip(y, 0, 1))
            self._carry()

    def move_z(self, z):
        with self.lock:
            self.gripper["z"] = float(np.clip(z, 0, 1))
            self._carry()

    def rotate(self, a):
        with self.lock:
            self.gripper["rotation"] = int(float(a))

    def grip(self, a):
        with self.lock:
            a = float(np.clip(a, 0, 1))
            was_open = self.gripper["claw"] >= 0.5
            self.gripper["claw"] = a
            if a < 0.5 and was_open and self.held is None:
                self._try_grasp()
            elif a >= 0.5 and self.held is not None:
                self._release()

    def _carry(self):
        if self.held:
            c = self.cubes[self.held]
            c["x"], c["y"] = self.gripper["x"], self.gripper["y"]

    def _cube_top_z(self, cube):
        return GRASP_Z + 0.3 * cube["level"]

    def _try_grasp(self):
        g = self.gripper
        cands = [(n, c) for n, c in self.cubes.items()
                 if np.hypot(c["x"] - g["x"], c["y"] - g["y"]) < GRASP_R
                 and g["z"] <= self._cube_top_z(c)]
        if not cands:
            self.events.append(("grasp_miss", g["x"], g["y"], g["z"]))
            return
        self.grasp_attempts += 1
        name, cube = max(cands, key=lambda nc: nc[1]["level"])
        # a cube with another cube on top of it cannot be lifted
        if any(o is not cube and o["level"] > cube["level"]
               and np.hypot(o["x"] - cube["x"], o["y"] - cube["y"]) < STACK_R
               for o in self.cubes.values()):
            self.events.append(("grasp_blocked", name))
            return
        if self.grasp_attempts in self.fail_grasps:
            self.events.append(("grasp_slip", name, self.grasp_attempts))
            return
        self.held = name
        cube["level"] = -1          # in the air
        self.events.append(("grasp", name, self.grasp_attempts))

    def _release(self):
        name, cube = self.held, self.cubes[self.held]
        self.held = None
        below = [c for n, c in self.cubes.items() if n != name and c["level"] >= 0
                 and np.hypot(c["x"] - cube["x"], c["y"] - cube["y"]) < STACK_R]
        cube["level"] = (max(c["level"] for c in below) + 1) if below else 0
        if below:   # settles exactly on top
            cube["x"], cube["y"] = below[0]["x"], below[0]["y"]
        self.events.append(("release", name, cube["level"]))

    # ---------------- observations ----------------
    def state(self):
        with self.lock:
            g = self.gripper
            return {"x_norm": g["x"], "y_norm": g["y"], "z_norm": g["z"],
                    "rotation": g["rotation"], "claw_norm": g["claw"]}

    def world(self):
        with self.lock:
            return {"gripper": dict(self.gripper), "held": self.held,
                    "cubes": {n: dict(c) for n, c in self.cubes.items()},
                    "grasp_attempts": self.grasp_attempts, "events": list(self.events),
                    "n_requests": self.n_requests}

    def _cube_poly(self, c, scale=1.0):
        h = CUBE / 2 * scale
        corners = [(c["x"] - h, c["y"] - h), (c["x"] + h, c["y"] - h),
                   (c["x"] + h, c["y"] + h), (c["x"] - h, c["y"] + h)]
        return np.array([robot_to_pixel(*p) for p in corners], np.int32)

    def render_base_processed(self):
        """Bottom (base) camera view in the processed (undistorted) image frame."""
        with self.lock:
            img = np.full((PROC_H, PROC_W, 3), 175, np.uint8)
            img += self.rng.integers(0, 6, img.shape, dtype=np.uint8)   # sensor noise
            ws = np.array([robot_to_pixel(*p) for p in [(0, 0), (1, 0), (1, 1), (0, 1)]], np.int32)
            cv2.polylines(img, [ws], True, (120, 120, 120), 2)
            # farthest from the floor first, so lower objects occlude higher ones
            g = self.gripper
            gp = robot_to_pixel(g["x"], g["y"])
            cv2.circle(img, tuple(int(v) for v in gp), int(14 + 10 * (1 - g["z"])), (70, 70, 70), -1)
            order = sorted(self.cubes.items(), key=lambda nc: -nc[1]["level"] if nc[1]["level"] >= 0 else -99)
            for name, c in order:
                scale = 0.75 if c["level"] < 0 else 1.0
                cv2.fillPoly(img, [self._cube_poly(c, scale)], COLORS_BGR[name])
            return img

    def render_base_raw(self):
        return processed_to_raw(self.render_base_processed())

    def render_top(self):
        with self.lock:
            img = np.full((RAW_H, RAW_W, 3), 60, np.uint8)
            cv2.rectangle(img, (80, 60), (560, 440), (150, 150, 150), -1)
            to_px = lambda x, y: (int(80 + 480 * x), int(60 + 380 * (1 - y)))
            for name, c in sorted(self.cubes.items(), key=lambda nc: nc[1]["level"]):
                cx, cy = to_px(c["x"], c["y"])
                s = int(20 * (1.3 if c["level"] != 0 else 1.0))
                cv2.rectangle(img, (cx - s, cy - s), (cx + s, cy + s), COLORS_BGR[name], -1)
            g = self.gripper
            gx, gy = to_px(g["x"], g["y"])
            cv2.circle(img, (gx, gy), int(10 + 15 * g["z"]), (20, 20, 20), 3)
            cv2.putText(img, f"z={g['z']:.2f} claw={g['claw']:.2f}", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
            return img


def create_app(world: MockWorld):
    app = Flask("mock_cloudgripper")
    P = "/<robot>/api/v1.1/robot"

    @app.before_request
    def _auth():
        world.n_requests += 1
        if request.path.startswith("/_mock"):
            return None
        if not request.headers.get("apiKey"):
            return jsonify({"error": "missing apiKey"}), 401
        return None

    def t():
        return time.time()

    @app.route(P + "/getState")
    def get_state(robot):
        return jsonify({"state": world.state(), "timestamp": t()})

    @app.route(P + "/gcode/<x>/<y>")
    def gcode(robot, x, y):
        world.move_xy(float(x), float(y))
        return jsonify({"time": t()})

    @app.route(P + "/up_down/<z>")
    def up_down(robot, z):
        world.move_z(float(z))
        return jsonify({"time": t()})

    @app.route(P + "/grip/<a>")
    def grip(robot, a):
        world.grip(float(a))
        return jsonify({"time": t()})

    @app.route(P + "/rotate/<a>")
    def rotate(robot, a):
        world.rotate(float(a))
        return jsonify({"time": t()})

    @app.route(P + "/calibrate")
    def calibrate(robot):
        return jsonify({"time": t()})

    @app.route(P + "/getImageBase")
    def image_base(robot):
        return jsonify({"data": _encode(world.render_base_raw()), "time": t()})

    @app.route(P + "/getImageTop")
    def image_top(robot):
        return jsonify({"data": _encode(world.render_top()), "time": t()})

    @app.route(P + "/getAllStates")
    def all_states(robot):
        now = t()
        return jsonify({"data_top_camera": _encode(world.render_top()), "time_top_camera": now,
                        "data_base_camera": _encode(world.render_base_raw()), "time_base_camera": now,
                        "state": world.state(), "time_state": now})

    @app.route("/_mock/world")
    def mock_world():
        return jsonify(world.world())

    return app


def start_server(world: MockWorld, port: int = 18080):
    """Run the mock in a daemon thread (werkzeug threaded server)."""
    from werkzeug.serving import make_server
    import logging
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    srv = make_server("127.0.0.1", port, create_app(world), threaded=True)
    th = threading.Thread(target=srv.serve_forever, daemon=True, name="mock-cloudgripper")
    th.start()
    return srv


def patch_client_addresses(port: int = 18080):
    """Point the unmodified upstream GripperRobot client at the local mock."""
    from client.cloudgripper_client import GripperRobot
    GripperRobot.api_address_robots = {
        f"robot{i}": f"http://127.0.0.1:{port}/robot{i}/api/v1.1/robot" for i in range(1, 33)}
    return GripperRobot


def fail_grasps_from_env():
    s = os.environ.get("MOCK_FAIL_GRASPS", "")
    return tuple(int(v) for v in s.replace(" ", "").split(",") if v)


if __name__ == "__main__":
    port = int(os.environ.get("MOCK_PORT", "18080"))
    w = MockWorld(fail_grasps=fail_grasps_from_env())
    print(f"[mock] CloudGripper mock API on http://127.0.0.1:{port}/robot<N>/api/v1.1/robot")
    create_app(w).run(host="0.0.0.0", port=port, threaded=True)
