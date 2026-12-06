"""Offline tests of the Autograsper toolkit against the local CloudGripper API mock."""
import json
import os
import threading

import numpy as np
import pytest

import mock_cloudgripper as mock


def test_client_state_and_motion(mock_robot):
    world, robot = mock_robot
    state, ts = robot.get_state()
    assert set(state) >= {"x_norm", "y_norm", "z_norm", "rotation", "claw_norm"} and ts
    assert robot.move_xy(0.2, 0.7) is not None
    assert robot.move_z(0.3) is not None
    assert robot.rotate(45) is not None
    assert robot.gripper_close() is not None
    state, _ = robot.get_state()
    assert (state["x_norm"], state["y_norm"], state["z_norm"], state["rotation"], state["claw_norm"]) == \
        pytest.approx((0.2, 0.7, 0.3, 45, 0.0))
    robot.calibrate()


def test_client_images(mock_robot):
    _, robot = mock_robot
    base, t1 = robot.get_image_base()
    top, t2 = robot.get_image_top()
    assert base.shape == (480, 640, 3) and top.shape == (480, 640, 3) and t1 and t2
    img_top, img_base, state, t = robot.get_all_states()
    assert img_top.shape == (480, 640, 3) and img_base.shape == (480, 640, 3) and "x_norm" in state


def test_client_requires_api_key(mock_robot):
    from client.cloudgripper_client import GripperRobot
    _, robot = mock_robot
    anon = GripperRobot("robot23", "")
    assert anon.get_state() == (None, None)      # 401 -> client returns None


@pytest.mark.parametrize("xy", [(0.3, 0.3), (0.7, 0.4), (0.5, 0.75), (0.2, 0.8)])
def test_vision_roundtrip_undistort_track_calibrate(mock_robot, xy):
    """Mock raw fisheye frame -> upstream undistort() -> object_tracking() -> cam_to_robot()."""
    from library.utils import get_undistorted_bottom_image
    from library.rgb_object_tracker import get_object_pos
    world, robot = mock_robot
    world.cubes = {"green": {"x": xy[0], "y": xy[1], "level": 0}}
    img = get_undistorted_bottom_image(robot, np.array(mock.K), np.array(mock.D))
    assert img.shape == (640, 480, 3)
    est = get_object_pos(img, "robot23", "green")
    assert np.hypot(est[0] - xy[0], est[1] - xy[1]) < 0.02


def test_execute_order_and_write_order(mock_robot, tmp_path):
    from library.utils import OrderType, execute_order
    world, robot = mock_robot
    world.cubes = {"green": {"x": 0.4, "y": 0.6, "level": 0}}
    for o in [(OrderType.MOVE_Z, [1.0]), (OrderType.GRIPPER_OPEN, []), (OrderType.MOVE_XY, [0.4, 0.6]),
              (OrderType.MOVE_Z, [0.05]), (OrderType.GRIPPER_CLOSE, []), (OrderType.MOVE_Z, [1.0]),
              (OrderType.ROTATE, [90])]:
        execute_order(robot, o, str(tmp_path))
    assert world.held == "green"
    orders = json.load(open(tmp_path / "orders.json"))
    assert [o["order_type"] for o in orders] == ["MOVE_Z", "GRIPPER_OPEN", "MOVE_XY", "MOVE_Z",
                                                 "GRIPPER_CLOSE", "MOVE_Z", "ROTATE"]


def test_stacking_occludes_top_cube(mock_robot):
    from library.rgb_object_tracker import object_tracking
    from library.utils import get_undistorted_bottom_image
    world, robot = mock_robot
    world.cubes = {"red": {"x": 0.4, "y": 0.4, "level": 0}, "green": {"x": 0.7, "y": 0.6, "level": 0}}
    for cmd in [lambda: robot.move_xy(0.7, 0.6), lambda: robot.move_z(0.05), robot.gripper_close,
                lambda: robot.move_z(1.0), lambda: robot.move_xy(0.4, 0.4), lambda: robot.move_z(0.35),
                robot.gripper_open]:
        cmd()
    assert world.cubes["green"]["level"] == 1
    img = get_undistorted_bottom_image(robot, np.array(mock.K), np.array(mock.D))
    assert object_tracking(img, "red") is not None and object_tracking(img, "green") is None


def test_file_manager_session_dirs(tmp_path):
    from file_manager import FileManager
    s1 = FileManager.get_session_dirs(str(tmp_path))
    s2 = FileManager.get_session_dirs(str(tmp_path))
    assert s1[0].endswith("/1") and s2[0].endswith("/2")
    assert all(os.path.isdir(d) for d in s1 + s2)


def test_grasper_requires_token(monkeypatch):
    from stacking_grasper import StackingGrasper
    import yaml
    cfg = yaml.safe_load(open(os.path.join(os.path.dirname(__file__), "..", "demo_config.yaml")))
    monkeypatch.delenv("CLOUDGRIPPER_TOKEN")
    with pytest.raises(ValueError):
        StackingGrasper(cfg, shutdown_event=threading.Event())


def test_upstream_config_loads():
    from utils import load_config
    cfg = load_config(os.path.join(os.path.dirname(__file__), "..", "..", "autograsper", "my_config.yaml"))
    assert cfg["experiment"]["robot_idx"] == "robot23" and len(cfg["camera"]["d"]) == 4
