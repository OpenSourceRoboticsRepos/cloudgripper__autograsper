import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DOCKER = os.path.dirname(HERE)
REPO = os.path.dirname(DOCKER)
sys.path[:0] = [DOCKER, os.path.join(REPO, "autograsper"), REPO]
os.environ.setdefault("CLOUDGRIPPER_TOKEN", "mock-token-not-a-real-credential")

import pytest  # noqa: E402
import mock_cloudgripper as mock  # noqa: E402

_PORT = [18190]


@pytest.fixture
def mock_robot():
    """A fresh mock world + HTTP server + upstream GripperRobot client pointed at it."""
    _PORT[0] += 1
    world = mock.MockWorld()
    srv = mock.start_server(world, _PORT[0])
    GripperRobot = mock.patch_client_addresses(_PORT[0])
    robot = GripperRobot("robot23", os.environ["CLOUDGRIPPER_TOKEN"])
    yield world, robot
    srv.shutdown()
