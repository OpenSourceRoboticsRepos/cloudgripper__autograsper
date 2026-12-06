"""Stacking / destacking Autograsper (replication re-implementation).

The upstream repo git-ignores its `custom_graspers/stacking_autograsper.py`,
so this file re-implements the paper's stacking data-collection task on top of
the public `AutograsperBase` API exactly as the README prescribes
(startup / perform_task / reset_task / recover_after_fail, queue_orders,
record_current_state, self.bottom_image from the coordinator, rgb object
tracking + cam_to_robot calibration):

  task     : pick the TOP-colour cube and place it on the BOTTOM-colour cube
  success  : checked from the base (under-floor) camera -- the bottom cube is
             visible and the top cube is no longer visible (occluded by the
             bottom cube it is standing on)
  reset    : (after success) destack: lift the top cube and put it at a
             random free position (utils.pick_random_positions)
  recover  : (after failure) open, lift, re-detect the scene and, if needed,
             move the cubes apart to random free positions
"""
import threading

import numpy as np

from grasper import AutograsperBase, RobotActivity, sleep_with_shutdown
from library.rgb_object_tracker import get_object_pos, object_tracking
from library.utils import OrderType, generate_position_grid, pick_random_positions


class StackingGrasper(AutograsperBase):
    def __init__(self, config, shutdown_event: threading.Event):
        super().__init__(config, shutdown_event=shutdown_event)
        self.config = config
        p = config.get("stacking", {})
        self.top_color = p.get("top_color", "green")
        self.bottom_color = p.get("bottom_color", "red")
        self.max_episodes = int(p.get("episodes", 5))
        self.grasp_z = float(p.get("grasp_z", 0.05))
        self.stack_z = float(p.get("stack_z", 0.35))
        self.safe_z = float(p.get("safe_z", 1.0))
        self.object_size = float(p.get("object_size", 0.15))
        self.settle_s = float(p.get("settle_s", 0.8))
        self.rng_seed = int(p.get("seed", 0))
        np.random.seed(self.rng_seed)
        self.position_bank = generate_position_grid()
        self.episode = 0
        self.results = []          # (episode, "success"|"fail", detail)
        self.recoveries = 0
        self.resets = 0
        self.all_done = threading.Event()

    # ------------------------------------------------------------ helpers
    def _fresh_image(self):
        """Wait until the recorder/monitor deliver a frame taken after the last action."""
        sleep_with_shutdown(self.settle_s, self.shutdown_event)
        while self.bottom_image is None and not self.shutdown_event.is_set():
            sleep_with_shutdown(0.1, self.shutdown_event)
        return None if self.bottom_image is None else self.bottom_image.copy()

    def _visible(self, img, color):
        return object_tracking(img, color) is not None

    def _pos(self, img, color):
        x, y = get_object_pos(img, self.robot_idx, color)
        return [float(x), float(y)]

    def _pick_and_place(self, src, dst, pick_z, place_z, record=True):
        orders = [
            (OrderType.MOVE_Z, [self.safe_z]),
            (OrderType.GRIPPER_OPEN, []),
            (OrderType.MOVE_XY, src),
            (OrderType.MOVE_Z, [pick_z]),
            (OrderType.GRIPPER_CLOSE, []),
            (OrderType.MOVE_Z, [self.safe_z]),
            (OrderType.MOVE_XY, dst),
            (OrderType.MOVE_Z, [place_z]),
            (OrderType.GRIPPER_OPEN, []),
            (OrderType.MOVE_Z, [self.safe_z]),
        ]
        self.queue_orders(orders, output_dir=self.output_dir, record=record)

    def _free_position(self, avoid):
        return [float(v) for v in pick_random_positions(
            self.position_bank, 1, self.object_size,
            avoid_positions=[np.array(a) for a in avoid])[0]]

    # ------------------------------------------------------------ state machine hooks
    def startup(self):
        if self.episode >= self.max_episodes:
            print(f"[stacking] {self.max_episodes} episodes done -> FINISHED")
            self.state = RobotActivity.FINISHED
            self.all_done.set()
            while not self.shutdown_event.is_set():
                sleep_with_shutdown(0.2, self.shutdown_event)
            return
        print(f"[stacking] startup episode {self.episode + 1}/{self.max_episodes}")
        self.queue_orders([(OrderType.MOVE_Z, [self.safe_z]),
                           (OrderType.MOVE_XY, [0.5, 0.5]),
                           (OrderType.GRIPPER_OPEN, [])], record=False)

    def perform_task(self):
        self.episode += 1
        img = self._fresh_image()
        if img is None:
            return
        try:
            top = self._pos(img, self.top_color)
            bottom = self._pos(img, self.bottom_color)
        except ValueError as e:
            print(f"[stacking] episode {self.episode}: detection failed: {e}")
            self.failed = True
            self.results.append((self.episode, "fail", "detection"))
            return
        print(f"[stacking] episode {self.episode}: {self.top_color}@{np.round(top, 3)} -> "
              f"{self.bottom_color}@{np.round(bottom, 3)}")
        self._pick_and_place(top, bottom, self.grasp_z, self.stack_z)

        img = self._fresh_image()
        if img is None:
            return
        stacked = self._visible(img, self.bottom_color) and not self._visible(img, self.top_color)
        self.failed = not stacked
        status = "success" if stacked else "fail"
        self.results.append((self.episode, status, "stacked" if stacked else "top cube still visible"))
        print(f"[stacking] episode {self.episode}: {status.upper()}")

    def reset_task(self):
        """Destack after a successful stacking episode."""
        img = self._fresh_image()
        if img is None:
            return
        bottom = self._pos(img, self.bottom_color)
        dst = self._free_position([bottom, [0.5, 0.5]])
        print(f"[stacking] reset: destack {self.top_color} -> {np.round(dst, 3)}")
        self._pick_and_place(bottom, dst, self.stack_z, self.grasp_z)
        self.resets += 1

    def recover_after_fail(self):
        """Bring the scene back to 'two separated cubes' after a failed episode."""
        self.recoveries += 1
        self.queue_orders([(OrderType.GRIPPER_OPEN, []), (OrderType.MOVE_Z, [self.safe_z])],
                          output_dir=self.output_dir)
        img = self._fresh_image()
        if img is None:
            return
        top_vis = self._visible(img, self.top_color)
        bot_vis = self._visible(img, self.bottom_color)
        if bot_vis and not top_vis:          # actually stacked: destack
            print("[stacking] recover: cubes are stacked, destacking")
            self.reset_task()
            return
        if top_vis and bot_vis:
            top, bottom = self._pos(img, self.top_color), self._pos(img, self.bottom_color)
            dst = self._free_position([bottom, [0.5, 0.5]])
            print(f"[stacking] recover: re-placing {self.top_color} at {np.round(dst, 3)}")
            self._pick_and_place(top, dst, self.grasp_z, self.grasp_z)
        else:
            print("[stacking] recover: cube(s) not visible, nothing to do")
