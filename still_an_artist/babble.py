"""Random movement: the robot's only source of data about its own body.

The arm heads for one random pose after another at a random speed, with a little jitter
on every command. Slow stretches look like drawing, fast ones cover the workspace.
"""

import mujoco
import numpy as np

from .sim import WORKSPACE, Arm, in_workspace

# Pose ranges (rad) to draw random goals from.
# Order: Rotation, Pitch, Elbow, Wrist_Pitch, Wrist_Roll, Jaw.
LOW = np.array([-1.0, -2.8, 0.2, -1.6, -1.2, 0.0])
HIGH = np.array([1.0, -0.6, 2.6, 1.6, 1.2, 1.0])

MIN_SPEED, MAX_SPEED = 0.015, 0.15  # rad per 0.1 s command
JITTER = 0.1  # as a fraction of the current speed


class Babbler:
    def __init__(self, arm: Arm, rng: np.random.Generator, box=WORKSPACE):
        self.arm, self.rng, self.box = arm, rng, box
        self._scratch = mujoco.MjData(arm.model)
        self._new_goal()

    def random_pose(self):
        """A pose with the pen in the box and no part touching anything."""
        model, data = self.arm.model, self._scratch
        while True:
            data.qpos[:] = self.rng.uniform(LOW, HIGH)
            mujoco.mj_forward(model, data)
            if data.ncon == 0 and in_workspace(data.site("pen").xpos, self.box):
                return data.qpos.copy()

    def _new_goal(self):
        self.goal = self.random_pose()
        self.speed = np.exp(self.rng.uniform(np.log(MIN_SPEED), np.log(MAX_SPEED)))
        self.steps_left = self.rng.integers(10, 40)

    def action(self):
        gap = self.goal - self.arm.command
        if self.steps_left == 0 or np.abs(gap).max() < 0.02:
            self._new_goal()
            gap = self.goal - self.arm.command
        self.steps_left -= 1
        # Scale the whole step so every joint arrives together.
        step = gap * min(1.0, self.speed / np.abs(gap).max())
        return step + self.rng.normal(0, JITTER * self.speed, size=6)


def rollout(arm: Arm, seed: int, steps: int, start=None, box=WORKSPACE) -> dict:
    """One episode, from `start` or a random pose. Frame t is what the camera sees before action
    t, so there is one more frame than there are actions.

    Goals put the pen somewhere in `box`; on the way from one to the next it can swing outside.
    They are always picked for a healthy arm. A jammed one isn't told, so it ends up elsewhere."""
    rng = np.random.default_rng(seed)
    babbler = Babbler(arm, rng, box)
    arm.reset(babbler.random_pose() if start is None else start)
    log = {k: [] for k in ("image", "qpos", "qvel", "command", "pen", "action")}

    def observe():
        log["image"].append(arm.render())
        log["qpos"].append(arm.qpos)
        log["qvel"].append(arm.data.qvel.copy())
        log["command"].append(arm.command)
        log["pen"].append(arm.pen)

    observe()
    for _ in range(steps):
        before = arm.command
        arm.step(babbler.action())
        log["action"].append(arm.command - before)  # what was applied, after clipping
        observe()
    return {
        k: np.asarray(v, dtype=np.uint8 if k == "image" else np.float32)
        for k, v in log.items()
    }
