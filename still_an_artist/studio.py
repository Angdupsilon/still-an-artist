"""Where the arm really draws: in the simulator, watched by the camera.

The pen floats on a flat sheet of air in front of the robot. Closing the jaw draws and opening
it lifts. The true pen position is used to leave the ink and to keep score, and the actor is
never told it.
"""

from dataclasses import dataclass

import cv2
import mujoco
import numpy as np
import torch

from .actor import AHEAD, JAW_SPEED, MAX_DELTA, apply
from .artist import SPACING, Drawing
from .encoder import shrink
from .sim import HOME, JAW_CLOSED, JAW_OPEN, SHEET, Arm

JAW_DRAWS = 0.3  # rad; a jaw closed further than this leaves ink
SWITCH = int(np.ceil((JAW_OPEN - JAW_CLOSED) / JAW_SPEED))  # commands to open or close


@dataclass
class Plan:
    """One dot per command."""

    dots: np.ndarray  # (T, 3) m
    pen: np.ndarray  # (T,) should this dot be reached with the pen down?
    score: np.ndarray  # (T,) part of the picture, not of getting to it or waiting?
    rgb: np.ndarray  # (T, 3)


def plan(drawing: Drawing, start) -> Plan:
    """Put the drawing on the sheet: travel to it from `start`, and wait in place wherever the
    jaw has to open or close."""
    dots = SHEET + np.column_stack([np.zeros(len(drawing)), drawing.xy])
    count = max(1, round(np.linalg.norm(dots[0] - start) / SPACING))
    travel = start + (dots[0] - start) * np.linspace(0, 1, count + 1)[1:, None]
    out = [(p, False, False, drawing.rgb[0]) for p in travel]
    down = False
    for dot, pen, rgb in zip(dots, drawing.pen, drawing.rgb):
        if pen != down:
            out += [(out[-1][0], pen, False, rgb)] * SWITCH
            down = pen
        out.append((dot, pen, pen, rgb))
    return Plan(*(np.array(x) for x in zip(*out)))


def blend(world, z, actions, seen, trust):
    """Take in a new frame: what the world model expected after `actions` (B, past, 6), moved
    part of the way (`trust`) to what was seen. Expectation has no camera jitter in it, and
    seeing keeps it from drifting. z: (B, past, ...); returns the same, one step later."""
    if trust < 1:
        expected = world(z, actions)
        seen = expected + trust * (seen - expected)
    return torch.cat([z[:, 1:], seen[:, None]], 1)


class Robot:
    """The trained system, deciding from camera frames, for several arms at once."""

    needs_eyes = True

    def __init__(self, encoder, world, reader, actor, trust=1.0):
        self.encoder, self.world, self.reader, self.actor = encoder, world, reader, actor
        self.trust, self.z = trust, None

    @torch.no_grad()
    def look(self, frames):
        """Take in a new frame per arm. Returns where the reader finds each pen (m)."""
        seen = self.world.normalize(shrink(self.encoder.patches(frames), 4))
        if self.z is None:  # first frame: as if the arm had been still
            self.z = seen[:, None].repeat(1, self.world.past, 1, 1)
            self.done = seen.new_zeros(len(seen), self.world.past, 6)
        else:
            self.z = blend(self.world, self.z, self.done, seen, self.trust)
        self.pens = self.reader(self.world.restore(self.z))
        return self.pens[:, -1].cpu().numpy()

    @torch.no_grad()
    def act(self, dots, command, jaw_goal):
        put = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=self.z.device)
        delta = self.actor(self.z, self.pens, put(dots), self.done[:, -1])
        _, action = apply(put(command), delta, put(jaw_goal))
        self.done = torch.cat([self.done[:, 1:], action[:, None]], 1)
        return action.cpu().numpy()


class Told(Robot):
    """The same trained system, but told where its pen really is instead of reading it from the
    camera. Not a fair robot: it shows how much of the wobble comes from the reading."""

    def __init__(self, arms, *args):
        super().__init__(*args)
        self.arms, self.true = arms, None

    def look(self, frames):
        super().look(frames)
        pens = np.stack([arm.pen for arm in self.arms])
        self.true = [pens] * self.world.past if self.true is None else [*self.true[1:], pens]
        self.pens = torch.as_tensor(np.stack(self.true, 1), dtype=torch.float32, device=self.z.device)
        return pens


class AnswerKey:
    """A controller that is told every joint angle, the true pen position and which joint
    is jammed: the most that could be hoped for."""

    needs_eyes = False

    def __init__(self, arms):
        self.arms = arms

    def look(self, frames):
        return np.stack([arm.pen for arm in self.arms])

    def act(self, dots, command, jaw_goal):
        moves = []
        for arm, dot in zip(self.arms, dots):
            jac = np.zeros((3, arm.model.nv))
            mujoco.mj_jacSite(arm.model, arm.data, jac, None, arm.model.site("pen").id)
            jac = jac[:, :5]
            if arm.stuck is not None:
                jac[:, arm.stuck] = 0
            move = jac.T @ np.linalg.solve(jac @ jac.T + 1e-4 * np.eye(3), dot[0] - arm.pen)
            moves.append(np.clip(move, -MAX_DELTA, MAX_DELTA))
        command, moves, jaw_goal = (torch.as_tensor(np.asarray(x), dtype=torch.float64)
                                    for x in (command, moves, jaw_goal))
        return apply(command, moves, jaw_goal)[1].numpy()


def perform(arms: list[Arm], drawings: list[Drawing], robot, start=HOME, film=None):
    """Draw one drawing with each arm and return a record of each. `film(t, arms)` is called
    after every command."""
    for arm in arms:
        arm.reset(np.r_[start[:5], JAW_OPEN])
    see = lambda: robot.look(np.stack([a.render() for a in arms]) if robot.needs_eyes else None)
    plans = [plan(d, found) for d, found in zip(drawings, see())]
    longest = max(len(p.dots) for p in plans)
    pad = lambda x, n: np.concatenate([x, np.repeat(x[-1:], n - len(x), 0)])
    dots = np.stack([pad(p.dots, longest + AHEAD) for p in plans])
    down = np.stack([pad(p.pen, longest) for p in plans])
    log = {k: [] for k in ("pen", "ink", "seen", "command", "qpos")}
    for t in range(longest):
        jaw_goal = np.where(down[:, t], JAW_CLOSED, JAW_OPEN)
        actions = robot.act(dots[:, t : t + AHEAD], np.stack([a.command for a in arms]), jaw_goal)
        for arm, action in zip(arms, actions):
            arm.step(action)
        log["seen"].append(see())
        log["pen"].append([a.pen for a in arms])
        log["ink"].append([a.qpos[5] < JAW_DRAWS for a in arms])
        log["command"].append([a.command for a in arms])
        log["qpos"].append([a.qpos for a in arms])
        if film:
            film(t, arms)
    log = {k: np.asarray(v).swapaxes(0, 1) for k, v in log.items()}
    return [dict(plan=p, **{k: v[i, : len(p.dots)] for k, v in log.items()})
            for i, p in enumerate(plans)]


def score(record) -> dict:
    """Distances in cm. `off` is how far the pen was from each dot of the picture when it was
    due there. `line` is from each bit of ink to the nearest part of the picture, and `missed`
    from each part of the picture to the nearest ink, both as seen on the sheet."""
    p, pen = record["plan"], record["pen"]
    want, got, ink = p.dots[p.score], pen[p.score], pen[record["ink"]]
    cm = lambda x: np.linalg.norm(x, axis=-1) * 100
    gaps = cm(ink[:, None, 1:] - want[None, :, 1:]) if len(ink) else np.full((1, len(want)), np.inf)
    moves = np.diff(record["command"][:, :5], axis=0)
    return dict(
        off=float(cm(got - want).mean()),
        off_p95=float(np.percentile(cm(got - want), 95)),
        off_sheet=float(cm((got - want)[:, 1:]).mean()),
        line=float(gaps.min(1).mean()),
        missed=float(gaps.min(0).mean()),
        reader=float(cm(record["seen"] - pen)[p.score].mean()),
        shake_deg=float(np.degrees(np.abs(np.diff(moves, axis=0)).mean())),
        seconds=len(p.dots) / 10,
    )


def picture(record, wanted=False, pixels=480, span=0.10) -> np.ndarray:
    """The sheet from the front: what was drawn, or what was wanted."""
    p = record["plan"]
    points, on = (p.dots, p.score) if wanted else (record["pen"], record["ink"])
    at = (points[:, 1:] - SHEET[1:]) * [1, -1] / span
    at = ((at + 1) / 2 * pixels * 8).round().astype(int)
    canvas = np.full((pixels, pixels, 3), 255, np.uint8)
    for i in range(1, len(at)):
        if on[i] and on[i - 1]:
            color = tuple(int(c) for c in p.rgb[i])
            cv2.line(canvas, at[i - 1], at[i], color, 3, cv2.LINE_AA, shift=3)
    return canvas
