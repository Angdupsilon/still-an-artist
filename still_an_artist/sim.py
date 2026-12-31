"""The SO-100 arm, its camera, and nothing the camera isn't allowed to see.

Control runs at 10 Hz (50 physics steps per command), like ETH HW4. An action is a
small change to the last joint command, not an absolute target: the Day 61 prototype
found that this is what stops the arm from shaking.
"""

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

SCENE = Path(__file__).resolve().parent.parent / "assets" / "scene.xml"

ARM_JOINTS = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll"]
JOINTS = ARM_JOINTS + ["Jaw"]
HOME = np.array([0.0, -1.57, 1.0, 1.0, 0.0, 0.0])

JAW_CLOSED, JAW_OPEN = 0.0, 1.0
PHYSICS_STEPS = 50  # 0.1 s per command

# Tip of the fixed jaw, in the Fixed_Jaw frame. It doesn't move when the gripper opens,
# so switching the pen on and off doesn't shift the point being drawn.
PEN_POS = (0.0079, -0.1014, 0.0)

# The space the hand works in (m, world frame; the robot faces +x). Drawings go in here.
WORKSPACE = np.array([[0.12, -0.20, 0.04], [0.42, 0.20, 0.42]])

# The middle of the flat sheet of air that drawings go on (m). All 16 x 16 cm of it can be
# reached with a healthy elbow and with one stuck at 0.74, 1.0, 1.3 or 1.68 rad.
SHEET = np.array([0.32, 0.0, 0.23])
AROUND_SHEET = SHEET + np.array([[-0.04, -0.10, -0.10], [0.04, 0.10, 0.10]])


def in_workspace(pen, box=WORKSPACE) -> np.ndarray:
    pen = np.asarray(pen)
    return np.all((pen >= box[0]) & (pen <= box[1]), axis=-1)


@dataclass(frozen=True)
class Camera:
    """In front of the robot, slightly to one side, looking back at it."""

    pos: tuple = (0.85, -0.32, 0.36)
    look_at: tuple = (0.30, 0.0, 0.20)
    fovy: float = 48.0

    def frame(self):
        """MuJoCo camera axes: x right, y up, looking along -z."""
        back = np.subtract(self.pos, self.look_at).astype(float)
        back /= np.linalg.norm(back)
        right = np.cross([0.0, 0.0, 1.0], back)
        right /= np.linalg.norm(right)
        return right, np.cross(back, right), back

    def project(self, points) -> np.ndarray:
        """World points (..., 3) -> image position (..., 2) in [0, 1], x right, y down."""
        right, up, back = self.frame()
        rel = np.asarray(points) - np.asarray(self.pos)
        half = np.tan(np.radians(self.fovy) / 2) * -(rel @ back)
        return np.stack([0.5 + rel @ right / half / 2, 0.5 - rel @ up / half / 2], -1)


def build_model(camera: Camera = Camera()) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(SCENE))
    spec.body("Fixed_Jaw").add_site(name="pen", pos=PEN_POS)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.column_stack(camera.frame()).ravel())
    spec.worldbody.add_camera(name="front", pos=camera.pos, fovy=camera.fovy, quat=quat)
    # The HW4 model draws a coloured axis marker on the hand. Left visible, the reader
    # could just find the marker instead of learning what the arm looks like.
    for name in ("ee_x_axis", "ee_y_axis", "ee_z_axis"):
        spec.geom(name).rgba = [0, 0, 0, 0]
    # A lock on each arm joint, left open until Arm.lock closes it.
    for name in ARM_JOINTS:
        lock = spec.add_equality(name=f"{name}_lock", type=mujoco.mjtEq.mjEQ_JOINT, active=False,
                                 name1=name, objtype=mujoco.mjtObj.mjOBJ_JOINT)
        lock.solref = [0.004, 1.0]  # as stiff as this time step allows
    return spec.compile()


class Arm:
    def __init__(self, camera: Camera = Camera(), image_size: int = 224,
                 jam: float | None = None, joint: str = "Elbow"):
        self.camera = camera
        self.model = build_model(camera)
        self.data = mujoco.MjData(self.model)
        self.low, self.high = self.model.actuator_ctrlrange.T.copy()
        self.image_size = image_size
        self._renderer = None
        self._pen = self.model.site("pen").id
        self.stuck = self.jammed = None  # which joint is locked, and at what angle (rad)
        if jam is not None:
            self.lock(joint, jam)
        self.reset()

    def lock(self, joint: str, angle: float | None = None):
        """Jam one joint, where it is now or at `angle`. Its motor goes limp, so commands to it
        still count as sent but do nothing. Nothing tells the robot."""
        assert self.stuck is None, "one jam per arm"
        j = self.stuck = JOINTS.index(joint)
        self.jammed = float(self.data.qpos[j] if angle is None else angle)
        lock = self.model.equality(f"{joint}_lock").id
        self.model.eq_data[lock, :5] = [self.jammed, 0, 0, 0, 0]
        self.model.eq_active0[lock] = self.data.eq_active[lock] = 1
        self.model.actuator_gainprm[j] = self.model.actuator_biasprm[j] = 0
        self.data.qpos[j], self.data.qvel[j] = self.jammed, 0
        mujoco.mj_forward(self.model, self.data)

    def reset(self, qpos=HOME):
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = qpos
        if self.stuck is not None:
            self.data.qpos[self.stuck] = self.jammed
        self.data.ctrl[:] = np.clip(qpos, self.low, self.high)
        mujoco.mj_forward(self.model, self.data)

    def step(self, delta):
        """Add `delta` (rad, 6 joints) to the last command and hold it for 0.1 s."""
        self.data.ctrl[:] = np.clip(self.data.ctrl + delta, self.low, self.high)
        mujoco.mj_step(self.model, self.data, nstep=PHYSICS_STEPS)

    @property
    def command(self):
        return self.data.ctrl.copy()

    @property
    def qpos(self):
        return self.data.qpos.copy()

    @property
    def pen(self):
        """True pen position (m, world frame): the reader's label and the final scorer."""
        return self.data.site_xpos[self._pen].copy()

    def render(self, size: int | None = None) -> np.ndarray:
        size = size or self.image_size
        if self._renderer is None or self._renderer.width != size:
            self.close()
            self._renderer = mujoco.Renderer(self.model, size, size)
        opt = mujoco.MjvOption()
        opt.sitegroup[:] = 0
        opt.geomgroup[3] = 0  # collision shapes
        self._renderer.update_scene(self.data, camera="front", scene_option=opt)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
