import mujoco
import numpy as np
import pytest

from still_an_artist.babble import rollout
from still_an_artist.sim import AROUND_SHEET, HOME, JOINTS, WORKSPACE, Arm, Camera, in_workspace


@pytest.fixture(scope="module")
def arm():
    a = Arm()
    yield a
    a.close()


def red(image):
    r, g, b = np.moveaxis(image.astype(int), -1, 0)
    return (r > 150) & (g < 80) & (b < 80)


def test_hand_marker_is_not_in_the_camera_image(arm):
    arm.reset()
    assert not red(arm.render()).any()
    # ...and the check would catch it: turn the red axis back on.
    axis = arm.model.geom("ee_x_axis").id
    arm.model.geom_rgba[axis] = [1, 0, 0, 1]
    assert red(arm.render()).any()
    arm.model.geom_rgba[axis] = 0


def test_projection_matches_the_rendered_image(arm):
    arm.reset()
    arm.render()
    scene = arm._renderer.scene
    mujoco.mjv_initGeom(
        scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.full(3, 0.012),
        arm.pen + 0.05 * arm.camera.frame()[2],  # nearer the camera, so nothing hides it
        np.eye(3).ravel(), np.array([1, 0, 0, 1], np.float32),
    )
    drawn = arm.camera.project(scene.geoms[scene.ngeom].pos) * 224
    scene.ngeom += 1
    ys, xs = np.nonzero(red(arm._renderer.render()))
    assert np.allclose([xs.mean() + 0.5, ys.mean() + 0.5], drawn, atol=1.5)


def test_camera_sees_the_whole_workspace():
    corners = np.stack(np.meshgrid(*WORKSPACE.T), -1).reshape(-1, 3)
    uv = Camera().project(corners)
    assert uv.min() > 0 and uv.max() < 1


def test_movement_can_stay_near_the_sheet(arm):
    wide = np.concatenate([rollout(arm, i, 40)["pen"] for i in range(3)])
    near = np.concatenate([rollout(arm, i, 40, box=AROUND_SHEET)["pen"] for i in range(3)])
    assert in_workspace(near, AROUND_SHEET).mean() > 3 * in_workspace(wide, AROUND_SHEET).mean()


def test_rollout_is_repeatable_and_actions_replay(arm):
    a, b = rollout(arm, 3, 20), rollout(arm, 3, 20)
    assert len(a["image"]) == 21 and len(a["action"]) == 20
    for k in a:
        assert np.array_equal(a[k], b[k])
    assert np.allclose(np.diff(a["command"], axis=0), a["action"], atol=1e-6)


@pytest.mark.parametrize("joint, angle", [
    ("Elbow", 1.68), ("Elbow", 0.74), ("Rotation", 0.2), ("Pitch", -1.9), ("Wrist_Pitch", 0.5),
    ("Wrist_Roll", 0.4),
])
def test_a_jammed_joint_ignores_its_commands_and_nothing_else_does(joint, angle):
    healthy, jammed, j = Arm(), Arm(jam=angle, joint=joint), JOINTS.index(joint)
    rng = np.random.default_rng(0)
    for _ in range(100):
        delta = rng.uniform(-0.1, 0.1, 6)
        healthy.step(delta), jammed.step(delta)
        assert abs(jammed.qpos[j] - angle) < 0.005
        assert np.allclose(healthy.command, jammed.command)  # the robot can't tell from these
    jammed.reset(HOME)  # clear of the table
    assert jammed.qpos[j] == angle
    move = np.full(6, 0.02)
    move[j] = 0.05 * (1 if HOME[j] >= angle else -1)  # away from where it is stuck
    for step in range(20):
        jammed.step(move * (step < 10))
    gap = np.abs(jammed.qpos - jammed.command)
    assert np.delete(gap, j).max() < 0.12 < gap[j]  # the other joints still follow theirs


def test_commands_to_the_jammed_joint_do_not_move_the_pen():
    for arm, moves in ((Arm(), True), (Arm(jam=1.0), False)):
        pens = []
        for turn in (0.1, 0.0):
            arm.reset()
            for _ in range(5):
                arm.step(np.eye(6)[JOINTS.index("Elbow")] * turn)
            pens.append(arm.pen)
        assert (np.linalg.norm(pens[0] - pens[1]) > 0.02) == moves


def test_a_joint_can_jam_where_it_is_during_a_run():
    arm, elbow = Arm(), JOINTS.index("Elbow")
    for _ in range(10):
        arm.step(np.eye(6)[elbow] * 0.05)
    at, pen = arm.qpos[elbow], arm.pen
    assert at > HOME[elbow] + 0.3
    arm.lock("Elbow")
    assert np.allclose(arm.pen, pen, atol=1e-3)
    for _ in range(10):
        arm.step(np.eye(6)[elbow] * -0.1)
    assert abs(arm.qpos[elbow] - at) < 0.005
