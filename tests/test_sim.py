import mujoco
import numpy as np
import pytest

from still_an_artist.babble import rollout
from still_an_artist.sim import WORKSPACE, Arm, Camera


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


def test_rollout_is_repeatable_and_actions_replay(arm):
    a, b = rollout(arm, 3, 20), rollout(arm, 3, 20)
    assert len(a["image"]) == 21 and len(a["action"]) == 20
    for k in a:
        assert np.array_equal(a[k], b[k])
    assert np.allclose(np.diff(a["command"], axis=0), a["action"], atol=1e-6)
