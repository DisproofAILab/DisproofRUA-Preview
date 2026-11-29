"""Optional checks for the LIBERO-PRO adapter."""
from types import SimpleNamespace

import numpy as np
import pytest

from disproof_rua.types import Pose

pytest.importorskip('libero.libero')

from adapter.libero_pro import binding as libero_pro


def robot_actions():
    model = SimpleNamespace(geom_name2id=lambda name: {'left_pad': 1, 'right_pad': 2}[name])
    native_robot = SimpleNamespace(eef_site_id=0, gripper_joints=['left', 'right'],
        gripper=SimpleNamespace(important_geoms={'left_fingerpad': ['left_pad'], 'right_fingerpad': ['right_pad']}))
    return libero_pro.LiberoRobotActions(SimpleNamespace(sim=SimpleNamespace(model=model)), native_robot)


@pytest.mark.parametrize('value', [True, float('nan'), float('inf'), -1, '1'])
def test_libero_rejects_invalid_inputs_before_accessing_hardware(value):
    adapter = robot_actions()
    assert not adapter.set_gripper(value, effector='arm').success
    assert not adapter.move_tcp(Pose((0., 0., .4), (0., 0., 0., 1.)), effector='arm', timeout_s=value).success


def test_libero_rejects_unknown_effector_without_moving():
    adapter = robot_actions()
    assert not adapter.set_gripper(.5, effector='right').success
    assert not adapter.move_tcp(Pose((0., 0., .4), (0., 0., 0., 1.)), effector='right').success


def test_libero_boundary_images_and_live_joints_ignore_step_cache(monkeypatch):
    actions = robot_actions()
    data = SimpleNamespace(site_xpos=np.array([[.1, .2, .3]]), site_xmat=np.eye(3).reshape(1, 9),
                           ncon=0, contact=[], get_joint_qpos=lambda name: .02 if name == 'left' else -.02)
    fresh_rgb = np.array([[[1, 0, 0]] * 2, [[2, 0, 0]] * 2], dtype=np.uint8)
    sim = SimpleNamespace(data=data, forward=lambda: None,
                          render=lambda **kwargs: (fresh_rgb, np.array([[1., 1.], [2., 2.]])))
    actions.native_env.sim = sim
    cameras = libero_pro.LiberoCameraActions(actions.native_env, {'scene': 'camera'}, image_size=2)
    monkeypatch.setattr(libero_pro, 'camera_utils', SimpleNamespace(
        get_real_depth_map=lambda sim, depth: depth,
        get_camera_intrinsic_matrix=lambda *args: np.eye(3), get_camera_extrinsic_matrix=lambda *args: np.eye(4)))
    frame = cameras.capture(camera='scene')
    assert frame.rgb[0, 0, 0] == 2
    assert frame.depth[0, 0] == 2.
    assert actions.read_gripper(effector='arm').width_m == pytest.approx(.04)
