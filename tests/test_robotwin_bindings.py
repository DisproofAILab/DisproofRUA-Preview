"""Multi-hand assembly and collision coordinates must not silently use one hand."""
import json
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from adapter.common.grasp_model import with_grasp_model
from adapter.robotwin.grasp import collision_vertices, hardware_signature
from adapter.robotwin.motion import export_hardware, _native_collisions
from adapter.robotwin.binding import RoboTwinRobotActions
from disproof_rua.robot import GraspProposals
from disproof_rua.types import AdapterSetup, GripperState, RobotSpec
from devices import ActionsDouble, DeviceRobot
from test_grasp_proposals import ModelDevice


def test_two_effector_calibration_exposes_one_shared_grasp_skill(tmp_path):
    actions = ActionsDouble(False)
    setup = AdapterSetup(RobotSpec(DeviceRobot, actions, {'effectors': {'left': .08, 'right': .06}}))
    binding = ModelDevice().read_grasp_geometry(effector='arm')
    data = {'effectors': {'left': binding, 'right': {**binding, 'source': 'distinct right hardware'}}}
    path = tmp_path / 'dual.json'
    path.write_text(json.dumps(data))
    result = with_grasp_model(setup, 'http://127.0.0.1:1', str(path))
    assert issubclass(result.robot.device_type, GraspProposals)
    assert actions.grasp_geometry == data
    assert actions.grasp_geometry['effectors']['right']['source'] == 'distinct right hardware'


def test_missing_hand_fails_during_assembly(tmp_path):
    setup = AdapterSetup(RobotSpec(DeviceRobot, ActionsDouble(False),
                                  {'effectors': {'left': .08, 'right': .08}}))
    path = tmp_path / 'one.json'
    path.write_text(json.dumps({'effectors': {'left': ModelDevice().read_grasp_geometry(effector='arm')}}))
    with pytest.raises(ValueError, match='effectors exactly'):
        with_grasp_model(setup, 'http://127.0.0.1:1', str(path))


def test_mesh_scale_and_local_pose_are_each_applied_once():
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler('z', np.pi / 2).as_matrix()
    matrix[:3, 3] = [.1, .2, .3]
    shape = SimpleNamespace(get_vertices=lambda: np.array([[1., 0., 0.], [0., 1., 0.]]),
                            get_scale=lambda: np.array([.02, .03, .04]),
                            get_local_pose=lambda: SimpleNamespace(to_transformation_matrix=lambda: matrix))
    assert np.allclose(collision_vertices(shape), [[.1, .22, .3], [.07, .2, .3]])


def test_unknown_collision_shape_is_not_silently_replaced_with_an_envelope():
    with pytest.raises(ValueError, match='Unsupported native'):
        collision_vertices(object())


def test_single_hand_file_cannot_silently_configure_two_hands(tmp_path):
    setup = AdapterSetup(RobotSpec(DeviceRobot, ActionsDouble(False),
                                  {'effectors': {'left': .08, 'right': .08}}))
    path = tmp_path / 'single.json'
    path.write_text(json.dumps(ModelDevice().read_grasp_geometry(effector='arm')))
    with pytest.raises(ValueError, match='explicitly named calibration'):
        with_grasp_model(setup, 'http://127.0.0.1:1', str(path))


def test_dual_articulation_export_keeps_names_and_world_poses_separate(tmp_path):
    path = tmp_path / 'native.urdf'
    path.write_text('<robot name="arm"><link name="base"/><link name="tool"/>'
                    '<joint name="slide" type="prismatic"><parent link="base"/>'
                    '<child link="tool"/><axis xyz="1 0 0"/>'
                    '<limit lower="-1" upper="1" effort="1" velocity="1"/></joint></robot>')
    joint = SimpleNamespace(name='slide', get_limits=lambda: np.array([[-1., 1.]]))
    hands = {}
    for arm, x in [('left', -.4), ('right', .4)]:
        pose = SimpleNamespace(p=np.array([x, -.6, .75]), q=np.array([1., 0., 0., 0.]))
        entity = SimpleNamespace(get_active_joints=lambda: [joint], get_qpos=lambda: np.zeros(1),
                                 get_pose=lambda pose=pose: pose,
                                 get_links=lambda: [SimpleNamespace(name=name, get_collision_shapes=lambda: [])
                                                    for name in ['base', 'tool']])
        hands[arm] = {'entity': entity}
    native = SimpleNamespace(left_urdf_path=str(path), right_urdf_path=str(path),
                             left_srdf_path=None, right_srdf_path=None)
    output, entities, indices, groups, limits, disabled = export_hardware(
        SimpleNamespace(hands=hands, native_robot=native), tmp_path)
    tree = ET.fromstring(output.read_text())
    assert len(entities) == 2 and indices == {'left': 0, 'right': 1}
    assert groups == [['r0_slide'], ['r1_slide']]
    assert limits == {'r0_slide': [-1., 1.], 'r1_slide': [-1., 1.]}
    assert {link.attrib['name'] for link in tree.findall('link')} == {
        'disproof_rua_world', 'r0_base', 'r0_tool', 'r1_base', 'r1_tool'}
    assert tree.find("joint[@name='r0_world']/origin").attrib['xyz'] == '-0.4 -0.6 0.75'
    assert tree.find("joint[@name='r1_world']/origin").attrib['xyz'] == '0.4 -0.6 0.75'
    assert disabled == [['r0_base', 'r0_tool'], ['r1_base', 'r1_tool']]


@pytest.mark.parametrize('opening', [0., .25, .5, .75, 1.])
def test_entry_opening_matches_physical_limits_when_native_scale_overshoots(opening):
    actions = object.__new__(RoboTwinRobotActions)
    actions.hands = {'left': {'closed': 0., 'opened': .04}}
    state = {'position': .04, 'commands': []}
    scene = SimpleNamespace(step=lambda: None, get_timestep=lambda: 1.)

    def set_gripper(command, effector, gripper_eps):
        assert effector == 'left' and gripper_eps == 0.
        state['commands'].append(command)
        state['position'] = float(np.clip(-.01 + command * .06, 0., .04))

    actions.native_env = SimpleNamespace(scene=scene, take_action_cnt=0, step_lim=1, eval_success=False,
                                         _update_render=lambda: None, check_success=lambda: False)
    actions.native_robot = SimpleNamespace(left_gripper_scale=[-.01, .05], set_gripper=set_gripper)
    actions.motion_scenes = {}
    actions.read_gripper = lambda **kwargs: GripperState(state['position'] / .04, state['position'], False)
    result = actions.set_gripper(opening, effector='left')
    assert result.success and abs(result.value.opening - opening) < 1e-12
    assert actions.native_env.take_action_cnt == 1
    if opening in (0., 1.):
        assert state['commands'] == [opening]  # Preserve native open/closed task semantics.


def test_calibration_identity_uses_hardware_definition_not_measured_pose_noise(tmp_path):
    path = tmp_path / 'robot.urdf'
    path.write_text('<robot name="known_hardware"/>')
    native = SimpleNamespace(left_urdf_path=str(path), left_global_trans_matrix=np.eye(3),
                             left_delta_matrix=np.eye(3), left_gripper_bias=.12,
                             left_gripper=[(SimpleNamespace(name='jaw1'), 1., 0.),
                                           (SimpleNamespace(name='jaw2'), 1., 0.)])
    hand = {'closed': 0., 'opened': .04, 'native_from_public': np.eye(3)}
    actions = SimpleNamespace(hands={'left': hand}, native_robot=native)
    before = hardware_signature(actions, 'left')
    hand['native_from_public'][0, 1] = 1e-5
    assert hardware_signature(actions, 'left') == before
    native.left_gripper_bias = .13
    assert hardware_signature(actions, 'left') != before


def test_native_convex_pieces_are_not_replaced_by_a_hull_across_their_gap(tmp_path):
    tree = ET.fromstring('<robot><link name="hand"><collision><geometry>'
                         '<mesh filename="original_concave_hand.obj"/></geometry></collision></link></robot>')
    shapes = []
    for x in (-.04, .04):
        matrix = np.eye(4)
        matrix[0, 3] = x
        shapes.append(SimpleNamespace(get_half_size=lambda: np.array([.01, .01, .02]),
            get_local_pose=lambda matrix=matrix: SimpleNamespace(to_transformation_matrix=lambda: matrix)))
    link = SimpleNamespace(name='hand', get_collision_shapes=lambda: shapes)
    _native_collisions(tree, SimpleNamespace(get_links=lambda: [link]), tmp_path, 0)
    collisions = tree.findall('link/collision')
    assert len(collisions) == 2
    for collision in collisions:
        path = Path(collision.find('geometry/mesh').attrib['filename'])
        vertices = np.asarray([[float(value) for value in line.split()[1:]]
                               for line in path.read_text().splitlines() if line.startswith('v ')])
        assert np.isclose(np.ptp(vertices[:, 0]), .02)
