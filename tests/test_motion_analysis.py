"""Optional analysis stays a read-only parallel capability across RPC assembly."""
from dataclasses import replace
import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from adapter.common.motion_analysis import CuroboPlanner
from adapter.common.mujoco_model import export_robot
from tests.devices import ActionsDouble
from disproof_rua.client import decode, encode
from disproof_rua.robot import Feasibility, Grasping, Motion, GripperMotion, Placing, Robot
from disproof_rua.robot.actions import MotionAnalysis
from disproof_rua.server import Episode, assemble_connection
from disproof_rua.types import AdapterSetup, Object, OperationStopped, Pose, Region, RobotSpec
from disproof_rua.robot import artifacts
from devices import make_episode
from test_session import attached


class AnalyzedRobot(Feasibility, Motion, GripperMotion, Grasping, Placing, Robot):
    pass


class AnalyzedActions(ActionsDouble, MotionAnalysis):
    def analyze_motion(self, targets, points, *, effector, carried=None, contact=None, opening=None) -> dict:
        self.query = dict(targets=targets, points=points, effector=effector, carried=carried,
                          contact=contact, opening=opening)
        return {'status': 'found'}


def test_analysis_transports_poses_and_body_estimates_without_control():
    actions = AnalyzedActions()
    robot = AnalyzedRobot.initialize(actions, effectors={'arm': .08})
    body = Object(measurement=Region(0, actions.state.pose, (.05, .05, .1)))
    frame = replace(actions.frame, depth=np.where(np.indices((32, 32))[0] == 0, np.nan, .3))
    before = actions.state
    assert robot.check_motion(before.pose, via=[before.pose], frames=[frame],
                              carried=body, opening=.5)['status'] == 'found'
    assert actions.state == before and not actions.commands
    assert np.isfinite(actions.query['points']).all()
    assert len(actions.query['points']) == 31 * 32
    assert actions.query['carried'] == body.region
    assert actions.query['opening'] == .5
    transported = decode(encode(actions.query))
    assert transported['targets'] == [before.pose, before.pose]
    assert transported['carried'] == body.region


def test_analysis_does_not_consume_episode_action_budget():
    actions = AnalyzedActions()
    setup = AdapterSetup(RobotSpec(AnalyzedRobot, actions, {'effectors': {'arm': .08}}), {})
    episode = Episode(assemble_connection(setup), max_actions=1)
    for _ in range(2):
        reply = episode.action('robot', 'analyze_motion', ([actions.state.pose], np.empty((0, 3))), {'effector': 'arm'})
        assert reply['error'] is None
    assert episode.action_count == 0
    episode.close()


def test_invalid_route_is_rejected_before_hardware_access():
    robot = AnalyzedRobot.initialize(AnalyzedActions(), effectors={'arm': .08})
    with pytest.raises(ValueError, match='one to eight'):
        robot.check_motion(Pose((0, 0, 0), (0, 0, 0, 1)), via=[robot.home['arm']] * 8)


def test_optional_analysis_failure_leaves_robot_control_available(monkeypatch):
    actions = AnalyzedActions()
    episode = Episode(assemble_connection(AdapterSetup(
        RobotSpec(AnalyzedRobot, actions, {'effectors': {'arm': .08}}), {})))

    def unavailable(*args, **kwargs) -> dict:
        raise OperationStopped('unknown', 'Worker unavailable')

    monkeypatch.setattr(actions, 'analyze_motion', unavailable)
    reply = episode.action('robot', 'analyze_motion', ([actions.state.pose], np.empty((0, 3))), {'effector': 'arm'})
    assert reply['error']['type'] == 'operation'
    assert episode.connection.error is None and episode.action_count == 0
    assert episode.action('robot', 'set_gripper', (1.,), {'effector': 'arm'})['error'] is None
    episode.close()


def test_candidate_history_distinguishes_read_only_calls_from_failed_control(case, tmp_path, monkeypatch):
    actions = AnalyzedActions()
    episode = make_episode(case, actions, robot_type=AnalyzedRobot)
    try:
        connection = attached(episode, monkeypatch)
        target = actions.state.pose
        path = tmp_path / 'candidate.json'
        artifacts.save_artifact(path, {'candidates': [dict(candidate_id='C0',
            target=target, pregrasp=target, effector='arm')]}, kind='grasp_proposals')
        candidate = artifacts.load_grasp_candidate(path, 'C0')
        connection.cameras['scene'].observe(save_path=str(tmp_path / 'view'))
        connection.robot.actions.read_tcp(effector='arm')
        connection.robot.actions.read_gripper(effector='arm')
        report = connection.robot.check_motion(target, opening=.5, candidate=candidate)
        assert report == {'status': 'found'} and actions.query['opening'] == .5
        assert episode.action_count == 0 and actions.observations == 1
        history = artifacts.load_grasp_candidate(path, 'C0')['history']
        assert 'found' in history and 'physical control' not in history
        actions.fail_motion = True
        # Even a rejected command with unchanged measured pose can affect state.
        result = connection.robot.actions.move_tcp(target, effector='arm')
        assert not result.success and actions.state.pose == target
        assert episode.action_count == 1
        history = artifacts.load_grasp_candidate(path, 'C0')['history']
        assert 'Physical control issued' in history and 'later physical control issued' in history
        assert actions.observations == 1  # Loading/history never captures another image.
    finally:
        episode.close()


@pytest.mark.parametrize('points', [(), [], np.empty((0, 3)), ((.1, .2, .3),), np.array([[.1, .2, .3]])])
def test_worker_serializes_array_and_sequence_point_clouds(points):
    pose = Pose((0., 0., .3), (0., 0., 0., 1.))
    worker = object.__new__(CuroboPlanner)
    worker.read_state = lambda: {'joints': {}, 'tcp': {}}
    worker.request = lambda payload: payload

    query = worker.analyze([pose], points, carried=None, contact=None)
    assert query['points'] == np.asarray(points).tolist()
    assert json.loads(json.dumps(query)) == query


@pytest.mark.parametrize('effector', ['left', 'right'])
@pytest.mark.parametrize('opening', [None, 0., .25, .5, .75, 1.])
def test_worker_applies_intended_opening_only_to_the_selected_hand(effector, opening):
    measured = {f'{hand}_finger{side}': .01 if hand == 'left' else .03
                for hand in ['left', 'right'] for side in [1, 2]}
    pose = Pose((0., 0., .3), (0., 0., 0., 1.))
    worker = object.__new__(CuroboPlanner)
    worker.finger_positions = {name: [0., .044] for name in measured}
    worker.description = {'tcp_bindings': {hand: {'finger_joints': [f'{hand}_finger1', f'{hand}_finger2']}
                                           for hand in ['left', 'right']}}
    worker.read_state = lambda: {'joints': measured.copy(), 'tcp': {}}
    worker.request = lambda payload: payload

    query = worker.analyze([pose], np.empty((0, 3)), carried=None, contact=None, opening=opening, effector=effector)
    assert query['joints'] == measured  # Current state remains the FK/depth reference.
    if opening is None:
        assert query['gripper_joints'] is None
    else:
        assert query['gripper_joints'] == {f'{effector}_finger{side}': pytest.approx(.044 * opening)
                                           for side in [1, 2]}
    assert measured['left_finger1'] == .01 and measured['right_finger1'] == .03


def test_worker_passes_exact_named_joint_samples_and_explicit_geometry():
    worker = object.__new__(CuroboPlanner)
    worker.read_state = lambda: {'joints': {'right_j1': .2, 'left_j1': 0.}}
    worker.request = lambda payload: payload

    goal = Pose((.2, 0., .3), (0., 0., 0., 1.))
    obstacle = Region(0, Pose((.4, .1, .2), (0., 0., 0., 1.)), (.2, .2, .1))
    points = np.array([[.4, .1, .25]])
    path = [{'right_j1': .24}, {'right_j1': .25}]
    scenes = {'right': {'contact': obstacle, 'carried': None}}
    query = worker.plan({'right': goal}, points, execution_scenes=scenes, obstacles=(obstacle,))
    checked = worker.check_joint_path(path, points, execution_scenes=scenes, obstacles=(obstacle,))
    assert query['joints'] == checked['joints'] == {'left_j1': 0., 'right_j1': .2}
    assert checked['joint_path'] == path
    assert query['execution_scenes'] == checked['execution_scenes']
    assert checked['execution_scenes']['right']['contact'] == checked['obstacles'][0]
    assert query['plan']['right']['position'] == list(goal.position)


def test_worker_requests_and_decodes_forward_kinematics_in_sample_order():
    worker = object.__new__(CuroboPlanner)
    samples = [{'left_j1': 0.}, {'left_j1': .2}]

    def request(query):
        assert query == {'fk_samples': samples, 'links': ['left_tip']}
        return {'poses': [{'left_tip': {'position': [sample['left_j1'], 0., .3],
                                        'quaternion': [0., 0., 0., 1.]}}
                          for sample in samples]}

    worker.request = request
    assert worker.fk_samples(samples, ['left_tip']) == [
        {'left_tip': Pose((0., 0., .3), (0., 0., 0., 1.))},
        {'left_tip': Pose((.2, 0., .3), (0., 0., 0., 1.))},
    ]


def test_compiled_robot_export_preserves_nonzero_joint_reference_and_excludes_scene(tmp_path):
    mujoco = pytest.importorskip('mujoco')
    robot = """<body name="mount" pos="0.4 -0.2 0.5">
      <body name="arm" pos="0 0.1 0" euler="0 0 25">
        <joint name="hinge" type="hinge" axis="0 1 0" pos="0.04 0 0" ref="20" range="-75 75"/>
        <geom name="hardware" type="box" pos="0.06 0 0" size="0.02 0.03 0.04"/>
        <site name="tcp" pos="0.11 0.01 0"/>
      </body></body>"""
    native = mujoco.MjModel.from_xml_string(
        f'<mujoco><worldbody>{robot}<body name="task_object"><geom type="sphere" size=".01"/></body></worldbody></mujoco>')

    class Model:
        def __getattr__(self, name):
            return getattr(native, name)

        def body_name2id(self, name):
            return native.body(name).id

        def joint_id2name(self, index):
            return native.joint(index).name

    path, joints = export_robot(Model(), f'<mujoco><worldbody>{robot}</worldbody></mujoco>', tmp_path)
    model = ET.parse(path)
    assert joints == ['hinge']
    assert model.find("link[@name='task_object']") is None
    assert model.find("link[@name='arm']/collision/geometry/box") is not None

    world = np.zeros(3)
    orientation = Rotation.identity()
    child_joints = {joint.find('child').attrib['link']: joint for joint in model.findall('joint')}
    chain, child = [], 'arm'
    while child in child_joints:
        joint = child_joints[child]
        chain.append(joint)
        child = joint.find('parent').attrib['link']

    q = -.32
    for joint in reversed(chain):
        origin = joint.find('origin')
        world += orientation.apply(np.fromstring(origin.attrib['xyz'], sep=' '))
        if 'rpy' in origin.attrib:
            orientation *= Rotation.from_euler('xyz', np.fromstring(origin.attrib['rpy'], sep=' '))
        if joint.get('type') == 'revolute':
            orientation *= Rotation.from_rotvec(q * np.fromstring(joint.find('axis').attrib['xyz'], sep=' '))
    data = mujoco.MjData(native)
    data.qpos[0] = q
    mujoco.mj_forward(native, data)
    np.testing.assert_allclose(world + orientation.apply([.11, .01, 0.]), data.site('tcp').xpos, atol=1e-8)
