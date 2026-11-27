"""Observed execution context stays explicit, typed, and independent of physics time."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from adapter.robodojo.binding import RoboDojoRobot, RoboDojoRobotActions
from tests.devices import ActionsDouble
from test_robodojo_adapter import _Task, hardware_urdf
from test_session import attached
from unicraft import connect
from unicraft.robot import Grasping, GripperMotion, Motion, MotionScene, Placing, Robot
from unicraft.robot.actions import ExecutionScene
from unicraft.server import Episode, assemble_connection
from unicraft.types import AdapterSetup, GripperState, Object, Pose, Region, RobotSpec


class SceneRobot(MotionScene, Motion, GripperMotion, Grasping, Placing, Robot):
    pass


class SceneActions(ActionsDouble, ExecutionScene):
    def __init__(self):
        super().__init__()
        self.scene = {'carried': None, 'contact': None}
        self.scene_changes = []
        self.scene_during_moves = []

    def set_motion_scene(self, *, effector, carried=None, contact=None) -> dict:
        self.scene = {'carried': carried, 'contact': contact}
        self.scene_changes.append(dict(self.scene))
        return {'status': 'configured', **self.scene}

    def read_motion_scene(self, *, effector) -> dict:
        return dict(self.scene)

    def move_tcp(self, target, **kwargs):
        self.scene_during_moves.append(dict(self.scene))
        return super().move_tcp(target, **kwargs)

    def set_gripper(self, opening, **kwargs):
        result = super().set_gripper(opening, **kwargs)
        self.state = replace(self.state, gripper=GripperState(opening, .02 if opening == 0 else .08, opening == 0))
        return replace(result, value=self.state.gripper)


def test_context_round_trip_across_clients_spends_no_actions_or_native_steps(monkeypatch):
    actions = SceneActions()
    episode = Episode(assemble_connection(AdapterSetup(RobotSpec(SceneRobot, actions,
        {'effectors': {'arm': .08}}), {})))
    body = Region(7, Pose((.1, .2, .3), (0, 0, 0, 1)), (.04, .05, .06))
    try:
        first = attached(episode, monkeypatch)
        assert first.robot.set_motion_scene(carried=body)['status'] == 'configured'
        second = connect()
        assert second.robot.read_motion_scene()['carried'] == body
        assert episode.action_count == 0 and not actions.commands
    finally:
        episode.close()


def test_grasp_passes_contact_without_claiming_a_partial_patch_is_the_whole_load():
    actions = SceneActions()
    robot = SceneRobot.initialize(actions, effectors={'arm': .08})
    selected = Object(measurement=Region(3, Pose((.03, .02, .3), (0, 0, 0, 1)), (.02, .02, .03)))
    assert robot.pick(selected).success
    assert actions.scene_changes[0] == {'carried': None, 'contact': selected.region}
    assert actions.scene_changes[-1] == {'carried': None, 'contact': None}
    assert actions.scene_during_moves[-1]['carried'] is None


def test_placement_preserves_attachment_and_sets_only_observed_support_contact():
    actions = SceneActions()
    robot = SceneRobot.initialize(actions, effectors={'arm': .08})
    body = Region(2, Pose((.0, .0, .3), (0, 0, 0, 1)), (.02, .02, .03))
    support = Object(measurement=Region(4, Pose((.1, .1, .2), (0, 0, 0, 1)), (.1, .1, .02)))
    actions.scene['carried'] = body
    actions.state = replace(actions.state, gripper=GripperState(.2, .02, True))
    robot.place(support)
    assert actions.scene_changes[0] == {'carried': body, 'contact': support.region}
    assert actions.scene_changes[-1] == {'carried': None, 'contact': support.region}


def held_native_actions():
    task = _Task()
    task.native_env.robot_manager.jaws['left'] = np.array([.015, .015])
    actions = RoboDojoRobotActions(task)
    mock_holding(actions, lambda: True)
    return task, actions


def mock_holding(actions, holding):
    read_gripper = RoboDojoRobotActions.read_gripper
    actions.read_gripper = lambda **kwargs: replace(read_gripper(actions, **kwargs), holding=holding())


def test_robodojo_rejects_carried_geometry_when_holding_is_unmeasured():
    task = _Task()
    actions = RoboDojoRobotActions(task)
    body = Region(4, actions.read_tcp(effector='left'), (.03, .04, .05))
    result = actions.set_motion_scene(effector='left', carried=body)

    assert result['status'] == 'unknown'
    assert actions.read_motion_scene(effector='left')['carried'] is None
    assert task.steps == 0


def test_attachment_follows_measured_tcp_translation_without_native_ticks():
    task, actions = held_native_actions()
    body = Region(4, Pose((.12, .21, .4), (0, 0, 0, 1)), (.03, .04, .05))
    assert actions.set_motion_scene(effector='left', carried=body)['status'] == 'configured'
    task.native_env.robot_manager.poses['left'][0] += .05
    measured = actions.read_motion_scene(effector='left')['carried']
    assert measured.pose.position == pytest.approx((.17, .21, .4))
    assert measured.extent == body.extent and measured.sequence == 4
    assert task.steps == 0


def test_lost_load_stops_before_planning_and_clears_only_its_attachment():
    task, actions = held_native_actions()
    tcp = actions.read_tcp(effector='left')
    body = Region(4, tcp, (.03, .04, .05))
    actions.set_motion_scene(effector='left', carried=body)
    mock_holding(actions, lambda: False)
    result = actions.move_tcp(Pose((tcp.position[0]+.2, *tcp.position[1:]), tcp.quaternion), effector='left')
    assert not result.success and 'contact is no longer confirmed' in result.message
    assert task.steps == 0 and not task.native_env.robot_manager.plans
    assert actions.read_motion_scene(effector='left')['carried'] is None


def test_loss_during_native_path_stops_tail_without_retry_or_release():
    task, actions = held_native_actions()
    tcp = actions.read_tcp(effector='left')
    actions.set_motion_scene(effector='left', carried=Region(1, tcp, (.02, .02, .03)))
    mock_holding(actions, lambda: task.steps == 0)
    result = actions.move_tcp(Pose((tcp.position[0]+.2, *tcp.position[1:]), tcp.quaternion), effector='left')
    assert not result.success and 'load contact was lost' in result.message
    assert task.steps == 1
    assert actions.commanded_openings['left'] < .95


def test_opening_discards_released_load_without_changing_contact_region():
    task, actions = held_native_actions()
    tcp = actions.read_tcp(effector='left')
    region = Region(1, tcp, (.02, .02, .03))
    actions.set_motion_scene(effector='left', carried=region, contact=region)
    assert actions.set_gripper(1, effector='left').success
    scene = actions.read_motion_scene(effector='left')
    assert scene['carried'] is None and scene['contact'] == region


def test_unbound_load_reports_unknown_clearance_without_adding_a_native_motion_gate():
    task = _Task()
    task.native_env.robot_manager.jaws['left'] = np.array([.015, .015])
    actions = RoboDojoRobotActions(task)
    seen = []
    def uncertain(path, **kwargs):
        seen.append(kwargs)
        return {'status': 'unknown', 'scope': {'environment_checked': False}}
    actions.execution_guard = SimpleNamespace(check=uncertain)
    tcp = actions.read_tcp(effector='left')
    result = actions.move_tcp(Pose((tcp.position[0]+.2, *tcp.position[1:]), tcp.quaternion), effector='left')
    assert result.success and 'clearance is unconfirmed' in result.message
    assert task.steps > 0 and seen[0]['unbound_effectors'] == ['left']


def test_open_jaws_do_not_disable_environment_checks_without_a_holding_signal():
    task = _Task()
    actions = RoboDojoRobotActions(task)

    def check(path, *, scenes, unbound_effectors):
        assert not unbound_effectors
        return {'status': 'clear'}

    actions.execution_guard = SimpleNamespace(check=check)
    tcp = actions.read_tcp(effector='left')
    result = actions.move_tcp(Pose((tcp.position[0]+.2, *tcp.position[1:]), tcp.quaternion), effector='left')
    assert result.success and task.steps > 0


def test_unbound_load_does_not_disable_known_robot_self_collision_veto():
    task, actions = held_native_actions()
    actions.execution_guard = SimpleNamespace(check=lambda *a, **kw: {'status': 'collision', 'collision': {'kind': 'self'}})
    tcp = actions.read_tcp(effector='left')
    result = actions.move_tcp(Pose((tcp.position[0]+.2, *tcp.position[1:]), tcp.quaternion), effector='left')
    assert not result.success and task.steps == 0
