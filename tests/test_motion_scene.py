"""Observed execution context stays explicit, typed, and independent of physics time."""
from dataclasses import replace

from tests.devices import ActionsDouble
from test_session import attached
from disproof_rua import connect
from disproof_rua.robot import Grasping, GripperMotion, Motion, MotionScene, Placing, Robot
from disproof_rua.robot.actions import ExecutionScene
from disproof_rua.server import Episode, assemble_connection
from disproof_rua.types import AdapterSetup, GripperState, Object, Pose, Region, RobotSpec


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
