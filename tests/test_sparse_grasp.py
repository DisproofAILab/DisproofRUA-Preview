from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from devices import ActionsDouble, DeviceRobot
from disproof_rua.robot.actions import MotionAnalysis
from disproof_rua.types import GripperState, Pose, Result


class PlannedGripper(ActionsDouble, MotionAnalysis):
    def __init__(self, previews):
        super().__init__()
        self.previews = iter(previews)
        self.targets = []

    def analyze_motion(self, targets, points, *, effector, carried=None, contact=None, opening=None):
        assert points.shape == (0, 3)
        self.targets.append(targets)
        self.commands.append(('preview', {'opening': opening, 'contact': contact}))
        response = next(self.previews)
        if isinstance(response, int):
            return {'status': 'found', 'sample_period_s': .04,
                    'stages': [{'status': 'clear', 'samples': response} for _ in targets]}
        return response

    def set_gripper(self, opening, *, effector, duration_s=.8, tolerance=.05):
        super().set_gripper(opening, effector=effector, duration_s=duration_s, tolerance=tolerance)
        gripper = GripperState(commanded_opening=opening)
        self.state = replace(self.state, gripper=gripper)
        return Result('unknown', 'Only a gripper command echo', gripper, command_accepted=True)


def grasp(actions, **options):
    robot = DeviceRobot.initialize(actions, effectors={'arm': .08})
    return robot, robot.grasp_at((.1, .2, .3), approach=(0, 0, -1),
                                 closing_axes=((1, 0, 0), (-1, 0, 0)), span_m=.03, **options)


def test_checks_candidates_before_opening_and_keeps_signed_axis():
    actions = PlannedGripper([{'status': 'not_found', 'reason': 'workspace'}, 5])
    robot, result = grasp(actions, probe_lift_m=.02, step_budget=80)

    assert [name for name, _ in actions.commands] == ['preview', 'preview', 'set_gripper',
                                                     'move_tcp', 'move_tcp', 'set_gripper', 'move_tcp']
    assert result.status == 'unknown' and result.value['stage'] == 'probe_lift'
    assert result.value['selected_candidate'] == 1
    assert result.value['candidates'][1]['estimated_steps'] == 55
    assert Rotation.from_quat(actions.targets[1][1].quaternion).as_matrix()[:, 0] == pytest.approx((-1, 0, 0))
    assert actions.state.pose.position == pytest.approx((.1, .2, .32))
    before = result.value['before_lift']
    assert robot.verify_grasp(before, (.1, .2, .3), (.1, .2, .32)).success
    assert robot.verify_grasp(before, (.1, .2, .3), (.1, .2, .3)).status == 'failure'
    assert robot.verify_grasp(before, (.1, .2, .3), None).status == 'unknown'
    assert robot.verify_grasp(actions.state.pose, (.1, .2, .3), (.1, .2, .3)).status == 'unknown'


@pytest.mark.parametrize(('previews', 'budget', 'stage', 'status'), [
    ([{'status': 'not_found'}] * 2, 100, 'planning', 'failure'),
    ([{'status': 'found', 'stages': []}] * 2, 100, 'planning', 'unknown'),
    ([5, 8], 45, 'budget', 'failure'),
])
def test_rejected_routes_do_not_act(previews, budget, stage, status):
    actions = PlannedGripper(previews)
    _, result = grasp(actions, step_budget=budget)
    assert result.status == status and result.value['stage'] == stage
    assert [name for name, _ in actions.commands] == ['preview', 'preview']


def test_visual_following_cannot_override_measured_empty_hand():
    actions = PlannedGripper([])
    robot = DeviceRobot.initialize(actions, effectors={'arm': .08})
    pose = actions.state.pose
    actions.state = replace(actions.state, pose=Pose((0., 0., .42), pose.quaternion),
                            gripper=GripperState(holding=False))
    result = robot.verify_grasp(pose, (0., 0., .4), (0., 0., .42))
    assert result.status == 'failure'
    assert np.isclose(result.value['landmark_error_m'], 0.)
