"""Support adjustment preserves measured state, home references and RPC types."""
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from unicraft.client import decode, encode
from unicraft.robot import Elevation, Motion, GripperMotion, Navigation, Robot
from unicraft.robot.actions import BaseMotion, ElevationControl
from unicraft.types import ElevationState, GripperState, Pose, Result
from devices import ActionsDouble


class ElevatedRobot(Elevation, Motion, GripperMotion, Navigation, Robot):
    pass


class ElevatedActions(ActionsDouble, BaseMotion, ElevationControl):
    def __init__(self):
        super().__init__(False)
        self.height = .1
        self.lose_contact = False

    def read_elevation(self) -> ElevationState:
        return ElevationState(self.height, (0., .4))

    def move_elevation(self, height_m, *, timeout_s=8., tolerance_m=.005) -> Result:
        self.commands.append(('move_elevation', height_m))
        p = self.state.pose
        grip = replace(self.state.gripper, holding=False) if self.lose_contact else self.state.gripper
        self.state = replace(self.state, pose=Pose((*p.position[:2], p.position[2] + height_m - self.height),
                                                  p.quaternion), gripper=grip)
        self.height = height_m
        return Result('success', value=self.read_elevation())

    def read_base(self) -> Pose:
        return Pose((0., 0., .7 + self.height), (0., 0., 0., 1.))

    def move_base(self, target, *, timeout_s=20.) -> Result:
        return Result('success', value=self.read_base())


def test_elevation_state_and_feedback_cross_wire_without_losing_types():
    actions = ElevatedActions()
    robot = ElevatedRobot.initialize(actions, effectors={'arm': .08})
    feedback = robot.adjust_height(.25)
    state, result = decode(json.loads(json.dumps(encode((robot._read_state(), feedback)))))
    assert state.elevation == ElevationState(.25, (0., .4))
    assert result.success and result.value['elevation'] == state.elevation
    assert result.value['effectors']['arm'].pose == actions.state.pose
    assert result.value['height_change_m'] == pytest.approx(.15)
    assert result.value['remaining_height_error_m'] == pytest.approx(0.)
    assert result.value['tcp_displacement_m']['arm'] == pytest.approx((0., 0., .15))


@pytest.mark.parametrize('height', [-.01, .41, float('nan')])
def test_invalid_height_does_not_command_the_device(height):
    actions = ElevatedActions()
    robot = ElevatedRobot.initialize(actions, effectors={'arm': .08})
    assert not robot.adjust_height(height).success
    assert not actions.commands


def test_reached_height_with_lost_grip_is_reported_as_incomplete_manipulation():
    actions = ElevatedActions()
    actions.state = replace(actions.state, gripper=GripperState(0., .02, True))
    actions.lose_contact = True
    robot = ElevatedRobot.initialize(actions, effectors={'arm': .08})
    result = robot.adjust_height(.25)
    assert result.status == 'failure' and result.value['contact_lost'] == ['arm']
    assert result.value['elevation'].height_m == .25


def test_already_reached_height_does_not_consume_another_physical_action():
    actions = ElevatedActions()
    robot = ElevatedRobot.initialize(actions, effectors={'arm': .08})
    result = robot.adjust_height(actions.height)
    assert result.success
    assert result.value['height_change_m'] == 0.
    assert result.value['tcp_displacement_m']['arm'] == (0., 0., 0.)
    assert not actions.commands


def test_home_follows_support_without_mutating_initial_world_home():
    actions = ElevatedActions()
    robot = ElevatedRobot.initialize(actions, effectors={'arm': .08})
    initial_home = robot.home['arm']
    assert robot.adjust_height(.3).success
    assert robot.return_home().success
    assert actions.state.pose.position[2] == pytest.approx(initial_home.position[2] + .2)
    assert robot.home['arm'] == initial_home


@pytest.mark.parametrize('reaches_target', [True, False])
def test_native_elevation_checks_the_last_permitted_step(reaches_target):
    pytest.importorskip('robocasa')
    from adapter.robocasa.binding import RoboCasaRobotActions

    height = 0.
    steps = 0

    def step(**kwargs):
        nonlocal height, steps
        steps += 1
        height = .1 if reaches_target else .02

    arm = SimpleNamespace(update=lambda **kwargs: None,
                          set_goal_update_mode=lambda mode: None,
                          set_goal=lambda goal: None)
    actions = SimpleNamespace(
        read_elevation=lambda: ElevationState(height, (0., .34)),
        native_env=SimpleNamespace(control_freq=20, sim=SimpleNamespace(
            data=SimpleNamespace(get_joint_qvel=lambda name: 0.))),
        controller=SimpleNamespace(update_state=lambda: None),
        arm_controller=arm, torso_joint='support', _step=step)
    result = RoboCasaRobotActions.move_elevation(actions, .1, timeout_s=.05)
    assert steps == 1
    assert result.success is reaches_target
    assert result.value.height_m == height
    assert actions.elevation_target_m == (.1 if reaches_target else .02)
