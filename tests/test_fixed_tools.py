"""Fixed tools expose Cartesian motion without inventing jaws or grip sensors."""
import json
from pathlib import Path

import pytest

from unicraft.client import decode, encode
from unicraft.robot import Robot, Motion
from unicraft.robot.actions import CartesianMotion
from unicraft.server import assemble_connection, describe_device
from unicraft.types import AdapterSetup, RobotSpec, Pose, Result


class ToolActions(CartesianMotion):
    def __init__(self):
        self.pose = Pose((0., 0., .5), (0., 0., 0., 1.))
        self.commands = 0

    def read_tcp(self, *, effector):
        return self.pose

    def move_tcp(self, target, *, effector, **kwargs):
        self.pose = target
        self.commands += 1
        return Result('success', value=self.pose)


class ToolRobot(Motion, Robot):
    pass


def test_fixed_tool_motion_has_no_actuated_gripper_or_fabricated_state():
    actions = ToolActions()
    connection = assemble_connection(AdapterSetup(RobotSpec(ToolRobot, actions, {'effectors': {'tool': None}})))
    robot = connection.robot
    assert robot.state.effectors['tool'].gripper is None
    assert robot.max_opening_m == {}
    assert not hasattr(robot, 'set_gripper')
    assert set(describe_device(robot)['actions']) == {'read_tcp', 'move_tcp'}
    assert robot.move_to(Pose((.1, 0., .5), (0., 0., 0., 1.))).success
    assert robot.return_home().success
    restored = decode(json.loads(json.dumps(encode(robot._read_state()))))
    assert restored.effectors['tool'].gripper is None
    assert actions.commands == 2


def test_actuated_gripper_sensor_failure_is_not_reclassified_as_fixed_tool(adapter):
    adapter.read_gripper = lambda **kwargs: None
    with pytest.raises(TypeError, match='requires measured GripperState'):
        Robot.initialize(adapter, effectors={'arm': .08})
