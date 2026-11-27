"""Hardware interfaces, plain results and sensor value contracts."""
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from unicraft.client import decode, encode
from unicraft.types import AdapterSetup, RobotSpec, Pose, Result, TaskResult, GripperState
from unicraft.server import assemble_connection
from unicraft.utils import public_value
from unicraft.robot.actions import CartesianMotion, GripperControl
from unicraft.camera.library import point_cloud
from unicraft.robot import Robot
from devices import DeviceRobot


def test_result_serializes_operation_evidence():
    result = Result('unknown', 'Inspect placement', {'opening': .3})
    assert not result.success
    assert public_value(result) == {'status': 'unknown', 'success': False,
                                   'message': 'Inspect placement', 'value': {'opening': .3}}
    with pytest.raises(ValueError):
        Result('accepted')  # type: ignore[arg-type]


@pytest.mark.parametrize('holding', [None, False, True])
def test_gripper_feedback_only_shows_measured_holding(holding):
    state = GripperState(.3, .024, holding)
    result = Result('success', value=state)
    expected = {'opening': .3, 'width_m': .024}
    if holding is not None:
        expected['holding'] = holding

    assert public_value(result)['value'] == expected
    assert ('holding=' in repr(result)) == (holding is not None)
    assert decode(encode(result)).value.holding is holding


def test_missing_required_hardware_methods_prevents_instantiation():
    class Incomplete(CartesianMotion):
        def read_tcp(self, *, effector: str) -> Pose:
            return Pose((0., 0., .4), (0., 0., 0., 1.))
    with pytest.raises(TypeError, match='abstract'):
        Incomplete()  # type: ignore[abstract]


@pytest.mark.parametrize('robot_type', [Robot, DeviceRobot])
def test_assembly_rejects_incompatible_robot_actions(robot_type):
    with pytest.raises(TypeError, match='requires CartesianMotion'):
        assemble_connection(AdapterSetup(RobotSpec(robot_type, object(), {'effectors': {'arm': .08}})))


@pytest.mark.parametrize('robot_type', [Robot, DeviceRobot])
def test_assembly_checks_all_robot_interfaces_before_reading_hardware(robot_type):
    class MotionOnly(CartesianMotion):
        def move_tcp(self, target, **kwargs) -> Result:
            return Result('success')

        def read_tcp(self, *, effector) -> Pose:
            raise AssertionError('Hardware must not be read before interface validation')

    with pytest.raises(TypeError, match='requires GripperControl'):
        assemble_connection(AdapterSetup(RobotSpec(robot_type, MotionOnly(), {'effectors': {'arm': .08}})))


def test_device_measurements_and_images_stay_immutable(adapter):
    state = adapter.read_gripper(effector='arm')
    with pytest.raises(FrozenInstanceError):
        setattr(state, 'opening', .5)
    with pytest.raises(ValueError):
        adapter.frame.rgb[0, 0] = 0
    with pytest.raises(ValueError):
        adapter.frame.rgb.setflags(write=True)
    coordinates = [0., 0., .4]
    pose = Pose(coordinates, [0., 0., 0., 1.])  # type: ignore[arg-type]
    coordinates[2] = 9.
    assert pose.position[2] == .4
    with pytest.raises(ValueError):
        GripperState(opening=2.)
    with pytest.raises(TypeError):
        TaskResult('yes')  # type: ignore[arg-type]


def test_depth_projection_uses_calibration(adapter):
    points = point_cloud(adapter.frame)
    assert np.allclose(points[16, 16], [0., 0., .3])
    assert np.allclose(points[16, 17], [.003, 0., .3])
