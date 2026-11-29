"""Test device Actions and separate Harness task assembly."""
from dataclasses import replace
from contextlib import ExitStack, contextmanager
import time

import numpy as np

from disproof_rua.server import Episode, assemble_connection
from disproof_rua.types import (
    AdapterSetup, RobotSpec, CameraSpec, CameraFrame, GripperState, Pose, Result, TaskResult
)
from disproof_rua.robot.actions import CartesianMotion, GripperControl
from disproof_rua.robot import ArmState, Robot, Motion, GripperMotion, Grasping, Placing
from disproof_rua.camera.actions import CameraCapture
from disproof_rua.camera import Camera, Observation, RegionMeasurement


class DeviceRobot(Motion, GripperMotion, Grasping, Placing, Robot):
    """Private test hardware assembly using shared public capabilities."""


class DeviceCamera(Observation, RegionMeasurement, Camera):
    """Private test camera assembly using shared public capabilities."""


class ActionsDouble(CartesianMotion, GripperControl, CameraCapture):
    def __init__(self, holding=None):
        self.state = ArmState(Pose((0., 0., .4), (0., 0., 0., 1.)), GripperState(1., .08, holding))
        self.sequence, self.commands = 0, []
        self.camera_names = ('scene', 'wrist')
        self.captured = []
        self.observations = 0
        self.fail_motion = self.crash_motion = False
        self.slow_gripper = False
        self.frame = CameraFrame(np.full((32, 32, 3), 80, dtype=np.uint8),
                                 np.full((32, 32), .3), np.array([[100., 0., 16.], [0., 100., 16.], [0., 0., 1.]]),
                                 np.eye(4), sequence=0)

    def capture(self, *, camera: str) -> CameraFrame:
        assert camera in self.camera_names
        self.observations += 1
        self.captured.append(camera)
        return replace(self.frame, sequence=self.sequence)

    def read_tcp(self, *, effector: str) -> Pose:
        assert effector == 'arm'
        return self.state.pose

    def read_gripper_width(self, *, effector: str, opening: float = 1.) -> float:
        assert effector == 'arm'
        return .08 * opening

    def read_gripper(self, *, effector: str) -> GripperState:
        assert effector == 'arm'
        return self.state.gripper

    def move_tcp(self, target: Pose, *, effector: str, timeout_s: float = 8., position_tolerance_m: float = .01,
                 rotation_tolerance_rad: float = .12, stop_on_stall: bool = False) -> Result:
        inputs = dict(target=target, effector=effector, timeout_s=timeout_s, position_tolerance_m=position_tolerance_m,
                      rotation_tolerance_rad=rotation_tolerance_rad)
        self.commands.append(('move_tcp', inputs))
        self.sequence += 1
        if self.crash_motion:
            raise RuntimeError('native controller exception')
        if self.fail_motion:
            return Result('failure', 'IK rejected target', self.state.pose)
        self.state = replace(self.state, pose=target)
        return Result('success', value=self.state.pose)

    def set_gripper(self, opening: float, *, effector: str, duration_s: float = .8, tolerance: float = .05) -> Result:
        self.commands.append(('set_gripper', dict(opening=opening, effector=effector, duration_s=duration_s, tolerance=tolerance)))
        self.sequence += 1
        self.state = replace(self.state, gripper=replace(self.state.gripper, opening=opening, width_m=.08 * opening))
        if self.slow_gripper:
            time.sleep(.15)
        return Result('success', value=self.state.gripper)


class TaskDouble:
    def __init__(self, actions):
        self.actions = actions
        self.native_success = self.truncated = False
        self.closed = self.close_error = False

    @property
    def steps(self):
        return 10 + self.actions.sequence

    def evaluate(self):
        return TaskResult(self.native_success, self.truncated)

    def close(self):
        self.closed = True
        if self.close_error:
            raise RuntimeError('backend cleanup failed')


def make_robot(actions, robot_type=DeviceRobot):
    return robot_type.initialize(actions, effectors={'arm': .08})


def make_episode(case, actions=None, *, task=None, robot_type=DeviceRobot, **kwargs):
    actions = ActionsDouble() if actions is None else actions
    actions.slow_gripper = case.get('variant') == 'slow-gripper'
    task = TaskDouble(actions) if task is None else task
    resources = ExitStack()
    resources.callback(task.close)
    try:
        setup = AdapterSetup(RobotSpec(robot_type, actions, {'effectors': {'arm': .08}}),
                             {name: CameraSpec(DeviceCamera, actions) for name in actions.camera_names})
        return Episode(assemble_connection(setup), task, resources=resources, **kwargs)
    except BaseException:
        task.close()
        raise


@contextmanager
def open_adapter(config):
    actions = ActionsDouble()
    if config.get('calibrated_rgb'):
        actions.frame = replace(actions.frame, depth=None)
    actions.slow_gripper = config.get('case', {}).get('variant') == 'slow-gripper'
    task = TaskDouble(actions)
    if 'step_limit' in config:
        task.step_limit = config['step_limit']
    try:
        yield AdapterSetup(RobotSpec(DeviceRobot, actions, {'effectors': {'arm': .08}}),
                           {name: CameraSpec(DeviceCamera, actions) for name in actions.camera_names},
                           evaluator=None if config.get('no_evaluator') else task)
    finally:
        task.close()
