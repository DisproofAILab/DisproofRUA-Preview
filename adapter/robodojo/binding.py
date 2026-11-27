"""RoboDojo ARX-X5 integration over the shared UniCraft skills.

This adapter is deliberately the only place that knows the Isaac/RoboDojo
runtime.  It exposes episode-local poses in the public SDK, while native task
reset, dynamics, reward logic and the 25 Hz action schedule remain owned by
RoboDojo. Every control tick goes through native ``take_action`` and consumes
the native task budget, including gripper control and settling under load.
"""
from __future__ import annotations

import argparse
import atexit
from copy import deepcopy
from contextlib import contextmanager
from dataclasses import dataclass, fields
from functools import partial
import hashlib
import json
from math import ceil, isfinite
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from typing import Any, Generator, Mapping
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from adapter.common.grasp_model import geometry_at_opening, infer_grasps, with_grasp_model
from adapter.common.perception import with_segmentation
from adapter.robodojo.geometry import grasp_point_geometry
from adapter.robodojo.execution import ExecutionPathGuard, nearest_joint_goal
from adapter.robodojo.motion import with_robodojo_motion_analysis
from adapter.robodojo.reset import synchronized_native_drive_reset
from unicraft.camera import Camera, Observation, RegionMeasurement
from unicraft.camera.actions import CameraCapture
from unicraft.robot import CoordinatedLifting, Grasping, Motion, GripperMotion, MotionScene, Placing, Robot
from unicraft.robot.actions import CartesianMotion, CoordinatedMotion, ExecutionScene, GraspInference, GripperControl, HoldControl, MotionAnalysis
from unicraft.robot.library import motion_stalled, rebase_pose
from unicraft.types import (
    AdapterSetup,
    CameraFrame,
    CameraSpec,
    EpisodeEnded,
    GripperState,
    NativeScore,
    OperationStopped,
    Pose,
    Region,
    Result,
    RobotSpec,
    TaskResult,
)


PINNED_REVISION = "cb2a37d58dbbeb2777b0c2b30e97ecb8ab91095c"
EMBODIMENT = "arx_x5"
INITIALIZATION_POLICY = "native_eval_layout_v1"
# The reference EEF policy derives its playback rate from actuator limits,
# capped at the native X5 controller's measured tracking step.
TRACKED_ARM_STEP_RAD = .05
MAX_MOTION_DURATION_S = 10.
GRIPPER_DWELL_STEP = .18
GRIPPER_SETTLING_S = .24
ARM_SETTLING_S = .4
TRACKING_ERROR_RAD = .2
TRACKING_ERROR_DURATION_S = .4


@dataclass(frozen=True)
class RoboDojoCase:
    """A single frozen native layout, not a benchmark-specific policy hint."""

    task: str
    max_steps: int
    layout_id: int = 0
    seed: int = 0
    instruction: str = ""
    benchmark: str = "robodojo"
    embodiment: str = EMBODIMENT
    initialization_policy: str = INITIALIZATION_POLICY
    horizon_multiplier: int = 1
    detailed_instruction: str = ""
    detailed_instruction_sha256: str = ""
    native_instruction: str = ""

    def __post_init__(self) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_]+", self.task):
            raise ValueError("Use a native RoboDojo task ID")
        if type(self.max_steps) is not int or self.max_steps <= 0:
            raise ValueError("Use a positive integer native action-step budget")
        if type(self.horizon_multiplier) is not int or self.horizon_multiplier != 1:
            raise ValueError("RoboDojo requires horizon_multiplier=1 (the native step limit)")
        if self.benchmark != "robodojo" or self.embodiment != EMBODIMENT:
            raise ValueError("RoboDojo cases use the ARX-X5 embodiment")
        if self.initialization_policy != INITIALIZATION_POLICY:
            raise ValueError("Use the native frozen-layout initialization policy")
        if any(type(value) is not int or value < 0 for value in (self.layout_id, self.seed)):
            raise ValueError("Layout ID and seed must be nonnegative integers")
        if not isinstance(self.instruction, str) or not isinstance(self.native_instruction, str):
            raise TypeError("Instruction must be a string")
        if self.detailed_instruction:
            digest = hashlib.sha256(self.detailed_instruction.encode()).hexdigest()
            if digest != self.detailed_instruction_sha256:
                raise ValueError("Official detailed instruction does not match its frozen SHA256")
        elif self.detailed_instruction_sha256:
            raise ValueError("Detailed instruction SHA256 requires the official text")

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "RoboDojoCase":
        case = {field.name: values[field.name] for field in fields(cls) if field.name in values}
        if "task" not in case:
            raise ValueError("RoboDojo case requires a native task ID")
        return cls(**case)


class RoboDojoRobot(Motion, GripperMotion, MotionScene, Grasping, Placing, CoordinatedLifting, Robot):
    """Shared manipulation skills assembled over the native ARX-X5 Actions."""
    required_actions = (HoldControl,)


class RoboDojoCamera(Observation, RegionMeasurement, Camera):
    """Shared RGB-D observation and measurement skills over native cameras."""


class RoboDojoCalibratedRGBCamera(Observation, Camera):
    """RGB observations with optical calibration and no measured depth."""


class RoboDojoRobotActions(CartesianMotion, CoordinatedMotion, ExecutionScene, GripperControl, GraspInference, MotionAnalysis, HoldControl):
    """Translate public poses to native actions and return only measured state."""

    def __init__(self, task: Any) -> None:
        self.task = task
        self.native_env: Any = task.native_env
        if self.native_env is None:
            raise RuntimeError("RoboDojo environment is not initialized")
        self.hands = self._target_hands()
        self.grasp_model_endpoint: str | None = None
        self.grasp_geometry: dict | None = None
        self.motion_analysis: dict[str, Any] = {}
        # Native X5 link6 uses +X along the fingers and +Y across the jaws.
        # Public TCP uses +Z approach and +X jaw closing, at the contact center.
        self.link_from_tcp_rotation = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
        self.hardware_gripper_geometry = {
            name: grasp_point_geometry(robot.urdf_path, tuple(robot.gripper_joints_name))
            for name, robot in self.hands.items()
        }
        self.tcp_offsets = {name: geometry['offset_m'] for name, geometry in self.hardware_gripper_geometry.items()}
        self.commanded_openings = {name: self._measured_opening(robot) for name, robot in self.hands.items()}
        self.home_joints = self._joint_positions()
        self.home_tcp = self._current_targets()
        self.execution_guard: ExecutionPathGuard | None = None
        self.last_execution_report = None
        self.execution_scenes: dict[str, dict[str, Region | None]] = {
            name: {'carried': None, 'contact': None} for name in self.hands}

    def set_motion_scene(self, *, effector: str, carried: Region | None = None,
                         contact: Region | None = None) -> dict:
        self._hand(effector)
        if any(value is not None and not isinstance(value, Region) for value in (carried, contact)):
            raise TypeError('Execution geometry must be an observed Region or None')
        if carried is not None:
            grip = self.read_gripper(effector=effector)
            if grip.holding is None:
                return {'status': 'unknown', 'message': 'Attaching a load requires a holding measurement'}
            if grip.holding is not True:
                return {'status': 'unknown', 'message': 'Confirm grip contact before attaching an observed load estimate'}
            identity = Pose((0., 0., 0.), (0., 0., 0., 1.))
            local = rebase_pose(carried.pose, self.read_tcp(effector=effector), identity)
            carried = Region(carried.sequence, local, carried.extent)
        self.execution_scenes[effector] = {'carried': carried, 'contact': contact}
        return {'status': 'configured', **self.read_motion_scene(effector=effector)}

    def read_motion_scene(self, *, effector: str) -> dict:
        self._hand(effector)
        scene = self.execution_scenes[effector]
        carried = scene['carried']
        if carried is not None:
            identity = Pose((0., 0., 0.), (0., 0., 0., 1.))
            world = rebase_pose(carried.pose, identity, self.read_tcp(effector=effector))
            carried = Region(carried.sequence, world, carried.extent)
        return {'carried': carried, 'contact': scene['contact'],
                'scope': 'Observed estimates only; no hidden shape, identity, or secure-grasp guarantee'}

    def _payload_contact_loss(self) -> str | None:
        for name, scene in self.execution_scenes.items():
            if scene['carried'] is not None and self.read_gripper(effector=name).holding is not True:
                scene['carried'] = None
                return name
        return None

    def _discard_released_payload(self, effector: str, grip: GripperState) -> None:
        if grip.holding is False or (grip.opening is not None and grip.opening >= .95):
            self.execution_scenes[effector]['carried'] = None

    def _target_hands(self) -> dict[str, Any]:
        hands = {}
        for robot in self.native_env.robot_manager.robot_list:
            if getattr(robot, "type", None) != "target":
                continue
            name = robot.arm_name.removesuffix("_arm")
            if name in hands:
                raise ValueError(f"Duplicate public RoboDojo effector: {name}")
            hands[name] = robot
        if set(hands) != {"left", "right"}:
            raise ValueError("ARX-X5 must expose exactly the left and right target arms")
        return hands

    def _hand(self, effector: str):
        try:
            return self.hands[effector]
        except KeyError as exc:
            raise OperationStopped("failure", "Select the left or right effector") from exc

    def _current_targets(self) -> dict[str, Pose]:
        return {name: self.read_tcp(effector=name) for name in self.hands}

    def _native_pose(self, pose: Pose, robot) -> list[float]:
        rotation = Rotation.from_quat(pose.quaternion).as_matrix() @ self.link_from_tcp_rotation.T
        offset = self.tcp_offsets[robot.arm_name.removesuffix('_arm')]
        position = np.asarray(pose.position) - rotation @ [offset, 0., 0.]
        quaternion = Rotation.from_matrix(rotation).as_quat()[[3, 0, 1, 2]]
        return np.r_[position, quaternion].tolist()

    def _native_opening(self, robot, opening: float) -> float:
        low, high = (float(value) for value in robot.gripper_scale)
        if opening == 0:
            return 0.  # Keep native closing preload beyond the mechanical stop.
        closed, opened = self._jaw_limits(robot)
        value = closed + opening * (opened - closed)
        normalized = (value - low) / (high - low)
        return float(normalized if robot.gripper_move["sign"] == 1 else 1. - normalized)

    @staticmethod
    def _jaw_limits(robot) -> tuple[float, float]:
        tree = ET.parse(robot.urdf_path)
        joint = tree.find(f"joint[@name='{robot.gripper_joints_name[0]}']/limit")
        if joint is None:
            raise ValueError("Native X5 gripper is missing mechanical joint limits")
        low, high = float(joint.attrib['lower']), float(joint.attrib['upper'])
        return (low, high) if robot.gripper_move['sign'] == 1 else (high, low)

    def _measured_opening(self, robot) -> float:
        values = np.asarray(self.native_env.robot_manager.get_end_effector_real_val(robot, env_idx_list=[0])[0])
        return self._gripper_opening(robot, values)

    def _gripper_opening(self, robot, values: np.ndarray) -> float:
        if len(values) == 0:
            raise RuntimeError("Native gripper returned no joint measurements")
        closed, opened = self._jaw_limits(robot)
        if abs(opened - closed) < 1e-8:
            raise RuntimeError("Native gripper limits are invalid")
        first = float(values[0])
        return float(np.clip((first - closed) / (opened - closed), 0.0, 1.0))

    def _gripper_width(self, robot, values: np.ndarray) -> float:
        if values.shape != (2,) or not np.isfinite(values).all():
            raise OperationStopped('unknown', 'Native X5 needs both measured finger joint positions')
        # CAD validation establishes two unit prismatic axes pointing outward.
        # Add their independently measured travel, including tiny stop compliance;
        # neither the clamped normalized opening nor closing command is a width.
        gap = self._gripper_rest_gap(robot) + float(values.sum())
        return max(0., gap)

    def _gripper_rest_gap(self, robot) -> float:
        name = robot.arm_name.removesuffix('_arm')
        return float(self.hardware_gripper_geometry[name]['closed_pad_gap_m'])

    def _max_gripper_width(self, robot) -> float:
        low, high = RoboDojoRobotActions._jaw_limits(robot)
        ratio = abs(float(robot.gripper_move["mimic"][1]))
        return self._gripper_rest_gap(robot) + abs(high - low) * (1.0 + ratio)

    def _joint_positions(self) -> dict[str, np.ndarray]:
        manager = self.native_env.robot_manager
        joints = {}
        for name, robot in self.hands.items():
            values = np.asarray(manager.get_joint(robot, env_idx_list=[0])[0], dtype=float)
            if values.shape != (len(robot.arm_joints_name),) or not np.isfinite(values).all():
                raise OperationStopped('unknown', f'Native joint measurement is unavailable for {name}')
            joints[name] = values.copy()
        return joints

    def _joint_action(self, joints: Mapping[str, np.ndarray]) -> dict[str, list[float]]:
        """Keep untouched arms in joint space and preserve closing preload."""
        action = {}
        for name, robot in self.hands.items():
            action[f'{name}_arm_joint_state'] = joints[name].tolist()
            action[f'{name}_ee_joint_state'] = [self._native_opening(robot, self.commanded_openings[name])]
        return action

    def read_tcp(self, *, effector: str) -> Pose:
        robot = self._hand(effector)
        native = self.native_env.robot_manager.get_real_endpose(robot, env_idx_list=[0], is_relative=True)[0]
        values = np.asarray(native, dtype=float)
        if values.shape != (7,) or not np.isfinite(values).all():
            raise OperationStopped("unknown", "Native TCP measurement is unavailable")
        native_rotation = Rotation.from_quat(values[[4, 5, 6, 3]]).as_matrix()
        position = values[:3] + native_rotation @ [self.tcp_offsets[effector], 0., 0.]
        rotation = native_rotation @ self.link_from_tcp_rotation
        return Pose(tuple(position), tuple(Rotation.from_matrix(rotation).as_quat()))

    def read_gripper_width(self, *, effector: str, opening: float = 1.) -> float:
        if not np.isfinite(opening) or not 0 <= opening <= 1:
            raise ValueError('Use a normalized gripper opening in [0, 1]')
        robot = self._hand(effector)
        rest = self._gripper_rest_gap(robot)
        return rest + opening * (self._max_gripper_width(robot) - rest)

    def read_gripper(self, *, effector: str) -> GripperState:
        robot = self._hand(effector)
        values = np.asarray(
            self.native_env.robot_manager.get_end_effector_real_val(robot, env_idx_list=[0])[0], dtype=float
        )
        if not np.isfinite(values).all():
            raise OperationStopped("unknown", "Native gripper measurement is unavailable")
        opening = self._gripper_opening(robot, values)
        return GripperState(opening, self._gripper_width(robot, values))

    def _measured_motion(self, targets: Mapping[str, Pose], *, position_tolerance_m: float,
                         rotation_tolerance_rad: float) -> tuple[dict[str, Pose], list[str]]:
        measured, errors = {}, []
        for name, target in targets.items():
            pose = self.read_tcp(effector=name)
            measured[name] = pose
            distance = float(np.linalg.norm(np.asarray(target.position) - pose.position))
            angle = float((Rotation.from_quat(target.quaternion) * Rotation.from_quat(pose.quaternion).inv()).magnitude())
            if distance > position_tolerance_m or angle > rotation_tolerance_rad:
                errors.append(f"{name}: measured TCP error {distance:.4f} m, {angle:.3f} rad")
        return measured, errors

    def _move_targets(self, targets: dict[str, Pose], *, timeout_s: float,
                      position_tolerance_m: float, rotation_tolerance_rad: float,
                      stop_on_stall: bool = False) -> Result:
        self.last_execution_report = None
        frequency = float(self.native_env.obs_manager.collect_freq)
        maximum = ceil(min(timeout_s, MAX_MOTION_DURATION_S) * frequency)
        measured, errors = self._measured_motion(targets, position_tolerance_m=position_tolerance_m,
                                                 rotation_tolerance_rad=rotation_tolerance_rad)
        lost = self._payload_contact_loss()
        if lost is not None:
            return Result('failure', f'{lost}: observed load contact is no longer confirmed; '
                          'cleared the attachment estimate. Reobserve before continuing', measured)
        if not errors:
            return Result('success', '', measured)
        joints = self._joint_positions()
        points, scenes = None, {}
        planner = self.motion_analysis.get(next(iter(targets)))
        limits = {name: self._joint_step_limits(self.hands[name], frequency) for name in targets}
        if planner is not None:
            if self.execution_guard is None:
                raise RuntimeError('Shared RoboDojo planning needs observed execution geometry')
            points = self.execution_guard.observed_points()
            scenes = {name: self.read_motion_scene(effector=name) for name in self.hands}
            plan = planner.plan(targets, points, execution_scenes=scenes)
            if plan['status'] != 'found':
                return Result('failure', f'cuRobo could not plan this move: {plan.get("reason", plan["status"])}', measured)
            planned = plan['trajectory']
            joint_names = [f'{name}_{joint}' for name in targets for joint in self.hands[name].arm_joints_name]
            combined = np.asarray([[sample[name] for name in joint_names] for sample in planned], dtype=float)
            initial = np.concatenate([joints[name] for name in targets])
            if not len(combined) or not np.isfinite(combined).all():
                raise RuntimeError('cuRobo returned an invalid synchronized joint path')
            if not np.allclose(combined[0], initial, atol=1e-6, rtol=0):
                combined = np.vstack((initial, combined))
            maximum_step = np.concatenate([limits[name] for name in targets])
            count = self._path_steps(combined, maximum_step)
            if count > maximum:
                return Result('failure', self._path_limit(count, maximum), measured)
            synchronized = self._resample_path(combined, count, maximum_step)
            playback = dict(zip(targets, np.split(synchronized, np.cumsum([len(joints[name]) for name in targets])[:-1],
                                                   axis=1)))
        else:
            paths, reason = self._native_paths(targets, joints)
            if not paths:
                return Result('failure', reason, measured)
            count = max(self._path_steps(path, limits[name]) for name, path in paths.items())
            if count > maximum:
                return Result('failure', self._path_limit(count, maximum), measured)
            playback = {name: self._resample_path(path, count, limits[name]) for name, path in paths.items()}
        environment_warning = ''
        if self.execution_guard is not None:
            scenes = scenes or {name: self.read_motion_scene(effector=name) for name in self.hands}
            unbound = []
            for name in targets:
                if scenes[name]['carried'] is not None or scenes[name]['contact'] is not None:
                    continue
                grip = self.read_gripper(effector=name)
                if grip.holding is not False and (grip.opening is None or grip.opening < .95):
                    unbound.append(name)
            observation = {'points': points} if points is not None else {}
            report = self.execution_guard.check(playback, scenes=scenes, unbound_effectors=unbound, **observation)
            self.last_execution_report = report
            if report['status'] == 'unknown':
                environment_warning = ('Environment clearance is unconfirmed because held-body geometry is unbound. '
                    'Native control was used. Inspect the gripper and any load before continuing')
            elif report['status'] != 'clear':
                hint = ''
                if report.get('collision', {}).get('kind') in ('observed_environment', 'carried_body_environment'):
                    hint = '; intentional contact needs set_motion_scene(contact=observed_region)'
                return Result('failure', f"Actual native path rejected before execution: {report}{hint}", measured)
        tracking_ticks = 0
        stalled = False
        final_command = dict(joints)
        final_command.update({name: path[-1] for name, path in playback.items()})
        for tick in range(count):
            commanded = dict(joints)
            commanded.update({name: path[tick] for name, path in playback.items()})
            self.task.step(self._joint_action(commanded))
            measured, errors = self._measured_motion(targets, position_tolerance_m=position_tolerance_m,
                                                     rotation_tolerance_rad=rotation_tolerance_rad)
            actual = self._joint_positions()
            lost = self._payload_contact_loss()
            if lost is not None:
                return Result('failure', f'{lost}: load contact was lost; stopped the remaining path '
                              'and cleared its attachment estimate. Reobserve before continuing', measured)
            tracking_error = max(float(np.max(np.abs(commanded[name] - actual[name]))) for name in targets)
            tracking_ticks = tracking_ticks + 1 if tracking_error > TRACKING_ERROR_RAD else 0
            # A non-monotonic Cartesian route is not a stall. Stop only when
            # the measured hardware persistently fails to track that route.
            if tracking_ticks >= ceil(TRACKING_ERROR_DURATION_S * frequency):
                return Result('failure', f'Native joint tracking diverged by {tracking_error:.3f} rad; '
                              'stopped the remaining path for inspection', measured)
        # Keep the final planned joint target while the measured TCP converges.
        # These are native control ticks and remain inside the same action cap.
        settling = min(maximum - count, ceil(ARM_SETTLING_S * frequency))
        samples = []
        for index in range(settling):
            if not errors:
                break
            self.task.step(self._joint_action(final_command))
            measured, errors = self._measured_motion(targets, position_tolerance_m=position_tolerance_m,
                                                     rotation_tolerance_rad=rotation_tolerance_rad)
            lost = self._payload_contact_loss()
            if lost is not None:
                return Result('failure', f'{lost}: load contact was lost during settling; '
                              'cleared its attachment estimate. Reobserve before continuing', measured)
            if stop_on_stall:
                distance = max(float(np.linalg.norm(np.asarray(target.position) - measured[name].position))
                               for name, target in targets.items())
                angle = max(float((Rotation.from_quat(target.quaternion) *
                                  Rotation.from_quat(measured[name].quaternion).inv()).magnitude())
                            for name, target in targets.items())
                samples.append(((index + 1) / frequency, distance, angle))
                if motion_stalled(samples, position_tolerance_m=position_tolerance_m,
                                  rotation_tolerance_rad=rotation_tolerance_rad, window_s=.24):
                    stalled = True
                    break
        message = "; ".join(errors)
        if stalled:
            message = "TCP stalled before arrival; " + message
        if environment_warning:
            message = '; '.join(part for part in (message, environment_warning) if part)
        return Result("failure" if errors else "success", message, measured)

    def _native_paths(self, targets: dict[str, Pose], joints: dict[str, np.ndarray]) -> tuple[dict, str]:
        """Use the bundled native cuRobo when the shared worker is not configured."""
        manager = self.native_env.robot_manager
        paths = {}
        for name, target in targets.items():
            robot = self.hands[name]
            planner = manager.planner.get(robot.robot_name)
            if planner is None:
                raise RuntimeError(f'Native path planner is unavailable for {name}')
            home = self.home_tcp[name]
            is_home = (np.linalg.norm(np.asarray(target.position) - home.position) < 1e-6
                       and (Rotation.from_quat(target.quaternion) *
                            Rotation.from_quat(home.quaternion).inv()).magnitude() < 1e-6)
            if is_home:
                plan = planner.plan_joint(joints[name], self.home_joints[name])
            else:
                plan = planner.plan_path(joints[name], self._native_pose(target, robot),
                                         real_robot_pose=deepcopy(robot.entity_origin_pose))
                candidate = np.asarray(plan.get('position'), dtype=float)
                if (plan.get('status') == 'Success' and candidate.ndim == 2 and len(candidate)
                        and candidate.shape[1:] == joints[name].shape and np.isfinite(candidate).all()):
                    goal = candidate[-1]
                    bounds = self._joint_position_limits(robot)
                    tree = ET.parse(robot.urdf_path)
                    joint_types = {joint.attrib['name']: joint.get('type') for joint in tree.findall('joint')}
                    revolute = np.array([joint_types[joint] in ('revolute', 'continuous')
                                         for joint in robot.arm_joints_name])
                    nearby = nearest_joint_goal(goal, joints[name], bounds, revolute)
                    if not np.allclose(nearby, goal, atol=1e-6, rtol=0):
                        plan = planner.plan_joint(joints[name], nearby)
            if plan.get('status') != 'Success' or plan.get('position') is None:
                return {}, f'{name}: native path planning failed; neither arm moved'
            path = np.asarray(plan['position'], dtype=float)
            if path.ndim != 2 or path.shape[1:] != joints[name].shape or not len(path) or not np.isfinite(path).all():
                raise RuntimeError(f'Native path planner returned an invalid joint path for {name}')
            if not np.allclose(path[0], joints[name], atol=1e-6, rtol=0):
                path = np.vstack((joints[name], path))
            paths[name] = path
        return paths, ''

    @staticmethod
    def _path_steps(path: np.ndarray, limits: np.ndarray) -> int:
        # One time axis preserves coordinated geometry and all joint velocity caps.
        return max(1, ceil(float(np.max(np.abs(np.diff(path, axis=0)) / limits, axis=1).sum())))

    @staticmethod
    def _path_limit(count: int, maximum: int) -> str:
        return (f'Planned route needs at least {count} native steps, beyond the '
                f'{maximum}-step motion limit. Use a shorter target. Neither arm moved')

    def _joint_position_limits(self, robot) -> np.ndarray:
        manager = self.native_env.robot_manager
        index = next(index for index, entry in enumerate(manager.robot_list) if entry is robot)
        limits = manager.robot_key[index].data.joint_pos_limits[0, robot.arm_joint_indices]
        if hasattr(limits, 'detach'):
            limits = limits.detach().cpu().numpy()
        limits = np.asarray(limits, dtype=float)
        if limits.shape != (len(robot.arm_joints_name), 2) or not np.isfinite(limits).all():
            raise RuntimeError('Native arm joint position limits are invalid')
        return limits

    def _joint_step_limits(self, robot, frequency: float) -> np.ndarray:
        manager = self.native_env.robot_manager
        index = next(index for index, entry in enumerate(manager.robot_list) if entry is robot)
        asset = manager.robot_key[index]
        velocities = asset.data.joint_vel_limits[0, robot.arm_joint_indices]
        if hasattr(velocities, 'detach'):
            velocities = velocities.detach().cpu().numpy()
        limits = np.minimum(np.asarray(velocities, dtype=float) / frequency, TRACKED_ARM_STEP_RAD)
        if limits.shape != (len(robot.arm_joints_name),) or not np.isfinite(limits).all() or (limits <= 0).any():
            raise RuntimeError('Native arm joint velocity limits are invalid')
        return limits

    @staticmethod
    def _resample_path(path: np.ndarray, count: int, limits: np.ndarray | None = None) -> np.ndarray:
        if limits is None:
            source = np.linspace(0., 1., len(path))
        else:
            duration = np.max(np.abs(np.diff(path, axis=0)) / limits, axis=1)
            keep = np.r_[True, duration > 0.]
            path = path[keep]
            source = np.r_[0., np.cumsum(duration[duration > 0.])]
            if source[-1] == 0.:
                return np.repeat(path[-1:], count, axis=0)
            source /= source[-1]
        samples = np.linspace(0., 1., count + 1)[1:]
        return np.stack([np.interp(samples, source, path[:, joint])
                         for joint in range(path.shape[1])], axis=1)

    def move_tcp(self, target: Pose, *, effector: str, timeout_s: float = 10.0,
                 position_tolerance_m: float = 0.01, rotation_tolerance_rad: float = 0.12,
                 stop_on_stall: bool = False) -> Result:
        """Check and execute one native route, then measure bounded settling.

        With motion analysis enabled, current RGB-D checks the actual joint
        samples, without task labels or hidden scene meshes.
        Explicit observed contact regions permit the selected grasp fingers or
        bound load to touch that patch. Palm and forearm contacts remain checked;
        unrelated obstacles and hidden surfaces are not certified clear.
        Playback and up to 0.4s final-target settling both consume native steps
        within timeout_s (hard cap10 simulated seconds).
        """
        self._hand(effector)
        if not isinstance(target, Pose) or not all(
            isfinite(value) and value > 0 for value in (timeout_s, position_tolerance_m, rotation_tolerance_rad)
        ):
            return Result("failure", "Use a Pose and positive finite motion limits")
        result = self._move_targets({effector: target}, timeout_s=timeout_s,
                                    position_tolerance_m=position_tolerance_m,
                                    rotation_tolerance_rad=rotation_tolerance_rad,
                                    stop_on_stall=stop_on_stall)
        return Result(result.status, result.message, result.value[effector])

    def move_tcps(self, targets: dict[str, Pose], *, timeout_s: float = 10.0,
                  position_tolerance_m: float = 0.01, rotation_tolerance_rad: float = 0.12) -> Result:
        if set(targets) != set(self.hands) or any(not isinstance(target, Pose) for target in targets.values()):
            return Result("failure", "Provide one Pose for each of the left and right effectors")
        if not all(isfinite(value) and value > 0 for value in (timeout_s, position_tolerance_m, rotation_tolerance_rad)):
            return Result("failure", "Use positive finite motion limits")
        return self._move_targets(targets, timeout_s=timeout_s,
                                  position_tolerance_m=position_tolerance_m,
                                  rotation_tolerance_rad=rotation_tolerance_rad)

    def set_gripper(self, opening: float, *, effector: str, duration_s: float = 0.8,
                    tolerance: float = 0.05) -> Result:
        self._hand(effector)
        if not all(isfinite(value) for value in (opening, duration_s, tolerance)) or not 0 <= opening <= 1:
            return Result("failure", "Use a finite normalized opening")
        if duration_s <= 0 or not 0 < tolerance <= 1:
            return Result("failure", "Use positive gripper duration and tolerance")
        before = self.read_gripper(effector=effector)
        previous_command = self.commanded_openings[effector]
        if before.opening is None:
            return Result('unknown', 'Gripper opening is unavailable before native motion', before)
        self.commanded_openings[effector] = opening
        reached = abs(before.opening - opening) <= tolerance
        # A new close must send its preload even if the measured jaw is
        # already near the closed stop.
        if reached and (opening > .05 or previous_command <= .05):
            self._discard_released_payload(effector, before)
            return Result('success', 'Requested opening is already measured', before)
        action = self._joint_action(self._joint_positions())
        frequency = float(self.native_env.obs_manager.collect_freq)
        robot = self.hands[effector]
        travel = abs(self._native_opening(robot, before.opening) - self._native_opening(robot, opening))
        # Native command playback can finish before the physical jaws converge.
        # Keep a moving jaw on the same target up to the requested duration;
        # stop a blocked jaw only after its travel and measured settling window.
        travel_steps = ceil(travel / GRIPPER_DWELL_STEP)
        settling_steps = ceil(GRIPPER_SETTLING_S * frequency)
        minimum_steps = max(1, travel_steps + settling_steps)
        count = max(1, ceil(duration_s * frequency))
        errors = [abs(before.opening - opening)]
        progress_threshold = max(1e-7, min(tolerance * .01, 1e-5))
        stopped_on_plateau = False
        for index in range(count):
            self.task.step(action)
            measured = self.read_gripper(effector=effector)
            if measured.opening is None:
                break
            if abs(measured.opening - opening) <= tolerance:
                break
            errors.append(abs(measured.opening - opening))
            if index + 1 >= minimum_steps:
                recent = errors[-(settling_steps + 1):]
                if recent[0] - min(recent[1:]) <= progress_threshold:
                    stopped_on_plateau = True
                    break
        measured = self.read_gripper(effector=effector)
        self._discard_released_payload(effector, measured)
        if measured.opening is None:
            return Result("unknown", "Gripper opening is unavailable after native motion", measured)
        reached = abs(measured.opening - opening) <= tolerance
        message = "" if reached else "Measured gripper did not reach the requested opening"
        if not reached and stopped_on_plateau:
            message += ". Measured opening stopped converging"
        if not reached and opening < before.opening:
            message += ". Holding is unmeasured. Inspect the gripper in the camera before retrying"
        return Result("success" if reached else "failure", message, measured)

    def hold(self, duration_s: float = .5) -> Result:
        if not isfinite(duration_s) or duration_s <= 0:
            return Result('failure', 'Use positive finite hold duration in simulated seconds')
        action = self._joint_action(self._joint_positions())
        count = ceil(duration_s * float(self.native_env.obs_manager.collect_freq))
        for _ in range(count):
            self.task.step(action)
        return Result('success', 'Native hold completed; inspect the scene and grip', self._current_targets())

    def read_grasp_geometry(self, *, effector: str, opening: float = 1.0) -> dict:
        self._hand(effector)
        if self.grasp_geometry is None:
            raise OperationStopped("unknown", "Grasp inference is not configured for ARX-X5")
        binding = self.grasp_geometry.get("effectors", self.grasp_geometry).get(effector)
        if binding is None:
            raise OperationStopped("unknown", f"No grasp geometry is calibrated for {effector}")
        return geometry_at_opening(binding, opening)

    def _verify_grasp_tcp(self) -> None:
        if self.grasp_geometry is None:
            return
        bindings = self.grasp_geometry.get('effectors', self.grasp_geometry)
        for name, offset in self.tcp_offsets.items():
            actual = bindings[name]['model_base_to_native_tcp_m']
            if np.asarray(actual).shape != (3,) or not np.allclose(actual, [0., 0., offset], atol=1e-6, rtol=0):
                raise ValueError(f'{name} grasp calibration TCP differs from the measured gripping face; '
                                 'regenerate the RoboDojo gripper calibration')

    def infer_grasps(self, points: np.ndarray, *, effector: str, opening: float = 1.) -> dict:
        return infer_grasps(self.grasp_model_endpoint, self.read_grasp_geometry(effector=effector, opening=opening), points)

    def analyze_motion(self, targets: list[Pose], points: np.ndarray, *, effector: str,
                       carried: Region | None = None, contact: Region | None = None,
                       opening: float | None = None) -> dict:
        self._hand(effector)
        worker = self.motion_analysis.get(effector)
        if worker is None:
            raise OperationStopped("unknown", "cuRobo analysis is not configured for this effector")
        return worker.analyze(targets, points, carried=carried, contact=contact, opening=opening, effector=effector)


class RoboDojoCameraActions(CameraCapture):
    """Return native camera frames in the same episode-local world as the robot."""

    def __init__(self, task: Any, *, calibrated_rgb: bool = False) -> None:
        self.task = task
        self.native_env: Any = task.native_env
        self.calibrated_rgb = calibrated_rgb
        if self.native_env is None:
            raise RuntimeError("RoboDojo environment is not initialized")
        native: list[str] = self.native_env.camera_manager.camera_names[0]
        aliases = {
            "scene": "cam_head",
            "left_wrist": "cam_left_wrist",
            "right_wrist": "cam_right_wrist",
        }
        public_names = {name: public for public, name in aliases.items()}
        self.cameras = {public_names.get(name, name): name for name in native}
        self.native_cameras = {public: self.native_env.camera_manager.cameras[0][native.index(name)]
                               for public, name in self.cameras.items()}
        if not self.cameras:
            raise ValueError("RoboDojo did not expose a configured camera")

    def capture(self, *, camera: str) -> CameraFrame:
        if camera not in self.cameras:
            raise OperationStopped("failure", f"Unknown camera: {camera}")
        vision = self.native_env.get_obs()["vision"]
        if self.calibrated_rgb and any(
                frame.get(channel) is not None
                for frame in vision.values() if isinstance(frame, Mapping)
                for channel in ('depth', 'approximate_depth', 'distance_to_image_plane', 'distance_to_camera')):
            raise OperationStopped('failure', 'Calibrated RGB rejected a native depth channel')
        data = vision.get(self.cameras[camera])
        if data is None:
            raise OperationStopped("unknown", "Native camera did not return the requested image")
        required = ('color', 'intrinsic_matrix', 'extrinsic_matrix')
        if not self.calibrated_rgb:
            required += ('depth',)
        if any(data.get(key) is None for key in required):
            raise OperationStopped('unknown', 'Native camera channels or calibration are unavailable')
        depth = None
        if not self.calibrated_rgb:
            depth = np.asarray(data['depth'], dtype=np.float64)
            if depth.ndim == 3 and depth.shape[-1] == 1:
                depth = depth[..., 0]
            depth = depth.copy()
            depth[~np.isfinite(depth) | (depth <= 0)] = np.nan
        # Use the calibration returned with this rendered frame. Isaac's
        # sensor metadata can derive a different fy from vertical aperture;
        # RoboDojo's tiled renderer uses the native equal-focal calibration.
        intrinsics = np.asarray(data['intrinsic_matrix'], dtype=np.float64)
        if (intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all()
                or min(intrinsics[0, 0], intrinsics[1, 1]) <= 1.
                or not np.allclose(intrinsics[2], [0., 0., 1.])):
            raise OperationStopped('unknown', 'Rendered RoboDojo camera has no valid native intrinsic calibration')
        # Read the rendering camera itself. Native extrinsic_matrix refers to
        # its mounting Xform; USD camera axes differ from optical RGB-D axes.
        sensor = self.native_cameras[camera]
        position, quaternion = sensor.get_world_pose(camera_axes="ros")
        position = np.asarray(position, dtype=float)
        quaternion = np.asarray(quaternion, dtype=float)
        if self.calibrated_rgb and (position.shape != (3,) or quaternion.shape != (4,)
                or not np.isfinite(position).all() or not np.isfinite(quaternion).all()
                or not np.isclose(np.linalg.norm(quaternion), 1., atol=1e-3)):
            raise OperationStopped('unknown', 'Native optical camera pose is invalid')
        origin = np.asarray(self.native_env.env_origins[0].cpu(), dtype=float)
        world_from_camera = np.eye(4)
        world_from_camera[:3, :3] = Rotation.from_quat(quaternion[[1, 2, 3, 0]]).as_matrix()
        world_from_camera[:3, 3] = position - origin
        if self.calibrated_rgb:
            world_from_mount = np.asarray(data['extrinsic_matrix'], dtype=float)
            if (world_from_mount.shape != (4, 4) or not np.isfinite(world_from_mount).all()
                    or not np.allclose(world_from_mount[3], [0., 0., 0., 1.])):
                raise OperationStopped('unknown', 'Native RGB camera extrinsics are invalid')
            # The pinned pinhole camera has an identity transform under its mount.
            public_world_from_camera = world_from_mount @ np.diag([1., -1., -1., 1.])
            public_world_from_camera[:3, 3] -= origin
            if not np.allclose(public_world_from_camera, world_from_camera, atol=1e-5, rtol=0):
                raise OperationStopped('unknown', 'Public extrinsics do not match the rendered optical pose')
            world_from_camera = public_world_from_camera
        return CameraFrame(
            rgb=np.ascontiguousarray(np.asarray(data["color"], dtype=np.uint8)),
            depth=depth,
            intrinsics=intrinsics.copy(),
            world_from_camera=world_from_camera,
        )


class _NoopModelClient:
    """RoboDojo resets expect a policy socket; UniCraft owns control instead."""

    def __init__(self, **_kwargs: Any) -> None:
        pass

    def call(self, **_kwargs: Any) -> None:
        return None

    def close(self) -> None:
        return None


class RoboDojoTask:
    """Own one native Isaac lifecycle, frozen layout and native evaluation."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        self.config = dict(config)
        self.calibrated_rgb = config.get('calibrated_rgb', False)
        if type(self.calibrated_rgb) is not bool:
            raise ValueError('calibrated_rgb must be a boolean')
        if self.calibrated_rgb and any(config.get(key) is not None for key in (
                'segmentation_endpoint', 'grasp_model_endpoint', 'grasp_geometry_path', 'curobo_python')):
            raise ValueError('Calibrated RGB requires depth-dependent services to be disabled')
        self.case = RoboDojoCase.from_dict(config["case"])
        self.root = Path(config["root"]).expanduser().resolve(strict=True)
        self.device_id = int(config.get("device_id", 0))
        self.native_env: Any = None
        self.simulation_app: Any = None
        self.previous_cwd = Path.cwd()
        self.previous_run_id = os.environ.get('ROBODOJO_RUN_ID')
        self._added_paths: list[str] = []
        self.temporary = tempfile.TemporaryDirectory(prefix="unicraft-robodojo-")
        try:
            self._verify_checkout()
            self._verify_assets()
            self._activate_native_root()
            self._launch_native_environment()
            self._reset_selected_layout()
        except BaseException:
            self.close()
            raise

    def _verify_checkout(self) -> None:
        declared = self.config.get("source_revision", PINNED_REVISION)
        if declared != PINNED_REVISION:
            raise ValueError("RoboDojo source revision differs from the frozen protocol")
        git = self.root / ".git"
        if git.exists():
            revision = subprocess.check_output(
                ["git", "-C", str(self.root), "rev-parse", "HEAD"], text=True
            ).strip()
            if revision != PINNED_REVISION:
                raise ValueError("Native RoboDojo checkout differs from the pinned source revision")

    def _verify_assets(self) -> None:
        required = ("Robots", "Object/RoboDojo", "Material", "Eval_Layout/RoboDojo")
        assets = self.root / "Assets"
        missing = [name for name in required if not (assets / name).is_dir()]
        if missing:
            raise FileNotFoundError("RoboDojo assets are incomplete: " + ", ".join(missing))
        revision = self.config.get("assets_revision")
        if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
            raise ValueError("Record the resolved 40-character RoboDojo asset revision in every case config")
        cache = assets.resolve().parent
        actual = subprocess.check_output(["git", "-C", str(cache), "rev-parse", "HEAD"], text=True).strip()
        if actual != revision:
            raise ValueError("Native RoboDojo asset revision differs from the frozen case config")

    def _activate_native_root(self) -> None:
        os.chdir(self.root)
        # Parallel processes must never sweep or share another episode's video
        # buffers, even when they start the same task in the same second.
        os.environ['ROBODOJO_RUN_ID'] = Path(self.temporary.name).name
        # The pinned native client imports XPolicyLab's client_server package.
        # Keep RoboDojo first: XPolicyLab also contains a ``utils`` package,
        # whose load_file module cannot load native scene metadata.
        for source in (str(self.root / 'XPolicyLab'), str(self.root)):
            if source not in sys.path:
                sys.path.insert(0, source)
                self._added_paths.append(source)

    def _launch_native_environment(self) -> None:
        os.environ.setdefault('OMNI_KIT_ACCEPT_EULA', 'YES')
        import torch
        from isaaclab.app import AppLauncher  # pyright: ignore[reportMissingImports]
        from env.camera_manager.capture.render_sync import add_zero_delay_kit_args  # pyright: ignore[reportMissingImports]

        parser = argparse.ArgumentParser(add_help=False)
        AppLauncher.add_app_launcher_args(parser)
        arguments = parser.parse_args(["--headless", "--device", f"cuda:{self.device_id}"])
        arguments.enable_cameras = True
        add_zero_delay_kit_args(arguments)
        torch.cuda.set_device(self.device_id)
        # Each episode owns one renderer; do not let Kit use both GPUs for
        # every worker when the scheduler has assigned a specific device.
        self.simulation_app = AppLauncher(arguments, multi_gpu=False).app
        # Kit owns the device process, while this context owns its episode.
        # Its fast shutdown exits Python, so run it only after the harness has
        # returned the final RPC reply and flushed its result journal.
        atexit.register(self.simulation_app.close)

        # Isaac modules access Kit during import and must follow AppLauncher.
        from omegaconf import OmegaConf  # pyright: ignore[reportMissingImports]
        from env.global_configs import BENCHMARK, ENV_CONFIG_PATH  # pyright: ignore[reportMissingImports]
        from src.eval_client import eval_env  # pyright: ignore[reportMissingImports]
        from task.RoboDojo import task_registry  # pyright: ignore[reportMissingImports]
        from utils.load_file import load_yaml  # pyright: ignore[reportMissingImports]
        from utils.pipeline_utils import process_config, process_randomization  # pyright: ignore[reportMissingImports]
        from env.planner_manager import curobo_planner  # pyright: ignore[reportMissingImports]

        eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, "arx_x5.yml"))
        eval_cfg.update(
            task_name=self.case.task,
            num_envs=1,
            device_id=self.device_id,
            eval_batch=False,
            policy_name="unicraft",
            additional_info="adapter",
            seed=self.case.seed,
            physx_monitor_enabled=False,
        )
        deploy_cfg = {
            "policy_name": "unicraft",
            "port": 0,
            "host": "127.0.0.1",
            "protocol": "ws",
            "policy_server_url": "ws://127.0.0.1:0",
            "evaluation_id": "unicraft-adapter",
            "trial_id": f"{self.case.task}-layout-{self.case.layout_id}",
            "action_case_id": self.case.task,
        }
        task_cfg = task_registry.task_config_path(os.path.join(self.root, "task", BENCHMARK, "config"), self.case.task)
        env_cfg = OmegaConf.create(
            {
                "sim": load_yaml(os.path.join(ENV_CONFIG_PATH, "sim", eval_cfg["config"]["sim"] + ".yml")),
                "scene": load_yaml(os.path.join(ENV_CONFIG_PATH, "scene", eval_cfg["config"]["scene"] + ".yml")),
                "camera": load_yaml(os.path.join(ENV_CONFIG_PATH, "camera", eval_cfg["config"]["camera"] + ".yml")),
                "robot": load_yaml(os.path.join(ENV_CONFIG_PATH, "robot", eval_cfg["config"]["robot"] + ".yml")),
                "task_env": load_yaml(task_cfg),
                "eval_cfg": eval_cfg,
                "deploy_cfg": deploy_cfg,
            }
        )
        OmegaConf.update(env_cfg, "sim.scene.num_envs", 1, force_add=True)
        OmegaConf.update(env_cfg, "eval_cfg.num_envs", 1, force_add=True)
        env_cfg = process_randomization(env_cfg)
        env_cfg, _ = process_config(env_cfg, task_name=self.case.task)
        if self.calibrated_rgb:
            self._configure_camera_observations(OmegaConf, env_cfg, depth=False)
        else:
            self._require_rgbd_calibration(OmegaConf, env_cfg)
        env_cfg.camera.default_frequency = env_cfg.eval_cfg.observation.collect_freq
        env_cfg.sim.seed = [self.case.seed]
        original_client = eval_env.WsModelClient
        original_device_cfg = curobo_planner.DeviceCfg
        eval_env.WsModelClient = _NoopModelClient
        # Native CuroboPlanner constructs DeviceCfg() without a device option.
        # Bind that construction to the scheduler's GPU, just for this native
        # environment. Keep CPU scene physics and native planning unchanged.
        curobo_planner.DeviceCfg = partial(original_device_cfg, device=f'cuda:{self.device_id}')
        try:
            self.native_env = eval_env.create_eval_env(env_cfg, self.simulation_app)
        finally:
            eval_env.WsModelClient = original_client
            curobo_planner.DeviceCfg = original_device_cfg
        self._validate_native_horizon()

    def _validate_native_horizon(self) -> None:
        """Check the frozen case against the native limit without changing it."""
        expected = self.step_limit
        if self.case.max_steps != expected:
            raise ValueError(f"Expected 1x native horizon {expected}, "
                             f"received {self.case.max_steps}")

    @staticmethod
    def _require_rgbd_calibration(omega_conf, env_cfg) -> None:
        RoboDojoTask._configure_camera_observations(omega_conf, env_cfg, depth=True)

    @staticmethod
    def _configure_camera_observations(omega_conf, env_cfg, *, depth: bool) -> None:
        """Configure public RGB and optical calibration before creating native render products."""
        fields = {
            "eval_cfg.observation.collect_freq": 25,
            "eval_cfg.observation.robot.joint_states": True,
            "eval_cfg.observation.robot.world_ee_state": True,
            "eval_cfg.observation.vision.approximate_depth": False,
            "eval_cfg.observation.vision.depth": depth,
            "eval_cfg.observation.vision.intrinsic_matrix": True,
            "eval_cfg.observation.vision.extrinsic_matrix": True,
            "eval_cfg.observation.vision.shape": True,
        }
        for path, value in fields.items():
            omega_conf.update(env_cfg, path, value, force_add=True)
        annotators = env_cfg.camera.get("annotator", {})
        names = list(annotators) or ["common"]
        for name in names:
            path = f"camera.annotator.{name}"
            current = dict(annotators.get(name) or {})
            current["enabled"] = True
            current.setdefault("rgb_capture", {"type": "rgb", "device": "cpu"})
            if depth:
                # Camera-specific entries override ``common`` in RoboDojo.
                current["depth_capture"] = {"type": "distance_to_image_plane", "device": "cpu"}
            else:
                current = {"enabled": True, "rgb_capture": current["rgb_capture"]}
            omega_conf.update(env_cfg, path, current, merge=depth, force_add=True)

    def _reset_selected_layout(self) -> None:
        assert self.native_env is not None
        # SeedManager assigns layout IDs by numerical filename order, not by
        # assuming the filename suffix equals that index.
        expected = self.config['case'].get('layout_sha256')
        if expected:
            layout = self.native_env.seed_manager.seed_info[self.case.layout_id]['scene_layout']
            if hashlib.sha256(Path(layout).read_bytes()).hexdigest() != expected:
                raise ValueError('Frozen RoboDojo layout changed')
        with synchronized_native_drive_reset():
            self.native_env.reset(seed=[self.case.layout_id])
        if self.native_env.end_flag[0]:
            raise ValueError("Selected native layout is invalid or ends during initialization")
        if self.steps != 0:
            raise ValueError("Native reset consumed action budget before the agent started")
        instruction = self.native_env.obs_manager.instruction[0]
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Native task did not provide an instruction")
        if self.case.native_instruction and self.case.native_instruction != instruction:
            raise ValueError("Frozen native instruction differs from the selected layout")
        self.native_instruction = instruction
        if self.case.detailed_instruction:
            # The official description may refer to a language-selected target
            # or order. Preserve that instance instruction from the native obs.
            instruction = self.case.detailed_instruction + "\n\nCurrent task instruction:\n" + instruction
        if self.case.instruction and self.case.instruction != instruction:
            raise ValueError("Frozen instruction differs from the native selected layout")
        self.instruction = instruction
        # Preserve the official run_eval preamble, including dynamic support
        # robot initialization. UniCraft replaces only the policy loop.
        self.native_env.run_reward()
        if hasattr(self.native_env, "get_score"):
            self.native_env.get_score()
        if getattr(self.native_env, "interact", False) and hasattr(self.native_env, "query_support_arm_traj"):
            self.native_env.query_support_arm_traj(env_idx=0)

    @property
    def steps(self) -> int:
        assert self.native_env is not None
        return int(self.native_env.take_action_cnt[0])

    @property
    def step_limit(self) -> int:
        """Public native action budget; no reward or checker state is exposed."""
        assert self.native_env is not None
        return int(self.native_env.step_lim)

    def step(self, action: dict[str, list[float]]) -> None:
        if self.native_env is None:
            raise EpisodeEnded("closed")
        outcome = self.evaluate()
        if outcome.success:
            raise EpisodeEnded("native_success")
        if outcome.truncated:
            raise EpisodeEnded("horizon")
        if self.native_env.end_flag[0]:
            raise EpisodeEnded("native_failure")
        self.native_env.take_action(action)

    def evaluate(self) -> TaskResult:
        assert self.native_env is not None
        if 0 in self.native_env.unstable_envs:
            raise RuntimeError("Native RoboDojo flagged this layout as physically unstable; requeue the rollout")
        # Native ``success`` starts True as a viability flag.  It means task
        # success only once native reward evaluation has ended the episode.
        success = bool(self.native_env.end_flag[0] and self.native_env.success[0])
        return TaskResult(success, self.steps >= self.step_limit and not success,
                          terminated=bool(self.native_env.end_flag[0]),
                          native_score=self._native_score(success))

    def _native_score(self, success: bool) -> NativeScore:
        """Read the official score before close; never infer it from geometry.

        run_eval overrides every complete native success to 100 points. Tasks
        without a process-score head use its binary fallback. For an unfinished
        or failed task, pass the failure reward gate explicitly: a request-budget
        closure has no native end_flag and must not inherit the viability flag.
        This is private evaluator data, not an Actor observation or Action.
        """
        if success:
            return NativeScore(100., 'robodojo.run_eval.success_override', PINNED_REVISION)
        if not hasattr(self.native_env, 'get_score'):
            return NativeScore(0., 'robodojo.run_eval.binary_fallback', PINNED_REVISION)
        if not callable(self.native_env.get_score):
            raise ValueError('RoboDojo native score head is not callable')
        values = np.asarray(self.native_env.reward_manager.get_score(reward_lst=[0.]))
        if values.size != 1 or values.dtype.kind not in 'iuf':
            raise ValueError('RoboDojo must return one numeric native score for this environment')
        return NativeScore(float(values.reshape(-1)[0]),
                           'robodojo.reward_manager.get_score.failure_gate', PINNED_REVISION)

    def close(self) -> None:
        try:
            if self.native_env is not None:
                native, self.native_env = self.native_env, None
                native.close()
        finally:
            try:
                # Native scene resources are closed above. The process-owned
                # Kit application is shut down by its registered exit handler.
                self.simulation_app = None
            finally:
                for source in self._added_paths:
                    try:
                        sys.path.remove(source)
                    except ValueError:
                        pass
                if self.previous_run_id is None:
                    os.environ.pop('ROBODOJO_RUN_ID', None)
                else:
                    os.environ['ROBODOJO_RUN_ID'] = self.previous_run_id
                os.chdir(self.previous_cwd)
                self.temporary.cleanup()


@contextmanager
def open_adapter(config: Mapping[str, Any]) -> Generator[AdapterSetup, None, None]:
    """Open one frozen native layout and declare only its SDK devices."""
    task = RoboDojoTask(config)
    try:
        robot_actions = RoboDojoRobotActions(task)
        camera_actions = RoboDojoCameraActions(task, calibrated_rgb=task.calibrated_rgb)
        camera_type = RoboDojoCalibratedRGBCamera if task.calibrated_rgb else RoboDojoCamera
        maximum = {name: robot_actions._max_gripper_width(robot)
                   for name, robot in robot_actions.hands.items()}
        setup = AdapterSetup(
            robot=RobotSpec(
                RoboDojoRobot,
                robot_actions,
                {"effectors": maximum, "base_pose": Pose((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))},
            ),
            cameras={name: CameraSpec(camera_type, camera_actions) for name in camera_actions.cameras},
            evaluator=task,
            private_paths=(task.root,),
        )
        setup = with_segmentation(setup, config.get("segmentation_endpoint"))
        expected = config.get('grasp_geometry_sha256')
        if expected and hashlib.sha256(Path(config['grasp_geometry_path']).read_bytes()).hexdigest() != expected:
            raise ValueError('Frozen X5 gripper calibration changed')
        setup = with_grasp_model(setup, config.get("grasp_model_endpoint"), config.get("grasp_geometry_path"))
        robot_actions._verify_grasp_tcp()
        with with_robodojo_motion_analysis(setup, config.get("curobo_python")) as setup:
            if robot_actions.motion_analysis:
                robot_actions.execution_guard = ExecutionPathGuard(robot_actions.motion_analysis,
                    {name: spec.actions for name, spec in setup.cameras.items()}, robot_actions.hands)
            yield setup
    finally:
        task.close()
