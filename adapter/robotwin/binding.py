"""Private RoboTwin scene integration and measured dual-arm device Actions."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, fields
import hashlib
import importlib
import json
from math import ceil, isfinite
import os
from pathlib import Path
import random
import re
import tempfile
from typing import Any, Mapping

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from disproof_rua.types import (
    AdapterSetup, CameraSpec, RobotSpec, CameraFrame, EpisodeEnded, GripperState, OperationStopped, Pose, Region, Result, TaskResult
)
from disproof_rua.utils import public_value
from disproof_rua.camera.actions import CameraCapture
from disproof_rua.camera import Camera, Observation, RegionMeasurement
from disproof_rua.camera.library import point_cloud
from disproof_rua.robot.actions import (
    CartesianMotion, CoordinatedMotion, ExecutionScene, GripperControl, GraspInference, MotionAnalysis,
)
from disproof_rua.robot import Robot, Motion, GripperMotion, Grasping, Placing, CoordinatedLifting, MotionScene
from disproof_rua.robot.library import rebase_pose
from adapter.common.grasp_model import with_grasp_model, infer_grasps
from adapter.common.perception import with_segmentation
from adapter.robotwin.grasp import calibrated_geometry, hardware_signature
from adapter.robotwin.motion import with_robotwin_motion_analysis


WORLD_ORIGIN = Pose((0., 0., 0.), (0., 0., 0., 1.))
EMBODIMENTS = {
    'aloha_agilex': ['aloha-agilex'],
    'arx_x5': ['ARX-X5', 'ARX-X5', .6],
    'dual_franka': ['franka-panda', 'franka-panda', .8],
    'dual_piper': ['piper', 'piper', .6],
    'dual_ur5_wsg': ['ur5-wsg', 'ur5-wsg', .8],
}


@dataclass(frozen=True)
class RoboTwinCase:
    task: str
    seed: int
    embodiment: str
    max_steps: int
    scene: str = 'demo_randomized'
    benchmark: str = 'robotwin'
    split: str = 'training'
    initialization_policy: str = 'declared_home_v1'

    def __post_init__(self):
        if self.benchmark != 'robotwin' or not re.fullmatch(r'[a-z0-9_]+', self.task):
            raise ValueError('Use a native RoboTwin task ID')
        if self.embodiment not in EMBODIMENTS:
            raise ValueError('Unsupported RoboTwin embodiment')
        if self.scene not in ('demo_clean', 'demo_randomized'):
            raise ValueError('Use a native clean or randomized scene configuration')
        if self.initialization_policy != 'declared_home_v1':
            raise ValueError('Unsupported hardware initialization policy')
        if type(self.seed) is not int or type(self.max_steps) is not int or self.max_steps <= 0:
            raise ValueError('Use an integer seed and positive native action-step budget')

    @classmethod
    def from_dict(cls, values):
        return cls(**{field.name: values[field.name] for field in fields(cls) if field.name in values})


class RoboTwinRobot(Motion, GripperMotion, Grasping, Placing, CoordinatedLifting, MotionScene, Robot):
    """Assemble shared capabilities for the selected native dual-arm embodiment."""


class RoboTwinCamera(Observation, RegionMeasurement, Camera):
    """Private camera assembly over shared observation and measurement skills."""


class RoboTwinRobotActions(CartesianMotion, CoordinatedMotion, GripperControl, GraspInference, MotionAnalysis, ExecutionScene):
    """Convert public TCP frames to native frames and confirm measured execution."""

    def __init__(self, native_env, native_robot):
        self.native_env = native_env
        self.native_robot = native_robot
        self.hands = {}
        self.grasp_model_endpoint: str | None = None
        self.grasp_geometry: dict | None = None
        self.motion_prefixes: dict[str, str] = {}
        self.motion_analysis: dict = {}
        self.motion_scenes: dict[str, tuple[Region | None, Region | None]] = {}
        self.cameras: RoboTwinCameraActions | None = None
        robot_links = set()
        for arm in ('left', 'right'):
            entity = getattr(native_robot, arm + '_entity')
            robot_links.update(link.entity.per_scene_id for link in entity.get_links())
            gripper = getattr(native_robot, arm + '_gripper')
            scale = getattr(native_robot, arm + '_gripper_scale')
            active = entity.get_active_joints()
            joint = gripper[0][0]
            limits = joint.get_limits()[0]
            closed, opened = np.clip(scale, limits[0], limits[1])
            if abs(opened - closed) < 1e-6 or len(gripper) < 2:
                raise ValueError('A parallel gripper needs measurable jaw travel and two fingers')
            fingers = []
            for finger, _, _ in gripper:
                descendants = {finger.child_link.entity.per_scene_id}
                for _ in entity.get_links():
                    for articulation_joint in entity.get_joints():
                        parent = articulation_joint.parent_link
                        if parent is not None and parent.entity.per_scene_id in descendants:
                            descendants.add(articulation_joint.child_link.entity.per_scene_id)
                fingers.append(descendants)
            native_pose = np.asarray(getattr(native_robot, 'get_' + arm + '_tcp_pose')())
            native_rotation = Rotation.from_quat(native_pose[[4, 5, 6, 3]]).as_matrix()
            approach = native_rotation[:, 0]
            jaw_axis = np.asarray(gripper[1][0].child_link.pose.p - gripper[0][0].child_link.pose.p)
            jaw_axis -= approach * np.dot(jaw_axis, approach)
            if np.linalg.norm(jaw_axis) < 1e-5:
                raise ValueError('Open-finger geometry does not define a jaw-closing axis')
            jaw_axis /= np.linalg.norm(jaw_axis)
            public_rotation = np.column_stack((jaw_axis, np.cross(approach, jaw_axis), approach))
            self.hands[arm] = {
                'entity': entity, 'joint_index': active.index(joint),
                'closed': float(closed), 'opened': float(opened),
                'max_width': float(sum(abs(ratio * (opened - closed)) for _, ratio, _ in gripper)),
                'fingers': fingers, 'native_from_public': native_rotation.T @ public_rotation,
            }
        self.robot_links = robot_links
        self.max_opening_m = min(hand['max_width'] for hand in self.hands.values())

    def _hand(self, effector):
        if effector not in self.hands:
            raise OperationStopped('failure', 'Select the left or right effector')
        return self.hands[effector]

    def read_grasp_geometry(self, *, effector: str, opening: float = 1.) -> dict:
        self._hand(effector)
        if self.grasp_geometry is None:
            raise OperationStopped('unknown', 'Gripper geometry is not configured')
        binding = self.grasp_geometry['effectors'][effector]
        return calibrated_geometry(self, binding, effector, opening)

    def infer_grasps(self, points: np.ndarray, *, effector: str, opening: float = 1.) -> dict:
        return infer_grasps(self.grasp_model_endpoint,
                            self.read_grasp_geometry(effector=effector, opening=opening), points)

    def analyze_motion(self, targets: list[Pose], points: np.ndarray, *, effector: str,
                       carried: Region | None = None, contact: Region | None = None,
                       opening: float | None = None) -> dict:
        self._hand(effector)
        worker = self.motion_analysis.get(effector)
        if worker is None:
            raise OperationStopped('unknown', 'Motion analysis is not configured for this effector')
        return worker.analyze(targets, points, carried=carried, contact=contact, opening=opening, effector=effector)

    def read_tcp(self, *, effector: str) -> Pose:
        hand = self._hand(effector)
        native = np.asarray(getattr(self.native_robot, 'get_' + effector + '_tcp_pose')())
        rotation = Rotation.from_quat(native[[4, 5, 6, 3]]).as_matrix() @ hand['native_from_public']
        return Pose(tuple(native[:3]), tuple(Rotation.from_matrix(rotation).as_quat()))

    def set_motion_scene(self, *, effector, carried=None, contact=None):
        self._hand(effector)
        if carried is not None:
            local = rebase_pose(carried.pose, self.read_tcp(effector=effector), WORLD_ORIGIN)
            carried = Region(carried.sequence, local, carried.extent)
        self.motion_scenes[effector] = carried, contact
        return {'status': 'configured', **self.read_motion_scene(effector=effector)}

    def read_motion_scene(self, *, effector):
        self._hand(effector)
        carried, contact = self.motion_scenes.get(effector, (None, None))
        if carried is not None:
            world = rebase_pose(carried.pose, WORLD_ORIGIN, self.read_tcp(effector=effector))
            carried = Region(carried.sequence, world, carried.extent)
        return {'carried': carried, 'contact': contact}

    def read_gripper_width(self, *, effector: str, opening: float = 1.) -> float:
        if not np.isfinite(opening) or not 0 <= opening <= 1:
            raise ValueError('Use a normalized gripper opening in [0, 1]')
        return self._hand(effector)['max_width'] * opening

    def read_gripper(self, *, effector: str) -> GripperState:
        hand = self._hand(effector)
        position = hand['entity'].get_qpos()[hand['joint_index']]
        opening = float(np.clip((position - hand['closed']) / (hand['opened'] - hand['closed']), 0, 1))
        contacts = [False] * len(hand['fingers'])
        for contact in self.native_env.scene.get_contacts():
            bodies = [body.entity.per_scene_id for body in contact.bodies]
            for index, finger in enumerate(hand['fingers']):
                if any(bodies[side] in finger and bodies[1 - side] not in self.robot_links for side in (0, 1)):
                    contacts[index] = True
        width = opening * hand['max_width']
        return GripperState(opening, width, bool(width > .002 and all(contacts)))

    def move_tcp(self, target: Pose, *, effector: str, timeout_s: float = 8.,
                 position_tolerance_m: float = .01, rotation_tolerance_rad: float = .12,
                 stop_on_stall: bool = False) -> Result:
        self._hand(effector)
        result = self._move_tcp_targets({effector: target}, timeout_s,
                                        position_tolerance_m, rotation_tolerance_rad)
        value = result.value.get(effector) if isinstance(result.value, dict) else result.value
        return Result(result.status, result.message, value)

    def move_tcps(self, targets: dict[str, Pose], *, timeout_s: float = 8.,
                  position_tolerance_m: float = .01, rotation_tolerance_rad: float = .12) -> Result:
        if not isinstance(targets, dict) or set(targets) != set(self.hands):
            return Result('failure', 'Provide a target for each of the two effectors')
        return self._move_tcp_targets(targets, timeout_s, position_tolerance_m, rotation_tolerance_rad)

    def _move_tcp_targets(self, targets, timeout_s, position_tolerance_m, rotation_tolerance_rad):
        if any(not isinstance(target, Pose) for target in targets.values()) or any(not isfinite(v) or v <= 0 for v in
                (timeout_s, position_tolerance_m, rotation_tolerance_rad)):
            return Result('failure', 'Use a Pose and positive finite motion limits')
        planner = self.motion_analysis.get(next(iter(targets)))
        if planner is None or self.cameras is None:
            return Result('unknown', 'The cuRobo runtime and calibrated RGB-D are required for motion')
        clouds = []
        for name in self.cameras.cameras:
            frame = self.cameras.capture(camera=name)
            points = point_cloud(frame)[::4, ::4].reshape(-1, 3)
            clouds.append(points[np.isfinite(points).all(axis=1)])
        points = np.concatenate(clouds) if clouds else np.empty((0, 3))
        scenes = {hand: self.read_motion_scene(effector=hand) for hand in self.hands}
        plan = planner.plan(targets, points, execution_scenes=scenes)
        if plan['status'] != 'found':
            return Result('failure', 'cuRobo did not find a path', plan)
        rows, dt = plan['trajectory'], plan['dt']
        if (len(rows) - 1) * dt > timeout_s:
            return Result('failure', 'Planned path exceeds motion timeout')
        timestep = self.native_env.scene.get_timestep()
        names = tuple(rows[0])
        positions = np.array([[row[name] for name in names] for row in rows])
        times = np.arange(len(rows)) * dt
        playback = np.minimum(np.arange(ceil(times[-1] / timestep) + 1) * timestep, times[-1])
        samples = np.stack([np.interp(playback, times, values) for values in positions.T], axis=1)
        report = planner.check_joint_path([dict(zip(names, row)) for row in samples], points, execution_scenes=scenes)
        if report['status'] != 'clear':
            status = 'failure' if report['status'] == 'collision' else 'unknown'
            return Result(status, 'cuRobo did not clear the joint playback', report)
        columns = {name: index for index, name in enumerate(names)}
        arm_columns = {hand: [columns[self.motion_prefixes[hand] + joint.name]
                             for joint in getattr(self.native_robot, hand + '_arm_joints')]
                       for hand in targets}
        self._begin_control()
        for index, row in enumerate(samples):
            for hand, selected in arm_columns.items():
                velocity = (samples[index + 1, selected] - row[selected]) / timestep if index + 1 < len(samples) else 0.
                self.native_robot.set_arm_joints(row[selected], np.broadcast_to(velocity, len(selected)), hand)
            if self._step_control():
                break
        measured, errors = {}, []
        for effector, target in targets.items():
            pose = self.read_tcp(effector=effector)
            measured[effector] = pose
            distance = float(np.linalg.norm(np.asarray(target.position) - pose.position))
            angle = float((Rotation.from_quat(target.quaternion) * Rotation.from_quat(pose.quaternion).inv()).magnitude())
            if distance > position_tolerance_m or angle > rotation_tolerance_rad:
                error = f'Measured TCP error: {distance:.4f} m, {angle:.3f} rad'
                errors.append(f'{effector}: {error}' if len(targets) > 1 else error)
        reached = not errors
        if not reached:
            self._hold_measured_arms()
        return Result('success' if reached else 'failure', '; '.join(errors), measured)

    def _begin_control(self):
        env = self.native_env
        if env.eval_success:
            raise EpisodeEnded('native_success')
        if env.take_action_cnt >= env.step_lim:
            raise EpisodeEnded('horizon')
        env.take_action_cnt += 1

    def _step_control(self) -> bool:
        env = self.native_env
        env.scene.step()
        env._update_render()
        if env.check_success():
            env.eval_success = True
        return env.eval_success

    def _hold_measured_arms(self):
        # Unfinished drive goals must not resume during subsequent gripper ticks.
        # This changes controller targets without advancing or resetting physics.
        positions = {arm: getattr(self.native_robot, 'get_' + arm + '_arm_real_jointState')()[:-1]
                     for arm in self.hands}
        for arm, joints in positions.items():
            self.native_robot.set_arm_joints(joints, np.zeros_like(joints), arm)

    def set_gripper(self, opening: float, *, effector: str, duration_s: float = .8,
                    tolerance: float = .05) -> Result:
        hand = self._hand(effector)
        if (not all(isfinite(v) for v in (opening, duration_s, tolerance))
                or not 0 <= opening <= 1 or duration_s <= 0 or not 0 < tolerance <= 1):
            return Result('failure', 'Use a normalized opening and positive duration/tolerance')
        scene = self.native_env.scene
        native_opening = opening
        if 0 < opening < 1:
            # Native command scales may extend beyond physical joint limits.
            # Match the same measured jaw geometry used by proposal screening.
            closed, opened = getattr(self.native_robot, effector + '_gripper_scale')
            target = hand['closed'] + opening * (hand['opened'] - hand['closed'])
            native_opening = float((target - closed) / (opened - closed))
        self._begin_control()
        for _ in range(ceil(duration_s / scene.get_timestep())):
            self.native_robot.set_gripper(native_opening, effector, gripper_eps=0.)
            if self._step_control():
                break
            measured = self.read_gripper(effector=effector)
            assert measured.opening is not None
            if opening != 0 and abs(measured.opening - opening) <= tolerance:
                break
        measured = self.read_gripper(effector=effector)
        assert measured.opening is not None
        if measured.holding is False:
            self.motion_scenes.pop(effector, None)
        reached = abs(measured.opening - opening) <= tolerance or (opening == 0 and measured.holding)
        return Result('success' if reached else 'failure',
                      '' if reached else 'Measured gripper did not reach the requested opening', measured)


class RoboTwinCameraActions(CameraCapture):
    def __init__(self, native_env):
        self.native_env = native_env
        cameras = native_env.cameras
        native = dict(zip(cameras.static_camera_name, cameras.static_camera_list))
        native.update(left_camera=cameras.left_camera, right_camera=cameras.right_camera)
        names = {'scene': 'head_camera', 'left_wrist': 'left_camera',
                 'right_wrist': 'right_camera', 'front': 'front_camera'}
        self.cameras = {public: native[name] for public, name in names.items() if name in native}

    def capture(self, *, camera: str) -> CameraFrame:
        if camera not in self.cameras:
            raise OperationStopped('failure', f'Unknown camera: {camera}')
        self.native_env._update_render()
        native = self.cameras[camera]
        native.take_picture()
        rgb = np.clip(native.get_picture('Color')[..., :3] * 255, 0, 255).astype(np.uint8)
        # SAPIEN's Position texture uses OpenGL camera coordinates in metres.
        depth = -native.get_picture('Position')[..., 2].astype(np.float64)
        depth[~np.isfinite(depth) | (depth <= 0)] = np.nan
        camera_from_world = np.eye(4)
        camera_from_world[:3, :] = native.get_extrinsic_matrix()
        intrinsics = np.asarray(native.get_intrinsic_matrix(), dtype=float).copy()
        # Renderer rays sample (column + .5, row + .5); public pixel centers
        # are indexed by integer column and row, as in the shared projection code.
        intrinsics[:2, 2] -= .5
        return CameraFrame(rgb, depth, intrinsics,
                           np.linalg.inv(camera_from_world))


class RoboTwinTask:
    """Own native scene setup, frozen initialization, evaluation and lifecycle."""

    def __init__(self, config: Mapping[str, Any]):
        self.config = dict(config['case'])
        self.case = RoboTwinCase.from_dict(self.config)
        self.root = Path(config['root']).resolve(strict=True)
        self.native_env = None
        self.temporary = tempfile.TemporaryDirectory(prefix='disproof-rua-native-')
        self.previous_cwd = Path.cwd()
        try:
            os.chdir(self.root)
            configuration = yaml.safe_load((self.root / 'env_cfg/task_config' / (self.case.scene + '.yml')).read_text())
            registry = yaml.safe_load((self.root / 'env_cfg/task_config/_embodiment_config.yml').read_text())
            selected = EMBODIMENTS[self.case.embodiment]
            configuration.update(task_name=self.case.task, seed=self.case.seed, now_ep_num=0,
                                 render_freq=0, collect_data=False, eval_video_log=False,
                                 eval_mode=self.case.split not in ('training', 'train'),
                                 need_plan=True, save_path=self.temporary.name, embodiment=selected,
                                 dual_arm_embodied=len(selected) == 1)
            configuration['data_type'].update(depth=True, pointcloud=False, mesh_segmentation=False,
                                               actor_segmentation=False)
            if len(selected) == 3:
                configuration['embodiment_dis'] = selected[2]
            for arm, body in [('left', selected[0]), ('right', selected[0] if len(selected) == 1 else selected[1])]:
                folder = (self.root / registry[body]['file_path']).resolve()
                configuration[arm + '_robot_file'] = str(folder)
                configuration[arm + '_embodiment_config'] = yaml.safe_load((folder / 'config.yml').read_text())
            self.configuration = configuration
            random.seed(self.case.seed)
            np.random.seed(self.case.seed)
            module = importlib.import_module('envs.' + self.case.task)
            self.native_env = getattr(module, self.case.task)()
            self.native_env.load_robot = self._load_robot_at_declared_home
            self.native_env.setup_demo(**configuration)
            # Select native training assets during initialization, then use the
            # native online evaluation path with this case's explicit horizon.
            self.native_env.eval_mode = True
            self.native_env.step_lim = self.case.max_steps
            self.native_env._update_render()
            self.configuration_sha256 = self._configuration_hash()
            state_id = self.config.get('initial_state_id')
            if state_id is None:
                self._canonicalize_initial_state()
            else:
                if not re.fullmatch(r'[a-zA-Z0-9_-]+', state_id):
                    raise ValueError('Invalid frozen-state identifier')
                directory = Path(config['initial_state_root']) / state_id
                metadata = json.loads((directory / 'metadata.json').read_text())
                if metadata.get('case') != public_value(self.case):
                    raise ValueError('Frozen snapshot metadata differs from the selected case')
                if (metadata.get('configuration_sha256') != self.configuration_sha256
                        or self.config.get('configuration_sha256') != self.configuration_sha256):
                    raise ValueError('Native scene configuration differs from the frozen scene')
                physics, poses = (directory / 'physics.bin').read_bytes(), (directory / 'poses.bin').read_bytes()
                if hashlib.sha256(physics + poses).hexdigest() != self.config['initial_state_sha256']:
                    raise ValueError('Frozen initial state files changed')
                self.native_env.scene.physx_system.unpack(physics)
                self.native_env.scene.unpack_poses(poses)
                self.native_env._update_render()
            self.initial_state_sha256 = self.state_hash()
            if state_id is not None and self.initial_state_sha256 != self.config['initial_state_sha256']:
                raise ValueError('Native state differs after restoring the frozen initialization')
            if self.native_env.check_success():
                raise ValueError('Task is already successful at initialization')
            description = json.loads((self.root / 'description/task_instruction' / (self.case.task + '.json')).read_text())
            self.instruction = description['full_description']
            if self.config.get('instruction') and self.config['instruction'] != self.instruction:
                raise ValueError('Task instruction differs from the frozen native description')
        except BaseException:
            self.close()
            raise

    def _configuration_hash(self):
        """Fingerprint regenerated asset parameters privately, before restoring physics."""
        assert self.native_env is not None
        native_types = importlib.import_module('envs.utils.actor_utils')
        actors = {}

        def collect(name, value):
            if isinstance(value, native_types.Actor):
                actors[name] = {'type': type(value).__name__, 'parameters': public_value(value.config)}
            elif isinstance(value, (list, tuple)):
                for index, item in enumerate(value):
                    collect(f'{name}/{index}', item)
            elif isinstance(value, dict):
                for key, item in value.items():
                    collect(f'{name}/{key}', item)

        for name, value in vars(self.native_env).items():
            collect(name, value)
        configuration = {key: value for key, value in self.configuration.items() if key != 'save_path'}
        encoded = json.dumps(public_value({'configuration': configuration, 'actors': actors,
                                          'native_info': self.native_env.info}), sort_keys=True)
        encoded = encoded.replace(str(self.root), '<native_root>')
        return hashlib.sha256(encoded.encode()).hexdigest()

    def _load_robot_at_declared_home(self, **configuration):
        """Load the native articulation without constructing native policy planners."""
        assert self.native_env is not None
        robot_type = importlib.import_module('envs.robot').Robot
        robot = robot_type(self.native_env.scene, False, **configuration)
        self.native_env.robot = robot
        robot.communication_flag = False
        robot.init_joints()
        for arm in ('left', 'right'):
            entity = getattr(robot, arm + '_entity')
            for link in entity.get_links():
                link.set_mass(1)  # Match the native scene loader.
            active = entity.get_active_joints()
            positions = entity.get_qpos().copy()
            for joint, value in zip(getattr(robot, arm + '_arm_joints'), getattr(robot, arm + '_homestate')):
                positions[active.index(joint)] = value
            entity.set_qpos(positions)
            entity.set_qvel(np.zeros_like(positions))

    def _canonicalize_initial_state(self):
        """Freeze a stable native serialization without advancing simulation."""
        assert self.native_env is not None
        scene = self.native_env.scene
        for _ in range(4):
            physics, poses = scene.physx_system.pack(), scene.pack_poses()
            scene.physx_system.unpack(physics)
            scene.unpack_poses(poses)
            self.native_env._update_render()
            if scene.physx_system.pack() == physics and scene.pack_poses() == poses:
                return
        raise ValueError('Native initial-state serialization did not stabilize')

    def state_hash(self):
        assert self.native_env is not None
        scene = self.native_env.scene
        return hashlib.sha256(scene.physx_system.pack() + scene.pack_poses()).hexdigest()

    def save_initial_state(self, directory: Path):
        assert self.native_env is not None
        directory.mkdir(parents=True, exist_ok=False)
        scene = self.native_env.scene
        (directory / 'physics.bin').write_bytes(scene.physx_system.pack())
        (directory / 'poses.bin').write_bytes(scene.pack_poses())
        metadata = {'case': public_value(self.case), 'configuration': self.configuration, 'native_info': self.native_env.info,
                    'instruction': self.instruction, 'initial_state_sha256': self.state_hash(),
                    'configuration_sha256': self.configuration_sha256}
        (directory / 'metadata.json').write_text(json.dumps(public_value(metadata), indent=2) + '\n')

    @property
    def steps(self):
        assert self.native_env is not None
        return self.native_env.take_action_cnt

    def evaluate(self):
        assert self.native_env is not None
        success = self.native_env.eval_success or bool(self.native_env.check_success())
        return TaskResult(bool(success), self.steps >= self.case.max_steps)

    def close(self):
        try:
            if self.native_env is not None:
                native, self.native_env = self.native_env, None
                native.close_env(clear_cache=True)
        finally:
            os.chdir(self.previous_cwd)
            self.temporary.cleanup()


@contextmanager
def open_adapter(config: Mapping[str, Any]):
    if not config.get('curobo_python'):
        raise ValueError('RoboTwin requires curobo_python for native joint playback')
    task = RoboTwinTask(config)
    try:
        assert task.native_env is not None
        robot = RoboTwinRobotActions(task.native_env, task.native_env.robot)
        cameras = RoboTwinCameraActions(task.native_env)
        robot.cameras = cameras
        base = task.native_env.robot.left_entity_origion_pose
        base_pose = Pose(tuple(base.p), tuple(np.asarray(base.q)[[1, 2, 3, 0]]))
        setup = AdapterSetup(
            RobotSpec(RoboTwinRobot, robot, {'base_pose': base_pose,
                                           'effectors': {arm: hand['max_width'] for arm, hand in robot.hands.items()}}),
            {name: CameraSpec(RoboTwinCamera, cameras) for name in cameras.cameras}, task,
            (task.root,),
        )
        setup = with_segmentation(setup, config.get('segmentation_endpoint'))
        geometry_path = config.get('grasp_geometry_path')
        if config.get('grasp_geometry_sha256'):
            if geometry_path is None or hashlib.sha256(Path(geometry_path).read_bytes()).hexdigest() != config['grasp_geometry_sha256']:
                raise ValueError('Frozen gripper calibration changed')
        setup = with_grasp_model(setup, config.get('grasp_model_endpoint'), geometry_path)
        with with_robotwin_motion_analysis(setup, config.get('curobo_python')) as setup:
            if robot.grasp_geometry is not None:
                for arm in robot.hands:
                    binding = robot.grasp_geometry['effectors'][arm]
                    if binding.get('hardware_signature') != hardware_signature(robot, arm):
                        raise ValueError(f'Gripper calibration does not match the native {arm} hardware')
                    robot.read_grasp_geometry(effector=arm)
            yield setup
    finally:
        task.close()
