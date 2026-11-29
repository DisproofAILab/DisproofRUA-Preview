"""Single-file LIBERO-PRO integration: device Actions and optional native task evaluation.

Install the pinned native checkout using the editable_mode=compat command in the project README.
open_adapter owns native resources; the SDK assembles public devices and supervises them.
"""
from contextlib import contextmanager
from dataclasses import dataclass, fields
import hashlib
from math import isfinite
from pathlib import Path
from typing import Any, Generator, Mapping
import xml.etree.ElementTree as ET

import numpy as np
import torch
from scipy.spatial.transform import Rotation
from libero.libero.envs import OffScreenRenderEnv
from robosuite.utils import camera_utils

from disproof_rua.types import (
    AdapterSetup, RobotSpec, CameraSpec, CameraFrame, EpisodeEnded, GripperState, OperationStopped, Pose, Region, Result, TaskResult
)
from disproof_rua.robot.actions import CartesianMotion, GripperControl, GraspInference, MotionAnalysis
from disproof_rua.robot.library import motion_stalled
from disproof_rua.camera.actions import CameraCapture
from disproof_rua.robot import ArmState, Robot, Motion, GripperMotion, Grasping, Placing
from disproof_rua.camera import Camera, Observation, RegionMeasurement
from adapter.common.perception import with_segmentation
from adapter.common.grasp_model import with_grasp_model, infer_grasps, geometry_at_opening
from adapter.common.motion_analysis import with_motion_analysis


def _relocate_model_xml(xml: str, libero_base: Path) -> str:
    """Bind frozen asset references to this installation without changing the input file."""
    tree = ET.fromstring(xml)
    roots = {'libero': libero_base, 'robosuite': Path(camera_utils.__file__).resolve().parents[1]}
    for element in tree.iter():
        filename = element.get('file')
        if filename is None:
            continue
        parts = Path(filename).parts
        for package, root in roots.items():
            indices = [index for index, part in enumerate(parts) if part == package]
            if indices:
                element.set('file', str(root.joinpath(*parts[indices[-1] + 1:])))
                break
    return ET.tostring(tree, encoding='unicode')


@dataclass(frozen=True)
class LiberoCase:
    task: str
    max_steps: int
    seed: int = 0
    initial_state: int = 0
    variant: str = ''

    def __post_init__(self):
        if min(self.seed, self.initial_state) < 0 or self.max_steps <= 0:
            raise ValueError('Invalid native seed, initial state or horizon')

    @classmethod
    def from_dict(cls, config):
        case = {f.name: config[f.name] for f in fields(cls) if f.name in config}
        if 'max_steps' not in case:
            # Pinned OpenVLA/OFT suite reference; explicit archived budgets survive.
            horizons = {'libero_spatial': 220, 'libero_object': 280, 'libero_goal': 300,
                        'libero_10': 520, 'libero_90': 400}
            suite = case['task'].split('/')[0]
            if suite not in horizons:
                raise ValueError('Unknown LIBERO suite: provide an explicit max_steps budget')
            case['max_steps'] = 2 * horizons[suite]
        return cls(**case)


class LiberoPanda(Motion, GripperMotion, Grasping, Placing, Robot):
    """Private hardware assembly; manipulation procedures come from the shared SDK."""


class LiberoCamera(Observation, RegionMeasurement, Camera):
    """Private camera assembly over shared observation and measurement skills."""


class LiberoRobotActions(CartesianMotion, GripperControl, GraspInference, MotionAnalysis):
    def __init__(self, native_env, native_robot):
        self.native_env = native_env
        self.native_robot = native_robot
        self.grip_command = -1.
        self.grasp_model_endpoint: str | None = None
        self.grasp_geometry: dict | None = None
        self.motion_analysis = None
        model = native_env.sim.model
        self.pad_sets = [
            {model.geom_name2id(name) for name in native_robot.gripper.important_geoms[side]}
            for side in ('left_fingerpad', 'right_fingerpad')
        ]

    def analyze_motion(self, targets: list[Pose], points: np.ndarray, *, effector: str,
                       carried: Region | None = None, contact: Region | None = None,
                       opening: float | None = None) -> dict:
        if effector != 'arm' or self.motion_analysis is None:
            raise OperationStopped('unknown', 'Motion analysis is not configured for this effector')
        return self.motion_analysis.analyze(targets, points, carried=carried, contact=contact, opening=opening)

    def read_grasp_geometry(self, *, effector: str, opening: float = 1.) -> dict:
        if effector != 'arm' or self.grasp_geometry is None:
            raise OperationStopped('unknown', 'Gripper geometry is unavailable for this effector')
        return geometry_at_opening(self.grasp_geometry, opening)

    def infer_grasps(self, points: np.ndarray, *, effector: str, opening: float = 1.) -> dict:
        if effector != 'arm':
            raise OperationStopped('failure', f'Unknown effector: {effector}')
        return infer_grasps(self.grasp_model_endpoint, self.read_grasp_geometry(effector=effector, opening=opening), points)

    def _state(self):
        sim = self.native_env.sim
        native_robot = self.native_robot
        sim.forward()
        position = sim.data.site_xpos[native_robot.eef_site_id].copy()
        matrix = sim.data.site_xmat[native_robot.eef_site_id].reshape(3, 3).copy()
        qpos = np.asarray([sim.data.get_joint_qpos(name) for name in native_robot.gripper_joints])
        width = float(np.clip(abs(qpos[0] - qpos[1]), 0., .08))
        # Contact-pad readings only; no target identity or object-pose lookup.
        contacts = [False, False]
        pads = set.union(*self.pad_sets)
        for contact in sim.data.contact[:sim.data.ncon]:
            for index, finger in enumerate(self.pad_sets):
                if ((contact.geom1 in finger and contact.geom2 not in pads)
                        or (contact.geom2 in finger and contact.geom1 not in pads)):
                    contacts[index] = True
        # Thin material can be held below 4 mm; width does not veto pad contact.
        holding = bool(all(contacts))
        pose = Pose(tuple(position), tuple(Rotation.from_matrix(matrix).as_quat()))
        return ArmState(pose, GripperState(width / .08, width, holding))

    def read_tcp(self, *, effector: str) -> Pose:
        if effector != 'arm':
            raise OperationStopped('failure', f'Unknown effector: {effector}')
        return self._state().pose

    def read_gripper_width(self, *, effector: str, opening: float = 1.) -> float:
        if effector != 'arm':
            raise OperationStopped('failure', f'Unknown effector: {effector}')
        if not np.isfinite(opening) or not 0 <= opening <= 1:
            raise ValueError('Use a normalized gripper opening in [0, 1]')
        return .08 * opening

    def read_gripper(self, *, effector: str) -> GripperState:
        if effector != 'arm':
            raise OperationStopped('failure', f'Unknown effector: {effector}')
        grip = self._state().gripper
        if grip is None:
            raise OperationStopped('unknown', 'Native gripper measurement is unavailable')
        return grip

    def move_tcp(self, target: Pose, *, effector: str, timeout_s: float = 8., position_tolerance_m: float = .01,
                 rotation_tolerance_rad: float = .12, stop_on_stall: bool = False) -> Result:
        if effector != 'arm':
            return Result('failure', f'Unknown effector: {effector}')
        if not isinstance(target, Pose) or any(isinstance(v, bool) or not isinstance(v, (int, float))
                or not isfinite(v) or v <= 0 for v in (timeout_s, position_tolerance_m, rotation_tolerance_rad)):
            return Result('failure', 'Use a Pose and positive finite motion limits')
        wanted = Rotation.from_quat(target.quaternion)
        frequency = self.native_env.env.control_freq
        samples = []
        stalled = False
        for index in range(max(1, int(timeout_s * frequency))):
            state = self._state()
            delta = np.asarray(target.position) - state.pose.position
            rotation = (wanted * Rotation.from_quat(state.pose.quaternion).inv()).as_rotvec()
            distance, angle = float(np.linalg.norm(delta)), float(np.linalg.norm(rotation))
            if distance <= position_tolerance_m and angle <= rotation_tolerance_rad:
                break
            if stop_on_stall:
                samples.append((index / frequency, distance, angle))
                if motion_stalled(samples, position_tolerance_m=position_tolerance_m,
                                  rotation_tolerance_rad=rotation_tolerance_rad):
                    stalled = True
                    break
            control = np.r_[np.clip(.6 * delta / .05, -1, 1),
                            np.clip(.6 * rotation / .5, -1, 1), self.grip_command]
            self.native_env.step(control)
        measured = self._state()
        distance = np.linalg.norm(np.asarray(measured.pose.position) - target.position)
        angle = np.linalg.norm((wanted * Rotation.from_quat(measured.pose.quaternion).inv()).as_rotvec())
        reached = distance <= position_tolerance_m and angle <= rotation_tolerance_rad
        message = 'Measured TCP did not reach the requested pose'
        if stalled:
            message = f'TCP stalled before arrival; error {distance:.4f} m, {angle:.3f} rad. Inspect pose, grip and object before continuing or changing the goal'
        return Result('success' if reached else 'failure',
                      '' if reached else message, measured.pose)

    def set_gripper(self, opening: float, *, effector: str, duration_s: float = .8, tolerance: float = .05) -> Result:
        if effector != 'arm':
            return Result('failure', f'Unknown effector: {effector}')
        if (any(isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v)
                for v in (opening, duration_s, tolerance))
                or not 0 <= opening <= 1 or duration_s <= 0 or not 0 < tolerance <= 1):
            return Result('failure', 'Invalid opening, duration or tolerance')
        for _ in range(max(1, int(duration_s * 20))):
            measured = self.read_gripper(effector=effector).opening
            if measured is None:
                return Result('unknown', 'Gripper opening was not measured')
            self.grip_command = float(np.sign(measured - opening))
            self.native_env.step(np.r_[np.zeros(6), self.grip_command])
        if opening == 0:
            self.grip_command = 1.
        elif opening == 1:
            self.grip_command = -1.
        else:
            self.grip_command = 0.
        state = self.read_gripper(effector=effector)
        if opening == 0 and state.holding is True:
            return Result('success', value=state)
        if state.opening is None:
            return Result('unknown', 'Gripper opening was not measured', state)
        reached = abs(state.opening - opening) <= tolerance
        return Result('success' if reached else 'failure',
                      '' if reached else 'Measured gripper opening did not reach the requested value', state)


class LiberoCameraActions(CameraCapture):
    def __init__(self, native_env, camera_names, *, image_size=384):
        self.native_env = native_env
        self.camera_names = dict(camera_names)
        self.image_size = image_size

    def capture(self, *, camera: str) -> CameraFrame:
        if camera not in self.camera_names:
            raise OperationStopped('failure', f'Unknown camera: {camera}')
        sim = self.native_env.sim
        sim.forward()
        native_camera = self.camera_names[camera]
        rgb, depth = sim.render(
            width=self.image_size, height=self.image_size,
            camera_name=native_camera, depth=True,
        )
        return CameraFrame(
            rgb=np.ascontiguousarray(rgb[::-1]),
            depth=camera_utils.get_real_depth_map(sim, depth.squeeze()[::-1]),
            intrinsics=camera_utils.get_camera_intrinsic_matrix(
                sim, native_camera, self.image_size, self.image_size),
            world_from_camera=camera_utils.get_camera_extrinsic_matrix(sim, native_camera),
        )


class LiberoTask:
    """Own the native scene, its progress and resources for one episode."""
    camera_names = {'scene': 'agentview', 'wrist': 'robot0_eye_in_hand'}
    image_size = 384

    def __init__(self, config):
        self.config = dict(config)
        case = LiberoCase.from_dict(config)
        self.case = case
        self.max_steps = case.max_steps
        self.steps = 0
        self.success = False
        self.native_env = None

    def initialize(self, root: Path, initial_state_path: Path | None = None):
        case = self.case
        if case.variant not in ('', 'reference_alt'):
            raise ValueError(f'Unknown LIBERO scene configuration: {case.variant}')
        task_path = Path(case.task)
        if task_path.is_absolute() or '..' in task_path.parts or len(task_path.parts) != 2:
            raise ValueError('LIBERO task must be suite/task_name')
        base = root.expanduser().resolve() / 'libero/libero'
        bddl = base / 'bddl_files' / (case.task + '.bddl')
        initial = base / 'init_files' / (case.task + '.pruned_init')
        if not bddl.is_file() or not initial.is_file():
            raise FileNotFoundError(f'Missing native LIBERO files: {case.task}')
        for name, path in [('bddl_sha256', bddl), ('init_file_sha256', initial)]:
            if self.config.get(name) and hashlib.sha256(path.read_bytes()).hexdigest() != self.config[name]:
                raise ValueError(f'Frozen LIBERO input changed: {name}')
        scene = {}
        if case.variant == 'reference_alt':
            scene['scene_properties'] = {'floor_style': 'white-marble', 'wall_style': 'light-blue'}
        try:
            self.native_env = OffScreenRenderEnv(
                bddl_file_name=str(bddl), camera_names=list(self.camera_names.values()),
                camera_heights=self.image_size, camera_widths=self.image_size, camera_depths=True,
                horizon=case.max_steps, control_freq=20, ignore_done=True, **scene,
            )
            self.native_env.seed(case.seed)
            self.native_env.reset()
            states = torch.load(initial, map_location='cpu', weights_only=False)
            if case.initial_state >= len(states):
                raise ValueError('Initial-state index outside native state set')
            self.initial_state = np.asarray(states[case.initial_state])
            if initial_state_path is not None:
                xml = (initial_state_path.parent / 'model.xml').read_text()
                state = np.load(initial_state_path, allow_pickle=False)
                if hashlib.sha256(xml.encode()).hexdigest() != self.config.get('model_sha256'):
                    raise ValueError('Frozen LIBERO model changed')
                if hashlib.sha256(state.tobytes()).hexdigest() != self.config.get('initial_state_sha256'):
                    raise ValueError('Frozen LIBERO state changed')
                if not np.array_equal(state, self.initial_state):
                    raise ValueError('Frozen LIBERO state differs from the declared native state')
                settled = np.load(initial_state_path.parent / 'settled_state.npy', allow_pickle=False)
                if hashlib.sha256(settled.tobytes()).hexdigest() != self.config.get('settled_state_sha256'):
                    raise ValueError('Frozen LIBERO settled-state file changed')
                self.native_env.reset_from_xml_string(_relocate_model_xml(xml, base))
                self.initial_state = state
                self.native_env.set_init_state(settled)
                self.steps = self.native_env.env.timestep = 10
                self.native_env.env.cur_time = 10 * self.native_env.env.control_timestep
                self.success = bool(self.native_env.check_success())
            else:
                self.native_env.set_init_state(self.initial_state)
            self.native_step = self.native_env.step
            # Observe the SDK boundary transparently. Drivers just call native_env.step.
            self.native_env.step = self.step
            for _ in range(0 if initial_state_path is not None else 10):
                if self.success or self.steps >= self.max_steps:
                    break
                self.step(np.r_[np.zeros(6), -1.])
            if self.success:
                raise ValueError('Task is already successful after reset; exclude before freezing the batch')
            if self.config.get('settled_state_sha256'):
                measured = hashlib.sha256(self.native_env.get_sim_state().tobytes()).hexdigest()
                if measured != self.config['settled_state_sha256']:
                    raise ValueError('Frozen LIBERO settled state differs after restoration')
        except BaseException:
            self.close()
            raise

    def step(self, action):
        if self.native_env is None:
            raise EpisodeEnded('closed')
        if self.success:
            raise EpisodeEnded('native_success')
        if self.steps >= self.max_steps:
            raise EpisodeEnded('horizon')
        observation = self.native_step(action)
        self.steps += 1
        self.success = bool(self.native_env.check_success())
        return observation

    def evaluate(self) -> TaskResult:
        return TaskResult(self.success, self.steps >= self.max_steps)

    def close(self) -> None:
        if self.native_env is not None:
            native_env = self.native_env
            self.native_env = None
            native_env.close()



@contextmanager
def open_adapter(config: Mapping[str, Any]) -> Generator[AdapterSetup, None, None]:
    """Connect one case and declare its devices; cleanup also covers assembly failure."""
    root = Path(config['root']).expanduser().resolve()
    task = LiberoTask(config['case'])
    try:
        state_path = None
        if config.get('initial_state_root'):
            state_root = Path(config['initial_state_root']).expanduser().resolve()
            state_path = (state_root / config['case']['id'] / 'initial_state.npy').resolve()
            if not state_path.is_relative_to(state_root):
                raise ValueError('Frozen LIBERO state must stay under initial_state_root')
        task.initialize(root, state_path)
        native_env = task.native_env
        assert native_env is not None
        robot_actions = LiberoRobotActions(native_env, native_env.robots[0])
        camera_actions = LiberoCameraActions(native_env, task.camera_names, image_size=task.image_size)
        setup = with_segmentation(AdapterSetup(
            robot=RobotSpec(LiberoPanda, robot_actions, {'effectors': {'arm': .08}}),
            cameras={name: CameraSpec(LiberoCamera, camera_actions) for name in task.camera_names},
            evaluator=task, private_paths=(root,) if state_path is None else (root, state_path.parent),
        ), config.get('segmentation_endpoint'))
        setup = with_grasp_model(setup, config.get('grasp_model_endpoint'), config.get('grasp_geometry_path'))
        with with_motion_analysis(setup, config.get('curobo_python'),
                                  site=native_env.robots[0].eef_site_id,
                                  arm_joints=native_env.robots[0].robot_model.joints,
                                  finger_joints=native_env.robots[0].gripper.joints,
                                  frequency=native_env.env.control_freq) as setup:
            yield setup
    finally:
        task.close()
