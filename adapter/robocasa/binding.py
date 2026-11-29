"""RoboCasa365 device bindings and native case lifecycle for PandaOmron.

Native measurements and controllers stay here. The public SDK receives ordinary
mobile-manipulator and RGB-D camera capabilities, without task or simulator state.
"""
from contextlib import contextmanager
from dataclasses import dataclass, fields
import hashlib
import json
from math import isfinite
from pathlib import Path
import random
from typing import Any, Generator, Mapping

import numpy as np
import robocasa
from robocasa.utils.dataset_registry import ATOMIC_TASK_DATASETS, COMPOSITE_TASK_DATASETS
from robocasa.utils.env_utils import create_env
from robosuite.utils import camera_utils
from scipy.spatial.transform import Rotation

from disproof_rua.types import (
    AdapterSetup, CameraSpec, RobotSpec, CameraFrame, ElevationState, EpisodeEnded, GripperState, OperationStopped, Pose, Region, Result, TaskResult
)
from disproof_rua.camera.actions import CameraCapture
from disproof_rua.camera import Camera, Observation, RegionMeasurement
from disproof_rua.robot.actions import BaseMotion, CartesianMotion, ElevationControl, GripperControl, GraspInference, MotionAnalysis
from disproof_rua.robot.library import motion_stalled
from disproof_rua.robot import ArmState, Robot, Motion, GripperMotion, Grasping, Placing, Navigation, Elevation
from adapter.common.perception import with_segmentation
from adapter.common.grasp_model import with_grasp_model, infer_grasps, geometry_at_opening
from adapter.common.motion_analysis import with_motion_analysis


# These native task choices are omitted from RoboCasa's episode metadata.
# Restore them with the physical snapshot; they define the goal, not a policy.
EPISODE_PARAMETERS = ('drawer_side', 'choice')


@dataclass(frozen=True)
class RoboCasaCase:
    task: str
    max_steps: int
    seed: int = 0
    embodiment: str = "panda_omron"
    native_split: str = "pretrain"

    def __post_init__(self):
        if not self.task or self.seed < 0 or self.max_steps <= 10:
            raise ValueError("Use a native task, nonnegative seed and a positive episode budget")
        if self.native_split not in ("pretrain", "target"):
            raise ValueError("RoboCasa split must be pretrain or target")
        if self.embodiment != "panda_omron":
            raise ValueError("This native adapter supports the PandaOmron embodiment")

    @classmethod
    def from_dict(cls, values):
        case = {field.name: values[field.name] for field in fields(cls) if field.name in values}
        if "max_steps" not in case:
            registry = {**ATOMIC_TASK_DATASETS, **COMPOSITE_TASK_DATASETS}
            horizon = registry[case["task"]]["horizon"]
            if not isinstance(horizon, int) or horizon <= 0:
                raise ValueError("Native task must declare a positive integer horizon")
            case["max_steps"] = 2 * horizon
        return cls(**case)


class RoboCasaRobot(Motion, GripperMotion, Grasping, Placing, Navigation, Elevation, Robot):
    """Private mobile-device assembly over shared manipulation capabilities."""


class RoboCasaCamera(Observation, RegionMeasurement, Camera):
    """Private camera assembly over shared observation and measurement skills."""


class RoboCasaRobotActions(CartesianMotion, GripperControl, BaseMotion, ElevationControl, GraspInference, MotionAnalysis):
    """Translate world-frame device requests into measured native control."""

    def __init__(self, native_env, native_robot):
        self.native_env = native_env
        self.native_robot = native_robot
        self.arm = "right"
        self.controller = native_robot.composite_controller
        self.arm_controller = self.controller.part_controllers[self.arm]
        if self.arm_controller.input_type != "delta" or self.arm_controller.input_ref_frame != "base":
            raise ValueError("Expected the native base-frame delta arm controller")
        self.gripper = native_robot.gripper[self.arm]
        self.grip_command = -1.0
        self.grasp_model_endpoint: str | None = None
        self.grasp_geometry: dict | None = None
        self.motion_analysis = None
        self.base_site = native_robot.robot_model.base.correct_naming("center")
        self.torso_joint = native_robot.robot_model.torso_joints[0]
        self.torso_controller = self.controller.part_controllers['torso']
        self.elevation_target_m: float | None = None
        model = native_env.sim.model
        self.finger_sets = [
            {model.geom_name2id(name) for name in self.gripper.important_geoms[side]}
            for side in ("left_finger", "right_finger")
        ]
        self.gripper_geom_ids = {model.geom_name2id(name) for name in self.gripper.contact_geoms}
        ranges = [model.jnt_range[model.joint_name2id(name)] for name in self.gripper.joints]
        self.max_opening_m = float(sum(max(abs(low), abs(high)) for low, high in ranges))
        if self.max_opening_m <= 0:
            raise ValueError("Native gripper does not declare a positive jaw range")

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
        sim.forward()
        site = self.native_robot.eef_site_id[self.arm]
        position = sim.data.site_xpos[site].copy()
        orientation = Rotation.from_matrix(sim.data.site_xmat[site].reshape(3, 3))
        jaw_positions = [sim.data.get_joint_qpos(name) for name in self.gripper.joints]
        width = float(np.clip(np.sum(np.abs(jaw_positions)), 0, self.max_opening_m))
        contacts = [False, False]
        for contact in sim.data.contact[:sim.data.ncon]:
            for index, finger in enumerate(self.finger_sets):
                if ((contact.geom1 in finger and contact.geom2 not in self.gripper_geom_ids)
                        or (contact.geom2 in finger and contact.geom1 not in self.gripper_geom_ids)):
                    contacts[index] = True
        # Thin material can be held below 4 mm; width does not veto pad contact.
        holding = bool(all(contacts))
        return ArmState(
            Pose(tuple(position), tuple(orientation.as_quat())),
            GripperState(width / self.max_opening_m, width, holding),
        )

    def _step(self, *, arm=None, base=None, base_mode=False):
        if base is not None:
            # Public base commands refer to the measured centre site. Native
            # planar joints rotate about another point; cancel the centre's
            # yaw-induced velocity before binding the body-frame command.
            pose = self.read_base()
            controller = self.controller.part_controllers['base']
            jacobian = self.native_env.sim.data.get_site_jacp(self.base_site).reshape(3, -1)
            yaw_speed = base[2] * (controller.actuator_max[2] - controller.actuator_min[2]) / 2
            yaw_motion = jacobian[:, controller.qvel_index[2]] * yaw_speed
            correction = Rotation.from_quat(pose.quaternion).inv().apply(yaw_motion)
            base = np.asarray(base, dtype=float).copy()
            base[:2] -= correction[:2]
            base = np.clip(base, *controller.control_limits)
        action = self.controller.create_action_vector({
            self.arm: np.zeros(6) if arm is None else arm,
            self.arm + "_gripper": np.array([self.grip_command]),
            "base": np.zeros(3) if base is None else base,
            "torso": self._elevation_command(),
            "base_mode": 1 if base_mode else -1,
        })
        self.native_env.step(action)

    def _elevation_command(self):
        if self.elevation_target_m is None:
            return np.zeros(1)  # Retain native behaviour until explicitly adjusted.
        measured = float(self.native_env.sim.data.get_joint_qpos(self.torso_joint))
        delta = (self.elevation_target_m - measured) / float(self.torso_controller.output_max[0])
        return np.clip(np.array([delta]), self.torso_controller.input_min, self.torso_controller.input_max)

    def read_elevation(self) -> ElevationState:
        sim = self.native_env.sim
        joint_id = sim.model.joint_name2id(self.torso_joint)
        return ElevationState(float(sim.data.get_joint_qpos(self.torso_joint)),
                              (float(sim.model.jnt_range[joint_id][0]), float(sim.model.jnt_range[joint_id][1])))

    def move_elevation(self, height_m: float, *, timeout_s: float = 8.,
                       tolerance_m: float = .005) -> Result:
        measured = self.read_elevation()
        if (not all(isfinite(v) for v in (height_m, timeout_s, tolerance_m))
                or min(timeout_s, tolerance_m) <= 0
                or not measured.limits_m[0] <= height_m <= measured.limits_m[1]):
            return Result('failure', 'Use a height within native limits and positive execution limits', measured)
        self.elevation_target_m = height_m
        reached = False
        try:
            # Follow the measured support frame with the arm; no world-fixed TCP
            # goal should fight the vertical motion. Keep existing jaw commands.
            self.controller.update_state()
            self.arm_controller.update(force=True)
            self.arm_controller.set_goal_update_mode('achieved')
            self.arm_controller.set_goal(np.zeros(6))
            steps = max(1, int(timeout_s * self.native_env.control_freq))
            for index in range(steps + 1):
                measured = self.read_elevation()
                velocity = float(self.native_env.sim.data.get_joint_qvel(self.torso_joint))
                if abs(measured.height_m - height_m) <= tolerance_m and abs(velocity) <= .01:
                    reached = True
                    break
                if index < steps:
                    self._step(base_mode=True)
            return Result('success' if reached else 'failure',
                          '' if reached else 'Support did not settle at the requested height', measured)
        finally:
            if not reached:
                # A timeout/episode interruption must not leave a hidden upward
                # command running during the next Cartesian or gripper action.
                self.elevation_target_m = self.read_elevation().height_m

    def read_tcp(self, *, effector: str) -> Pose:
        if effector != "arm":
            raise OperationStopped("failure", f"Unknown effector: {effector}")
        return self._state().pose

    def read_gripper_width(self, *, effector: str, opening: float = 1.) -> float:
        if effector != 'arm':
            raise OperationStopped('failure', f'Unknown effector: {effector}')
        if not np.isfinite(opening) or not 0 <= opening <= 1:
            raise ValueError('Use a normalized gripper opening in [0, 1]')
        return self.max_opening_m * opening

    def read_gripper(self, *, effector: str) -> GripperState:
        if effector != "arm":
            raise OperationStopped("failure", f"Unknown effector: {effector}")
        grip = self._state().gripper
        if grip is None:
            raise OperationStopped('unknown', 'Native gripper measurement is unavailable')
        return grip

    def move_tcp(self, target: Pose, *, effector: str, timeout_s: float = 8.,
                 position_tolerance_m: float = .01, rotation_tolerance_rad: float = .12,
                 stop_on_stall: bool = False) -> Result:
        if effector != "arm":
            return Result("failure", f"Unknown effector: {effector}")
        limits = (timeout_s, position_tolerance_m, rotation_tolerance_rad)
        if not isinstance(target, Pose) or any(not isfinite(value) or value <= 0 for value in limits):
            return Result("failure", "Use a Pose and positive finite motion limits")
        wanted = Rotation.from_quat(target.quaternion)
        frequency = self.native_env.control_freq
        samples = []
        stalled = False
        for index in range(max(1, int(timeout_s * frequency))):
            measured = self._state()
            displacement = np.asarray(target.position) - measured.pose.position
            rotation = (wanted * Rotation.from_quat(measured.pose.quaternion).inv()).as_rotvec()
            distance, angle = float(np.linalg.norm(displacement)), float(np.linalg.norm(rotation))
            if distance <= position_tolerance_m and angle <= rotation_tolerance_rad:
                break
            if stop_on_stall:
                samples.append((index / frequency, distance, angle))
                if motion_stalled(samples, position_tolerance_m=position_tolerance_m,
                                  rotation_tolerance_rad=rotation_tolerance_rad):
                    stalled = True
                    break
            _, origin_rotation = self.controller.get_controller_base_pose(self.arm)
            local_error = np.r_[origin_rotation.T @ displacement, origin_rotation.T @ rotation]
            command = np.clip(.6 * local_error / self.arm_controller.output_max, -1, 1)
            self._step(arm=command)
        measured = self._state()
        distance = np.linalg.norm(np.asarray(target.position) - measured.pose.position)
        angle = (wanted * Rotation.from_quat(measured.pose.quaternion).inv()).magnitude()
        reached = distance <= position_tolerance_m and angle <= rotation_tolerance_rad
        message = "Measured TCP did not reach the requested pose"
        if stalled:
            message = f"TCP stalled before arrival; error {distance:.4f} m, {angle:.3f} rad. Inspect pose, grip and object before continuing or changing the goal"
        return Result("success" if reached else "failure",
                      "" if reached else message, measured.pose)

    def set_gripper(self, opening: float, *, effector: str, duration_s: float = .8,
                    tolerance: float = .05) -> Result:
        if effector != "arm":
            return Result("failure", f"Unknown effector: {effector}")
        if (not all(isfinite(value) for value in (opening, duration_s, tolerance))
                or not 0 <= opening <= 1 or duration_s <= 0 or not 0 < tolerance <= 1):
            return Result("failure", "Use a normalized opening and positive duration/tolerance")
        if opening == 0:
            self.grip_command = 1.
        elif opening == 1:
            self.grip_command = -1.
        for _ in range(max(1, int(duration_s * self.native_env.control_freq))):
            measured = self.read_gripper(effector=effector)
            if measured.opening is None:
                return Result("unknown", "Gripper opening is unmeasured", measured)
            # Contact can precede the native command reaching full closure.
            # Keep closing through the requested duration before lifting a load.
            if opening != 0 and abs(measured.opening - opening) <= tolerance:
                break
            if 0 < opening < 1:
                self.grip_command = -1. if measured.opening < opening else 1.
            self._step()
        measured = self.read_gripper(effector=effector)
        if measured.opening is None:
            return Result("unknown", "Gripper opening is unmeasured", measured)
        reached = abs(measured.opening - opening) <= tolerance or (opening == 0 and measured.holding)
        if 0 < opening < 1:
            self.grip_command = 0.
        return Result("success" if reached else "failure",
                      "" if reached else "Measured gripper did not reach the requested opening", measured)

    def read_base(self) -> Pose:
        sim = self.native_env.sim
        sim.forward()
        position = sim.data.get_site_xpos(self.base_site).copy()
        orientation = Rotation.from_matrix(sim.data.get_site_xmat(self.base_site))
        return Pose(tuple(position), tuple(orientation.as_quat()))

    def move_base(self, target: Pose, *, timeout_s: float = 20.) -> Result:
        if not isinstance(target, Pose) or not isfinite(timeout_s) or timeout_s <= 0:
            return Result("failure", "Use a base Pose and positive finite timeout")
        target_angles = Rotation.from_quat(target.quaternion).as_euler("xyz")
        if np.linalg.norm(target_angles[:2]) > .05:
            return Result("failure", "The base translates on the floor and turns; use an upright target orientation")
        # Base mode carries the arm's stored goal with the chassis. Anchor it to
        # the measured pose, including the native controller's frame conversion.
        self.controller.update_state()
        self.arm_controller.update(force=True)
        self.arm_controller.set_goal_update_mode("achieved")
        self.arm_controller.set_goal(np.zeros(6))
        integral = np.zeros(3)
        base_limits = self.controller.part_controllers['base'].control_limits
        for _ in range(max(1, int(timeout_s * self.native_env.control_freq))):
            measured = self.read_base()
            current_rotation = Rotation.from_quat(measured.quaternion)
            displacement = np.asarray(target.position) - measured.position
            yaw = target_angles[2] - current_rotation.as_euler("xyz")[2]
            yaw = float(np.arctan2(np.sin(yaw), np.cos(yaw)))
            if np.linalg.norm(displacement[:2]) <= .03 and abs(yaw) <= .05:
                break
            # Integrate in the world frame so turning does not rotate stored error.
            # Bound the correction to overcome drive friction without winding up
            # indefinitely against an obstacle; preserve the native speed limit.
            error = np.r_[displacement[:2], yaw]
            integral = np.clip(integral + 3 * error / self.native_env.control_freq, -.3, .3)
            velocity = 2 * error + integral
            local = current_rotation.inv().apply(np.r_[velocity[:2], 0.])
            self._step(base=np.clip(np.r_[local[:2], velocity[2]], *base_limits), base_mode=True)
        self._step(base_mode=True)
        measured = self.read_base()
        distance = np.linalg.norm(np.asarray(target.position[:2]) - measured.position[:2])
        yaw = (Rotation.from_quat(target.quaternion) * Rotation.from_quat(measured.quaternion).inv()).magnitude()
        reached = distance <= .03 and yaw <= .05
        return Result("success" if reached else "failure",
                      "" if reached else "Measured base did not reach the requested pose", measured)


class RoboCasaCameraActions(CameraCapture):
    def __init__(self, native_env, camera_names, *, image_size):
        self.native_env = native_env
        self.camera_names = dict(camera_names)
        self.image_size = image_size

    def capture(self, *, camera: str) -> CameraFrame:
        if camera not in self.camera_names:
            raise OperationStopped("failure", f"Unknown camera: {camera}")
        sim = self.native_env.sim
        sim.forward()
        name = self.camera_names[camera]
        rgb, depth = sim.render(width=self.image_size, height=self.image_size, camera_name=name, depth=True)
        return CameraFrame(
            rgb=np.ascontiguousarray(rgb[::-1]),
            depth=camera_utils.get_real_depth_map(sim, depth.squeeze()[::-1]),
            intrinsics=camera_utils.get_camera_intrinsic_matrix(sim, name, self.image_size, self.image_size),
            world_from_camera=camera_utils.get_camera_extrinsic_matrix(sim, name),
        )


class RoboCasaTask:
    """Own initialization, native success, step limits and cleanup for one case."""
    camera_names = {"scene": "robot0_agentview_left", "side": "robot0_agentview_right", "wrist": "robot0_eye_in_hand"}
    image_size = 256

    def __init__(self, config):
        self.case = RoboCasaCase.from_dict(config)
        self.config = dict(config)
        self.steps = 0
        self.success = False
        self.native_env = None

    def initialize(self, root: Path, initial_state_path: Path | None = None):
        if Path(robocasa.__file__).resolve().parent.parent != root:
            raise ValueError("Configured RoboCasa root differs from the installed native package")
        np.random.seed(self.case.seed)
        random.seed(self.case.seed)
        try:
            self.native_env = create_env(
                env_name=self.case.task, robots="PandaOmron", split=self.case.native_split,
                seed=self.case.seed, camera_names=list(self.camera_names.values()),
                camera_widths=self.image_size, camera_heights=self.image_size, camera_depths=True,
                control_freq=20, horizon=self.case.max_steps,
            )
            # CameraCapture renders on request, not on every internal controller step.
            self.native_env.use_camera_obs = False
            if initial_state_path is None:
                self.native_env.reset()
            else:
                self._restore_initial_scene(initial_state_path)
            self.native_step = self.native_env.step
            self.native_env.step = self.step
            robot = self.native_env.robots[0]
            neutral = robot.composite_controller.create_action_vector({"right_gripper": np.array([-1.]), "base_mode": -1})
            if initial_state_path is None:
                for _ in range(10):
                    if self.success:
                        break
                    self.step(neutral)
            else:
                self.success = bool(self.native_env._check_success())
            if self.success:
                raise ValueError("Task is already successful after reset and settling")
            self.instruction = self.native_env.get_ep_meta().get("lang", "")
            if not self.instruction:
                raise ValueError("Native task did not supply an instruction")
            compiled_xml = self.native_env.sim.model.get_xml()
            self.compiled_model_sha256 = hashlib.sha256(compiled_xml.encode()).hexdigest()
            if initial_state_path is None:
                self.model_xml = compiled_xml
            self.model_sha256 = hashlib.sha256(self.model_xml.encode()).hexdigest()
            if self.config.get("model_sha256") and self.config["model_sha256"] != self.model_sha256:
                raise ValueError("Frozen case changed: model_sha256")
            self.initial_state = self.native_env.sim.get_state().flatten()
            self.initial_state_sha256 = hashlib.sha256(self.initial_state.tobytes()).hexdigest()
            for field in ("model_sha256", "initial_state_sha256"):
                if self.config.get(field) and self.config[field] != getattr(self, field):
                    raise ValueError(f"Frozen case changed: {field}")
            if self.config.get("instruction") and self.config["instruction"] != self.instruction:
                raise ValueError("Native instruction differs from the frozen case")
        except BaseException:
            self.close()
            raise

    def _restore_initial_scene(self, state_path: Path):
        """Use the native dataset playback sequence with the qualified snapshot."""
        assert self.native_env is not None
        directory = state_path.parent
        state = np.load(state_path, allow_pickle=False)
        xml = (directory / "model.xml").read_text()
        if hashlib.sha256(state.tobytes()).hexdigest() != self.config.get("initial_state_sha256"):
            raise ValueError("Frozen state file does not match the case")
        if hashlib.sha256(xml.encode()).hexdigest() != self.config.get("model_sha256"):
            raise ValueError("Frozen XML file does not match the case")
        # MuJoCo reserialization normalizes MIME types and rounded quaternions;
        # hash the exact input model, and record its compiled serialization separately.
        self.model_xml = xml
        self.native_env.set_ep_meta(json.loads((directory / "episode_metadata.json").read_text()))
        self.native_env.reset()
        self.native_env.reset_from_xml_string(xml)
        self.native_env.sim.reset()
        self.native_env.sim.set_state_from_flattened(state)
        self.native_env.sim.forward()
        self.native_env.update_state()
        # The snapshot already includes the ten qualification settling steps.
        self.steps = self.native_env.timestep = 10
        self.native_env.cur_time = 10 * self.native_env.control_timestep
        controller = self.native_env.robots[0].composite_controller
        controller.update_state()
        for part in controller.part_controllers.values():
            part.update(force=True)
        controller.reset()
        if self.config.get('episode_parameters_sha256'):
            parameters = (directory / 'episode_parameters.json').read_bytes()
            if hashlib.sha256(parameters).hexdigest() != self.config['episode_parameters_sha256']:
                raise ValueError('Frozen native episode parameters changed')
            values = json.loads(parameters)
            if not set(values) <= set(EPISODE_PARAMETERS):
                raise ValueError('Unknown native episode parameter')
            for name, value in values.items():
                setattr(self.native_env, name, value)

    def episode_parameters(self):
        """Return native goal choices missing from the upstream playback metadata."""
        return {name: getattr(self.native_env, name) for name in EPISODE_PARAMETERS
                if hasattr(self.native_env, name)}

    def step(self, action):
        if self.native_env is None:
            raise EpisodeEnded("closed")
        if self.success:
            raise EpisodeEnded("native_success")
        if self.steps >= self.case.max_steps:
            raise EpisodeEnded("horizon")
        observation = self.native_step(action)
        self.steps += 1
        self.success = bool(self.native_env._check_success())
        return observation

    def evaluate(self) -> TaskResult:
        return TaskResult(self.success, self.steps >= self.case.max_steps)

    def close(self):
        if self.native_env is not None:
            native_env, self.native_env = self.native_env, None
            native_env.close()


@contextmanager
def open_adapter(config: Mapping[str, Any]) -> Generator[AdapterSetup, None, None]:
    root = Path(config["root"]).expanduser().resolve()
    task = RoboCasaTask(config["case"])
    state_path = None
    if config.get("initial_state_root"):
        state_root = Path(config["initial_state_root"]).expanduser().resolve()
        state_path = (state_root / config["case"]["id"] / "initial_state.npy").resolve()
        if not state_path.is_relative_to(state_root):
            raise ValueError("Initial state must be inside its configured directory")
    try:
        task.initialize(root, state_path)
        native_env = task.native_env
        assert native_env is not None
        actions = RoboCasaRobotActions(native_env, native_env.robots[0])
        cameras = RoboCasaCameraActions(native_env, task.camera_names, image_size=task.image_size)
        setup = with_segmentation(AdapterSetup(
            robot=RobotSpec(RoboCasaRobot, actions, parameters={"effectors": {"arm": actions.max_opening_m}}),
            cameras={name: CameraSpec(RoboCasaCamera, cameras) for name in task.camera_names},
            evaluator=task, private_paths=(root,) if state_path is None else (root, state_path.parent),
        ), config.get('segmentation_endpoint'))
        setup = with_grasp_model(setup, config.get('grasp_model_endpoint'), config.get('grasp_geometry_path'))
        with with_motion_analysis(setup, config.get('curobo_python'),
                                  site=native_env.robots[0].eef_site_id['right'],
                                  arm_joints=native_env.robots[0].robot_model.joints,
                                  finger_joints=native_env.robots[0].gripper['right'].joints,
                                  frequency=native_env.control_freq) as setup:
            yield setup
    finally:
        task.close()
