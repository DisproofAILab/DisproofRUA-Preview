"""Native robosuite devices and task lifecycle; shared Skills own task strategy."""
from contextlib import ExitStack, contextmanager
import hashlib
from importlib.metadata import version
import inspect
import json
from math import isfinite
from pathlib import Path
import random
import tempfile
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
import robosuite as suite
# robosuite 1.5.2 is isolated from LIBERO's older robosuite environment.
from robosuite.controllers import load_composite_controller_config  # pyright: ignore[reportAttributeAccessIssue]
from robosuite.environments.base import REGISTERED_ENVS
from robosuite.utils import camera_utils
from robosuite.utils import transform_utils as native_transform
from scipy.spatial.transform import Rotation

from disproof_rua.camera import Camera, Observation, RegionMeasurement
from disproof_rua.camera.actions import CameraCapture
from disproof_rua.robot import (Robot, Motion, GripperMotion, Grasping, Placing,
                            CoordinatedLifting, Navigation, Elevation, Feasibility)
from disproof_rua.robot.actions import (CartesianMotion, CoordinatedMotion, GripperControl,
                                    BaseMotion, ElevationControl, MotionAnalysis, GraspInference)
from disproof_rua.robot.library import motion_stalled
from disproof_rua.types import (AdapterSetup, CameraSpec, RobotSpec, CameraFrame, Pose,
                            GripperState, ElevationState, Result, TaskResult, EpisodeEnded,
                            OperationStopped)
from adapter.common.motion_analysis import CuroboPlanner, mujoco_description, pose_dict
from adapter.common.perception import with_segmentation
from adapter.common.grasp_model import infer_grasps, with_grasp_model
from adapter.robosuite.grasp import GripperGeometry, opening_configuration, validate_opening_samples


VERSION = '1.5.2'
ROBOTS = ('Sawyer', 'Baxter', 'Tiago')
SINGLE_TASKS = ('Lift', 'Stack', 'PickPlace', 'NutAssembly', 'Door', 'Wipe', 'ToolHang')
DUAL_TASKS = ('TwoArmLift', 'TwoArmHandover', 'TwoArmTransport', 'TwoArmPegInHole')
GOALS = {
    'Lift': 'Lift the cube clear of the table.',
    'Stack': 'Stack the red cube on top of the green cube.',
    'PickPlace': 'Put milk, bread, cereal and can into their corresponding compartments in the target bin. '
        'In world XY, milk uses low X/low Y, bread high X/low Y, cereal low X/high Y, can high X/high Y.',
    'NutAssembly': 'Place the square nut onto the square peg and the round nut onto the round peg.',
    'Door': 'Open the door, operating its latch if necessary.',
    'Wipe': 'Wipe all dirt markers from the table using the attached wiping tool.',
    'ToolHang': 'Assemble the frame in its stand, then hang the tool on the frame.',
    'TwoArmLift': 'Lift the bottom of the pot at least 0.10 m above the tabletop using both handles.',
    'TwoArmHandover': 'Pass the hammer from the right hand to the left hand.',
    'TwoArmTransport': 'Move the payload from the source bin into the target bin, and move the trash '
        'from the target bin into the trash bin.',
    'TwoArmPegInHole': 'Insert the peg attached to the right end effector into the hole plate attached '
        'to the left end effector. Both tools are rigid attachments, without actuated grippers. '
        'TCP measurements report their native attachment frames; locate the tool surfaces through observations.',
}


def sawyer_joint_contact(xml):
    """Exclude the fixed base / first moving link's permanent joint contact.

    MuJoCo's parent filter exempts static parents. These two native shapes
    touch by construction, which otherwise locks the shoulder with friction.
    Keep every non-adjacent link and scene collision active.
    """
    root = ET.fromstring(xml)
    pair = {'robot0_right_arm_base_link', 'robot0_right_l0'}
    if not pair <= {body.get('name') for body in root.iter('body')}:
        raise ValueError('Sawyer hardware bodies differ from the qualified 1.5.2 model')
    contact = root.find('contact')
    if contact is None:
        contact = ET.SubElement(root, 'contact')
    if not any({item.get('body1'), item.get('body2')} == pair for item in contact.findall('exclude')):
        ET.SubElement(contact, 'exclude', body1='robot0_right_arm_base_link', body2='robot0_right_l0')
    return ET.tostring(root, encoding='unicode')


def make_env(case):
    """Keep native task/tool defaults and lock the simulator version."""
    if version('robosuite') != VERSION:
        raise ValueError(f'This binding requires robosuite {VERSION}')
    task, robot = case['task'], case['embodiment']
    permitted = SINGLE_TASKS if robot == 'Sawyer' else DUAL_TASKS
    if robot not in ROBOTS or task not in permitted:
        raise ValueError('Use Sawyer single-arm tasks or Baxter/Tiago two-arm tasks')
    seed = case.get('config_seed', case.get('seed', 0))
    np.random.seed(seed)
    random.seed(seed)
    reference = inspect.signature(REGISTERED_ENVS[task].__init__).parameters['horizon'].default
    config = load_composite_controller_config(robot=robot)
    env = suite.make(task, robots=robot, controller_configs=config,
        initialization_noise=case.get('initialization_noise'),
        has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False, use_object_obs=False,
        camera_names='agentview', camera_heights=256, camera_widths=256, camera_depths=True,
        horizon=case.get('max_steps', 2 * reference), control_freq=20, seed=seed)
    if robot == 'Sawyer':
        env.set_xml_processor(sawyer_joint_contact)
    return env


def pad_ids(env, gripper):
    groups = []
    for side in ('left', 'right'):
        names = gripper.important_geoms.get(side + '_fingerpad') or gripper.important_geoms[side + '_finger']
        if not names:
            raise ValueError('Actuated jaws need actual contact-pad geometry')
        groups.append([env.sim.model.geom_name2id(name) for name in names])
    return groups


def pad_gap(env, pads):
    """Measure separation of the inner pad surfaces, not joint angles as metres."""
    sim = env.sim
    sim.forward()
    a, b = (np.mean(sim.data.geom_xpos[group], axis=0) for group in pads)
    axis = b - a
    distance = np.linalg.norm(axis)
    if distance < 1e-10:
        return 0.
    axis /= distance
    radii = []
    for group in pads:
        # robosuite's supported Rethink/Robotiq pad collision geoms are boxes.
        if any(sim.model.geom_type[i] != 6 for i in group):
            raise ValueError('Pad separation needs an explicit geometry binding for non-box pads')
        radii.append(float(np.mean([np.abs(sim.data.geom_xmat[i].reshape(3, 3).T @ axis)
                                   @ sim.model.geom_size[i] for i in group])))
    return float(max(0., distance - sum(radii)))


def calibrate_grippers(env):
    """Measure nominal unloaded jaw samples in an independent native fixture.

    Passive tendons can remain dynamic. These paired joint/gap snapshots define
    intended geometry, while execution must still report real sensor arrival.
    Never move a formal case to calibrate.
    """
    robot = env.robots[0]
    controller = robot.composite_controller
    arms = tuple(robot.arms)
    pads = {arm: pad_ids(env, robot.gripper[arm]) for arm in arms}
    if any(robot.gripper[arm].dof != 1 for arm in arms):
        raise ValueError('This calibration supports real one-command parallel grippers')
    hold = {name: np.asarray(part.joint_pos).copy() for name, part in controller.part_controllers.items()
            if getattr(part, 'input_type', None) == 'absolute'}
    actuator_targets = {}
    for label, command in [('open', -1.), ('closed', 1.)]:
        for _ in range(40):
            controls = {**hold, **{arm: np.zeros(6) for arm in arms},
                        **{arm + '_gripper': np.array([command]) for arm in arms}}
            env.step(controller.create_action_vector(controls))
        actuator_targets[label] = {arm: robot.gripper[arm].current_action.tolist() for arm in arms}
        if label == 'open':
            rotations = {}
            for arm in arms:
                site = robot.eef_site_id[arm]
                native_rotation = env.sim.data.site_xmat[site].reshape(3, 3)
                left, right = (np.mean(env.sim.data.geom_xpos[group], axis=0) for group in pads[arm])
                x = right - left
                x /= np.linalg.norm(x)
                body = env.sim.model.body_name2id(robot.gripper[arm].root_body)
                z = env.sim.data.site_xpos[site] - env.sim.data.body_xpos[body]
                z -= x * np.dot(x, z)
                if np.linalg.norm(z) < 1e-6:
                    raise ValueError('Cannot calibrate the physical finger approach direction')
                z /= np.linalg.norm(z)
                rotations[arm] = (native_rotation.T @ np.column_stack((x, np.cross(z, x), z))).tolist()
    # Measure the whole drive curve once. Robotiq hinges do not map linearly
    # from normalized physical gap to joint angle or actuator command.
    curves = {arm: [] for arm in arms}
    for fraction in np.linspace(0., 1., 21):
        for _ in range(30):
            controls = {**hold, **{arm: np.zeros(6) for arm in arms}}
            for arm in arms:
                robot.gripper[arm].current_action = (
                    fraction * np.asarray(actuator_targets['open'][arm])
                    + (1 - fraction) * np.asarray(actuator_targets['closed'][arm]))
                controls[arm + '_gripper'] = np.zeros(1)
            env.step(controller.create_action_vector(controls))
        for arm in arms:
            curves[arm].append({'command_fraction': float(fraction), 'width_m': pad_gap(env, pads[arm]),
                'joints': {j: float(env.sim.data.get_joint_qpos(j)) for j in robot.gripper[arm].joints}})
    result = {'schema_version': 2, 'robosuite_version': VERSION,
              'robot': type(robot.robot_model).__name__, 'effectors': {}}
    for arm in arms:
        curve = curves[arm]
        opened, closed = curve[-1]['width_m'], curve[0]['width_m']
        if opened - closed < .005:
            raise ValueError(f'Calibration did not observe open/closed jaw travel: {arm}, {opened}, {closed}')
        measured = []
        for sample in curve:
            opening = (sample['width_m'] - closed) / (opened - closed)
            if opening < 0 or opening > 1 or (measured and opening <= measured[-1]['opening'] + 1e-6):
                continue  # Native pad contact can give several identical closed gaps.
            measured.append({**sample, 'opening': float(opening)})
        result['effectors'][arm] = {'open_gap_m': opened, 'closed_gap_m': closed,
                                   'native_from_tcp_rotation': rotations[arm],
                                   'open_command': actuator_targets['open'][arm],
                                   'closed_command': actuator_targets['closed'][arm],
                                   'opening_samples': measured,
                                   'gripper': type(robot.gripper[arm]).__name__}
        validate_opening_samples(result['effectors'][arm], robot.gripper[arm].joints)
    return result


class RoboSuiteRobotActions:
    """Native measurement/control implementations; assembly declares actual capabilities."""
    def __init__(self, env, calibration=None):
        self.native_env = env
        self.native_robot = env.robots[0]
        self.controller = self.native_robot.composite_controller
        arms = self.native_robot.arms
        self.arms = {'arm': arms[0]} if len(arms) == 1 else {arm: arm for arm in arms}
        self.calibration = {}
        self.pads = {}
        self.grip_targets = {}
        self.grip_fractions = {}
        self.max_opening_m = {}
        self.motion_workers = {}
        self.grasp_geometry: dict | None = None
        self.grasp_model_endpoint: str | None = None
        self.grasp_geometry_model: GripperGeometry | None = None
        model = env.sim.model
        self.robot_geoms = {model.geom_name2id(name) for name in self.native_robot.robot_model.contact_geoms}
        for name, arm in self.arms.items():
            gripper = self.native_robot.gripper[arm]
            if gripper.dof:
                if calibration is None or calibration['robot'] != type(self.native_robot.robot_model).__name__:
                    raise ValueError('Actuated grippers require their measured hardware calibration')
                data = calibration['effectors'][arm]
                if calibration.get('schema_version') != 2 or calibration.get('robosuite_version') != VERSION:
                    raise ValueError('Recalibrate the hand with the current robosuite calibration schema')
                if data['gripper'] != type(gripper).__name__:
                    raise ValueError('Gripper model differs from calibration')
                validate_opening_samples(data, gripper.joints)
                self.calibration[name] = data
                self.pads[name] = pad_ids(env, gripper)
                self.grip_targets[name] = 1.
                self.grip_fractions[name] = 1.
                self.max_opening_m[name] = data['open_gap_m']
            self.robot_geoms.update(model.geom_name2id(g) for g in gripper.contact_geoms)
        self.fixed_goals = {name: np.asarray(part.joint_pos).copy()
            for name, part in self.controller.part_controllers.items()
            if getattr(part, 'input_type', None) == 'absolute'}
        torso = self.native_robot.robot_model.torso_joints
        self.torso_joint = torso[0] if len(torso) == 1 and model.jnt_type[model.joint_name2id(torso[0])] == 2 else None
        self.elevation_target_m = self.read_elevation().height_m if self.torso_joint else None
        root = model.jnt_bodyid[model.joint_name2id(self.torso_joint)] if self.torso_joint else 1
        self.support_body = model.body_id2name(root)

    def _rotation(self, name):
        return np.asarray(self.calibration[name]['native_from_tcp_rotation']) if name in self.calibration else np.eye(3)

    def read_tcp(self, *, effector: str) -> Pose:
        if effector not in self.arms:
            raise OperationStopped('unknown', 'Select a declared effector: ' + ', '.join(self.arms))
        arm = self.arms[effector]
        sim = self.native_env.sim
        sim.forward()
        site = self.native_robot.eef_site_id[arm]
        rotation = sim.data.site_xmat[site].reshape(3, 3) @ self._rotation(effector)
        return Pose(tuple(sim.data.site_xpos[site]), tuple(Rotation.from_matrix(rotation).as_quat()))

    def read_gripper(self, *, effector: str) -> GripperState:
        if effector not in self.calibration:
            raise OperationStopped('unknown', 'This effector is a fixed tool, without an actuated gripper')
        width = pad_gap(self.native_env, self.pads[effector])
        data = self.calibration[effector]
        opening = np.clip((width - data['closed_gap_m']) / (data['open_gap_m'] - data['closed_gap_m']), 0., 1.)
        others = [set(), set()]
        for c in self.native_env.sim.data.contact[:self.native_env.sim.data.ncon]:
            for side, pads in enumerate(self.pads[effector]):
                foreign = c.geom2 if c.geom1 in pads else c.geom1 if c.geom2 in pads else None
                if foreign is not None and foreign not in self.robot_geoms:
                    others[side].add(int(self.native_env.sim.model.geom_bodyid[foreign]))
        return GripperState(float(opening), width, bool(others[0] & others[1]))

    def read_gripper_width(self, *, effector: str, opening: float = 1.) -> float:
        if effector not in self.calibration:
            raise OperationStopped('unknown', 'This effector has no actuated gripper')
        return opening_configuration(self.calibration[effector], opening)['width_m']

    def _step(self, arm_commands=None, base=None):
        controls = dict(self.fixed_goals)
        for name, arm in self.arms.items():
            control = self.controller.part_controllers[arm]
            control.set_goal_update_mode('achieved')
            controls[arm] = (arm_commands or {}).get(name, np.zeros(6))
            if name in self.grip_targets:
                goal = self.grip_targets[name]
                data = self.calibration[name]
                if goal in (0., 1.):
                    self.grip_fractions[name] = goal
                else:
                    measured = self.read_gripper(effector=name).opening
                    assert measured is not None
                    # Retain native measured-gap feedback: passive joints and
                    # load can differ from the nominal unloaded calibration.
                    self.grip_fractions[name] = float(np.clip(self.grip_fractions[name] + .5 * (goal - measured), 0., 1.))
                fraction = self.grip_fractions[name]
                self.native_robot.gripper[arm].current_action = (
                    fraction * np.asarray(data['open_command']) + (1 - fraction) * np.asarray(data['closed_command']))
                # These native grippers accumulate signed input. Zero retains
                # the calibrated actuator setpoint instead of driving past a partial opening.
                controls[arm + '_gripper'] = np.zeros(self.native_robot.gripper[arm].dof)
        if 'base' in self.controller.part_controllers:
            controls['base'] = np.zeros(3) if base is None else base
        if self.torso_joint:
            control = self.controller.part_controllers['torso']
            height = self.read_elevation().height_m
            assert self.elevation_target_m is not None
            if control.input_type == 'absolute':
                controls['torso'] = np.array([self.elevation_target_m])
            else:
                controls['torso'] = np.clip(np.array([(self.elevation_target_m - height) / control.output_max[0]]),
                                             control.input_min, control.input_max)
        self.native_env.step(self.controller.create_action_vector(controls))

    def _move(self, targets, timeout_s, position_tolerance_m, rotation_tolerance_rad, stop_on_stall):
        if (not targets or not set(targets) <= set(self.arms) or any(not isinstance(p, Pose) for p in targets.values())
                or any(not isfinite(v) or v <= 0 for v in (timeout_s, position_tolerance_m, rotation_tolerance_rad))):
            return Result('failure', 'Use declared effectors, finite Poses and positive motion limits')
        samples = {name: [] for name in targets}
        reached = False
        for index in range(max(1, int(timeout_s * self.native_env.control_freq)) + 1):
            commands, arrived = {}, {}
            self.controller.update_state()
            for name, target in targets.items():
                pose = self.read_tcp(effector=name)
                displacement = np.asarray(target.position) - pose.position
                public_rotation = Rotation.from_quat(pose.quaternion)
                rotation_error = (Rotation.from_quat(target.quaternion) * public_rotation.inv()).as_rotvec()
                distance, angle = float(np.linalg.norm(displacement)), float(np.linalg.norm(rotation_error))
                arrived[name] = distance <= position_tolerance_m and angle <= rotation_tolerance_rad
                samples[name].append((index / self.native_env.control_freq, distance, angle))
                control = self.controller.part_controllers[self.arms[name]]
                if control.input_type != 'delta':
                    raise OperationStopped('unknown', 'This binding requires native delta OSC arm control')
                if control.input_ref_frame == 'base':
                    _, rotation = self.controller.get_controller_base_pose(self.arms[name])
                    displacement, rotation_error = rotation.T @ displacement, rotation.T @ rotation_error
                commands[name] = np.clip(.6 * np.r_[displacement, rotation_error] / control.output_max,
                                         control.input_min, control.input_max)
            if all(arrived.values()):
                reached = True
                break
            if stop_on_stall and any(not arrived[n] and motion_stalled(samples[n],
                    position_tolerance_m=position_tolerance_m, rotation_tolerance_rad=rotation_tolerance_rad) for n in targets):
                break
            if index < max(1, int(timeout_s * self.native_env.control_freq)):
                self._step(commands)
        measured = {name: self.read_tcp(effector=name) for name in targets}
        return Result('success' if reached else 'failure',
                      '' if reached else 'Requested TCP pose was not reached; inspect measured pose and clearance', measured)

    def move_tcp(self, target: Pose, *, effector: str, timeout_s: float = 8.,
                 position_tolerance_m: float = .01, rotation_tolerance_rad: float = .12,
                 stop_on_stall: bool = False) -> Result:
        result = self._move({effector: target}, timeout_s, position_tolerance_m, rotation_tolerance_rad, stop_on_stall)
        return Result(result.status, result.message, result.value.get(effector) if isinstance(result.value, dict) else result.value)

    def move_tcps(self, targets: dict[str, Pose], *, timeout_s: float = 8.,
                  position_tolerance_m: float = .01, rotation_tolerance_rad: float = .12) -> Result:
        return self._move(targets, timeout_s, position_tolerance_m, rotation_tolerance_rad, False)

    def set_gripper(self, opening: float, *, effector: str, duration_s: float = .8,
                    tolerance: float = .05) -> Result:
        if effector not in self.calibration:
            return Result('failure', 'This effector has no actuated gripper')
        if not all(isfinite(v) for v in (opening, duration_s, tolerance)) or not 0 <= opening <= 1 or min(duration_s, tolerance) <= 0:
            return Result('failure', 'Use a normalized jaw opening and positive execution limits')
        self.grip_targets[effector] = opening
        self.grip_fractions[effector] = opening_configuration(self.calibration[effector], opening)['command_fraction']
        for _ in range(max(1, int(duration_s * self.native_env.control_freq))):
            grip = self.read_gripper(effector=effector)
            assert grip.opening is not None
            if opening != 0 and abs(grip.opening - opening) <= tolerance:
                break
            self._step()
        grip = self.read_gripper(effector=effector)
        assert grip.opening is not None
        reached = abs(grip.opening - opening) <= tolerance or (opening == 0 and grip.holding)
        return Result('success' if reached else 'failure', '' if reached else 'Requested jaw state was not reached', grip)

    def read_base(self) -> Pose:
        sim = self.native_env.sim
        sim.forward()
        return Pose(tuple(sim.data.get_body_xpos(self.support_body)),
                    tuple(Rotation.from_matrix(sim.data.get_body_xmat(self.support_body)).as_quat()))

    def move_base(self, target: Pose, *, timeout_s: float = 20.) -> Result:
        if not isinstance(target, Pose) or not isfinite(timeout_s) or timeout_s <= 0:
            return Result('failure', 'Use an upright world Pose and positive execution allowance')
        angles = Rotation.from_quat(target.quaternion).as_euler('xyz')
        if np.linalg.norm(angles[:2]) > .05:
            return Result('failure', 'The base moves in XY and yaw')
        integral = np.zeros(3)
        control = self.controller.part_controllers['base']
        for _ in range(max(1, int(timeout_s * self.native_env.control_freq))):
            measured = self.read_base()
            rotation = Rotation.from_quat(measured.quaternion)
            yaw = angles[2] - rotation.as_euler('xyz')[2]
            yaw = np.arctan2(np.sin(yaw), np.cos(yaw))
            error = np.r_[np.asarray(target.position[:2]) - measured.position[:2], yaw]
            if np.linalg.norm(error[:2]) <= .03 and abs(yaw) <= .05:
                break
            integral = np.clip(integral + 3 * error / self.native_env.control_freq, -.3, .3)
            velocity = 2 * error + integral
            data = self.native_env.sim.data
            linear = data.get_body_jacp(self.support_body).reshape(3, -1)
            angular = data.get_body_jacr(self.support_body).reshape(3, -1)
            jacobian = np.vstack((linear[:2], angular[2]))[:, control.qvel_index]
            joint_velocity = np.linalg.solve(jacobian, velocity)
            # Native velocity servos have explicit Coulomb joint friction.
            # Compensate that measured model deadband instead of waiting for
            # every short navigation segment to build another integral term.
            model = self.native_env.sim.model
            actuators = self.native_robot._ref_actuators_indexes_dict['base']
            gains = model.actuator_gainprm[actuators, 0]
            if np.any(gains <= 0) or not np.allclose(model.actuator_biasprm[actuators, 2], -gains):
                raise OperationStopped('unknown', 'Base binding requires native linear velocity actuators')
            joint_velocity += np.sign(joint_velocity) * model.dof_frictionloss[control.qvel_index] / gains
            bias = (control.actuator_max + control.actuator_min) / 2
            scale = (control.actuator_max - control.actuator_min) / 2
            command = (joint_velocity - bias) / scale
            # Invert the native controller's current-to-initial XY rotation.
            # The Jacobian already accounts for the support/yaw-pivot offset.
            _, orientation = control.get_base_pose()
            theta = native_transform.mat2euler(orientation)[2] - native_transform.mat2euler(control.init_ori)[2]
            command[:2] = Rotation.from_rotvec([0., 0., theta]).apply(np.r_[command[:2], 0.])[:2]
            self._step(base=np.clip(command, *control.control_limits))
        self._step()
        measured = self.read_base()
        yaw = (Rotation.from_quat(target.quaternion) * Rotation.from_quat(measured.quaternion).inv()).magnitude()
        reached = np.linalg.norm(np.asarray(target.position[:2]) - measured.position[:2]) <= .03 and yaw <= .05
        return Result('success' if reached else 'failure', '' if reached else 'Base XY/yaw not reached', measured)

    def read_elevation(self) -> ElevationState:
        sim = self.native_env.sim
        joint = sim.model.joint_name2id(self.torso_joint)
        return ElevationState(float(sim.data.get_joint_qpos(self.torso_joint)), tuple(sim.model.jnt_range[joint]))

    def move_elevation(self, height_m: float, *, timeout_s: float = 8., tolerance_m: float = .005) -> Result:
        before = self.read_elevation()
        if not all(isfinite(v) for v in (height_m, timeout_s, tolerance_m)) or min(timeout_s, tolerance_m) <= 0 or not before.limits_m[0] <= height_m <= before.limits_m[1]:
            return Result('failure', 'Use a measured support limit and positive execution allowance', before)
        self.elevation_target_m = height_m
        reached = False
        try:
            for index in range(max(1, int(timeout_s * self.native_env.control_freq)) + 1):
                measured = self.read_elevation()
                velocity = self.native_env.sim.data.get_joint_qvel(self.torso_joint)
                if abs(measured.height_m - height_m) <= tolerance_m and abs(velocity) <= .01:
                    reached = True
                    break
                if index < max(1, int(timeout_s * self.native_env.control_freq)):
                    self._step()
            return Result('success' if reached else 'failure', '' if reached else 'Support height did not settle', measured)
        finally:
            if not reached:
                self.elevation_target_m = self.read_elevation().height_m

    def analyze_motion(self, targets: list[Pose], points: np.ndarray, *, effector: str,
                       carried=None, contact=None, opening: float | None = None) -> dict:
        if effector not in self.arms:
            raise OperationStopped('unknown', 'Select a declared effector: ' + ', '.join(self.arms))
        joints = None
        if opening is not None:
            if effector not in self.calibration:
                raise OperationStopped('unknown', 'This effector has no actuated gripper')
            joints = opening_configuration(self.calibration[effector], opening)['joints']
        return self.motion_workers[effector].analyze(targets, points, carried=carried, contact=contact,
                                                    opening=opening, gripper_joints=joints)

    def read_grasp_geometry(self, *, effector: str, opening: float = 1.) -> dict:
        if self.grasp_geometry is None or self.grasp_geometry_model is None or effector not in self.calibration:
            raise OperationStopped('unknown', 'Grasp geometry is not configured for this effector')
        return self.grasp_geometry_model.read(self.grasp_geometry['effectors'][effector], effector, opening)

    def infer_grasps(self, points: np.ndarray, *, effector: str, opening: float = 1.) -> dict:
        return infer_grasps(self.grasp_model_endpoint, self.read_grasp_geometry(effector=effector, opening=opening), points)


class RoboSuiteCameraActions(CameraCapture):
    def __init__(self, env, names, image_size=256):
        self.env, self.names, self.image_size = env, names, image_size

    def capture(self, *, camera: str) -> CameraFrame:
        sim = self.env.sim
        sim.forward()
        name = self.names[camera]
        rgb, depth = sim.render(width=self.image_size, height=self.image_size, camera_name=name, depth=True)
        return CameraFrame(np.ascontiguousarray(rgb[::-1]), camera_utils.get_real_depth_map(sim, depth[::-1]),
            camera_utils.get_camera_intrinsic_matrix(sim, name, self.image_size, self.image_size),
            camera_utils.get_camera_extrinsic_matrix(sim, name))


class RoboSuiteCamera(Observation, RegionMeasurement, Camera):
    pass


class RoboSuiteTask:
    def __init__(self, config):
        self.config = config
        self.native_env: Any = None
        self.steps, self.success = 0, False
        self.instruction = config.get('instruction') or GOALS[config['task']]

    def initialize(self, state_path=None):
        self.native_env = make_env(self.config)
        env = self.native_env
        if 'config_seed' in self.config:
            # Keep the generated assets; only resample the native initial state.
            # Samplers share this Generator, so replace its state, not its object.
            env.hard_reset = False
            env.rng.bit_generator.state = np.random.default_rng(self.config['seed']).bit_generator.state
        env.reset()
        # Match robosuite's DataCollectionWrapper initialization. Round-trip
        # the compiled model even without an external state: its serialization
        # avoids tiny wheel/floor penetrations in Tiago's constrained base.
        # Keep all native friction, collision and actuator parameters intact.
        xml = env.sim.model.get_xml()
        state = env.sim.get_state().flatten().copy()
        metadata = env.get_ep_meta()
        if state_path is not None:
            path = Path(state_path)
            xml = (path.parent / 'model.xml').read_text()
            state = np.load(path, allow_pickle=False)
            for key, payload in [('model_sha256', xml.encode()), ('initial_state_sha256', state.tobytes())]:
                if self.config.get(key) != hashlib.sha256(payload).hexdigest():
                    raise ValueError(f'Frozen robosuite {key} does not match')
            metadata_path = path.parent / 'episode_metadata.json'
            if self.config.get('episode_metadata_sha256') != hashlib.sha256(metadata_path.read_bytes()).hexdigest():
                raise ValueError('Frozen robosuite episode metadata does not match')
            metadata = json.loads(metadata_path.read_text())
            # Asset locations vary by installation. Relocate only after checking
            # the original XML bytes; retain the exact model geometry and state.
            native_root = Path(suite.__file__).resolve().parent
            original_root = self.config['native_package_root']
            xml = xml.replace(original_root + '/', str(native_root) + '/')
        env.set_ep_meta(metadata)
        env.reset_from_xml_string(xml)
        env.sim.reset()
        env.sim.set_state_from_flattened(state)
        env.sim.forward()
        env.update_state()
        env.robots[0].composite_controller.update_state()
        for control in env.robots[0].composite_controller.part_controllers.values():
            control.update(force=True)
        env.robots[0].composite_controller.reset()
        if env._check_success():
            raise ValueError('Task is already successful at initialization')
        self.model_xml = env.sim.model.get_xml()
        self.initial_state = env.sim.get_state().flatten().copy()
        self.native_step = env.step
        env.step = self.step

    def step(self, action):
        if self.success:
            raise EpisodeEnded('native_success')
        if self.steps >= self.native_env.horizon:
            raise EpisodeEnded('horizon')
        result = self.native_step(action)
        self.steps += 1
        self.success = bool(self.native_env._check_success())
        return result

    def evaluate(self) -> TaskResult:
        return TaskResult(self.success, self.steps >= self.native_env.horizon)

    def close(self):
        if self.native_env is not None:
            env, self.native_env = self.native_env, None
            env.close()


@contextmanager
def open_adapter(config):
    task = RoboSuiteTask(config['case'])
    with ExitStack() as resources:
        resources.callback(task.close)
        private_paths = [Path(suite.__file__).resolve().parent]
        root = config.get('initial_state_root')
        state = Path(root) / config['case']['id'] / 'initial_state.npy' if root else None
        task.initialize(state)
        env = task.native_env
        robot = env.robots[0]
        jaws = all(robot.gripper[arm].dof > 0 for arm in robot.arms)
        skills, interfaces = [Motion], [CartesianMotion]
        if jaws:
            skills += [GripperMotion, Grasping, Placing]
            interfaces += [GripperControl]
        if len(robot.arms) == 2:
            interfaces += [CoordinatedMotion]
            if jaws:
                skills += [CoordinatedLifting]
        if 'base' in robot.composite_controller.part_controllers:
            interfaces += [BaseMotion]
            skills += [Navigation]
        if robot.robot_model.torso_joints:
            interfaces += [ElevationControl]
            skills += [Elevation]
        if config.get('curobo_python'):
            interfaces += [MotionAnalysis]
            skills += [Feasibility]
        grasp_enabled = jaws and bool(config.get('grasp_model_endpoint') or config.get('grasp_geometry_path'))
        if grasp_enabled:
            interfaces += [GraspInference]
        action_type = type('RobosuiteActions', (RoboSuiteRobotActions, *interfaces), {})
        calibration = json.loads(Path(config['gripper_calibration_path']).read_text()) if jaws else None
        actions = action_type(env, calibration)
        if config.get('curobo_python'):
            for name, arm in actions.arms.items():
                directory = resources.enter_context(tempfile.TemporaryDirectory(prefix='disproof-rua-motion-'))
                private_paths.append(Path(directory))
                joint_names = [env.sim.model.joint_id2name(i)
                    for i in robot.part_controller_config[arm]['joint_indexes']['joints']]
                description = mujoco_description(actions, Path(directory), robot.eef_site_id[arm], joint_names,
                                                  robot.gripper[arm].joints)
                description['finger_groups'] = [robot.gripper[a].joints for a in robot.arms
                                                if robot.gripper[a].dof]
                # Resolve the measured nonlinear jaw curve at the hardware
                # binding before passing explicit finger positions to cuRobo.
                description['finger_positions'] = {}
                rotation = actions._rotation(name)
                description['tcp_quaternion'] = tuple((Rotation.from_quat(description['tcp_quaternion'])
                                                       * Rotation.from_matrix(rotation)).as_quat())

                def read_state(name=name, description=description):
                    return {'joints': {j: float(env.sim.data.get_joint_qpos(j))
                            for group in description['joint_groups'] for j in group},
                            'tcp': pose_dict(actions.read_tcp(effector=name))}

                worker = CuroboPlanner(config['curobo_python'], Path(directory), description, read_state,
                                       frequency=env.control_freq)
                resources.callback(worker.close)
                actions.motion_workers[name] = worker
        names = list(env.sim.model.camera_names)
        cameras = {'scene': 'agentview'}
        if 'frontview' in names:
            cameras['side'] = 'frontview'
        for name, arm in actions.arms.items():
            views = [v for v in names if any(label in v for label in ('eye_in_hand', 'wrist', 'hand_camera'))
                     and (len(actions.arms) == 1 or arm in v)]
            if views:
                cameras['wrist' if len(actions.arms) == 1 else name + '_wrist'] = views[0]
        robot_type = type('Robosuite' + config['case']['embodiment'], (*skills, Robot), {})
        camera_actions = RoboSuiteCameraActions(env, cameras)
        setup = AdapterSetup(RobotSpec(robot_type, actions, {'effectors': {
            name: actions.max_opening_m.get(name) for name in actions.arms}}),
            {name: CameraSpec(RoboSuiteCamera, camera_actions) for name in cameras}, evaluator=task,
            private_paths=tuple(private_paths))
        if grasp_enabled:
            setup = with_grasp_model(setup, config.get('grasp_model_endpoint'), config.get('grasp_geometry_path'))
            actions.grasp_geometry_model = GripperGeometry(actions)
            assert actions.grasp_geometry is not None
            for name, binding in actions.grasp_geometry['effectors'].items():
                actions.grasp_geometry_model.validate(binding, name)
        yield with_segmentation(setup, config.get('segmentation_endpoint'))
