"""Pure-Python contract checks for the optional RoboDojo adapter.

Isaac Sim is deliberately not imported here.  These checks cover the adapter
boundary that must be correct before a GPU smoke test can establish native
runtime compatibility.
"""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import hashlib
import json
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from adapter.robodojo.binding import (
    RoboDojoCameraActions,
    RoboDojoCase,
    RoboDojoRobotActions,
    RoboDojoRobot,
    RoboDojoTask,
    open_adapter,
)
from adapter.common.grasp_model import with_grasp_model
from unicraft.client import action_methods, decode, encode
from unicraft.server import Episode, assemble_connection
from unicraft.types import AdapterSetup, RobotSpec
from adapter.robodojo.motion import export_hardware
from adapter.robodojo.execution import nearest_joint_goal
from unicraft.types import EpisodeEnded, GripperState, OperationStopped, Pose, TaskResult


class _Hand:
    def __init__(self, name: str):
        self.type = "target"
        self.arm_name = name + "_arm"
        self.gripper_name = name + "_ee"
        self.gripper_scale = [0.0, 0.044]
        self.gripper_move = {"sign": 1, "mimic": ["joint8", 1.0, 0.0]}
        self.arm_joints_name = [f"joint{i}" for i in range(1, 7)]
        self.gripper_joints_name = ["joint7", "joint8"]
        self.gripper_bias = .145
        self.robot_name = name
        self.entity_origin_pose = [0., 0., 0., 1., 0., 0., 0.]
        self.arm_joint_indices = list(range(6))


class _RobotManager:
    def __init__(self, hands: dict[str, _Hand]):
        self.robot_list = list(hands.values())
        self.poses = {
            "left": np.array([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]),
            "right": np.array([-0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]),
        }
        self.jaws = {name: np.array([0.044, 0.044]) for name in hands}
        self.joints = {name: np.r_[pose[:3], np.zeros(3)] for name, pose in self.poses.items()}
        self.robot_key = [SimpleNamespace(data=SimpleNamespace(joint_vel_limits=np.full((1, 6), 5.),
                            joint_pos_limits=np.array([[[-100., 100.]] * 3 + [[-np.pi, np.pi]] * 3])))
                          for _ in hands]
        self.plans = []
        self.planner = {name: SimpleNamespace(plan_path=self._plan, plan_joint=self._plan_joint) for name in hands}

    def _plan_joint(self, current, goal):
        self.plans.append((np.asarray(current).copy(), np.asarray(goal).copy(), 'joint'))
        return {'status': 'Success', 'position': np.array([current, goal])}

    def _plan(self, current, target, *, real_robot_pose):
        self.plans.append((np.asarray(current).copy(), target, real_robot_pose))
        return {'status': 'Success', 'position': np.array([current, np.r_[target[:3], np.zeros(3)]])}

    @staticmethod
    def _name(robot: _Hand) -> str:
        return robot.arm_name.removesuffix("_arm")

    def get_real_endpose(self, robot: _Hand, *, env_idx_list, is_relative):
        assert env_idx_list == [0]
        assert is_relative
        return {0: self.poses[self._name(robot)]}

    def get_joint(self, robot, *, env_idx_list):
        return {0: self.joints[self._name(robot)].copy()}

    def get_link_pose(self, robot, link_name, *, env_idx_list, is_relative):
        assert link_name == 'link0' and env_idx_list == [0] and is_relative
        return {0: np.asarray(robot.entity_origin_pose)}

    def get_end_effector_real_val(self, robot: _Hand, *, env_idx_list):
        assert env_idx_list == [0]
        return {0: self.jaws[self._name(robot)]}


class _Origin:
    def __init__(self, values):
        self.values = np.asarray(values)

    def cpu(self):
        return self.values


class _NativeEnv:
    def __init__(self):
        self.hands = {name: _Hand(name) for name in ("left", "right")}
        self.robot_manager = _RobotManager(self.hands)
        self.scene = SimpleNamespace(env_origins=[_Origin((10.0, -2.0, 0.0))])
        self.env_origins = self.scene.env_origins
        self.camera_manager = SimpleNamespace(camera_names=[["cam_head", "cam_left_wrist"]],
                                             cameras=[[_Camera(), _Camera()]])
        self.obs_manager = SimpleNamespace(collect_freq=25)
        self.take_action_cnt = [0]
        self.end_flag = [False]
        self.success = [True]
        self.actions = []

    def take_action(self, action):
        self.actions.append(action)
        self.take_action_cnt[0] += 1
        for name, hand in self.hands.items():
            if f"{name}_ee_pose" in action:
                pose = np.asarray(action[f"{name}_ee_pose"], dtype=float)
                self.robot_manager.poses[name] = pose
            if f'{name}_arm_joint_state' in action:
                joints = np.asarray(action[f'{name}_arm_joint_state'])
                self.robot_manager.joints[name] = joints
                self.robot_manager.poses[name][:3] = joints[:3]
            opening = action[f"{name}_ee_joint_state"][0]
            self.robot_manager.jaws[name] = np.full(2, max(0., -.01 + opening * .054))

    def get_obs(self):
        image = np.full((3, 4, 3), 128, dtype=np.uint8)
        depth = np.full((3, 4), 0.7, dtype=np.float32)
        extrinsic = np.eye(4)
        extrinsic[:3, 3] = [10.2, -1.7, 1.3]
        frame = {
            "color": image,
            "depth": depth,
            "intrinsic_matrix": np.array([[100.0, 0.0, 2.0], [0.0, 100.0, 1.5], [0.0, 0.0, 1.0]]),
            "extrinsic_matrix": extrinsic,
        }
        return {"vision": {"cam_head": frame, "cam_left_wrist": frame}}


class _Task:
    def __init__(self):
        self.native_env = _NativeEnv()

    @property
    def steps(self):
        return self.native_env.take_action_cnt[0]

    def evaluate(self):
        return TaskResult(False, False)

    def step(self, action):
        self.native_env.take_action(action)


class _Camera:
    def get_world_pose(self, *, camera_axes):
        assert camera_axes == 'ros'
        return np.array([10.2, -1.7, 1.3]), np.array([1., 0., 0., 0.])

    def get_intrinsics_matrix(self):
        return np.array([[100., 0., 2.], [0., 110., 1.5], [0., 0., 1.]])


@pytest.fixture(autouse=True)
def hardware_urdf(tmp_path, monkeypatch):
    file = tmp_path / 'native.urdf'
    joints = ''.join(f'<joint name="joint{i}" type="{kind}"/>'
                     for i, kind in enumerate(['prismatic'] * 3 + ['revolute'] * 3, 1))
    file.write_text('<robot name="x5">' + joints + '<joint name="joint7"><limit lower="0" upper=".044"/></joint></robot>')
    monkeypatch.setattr(_Hand, 'urdf_path', str(file), raising=False)
    monkeypatch.setattr('adapter.robodojo.binding.grasp_point_geometry', lambda *args: {
        'offset_m': .15007, 'closed_pad_gap_m': .0008})


def test_case_requires_an_explicit_native_horizon():
    case = RoboDojoCase.from_dict({"task": "general_pickup", "max_steps": 400})
    assert case.max_steps == 400
    with pytest.raises(ValueError, match="positive integer"):
        RoboDojoCase(task="general_pickup", max_steps=True)


def test_official_description_is_frozen_without_changing_native_horizon():
    description = 'Official task description.\n\nScoring:\n**100 points:** Completed.'
    digest = hashlib.sha256(description.encode()).hexdigest()
    case = RoboDojoCase(task='stack_blocks', max_steps=550, horizon_multiplier=1,
                       detailed_instruction=description, detailed_instruction_sha256=digest)
    assert case.detailed_instruction == description and case.max_steps == 550
    with pytest.raises(ValueError, match='frozen SHA256'):
        RoboDojoCase(task='stack_blocks', max_steps=550, detailed_instruction=description + ' altered',
                     detailed_instruction_sha256=digest)


def test_native_reset_binds_the_official_description_without_consuming_steps(monkeypatch):
    monkeypatch.setattr('adapter.robodojo.binding.synchronized_native_drive_reset', nullcontext)
    description = 'Exact published task description.'
    task = RoboDojoTask.__new__(RoboDojoTask)
    task.case = RoboDojoCase(task='stack_blocks', max_steps=550, horizon_multiplier=1,
        detailed_instruction=description, detailed_instruction_sha256=hashlib.sha256(description.encode()).hexdigest())
    task.config = {'case': {}}
    task.native_env = _NativeEnv()
    task.native_env.obs_manager.instruction = ['Original short instruction.']
    task.native_env.reset = lambda **kwargs: None
    task.native_env.run_reward = lambda: None
    task._reset_selected_layout()
    assert task.instruction == description + '\n\nCurrent task instruction:\nOriginal short instruction.'
    assert task.native_instruction == 'Original short instruction.'
    assert task.steps == 0


def test_native_language_target_must_match_the_frozen_instance_instruction(monkeypatch):
    monkeypatch.setattr('adapter.robodojo.binding.synchronized_native_drive_reset', nullcontext)
    task = RoboDojoTask.__new__(RoboDojoTask)
    task.case = RoboDojoCase(task='general_pickup', max_steps=200, horizon_multiplier=1,
                            native_instruction='Pick up the mint green scissors.')
    task.config = {'case': {}}
    task.native_env = _NativeEnv()
    task.native_env.obs_manager.instruction = ['Pick up a different object.']
    task.native_env.reset = lambda **kwargs: None
    with pytest.raises(ValueError, match='Frozen native instruction'):
        task._reset_selected_layout()
    assert task.steps == 0


def test_robodojo_default_motion_allows_reference_ten_seconds():
    task = _Task()
    actions = RoboDojoRobotActions(task)
    pose = actions.read_tcp(effector='left')
    target = Pose((pose.position[0] + 11.25, *pose.position[1:]), pose.quaternion)
    result = actions.move_tcp(target, effector='left', timeout_s=8.)
    assert not result.success and task.steps == 0
    result = actions.move_tcp(target, effector='left')
    assert result.success and 200 < task.steps <= 250


def test_longer_caller_timeout_does_not_expand_reference_motion_budget():
    task = _Task()
    actions = RoboDojoRobotActions(task)
    pose = actions.read_tcp(effector='left')
    target = Pose((pose.position[0] + 13., *pose.position[1:]), pose.quaternion)
    result = actions.move_tcp(target, effector='left', timeout_s=30.)
    assert not result.success and '250-step motion limit' in result.message
    assert task.steps == 0


def test_native_launch_preserves_the_authored_conveyor_runtime(monkeypatch):
    """Adapter startup must not override the asset's working surface driver."""
    enabled = []
    for name in ['isaaclab', 'isaaclab.app', 'env', 'env.camera_manager',
                 'env.camera_manager.capture', 'env.camera_manager.capture.render_sync',
                 'isaacsim', 'isaacsim.core', 'isaacsim.core.utils',
                 'isaacsim.core.utils.extensions']:
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    class Launcher:
        @staticmethod
        def add_app_launcher_args(parser):
            parser.add_argument('--headless', action='store_true')
            parser.add_argument('--device')

        def __init__(self, arguments, *, multi_gpu):
            self.app = SimpleNamespace(close=lambda: None)

    monkeypatch.setattr(sys.modules['isaaclab.app'], 'AppLauncher', Launcher, raising=False)
    monkeypatch.setattr(sys.modules['env.camera_manager.capture.render_sync'],
                        'add_zero_delay_kit_args', lambda arguments: None, raising=False)
    monkeypatch.setattr(sys.modules['isaacsim.core.utils.extensions'], 'enable_extension',
                        lambda name: enabled.append(name) or True, raising=False)
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=SimpleNamespace(set_device=lambda device: None)))
    monkeypatch.setattr('adapter.robodojo.binding.atexit.register', lambda function: function)

    class ReachedNativeConfiguration(Exception):
        pass

    configuration = ModuleType('omegaconf')
    def stop_at_configuration(name):
        if name == 'OmegaConf':
            raise ReachedNativeConfiguration
        raise AttributeError(name)
    configuration.__getattr__ = stop_at_configuration
    monkeypatch.setitem(sys.modules, 'omegaconf', configuration)
    task = RoboDojoTask.__new__(RoboDojoTask)
    task.device_id = 0

    with pytest.raises(ReachedNativeConfiguration):
        task._launch_native_environment()

    assert 'isaacsim.asset.gen.conveyor' not in enabled


@pytest.mark.parametrize('fields', [{}, {'horizon_multiplier': 1}], ids=['default', 'explicit'])
def test_declared_horizon_matches_the_native_task(fields):
    task = RoboDojoTask.__new__(RoboDojoTask)
    task.case = RoboDojoCase.from_dict({'task': 'general_pickup', 'max_steps': 200, **fields})
    task.native_env = SimpleNamespace(step_lim=200)
    task._validate_native_horizon()
    assert task.case.horizon_multiplier == 1
    assert task.native_env.step_lim == 200


@pytest.mark.parametrize('maximum', [199, 400])
def test_wrong_horizon_is_rejected_without_changing_native_limit(maximum):
    task = RoboDojoTask.__new__(RoboDojoTask)
    task.case = RoboDojoCase(task='general_pickup', max_steps=maximum)
    task.native_env = SimpleNamespace(step_lim=200)
    with pytest.raises(ValueError, match='Expected 1x native horizon 200'):
        task._validate_native_horizon()
    assert task.native_env.step_lim == 200


@pytest.mark.parametrize('multiplier', [True, 0, 2, 3, 1.0])
def test_horizon_multiplier_rejects_unrecognized_protocols(multiplier):
    with pytest.raises(ValueError, match='horizon_multiplier'):
        RoboDojoCase(task='general_pickup', max_steps=200, horizon_multiplier=multiplier)


def test_native_horizon_allows_the_last_step_but_not_the_next():
    task = RoboDojoTask.__new__(RoboDojoTask)
    task.case = RoboDojoCase(task='general_pickup', max_steps=200)
    native = SimpleNamespace(unstable_envs=set(), end_flag=[False], success=[False],
                             step_lim=200, take_action_cnt=[199])

    def take_action(_action):
        native.take_action_cnt[0] += 1

    native.take_action = take_action
    task.native_env = native
    task._validate_native_horizon()
    task.step({})
    assert task.steps == task.step_limit == 200
    with pytest.raises(EpisodeEnded, match='horizon'):
        task.step({})
    assert task.steps == 200


def test_native_rule_failure_is_terminal_without_exhausting_steps():
    task = RoboDojoTask.__new__(RoboDojoTask)
    task.case = RoboDojoCase(task='general_pickup', max_steps=200)
    task.native_env = SimpleNamespace(unstable_envs=set(), end_flag=[True], success=[False],
                                      step_lim=200, take_action_cnt=[7])
    result = task.evaluate()
    assert result.terminated and not result.success and not result.truncated


def test_native_rule_failure_stops_the_shared_episode():
    task = _Task()
    task.evaluate = lambda: TaskResult(False, terminated=True)
    actions = RoboDojoRobotActions(task)
    setup = AdapterSetup(RobotSpec(RoboDojoRobot, actions,
        {'effectors': {'left': .088, 'right': .088}}), {})
    episode = Episode(assemble_connection(setup), evaluator=task)
    assert episode.stop_reason() == 'native_failure'
    assert episode.close().status == 'native_failure'


def test_motion_converts_tcp_to_endlink_and_preserves_other_arm():
    task = _Task()
    actions = RoboDojoRobotActions(task)
    target = Pose((0.2, 0.1, 0.4), actions.read_tcp(effector='left').quaternion)

    result = actions.move_tcp(target, effector="left")

    assert result.success
    assert task.steps > 0
    native = task.native_env.actions[-1]
    assert set(native) == {
        "left_arm_joint_state", "left_ee_joint_state", "right_arm_joint_state", "right_ee_joint_state"
    }
    assert native['left_arm_joint_state'] == pytest.approx([.04993, .1, .4, 0., 0., 0.])
    assert native['right_arm_joint_state'] == pytest.approx([-.1, .2, .3, 0., 0., 0.])
    assert len(task.native_env.robot_manager.plans) == 1


def test_tcp_offset_round_trip_uses_the_rotated_measured_gripping_face():
    task = _Task()
    rotation = Rotation.from_euler('xyz', [20, -35, 70], degrees=True)
    native_pose = np.r_[[.1, .2, .3], rotation.as_quat()[[3, 0, 1, 2]]]
    task.native_env.robot_manager.poses['left'] = native_pose
    actions = RoboDojoRobotActions(task)

    public = actions.read_tcp(effector='left')
    restored = actions._native_pose(public, actions.hands['left'])

    assert public.position == pytest.approx(native_pose[:3] + rotation.apply([.15007, 0., 0.]))
    assert restored[:3] == pytest.approx(native_pose[:3])
    np.testing.assert_allclose(Rotation.from_quat(np.asarray(restored)[[4, 5, 6, 3]]).as_matrix(),
                               rotation.as_matrix(), atol=1e-8)


def test_motion_already_at_target_needs_no_plan_or_native_tick():
    task = _Task()
    actions = RoboDojoRobotActions(task)

    result = actions.move_tcp(actions.read_tcp(effector='left'), effector='left')

    assert result.success and task.steps == 0 and task.native_env.robot_manager.plans == []


def test_gripper_preserves_native_ticks_and_closing_preload():
    task = _Task()
    actions = RoboDojoRobotActions(task)

    opened = actions.read_gripper(effector="left")
    result = actions.set_gripper(0.0, effector="left")
    closed = actions.read_gripper(effector="left")

    assert opened.width_m == pytest.approx(0.0888)
    assert result.success
    assert closed.width_m == pytest.approx(0.0008)
    assert opened.holding is closed.holding is None
    assert task.steps == 1  # This test device reaches the closed stop in one tick.
    assert task.native_env.actions[-1]['left_ee_joint_state'] == [0.]


def test_failed_path_planning_moves_neither_arm():
    task = _Task()
    actions = RoboDojoRobotActions(task)
    manager = task.native_env.robot_manager
    manager.planner['right'] = SimpleNamespace(plan_path=lambda *args, **kwargs: {'status': 'Fail'})
    targets = {name: Pose((.4 if name == 'left' else -.4, .2, .3),
                          actions.read_tcp(effector=name).quaternion) for name in ['left', 'right']}

    result = actions.move_tcps(targets)

    assert not result.success and 'neither arm moved' in result.message
    assert task.steps == 0 and len(manager.plans) == 1


def test_planned_joint_playback_does_not_replan_untouched_arm():
    task = _Task()
    actions = RoboDojoRobotActions(task)
    before = task.native_env.robot_manager.joints['right'].copy()
    actions.commanded_openings['right'] = 0.
    pose = actions.read_tcp(effector='left')
    result = actions.move_tcp(Pose((pose.position[0] + .15, *pose.position[1:]), pose.quaternion), effector='left')

    assert result.success and len(task.native_env.robot_manager.plans) == 1
    for action in task.native_env.actions:
        assert action['right_arm_joint_state'] == pytest.approx(before)
        assert action['right_ee_joint_state'] == [0.]
        assert not any(key.endswith('_ee_pose') for key in action)


def test_joint_path_detour_and_local_step_limits_survive_resampling():
    task = _Task()
    actions = RoboDojoRobotActions(task)
    manager = task.native_env.robot_manager
    before = manager.joints['left'].copy()
    detour = before.copy()
    detour[0] += .3
    goal = before.copy()
    goal[0] += .1
    manager.planner['left'] = SimpleNamespace(plan_path=lambda *args, **kwargs: {
        'status': 'Success', 'position': np.array([before, detour, goal])})
    pose = actions.read_tcp(effector='left')

    result = actions.move_tcp(Pose((pose.position[0] + .1, *pose.position[1:]), pose.quaternion), effector='left')

    assert result.success and task.steps >= 10
    path = np.array([before, *(row['left_arm_joint_state'] for row in task.native_env.actions)])
    assert path[:, 0].max() > goal[0] + .1
    assert np.abs(np.diff(path, axis=0)).max() <= .05 + 1e-6


def test_uneven_planner_sampling_does_not_add_native_steps():
    task = _Task()
    actions = RoboDojoRobotActions(task)
    manager = task.native_env.robot_manager
    before = manager.joints['left'].copy()
    path = np.tile(before, (5, 1))
    path[:, 0] += [0., .001, .001, .002, .2]
    manager.planner['left'] = SimpleNamespace(plan_path=lambda *args, **kwargs: {
        'status': 'Success', 'position': path})
    pose = actions.read_tcp(effector='left')
    result = actions.move_tcp(Pose((pose.position[0] + .2, *pose.position[1:]), pose.quaternion), effector='left')
    assert result.success and task.steps <= 5  # ceil may add one floating-point boundary tick.
    commands = np.array([before, *(row['left_arm_joint_state'] for row in task.native_env.actions)])
    assert np.abs(np.diff(commands, axis=0)).max() <= .05 + 1e-6
    assert commands[-1] == pytest.approx(path[-1])


def test_native_velocity_limits_can_require_smaller_joint_steps():
    task = _Task()
    actions = RoboDojoRobotActions(task)
    task.native_env.robot_manager.robot_key[0].data.joint_vel_limits[:] = .5
    pose = actions.read_tcp(effector='left')
    result = actions.move_tcp(Pose((pose.position[0] + .1, *pose.position[1:]), pose.quaternion), effector='left')
    assert result.success and task.steps >= 5


def test_overlong_planned_motion_is_rejected_without_compression():
    task = _Task()
    actions = RoboDojoRobotActions(task)
    pose = actions.read_tcp(effector='left')

    result = actions.move_tcp(Pose((pose.position[0] + 1., *pose.position[1:]), pose.quaternion),
                              effector='left', timeout_s=.1)

    assert not result.success and 'motion limit' in result.message and task.steps == 0


def test_blocked_motion_returns_measured_failure_after_one_plan():
    task = _Task()
    actions = RoboDojoRobotActions(task)
    manager = task.native_env.robot_manager
    pose, joints = manager.poses['left'].copy(), manager.joints['left'].copy()
    native_step = task.native_env.take_action

    def blocked(action):
        native_step(action)
        manager.poses['left'] = pose.copy()
        manager.joints['left'] = joints.copy()

    task.native_env.take_action = blocked
    current = actions.read_tcp(effector='left')
    result = actions.move_tcp(Pose((current.position[0] + .1, *current.position[1:]), current.quaternion),
                              effector='left')

    assert not result.success and result.value == current
    assert 1 <= task.steps <= 12 and len(manager.plans) == 1


def test_equivalent_joint_goal_keeps_bounded_wrist_and_avoids_full_base_turn():
    current = np.array([-.4369, -2.0098])
    goal = np.array([5.9865, 2.8449])
    result = nearest_joint_goal(goal, current, np.array([[-10., 10.], [-3.14, 3.14]]),
                                np.array([True, True]))
    assert result[0] == pytest.approx(goal[0] - 2 * np.pi)
    assert result[1] == goal[1]  # Its shorter equivalent exceeds the real wrist limit.


def test_home_uses_original_joint_state_instead_of_cartesian_ik_branch():
    task = _Task()
    actions = RoboDojoRobotActions(task)
    manager = task.native_env.robot_manager
    home = actions.home_joints['left'].copy()
    manager.joints['left'][0] += .2
    manager.poses['left'][0] += .2
    result = actions.move_tcp(actions.home_tcp['left'], effector='left')
    assert result.success and manager.plans[-1][2] == 'joint'
    assert manager.plans[-1][1] == pytest.approx(home)


def test_cartesian_detour_does_not_trigger_a_tcp_goal_progress_stall():
    task = _Task()
    actions = RoboDojoRobotActions(task)
    manager = task.native_env.robot_manager
    before = manager.joints['left'].copy()
    detour, goal = before.copy(), before.copy()
    detour[0] += 1.5
    goal[0] += .1
    manager.planner['left'].plan_path = lambda *args, **kwargs: {
        'status': 'Success', 'position': np.array([before, detour, goal])}
    pose = actions.read_tcp(effector='left')
    result = actions.move_tcp(Pose((pose.position[0] + .1, *pose.position[1:]), pose.quaternion),
                              effector='left', stop_on_stall=True)
    assert result.success and task.steps >= 58
    assert max(row['left_arm_joint_state'][0] for row in task.native_env.actions) > 1.5


def test_motion_holds_last_target_until_measured_precision_arrives():
    task = _Task()
    actions = RoboDojoRobotActions(task)
    manager = task.native_env.robot_manager
    native_step = task.native_env.take_action

    def lagging(action):
        before = manager.joints['left'].copy()
        native_step(action)
        manager.joints['left'] = before + .5 * (manager.joints['left'] - before)
        manager.poses['left'][:3] = manager.joints['left'][:3]

    task.native_env.take_action = lagging
    pose = actions.read_tcp(effector='left')
    result = actions.move_tcp(Pose((pose.position[0] + .02, *pose.position[1:]), pose.quaternion),
                              effector='left', position_tolerance_m=.001)
    assert result.success and 1 < task.steps <= 11
    targets = [row['left_arm_joint_state'][0] for row in task.native_env.actions]
    assert targets == pytest.approx([targets[-1]] * len(targets))


def test_persistent_joint_tracking_divergence_stops_before_path_end():
    task = _Task()
    actions = RoboDojoRobotActions(task)
    manager = task.native_env.robot_manager
    original_pose, original_joints = manager.poses['left'].copy(), manager.joints['left'].copy()
    native_step = task.native_env.take_action

    def blocked(action):
        native_step(action)
        manager.joints['left'] = original_joints.copy()
        manager.poses['left'] = original_pose.copy()

    task.native_env.take_action = blocked
    pose = actions.read_tcp(effector='left')
    result = actions.move_tcp(Pose((pose.position[0] + 2., *pose.position[1:]), pose.quaternion), effector='left')
    assert not result.success and 'tracking diverged' in result.message
    assert 10 <= task.steps < 40


def test_collision_guard_checks_exact_executable_samples_and_rejects_without_motion():
    task = _Task()
    actions = RoboDojoRobotActions(task)
    inspected = []

    def collision(path, **kwargs):
        inspected.append(path)
        return {'status': 'collision', 'sample_index': 1, 'collision': {'kind': 'observed_environment'}}

    actions.execution_guard = SimpleNamespace(check=collision)
    pose = actions.read_tcp(effector='left')
    result = actions.move_tcp(Pose((pose.position[0] + .2, *pose.position[1:]), pose.quaternion), effector='left')
    assert not result.success and 'Actual native path rejected' in result.message
    assert task.steps == 0 and len(inspected) == 1
    path = inspected[0]['left']
    assert path[-1][0] == pytest.approx(actions.home_joints['left'][0] + .2)
    assert np.abs(np.diff(path, axis=0)).max() <= .05 + 1e-6


def test_shared_curobo_uses_one_rgbd_observation_for_planning_and_exact_playback_check():
    task = _Task()
    actions = RoboDojoRobotActions(task)
    points = np.array([[.2, .1, .3]])
    target = actions.read_tcp(effector='left')
    target = Pose((target.position[0] + .2, *target.position[1:]), target.quaternion)
    start = actions.home_joints['left']
    end = [start[0] + .2, *start[1:]]
    names = [f'left_{joint}' for joint in actions.hands['left'].arm_joints_name]

    def plan(targets, observed, *, execution_scenes):
        assert targets == {'left': target}
        assert observed is points and set(execution_scenes) == set(actions.hands)
        return {'status': 'found', 'trajectory': [dict(zip(names, start)), dict(zip(names, end))]}

    checked = []

    def check(playback, **kwargs):
        assert kwargs['points'] is points
        checked.extend(playback['left'])
        return {'status': 'clear'}

    actions.motion_analysis['left'] = SimpleNamespace(plan=plan)
    actions.execution_guard = SimpleNamespace(observed_points=lambda: points, check=check)
    result = actions.move_tcp(target, effector='left')
    assert result.success and task.native_env.robot_manager.plans == []
    np.testing.assert_allclose([row['left_arm_joint_state'] for row in task.native_env.actions], checked)


def test_gripper_close_has_bounded_settling_and_does_not_claim_unmeasured_contact():
    task = _Task()
    actions = RoboDojoRobotActions(task)
    actions.read_gripper = lambda **kwargs: GripperState(1., .088)

    result = actions.set_gripper(0., effector='left')

    assert not result.success and task.steps == 12
    assert result.value.holding is None and 'Holding is unmeasured' in result.message


def test_partial_closing_dwell_includes_native_preload_range():
    task = _Task()
    actions = RoboDojoRobotActions(task)
    actions.hands['left'].gripper_scale = [-.01, .044]
    actions.read_gripper = lambda **kwargs: GripperState(.5, .044, False)

    result = actions.set_gripper(0., effector='left')

    assert not result.success and task.steps == 10


@pytest.mark.parametrize('target,measurements', [
    (.5, [0., .12, .25, .36, .4314679, .46, .48, .492]),
    (1., [.5, .64, .75, .8597897, .91, .95, .975, .989, .995]),
])
def test_gripper_keeps_native_target_until_lagging_jaws_reach_tolerance(target, measurements):
    task = _Task()
    actions = RoboDojoRobotActions(task)
    actions.read_gripper = lambda **kwargs: GripperState(
        measurements[min(task.steps, len(measurements) - 1)], holding=False)

    result = actions.set_gripper(target, effector='left', tolerance=.01)

    assert result.success and task.steps == len(measurements) - 1
    assert abs(result.value.opening - target) <= .01
    # Every additional physics tick holds the same arm posture and jaw target;
    # the controller is not asked to repeat IK or to reset the jaw trajectory.
    first = task.native_env.actions[0]
    for action in task.native_env.actions:
        assert action['left_ee_joint_state'] == first['left_ee_joint_state']
        for name in ('left', 'right'):
            np.testing.assert_array_equal(action[f'{name}_arm_joint_state'], first[f'{name}_arm_joint_state'])
        assert action['right_ee_joint_state'] == first['right_ee_joint_state']


def test_gripper_settling_respects_short_duration_and_reports_measured_failure():
    task = _Task()
    actions = RoboDojoRobotActions(task)
    measurements = [0., .12, .25, .36, .4314679, .46, .48, .492]
    actions.read_gripper = lambda **kwargs: GripperState(
        measurements[min(task.steps, len(measurements) - 1)], holding=False)

    result = actions.set_gripper(.5, effector='left', duration_s=.16, tolerance=.01)

    assert result.status == 'failure' and task.steps == 4
    assert result.value.opening == pytest.approx(.4314679)


def test_gripper_does_not_spend_a_long_duration_on_a_blocked_opening():
    task = _Task()
    actions = RoboDojoRobotActions(task)
    actions.read_gripper = lambda **kwargs: GripperState(.5, .044, False)

    result = actions.set_gripper(1., effector='left', duration_s=60., tolerance=.01)

    assert result.status == 'failure' and task.steps == 9
    assert result.value.opening == .5


def test_gripper_uses_requested_duration_while_recorded_jaws_keep_converging():
    # Measured right-jaw openings from formal42 fold_clothes, steps438-449.
    # The old travel+settling cap stopped at0.99335 despite ongoing convergence.
    measurements = [.20004870, .39244401, .57571072, .73666083,
                    .84408449, .90783039, .94551364, .96779071,
                    .98095910, .98874395, .99334569, .99615321]
    task = _Task()
    actions = RoboDojoRobotActions(task)
    actions.hands['right'].gripper_scale = [-.01, .044]
    actions.read_gripper = lambda **kwargs: GripperState(
        measurements[min(task.steps, len(measurements) - 1)], holding=False)

    result = actions.set_gripper(1., effector='right', duration_s=.8, tolerance=.005)

    assert result.success and task.steps == 11
    assert result.value.opening == pytest.approx(.99615321)
    assert all(action['right_ee_joint_state'] == [1.] for action in task.native_env.actions)


def test_gripper_slow_progress_is_bounded_by_the_requested_duration():
    task = _Task()
    actions = RoboDojoRobotActions(task)
    actions.read_gripper = lambda **kwargs: GripperState(.5 + task.steps * .01, holding=False)

    result = actions.set_gripper(1., effector='left', duration_s=.8, tolerance=.005)

    assert result.status == 'failure' and task.steps == 20
    assert result.value.opening == pytest.approx(.7)


def test_gripper_does_not_mistake_slow_convergence_for_a_blocked_jaw():
    task = _Task()
    actions = RoboDojoRobotActions(task)
    actions.read_gripper = lambda **kwargs: GripperState(.988 + task.steps * .00011, holding=False)

    result = actions.set_gripper(1., effector='left', duration_s=1., tolerance=.01)

    assert result.success and task.steps == 19
    assert abs(result.value.opening - 1.) <= .01


def test_small_sensor_noise_does_not_extend_a_blocked_jaw_to_a_long_timeout():
    task = _Task()
    actions = RoboDojoRobotActions(task)
    actions.read_gripper = lambda **kwargs: GripperState(.5 + (task.steps % 2) * 1e-6, holding=False)

    result = actions.set_gripper(1., effector='left', duration_s=60., tolerance=.01)

    assert result.status == 'failure' and task.steps == 9


def test_repeated_close_at_the_requested_opening_does_not_consume_ticks():
    task = _Task()
    actions = RoboDojoRobotActions(task)
    actions.commanded_openings['left'] = 0.
    actions.read_gripper = lambda **kwargs: GripperState(0., .0008)

    result = actions.set_gripper(0., effector='left')

    assert result.success and task.steps == 0 and actions.commanded_openings['left'] == 0.
    assert result.value.holding is None


def test_blocked_close_keeps_preload_without_claiming_a_grasp():
    task = _Task()
    actions = RoboDojoRobotActions(task)
    actions.read_gripper = lambda **kwargs: GripperState(.3, .0264)

    result = actions.set_gripper(0., effector='left')

    assert result.status == 'failure' and 1 < task.steps < 20
    assert result.value.holding is None and result.value.opening == .3
    assert actions.commanded_openings['left'] == 0.
    assert all(action['left_ee_joint_state'] == [0.] for action in task.native_env.actions)


@pytest.mark.parametrize('opening', [0., .02])
def test_new_close_near_closed_stop_still_sends_native_preload(opening):
    task = _Task()
    actions = RoboDojoRobotActions(task)
    actions.read_gripper = lambda **kwargs: GripperState(opening, .088 * opening)

    result = actions.set_gripper(0., effector='left')

    assert result.success and task.steps == 1
    assert task.native_env.actions[-1]['left_ee_joint_state'] == [0.]
    assert actions.commanded_openings['left'] == 0.


def test_missing_gripper_measurement_does_not_latch_a_future_close():
    task = _Task()
    actions = RoboDojoRobotActions(task)
    actions.read_gripper = lambda **kwargs: GripperState()

    result = actions.set_gripper(0., effector='left')

    assert result.status == 'unknown' and task.steps == 0
    assert actions.commanded_openings['left'] == 1.


def test_old_grasp_tcp_calibration_is_rejected_before_inference():
    actions = RoboDojoRobotActions(_Task())
    actions.grasp_geometry = {'effectors': {name: {'model_base_to_native_tcp_m': [0., 0., .145]}
                                           for name in actions.hands}}
    with pytest.raises(ValueError, match='calibration TCP differs'):
        actions._verify_grasp_tcp()
    for binding in actions.grasp_geometry['effectors'].values():
        binding['model_base_to_native_tcp_m'] = [0., 0., .15007]
    actions._verify_grasp_tcp()


@pytest.mark.parametrize('effector', ['left', 'right'])
@pytest.mark.parametrize('opening', [0., .25, .5, .75, 1.])
@pytest.mark.parametrize('command_scale', [[0., .044], [-.01, .044]])
def test_intended_width_matches_measured_jaws_and_native_command(effector, opening, command_scale):
    task = _Task()
    actions = RoboDojoRobotActions(task)
    hand = actions.hands[effector]
    hand.gripper_scale = command_scale
    before = task.steps
    width = actions.read_gripper_width(effector=effector, opening=opening)
    assert task.steps == before
    assert width == pytest.approx(.0008 + .088 * opening)

    # Reconstruct the physical joints from the native normalized command,
    # including the closing preload outside the mechanical range.
    command = actions._native_opening(hand, opening)
    low, high = command_scale
    position = np.clip(low + command * (high - low), 0., .044)
    task.native_env.robot_manager.jaws[effector] = np.full(2, position)
    measured = actions.read_gripper(effector=effector)
    assert measured.opening == pytest.approx(opening)
    assert measured.width_m == pytest.approx(width)


@pytest.mark.parametrize('joints,opening,width', [
    ([.01, .03], .01 / .044, .0408),
    ([-.0001, -.0001], 0., .0006),
    ([.0441, .0442], 1., .0891),
    ([-.00041, -.00041], 0., 0.),
    ([-.001, -.001], 0., 0.),
])
def test_actual_gap_uses_both_measured_outward_fingers_without_opening_clipping(joints, opening, width):
    task = _Task()
    actions = RoboDojoRobotActions(task)
    actions.commanded_openings['left'] = 0.  # Closing preload is not a joint measurement.
    task.native_env.robot_manager.jaws['left'] = np.asarray(joints)

    measured = actions.read_gripper(effector='left')

    assert measured.opening == pytest.approx(opening)
    assert measured.width_m == pytest.approx(width)
    assert task.steps == 0


def test_measured_gap_is_independent_of_commanded_closing_preload():
    task = _Task()
    actions = RoboDojoRobotActions(task)
    actions.hands['left'].gripper_scale = [-.01, .044]
    actions.commanded_openings['left'] = 0.
    task.native_env.robot_manager.jaws['left'] = np.array([.02, .03])

    assert actions._native_opening(actions.hands['left'], 0.) == 0.
    assert actions.read_gripper(effector='left').width_m == pytest.approx(.0508)


def test_gripper_gap_geometry_is_cached_at_adapter_construction(monkeypatch):
    calls = []
    def geometry(*args):
        calls.append(args)
        return {'offset_m': .15007, 'closed_pad_gap_m': .0008}
    monkeypatch.setattr('adapter.robodojo.binding.grasp_point_geometry', geometry)
    actions = RoboDojoRobotActions(_Task())
    for _ in range(3):
        for name in ['left', 'right']:
            assert actions._max_gripper_width(actions.hands[name]) == pytest.approx(.0888)
            actions.read_gripper_width(effector=name, opening=.5)
            actions.read_gripper(effector=name)
    assert len(calls) == 2


@pytest.mark.parametrize('effector', ['left', 'right'])
@pytest.mark.parametrize('opening', [.25, .5, .75, 1.])
def test_grasp_model_receives_selected_hand_and_entry_opening(monkeypatch, effector, opening):
    actions = RoboDojoRobotActions(_Task())
    actions.grasp_model_endpoint = 'http://model.invalid'
    # Distinct hands catch accidentally reading one effector's calibration
    # for both. The midpoint also carries the fixed closed-pad gap.
    actions.grasp_geometry = {'effectors': {
        name: {'collision_bodies': [], 'sweep_volume_params': {
            'extents_open': [.002 + travel, .02, .02],
            'extents_mid': [.002 + travel / 2, .02, .02],
            'offset_open': [0., 0., .15], 'offset_mid': [0., 0., .15],
            'fingertip_depth': .16}}
        for name, travel in [('left', .088), ('right', .06)]}}
    points = np.zeros((9, 3))
    captured = []

    def infer(url, *, json, **kwargs):
        assert url == 'http://model.invalid/grasps'
        captured.append(decode(json))
        value = {'grasps': np.eye(4)[None], 'scores': np.ones(1), 'provenance': {
            'points_sha256': hashlib.sha256(np.asarray(points, dtype=np.float32).tobytes()).hexdigest()}}
        return SimpleNamespace(is_error=False, json=lambda: {'value': encode(value)})

    monkeypatch.setattr('adapter.common.grasp_model.httpx.post', infer)
    before = actions.task.steps
    result = actions.infer_grasps(points, effector=effector, opening=opening)
    travel = .088 if effector == 'left' else .06
    sweep = captured[0]['sweep_volume_params']
    assert sweep['extents_open'][0] == pytest.approx(.002 + travel * opening)
    assert sweep['extents_mid'][0] == pytest.approx(.002 + travel * opening / 2)
    assert result['grasps'].shape == (1, 4, 4)
    assert actions.task.steps == before


def test_gripper_reads_actual_joint_opening_without_contact_sensors():
    task = _Task()
    actions = RoboDojoRobotActions(task)
    actions.commanded_openings['left'] = 1.
    task.native_env.robot_manager.jaws['left'] = np.array([.02, .02])
    measured = actions.read_gripper(effector='left')
    assert measured.opening == pytest.approx(.02 / .044)
    assert measured.width_m == pytest.approx(.0408)
    assert measured.holding is None and task.steps == 0


def test_passive_hold_advances_native_time_without_changing_posture():
    task = _Task()
    actions = RoboDojoRobotActions(task)
    before = dict(task.native_env.robot_manager.poses)
    result = actions.hold(.2)
    assert result.success and task.steps == 5
    for name, pose in before.items():
        np.testing.assert_array_equal(task.native_env.robot_manager.poses[name], pose)


def test_grasp_assembly_keeps_declared_hardware_actions(tmp_path):
    task = _Task()
    actions = RoboDojoRobotActions(task)
    binding = {'sweep_volume_params': {}, 'model_base_to_native_tcp_m': [0., 0., .145],
               'collision_bodies': [], 'collision_radius_m': .18}
    path = tmp_path / 'calibration.json'
    path.write_text(json.dumps({'effectors': {'left': binding, 'right': binding}}))
    setup = with_grasp_model(AdapterSetup(RobotSpec(RoboDojoRobot, actions,
                            {'effectors': {'left': .088, 'right': .088}})), 'http://localhost:8098', str(path))
    assert 'hold' in action_methods(setup.robot.device_type)


def test_camera_coordinates_are_converted_to_the_episode_local_world():
    camera = RoboDojoCameraActions(_Task())
    frame = camera.capture(camera="scene")

    assert frame.depth is not None and frame.depth.shape == (3, 4)
    assert frame.world_from_camera[:3, 3] == pytest.approx((0.2, 0.3, 1.3))
    assert frame.intrinsics[1, 1] == 100.  # Native rendered-frame K, not sensor aperture metadata (110).


def test_camera_refuses_a_missing_native_intrinsic_calibration():
    task = _Task()
    read = task.native_env.get_obs
    def uncalibrated():
        observation = read()
        observation['vision']['cam_head']['intrinsic_matrix'] = np.eye(3)
        return observation
    task.native_env.get_obs = uncalibrated
    with pytest.raises(OperationStopped, match='valid native intrinsic calibration'):
        RoboDojoCameraActions(task).capture(camera='scene')


def _calibrated_rgb_observation(native_env):
    observation = _NativeEnv.get_obs(native_env)
    for name, frame in observation['vision'].items():
        rgb_frame = dict(frame)
        rgb_frame.pop('depth')
        world_from_mount = frame['extrinsic_matrix'].copy()
        world_from_mount[:3, :3] = np.diag([1., -1., -1.])
        rgb_frame['extrinsic_matrix'] = world_from_mount
        observation['vision'][name] = rgb_frame
    return observation


@pytest.mark.parametrize('calibrated_rgb', [False, True])
def test_open_adapter_exposes_only_camera_skills_for_the_selected_mode(monkeypatch, tmp_path, calibrated_rgb):
    task = _Task()
    task.calibrated_rgb = calibrated_rgb
    task.root = tmp_path
    task.close = lambda: None
    if calibrated_rgb:
        task.native_env.get_obs = lambda: _calibrated_rgb_observation(task.native_env)
    monkeypatch.setattr('adapter.robodojo.binding.RoboDojoTask', lambda config: task)

    with open_adapter({'calibrated_rgb': calibrated_rgb}) as setup:
        connection = assemble_connection(setup)
        assert connection.robot.actions.read_gripper(effector='left').holding is None
        feedback = connection.robot.to_dict()['state']['effectors']['left']['gripper']
        assert set(feedback) == {'opening', 'width_m'}
        camera = connection.cameras['scene']
        frame = camera.actions.capture(camera='scene')
        assert (frame.depth is None) is calibrated_rgb
        assert hasattr(camera, 'measure_region') == (not calibrated_rgb)
        assert frame.intrinsics[1, 1] == 100.
        np.testing.assert_allclose(frame.world_from_camera[:3, :3], np.eye(3))
        np.testing.assert_allclose(frame.world_from_camera[:3, 3], [.2, .3, 1.3])
        assert camera.observe(save_path=str(tmp_path / 'camera')).success
        assert task.steps == 0
        if calibrated_rgb:
            assert not camera.to_dict()['objects']


@pytest.mark.parametrize('depth_channel', ['depth', 'approximate_depth', 'distance_to_image_plane'])
def test_calibrated_rgb_rejects_depth_on_any_native_camera(depth_channel):
    task = _Task()

    def mixed_observation():
        observation = _calibrated_rgb_observation(task.native_env)
        wrist = observation['vision']['cam_left_wrist']
        observation['vision']['cam_left_wrist'] = {**wrist, depth_channel: np.ones((3, 4))}
        return observation

    task.native_env.get_obs = mixed_observation
    with pytest.raises(OperationStopped, match='rejected a native depth channel'):
        RoboDojoCameraActions(task, calibrated_rgb=True).capture(camera='scene')


def test_calibrated_rgb_checks_native_mount_against_the_live_optical_pose():
    task = _Task()

    def shifted_mount():
        observation = _calibrated_rgb_observation(task.native_env)
        observation['vision']['cam_head']['extrinsic_matrix'][0, 3] += .02
        return observation

    task.native_env.get_obs = shifted_mount
    with pytest.raises(OperationStopped, match='do not match the rendered optical pose'):
        RoboDojoCameraActions(task, calibrated_rgb=True).capture(camera='scene')


@pytest.mark.parametrize('depth', [False, True], ids=['rgb-only', 'rgbd'])
def test_camera_config_registers_native_depth_only_in_rgbd_mode(depth):
    rgb = {'type': 'rgb', 'device': 'cpu'}
    native_annotators = {'common': {'rgb_capture': rgb, 'depth_capture': {'type': 'distance_to_image_plane'}},
                         'cam_left_wrist': {'approx_depth': {'type': 'distance_to_camera'}}}
    config = SimpleNamespace(camera={'annotator': native_annotators})
    updates = {}

    def update(_config, path, value, *, merge=True, force_add):
        updates[path] = value, merge

    omega_conf = SimpleNamespace(update=update)
    if depth:
        RoboDojoTask._require_rgbd_calibration(omega_conf, config)
    else:
        RoboDojoTask._configure_camera_observations(omega_conf, config, depth=False)

    assert updates['eval_cfg.observation.vision.depth'][0] is depth
    assert updates['eval_cfg.observation.vision.approximate_depth'][0] is False
    for channel in ('intrinsic_matrix', 'extrinsic_matrix'):
        assert updates[f'eval_cfg.observation.vision.{channel}'][0] is True
    for name, native in native_annotators.items():
        expected = {'enabled': True, 'rgb_capture': rgb}
        if depth:
            expected = {**native, **expected,
                        'depth_capture': {'type': 'distance_to_image_plane', 'device': 'cpu'}}
        assert updates[f'camera.annotator.{name}'] == (expected, depth)


def test_calibrated_rgb_fails_fast_on_contradictory_settings():
    with pytest.raises(ValueError, match='must be a boolean'):
        RoboDojoTask({'calibrated_rgb': 'false'})
    with pytest.raises(ValueError, match='depth-dependent services'):
        RoboDojoTask({'calibrated_rgb': True, 'curobo_python': '/path/to/worker/python'})


class _CpuArray:
    def __init__(self, values):
        self.values = np.asarray(values)

    def cpu(self):
        return self.values


def test_motion_export_keeps_both_native_arms_under_episode_local_roots(tmp_path):
    urdf = tmp_path / "x5.urdf"
    links = "".join(f'<link name="link{i}"/>' for i in range(9))
    joints = "".join(
        f'<joint name="joint{i}" type="prismatic"><parent link="link{i - 1}"/>'
        f'<child link="link{i}"/><limit lower="0" upper="1" effort="1" velocity="1"/></joint>'
        for i in range(1, 9)
    )
    urdf.write_text(f'<robot name="x5">{links}{joints}</robot>')
    task = _Task()
    actions = RoboDojoRobotActions(task)
    keys = []
    for index, hand in enumerate(actions.hands.values()):
        hand.urdf_path = str(urdf)
        hand.entity_origin_pose = [(-0.3 if index == 0 else 0.3), -0.45, 0.765, 1.0, 0.0, 0.0, 0.0]
        hand.ee_link_name = "link6"
        hand.delta_matrix = np.eye(3)
        keys.append(SimpleNamespace(
            cfg=SimpleNamespace(prim_path=f'/World/envs/env_.*/robot{index}'),
            joint_names=[f"joint{i}" for i in range(1, 9)],
            data=SimpleNamespace(joint_pos_limits=[_CpuArray([[0.0, 1.0]] * 8)]),
        ))
    task.native_env.robot_manager.robot_key = keys

    directory = tmp_path / "export"
    directory.mkdir()
    descriptions = export_hardware(actions, directory, native_meshes=False)

    assert set(descriptions) == {"left", "right"}
    assert descriptions["left"]["arm_joints"] == [f"left_joint{i}" for i in range(1, 7)]
    assert descriptions["right"]["finger_joints"] == ["right_joint7", "right_joint8"]
    assert descriptions["left"]["tcp_body"] == "left_link6"
    assert descriptions['left']['tcp_position'] == pytest.approx([.15007, 0., 0.])
    assert descriptions["left"]["finger_positions"]["left_joint7"] == [0., 1.]
    exported = Path(descriptions["left"]["path"]).read_text()
    assert "left_world" in exported and "right_world" in exported
