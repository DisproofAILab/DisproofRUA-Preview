"""Independent Robot methods use declared hardware interfaces and local sensing."""
from dataclasses import replace
import inspect
import json
from types import SimpleNamespace

import pytest

from disproof_rua.client import decode, encode
from disproof_rua.types import AdapterSetup, ElevationState, GripperState, Object, Pose, Region, Result, RobotSpec
from disproof_rua.robot.actions import BaseMotion, CartesianMotion, CoordinatedMotion, ElevationControl, GripperControl
from disproof_rua.robot import CoordinatedLifting, Elevation, Grasping, GripperMotion, Motion, Navigation, Placing, Robot
from disproof_rua.server import Episode, assemble_connection
from disproof_rua import Connection
from disproof_rua.server import describe_device
from devices import make_episode, make_robot, TaskDouble
from disproof_rua.robot.library import grasp_poses
from devices import ActionsDouble

class PandaHardware(Motion, GripperMotion, Grasping, Placing, Robot):
    pass


class PairedHardware(Motion, GripperMotion, Grasping, Placing, CoordinatedLifting, Robot):
    pass


class MobileHardware(Motion, GripperMotion, Grasping, Placing, Navigation, Robot):
    pass


ALL_TYPES = (PandaHardware, PairedHardware, MobileHardware)


class DualDevice(CartesianMotion, GripperControl, CoordinatedMotion):
    def __init__(self):
        self.left, self.right = ActionsDouble(True), ActionsDouble(True)
        self.pose = Pose((0., 0., 0.), (0., 0., 0., 1.))

    def move_tcp(self, target, *, effector, **kwargs) -> Result:
        return (self.left if effector == 'left' else self.right).move_tcp(target, effector='arm', **kwargs)

    def set_gripper(self, opening, *, effector, **kwargs) -> Result:
        return (self.left if effector == 'left' else self.right).set_gripper(opening, effector='arm', **kwargs)

    def read_tcp(self, *, effector) -> Pose:
        return (self.left if effector == 'left' else self.right).state.pose

    def read_gripper_width(self, *, effector, opening=1.) -> float:
        return .08 * opening

    def read_gripper(self, *, effector) -> GripperState:
        return (self.left if effector == 'left' else self.right).state.gripper

    def move_tcps(self, targets, **kwargs) -> Result:
        for name, pose in targets.items():
            result = self.move_tcp(pose, effector=name, **kwargs)
            if not result.success:
                return result
        return Result('success', value={name: self.read_tcp(effector=name) for name in targets})


class MobileDevice(ActionsDouble, BaseMotion):
    def __init__(self):
        super().__init__(True)
        self.base = Pose((0., 0., 0.), (0., 0., 0., 1.))

    def move_base(self, target, **kwargs) -> Result:
        self.base = target
        return Result('success')

    def read_base(self) -> Pose:
        return self.base


def robot_fixture(cls):
    if cls is PairedHardware:
        device = DualDevice()
        return cls.initialize(device, effectors={'left': .08, 'right': .08}, base_pose=device.pose), device.left
    if cls is MobileHardware:
        device = MobileDevice()
        return cls.initialize(device, effectors={'arm': .08}), device
    device = ActionsDouble(True)
    return cls.initialize(device, effectors={'arm': .08}), device


@pytest.mark.parametrize('cls', ALL_TYPES)
def test_each_robot_executes_pick_place_and_return_home(cls):
    robot, device = robot_fixture(cls)
    target = Object(id='obj_001', measurement=Region(0,
                    Pose((0., 0., .3), (0., 0., 0., 1.)), (.02, .02, .02)))
    name = next(iter(robot.max_opening_m))
    assert robot.pick(target, effector=name).success
    assert robot.place(target, effector=name).status == 'unknown'
    assert robot.return_home(effector=name).success
    assert len(device.commands) == 11
    assert robot.state is not device.state


def test_shared_interfaces_route_to_selected_arm_and_mobile_base():
    robot, left = robot_fixture(PairedHardware)
    target = Pose((.2, .1, .7), (0., 0., 0., 1.))
    assert robot.move_to(target, effector='right').success
    assert robot.actions.right.state.pose == target and not left.commands
    assert robot.set_gripper(.3, effector='right').success
    assert robot.actions.right.state.gripper.opening == .3
    assert 'effector' in describe_device(robot)['skills']['pick']['signature']
    mobile, device = robot_fixture(MobileHardware)
    assert isinstance(device, MobileDevice)
    assert mobile.navigate(target).success and device.base == target
    assert mobile.actions.read_base() == target and not device.commands


@pytest.mark.parametrize('cls', ALL_TYPES)
def test_actions_update_each_embodiment_without_camera_capture(cls, case, tmp_path):
    robot, device = robot_fixture(cls)
    host = ActionsDouble()
    session = Episode(Connection(robot, {}), TaskDouble(host))
    before = robot.state
    target = Pose((.1, .2, .6), (0., 0., 0., 1.))
    if cls is PairedHardware:
        session.action('robot', 'move_tcp', (target,), {'effector': 'right'})
    else:
        session.action('robot', 'move_tcp', (target,), {'effector': 'arm'})
    if cls is MobileHardware:
        session.action('robot', 'move_base', (target,))
    assert robot.state is not before
    if cls is PairedHardware:
        assert robot.state.effectors['right'].pose == target and robot.state.effectors['left'] == before.effectors['left']
    elif cls is MobileHardware:
        assert robot.state.pose == target and robot.state.effectors['arm'].pose == target
    else:
        assert robot.state.pose == target
    assert device.observations == host.observations == 0
    assert session.action_count == (2 if cls is MobileHardware else 1)
    assert not hasattr(robot, 'refresh_state')
    assert list(tmp_path.iterdir()) == []
    session.close()


def test_skill_uses_live_local_state_not_old_snapshot(adapter):
    robot = make_robot(adapter)
    original = robot.state.pose
    adapter.state = replace(adapter.state, pose=Pose((0., 0., 1.2), original.quaternion))
    target = Object(id='target', measurement=Region(0,
                    Pose((.1, .1, .3), original.quaternion), (.02, .02, .02)))
    assert robot.place(target).status == 'unknown'
    assert adapter.commands[0][1]['target'].position[2] == 1.2
    assert robot.state.pose == original and adapter.observations == 0


def test_skill_stops_after_action_failure(adapter):
    robot = make_robot(adapter)
    adapter.fail_motion = True
    target = Object(id='target', measurement=Region(0,
                    Pose((0., 0., .3), robot.pose.quaternion), (.02, .02, .02)))
    result = robot.pick(target)
    assert not result.success and [name for name, _ in adapter.commands] == ['set_gripper', 'move_tcp']


def test_command_signatures_and_skill_defaults_are_normal_python(adapter):
    robot = make_robot(adapter)
    assert inspect.signature(robot.pick).parameters['depth'].default == .015
    signature = describe_device(robot)['actions']['move_tcp']['signature']
    assert 'target:' in signature and 'Pose' in signature and 'self' not in signature
    with pytest.raises(ValueError, match='effector'):
        robot.return_home(effector='right')
    assert adapter.commands == []


def test_explicit_rim_grasp_and_offset_place_keep_default_width_guard():
    robot, adapter = robot_fixture(PandaHardware)
    target = Object(id='wide', measurement=Region(0,
                    Pose((.1, .2, .3), (0., 0., 0., 1.)), (.12, .10, .04)))
    assert not robot.pick(target).success and adapter.commands == []
    assert robot.pick(target, edge='-x', depth=.02).success
    grasp = adapter.commands[2][1]['target']
    assert grasp.position == pytest.approx((.04, .2, .3))
    assert robot.place(target, offset=(-.06, .01)).status == 'unknown'
    release = adapter.commands[-3][1]['target']
    assert release.position == pytest.approx((.04, .21, .38))
    with pytest.raises(ValueError, match='rim edge'):
        grasp_poses(target.region, robot.pose, .08, .08, .02, 'invalid')


@pytest.mark.parametrize('cls', ALL_TYPES)
def test_grasp_prepares_a_grip_without_lifting_and_lift_uses_measured_steps(cls):
    robot, device = robot_fixture(cls)
    name = next(iter(robot.max_opening_m))
    target = Object(measurement=Region(0, Pose((.1, .2, .3), (0., 0., 0., 1.)), (.02, .02, .02)))
    assert robot.grasp(target, effector=name).success
    assert [kind for kind, _ in device.commands] == ['set_gripper', 'move_tcp', 'move_tcp', 'set_gripper']
    grasp_z = device.state.pose.position[2]
    result = robot.lift(.04, step=.02, effector=name)
    assert result.success and isinstance(result.value, Pose)
    assert [command['target'].position[2] for _, command in device.commands[4:]] == pytest.approx(
        [grasp_z + .02, grasp_z + .04])


@pytest.mark.parametrize('holding,status', [(False, 'failure'), (None, 'unknown')])
def test_lift_does_not_move_an_unconfirmed_grip(holding, status):
    device = ActionsDouble(holding)
    robot = make_robot(device)
    assert robot.lift().status == status
    assert not device.commands


def test_lift_stops_after_measured_grip_loss():
    device = ActionsDouble(True)
    robot = make_robot(device)
    move = device.move_tcp

    def lose_grip(*args, **kwargs):
        result = move(*args, **kwargs)
        device.state = replace(device.state, gripper=replace(device.state.gripper, holding=False))
        return result

    device.move_tcp = lose_grip
    assert robot.lift(.08, step=.02).status == 'failure'
    assert len(device.commands) == 1 and device.state.pose.position[2] == pytest.approx(.42)


def test_multi_effector_selection_is_explicit_and_capabilities_check_all_actions():
    robot, device = robot_fixture(PairedHardware)
    with pytest.raises(ValueError, match='Select an effector'):
        robot.move_to(Pose((.1, .2, .3), (0., 0., 0., 1.)))
    assert not device.commands
    with pytest.raises(TypeError, match='requires CoordinatedMotion'):
        assemble_connection(AdapterSetup(RobotSpec(PairedHardware, ActionsDouble(),
                                             {'effectors': {'left': .08, 'right': .08}})))
    assert PandaHardware.pick is PairedHardware.pick is MobileHardware.pick is Grasping.pick
    assert PandaHardware.place is PairedHardware.place is MobileHardware.place is Placing.place


@pytest.mark.parametrize('cls', ALL_TYPES)
def test_explicit_motion_precision_reaches_the_selected_device_and_home(cls):
    robot, device = robot_fixture(cls)
    name = next(iter(robot.home))
    target = Pose((.1, .2, .3), (0., 0., 0., 1.))
    assert robot.move_to(target, effector=name, position_tolerance_m=.002,
                         rotation_tolerance_rad=.025).success
    assert device.commands[-1][1]['position_tolerance_m'] == .002
    assert device.commands[-1][1]['rotation_tolerance_rad'] == .025
    assert robot.return_home(effector=name, position_tolerance_m=.003,
                             rotation_tolerance_rad=.04).success
    assert device.commands[-1][1]['target'] == robot.home[name]
    assert device.commands[-1][1]['position_tolerance_m'] == .003
    assert device.commands[-1][1]['rotation_tolerance_rad'] == .04


def test_small_move_reports_measured_no_motion_until_tighter_precision_is_requested():
    class ArrivalDevice(ActionsDouble):
        def move_tcp(self, target, *, effector, position_tolerance_m=.01,
                     rotation_tolerance_rad=.12, **kwargs):
            distance = sum((a-b)**2 for a, b in zip(target.position, self.state.pose.position)) ** .5
            if distance <= position_tolerance_m:
                self.commands.append(('move_tcp', {'target': target,
                    'position_tolerance_m': position_tolerance_m,
                    'rotation_tolerance_rad': rotation_tolerance_rad}))
                return Result('success', 'Already within measured tolerance', self.state.pose)
            return super().move_tcp(target, effector=effector,
                position_tolerance_m=position_tolerance_m,
                rotation_tolerance_rad=rotation_tolerance_rad, **kwargs)

    device = ArrivalDevice(True)
    robot = make_robot(device)
    before = device.state.pose
    target = Pose((before.position[0]+.009, *before.position[1:]), before.quaternion)
    result = robot.move_to(target)
    assert result.success and result.value == before and device.state.pose == before
    assert device.commands[-1][1]['position_tolerance_m'] == .01
    result = robot.move_to(target, position_tolerance_m=.002)
    assert result.success and result.value == target and device.state.pose == target
    assert len(device.commands) == 2


@pytest.mark.parametrize('operation', ['move_to', 'return_home', 'place', 'grasp'])
@pytest.mark.parametrize('precision', [{'position_tolerance_m': 0.},
                                     {'rotation_tolerance_rad': float('nan')}])
def test_invalid_precision_cannot_start_physical_control(operation, precision):
    device = ActionsDouble(True)
    robot = make_robot(device)
    target = Object(measurement=Region(0, Pose((.1, .2, .3), (0., 0., 0., 1.)), (.02, .02, .02)))
    args = () if operation == 'return_home' else (target.pose if operation == 'move_to' else target,)
    with pytest.raises(ValueError, match='tolerances'):
        getattr(robot, operation)(*args, **precision)
    assert device.commands == []


def test_explicit_precision_preserves_failure_and_measured_endpoint():
    device = ActionsDouble(True)
    device.fail_motion = True
    robot = make_robot(device)
    before = device.state.pose
    result = robot.move_to(Pose((.1, .2, .3), before.quaternion), position_tolerance_m=.001)
    assert result.status == 'failure' and result.value == before
    assert len(device.commands) == 1


@pytest.mark.parametrize('method', ['pick', 'grasp'])
@pytest.mark.parametrize('cls', ALL_TYPES)
def test_contact_precision_is_shared_by_direct_grasps_without_tightening_transit(cls, method):
    robot, device = robot_fixture(cls)
    name = next(iter(robot.home))
    target = Object(measurement=Region(0, Pose((.1, .2, .3), (0., 0., 0., 1.)), (.02, .02, .02)))
    assert getattr(robot, method)(target, effector=name, position_tolerance_m=.002,
                                  rotation_tolerance_rad=.025).success
    moves = [inputs for kind, inputs in device.commands if kind == 'move_tcp']
    assert moves[0]['position_tolerance_m'] == .01
    assert moves[1]['position_tolerance_m'] == .002
    assert moves[1]['rotation_tolerance_rad'] == .025
    if method == 'pick':
        assert moves[-1]['position_tolerance_m'] == .01


def test_placement_precision_applies_to_release_pose_and_keeps_task_result_unknown():
    device = ActionsDouble(True)
    robot = make_robot(device)
    target = Object(measurement=Region(0, Pose((.1, .2, .3), (0., 0., 0., 1.)), (.3, .3, .02)))
    result = robot.place(target, position_tolerance_m=.002, rotation_tolerance_rad=.025)
    assert result.status == 'unknown'
    moves = [inputs for kind, inputs in device.commands if kind == 'move_tcp']
    assert [m['position_tolerance_m'] for m in moves] == [.01, .01, .002, .01]
    assert [m['rotation_tolerance_rad'] for m in moves] == [.12, .12, .025, .12]


def test_beside_placement_forwards_release_precision_with_observed_body_offset():
    device = ActionsDouble(True)
    robot = make_robot(device)
    support = Object(measurement=Region(0, Pose((.1, .2, .3), (0., 0., 0., 1.)), (.5, .5, .02)))
    reference = Object(measurement=Region(0, Pose((.1, .2, .33), (0., 0., 0., 1.)), (.04, .04, .04)))
    body = Object(measurement=Region(0, device.state.pose, (.02, .02, .02)))
    result = robot.place_beside(reference, support, body, direction=(1., 0.),
                                position_tolerance_m=.002)
    assert result.status == 'unknown'
    moves = [inputs for kind, inputs in device.commands if kind == 'move_tcp']
    assert [m['position_tolerance_m'] for m in moves] == [.01, .01, .002, .01]
    assert all(m['rotation_tolerance_rad'] == .12 for m in moves)


def test_failed_precise_lowering_does_not_open_the_gripper_or_repeat_the_route():
    device = ActionsDouble(True)
    move = device.move_tcp

    def reject_precise_lowering(*args, **kwargs):
        if kwargs.get('position_tolerance_m') == .002:
            device.commands.append(('move_tcp', kwargs))
            return Result('failure', 'Measured release pose is not reached', device.state.pose)
        return move(*args, **kwargs)

    device.move_tcp = reject_precise_lowering
    robot = make_robot(device)
    target = Object(measurement=Region(0, Pose((.1, .2, .3), (0., 0., 0., 1.)), (.3, .3, .02)))
    result = robot.place(target, position_tolerance_m=.002)
    assert result.status == 'failure' and 'lower' in result.message
    assert [kind for kind, _ in device.commands] == ['move_tcp'] * 3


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
