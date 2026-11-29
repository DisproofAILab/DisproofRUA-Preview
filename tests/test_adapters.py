"""External adapters work without benchmark setup and own their native resources."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from disproof_rua.types import AdapterSetup, CameraSpec, Pose, Result, RobotSpec
from disproof_rua.client import decode, encode, request
from disproof_rua.robot import Motion, Robot
from disproof_rua.robot.actions import CartesianMotion
from disproof_rua.runner import prepare_session, start_server
from disproof_rua.server import assemble_connection, create_episode, describe_device
from disproof_rua.settings import RuntimeSettings
from disproof_rua.utils import Tracer
from devices import DeviceCamera, DeviceRobot


@pytest.fixture
def external_file(tmp_path):
    source = Path(__file__).with_name('devices.py').read_text()
    source += '''
from pathlib import Path
original_open = open_adapter

@contextmanager
def open_adapter(config):
    try:
        with original_open(config) as setup:
            if config.get('bad_actions'):
                setup = replace(setup, robot=RobotSpec(DeviceRobot, object()))
            if config.get('bad_measurement'):
                def unavailable(**kwargs):
                    raise RuntimeError('initial sensor unavailable')
                setup.robot.actions.read_tcp = unavailable
            yield setup
    finally:
        if config.get('marker'):
            Path(config['marker']).write_text('closed')
        if config.get('close_error'):
            raise RuntimeError('native resource close failed')
'''
    path = tmp_path / 'my_device.py'
    path.write_text(source)
    return path


def test_device_only_adapter_executes_without_case_or_evaluator(external_file, tmp_path):
    marker = tmp_path / 'closed'
    episode = create_episode(RuntimeSettings(external_file, {'no_evaluator': True, 'marker': str(marker)}), Tracer())
    assert episode.connection.cameras['scene'].frame is None
    state = episode.state()
    assert state['native_success'] is None and not state['has_evaluator']
    reply = episode.action('robot', 'set_gripper', kwargs={'opening': .4, 'effector': 'arm'})
    assert reply['value'].success and episode.connection.robot.state.effectors['arm'].gripper.opening == .4
    assert episode.stop_reason() is None
    result = episode.close('model_done')
    assert result.model_declared_done and result.native_success is result.sim_steps is None
    assert result.actions == 1 and marker.read_text() == 'closed'


@pytest.mark.parametrize('device_name,kind,capabilities', [
    ('robot', 'robot', {'Motion', 'GripperMotion', 'Grasping', 'Placing'}),
    ('scene', 'camera', {'Observation', 'RegionMeasurement'}),
])
def test_private_hardware_class_is_not_required_in_the_client(external_file, device_name, kind, capabilities):
    from disproof_rua.client import device_spec
    episode = create_episode(RuntimeSettings(external_file, {'no_evaluator': True}), Tracer())
    try:
        spec = device_spec(episode.devices[device_name])
        assert spec['kind'] == kind and 'module' not in spec
        assert {item['class'] for item in spec['capabilities']} == capabilities
        assert all(item['module'].startswith('disproof_rua.') for item in spec['capabilities'] + spec['interfaces'])
        assert 'DeviceRobot' not in episode.state()['robot']['state']
    finally:
        episode.close()


@pytest.mark.parametrize('hardware,skill', [('DeviceRobot', 'pick'), ('DeviceCamera', 'observe')])
def test_private_hardware_cannot_replace_a_shared_skill(external_file, tmp_path, hardware, skill):
    with external_file.open('a') as stream:
        stream.write(f'\n{hardware}.{skill} = lambda self, *args, **kwargs: None\n')
    marker = tmp_path / 'closed'
    with pytest.raises(TypeError, match=f'cannot override shared skill {skill}'):
        create_episode(RuntimeSettings(external_file, {'marker': str(marker)}), Tracer())
    assert marker.read_text() == 'closed'


@pytest.mark.parametrize('failure,message', [('bad_actions', 'requires'), ('bad_measurement', 'sensor unavailable')])
def test_public_device_assembly_failure_closes_external_resources(external_file, tmp_path, failure, message):
    marker = tmp_path / 'closed'
    config = {failure: True, 'marker': str(marker)}
    with pytest.raises((TypeError, RuntimeError), match=message):
        create_episode(RuntimeSettings(external_file, config), Tracer())
    assert marker.read_text() == 'closed'


def test_assembly_validates_cameras_before_reading_robot_hardware(adapter, monkeypatch):
    def unexpected_read(**kwargs):
        raise AssertionError('Hardware must not be read before all devices are validated')

    monkeypatch.setattr(adapter, 'read_tcp', unexpected_read)
    setup = AdapterSetup(RobotSpec(DeviceRobot, adapter, {'effectors': {'arm': .08}}),
                         {'scene': CameraSpec(DeviceCamera, object())})
    with pytest.raises(TypeError, match='scene requires CameraCapture'):
        assemble_connection(setup)


def test_external_cleanup_failure_is_in_final_event(external_file):
    trace = Tracer()
    episode = create_episode(RuntimeSettings(external_file, {'no_evaluator': True, 'close_error': True}), trace)
    result = episode.close()
    assert result.status == 'error' and 'native resource close failed' in result.error
    assert json.loads(trace.records[-1])['payload']['error'] == result.error
    assert episode.close() is result


def test_failed_final_step_measurement_still_closes_resources(external_file, tmp_path):
    marker = tmp_path / 'closed'
    episode = create_episode(RuntimeSettings(external_file, {'marker': str(marker)}), Tracer())
    # Initial sampling worked, but the native counter becomes unavailable at shutdown.
    del episode.evaluator.actions.sequence
    result = episode.close()
    assert result.status == 'error' and result.sim_steps is None
    assert marker.read_text() == 'closed'


def test_external_adapter_snapshot_survives_original_file_edits(external_file, tmp_path, settings):
    before = external_file.read_bytes()
    settings = replace(settings, adapter_path=external_file, adapter_config={'no_evaluator': True})
    session = prepare_session({'instruction': 'Use the test device'}, tmp_path / 'run', settings)
    try:
        external_file.write_text('raise RuntimeError("changed after freeze")\n')
        assert session.adapter_sha256 == hashlib.sha256(before).hexdigest()
        with start_server(session):
            state = request(session.socket, 'state')
            assert state['robot']['state']['effectors']['arm']['gripper']['opening'] == 1.
            assert state['has_evaluator'] is False
    finally:
        session.close()


def test_importing_sdk_never_imports_native_simulators():
    code = '''import builtins
original = builtins.__import__
def checked(name, *args, **kwargs):
    if name.split('.')[0] in {'libero', 'robosuite', 'torch', 'tools'}:
        raise RuntimeError('Native SDK import: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = checked
import disproof_rua.runner
import disproof_rua.server
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr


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
