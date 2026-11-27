"""External adapters work without benchmark setup and own their native resources."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from unicraft.types import AdapterSetup, CameraSpec, RobotSpec
from unicraft.client import request
from unicraft.runner import prepare_session, start_server
from unicraft.server import assemble_connection, create_episode
from unicraft.settings import RuntimeSettings
from unicraft.utils import Tracer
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
    from unicraft.client import device_spec
    episode = create_episode(RuntimeSettings(external_file, {'no_evaluator': True}), Tracer())
    try:
        spec = device_spec(episode.devices[device_name])
        assert spec['kind'] == kind and 'module' not in spec
        assert {item['class'] for item in spec['capabilities']} == capabilities
        assert all(item['module'].startswith('unicraft.') for item in spec['capabilities'] + spec['interfaces'])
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
import unicraft.runner
import unicraft.server
'''
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
