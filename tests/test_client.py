"""Native interpreter processes communicate with a persistent device service."""
from contextlib import contextmanager
from dataclasses import FrozenInstanceError, replace
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import pytest

from disproof_rua import connect
from disproof_rua.client import decode, encode, request
from disproof_rua.runner import prepare_session, start_server
from disproof_rua.settings import Settings
from disproof_rua.utils import Tracer, public_value
from disproof_rua.types import GripperState, Object, Pose, Region, Result, TaskResult
from conftest import python_program


@contextmanager
def service(tmp_path, case):
    settings = Settings(codex_path=Path('/unused'), adapter_path=Path(__file__).with_name('devices.py'),
                        model='test', base_url='http://unused', api_key='unused', save_trace=True)
    session = prepare_session(case, tmp_path / 'session', settings)
    try:
        with start_server(session) as socket:
            yield socket, session.output, session.trace
    finally:
        session.close()


def test_connect_requires_an_active_case(monkeypatch):
    monkeypatch.delenv('DISPROOF_RUA_SOCKET', raising=False)
    with pytest.raises(RuntimeError, match='DISPROOF_RUA_SOCKET'):
        connect()


def test_wire_round_trip_keeps_measurements_images_and_tuple_types(adapter):
    depth = np.array([[np.nan, np.inf], [.2, .3]], dtype=np.float32)
    frame = replace(adapter.frame, depth=None)
    obj = Object(id='scene_obj_001', measurement=Region(3, Pose((.1, .2, .3), (0, 0, 0, 1)), (.03, .04, .05)))
    payload = (frame, obj, Result('failure', 'Partial motion', adapter.state), depth)
    rebuilt = decode(json.loads(json.dumps(encode(payload), allow_nan=False)))
    assert isinstance(rebuilt, tuple) and rebuilt[1].measurement == obj.measurement
    assert isinstance(rebuilt[1].pose.position, tuple)
    assert np.array_equal(rebuilt[0].rgb, frame.rgb)
    assert rebuilt[2].value == adapter.state
    assert rebuilt[3].dtype == depth.dtype and np.array_equal(rebuilt[3], depth, equal_nan=True)


@pytest.mark.parametrize('form', ['file', 'command', 'stdin'])
def test_native_python_forms_import_print_and_save(tmp_path, case, form):
    with service(tmp_path, case) as (socket, output, trace):
        source = '''from disproof_rua import connect
from disproof_rua.types import Pose
from disproof_rua import Connection
import os, sys
connection = connect()
assert isinstance(connection, Connection) and isinstance(connection.robot.pose, Pose)
assert __name__ == '__main__'
result = connection.robot.set_gripper(.4)
print(result.status)
assert connection.robot.state.effectors['arm'].gripper.opening == .4
os.chdir('programs')
result = connection.cameras['scene'].observe(save_path='pictures')
print(result.value['raw'])
print('native stderr', file=sys.stderr)
'''
        args, stdin = ['-c', source], None
        if form == 'file':
            (output / 'programs/look.py').write_text(source)
            args = ['programs/look.py']
        elif form == 'stdin':
            args, stdin = ['-'], source
        completed = subprocess.run([sys.executable, *args], input=stdin, cwd=output,
            env={**os.environ, 'DISPROOF_RUA_SOCKET': str(socket), 'PYTHONPATH': str(output / 'lib'),
                 'PYTHONDONTWRITEBYTECODE': '1'}, capture_output=True, text=True, timeout=20)
        assert completed.returncode == 0, completed.stderr
        assert completed.stdout == 'success\npictures/raw.jpg\n'
        assert completed.stderr == 'native stderr\n'
        assert (output / 'programs/pictures/raw.jpg').is_file()
        assert not (output / 'pictures').exists()
        assert not (output / 'trace.jsonl').exists() and not (output / 'history').exists()
        assert request(socket, 'state')['robot']['state']['effectors']['arm']['gripper']['opening'] == .4
        # There is no remaining code-execution endpoint.
        reply = request(socket, 'exec', source='raise RuntimeError("must not run")')
        assert 'Unknown device request' in reply['error']['message']


def test_camera_snapshots_and_ids_survive_independent_python_processes(tmp_path, case):
    with service(tmp_path, case) as (socket, output, trace):
        first = python_program(socket, output, '''from disproof_rua import connect
from disproof_rua.camera import library as camera_library
import json, os
connection = connect()
assert connection.cameras['scene'].frame is None
# The perception function runs here, in the user's interpreter.
original = camera_library.detect_objects
def detect(frame):
    print('local perception')
    return original(frame)
camera_library.detect_objects = detect
result = connection.cameras['scene'].observe(save_path='first')
assert result.success
print(json.dumps({'id': result.value['objects'][0].id, 'pid': os.getpid()}))
''')
        assert first.returncode == 0, first.stderr
        assert first.stdout.startswith('local perception\n')
        identity = json.loads(first.stdout.splitlines()[-1])
        saved = (output / 'first/observation.json').read_bytes()
        second = python_program(socket, output, f'''from disproof_rua import connect
import os
connection = connect()
assert os.getpid() != {identity['pid']}
camera = connection.cameras['scene']
assert camera.get({identity['id']!r}).located and camera.frame.sequence == 0
assert connection.cameras['wrist'].frame is None
connection.robot.set_gripper(.5)
assert camera.frame.sequence == 0
raise ValueError('ordinary Python traceback after movement')
''')
        assert second.returncode == 1 and 'ordinary Python traceback' in second.stderr
        third = python_program(socket, output, f'''from disproof_rua import connect
connection = connect()
assert connection.robot.state.effectors['arm'].gripper.opening == .5
camera = connection.cameras['scene']
assert camera.get({identity['id']!r}).located
result = camera.observe(save_path='second')
assert result.success and result.value['objects'][0].id != {identity['id']!r}
assert camera.frame.sequence == 1
assert connection.cameras['wrist'].frame is None
''')
        assert third.returncode == 0, third.stderr
        assert (output / 'first/observation.json').read_bytes() == saved
        state = request(socket, 'state')
        assert state['actions'] == 1
    captures = [json.loads(line)['payload'] for line in trace.records if json.loads(line)['kind'] == 'action'
                and json.loads(line)['payload']['name'] == 'capture']
    assert [record['arguments']['camera'] for record in captures] == ['scene', 'scene']


def test_print_is_visible_before_program_finishes(tmp_path, case):
    with service(tmp_path, case) as (socket, output, trace):
        source = 'from disproof_rua import connect; connection=connect(); print("ready", flush=True); input(); print("done")'
        process = subprocess.Popen([sys.executable, '-u', '-c', source], cwd=output,
            env={**os.environ, 'DISPROOF_RUA_SOCKET': str(socket), 'PYTHONPATH': str(output / 'lib')},
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            import select
            assert select.select([process.stdout], [], [], 10)[0]
            assert process.stdout.readline() == 'ready\n' and process.poll() is None
            out, err = process.communicate('\n', timeout=5)
            assert process.returncode == 0 and out == 'done\n' and not err
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


def test_disconnected_client_does_not_skip_action_cleanup(tmp_path, case):
    with service(tmp_path, {**case, 'variant': 'slow-gripper'}) as (socket, output, trace):
        source = '''import json, os, socket
connection = socket.socket(socket.AF_UNIX)
connection.connect(os.environ['DISPROOF_RUA_SOCKET'])
connection.sendall(json.dumps({'command':'action', 'device':'robot', 'name':'set_gripper',
                              'args':[.35], 'kwargs':{'effector':'arm'}}).encode() + b'\\n')
os._exit(0)
'''
        completed = python_program(socket, output, source)
        assert completed.returncode == 0
        state = request(socket, 'state')  # Serialized behind the submitted device call.
        assert state['robot']['status'] == 'observed'
        assert state['robot']['state']['effectors']['arm']['gripper']['opening'] == .35
        assert state['actions'] == 1
    events = [json.loads(line)['payload'] for line in trace.records if json.loads(line)['kind'] == 'action']
    assert events[0]['robot']['state']['effectors']['arm']['gripper']['opening'] == .35


def test_result_serializes_operation_evidence():
    result = Result('unknown', 'Inspect placement', {'opening': .3})
    assert not result.success
    assert public_value(result) == {'status': 'unknown', 'success': False,
                                   'message': 'Inspect placement', 'value': {'opening': .3}}
    with pytest.raises(ValueError):
        Result('accepted')  # type: ignore[arg-type]


@pytest.mark.parametrize('holding', [None, False, True])
def test_gripper_feedback_only_shows_measured_holding(holding):
    state = GripperState(.3, .024, holding)
    result = Result('success', value=state)
    expected = {'opening': .3, 'width_m': .024}
    if holding is not None:
        expected['holding'] = holding

    assert public_value(result)['value'] == expected
    assert ('holding=' in repr(result)) == (holding is not None)
    assert decode(encode(result)).value.holding is holding


def test_device_measurements_and_images_stay_immutable(adapter):
    state = adapter.read_gripper(effector='arm')
    with pytest.raises(FrozenInstanceError):
        setattr(state, 'opening', .5)
    with pytest.raises(ValueError):
        adapter.frame.rgb[0, 0] = 0
    with pytest.raises(ValueError):
        adapter.frame.rgb.setflags(write=True)
    coordinates = [0., 0., .4]
    pose = Pose(coordinates, [0., 0., 0., 1.])  # type: ignore[arg-type]
    coordinates[2] = 9.
    assert pose.position[2] == .4
    with pytest.raises(ValueError):
        GripperState(opening=2.)
    with pytest.raises(TypeError):
        TaskResult('yes')  # type: ignore[arg-type]
