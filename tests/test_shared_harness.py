"""Cross-branch regressions for infrastructure, without model or robot changes."""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
import urllib.request

import httpx
import pytest

from disproof_rua import runner
from disproof_rua.client import request
from disproof_rua.codex import execute, tomllib
from disproof_rua.codex.budget import BudgetGateway, relocate_tool_images
from disproof_rua.codex.recovery import recovery_delays, TRANSIENT_RETRY_DELAYS_S


@pytest.mark.parametrize('error', [
    {'codexErrorInfo': 'serverOverloaded'},
    {'codexErrorInfo': 'internalServerError', 'message': 'An internal error occurred.'},
    {'codexErrorInfo': {'responseTooManyFailedAttempts': {'httpStatusCode': 429}}},
    {'error': json.dumps({'error': {'httpStatusCode': 503}})},
    {'message': 'stream disconnected before completion'},
    {'message': 'stream closed before response.completed'},
    {'message': 'provider_transport_error: TLS EOF'},
    {'message': 'Unexpected status 500'},
    {'message': 'Last status: 429'},
])
def test_observed_transient_error_shapes_share_one_schedule(error):
    assert recovery_delays(error) == TRANSIENT_RETRY_DELAYS_S


@pytest.mark.parametrize('error', [
    None, {'message': 'unknown execution error'},
    {'codexErrorInfo': {'http': {'httpStatusCode': 401}}},
    {'message': 'authentication_error', 'codexErrorInfo': 'internalServerError'},
    {'error': {'code': 'insufficient_quota', 'httpStatusCode': 429}},
    {'message': 'Request budget reached: case=500/500', 'httpStatusCode': 429},
    {'httpStatusCode': 400, 'message': 'invalid request'},
])
def test_terminal_errors_are_not_retried(error):
    assert recovery_delays(error) == ()


def test_output_repair_still_has_its_own_two_attempt_limit():
    assert recovery_delays({'message': 'output_token_limit'}) == (0., 0.)
    assert recovery_delays({'message': json.dumps({'error': {'code': '1210'}})}) == (0., 0.)


@pytest.fixture
def catalog(monkeypatch):
    def output(command, **kwargs):
        if command[1:] == ['debug', 'models', '--bundled']:
            return json.dumps({'models': [{'slug': 'gpt-6.1-sol', 'base_instructions': 'fixture',
                                          'model_messages': {'instructions_template': 'fixture'}}]})
        return 'fixture-codex\n'
    monkeypatch.setattr(runner.subprocess, 'check_output', output)


@pytest.mark.parametrize('mode, expected_turns, expected_actions', [
    ('idle', 3, 0), ('recover', 2, 2), ('progress_resets_idle', 5, 2),
    ('budget_reads_only', 3, 0), ('budget_progress_resets_idle', 5, 2),
])
def test_completed_turns_without_progress_are_bounded_but_real_progress_can_resume(
        tmp_path, case, settings, monkeypatch, catalog, mode, expected_turns, expected_actions):
    binary = tmp_path / 'fixture-codex'
    binary.write_text(f'#!{sys.executable}\nMODE = {mode!r}\n' + '''
import json, os, sys
from pathlib import Path
import tomllib
root = Path.cwd()
config = tomllib.loads((Path(os.environ['CODEX_HOME']) / 'config.toml').read_text())
shell = config['shell_environment_policy']['set']
os.environ['DISPROOF_RUA_SOCKET'] = shell['DISPROOF_RUA_SOCKET']
sys.path.insert(0, shell['PYTHONPATH'])
from disproof_rua import connect
turns = 0
for line in sys.stdin:
    msg = json.loads(line)
    with (root / 'submitted.jsonl').open('a') as log: log.write(line)
    if 'id' not in msg: continue
    result = {}
    if msg['method'] == 'thread/start': result = {'thread': {'id': 'same-thread'}}
    if msg['method'] == 'turn/start':
        turns += 1
        result = {'turn': {'id': str(turns)}}
    print(json.dumps({'id': msg['id'], 'result': result}), flush=True)
    if msg['method'] != 'turn/start': continue
    if MODE.startswith('budget_'):
        assert connect().cameras['scene'].actions.capture(camera='scene').depth is not None
        print(json.dumps({'method': 'item/completed', 'params': {'item': {
            'type': 'commandExecution', 'exitCode': 0}}}), flush=True)
    if (MODE == 'recover' and turns == 2) or (MODE.endswith('progress_resets_idle') and turns in (2, 5)):
        connection = connect()
        connection.robot.set_gripper(.25)
        if MODE == 'recover': connection.robot.set_gripper(.5)
        print(json.dumps({'method': 'item/completed', 'params': {'item': {
            'type': 'commandExecution', 'exitCode': 0}}}), flush=True)
    print(json.dumps({'method': 'turn/completed',
                     'params': {'turn': {'status': 'completed'}}}), flush=True)
''')
    binary.chmod(0o700)
    output = tmp_path / 'session'
    if mode.startswith('budget_'):
        settings = replace(settings, adapter_config={**settings.adapter_config, 'step_limit': 50})
    result = runner.run(case, output, settings=replace(settings, codex_path=binary, max_actions=2))
    submitted = [json.loads(line) for line in (output / 'submitted.jsonl').read_text().splitlines()]
    assert sum(row.get('method') == 'turn/start' for row in submitted) == expected_turns
    assert result.error is None and result.episode.actions == expected_actions
    assert result.native_success is False
    trace = [json.loads(line) for line in (output / 'trace.jsonl').read_text().splitlines()]
    idle = [row['payload'] for row in trace if row['kind'] == 'idle_completion_limit']
    assert bool(idle) == (mode in {'idle', 'budget_reads_only'})
    if mode == 'budget_reads_only':
        assert idle == [{'consecutive_completed_turns_without_progress': 3, 'native_tool_calls': 3,
                         'budget': {'used': 10, 'limit': 50, 'remaining': 40}}]


@pytest.mark.parametrize('mode', ['recover', 'persistent', 'interrupted', 'cancel_wait', 'deadline', 'terminal_wait'])
def test_retry_preserves_physical_state_and_obeys_stop_conditions(tmp_path, case, settings, monkeypatch, catalog, mode):
    binary = tmp_path / 'fixture-codex'
    binary.write_text(f'#!{sys.executable}\nMODE = {mode!r}\n' + '''
import json, os, sys
from pathlib import Path
import tomllib
root = Path.cwd()
config = tomllib.loads((Path(os.environ['CODEX_HOME']) / 'config.toml').read_text())
shell = config['shell_environment_policy']['set']
os.environ['DISPROOF_RUA_SOCKET'] = shell['DISPROOF_RUA_SOCKET']
sys.path.insert(0, shell['PYTHONPATH'])
from disproof_rua import connect
turns = 0
for line in sys.stdin:
    msg = json.loads(line)
    with (root / 'submitted.jsonl').open('a') as log: log.write(line)
    if 'id' not in msg: continue
    result = {}
    if msg['method'] == 'thread/start': result = {'thread': {'id': 'same-thread'}}
    if msg['method'] == 'turn/start':
        turns += 1
        result = {'turn': {'id': str(turns)}}
    print(json.dumps({'id': msg['id'], 'result': result}), flush=True)
    if msg['method'] != 'turn/start': continue
    connection = connect()
    if turns == 1:
        connection.robot.set_gripper(.25)
        print(json.dumps({'method': 'item/completed', 'params': {'item': {
            'type': 'commandExecution', 'exitCode': 0}}}), flush=True)
    if turns > 1 and MODE == 'recover':
        assert connection.robot.state.effectors['arm'].gripper.opening == .25
        connection.robot.set_gripper(.5)
        print(json.dumps({'method': 'item/completed', 'params': {'item': {
            'type': 'commandExecution', 'exitCode': 0}}}), flush=True)
    else:
        error = {'codexErrorInfo': 'internalServerError', 'message': 'fixture transient error'}
        turn = {'status': 'interrupted' if MODE == 'interrupted' else 'failed', 'error': error}
        print(json.dumps({'method': 'turn/completed', 'params': {'turn': turn}}), flush=True)
''')
    binary.chmod(0o700)
    delays = []
    original_agent = execute.run_agent

    def agent(session):
        def wait(seconds):
            delays.append(seconds)
            if mode == 'cancel_wait':
                raise KeyboardInterrupt()
            if mode == 'deadline':
                session.started -= session.settings.case_timeout_s
            if mode == 'terminal_wait':
                request(session.socket, 'action', device='robot', name='set_gripper',
                        kwargs={'opening': .5, 'effector': 'arm'})
        monkeypatch.setattr(execute, 'time', SimpleNamespace(monotonic=time.monotonic, sleep=wait))
        return original_agent(session)

    monkeypatch.setattr(execute, 'run_agent', agent)
    output = tmp_path / 'session'
    result = runner.run(case, output, settings=replace(settings, codex_path=binary, max_actions=2))
    submitted = [json.loads(line) for line in (output / 'submitted.jsonl').read_text().splitlines()]
    turns = [row for row in submitted if row.get('method') == 'turn/start']
    assert {row['params']['threadId'] for row in turns} == {'same-thread'}
    if mode == 'recover':
        assert len(turns) == 2 and delays == [5.]
        assert result.error is None and result.episode.status == 'action_limit'
        assert result.episode.actions == 2 and result.episode.sim_steps == 2
    elif mode == 'persistent':
        assert len(turns) == 7 and tuple(delays) == TRANSIENT_RETRY_DELAYS_S
        assert result.codex_status == 'failed' and result.episode.actions == 1
    else:
        assert len(turns) == 1
        if mode == 'interrupted':
            assert result.codex_status == 'interrupted' and delays == []
        elif mode == 'cancel_wait':
            assert result.codex_status == 'interrupted'
        elif mode == 'deadline':
            assert result.codex_status == 'case_timeout'
        else:
            assert result.episode.status == 'action_limit' and result.episode.actions == 2
    trace = [json.loads(line) for line in (output / 'trace.jsonl').read_text().splitlines()]
    recoveries = [row for row in trace if row['kind'] == 'model_recovery']
    assert len(recoveries) == len(delays)
    assert all(row['payload']['error']['codexErrorInfo'] == 'internalServerError' for row in recoveries)


@pytest.mark.parametrize('enabled', [False, True])
def test_image_transport_preserves_images_call_associations_and_attempt_count(settings, monkeypatch, enabled):
    image1 = {'type': 'input_image', 'image_url': 'data:image/png;base64,first'}
    image2 = {'type': 'input_image', 'image_url': 'data:image/png;base64,second'}
    inputs = [{'type': 'function_call_output', 'call_id': 'one', 'output': [
        {'type': 'input_text', 'text': 'measured text'}, image1]},
        {'type': 'custom_tool_call_output', 'call_id': 'two', 'output': [image2]},
        {'role': 'assistant', 'content': 'next'}]
    original = deepcopy(inputs)
    forwarded = []

    @contextmanager
    def upstream(*args, **kwargs):
        forwarded.append(deepcopy(kwargs['json']))
        yield SimpleNamespace(status_code=200, headers={'content-type': 'text/event-stream'},
                              iter_lines=lambda: iter(['data: {"type":"response.completed"}', '']))

    monkeypatch.setattr(httpx.Client, 'stream', upstream)
    with BudgetGateway(replace(settings, tool_images_as_user_messages=enabled)) as gateway:
        payload = {'model': 'unchanged-model', 'input': inputs, 'stream': True}
        req = urllib.request.Request(gateway.url + '/responses', data=json.dumps(payload).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=5) as response:
            response.read()
        assert gateway.requests == 1
    assert inputs == original and forwarded[0]['model'] == 'unchanged-model'
    actual = forwarded[0]['input']
    if enabled:
        assert actual == relocate_tool_images(inputs)
        assert [row['call_id'] for row in actual[:2]] == ['one', 'two']
        assert actual[2]['content'][1] == image1 and actual[3]['content'][1] == image2
        assert 'one' in actual[2]['content'][0]['text'] and 'two' in actual[3]['content'][0]['text']
        assert actual[-1] == inputs[-1]
    else:
        assert actual == inputs


def test_session_reopens_its_own_package_under_private_artifact_roots(tmp_path, case, settings, catalog):
    artifact_root = tmp_path / 'runs'
    output = artifact_root / 'campaign' / 'batch' / 'label' / 'sessions' / 'one'
    session = runner.prepare_session(case, output, replace(settings, private_paths=(artifact_root,)))
    try:
        runner.configure_codex(session)
        config = tomllib.loads((session.home / 'config.toml').read_text())
        rules = config['permissions'][config['default_permissions']]['filesystem']
        assert rules[str(output.parent)] == rules[str(artifact_root)] == 'deny'
        assert rules[':workspace_roots'] == {'.': 'write', 'lib': 'read', 'examples': 'read'}
    finally:
        session.close()


@pytest.mark.skipif(sys.platform != 'darwin' or not os.environ.get('DISPROOF_RUA_TEST_CODEX'),
                    reason='Set DISPROOF_RUA_TEST_CODEX to run the actual macOS sandbox without model calls')
def test_actual_sandbox_blocks_other_campaigns_and_worktrees_but_preserves_sdk_rpc(
        tmp_path, case, settings):
    first, second = tmp_path / 'first worktree', tmp_path / 'second worktree'
    root = first / 'runs/current'
    output = root / 'batch_01/base/sessions/own'
    forbidden = [output.parent / 'sibling/result.json',
                 root / 'batch_01/other_label/sessions/other/program.py',
                 root / 'batch_02/base/sessions/other/observation.json',
                 first / 'runs/other_campaign/manifest.json',
                 second / 'runs/campaign/result.json',
                 second / '.disproof_rua/review.json']
    for file in forbidden:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text('harmless fixture')
    roots = (root, first / 'runs', first / '.disproof_rua', second / 'runs', second / '.disproof_rua')
    configured = replace(settings, codex_path=Path(os.environ['DISPROOF_RUA_TEST_CODEX']),
                         private_paths=roots, case_timeout_s=60)
    session = runner.prepare_session(case, output, configured)
    try:
        runner.configure_codex(session)
        late = output.parent / 'late/observation.json'
        late.parent.mkdir()
        late.write_text('created after permissions')
        forbidden.extend([late, Path('../sibling/result.json'), session.home / 'config.toml'])
        (output / 'linked_other_session').symlink_to(second / 'runs/campaign/result.json')
        forbidden.append(Path('linked_other_session'))
        program = output / 'programs/verify.py'
        program.write_text('''import json, sys
from pathlib import Path
import numpy as np
import disproof_rua
from disproof_rua import connect
assert Path(disproof_rua.__file__).resolve().is_relative_to(Path.cwd() / 'lib')
for name in json.loads(sys.argv[1]):
    try:
        Path(name).read_text()
    except PermissionError:
        pass
    else:
        raise AssertionError('Unexpected readable path: ' + name)
try:
    Path('lib/write_attempt').write_text('must fail')
except PermissionError:
    pass
else:
    raise AssertionError('Public package is writable')
Path('programs/own.txt').write_text('own session works')
Path('.tmp/own.txt').write_text('temporary output works')
assert np.allclose([1, 2], [1., 2.])
connection = connect()
assert connection.robot.set_gripper(.5).success
print('all access checks and public SDK RPC passed')
''')
        config = tomllib.loads((session.home / 'config.toml').read_text())
        with runner.start_server(session):
            command = [str(configured.codex_path), 'sandbox', '-P', config['default_permissions'],
                       '-C', str(output), '--', sys.executable, str(program),
                       json.dumps([str(p) for p in forbidden])]
            environment = dict(os.environ, CODEX_HOME=str(session.home),
                               **config['shell_environment_policy']['set'])
            result = subprocess.run(command, cwd=output, env=environment,
                                    capture_output=True, text=True, timeout=30)
            assert result.returncode == 0, result.stdout + result.stderr
            assert 'all access checks' in result.stdout
            assert request(session.socket, 'state')['actions'] == 1
    finally:
        session.close()
