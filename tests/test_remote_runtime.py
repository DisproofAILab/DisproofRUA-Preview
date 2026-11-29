"""External deployment preserves frozen workers, logs and core execution semantics."""
from contextlib import contextmanager
from dataclasses import replace
from importlib.resources import files
import hashlib
import io
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
from types import SimpleNamespace

import pytest

from tools import remote_runtime as remote
from disproof_rua import runner
from disproof_rua.client import decode, request
from disproof_rua.codex.execute import AgentResult
from disproof_rua.settings import RuntimeSettings
from disproof_rua.utils import Tracer, public_value, write_json


def prepare_worker(home, source, adapter, runtime):
    package = home / 'package' / 'disproof_rua'
    shutil.copytree(source, package, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    frozen_adapter = home / 'external_adapter.py'
    if adapter.resolve() != frozen_adapter.resolve():
        shutil.copyfile(adapter, frozen_adapter)
    launcher = home / 'remote_runtime.py'
    shutil.copyfile(Path(remote.__file__), launcher)
    write_json(home / 'provenance.json', {
        'source_sha256': remote.source_digest(package),
        'adapter_sha256': hashlib.sha256(frozen_adapter.read_bytes()).hexdigest(),
        'launcher_sha256': hashlib.sha256(launcher.read_bytes()).hexdigest()})
    write_json(home / 'server.json', replace(runtime, adapter_path=frozen_adapter))
    environment = {**os.environ, 'PYTHONPATH': str(package.parent), 'PYTHONDONTWRITEBYTECODE': '1'}
    return launcher, environment


def test_remote_settings_are_owned_by_the_external_tool(tmp_path, settings):
    configuration = public_value(settings)
    configuration['remote_device'] = {
        'host': 'device-test', 'ssh_config': str(tmp_path / 'ssh.conf'),
        'python': '/usr/bin/python3', 'directory': '/srv/disproof_rua', 'environment': {'CUDA_VISIBLE_DEVICES': '0'}}
    path = tmp_path / 'settings.json'
    write_json(path, configuration)
    core, deployment = remote.load_remote_settings(path)
    assert core == settings and not hasattr(core, 'remote_device')
    assert deployment.host == 'device-test' and deployment.ssh_config == tmp_path / 'ssh.conf'
    configuration.pop('remote_device')
    write_json(path, configuration)
    with pytest.raises(ValueError, match='requires remote_device'):
        remote.load_remote_settings(path)


def test_source_digest_ignores_bytecode_but_tracks_code_and_policy(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    (source / 'module.py').write_text('value = 1\n')
    policy = source / 'AGENTS.md'
    policy.write_text('original policy\n')
    before = remote.source_digest(source)
    cache = source / '__pycache__'
    cache.mkdir()
    (cache / 'module.cpython-311.pyc').write_bytes(b'generated cache')
    (source / 'legacy.pyc').write_bytes(b'generated legacy cache')
    assert remote.source_digest(source) == before
    policy.write_text('changed policy\n')
    assert remote.source_digest(source) != before
    policy.write_text('original policy\n')
    (source / 'module.py').write_text('value = 2\n')
    assert remote.source_digest(source) != before


@pytest.mark.parametrize('collect_failure', [False, True])
def test_ssh_bundle_freezes_the_standalone_launcher_and_collects_before_cleanup(tmp_path, monkeypatch, collect_failure):
    source = tmp_path / 'package' / 'disproof_rua'
    source.mkdir(parents=True)
    (source / '__init__.py').write_text('')
    (source / '__pycache__').mkdir()
    (source / '__pycache__/cache.pyc').write_bytes(b'generated cache')
    (source / 'legacy.pyc').write_bytes(b'generated legacy cache')
    frozen_package = source.parent / 'adapter'
    adapter = tmp_path / 'external_adapter.py'
    adapter.write_text('from adapter.common.helper import open_adapter\n')
    for name, data in [('__init__.py', ''), ('sample_benchmark/__init__.py', ''),
                       ('sample_benchmark/binding.py', adapter.read_text()), ('common/__init__.py', ''),
                       ('common/helper.py', 'def open_adapter(config): pass\n')]:
        file = frozen_package / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(data)
    work = tmp_path / 'disproof-rua-test'
    work.mkdir()
    socket = work / 'device.sock'
    configuration = remote.RemoteDevice('device-test', tmp_path / 'ssh.conf', '/usr/bin/python3', '/srv/test space')
    calls, commands = [], []

    def ssh(command, *, timeout_s, data=None, attempt_timeout_s=None):
        calls.append((command, data))
        failed = collect_failure and len(calls) == 3
        return subprocess.CompletedProcess(command, 1 if failed else 0,
                                           stdout=b'{"path":"/remote/evidence.tar.gz","bytes":123,"sha256":"fixture"}' if len(calls) == 3 else b'',
                                           stderr=b'journal unavailable' if failed else b'')

    def download(ssh, host, receipt, destination):
        assert receipt['path'] == '/remote/evidence.tar.gz'
        with tarfile.open(destination, 'w:gz') as archive:
            for name, data in [('remote-events.jsonl', b'{"kind":"episode"}\n'), ('remote-runtime.log', b'')]:
                member = tarfile.TarInfo(name)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))

    process = SimpleNamespace(poll=lambda: 0, stdout=io.StringIO(), stderr=io.StringIO())

    def popen(command, **kwargs):
        commands.append(command)
        return process

    monkeypatch.setattr(remote, '_run_ssh', ssh)
    monkeypatch.setattr(remote, 'download_archive', download)
    monkeypatch.setattr(remote.subprocess, 'Popen', popen)

    def execute():
        with remote.device_process(configuration, source, adapter, RuntimeSettings(adapter, {}, save_trace=True), socket, 30) as worker:
            assert worker is process

    if collect_failure:
        with pytest.raises(RuntimeError, match='files retained.*journal unavailable'):
            execute()
    else:
        execute()
        assert (work / 'remote-events.jsonl').read_bytes() == b'{"kind":"episode"}\n'
    assert len(calls) == (3 if collect_failure else 4)
    with tarfile.open(fileobj=io.BytesIO(calls[0][1]), mode='r:gz') as archive:
        assert not any('__pycache__' in name or name.endswith('.pyc') for name in archive.getnames())
        launcher = archive.extractfile('remote_runtime.py').read()
        provenance = json.load(archive.extractfile('provenance.json'))
        server = json.load(archive.extractfile('server.json'))
        assert archive.extractfile('package/adapter/sample_benchmark/binding.py').read() == adapter.read_bytes()
        assert archive.extractfile('package/adapter/common/helper.py').read() == (
            frozen_package / 'common/helper.py').read_bytes()
    assert provenance['launcher_sha256'] == hashlib.sha256(launcher).hexdigest()
    assert provenance['private_packages_sha256'] == {'adapter': remote.source_digest(frozen_package)}
    assert launcher == Path(remote.__file__).read_bytes()
    assert 'api_key' not in server and server['adapter_path'].endswith('/external_adapter.py')
    assert 'disproof_rua.remote_runtime' not in commands[0][-1]
    assert 'relay' in commands[0] and 'remote_runtime.py' in commands[0][1]
    assert ' start ' in calls[1][0][-1]
    assert ' archive ' in calls[2][0][-1]
    if not collect_failure:
        assert ' cleanup ' in calls[3][0][-1]


def test_remote_journal_recovers_missing_events_without_duplicates(tmp_path):
    trace = Tracer()
    first = {'source': 'runtime', 'kind': 'action', 'time': 1., 'payload': {}}
    second = {**first, 'kind': 'episode', 'time': 2.}
    trace.record({**first, 'clock_domain': 'device-test'})
    journal = tmp_path / 'events.jsonl'
    journal.write_text(json.dumps(first) + '\n' + json.dumps(second) + '\n{"unfinished"')
    session = SimpleNamespace(output=tmp_path, trace=trace)
    remote.recover_remote_events(session, journal, 'device-test')
    events = [json.loads(line) for line in trace.records]
    assert len([event for event in events if event['kind'] == 'action']) == 1
    assert len([event for event in events if event['kind'] == 'episode']) == 1
    assert any(event['kind'] == 'remote_trace_incomplete_tail' for event in events)
    assert (tmp_path / 'remote_trace.jsonl').read_bytes() == journal.read_bytes()


def test_core_accepts_a_device_launcher_and_keeps_clock_domains_separate(tmp_path, case, settings):
    session = runner.prepare_session(case, tmp_path / 'run', settings)

    @contextmanager
    def launch(session, runtime):
        with runner.local_device_process(session, runtime) as (process, events, log, _):
            yield process, events, log, 'other-clock'

    try:
        with runner.start_server(session, device_launcher=launch):
            assert request(session.socket, 'state')['has_evaluator']
        session.trace.write('harness', 'task_timing', {'started_s': 0., 'ended_s': 1.})
        events = [json.loads(line) for line in session.trace.records]
        assert any(event.get('clock_domain') == 'other-clock' for event in events)
        result = runner.collect_result(session)
        assert result.episode is not None and result.error is None
        assert result.robotics_time_s is result.agent_tools_time_s is result.model_robotics_overlap_s is None
    finally:
        if session.home.exists():
            session.close()


def test_remote_entry_runs_the_core_pipeline_and_recovers_its_worker_journal(tmp_path, case, settings, monkeypatch):
    binary = tmp_path / 'codex-version'
    binary.write_text(f'#!{sys.executable}\n' + '''import json, sys
if sys.argv[1:] == ['debug', 'models', '--bundled']:
    print(json.dumps({'models': [{'slug': 'gpt-6.1-sol', 'base_instructions': 'fixture',
                                 'model_messages': {'instructions_template': 'fixture'}}]}))
else:
    print('codex-fixture')
''')
    binary.chmod(0o700)
    configured = replace(settings, codex_path=binary)
    deployment = remote.RemoteDevice('device-test', tmp_path / 'ssh.conf', sys.executable, '/srv/disproof_rua')

    @contextmanager
    def local_worker(remote_config, source, adapter, runtime, socket, timeout_s):
        home = socket.parent
        launcher, environment = prepare_worker(home, source, adapter, runtime)
        assert configured.api_key not in (home / 'server.json').read_text()
        process = subprocess.Popen([sys.executable, str(launcher), 'serve', str(home), '--socket', str(socket)],
                                   cwd=home, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            yield process
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            if (home / 'events.jsonl').exists():
                shutil.copyfile(home / 'events.jsonl', home / 'remote-events.jsonl')

    def agent(session):
        assert deployment.ssh_config.resolve() in session.private_paths
        assert session.device_clock_domain == deployment.host
        with session.trace.span('harness', 'task_timing'):
            reply = request(session.socket, 'action', device='robot', name='set_gripper',
                            kwargs={'opening': .4, 'effector': 'arm'})
            assert reply['value'].success
        return AgentResult(codex_status='completed', native_tool_calls=1)

    monkeypatch.setattr(remote, 'device_process', local_worker)
    monkeypatch.setattr(runner.codex, 'run_agent', agent)
    output = tmp_path / 'run'
    result = remote.run(case, output, settings=configured, remote=deployment)
    assert result.error is None and result.codex_status == 'completed'
    assert result.episode.actions == 1 and result.native_success is False
    assert result.robotics_time_s is result.agent_tools_time_s is None
    assert (output / 'remote_trace.jsonl').is_file()
    trace = [json.loads(line) for line in (output / 'trace.jsonl').read_text().splitlines()]
    assert len([event for event in trace if event['source'] == 'runtime' and event['kind'] == 'episode']) == 1
    assert any(event['kind'] == 'remote_deployment' for event in trace)


@pytest.mark.parametrize('tampered', [False, True])
def test_frozen_remote_script_runs_without_a_tools_package(tampered):
    with tempfile.TemporaryDirectory(prefix='disproof-rua-worker-', dir='/tmp') as temporary:
        home = Path(temporary)
        adapter = Path(__file__).with_name('devices.py')
        launcher, environment = prepare_worker(home, Path(str(files('disproof_rua'))), adapter,
                                               RuntimeSettings(adapter, {'no_evaluator': True}, save_trace=True))
        if tampered:
            with launcher.open('a') as stream:
                stream.write('\n# modified after freeze\n')
        socket = home / 'device.sock'
        process = subprocess.Popen([sys.executable, str(launcher), 'serve', str(home), '--socket', str(socket)],
                                   cwd=home, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            if tampered:
                _, error = process.communicate(timeout=10)
                assert process.returncode != 0 and 'launcher differs from the frozen script' in error
                assert not socket.exists()
                return
            deadline = time.monotonic() + 10
            while not socket.exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(.02)
            assert socket.exists()
            assert request(socket, 'state')['has_evaluator'] is False
            request(socket, 'close')
            output, error = process.communicate(timeout=10)
            assert process.returncode == 0, error
            assert output == (home / 'events.jsonl').read_text()
            (home / 'worker.log').write_text(output + 'native diagnostic retained\n')
            collected = subprocess.run([sys.executable, str(launcher), 'collect', str(home), '--socket', str(socket)],
                                       cwd=home, env=environment, capture_output=True, text=True, timeout=10)
            assert collected.returncode == 0 and collected.stdout == output
            assert collected.stderr == 'native diagnostic retained\n'
            archived = subprocess.run([sys.executable, str(launcher), 'archive', str(home), '--socket', str(socket)],
                                      cwd=home, env=environment, capture_output=True, text=True, timeout=10)
            assert archived.returncode == 0, archived.stderr
            receipt = json.loads(archived.stdout)
            assert hashlib.sha256(Path(receipt['path']).read_bytes()).hexdigest() == receipt['sha256']
            with tarfile.open(receipt['path']) as archive:
                assert archive.extractfile('remote-events.jsonl').read().decode() == output
                assert archive.extractfile('remote-runtime.log').read() == b'native diagnostic retained\n'
            cleaned = subprocess.run([sys.executable, str(launcher), 'cleanup', str(home), '--socket', str(socket)],
                                     cwd=home.parent, env=environment, capture_output=True, text=True, timeout=10)
            assert cleaned.returncode == 0 and not home.exists()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


def test_trace_journal_survives_a_disconnected_event_stream():
    class Disconnected(io.StringIO):
        def write(self, value):
            raise BrokenPipeError('relay disconnected')

    journal = io.StringIO()
    trace = Tracer('secret', stream=Disconnected(), journal=journal)
    trace.write('runtime', 'first', {'token': 'secret'})
    trace.write('runtime', 'second', {})
    events = [json.loads(line) for line in journal.getvalue().splitlines()]
    assert [event['kind'] for event in events] == ['first', 'second']
    assert events[0]['payload']['token'] == '[REDACTED]' and trace.stream is None


@pytest.mark.parametrize('fault', [None, 'provenance', 'case'])
def test_compact_ssh_collection_checks_identity_without_downloading_an_archive(tmp_path, case, monkeypatch, fault):
    source = tmp_path / 'package/disproof_rua'
    source.mkdir(parents=True)
    (source / '__init__.py').write_text('')
    adapter = tmp_path / 'adapter.py'
    adapter.write_text('# fixture\n')
    home = tmp_path / 'disproof-rua-test'
    home.mkdir()
    endpoint = home / 'runtime.sock'
    deployment = remote.RemoteDevice('fixture', tmp_path / 'ssh.conf', '/usr/bin/python3', '/srv/test')
    calls, metadata = [], {}

    def ssh(command, *, timeout_s, data=None, attempt_timeout_s=None):
        calls.append(command)
        if data is not None:
            with tarfile.open(fileobj=io.BytesIO(data)) as archive:
                metadata.update(json.load(archive.extractfile('provenance.json')))
        summary = {'provenance': metadata if fault != 'provenance' else {},
                   'case': case if fault != 'case' else {}, 'metrics': {'episode': None}}
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(summary).encode(), stderr=b'')

    process = SimpleNamespace(poll=lambda: 0, stdout=io.StringIO(), stderr=io.StringIO())
    monkeypatch.setattr(remote, '_run_ssh', ssh)
    monkeypatch.setattr(remote.subprocess, 'Popen', lambda *args, **kwargs: process)
    monkeypatch.setattr(remote, 'download_archive', lambda *args: pytest.fail('Unexpected large archive transfer'))

    def collect():
        with remote.device_process(deployment, source, adapter,
                RuntimeSettings(adapter, {'case': case}), endpoint, None):
            pass

    if fault:
        with pytest.raises(ValueError, match='provenance|another case'):
            collect()
        assert len(calls) == 3  # Invalid data must remain remote for recovery.
    else:
        collect()
        assert len(calls) == 4 and 'summary' in calls[2][-1]
        summary = json.loads((home / 'remote-summary.json').read_text())
        assert summary['case'] == case and summary['provenance'] == metadata
        assert not (home / 'remote-evidence.tar.gz').exists()


def test_compact_metrics_do_not_keep_large_action_results_or_model_history():
    trace = Tracer('fixture-secret', compact=True)
    trace.write('runtime', 'action', {'device': 'robot', 'name': 'analyze_motion',
        'result': {'status': 'failure', 'point_cloud': [[1., 2., 3.]] * 10000},
        'error': {'message': 'fixture-secret'}})
    trace.write('app_server', 'event', {'text': 'model-history-marker' * 10000})
    trace.write('provider', 'usage', {'usage': {'input_tokens': 12, 'output_tokens': 4,
        'total_tokens': 16, 'input_tokens_details': {'cached_tokens': 8}}})
    trace.write('runtime', 'robotics_timing', {'started_s': 1., 'ended_s': 1.5})
    trace.write('runtime', 'episode', {'status': 'closed', 'native_success': False, 'sim_steps': 7})
    summary = trace.summary()
    assert summary['action_counts'] == {'robot.analyze_motion': 1}
    assert summary['action_statuses'] == {'failure': 1}
    assert summary['usage'] == {'input_tokens': 12, 'output_tokens': 4,
                               'total_tokens': 16, 'cached_input_tokens': 8}
    assert summary['robotics_time_s'] == .5
    assert summary['episode']['sim_steps'] == 7
    encoded = json.dumps(summary) + '\n'.join(trace.records)
    assert len(encoded) < 2000
    assert 'point_cloud' not in encoded and 'model-history-marker' not in encoded
    assert 'fixture-secret' not in encoded
    trace.write('provider', 'rejected_request', {'error': 'Request budget reached: case=200/200'})
    assert trace.request_limit_reached and trace.summary()['request_limit_reached']


def test_native_summary_is_small_and_complete_without_a_trace_archive(case):
    with tempfile.TemporaryDirectory(prefix='disproof-rua-compact-', dir='/tmp') as temporary:
        home = Path(temporary)
        adapter = Path(__file__).with_name('devices.py')
        launcher, environment = prepare_worker(home, Path(str(files('disproof_rua'))), adapter,
            RuntimeSettings(adapter, {'case': case, 'no_evaluator': True}, save_trace=False))
        endpoint = home / 'device.sock'
        process = subprocess.Popen([sys.executable, str(launcher), 'serve', str(home), '--socket', str(endpoint)],
            cwd=home, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            deadline = time.monotonic() + 10
            while not endpoint.exists() and process.poll() is None and time.monotonic() < deadline:
                time.sleep(.02)
            assert endpoint.exists()
            reply = request(endpoint, 'action', device='robot', name='set_gripper',
                            kwargs={'opening': .4, 'effector': 'arm'})
            assert reply['value'].success
            request(endpoint, 'close')
            _, error = process.communicate(timeout=10)
            assert process.returncode == 0, error
            collected = subprocess.run([sys.executable, str(launcher), 'summary', str(home),
                '--socket', str(endpoint)], env=environment, capture_output=True, text=True, timeout=10)
            assert collected.returncode == 0, collected.stderr
            summary = json.loads(collected.stdout)
            assert summary['case'] == case
            assert summary['provenance'] == json.loads((home / 'provenance.json').read_text())
            assert summary['metrics']['episode']['actions'] == 1
            assert summary['metrics']['action_counts']['robot.set_gripper'] == 1
            assert summary['error'] is None
            assert len(collected.stdout) < 5000
            assert not (home / 'events.jsonl').exists() and not (home / 'evidence.tar.gz').exists()
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()


def test_socket_probes_and_malformed_local_requests_do_not_end_the_remote_episode(tmp_path, monkeypatch):
    short_directory = tempfile.TemporaryDirectory(prefix='ucr-', dir='/tmp')
    endpoint = Path(short_directory.name) / 'relay.sock'
    write_json(tmp_path / 'relay.json', {'deadline_unix': None})
    monkeypatch.setattr(remote.SSHRelay, 'request', lambda self, payload: b'{"actions":0}\n')
    process = multiprocessing.get_context('fork').Process(target=remote.relay, args=(tmp_path, endpoint))
    process.start()
    try:
        deadline = time.monotonic() + 5
        while not endpoint.exists() and process.is_alive() and time.monotonic() < deadline:
            time.sleep(.01)
        assert endpoint.exists()
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
            probe.connect(str(endpoint))
        for malformed in (b'not-json\n', b'[]\n'):
            response = json.loads(remote._exchange(endpoint, malformed, 5))
            assert response['error']['type'] == 'argument'
        assert request(endpoint, 'state') == {'actions': 0}
        assert process.is_alive()
        request(endpoint, 'close')
        process.join(5)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join(5)
        short_directory.cleanup()


@pytest.mark.parametrize('measurement', [False, True])
def test_lost_reply_recovers_without_repeating_a_native_operation(tmp_path, case, settings, monkeypatch, measurement):
    session = runner.prepare_session(case, tmp_path / 'run', settings)
    trace = Tracer()
    exchanged = []
    original = remote._exchange

    def lose_completed_reply(path, payload, timeout_s):
        response = original(path, payload, timeout_s)
        exchanged.append(payload)
        if len(exchanged) <= 2:
            raise ConnectionResetError('link lost after the device committed its result')
        return response

    monkeypatch.setattr(remote, '_exchange', lose_completed_reply)
    monkeypatch.setattr(remote.SSHRelay, '_connect', lambda self, deadline: None)
    monkeypatch.setattr(remote, '_run_ssh', lambda *args, **kwargs: subprocess.CompletedProcess(
        args, 0, stdout=b'{"alive":true}', stderr=b''))
    try:
        with runner.start_server(session):
            connection = remote.SSHRelay({'ssh': [], 'host': 'fixture', 'status': 'fixture'},
                                         session.socket, time.monotonic() + 15, trace)
            if measurement:
                payload = {'command': 'action', 'device': 'scene', 'name': 'capture', 'kwargs': {'camera': 'scene'}}
            else:
                payload = {'command': 'action', 'device': 'robot', 'name': 'set_gripper',
                           'kwargs': {'opening': .4, 'effector': 'arm'}}
            response = decode(json.loads(connection.request(json.dumps(payload).encode() + b'\n')))
            state = request(session.socket, 'state')
            if measurement:
                assert response['value'].sequence == 0 and response['value'].rgb.shape == (32, 32, 3)
                assert state['actions'] == 0
            else:
                assert response['value'].success and state['actions'] == 1
                assert state['robot']['state']['effectors']['arm']['gripper']['opening'] == .4
        actions = [json.loads(line)['payload'] for line in session.trace.records
                   if json.loads(line)['kind'] == 'action']
        assert len(actions) == 1
        assert len(exchanged) == 3 and len(set(exchanged)) == 1
        assert len([line for line in trace.records if json.loads(line)['kind'] == 'remote_reconnect']) == 2
    finally:
        session.close()


def test_reused_request_id_cannot_execute_different_arguments(tmp_path, case, settings):
    session = runner.prepare_session(case, tmp_path / 'run', settings)
    payload = {'_request_id': 'same-request', 'command': 'action', 'device': 'robot', 'name': 'set_gripper',
               'kwargs': {'opening': .4, 'effector': 'arm'}}
    try:
        with runner.start_server(session):
            first = decode(json.loads(remote._exchange(session.socket, json.dumps(payload).encode() + b'\n', 5)))
            payload['kwargs']['opening'] = .9
            second = json.loads(remote._exchange(session.socket, json.dumps(payload).encode() + b'\n', 5))
            state = request(session.socket, 'state')
            assert first['value'].success and 'different arguments' in second['error']['message']
            assert state['actions'] == 1
            assert state['robot']['state']['effectors']['arm']['gripper']['opening'] == .4
    finally:
        session.close()


def test_recovery_stops_at_the_existing_case_deadline(tmp_path, monkeypatch):
    connection = remote.SSHRelay({'ssh': [], 'host': 'fixture', 'status': 'fixture'},
                                 tmp_path / 'missing.sock', time.monotonic() + .05, Tracer())
    monkeypatch.setattr(connection, '_connect', lambda deadline: None)
    monkeypatch.setattr(remote, '_run_ssh', lambda *args, **kwargs: subprocess.CompletedProcess(
        args, 0, stdout=b'{"alive":true}', stderr=b''))
    started = time.monotonic()
    with pytest.raises(ConnectionError, match='deadline'):
        connection.request(b'{"command":"state"}\n')
    assert time.monotonic() - started < 2


def test_archive_transfer_resumes_received_prefix_after_timeout_and_disconnect(tmp_path, monkeypatch):
    content = os.urandom(10000)
    receipt = {'path': '/remote/evidence.tar.gz', 'bytes': len(content),
               'sha256': hashlib.sha256(content).hexdigest()}
    offsets = []

    def transfer(command, *, stdout, stderr, timeout):
        offset = int(command[-1].split('+')[1].split()[0]) - 1
        offsets.append(offset)
        end = min(len(content), offset + 4000)
        stdout.write(content[offset:end])
        stdout.flush()
        if len(offsets) == 1:
            raise subprocess.TimeoutExpired(command, timeout)
        return subprocess.CompletedProcess(command, 255 if len(offsets) == 2 else 0, stderr=b'')

    monkeypatch.setattr(remote.subprocess, 'run', transfer)
    destination = tmp_path / 'evidence.tar.gz'
    remote.download_archive(['ssh'], 'fixture-host', receipt, destination)
    assert offsets == [0, 4000, 8000]
    assert destination.read_bytes() == content
    assert not destination.with_name(destination.name + '.partial').exists()


def test_remote_start_acknowledgement_loss_cannot_reset_an_episode(tmp_path, monkeypatch):
    home = tmp_path / 'disproof-rua-fixture'
    home.mkdir()
    socket = home / 'device.sock'
    socket.touch()
    spawned = []

    def popen(command, **kwargs):
        spawned.append(command)
        return SimpleNamespace(pid=12345)

    monkeypatch.setattr(remote.subprocess, 'Popen', popen)
    remote.start_worker(home, socket, 30)
    remote.start_worker(home, socket, 30)
    assert len(spawned) == 1
    socket.unlink()
    monkeypatch.setattr(remote, 'worker_status', lambda home: {'alive': False})
    with pytest.raises(RuntimeError, match='failed to initialize'):
        remote.start_worker(home, socket, 30)
    assert len(spawned) == 1


def test_idempotent_upload_retries_an_interrupted_transfer_with_the_same_bytes(monkeypatch):
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        if len(calls) == 1:
            raise subprocess.TimeoutExpired(command, kwargs['timeout'])
        return subprocess.CompletedProcess(command, 0, stdout=b'verified', stderr=b'')

    monkeypatch.setattr(remote.subprocess, 'run', run)
    result = remote._run_ssh(['ssh', 'device', 'tar -xzf -'], timeout_s=3,
                             data=b'frozen package', attempt_timeout_s=.2)
    assert result.returncode == 0 and len(calls) == 2
    assert all(call[1]['input'] == b'frozen package' and call[1]['timeout'] <= .2 for call in calls)


def test_idempotent_transfer_keeps_its_original_total_deadline(monkeypatch):
    calls = []

    def run(command, **kwargs):
        calls.append(kwargs['timeout'])
        time.sleep(kwargs['timeout'])
        raise subprocess.TimeoutExpired(command, kwargs['timeout'])

    monkeypatch.setattr(remote.subprocess, 'run', run)
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired):
        remote._run_ssh(['ssh', 'device', 'cleanup'], timeout_s=.05, attempt_timeout_s=.02)
    assert len(calls) <= 3 and time.monotonic() - started < 1
