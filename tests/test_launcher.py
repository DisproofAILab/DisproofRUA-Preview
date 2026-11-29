"""Session configuration, native Codex lifecycle, and independent robot processes."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from importlib.resources import files
import os
from pathlib import Path
import shutil
from stat import S_IMODE
import subprocess
import sys
import threading
import time

import pytest

from disproof_rua import runner as orchestration
from disproof_rua.client import request
from disproof_rua.codex import execute, isolation, tomllib
from disproof_rua.runner import RunResult
from disproof_rua.utils import public_value
from disproof_rua.runner import configure_codex, prepare_session, run, export_public_package
from disproof_rua.settings import RuntimeSettings, Settings
from conftest import python_program


@pytest.fixture(autouse=True)
def codex_catalog(monkeypatch):
    monkeypatch.setattr(execute, 'RPC_TIMEOUT_S', 5)
    monkeypatch.setattr(execute, 'TURN_EVENT_TIMEOUT_S', 5)
    def output(command, **kwargs):
        if command[1:] == ['debug', 'models', '--bundled']:
            return json.dumps({'models': [{'slug': 'gpt-6.1-sol',
                                          'base_instructions': 'Original built-in instructions',
                                          'model_messages': {'instructions_template': 'Original built-in instructions'}}]})
        return 'test-codex\n'
    monkeypatch.setattr(orchestration.subprocess, 'check_output', output)


@pytest.mark.parametrize('model_name', ['glm-5.3-flash', 'gpt-6.1-sol', 'qwen3.8-flash-512k'])
def test_native_prompt_and_rendered_agents_are_separate(tmp_path, case, settings, model_name, monkeypatch):
    tools = tmp_path / 'host-tools'
    tools.mkdir()
    rg = tools / 'rg'
    rg.write_text('#!/bin/sh\nexit 0\n')
    rg.chmod(0o700)
    monkeypatch.setenv('PATH', str(tools) + os.pathsep + os.defpath)
    session = prepare_session(case, tmp_path / 'session "quoted"',
                              replace(settings, model=model_name))
    try:
        configure_codex(session)
        session.write_instructions({'robot': {'type': 'Grasping', 'sources': {}, 'actions': {},
            'skills': {'pick': {'signature': '(target)', 'description': 'Pick an object.'}}}, 'cameras': {}})
        config = tomllib.loads((session.home / 'config.toml').read_text())
        model = json.loads((session.home / 'models.json').read_text())['models'][0]
        assert model['base_instructions'] == model['model_messages']['instructions_template'] == 'Original built-in instructions'
        assert model['slug'] == model_name
        assert config['model_auto_compact_token_limit'] == 300000
        assert config['model_context_window'] == 400000
        assert model['apply_patch_tool_type'] == 'freeform' and model['shell_type'] == 'unified_exec'
        assert 'mcp_servers' not in config and 'compact_prompt' not in config
        assert config.get('project_doc_max_bytes', 32768) > 0
        assert config['allow_login_shell'] is False and config['web_search'] == 'disabled'
        assert config['features']['shell_snapshot'] is False
        filesystem = config['permissions'][config['default_permissions']]['filesystem']
        assert filesystem[str(settings.private_paths[0].resolve())] == 'deny'
        assert filesystem[':root'] == 'read' and filesystem[':workspace_roots']['.'] == 'write'
        assert filesystem[':workspace_roots']['lib'] == 'read'
        shell = config['shell_environment_policy']['set']
        assert shell['DISPROOF_RUA_SOCKET'] == str(session.socket)
        assert shell['PYTHONPATH'] == str(session.output / 'lib')
        assert shell['PATH'].split(':')[0] == str(Path(settings.runtime_python).absolute().parent)
        assert session.python_runtime['executable'] == settings.runtime_python
        assert 'numpy' in session.python_runtime['packages']
        assert shutil.which('rg', path=shell['PATH']) == str(rg)
        instructions = (session.output / 'AGENTS.md').read_text()
        assert '{session_dir}' not in instructions and '{source_dir}' not in instructions and '{device_api}' not in instructions
        assert str(session.output) not in instructions and 'connection.robot.pick(target)' in instructions
        assert not (session.output / 'lib/disproof_rua/scene').exists()
        assert 'connection.budget' in instructions and 'connection.finish()' in instructions
        assert 'model-declared' not in instructions
        assert '`SceneMemory`' in instructions and 'examples/measure_with_cameras.md' in instructions
        assert 'from disproof_rua.camera import SceneMemory' not in instructions
        geometry_example = (session.output / 'examples/measure_with_cameras.md').read_text()
        assert 'from disproof_rua.camera import SceneMemory' in geometry_example
        assert 'expected_sequence=view["sequence"]' in geometry_example
        assert str(files('disproof_rua')) not in instructions
        assert not (session.output / 'API.md').exists()
        assert 'test-secret' not in repr(session)
    finally:
        session.close()


def test_isolated_actor_public_files_do_not_inherit_private_install_modes(tmp_path, monkeypatch):
    examples = tmp_path / 'examples'
    examples.mkdir(mode=0o700)
    document = examples / 'measure_with_cameras.md'
    document.touch(mode=0o600)
    lib = tmp_path / 'lib'
    sdk = lib / 'disproof_rua'
    lib.mkdir(mode=0o700)
    sdk.mkdir(mode=0o700)
    module = sdk / '__init__.py'
    module.touch(mode=0o600)
    ownership = {}
    monkeypatch.setattr(isolation, 'actor_identity', lambda _: {'group': 1234})
    monkeypatch.setattr(os, 'chown', lambda path, uid, gid: ownership.update({path: (uid, gid)}))

    isolation.prepare_actor_workspace(tmp_path, 'actor')

    assert ownership[examples] == ownership[document] == (0, 1234)
    assert S_IMODE(examples.stat().st_mode) == 0o750
    assert S_IMODE(document.stat().st_mode) == 0o640
    assert ownership[lib] == ownership[sdk] == ownership[module] == (0, 1234)
    assert S_IMODE(lib.stat().st_mode) == S_IMODE(sdk.stat().st_mode) == 0o750
    assert S_IMODE(module.stat().st_mode) == 0o640


def test_isolated_actor_refuses_dispatch_if_public_sdk_cannot_be_read(tmp_path, monkeypatch):
    instructions = tmp_path / 'AGENTS.md'
    instructions.touch(mode=0o600)
    monkeypatch.setattr(isolation, 'actor_identity', lambda _: {'user': 1234, 'group': 1234})
    monkeypatch.setattr(os, 'chown', lambda *args: None)

    def reject(command, **kwargs):
        assert kwargs['user'] == kwargs['group'] == 1234
        assert 'import disproof_rua' in command[4] and 'Path("AGENTS.md").read_text()' in command[4]
        return subprocess.CompletedProcess(command, 1, stderr='public SDK inaccessible')

    monkeypatch.setattr(isolation.subprocess, 'run', reject)
    with pytest.raises(PermissionError, match='Actor workspace access check failed'):
        isolation.prepare_actor_home(tmp_path, tmp_path, {}, 'actor', 'python', ())
    assert S_IMODE(instructions.stat().st_mode) == 0o640
    assert not (tmp_path / '.actor').exists()


@pytest.mark.parametrize('calibrated_rgb', [False, True], ids=['rgbd', 'rgb-only'])
def test_camera_memory_uses_saved_observations_from_the_frozen_sdk(tmp_path, case, settings, calibrated_rgb):
    session = prepare_session(case, tmp_path / 'session',
                              replace(settings, adapter_config={'calibrated_rgb': calibrated_rgb}))
    try:
        def sdk(source, *, online=False):
            environment = dict(os.environ, PYTHONPATH=str(session.output / 'lib'), PYTHONDONTWRITEBYTECODE='1')
            if online:
                environment['DISPROOF_RUA_SOCKET'] = str(session.socket)
            else:
                environment.pop('DISPROOF_RUA_SOCKET', None)
            result = subprocess.run([session.python_runtime['executable'], '-c', source],
                                    cwd=session.output, env=environment, check=True, capture_output=True, text=True)
            return json.loads(result.stdout)

        with orchestration.start_server(session):
            first_view = sdk('''import json
from disproof_rua import connect
camera = connect().cameras['scene']
first = camera.observe(save_path='snapshots/first')
assert first.success and camera.observe(save_path='snapshots/latest').success
assert camera.frame.sequence == 1
print(json.dumps({'path': first.value['observation'], 'sequence': first.value['sequence']}))
''', online=True)
        saved = json.loads((session.output / first_view['path']).read_text())
        assert saved['frame']['sequence'] == first_view['sequence'] == 0
        assert saved['frame']['depth'] is (not calibrated_rgb)
        assert saved['frame']['intrinsics'][0][0] == 100.
        assert saved['frame']['world_from_camera'][3] == [0., 0., 0., 1.]
        assert (session.output / saved['files']['raw']).is_file()
        assert not (session.output / 'scene_memory').exists()  # Taking a photo does not update the journal.
        sdk(f'''from disproof_rua.camera import SceneMemory
view = {first_view!r}
SceneMemory('scene_memory').label(view['path'], {{'object': {{'landmark': (16, 16)}}}}, expected_sequence=view['sequence'])
print('null')
''')
        reopened = sdk('''import json
from disproof_rua.camera import SceneMemory
print(json.dumps(SceneMemory('scene_memory').get('object')))
''')
        assert reopened['landmarks']['landmark']['last_seen_sequence'] == 0
        assert reopened['landmarks']['landmark']['estimate'] is None
        assert [path.name for path in (session.output / 'scene_memory').iterdir()] == ['events.jsonl']
    finally:
        session.close()


def test_provider_context_limits_override_defaults_without_changing_reasoning(tmp_path, case, settings):
    bounded = replace(settings, reasoning_effort='high', max_output_tokens=8192,
                      model_context_window=96000, model_auto_compact_token_limit=60000)
    session = prepare_session(case, tmp_path / 'session', bounded)
    try:
        configure_codex(session)
        config = tomllib.loads((session.home / 'config.toml').read_text())
        assert config['model_context_window'] == 96000
        assert config['model_auto_compact_token_limit'] == 60000
        assert config['model_reasoning_effort'] == 'high'
        with pytest.raises(ValueError, match='compaction threshold'):
            replace(bounded, model_auto_compact_token_limit=96000)
    finally:
        session.close()


def test_device_startup_wait_is_configurable_without_changing_task_budgets(tmp_path, case, settings):
    slow = tmp_path / 'slow_adapter.py'
    slow.write_text('from contextlib import contextmanager\nimport time\n'
                    '@contextmanager\ndef open_adapter(config):\n'
                    ' time.sleep(2)\n raise RuntimeError("Delayed test adapter")\n yield\n')
    configured = replace(settings, adapter_path=slow, device_startup_timeout_s=.1,
                         case_timeout_s=None, max_requests=200)
    assert configured.max_requests == 200 and configured.action_timeout_s == settings.action_timeout_s
    with pytest.raises(ValueError, match='device_startup_timeout_s'):
        replace(configured, device_startup_timeout_s=0)
    session = prepare_session(case, tmp_path / 'slow-session', configured)
    try:
        with pytest.raises(TimeoutError, match='Device server startup timed out'):
            with orchestration.start_server(session):
                pytest.fail('The delayed device must not be considered ready')
    finally:
        session.close()


def test_compact_rollout_keeps_one_self_contained_result_json(tmp_path, case, settings, monkeypatch):
    def agent(session):
        reply = request(session.socket, 'action', device='robot', name='set_gripper',
                        kwargs={'opening': .5, 'effector': 'arm'})
        assert reply['value'].success
        return execute.AgentResult(codex_status='completed', native_tool_calls=1)

    monkeypatch.setattr(execute, 'run_agent', agent)
    output = tmp_path / 'compact-session'
    result = run(case, output, settings=replace(settings, save_trace=False))
    assert result.error is None and result.episode.actions == 1
    assert [path.name for path in output.glob('*.json')] == ['result.json']
    assert not (output / 'trace.jsonl').exists() and not (output / 'runtime.log').exists()
    report = json.loads((output / 'result.json').read_text())
    assert report['case'] == report['manifest']['case'] == case
    assert report['manifest']['source_sha256']
    assert report['manifest']['python_runtime']['executable'] == settings.runtime_python
    assert report['metrics']['action_counts']['robot.set_gripper'] == 1
    assert report['metrics']['episode']['actions'] == 1


def test_private_agent_environment_is_rejected_before_model_execution(tmp_path, case, settings):
    configured = replace(settings, private_paths=(Path(sys.prefix),))
    with pytest.raises(ValueError, match='external SDK environment'):
        prepare_session(case, tmp_path / 'private-python', configured)


def test_session_package_is_importable_and_excludes_private_modules(tmp_path):
    package = export_public_package(Path(str(files('disproof_rua'))), tmp_path)
    original = Path(str(files('disproof_rua')))
    paths = list(package.rglob('*'))
    assert all(not path.is_symlink() for path in paths)
    assert all(path.suffix == '.py' for path in paths if path.is_file())
    assert {path.name for path in package.iterdir()} == {
        '__init__.py', 'client.py', 'utils.py', 'types.py', 'robot', 'camera'}
    for path in package.rglob('*.py'):
        assert path.read_bytes() == (original / path.relative_to(package)).read_bytes()
    code = '''import importlib.util, inspect, json
from disproof_rua.types import Object, Pose, Result
from disproof_rua import Connection
from disproof_rua.robot import Robot
from disproof_rua.camera import Camera, Observation, RegionMeasurement, SceneMemory
from disproof_rua.camera.actions import CameraCapture
from disproof_rua.robot import Grasping
from disproof_rua.robot.actions import CartesianMotion
from disproof_rua.robot import library as lib
assert lib.offset_pose(Pose((0, 0, 0), (0, 0, 0, 1)), dz=.1).position[2] == .1
for name in ('adapter', 'adapters', 'benchmarks', 'harness', 'object', 'connection', 'server', 'runner', 'codex', 'settings', 'reviser', 'scene', 'world', 'remote_runtime', 'tracer'):
    assert importlib.util.find_spec('disproof_rua.' + name) is None
print(json.dumps([inspect.getsourcefile(cls) for cls in (Pose, Result, Object, Connection, Robot, Camera, Grasping, Observation, RegionMeasurement, SceneMemory, CartesianMotion, CameraCapture)]))
'''
    completed = subprocess.run([sys.executable, '-c', code], cwd=tmp_path, capture_output=True,
                               text=True, env={**os.environ, 'PYTHONPATH': str(package.parent),
                                               'PYTHONDONTWRITEBYTECODE': '1'}, timeout=15)
    assert completed.returncode == 0, completed.stderr
    assert all(Path(path).is_relative_to(package) for path in json.loads(completed.stdout))


@pytest.mark.parametrize('field,value', [('max_requests', 0), ('max_actions', True),
                                        ('action_timeout_s', float('inf')),
                                        ('case_timeout_s', 0), ('case_timeout_s', float('nan'))])
def test_invalid_limits_are_rejected(settings, field, value):
    with pytest.raises(ValueError, match=field):
        replace(settings, **{field: value})


def test_configuration_round_trip(settings, case, tmp_path):
    assert Settings.from_dict(public_value(settings)) == settings
    runtime = RuntimeSettings(settings.adapter_path, {'case': case}, 7, 80, 30)
    assert RuntimeSettings.from_dict(public_value(runtime)) == runtime


def test_action_budget_can_be_disabled_in_both_processes(settings):
    configured = replace(settings, max_actions=None, case_timeout_s=None)
    assert Settings.from_dict(public_value(configured)).max_actions is None
    runtime = RuntimeSettings(settings.adapter_path, {}, max_actions=None, case_timeout_s=None)
    assert RuntimeSettings.from_dict(public_value(runtime)).max_actions is None


def test_native_instruction_binding_is_sealed_before_model_execution(tmp_path, case):
    from disproof_rua.runner import native_instruction_case
    frozen = {key: value for key, value in case.items() if key != 'instruction'}
    receipt = tmp_path / 'bindings/native-case.json'
    frozen['instruction_binding'] = {'mode': 'native_verbatim', 'receipt': str(receipt)}
    with pytest.raises(ValueError, match='pre-execution'):
        native_instruction_case(frozen, 'native instruction', create=False)
    assert not receipt.exists()
    resolved = native_instruction_case(frozen, 'native instruction', create=True)
    assert resolved['instruction'] == 'native instruction' and 'instruction' not in frozen
    assert native_instruction_case(frozen, 'native instruction', create=False) == resolved
    with pytest.raises(ValueError, match='first frozen binding'):
        native_instruction_case(frozen, 'different native instruction', create=True)
    with pytest.raises(ValueError, match='first frozen binding'):
        native_instruction_case({**frozen, 'seed': 99}, 'native instruction', create=True)


def test_unbound_native_instruction_cannot_start_a_model(tmp_path, case, settings, monkeypatch):
    from disproof_rua import runner
    frozen = {key: value for key, value in case.items() if key != 'instruction'}
    frozen['instruction_binding'] = {'mode': 'native_verbatim', 'receipt': str(tmp_path / 'native.json')}
    session = runner.prepare_session(frozen, tmp_path / 'session', settings)
    try:
        monkeypatch.setattr(runner, 'request', lambda *args, **kwargs: {'episode_ended': False, 'instruction': None})
        monkeypatch.setattr(runner.codex, 'run_agent', lambda *args: pytest.fail('Unbound instruction started a model'))
        result = runner.execute_client(session)
        assert 'Native initialization did not provide' in result.error
        assert result.requests is None
    finally:
        session.close()


def test_run_archives_after_agent_exits_and_preserves_work(tmp_path, case, settings, monkeypatch):
    homes = []
    def agent(session):
        homes.append(session.home)
        assert not (session.output / 'observations').exists()
        assert not (session.output / 'initial').exists()
        program = session.output / 'programs' / 'first.py'
        assert not (session.output / 'lib/disproof_rua/adapters').exists()
        instructions = (session.output / 'AGENTS.md').read_text()
        assert 'lib/disproof_rua/robot/skills/grasping.py' in instructions
        assert 'lib/disproof_rua/camera/skills/observation.py' in instructions
        assert "connection.cameras[name] for name in 'scene', 'wrist'" in instructions
        assert instructions.count('connection.cameras[name].observe') == 1
        assert 'connection.robot.observe' not in instructions
        assert str(files('disproof_rua')) not in instructions
        program.write_text('''from disproof_rua import connect
connection = connect()
import inspect
from pathlib import Path
from disproof_rua.types import Pose
from disproof_rua import Connection
from disproof_rua.robot import Grasping
assert isinstance(connection, Connection) and isinstance(connection.robot, Grasping)
assert isinstance(connection.robot.pose, Pose)
for cls in (Pose, Connection, Grasping):
    assert Path(inspect.getsourcefile(cls)).is_relative_to(Path.cwd() / 'lib')
connection.robot.set_gripper(.4)
''')
        response = python_program(session.socket, session.output, program.read_text())
        assert response.returncode == 0, response.stderr
        program.write_text('# A later draft must not replace executed source.')
        failed = python_program(session.socket, session.output, 'raise ValueError("retry needed")')
        assert failed.returncode == 1 and not request(session.socket, 'state')['episode_ended']
        assert not (session.output / 'trace.jsonl').exists()
        for folder in (session.home, session.output):
            assert not (folder / 'history').exists()
            assert not (folder / 'trace.jsonl').exists()
            assert not (folder / 'runtime.log').exists()
            assert not (folder / 'feedback').exists()
        session.trace.write('app_server', 'event', {'native': True})
        return RunResult(case, codex_status='completed', native_tool_calls=2)
    monkeypatch.setattr(execute, 'run_agent', agent)
    output = tmp_path / 'case'
    result = run(case, output, settings=settings)
    assert result.error is None and result.episode.actions == 1 and result.native_success is False
    assert result.episode.sim_steps == 1 and result.model_time_s is None  # This test replaces the agent loop.
    assert result == RunResult.from_dict(json.loads((output / 'result.json').read_text()))
    records = [json.loads(line) for line in (output / 'trace.jsonl').read_text().splitlines()]
    actions = [r['payload'] for r in records if r['kind'] == 'action']
    assert actions[0]['name'] == 'set_gripper' and actions[0]['arguments']['opening'] == .4
    assert not (output / 'history').exists() and not (output / 'feedback').exists()
    assert (output / 'programs/first.py').read_text().startswith('# A later draft')
    assert (output / 'trace.jsonl').exists() and all(not home.exists() for home in homes)
    assert 'test-secret' not in (output / 'manifest.json').read_text()


def test_agent_failure_preserves_episode_and_redacts_key(tmp_path, case, settings, monkeypatch):
    def fail(*args):
        raise OSError('launch failed test-secret')
    monkeypatch.setattr(execute, 'run_agent', fail)
    result = run(case, tmp_path / 'failed', settings=settings)
    assert result.error == 'OSError: launch failed [REDACTED]'
    assert result.episode.status == 'closed' and result.native_success is False


def test_interruption_finalizes_and_archives(tmp_path, case, settings, monkeypatch):
    def interrupt(session):
        session.trace.write('app_server', 'event', {'interrupted': True})
        raise KeyboardInterrupt()
    monkeypatch.setattr(execute, 'run_agent', interrupt)
    output = tmp_path / 'interrupted'
    result = run(case, output, settings=settings)
    assert result.codex_status == 'interrupted' and result.episode.status == 'closed'
    assert (output / 'trace.jsonl').exists() and (output / 'result.json').exists()


def test_five_sessions_have_independent_runtime_and_relay(tmp_path, case, settings, monkeypatch):
    barrier = threading.Barrier(5, timeout=20)
    sockets, urls = [], []
    def agent(session):
        sockets.append(session.socket)
        config = tomllib.loads((session.home / 'config.toml').read_text())
        urls.append(config['model_providers']['disproof_rua']['base_url'])
        opening = int(session.output.name) / 10
        program = session.output / 'programs/program.py'
        program.write_text(f'from disproof_rua import connect; connection = connect(); connection.robot.set_gripper({opening})')
        barrier.wait()
        response = python_program(session.socket, session.output, program.read_text())
        assert response.returncode == 0, response.stderr
        assert request(session.socket, 'state')['robot']['state']['effectors']['arm']['gripper']['opening'] == opening
        return RunResult(case, codex_status='completed')
    monkeypatch.setattr(execute, 'run_agent', agent)
    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(lambda i: run(case, tmp_path / str(i), settings=settings), range(5)))
    assert len(set(sockets)) == len(set(urls)) == 5
    assert all(result.error is None and result.episode.actions == 1 for result in results)


def test_invalid_input_and_existing_output_are_rejected(tmp_path, case, settings):
    with pytest.raises(ValueError, match='instruction'):
        prepare_session({**case, 'instruction': ' '}, tmp_path / 'invalid', settings)
    output = tmp_path / 'existing'
    output.mkdir()
    (output / 'evidence.txt').write_text('keep')
    with pytest.raises(FileExistsError):
        prepare_session(case, output, settings)
    assert (output / 'evidence.txt').read_text() == 'keep'


def test_native_app_server_uses_agents_and_continues_same_thread(tmp_path, case, settings):
    binary = tmp_path / 'fixture-codex'
    binary.write_text(f'#!{sys.executable}\n' + '''import json
from pathlib import Path
import subprocess
import sys
root = Path.cwd()
turns = 0
for line in sys.stdin:
    request = json.loads(line)
    with (root / "submitted.jsonl").open("a") as log: log.write(line)
    if "id" not in request: continue
    assert not request["method"].startswith("mcp")
    result = {}
    if request["method"] == "thread/start":
        assert (root / "AGENTS.md").is_file()
        assert "baseInstructions" not in request["params"]
        result = {"thread": {"id": "fixture"}}
    if request["method"] == "turn/start":
        result = {"turn": {"id": str(turns + 1)}}
    print(json.dumps({"id": request["id"], "result": result}), flush=True)
    if request["method"] == "turn/start":
        turns += 1
        print(json.dumps({"method": "item/completed", "params": {"item": {"id": str(turns), "type": "commandExecution", "exitCode": 0, "durationMs": turns * 250}}}), flush=True)
        turn = {"status": "completed"} if turns == 1 else {"status": "failed", "error": {"message": "fixture stops after continuation"}}
        print(json.dumps({"method": "turn/completed", "params": {"turn": turn}}), flush=True)
''')
    binary.chmod(0o700)
    output = tmp_path / 'rpc'
    result = run(case, output, settings=replace(settings, codex_path=binary))
    assert 'fixture stops' in result.error and result.native_tool_calls == 2
    assert result.model_time_s == 0 and result.agent_tools_time_s > 0
    assert result.task_time_s == pytest.approx(result.agent_tools_time_s + result.robotics_time_s)
    assert result.episode.status == 'closed'
    messages = [json.loads(line) for line in (output / 'submitted.jsonl').read_text().splitlines()]
    turns = [m for m in messages if m['method'] == 'turn/start']
    assert len(turns) == 2 and turns[0]['params']['threadId'] == turns[1]['params']['threadId']
    trace = [json.loads(line) for line in (output / 'trace.jsonl').read_text().splitlines()]
    assert any(item['payload'].get('method') == 'item/completed' for item in trace if isinstance(item['payload'], dict))


@pytest.mark.parametrize('reason', ['action_limit', 'model_done'])
def test_host_interrupts_terminal_episode_without_waiting_for_model_final(tmp_path, case, settings, reason):
    binary = tmp_path / 'fixture-codex'
    binary.write_text(f'#!{sys.executable}\nREASON = {reason!r}\n' + '''import json, os, sys
from pathlib import Path
import tomllib
from disproof_rua.client import request as runtime_request
from disproof_rua import connect
root = Path.cwd()
config = tomllib.loads((Path(os.environ['CODEX_HOME']) / 'config.toml').read_text())
socket = Path(config['shell_environment_policy']['set']['DISPROOF_RUA_SOCKET'])
os.environ['DISPROOF_RUA_SOCKET'] = str(socket)
for line in sys.stdin:
    msg = json.loads(line)
    with (root / 'submitted.jsonl').open('a') as log: log.write(line)
    if 'id' not in msg: continue
    result = {}
    if msg['method'] == 'thread/start': result = {'thread': {'id': 'fixture'}}
    if msg['method'] == 'turn/start': result = {'turn': {'id': 'turn-1'}}
    print(json.dumps({'id': msg['id'], 'result': result}), flush=True)
    if msg['method'] == 'turn/start':
        program = root / 'programs/move.py'
        program.write_text('connection.robot.set_gripper(.5)')
        connection = connect()
        connection.robot.set_gripper(.5)
        if REASON == 'model_done':
            connection.finish()
        reply = runtime_request(socket, 'state')
        assert reply['stop_reason'] == REASON
        print(json.dumps({'method': 'item/completed', 'params': {'item': {
            'type': 'commandExecution', 'exitCode': 0}}}), flush=True)
        # Deliberately never finish the turn; the host must interrupt it.
    if msg['method'] == 'turn/interrupt':
        assert msg['params'] == {'threadId': 'fixture', 'turnId': 'turn-1'}
        print(json.dumps({'method': 'turn/completed', 'params': {'turn': {
            'id': 'turn-1', 'status': 'interrupted'}}}), flush=True)
''')
    binary.chmod(0o700)
    output = tmp_path / 'terminal'
    limit = 1 if reason == 'action_limit' else 2
    result = run(case, output, settings=replace(settings, codex_path=binary, max_actions=limit))
    assert result.error is None and result.codex_status == 'interrupted'
    assert result.episode.status == reason and result.episode.actions == 1
    assert result.episode.model_declared_done == (reason == 'model_done')
    submitted = [json.loads(line) for line in (output / 'submitted.jsonl').open()]
    assert sum(x.get('method') == 'turn/start' for x in submitted) == 1
    assert any(x.get('method') == 'turn/interrupt' for x in submitted)


@pytest.mark.parametrize('message,repeated,turn_count,recovered', [
    ('output_token_limit', False, 2, True),
    ('1210: Invalid API parameter, please check the documentation.', False, 2, True),
    ('1210: Invalid API parameter, please check the documentation.', 'intermittent', 4, True),
    pytest.param(json.dumps({'error': {'code': '1210', 'message': '图片输入格式/解析错误'}}),
                 False, 2, True, id='localized_image_error'),
    pytest.param(json.dumps({'error': {'code': 1210, 'message': '图片输入格式/解析错误'}}),
                 True, 3, False, id='persistent_localized_image_error'),
    pytest.param(json.dumps({'error': {'code': 401, 'message': 'authentication_error; request 1210'}}),
                 False, 1, False, id='unrelated_error_with_1210'),
    ('output_token_limit', True, 3, False),
    ('authentication_error', False, 1, False),
])
def test_model_failure_recovery_is_bounded_and_preserves_the_episode(
        tmp_path, case, settings, message, repeated, turn_count, recovered):
    binary = tmp_path / 'fixture-codex'
    binary.write_text(f'#!{sys.executable}\nmessage = {message!r}\nrepeated = {repeated!r}\n' + '''import json, os, sys
from pathlib import Path
import tomllib
from disproof_rua.client import request as runtime_request
from disproof_rua import connect
root = Path.cwd()
config = tomllib.loads((Path(os.environ['CODEX_HOME']) / 'config.toml').read_text())
socket = Path(config['shell_environment_policy']['set']['DISPROOF_RUA_SOCKET'])
os.environ['DISPROOF_RUA_SOCKET'] = str(socket)
turns = 0
for line in sys.stdin:
    msg = json.loads(line)
    with (root / 'submitted.jsonl').open('a') as log: log.write(line)
    if 'id' not in msg: continue
    result = {}
    if msg['method'] == 'thread/start': result = {'thread': {'id': 'same-episode'}}
    if msg['method'] == 'turn/start':
        turns += 1
        result = {'turn': {'id': f'turn-{turns}'}}
    print(json.dumps({'id': msg['id'], 'result': result}), flush=True)
    if msg['method'] == 'turn/start':
        if turns == 1 or repeated is True:
            turn = {'status': 'failed', 'error': {'message': json.dumps({'error': {'message': message}})}}
            print(json.dumps({'method': 'turn/completed', 'params': {'turn': turn}}), flush=True)
        else:
            program = root / f'programs/move_{turns}.py'
            opening = .1 * turns if repeated == 'intermittent' else .5
            program.write_text(f'from disproof_rua import connect; connection = connect(); connection.robot.set_gripper({opening})')
            connection = connect()
            connection.robot.set_gripper(opening)
            response = runtime_request(socket, 'state')
            print(json.dumps({'method': 'item/completed', 'params': {'item': {
                'type': 'commandExecution', 'exitCode': 0}}}), flush=True)
            if response['stop_reason'] != 'action_limit':
                assert repeated == 'intermittent'
                turn = {'status': 'failed', 'error': {'message': message}}
                print(json.dumps({'method': 'turn/completed', 'params': {'turn': turn}}), flush=True)
''')
    binary.chmod(0o700)
    output = tmp_path / 'recover'
    actions_budget = 3 if repeated == 'intermittent' else 1
    result = run(case, output, settings=replace(settings, codex_path=binary, max_actions=actions_budget))
    messages = [json.loads(line) for line in (output / 'submitted.jsonl').open()]
    turns = [msg for msg in messages if msg.get('method') == 'turn/start']
    assert len(turns) == turn_count
    assert {msg['params']['threadId'] for msg in turns} == {'same-episode'}
    trace = [json.loads(line) for line in (output / 'trace.jsonl').open()]
    recoveries = [row for row in trace if row['source'] == 'harness' and row['kind'] == 'model_recovery']
    assert len(recoveries) == turn_count - 1
    if recovered:
        assert result.error is None and result.episode.status == 'action_limit'
        assert result.episode.actions == actions_budget
        assert 'previous model response failed' in turns[1]['params']['input'][0]['text']
        actions = [r['payload'] for r in trace if r['source'] == 'runtime' and r['kind'] == 'action'
                   and r['payload']['kind'] == 'command']
        assert actions[-1]['result']['value']['opening'] == (.4 if repeated == 'intermittent' else .5)
        assert not (output / 'observations').exists()
    else:
        assert result.error and result.codex_status == 'failed'
        assert json.loads(json.loads(result.error)['message'])['error']['message'] == message
        assert result.episode.actions == 0


@pytest.mark.parametrize('mode', ['silent', 'events', 'busy_runtime'])
def test_case_deadline_stops_processes_and_preserves_partial_history(
        tmp_path, case, settings, monkeypatch, mode):
    processes = []
    popen = orchestration.subprocess.Popen
    def launch(*args, **kwargs):
        process = popen(*args, **kwargs)
        processes.append(process)
        return process
    monkeypatch.setattr(orchestration.subprocess, 'Popen', launch)
    binary = tmp_path / 'fixture-codex'
    binary.write_text(f'#!{sys.executable}\nmode = {mode!r}\n' + '''import json, os, sys, time, threading
from pathlib import Path
import tomllib
from disproof_rua.client import request
from disproof_rua import connect
root = Path.cwd()
config = tomllib.loads((Path(os.environ['CODEX_HOME']) / 'config.toml').read_text())
socket = Path(config['shell_environment_policy']['set']['DISPROOF_RUA_SOCKET'])
os.environ['DISPROOF_RUA_SOCKET'] = str(socket)
for line in sys.stdin:
    msg = json.loads(line)
    if 'id' not in msg: continue
    result = {}
    if msg['method'] == 'thread/start': result = {'thread': {'id': 'fixture'}}
    if msg['method'] == 'turn/start': result = {'turn': {'id': 'turn-1'}}
    print(json.dumps({'id': msg['id'], 'result': result}), flush=True)
    if msg['method'] == 'turn/start':
        (root / 'started').touch()
        if mode == 'busy_runtime':
            print(json.dumps({'method': 'item/started', 'params': {'item': {
                'id': 'running-command', 'type': 'commandExecution'}}}), flush=True)
            program = root / 'programs/first.py'
            program.write_text('connection.robot.set_gripper(.5)')
            connection = connect()
            connection.robot.set_gripper(.5)
            program = root / 'programs/blocked.py'
            program.write_text('import time\\ntime.sleep(60)')
            threading.Thread(target=lambda: time.sleep(60), daemon=True).start()
        while True:
            if mode != 'silent':
                print(json.dumps({'method': 'heartbeat', 'params': {}}), flush=True)
            time.sleep(.02)
''')
    binary.chmod(0o700)
    output = tmp_path / 'timeout'
    started = time.monotonic()
    result = run(case, output, settings=replace(settings, codex_path=binary, case_timeout_s=3))
    assert 3 <= time.monotonic() - started < 8
    assert result.codex_status == 'case_timeout' and result.error is None
    assert result.native_success is None  # No fabricated final measurement after killing the runtime.
    assert result.episode.actions == (1 if mode == 'busy_runtime' else 0)
    assert result.episode.sim_steps == result.episode.actions
    assert result.robotics_time_s > 0 if mode == 'busy_runtime' else result.robotics_time_s == 0
    assert result.agent_tools_time_s > 0
    assert result.task_time_s == pytest.approx(result.agent_tools_time_s + result.robotics_time_s)
    assert result.model_time_s == 0
    assert (output / 'started').exists()
    assert (output / 'result.json').exists()
    events = [json.loads(line) for line in (output / 'trace.jsonl').open()]
    assert any(event['kind'] == 'case_timeout' for event in events)
    # Interpreter preflight, device service and Codex are all reaped.
    assert len(processes) == 3 and all(process.poll() is not None for process in processes)
    if mode == 'busy_runtime':
        actions = [e['payload'] for e in events if e['kind'] == 'action']
        assert len(actions) == 1 and actions[0]['name'] == 'set_gripper'
        assert not (output / 'history').exists()


def test_case_deadline_includes_configuration(tmp_path, case, settings, monkeypatch):
    def blocked_configuration(command, **kwargs):
        time.sleep(kwargs['timeout'])
        raise orchestration.subprocess.TimeoutExpired(command, kwargs['timeout'])
    monkeypatch.setattr(orchestration.subprocess, 'check_output', blocked_configuration)
    output = tmp_path / 'setup-timeout'
    result = run(case, output, settings=replace(settings, case_timeout_s=2))
    assert result.codex_status == 'case_timeout' and result.error is None
    assert (output / 'result.json').exists() and (output / 'trace.jsonl').exists()


def test_local_budget_limit_remains_distinct(tmp_path, case, settings, monkeypatch):
    class LimitedGateway:
        exhausted, requests, rejections = True, 12, ['Request budget reached']
        url = 'http://127.0.0.1:12345/v1'
        def __init__(self, *args, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
    monkeypatch.setattr(orchestration, 'BudgetGateway', LimitedGateway)
    monkeypatch.setattr(execute, 'run_agent', lambda *args: RunResult(case, codex_status='failed', error='429 Too Many Requests'))
    result = run(case, tmp_path / 'limited', settings=settings)
    assert result.codex_status == 'request_limit'
    assert result.error.startswith('Local request budget exhausted')


def test_older_results_keep_missing_metrics_unknown(case):
    data = RunResult(case).to_dict()
    for name in ('model_time_s', 'agent_tools_time_s', 'robotics_time_s', 'task_time_s', 'model_robotics_overlap_s'):
        data.pop(name)
    data['execution_time_s'] = .75  # Legacy command-only measurement is not relabelled as Robotics.
    data['episode'] = {'status': 'closed', 'native_success': False, 'actions': 3, 'model_declared_done': False}
    result = RunResult.from_dict(data)
    assert result.model_time_s is result.agent_tools_time_s is result.robotics_time_s is result.episode.sim_steps is None


def test_server_and_public_package_are_frozen_before_launch(tmp_path, case, settings, monkeypatch):
    source = tmp_path / 'editable' / 'disproof_rua'
    shutil.copytree(Path(str(files('disproof_rua'))), source, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    monkeypatch.setattr(orchestration, 'files', lambda name: source)
    session = prepare_session(case, tmp_path / 'frozen', settings)
    try:
        # Neither process should see edits made after the session was prepared.
        (source / 'server.py').write_text('raise RuntimeError("edited server must not load")\n')
        (source / 'types.py').write_text('raise RuntimeError("edited types must not load")\n')
        assert session.source_sha256
        assert (session.source / 'types.py').read_bytes() == (session.output / 'lib/disproof_rua/types.py').read_bytes()
        with orchestration.start_server(session):
            state = request(session.socket, 'state')
            assert state['robot']['state']['effectors']['arm']['gripper']['opening'] == 1.
            assert state['api']['robot']['sources']['Grasping'] == 'disproof_rua/robot/skills/grasping.py'
            response = python_program(session.socket, session.output, 'from disproof_rua import connect; connect()')
            assert response.returncode == 0, response.stderr
    finally:
        session.close()


def test_model_completion_without_native_evaluation_ends_once(tmp_path, settings):
    binary = tmp_path / 'fixture-codex'
    binary.write_text(f'#!{sys.executable}\n' + '''import json, sys
from pathlib import Path
for line in sys.stdin:
    request = json.loads(line)
    if 'id' not in request: continue
    result = {}
    if request['method'] == 'thread/start':
        result = {'thread': {'id': 'device-only'}}
    if request['method'] == 'turn/start':
        with Path('turns.txt').open('a') as f: f.write('turn\\n')
        result = {'turn': {'id': '1'}}
    print(json.dumps({'id': request['id'], 'result': result}), flush=True)
    if request['method'] == 'turn/start':
        print(json.dumps({'method': 'turn/completed', 'params': {'turn': {'status': 'completed'}}}), flush=True)
''')
    binary.chmod(0o700)
    output = tmp_path / 'device-only'
    result = run({'instruction': 'Inspect the device'}, output,
                 settings=replace(settings, codex_path=binary, adapter_config={'no_evaluator': True}))
    assert result.error is None and result.codex_status == 'completed'
    assert result.episode.model_declared_done and result.native_success is None
    assert result.episode.sim_steps is None
    assert (output / 'turns.txt').read_text().splitlines() == ['turn']
    manifest = json.loads((output / 'manifest.json').read_text())
    assert manifest['adapter_sha256'] and manifest['source_sha256']


@pytest.mark.parametrize('nested', [False, True], ids=['flat', 'nested'])
def test_private_adapter_helpers_are_frozen_without_actor_export(tmp_path, case, settings, nested):
    package = tmp_path / 'private_driver'
    package.mkdir()
    (package / '__init__.py').write_text('')
    entry_dir = package / 'benchmark' if nested else package
    helper_dir = package / 'common' if nested else package
    if nested:
        for directory in (entry_dir, helper_dir):
            directory.mkdir()
            (directory / '__init__.py').write_text('')
    helper = helper_dir / 'helper.py'
    helper.write_text('value = "original"\n')
    driver = entry_dir / 'device.py'
    module = 'private_driver.common.helper' if nested else 'private_driver.helper'
    driver.write_text(f'from {module} import value\ndef open_adapter(config): return value\n')
    session = prepare_session(case, tmp_path / 'session', replace(settings, adapter_path=driver))
    try:
        helper.write_text('value = "changed"\n')
        expected = {'__init__.py', 'benchmark/__init__.py', 'benchmark/device.py',
                    'common/__init__.py', 'common/helper.py'} if nested else {'__init__.py', 'helper.py', 'device.py'}
        assert set(session.adapter_package_sha256) == expected
        result = subprocess.run([sys.executable, '-c', 'import sys; from pathlib import Path; '
                                'from disproof_rua.server import load_adapter; '
                                'print(load_adapter(Path(sys.argv[1])).open_adapter({}))',
                                str(session.home / 'external_adapter.py')], cwd=session.output,
                                env=session.server_env, capture_output=True, text=True, check=True)
        assert result.stdout.strip() == 'original'
        assert package in session.private_paths
        assert not (session.output / 'lib/private_driver').exists()
    finally:
        session.close()
