"""Local ChatGPT authentication stays private to each rollout process."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
import sys

import httpx
import pytest

from disproof_rua import runner
from disproof_rua.codex.execute import error_message, local_chatgpt_tokens
from disproof_rua.codex.budget import BudgetGateway
from disproof_rua.utils import Tracer


@pytest.mark.parametrize('failure', [False, True])
def test_direct_sessions_use_high_without_a_gateway_or_shared_writes(tmp_path, settings, monkeypatch, failure):
    login = tmp_path / 'existing-codex'
    login.mkdir()
    auth = login / 'auth.json'
    auth.write_text(json.dumps({'auth_mode': 'chatgpt', 'tokens': {
        'access_token': 'fixture-access', 'account_id': 'fixture-account',
        'refresh_token': 'must-not-be-used'}}))
    config = login / 'config.toml'
    config.write_text('model_reasoning_effort = "xhigh"\n')
    before = (auth.read_bytes(), config.read_bytes())
    executable = tmp_path / 'fixture-codex'
    executable.write_text(f'#!{sys.executable}\n' + '''
import json
import os
from pathlib import Path
import sys
import tomllib

if '--version' in sys.argv:
    print('fixture-codex')
    raise SystemExit
home = Path(os.environ['CODEX_HOME'])
config = tomllib.loads((home / 'config.toml').read_text())
assert config['model_provider'] == 'openai'
assert config['model_reasoning_effort'] == 'high'
assert 'model_providers' not in config and 'model_catalog_json' not in config
assert config['cli_auth_credentials_store'] == 'ephemeral'
assert not (home / 'auth.json').exists()
Path('codex-home.txt').write_text(str(home))
logged_in = False
for line in sys.stdin:
    message = json.loads(line)
    if 'id' not in message:
        continue
    method = message.get('method')
    if method is None:
        assert message['result'] == {'accessToken': 'fixture-access', 'chatgptAccountId': 'fixture-account'}
        continue
    result = {}
    if method == 'account/login/start':
        assert message['params'] == {'type': 'chatgptAuthTokens',
            'accessToken': 'fixture-access', 'chatgptAccountId': 'fixture-account'}
        logged_in = True
    elif method == 'thread/start':
        assert logged_in
        result = {'thread': {'id': 'fixture'}}
    elif method == 'turn/start':
        result = {'turn': {'id': 'turn1'}}
    print(json.dumps({'id': message['id'], 'result': result}), flush=True)
    if method == 'account/login/start':
        print('fixture-access', file=sys.stderr, flush=True)
        print(json.dumps({'id': 'refresh', 'method': 'account/chatgptAuthTokens/refresh',
                         'params': {'reason': 'unauthorized'}}), flush=True)
    if method == 'turn/start':
        print(json.dumps({'method': 'turn/completed',
                         'params': {'turn': {'status': 'completed'}}}), flush=True)
''')
    if failure:
        executable.write_text(executable.read_text().replace(
            "'status': 'completed'", "'status': 'failed', 'error': {'message': 'fixture-access'}"))
    executable.chmod(0o700)
    local = replace(settings, codex_path=executable, model='gpt-6-astra', base_url='', api_key='',
                    codex_auth_file=auth, reasoning_effort='high', max_requests=None,
                    max_output_tokens=None, adapter_config={'no_evaluator': True})

    def forbidden_gateway(*args, **kwargs):
        raise AssertionError('Direct mode started an HTTP gateway')

    monkeypatch.setattr(runner, 'BudgetGateway', forbidden_gateway)
    outputs = [tmp_path / 'one', tmp_path / 'two']
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda output: runner.run({'instruction': 'Inspect'}, output, settings=local), outputs))
    if failure:
        assert all(r.codex_status == 'failed' and '[REDACTED]' in r.error for r in results)
    else:
        assert all(r.error is None and r.codex_status == 'completed' for r in results)
    assert all(r.requests is None and r.model_time_s is None and r.agent_tools_time_s is None for r in results)
    assert (auth.read_bytes(), config.read_bytes()) == before
    homes = [(output / 'codex-home.txt').read_text() for output in outputs]
    assert len(set(homes)) == 2 and all(not Path(home).exists() for home in homes)
    for output in outputs:
        trace = (output / 'trace.jsonl').read_text()
        assert 'fixture-access' not in trace and 'must-not-be-used' not in trace
        manifest = json.loads((output / 'manifest.json').read_text())
        assert manifest['permissions']['filesystem'][str(login)] == 'deny'
        assert manifest['config']['reasoning_effort'] == 'high'
    assert error_message(ValueError('plain error'), local) == 'ValueError: plain error'


def test_local_auth_rejects_api_key_login_and_ignores_refresh_token(tmp_path):
    path = tmp_path / 'auth.json'
    path.write_text(json.dumps({'auth_mode': 'apikey', 'OPENAI_API_KEY': 'fixture-key'}))
    with pytest.raises(ValueError, match='ChatGPT login'):
        local_chatgpt_tokens(path)


def test_native_relay_counts_failed_attempts_and_preserves_auth_and_body(tmp_path, settings, monkeypatch):
    configured = replace(settings, base_url='', api_key='', codex_auth_file=tmp_path / 'auth.json',
                         max_requests=2, max_output_tokens=None, model='gpt-6.1-terra')
    received = []
    body = b'{"model":"gpt-6.1-terra", "input":"native", "reasoning":{"effort":"high"}}'

    def upstream(request):
        assert str(request.url) == 'https://chatgpt.com/backend-api/codex/responses'
        received.append((request.headers['Authorization'], request.headers['ChatGPT-Account-Id'], request.content))
        if len(received) == 1:
            return httpx.Response(503, json={'error': {'message': 'temporary provider failure'}})
        return httpx.Response(200, headers={'content-type': 'text/event-stream'}, content=(
            b'data: {"type":"response.completed","response":{"id":"native-r1",'
            b'"model":"gpt-6.1-terra","usage":{"input_tokens":10,"output_tokens":1}}}\n\n'))

    @contextmanager
    def native_client(self):
        with httpx.Client(transport=httpx.MockTransport(upstream)) as client:
            yield client

    monkeypatch.setattr(BudgetGateway, 'client', native_client)
    trace = Tracer('fixture-native-token')
    headers = {'Authorization': 'Bearer fixture-native-token', 'ChatGPT-Account-Id': 'fixture-account',
               'Content-Type': 'application/json'}
    with BudgetGateway(configured, trace=trace) as gateway:
        assert httpx.post(gateway.url + '/responses', headers=headers, content=body).status_code == 503
        assert httpx.post(gateway.url + '/responses', headers=headers, content=body).status_code == 200
        assert httpx.post(gateway.url + '/responses', headers=headers, content=body).status_code == 429
        assert gateway.requests == 2 and gateway.exhausted
    assert received == [('Bearer fixture-native-token', 'fixture-account', body)] * 2
    events = [json.loads(row) for row in trace.records]
    usage = next(row['payload'] for row in events if row.get('kind') == 'usage')
    assert usage['estimated_usd'] is None and usage['pricing'] == 'chatgpt_subscription'
    assert 'fixture-native-token' not in '\n'.join(trace.records)
