"""Concurrent credential fallback preserves requests and never confuses rate limits with funds."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import http.server
import json
import threading
import urllib.error
import urllib.request

import httpx
import pytest

from disproof_rua.codex.budget import BudgetGateway
from disproof_rua.codex.credentials import CredentialsExhausted, KeyPool, usage_cost
from disproof_rua.utils import Tracer


def make_pool(tmp_path):
    path = tmp_path / 'credentials.json'
    path.write_text(json.dumps({'activation_order': [3, 2, 1], 'keys': [
        {'id': i, 'api_key': f'private-test-key-{i}'} for i in (1, 2, 3)]}))
    return path


def test_concurrent_exhaustion_is_shared_and_usage_is_deduplicated(tmp_path):
    path = make_pool(tmp_path)
    pools = [KeyPool(path) for _ in range(8)]
    with ThreadPoolExecutor(max_workers=8) as executor:
        assert sum(executor.map(lambda p: p.exhaust('3', 'credit_balance_exhausted'), pools)) == 1
    assert all(p.current() == ('2', 'private-test-key-2') for p in pools)
    usage = {'input_tokens': 10, 'output_tokens': 5}
    for pool in pools:
        pool.record_usage('2', 'same-response', usage, .00035)
    state = json.loads(pools[0].state_path.read_text())
    assert state['usage_by_key']['2']['responses'] == 1
    assert len(state['events']) == 1 and 'private-test-key' not in json.dumps(state)
    pools[0].exhaust('2', 'insufficient_quota')
    pools[0].exhaust('1', 'credit_balance_exhausted')
    assert pools[-1].depleted()
    with pytest.raises(CredentialsExhausted):
        pools[-1].current()


def test_gateway_switches_before_delivery_preserves_history_and_keeps_rate_limited_key(tmp_path, settings):
    received = []
    limited = threading.Event()
    class Upstream(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args): pass
        def do_POST(self):
            key = self.headers['Authorization']
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            received.append((key, body))
            if key.endswith('-3'):
                status, data = 429, {'error': {'code': 'credit_balance_exhausted'}}
            elif not limited.is_set():
                limited.set()
                status, data = 429, {'error': {'code': 'rate_limit_exceeded'}}
            else:
                status, data = 200, {'type': 'response.completed', 'response': {
                    'id': 'response-1', 'model': 'gpt-6-astra', 'service_tier': 'default',
                    'usage': {'input_tokens': 10, 'output_tokens': 5}}}
            self.send_response(status)
            self.send_header('Content-Type', 'text/event-stream' if status == 200 else 'application/json')
            self.end_headers()
            encoded = json.dumps(data)
            self.wfile.write(('data: ' + encoded + '\n\n' if status == 200 else encoded).encode())

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Upstream)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    config = replace(settings, base_url=f'http://127.0.0.1:{server.server_port}/v1',
                     api_key='', api_key_pool=make_pool(tmp_path), max_requests=None, max_output_tokens=None)
    payload = {'model': 'gpt-6-astra', 'store': False, 'input': [
        {'type': 'reasoning', 'encrypted_content': 'opaque-fixture'},
        {'type': 'function_call_output', 'call_id': 'already-executed', 'output': 'measured state'}]}
    try:
        with BudgetGateway(config) as gateway:
            def call():
                req = urllib.request.Request(gateway.url + '/responses', json.dumps(payload).encode())
                return urllib.request.urlopen(req, timeout=5)
            with pytest.raises(urllib.error.HTTPError) as error:
                call()
            assert error.value.code == 429
            error.value.close()
            assert gateway.pool.current()[0] == '2'
            with call() as reply:
                assert b'response.completed' in reply.read()
            assert [key[-1] for key, _ in received] == ['3', '2', '2']
            assert all(body == payload for _, body in received)
            assert gateway.requests == 3
            assert json.loads(gateway.pool.state_path.read_text())['usage_by_key']['2']['responses'] == 1
            assert all(secret not in '\n'.join(gateway.trace.records) for secret in gateway.pool.secrets)
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_cost_counts_cache_writes_and_reasoning_only_once():
    usage = {'input_tokens': 179946, 'input_tokens_details': {
        'cached_tokens': 150071, 'cache_write_tokens': 29851},
        'output_tokens': 1232, 'output_tokens_details': {'reasoning_tokens': 450}}
    assert usage_cost('gpt-6-astra', usage, {}, 'default') == pytest.approx(.5850485)
    assert usage_cost('another-model', usage, {}, 'default') is None
    trace = Tracer(('first-secret', 'second-secret'))
    trace.write('provider', 'fixture', 'first-secret second-secret')
    assert 'secret' not in trace.records[0]


@pytest.mark.parametrize('code,expected_key', [
    ('rate_limit_exceeded', '3'), ('credit_balance_exhausted', '2')])
def test_sse_errors_recover_without_rotating_rate_limited_accounts(tmp_path, settings, code, expected_key):
    config = replace(settings, api_key='', api_key_pool=make_pool(tmp_path))
    gateway = BudgetGateway(config)
    event = {'type': 'error', 'error': {'code': code, 'message': 'private-test-key-3'}}
    with pytest.raises(httpx.ReadError):
        gateway.process_stream_event('data: ' + json.dumps(event), {}, '3', 1)
    assert gateway.pool.current()[0] == expected_key
    assert 'private-test-key-3' not in '\n'.join(gateway.trace.records)
    assert gateway.trace.redact('private-test-key-3') == '[REDACTED]'
