from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import http.server
import threading
import time
import urllib.error
import urllib.request

import httpx
import pytest

from disproof_rua.codex.budget import BudgetExceeded, BudgetGateway
from disproof_rua.utils import Tracer


def records(trace, kind):
    entries = [json.loads(line) for line in trace.records]
    return [entry for entry in entries if entry["kind"] == kind]


def test_disabled_provider_cannot_start_gateway(tmp_path, settings):
    with pytest.raises(RuntimeError, match="provider is disabled"):
        BudgetGateway(replace(settings, enabled=False))


def test_request_limit_is_atomic_and_resets_for_each_run(tmp_path, settings):
    settings = replace(settings, max_requests=5)
    (tmp_path / "first").mkdir()
    (tmp_path / "second").mkdir()
    with BudgetGateway(settings) as gateway:
        def attempt(_):
            try:
                return gateway.reserve_request()
            except BudgetExceeded:
                return None
        with ThreadPoolExecutor(max_workers=8) as pool:
            admitted = [value for value in pool.map(attempt, range(20)) if value is not None]
        assert sorted(admitted) == [1, 2, 3, 4, 5]
        assert gateway.requests == 5
    with BudgetGateway(settings) as fresh:
        assert fresh.requests == 0 and fresh.reserve_request() == 1
    assert records(gateway.trace, "summary")[0]["payload"]["requests"] == 5
    assert records(fresh.trace, "summary")[0]["payload"]["requests"] == 1


def test_failed_provider_request_consumes_the_run_budget(tmp_path, monkeypatch, settings):
    attempts = []

    def unavailable(*args, **kwargs):
        attempts.append(True)
        time.sleep(.05)
        raise httpx.ConnectError("fixture provider unavailable")

    monkeypatch.setattr(httpx.Client, "stream", unavailable)
    settings = replace(settings, max_requests=1)
    payload = {"model": "test", "tools": [{"type": "function", "name": "exec_command"}],
               "input": [{"role": "developer", "content": "policy"}]}
    with BudgetGateway(settings) as gateway:
        for status in (502, 429):
            request = urllib.request.Request(gateway.url + "/responses", data=json.dumps(payload).encode(),
                                             headers={"Content-Type": "application/json"})
            with pytest.raises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(request, timeout=10)
            assert error.value.code == status
            error.value.close()
        assert len(attempts) == gateway.requests == 1
        assert gateway.model_time_s >= .05
        assert any(reason.startswith("Request budget reached: case=1/1") for reason in gateway.rejections)
    error = records(gateway.trace, "transport_error")[0]["payload"]
    assert "ConnectError" in error["error"]["message"]
    assert error["error"]["code"] == "provider_transport_error"


def test_closing_gateway_cancels_inflight_client_and_stops_late_trace_writes(tmp_path, settings):
    started, release = threading.Event(), threading.Event()
    class Upstream(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args): pass
        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            self.send_response(200)
            self.end_headers()
            started.set()
            release.wait(5)
            try:
                self.wfile.write(b'data: late response\n\n')
            except OSError:
                pass
    upstream = http.server.HTTPServer(('127.0.0.1', 0), Upstream)
    thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    thread.start()
    settings = replace(settings, base_url=f'http://127.0.0.1:{upstream.server_address[1]}/v1')
    def consume(url):
        try:
            req = urllib.request.Request(url + '/responses', data=b'{"model":"test"}')
            with urllib.request.urlopen(req, timeout=5) as response:
                response.read()
        except (OSError, ValueError):
            pass
    try:
        with BudgetGateway(settings) as gateway:
            consumer = threading.Thread(target=consume, args=(gateway.url,), daemon=True)
            consumer.start()
            assert started.wait(3)
            clients = list(gateway._clients)
            assert len(clients) == 1
        assert all(client.is_closed for client in clients)
        elapsed = gateway.model_time_s
        assert elapsed > 0
        trace = list(gateway.trace.records)
        assert not (tmp_path / 'trace.jsonl').exists()
        release.set()
        consumer.join(timeout=3)
        assert not consumer.is_alive()
        assert gateway.trace.records == trace
        assert gateway.model_time_s == elapsed  # A late handler must not count the cancelled request twice.
    finally:
        release.set()
        upstream.shutdown()
        upstream.server_close()
        thread.join()


@pytest.mark.parametrize("compacting", [False, True])
def test_gateway_preserves_requests_and_budgets_compaction(tmp_path, settings, compacting):
    received = []

    class Upstream(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            received.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Retry-After", "3")
            self.end_headers()
            time.sleep(.05)  # Response headers alone must not stop the request timer.
            self.wfile.write(b'{"status":"completed"}')

    upstream = http.server.HTTPServer(("127.0.0.1", 0), Upstream)
    thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    thread.start()
    settings = replace(settings, max_output_tokens=128,
                       base_url=f"http://127.0.0.1:{upstream.server_address[1]}/v1")
    (tmp_path / "logs").mkdir()
    payload = {"model": "test", "parallel_tool_calls": True,
               "tools": [{"type": "function", "name": "new_native_tool"}],
               "input": [{"role": "developer", "content": "native coding instructions"}]}
    if compacting:
        payload["tools"] = []
        payload["input"].append({"role": "user", "content": "Native compaction request"})
    try:
        with BudgetGateway(settings) as gateway:
            request = urllib.request.Request(gateway.url + "/responses", data=json.dumps(payload).encode(),
                                             headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(request, timeout=10) as response:
                assert response.headers["Retry-After"] == "3"
                assert json.load(response)["status"] == "completed"
        assert len(received) == gateway.requests == 1
        assert gateway.model_time_s >= .05
        assert received[0]["parallel_tool_calls"] is True
        assert received[0]["tools"] == payload["tools"]
        assert received[0]["input"] == payload["input"]
        assert received[0]["max_output_tokens"] == 128
        assert records(gateway.trace, "request")[0]["payload"] == {
            "model": "test", "max_output_tokens": 128, "path": "/v1/responses"}
        assert not records(gateway.trace, "outgoing_request") and not records(gateway.trace, "response_line")
        assert records(gateway.trace, "response_start")[0]["payload"] == {"status": 200}
        assert not (tmp_path / "logs/trace.jsonl").exists()
        gateway.trace.save(tmp_path / 'trace.jsonl')
        assert settings.api_key not in (tmp_path / 'trace.jsonl').read_text()
    finally:
        upstream.shutdown()
        upstream.server_close()
        thread.join()


def test_trace_preserves_native_events_and_redacts_nested_strings(tmp_path):
    trace = Tracer('secret"value')
    event = {"method": "item/completed", "params": {"item": {
        "id": "shell-1", "type": "commandExecution", "exitCode": 1}}}
    trace.write("app_server", "event", event)
    trace.write("provider", "request", {"input": 'text secret"value'}, request_id=9)
    events = records(trace, "event")
    assert events[0]["payload"] == event
    assert records(trace, "request")[0]["payload"]["input"] == "text [REDACTED]"
    assert list(tmp_path.iterdir()) == []
    trace.save(tmp_path / 'trace.jsonl')
    assert len((tmp_path / 'trace.jsonl').read_text().splitlines()) == 2


def test_timing_partition_clips_startup_shutdown_and_counts_overlap_once():
    trace = Tracer()
    for source, kind, intervals in (
        ('runtime', 'robotics_timing', [(15, 17), (13, 16), (1, 2)]),
        ('provider', 'request_timing', [(19, 22), (9, 12), (11, 14)]),
        ('harness', 'task_timing', [(10, 20)]),
    ):
        for start, end in intervals:
            trace.write(source, kind, {'started_s': start, 'ended_s': end})
    assert trace.timings() == {'task_time_s': 10, 'model_time_s': 5,
                              'robotics_time_s': 4, 'agent_tools_time_s': 2,
                              'model_robotics_overlap_s': 1}
    assert Tracer().timings() == {}
