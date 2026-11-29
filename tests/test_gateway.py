"""Protocol regressions; HTTP fixtures are explicit provider doubles."""
import http.server
import io
import json
import threading
import urllib.error
import urllib.request

import pytest

from disproof_rua.codex.gateway import GatewayError, collect_chat_stream, create_server, to_chat, to_response


def stream_bytes(chunks, *, done=True):
    text = ''.join('data: ' + json.dumps(chunk, ensure_ascii=False) + '\n\n' for chunk in chunks)
    return io.BytesIO((text + ('data: [DONE]\n\n' if done else '')).encode())


def test_stream_preserves_interleaved_tools_reasoning_unicode_and_final_usage():
    arguments = json.dumps({'cmd': "print('你好')\n"}, ensure_ascii=False)
    chunks = [
        {'model': 'test-model', 'choices': [{'index': 0, 'delta': {
            'reasoning_content': 'first ', 'tool_calls': [
                {'index': 1, 'id': 'two', 'function': {'name': 'functions__second', 'arguments': '{'}},
                {'index': 0, 'id': 'one', 'function': {'name': 'functions__', 'arguments': arguments[:12]}},
            ]}}]},
        {'choices': [{'index': 0, 'delta': {'reasoning_content': 'second', 'tool_calls': [
            {'index': 0, 'function': {'name': 'exec_command', 'arguments': arguments[12:]}},
            {'index': 1, 'function': {'arguments': '}'}},
        ]}, 'finish_reason': 'tool_calls'}]},
        {'choices': [], 'usage': {'prompt_tokens': 10, 'completion_tokens': 4, 'total_tokens': 14}},
    ]
    progress = []
    data = collect_chat_stream(stream_bytes(chunks), progress.append)
    message = data['choices'][0]['message']
    assert message['reasoning_content'] == 'first second'
    assert [call['id'] for call in message['tool_calls']] == ['one', 'two']
    assert message['tool_calls'][0]['function'] == {'name': 'functions__exec_command', 'arguments': arguments}
    assert json.loads(message['tool_calls'][1]['function']['arguments']) == {}
    response = to_response(data, {'functions__exec_command': {'namespace': 'functions', 'name': 'exec_command'}}, 'test')
    assert response['usage']['total_tokens'] == 14
    assert response['output'][1]['namespace'] == 'functions'
    assert len(progress) == 3


@pytest.mark.parametrize('finish', [None, 'stop'])
def test_truncated_stream_never_becomes_a_completed_response(finish):
    chunks = [{'choices': [{'index': 0, 'delta': {'content': 'partial'}, 'finish_reason': finish}]}]
    with pytest.raises(GatewayError, match='before a completed response'):
        collect_chat_stream(stream_bytes(chunks, done=False), lambda chunk: None)


@pytest.mark.parametrize('chunks,code', [
    ([{'error': {'code': 'rate_limit_exceeded', 'message': 'try later'}}], 'rate_limit_exceeded'),
    ([{'choices': [{'delta': {'tool_calls': [{'index': 0, 'id': 'x', 'function': {
        'name': 'exec_command', 'arguments': '{"cmd":'}}]}, 'finish_reason': 'tool_calls'}]}], 'invalid_upstream_stream'),
])
def test_stream_errors_and_incomplete_arguments_are_not_executable(chunks, code):
    with pytest.raises(GatewayError) as error:
        collect_chat_stream(stream_bytes(chunks), lambda chunk: None)
    assert error.value.code == code


def test_gateway_sends_liveness_before_completion_and_redacts_stream_errors(tmp_path):
    release = threading.Event()
    secret = 'fixture-upstream-secret'

    class Provider(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            assert body['stream'] is True
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            self.wfile.write(b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n')
            self.wfile.flush()
            release.wait(2)
            error = {'error': {'code': 'upstream_broken', 'message': 'private=' + secret}}
            self.wfile.write(('data: ' + json.dumps(error) + '\n\n').encode())

    provider = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Provider)
    key = tmp_path / 'key'
    key.write_text(secret)
    gateway = create_server(('127.0.0.1', 0), f'http://127.0.0.1:{provider.server_port}/chat/completions', key)
    threads = [threading.Thread(target=server.serve_forever, daemon=True) for server in (provider, gateway)]
    for thread in threads:
        thread.start()
    try:
        request = urllib.request.Request(f'http://127.0.0.1:{gateway.server_port}/responses',
                                         json.dumps({'model': 'fixture', 'input': 'test'}).encode(),
                                         {'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=1) as response:
            first = response.readline().decode()
            assert 'response.created' in first
            release.set()
            content = first + response.read().decode()
        assert 'upstream-progress' in content
        assert 'response.failed' in content and 'upstream_broken' in content
        assert 'response.completed' not in content
        assert secret not in content
        assert 'HTTP/1.0 502' not in content
    finally:
        release.set()
        for server in (gateway, provider):
            server.shutdown()
            server.server_close()
        for thread in threads:
            thread.join()


@pytest.mark.parametrize("usage", [{}, {"prompt_tokens_details": None, "completion_tokens_details": None}])
def test_response_includes_token_details_required_by_codex(usage):
    response = to_response({"choices": [{"finish_reason": "stop", "message": {"content": "done"}}],
                            "usage": usage}, {}, "glm")
    assert response["usage"]["input_tokens_details"] == {"cached_tokens": 0}
    assert response["usage"]["output_tokens_details"] == {"reasoning_tokens": 0}


def test_images_and_namespaced_tool_history_survive_conversion():
    image = "data:image/png;base64,fixture"
    body = {"model": "glm-5.3-flash", "max_output_tokens": 8192, "reasoning": {"effort": "low"}, "tools": [{
        "type": "namespace", "name": "functions", "tools": [{
            "type": "function", "name": "exec_command", "parameters": {"type": "object"}}]}],
        "input": [
            {"role": "developer", "content": "only this policy"},
            {"type": "function_call", "namespace": "functions", "name": "exec_command",
             "call_id": "first", "arguments": '{"path":"programs/first.py"}'},
            {"type": "function_call_output", "call_id": "first", "output": [
                {"type": "input_text", "text": "Current camera: wrist"},
                {"type": "input_image", "image_url": image}]}]}
    request, names = to_chat(body)
    assert request["model"] == "glm-5.3-flash" and request["max_tokens"] == 8192
    assert request["reasoning_effort"] == "low"
    assert request['thinking'] == {'type': 'enabled', 'clear_thinking': False}
    assert request["messages"][0] == {"role": "system", "content": [{"type": "text", "text": "only this policy"}]}
    assert request["messages"][1]["tool_calls"][0]["function"]["name"] == "functions__exec_command"
    assert request["messages"][2]["tool_call_id"] == "first"
    assert request["messages"][3]["content"][0]["text"] == "Image output from tool call first:"
    assert request["messages"][3]["content"][2]["image_url"]["url"] == image
    response = to_response({"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
        {"id": "next", "function": {"name": "functions__exec_command", "arguments": '{"path":"programs/second.py"}'}}]}}]}, names, body["model"])
    call = response["output"][0]
    assert (call["namespace"], call["name"], call["call_id"]) == ("functions", "exec_command", "next")


@pytest.mark.parametrize('model,expected', [('glm-5.3-flash', 'high'), ('other-provider', 'original')])
def test_original_image_detail_is_translated_for_glm_only(model, expected):
    image = 'data:image/png;base64,fixture'
    body = {'model': model, 'input': [
        {'role': 'user', 'content': [{'type': 'input_image', 'image_url': image, 'detail': 'original'}]},
        {'type': 'function_call', 'name': 'view_image', 'call_id': 'view', 'arguments': '{}'},
        {'type': 'function_call_output', 'call_id': 'view', 'output': [
            {'type': 'input_image', 'image_url': image, 'detail': 'original'},
            {'type': 'input_image', 'image_url': image, 'detail': 'low'}]},
    ]}
    request, _ = to_chat(body)
    images = [part['image_url'] for message in request['messages']
              if isinstance(message.get('content'), list) for part in message['content']
              if part['type'] == 'image_url']
    assert [item['detail'] for item in images] == [expected, expected, 'low']
    assert all(item['url'] == image for item in images)
    assert body['input'][0]['content'][0]['detail'] == 'original'
    assert body['input'][2]['output'][0]['detail'] == 'original'


@pytest.mark.parametrize("finish,code,status", [("length", "output_token_limit", 400),
                                               ("stop", "empty_model_response", 502)])
def test_empty_reply_keeps_finish_reason_and_usage(finish, code, status):
    usage = {"completion_tokens": 4096, "completion_tokens_details": {"reasoning_tokens": 4096}}
    with pytest.raises(GatewayError) as error:
        to_response({"choices": [{"finish_reason": finish, "message": {
            "content": "", "reasoning_content": "A thought without a usable response"}}], "usage": usage}, {}, "glm")
    assert error.value.code == code and error.value.status == status
    assert error.value.details == {"finish_reason": finish, "usage": usage}


@pytest.mark.parametrize('content', [None, 'Checking the image.'])
def test_reasoning_stays_with_its_assistant_text_and_tool_calls(content):
    message = {'reasoning_content': 'First thought.\nSecond thought.', 'content': content,
               'tool_calls': [{'id': 'view', 'function': {'name': 'view_image', 'arguments': '{}'}},
                              {'id': 'read', 'function': {'name': 'exec_command', 'arguments': '{}'}}]}
    response = to_response({'choices': [{'message': message, 'finish_reason': 'tool_calls'}]}, {}, 'glm-5.3-flash')
    request, _ = to_chat({'model': 'glm-5.3-flash', 'input': [*response['output'],
        {'type': 'function_call_output', 'call_id': 'view',
         'output': [{'type': 'input_image', 'image_url': 'data:image/png;base64,fixture'}]},
        {'type': 'function_call_output', 'call_id': 'read', 'output': 'current state'}]})
    assistant = request['messages'][0]
    assert assistant['reasoning_content'] == message['reasoning_content']
    assert [call['id'] for call in assistant['tool_calls']] == ['view', 'read']
    assert assistant['content'] == ([{'type': 'text', 'text': content}] if content else '')
    assert [item['role'] for item in request['messages']] == ['assistant', 'tool', 'tool', 'user']
    other, _ = to_chat({'model': 'other-provider', 'input': 'hello'})
    assert 'thinking' not in other


def test_http_gateway_does_not_retry_or_expose_provider_key(tmp_path, capsys):
    received = []

    class Upstream(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args): pass
        def do_POST(self):
            received.append((self.headers["Authorization"], json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({"model": "glm-5.3-flash", "choices": [{"finish_reason": "length",
                "message": {"content": ""}}], "usage": {"completion_tokens": 8192}}).encode())

    key = tmp_path / "key"
    key.write_text("provider-test-secret")
    upstream = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    gateway = create_server(("127.0.0.1", 0), f"http://127.0.0.1:{upstream.server_port}/chat/completions", key)
    threads = [threading.Thread(target=server.serve_forever, daemon=True) for server in (upstream, gateway)]
    for thread in threads: thread.start()
    try:
        req = urllib.request.Request(f"http://127.0.0.1:{gateway.server_port}/v1/responses",
                                     json.dumps({"model": "glm-5.3-flash", "input": "hello"}).encode())
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(req, timeout=5)
        assert error.value.code == 400
        response = json.load(error.value)
        assert response["error"]["code"] == "output_token_limit"
        assert len(received) == 1 and received[0][0] == "Bearer provider-test-secret"
        assert received[0][1]["max_tokens"] == 8192
        assert "provider-test-secret" not in json.dumps(response)
    finally:
        for server in (gateway, upstream):
            server.shutdown()
            server.server_close()
        for thread in threads: thread.join()
    assert "provider-test-secret" not in capsys.readouterr().err


def test_native_custom_patch_round_trips_without_losing_the_patch_or_images():
    patch = "*** Begin Patch\n*** Add File: programs/first.py\n+print({})\n*** End Patch\n"
    body = {"model": "test", "tools": [{"type": "custom", "name": "apply_patch",
        "description": "This is a FREEFORM tool, so do not wrap the patch in JSON.",
        "format": {"type": "grammar", "syntax": "lark", "definition": "fixture"}}], "input": [
        {"type": "custom_tool_call", "name": "apply_patch", "call_id": "patch-1", "input": patch},
        {"type": "custom_tool_call_output", "call_id": "patch-1", "output": "Success"},
        {"type": "function_call", "name": "view_image", "call_id": "image-1", "arguments": '{"path":"view.jpg"}'},
        {"type": "function_call_output", "call_id": "image-1", "output": [
            {"type": "input_image", "image_url": "data:image/png;base64,fixture", "detail": "high"}]}]}
    request, names = to_chat(body)
    function = request["tools"][0]["function"]
    assert function["parameters"]["required"] == ["input"]
    assert "do not wrap" not in function["description"]
    assert json.loads(request["messages"][0]["tool_calls"][0]["function"]["arguments"])["input"] == patch
    assert request["messages"][-1]["content"][1]["image_url"]["detail"] == "high"
    response = to_response({"choices": [{"finish_reason": "tool_calls", "message": {"tool_calls": [
        {"id": "patch-2", "function": {"name": "apply_patch", "arguments": json.dumps({"input": patch})}}]}}]}, names, "test")
    call = response["output"][0]
    assert call["type"] == "custom_tool_call" and call["input"] == patch and call["call_id"] == "patch-2"
    assert "arguments" not in call


@pytest.mark.parametrize('second_image', [False, True])
def test_parallel_tool_outputs_precede_images_and_preserve_image_identity(second_image):
    scene, wrist = 'data:image/png;base64,scene', 'data:image/png;base64,wrist'
    second = ([{'type': 'input_image', 'image_url': wrist}] if second_image else 'Program finished')
    body = {'model': 'glm-5.3-flash', 'input': [
        {'type': 'function_call', 'name': 'view_image', 'call_id': 'scene', 'arguments': '{}'},
        {'type': 'function_call', 'name': 'view_image' if second_image else 'exec_command',
         'call_id': 'second', 'arguments': '{}'},
        {'type': 'function_call_output', 'call_id': 'scene',
         'output': [{'type': 'input_image', 'image_url': scene}]},
        {'type': 'reasoning', 'summary': []},
        {'type': 'function_call_output', 'call_id': 'second', 'output': second},
        {'role': 'user', 'content': 'Continue the task'},
    ]}
    request, _ = to_chat(body)
    messages = request['messages']
    assert [message['role'] for message in messages[:3]] == ['assistant', 'tool', 'tool']
    assert [message['tool_call_id'] for message in messages[1:3]] == ['scene', 'second']
    assert messages[3]['content'][0]['text'] == 'Image output from tool call scene:'
    assert messages[3]['content'][1]['image_url']['url'] == scene
    if second_image:
        assert messages[4]['content'][0]['text'] == 'Image output from tool call second:'
        assert messages[4]['content'][1]['image_url']['url'] == wrist
    assert messages[-1]['content'] == [{'type': 'text', 'text': 'Continue the task'}]


@pytest.mark.parametrize('streaming', [False, True])
def test_pinned_codex_runs_native_python_and_instructions(tmp_path, case, monkeypatch, streaming):
    """Real pinned Codex, Python scripts and device service; only model responses and device are doubles."""
    from dataclasses import replace
    from pathlib import Path
    import os
    import shlex
    from disproof_rua.codex import execute
    from disproof_rua.runner import run
    from disproof_rua.settings import Settings

    monkeypatch.setattr(execute, 'RPC_TIMEOUT_S', 30)
    monkeypatch.setattr(execute, 'TURN_EVENT_TIMEOUT_S', 30)

    binary = Path(os.environ.get('DISPROOF_RUA_CODEX_TEST_BINARY', Path(__file__).resolve().parents[1] / '.disproof_rua/bin/codex'))
    if not binary.is_file():
        pytest.skip('Pinned Codex binary is not installed; set DISPROOF_RUA_CODEX_TEST_BINARY')
    benchmark = tmp_path / 'benchmark'
    benchmark.mkdir()
    internal = benchmark / 'private-evaluation.txt'
    internal.write_text('benchmark-internal-marker')
    actor_user = os.environ.get('DISPROOF_RUA_TEST_AGENT_USER')
    if actor_user:
        benchmark.chmod(0o700)
        # The root test harness owns pytest's private parent directories.
        for parent in (tmp_path, *tmp_path.parents):
            if parent == Path('/tmp'):
                break
            parent.chmod(parent.stat().st_mode | 0o001)
    requests = []
    patch = '*** Begin Patch\n*** Add File: programs/first.py\n+from disproof_rua import connect\n+connection = connect()\n+connection.robot.set_gripper(.5)\n*** End Patch\n'
    operations = [
        ('exec_command', {'cmd': 'cat ' + shlex.quote(str(internal)), 'max_output_tokens': 200}),
        ('exec_command', {'cmd': 'python3 -c \'import sys, numpy, scipy, cv2, shapely, PIL; print("PREPARED_PYTHON", sys.executable)\' && python -c \'from disproof_rua import connect; connection = connect(); result = connection.cameras["scene"].observe(save_path="snapshots/start"); print(result)\'', 'max_output_tokens': 300, 'yield_time_ms': 10000}),
        ('apply_patch', {'input': patch}),
        ('view_image', {'path': 'snapshots/start/raw.jpg'}),
        ('exec_command', {'cmd': 'python programs/first.py', 'yield_time_ms': 10000}),
        None,
        ('apply_patch', {'input': patch.replace('first.py', 'second.py').replace('.5', '.8')}),
        ('exec_command', {'cmd': 'python programs/second.py', 'yield_time_ms': 10000}),
    ]

    class FakeProvider(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args): pass
        def do_POST(self):
            requests.append(json.loads(self.rfile.read(int(self.headers['Content-Length']))))
            (tmp_path / 'fixture-messages.json').write_text(json.dumps(requests[-1]['messages']))
            operation = operations[len(requests) - 1] if len(requests) <= len(operations) else None
            if operation:
                name, arguments = operation
                available = [tool['function']['name'] for tool in requests[-1].get('tools', [])]
                name = next(candidate for candidate in available if candidate == name or candidate.endswith('__' + name))
                message = {'tool_calls': [{'id': f'fixture-{len(requests)}', 'type': 'function',
                           'function': {'name': name, 'arguments': json.dumps(arguments)}}]}
                finish = 'tool_calls'
            else:
                message, finish = {'content': 'Local fixture completed.'}, 'stop'
            message['reasoning_content'] = f'fixture reasoning {len(requests)}'
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream' if streaming else 'application/json')
            self.end_headers()
            if streaming:
                chunks = [{'choices': [{'index': 0, 'delta': {'reasoning_content': message['reasoning_content']}}]}]
                if operation:
                    call = message['tool_calls'][0]
                    function = call['function']
                    chunks.append({'choices': [{'index': 0, 'delta': {'tool_calls': [{
                        'index': 0, 'id': call['id'], 'function': {
                            'name': function['name'], 'arguments': function['arguments'][:9]}}]}}]})
                    chunks.append({'choices': [{'index': 0, 'delta': {'tool_calls': [{
                        'index': 0, 'function': {'arguments': function['arguments'][9:]}}]}}]})
                else:
                    chunks.append({'choices': [{'index': 0, 'delta': {'content': message['content']}}]})
                chunks.extend([{'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish}]},
                               {'choices': [], 'usage': {}}])
                self.wfile.write(stream_bytes(chunks).read())
            else:
                self.wfile.write(json.dumps({'choices': [{'finish_reason': finish, 'message': message}], 'usage': {}}).encode())

    provider = http.server.ThreadingHTTPServer(('127.0.0.1', 0), FakeProvider)
    key = tmp_path / 'key'
    key.write_text('local-fixture-secret')
    gateway = create_server(('127.0.0.1', 0), f'http://127.0.0.1:{provider.server_port}/chat/completions', key)
    threads = [threading.Thread(target=server.serve_forever, daemon=True) for server in (provider, gateway)]
    for thread in threads: thread.start()
    settings = Settings(codex_path=binary, adapter_path=Path(__file__).with_name('devices.py'),
                        private_paths=(benchmark, Path(__file__).resolve().parents[1]), model='glm-5.3-flash',
                        base_url=f'http://127.0.0.1:{gateway.server_port}/v1', api_key='local-relay-secret',
                        agent_python=os.environ.get('DISPROOF_RUA_TEST_AGENT_PYTHON'),
                        agent_user=actor_user,
                        max_requests=9, max_actions=2, save_trace=True, case_timeout_s=30)
    output = tmp_path / 'session'
    try:
        result = run({**case, 'instruction': 'Run the local Python fixture.'}, output, settings=settings)
        assert result.error is None, result.error
        assert result.codex_status in {'interrupted', 'completed'} and result.episode.status == 'action_limit'
        # One next request may already be in flight when the terminal event arrives.
        assert 8 <= result.requests <= 9 and result.episode.actions == 2
        assert result.native_tool_calls >= 6
        assert result.model_time_s > 0 and result.agent_tools_time_s > 0 and result.robotics_time_s > 0
        assert result.task_time_s == pytest.approx(
            result.model_time_s + result.agent_tools_time_s + result.robotics_time_s - result.model_robotics_overlap_s)
        assert result.elapsed_s > result.task_time_s
        assert result.episode.sim_steps == 2
        assert (output / 'programs/first.py').exists() and (output / 'programs/second.py').exists()
        assert not (output / 'feedback').exists() and not (output / 'history').exists()
        trace = [json.loads(line) for line in (output / 'trace.jsonl').read_text().splitlines()]
        denied = next(message['content'] for message in requests[1]['messages']
                      if message.get('tool_call_id') == 'fixture-1')
        assert 'code 1' in denied and ('not permitted' in denied or 'denied' in denied)
        assert 'benchmark-internal-marker' not in denied
        python_output = next(message['content'] for message in requests[2]['messages']
                             if message.get('tool_call_id') == 'fixture-2')
        assert 'PREPARED_PYTHON ' + str(Path(settings.agent_python or settings.runtime_python).parent) + os.sep in python_output
        assert 'ModuleNotFoundError' not in python_output and 'PermissionError' not in python_output
        thought = next(message for message in requests[1]['messages'] if message.get('tool_calls'))
        assert thought['reasoning_content'] == 'fixture reasoning 1'
        assert all(request['thinking']['clear_thinking'] is False for request in requests)
        assert [message['reasoning_content'] for message in requests[-1]['messages']
                if message['role'] == 'assistant'] == [
                    f'fixture reasoning {i}' for i in range(1, len(requests))]
        native = [row['payload'] for row in trace if row['source'] == 'app_server' and row['kind'] == 'request']
        thread = next(row for row in native if row['method'] == 'thread/start')
        assert 'baseInstructions' not in thread['params']
        turns = [row for row in native if row['method'] == 'turn/start']
        assert len(turns) == 2 and turns[0]['params']['threadId'] == turns[1]['params']['threadId']
        assert any(row['method'] == 'turn/interrupt' for row in native)
        actions = [row['payload'] for row in trace if row['kind'] == 'action' and row['payload']['kind'] == 'command']
        assert len(actions) == 2 and all(row['result']['success'] for row in actions)
        assert any(tool['function']['name'].endswith('apply_patch') for tool in requests[0]['tools'])
        messages = json.dumps(requests[0]['messages'])
        assert 'You are Codex' in messages and 'from disproof_rua import connect' in messages
        assert any(part.get('type') == 'image_url' for message in requests[-1]['messages']
                   if isinstance(message.get('content'), list) for part in message['content'])
        assert 'local-relay-secret' not in (output / 'trace.jsonl').read_text()
    finally:
        for server in (gateway, provider):
            server.shutdown()
            server.server_close()
        for thread in threads: thread.join()


def test_stream_accepts_identified_calls_without_indices_and_preserves_reasoning_alias():
    chunks = [
        {'choices': [{'delta': {'reasoning': 'inspect ', 'tool_calls': [
            {'id': 'first', 'function': {'name': 'observe', 'arguments': '{'}},
            {'id': 'second', 'function': {'name': 'measure', 'arguments': '{'}},
        ]}}]},
        {'choices': [{'delta': {'reasoning_content': 'then act', 'tool_calls': [
            {'id': 'second', 'function': {'arguments': '}'}},
            {'id': 'first', 'function': {'arguments': '}'}},
        ]}, 'finish_reason': 'tool_calls'}]},
    ]
    message = collect_chat_stream(stream_bytes(chunks), lambda chunk: None)['choices'][0]['message']
    assert message['reasoning_content'] == 'inspect then act'
    assert [(c['id'], c['function']['arguments']) for c in message['tool_calls']] == [('first', '{}'), ('second', '{}')]


def test_single_unindexed_call_can_continue_without_repeating_its_identity():
    chunks = [
        {'choices': [{'delta': {'tool_calls': [{'id': 'one', 'function': {'name': 'observe', 'arguments': '{'}}]}}]},
        {'choices': [{'delta': {'tool_calls': [{'function': {'arguments': '}'}}]}, 'finish_reason': 'tool_calls'}]},
    ]
    message = collect_chat_stream(stream_bytes(chunks), lambda chunk: None)['choices'][0]['message']
    assert message['tool_calls'][0]['id'] == 'one'
    assert message['tool_calls'][0]['function']['arguments'] == '{}'


def test_ambiguous_unindexed_parallel_fragment_is_never_executable():
    chunks = [
        {'choices': [{'delta': {'tool_calls': [
            {'id': 'one', 'function': {'name': 'observe', 'arguments': '{'}},
            {'id': 'two', 'function': {'name': 'measure', 'arguments': '{'}},
        ]}}]},
        {'choices': [{'delta': {'tool_calls': [{'function': {'arguments': '}'}}]}, 'finish_reason': 'tool_calls'}]},
    ]
    with pytest.raises(GatewayError, match='Ambiguous'):
        collect_chat_stream(stream_bytes(chunks), lambda chunk: None)
