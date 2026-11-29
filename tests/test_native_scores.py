"""Private native grading survives closure without becoming Actor feedback."""
import json
import multiprocessing
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace

import numpy as np
import pytest

from devices import make_episode
from disproof_rua.client import request
from disproof_rua.runner import RunResult, collect_result
from disproof_rua.server import EpisodeResult, serve
from disproof_rua.types import NativeScore, TaskResult
from disproof_rua.utils import Tracer, public_value

@pytest.mark.parametrize('invalid', [True, float('nan'), float('inf'), -1., 101., np.array([20.]), None])
def test_score_schema_rejects_nonmeasurements(invalid):
    with pytest.raises(ValueError, match='score'):
        NativeScore(invalid, 'fixture')


def test_score_schema_and_legacy_results_round_trip():
    score = NativeScore(40., 'fixture.reward_manager', 'revision')
    original = RunResult({'id': 'case'}, episode=EpisodeResult('closed', False, 9, sim_steps=123,
                                                             native_score=score))
    encoded = json.loads(json.dumps(original.to_dict(), allow_nan=False))
    assert encoded['native_score'] == {
        'schema': 'native_score_0_100_v1', 'value': 40., 'scale': [0., 100.],
        'source': 'fixture.reward_manager', 'source_revision': 'revision'}
    assert RunResult.from_dict(encoded) == original
    assert EpisodeResult.from_dict({'status': 'closed', 'native_success': False, 'actions': 1}).native_score is None
    assert RunResult({'id': 'pre_actor'}).to_dict()['native_score'] is None
    with pytest.raises(ValueError, match='schema or scale'):
        NativeScore.from_dict({**score.to_dict(), 'scale': [0., 1.]})


@pytest.mark.parametrize('status', ['closed', 'horizon', 'action_limit'])
@pytest.mark.parametrize('compact', [False, True])
def test_episode_captures_partial_score_before_native_resources_close(case, adapter, monkeypatch, status, compact):
    session = make_episode(case, adapter)
    session.trace = Tracer(compact=compact)
    score = NativeScore(20., 'fixture.history', 'revision')
    seen = []

    def measure():
        assert not session.evaluator.closed
        seen.append(True)
        return TaskResult(False, truncated=status == 'horizon', native_score=score)

    monkeypatch.setattr(session.evaluator, 'evaluate', measure)
    if status == 'action_limit':
        session.max_actions = 0

    def require_flushed_measurement():
        assert not session.evaluator.closed
        event = next(json.loads(line) for line in session.trace.records
                     if json.loads(line)['kind'] == 'native_score')
        assert event['payload']['captured_before_cleanup']
        assert event['payload']['native_score']['value'] == 20.

    session.resources.callback(require_flushed_measurement)
    result = session.close(status)
    assert result.native_score == score
    assert result.status == status
    assert session.evaluator.closed and seen
    final = [json.loads(line) for line in session.trace.records if json.loads(line)['kind'] == 'episode']
    assert final[-1]['payload']['native_score']['value'] == 20.
    assert session.close().native_score == score


def test_missing_evaluator_score_stays_null(case, adapter):
    session = make_episode(case, adapter)
    assert session.close().native_score is None


def test_score_trace_failure_cannot_skip_native_cleanup(case, adapter, monkeypatch):
    session = make_episode(case, adapter)
    score = NativeScore(20., 'fixture')
    monkeypatch.setattr(session.evaluator, 'evaluate', lambda: TaskResult(False, native_score=score))
    original = session.trace.write

    def broken(source, kind, payload):
        if kind == 'native_score':
            raise BrokenPipeError('fixture lost score pipe')
        return original(source, kind, payload)

    monkeypatch.setattr(session.trace, 'write', broken)
    result = session.close()
    assert session.evaluator.closed and result.native_score == score
    assert result.status == 'error' and 'score pipe' in result.error


def test_invalid_grader_does_not_become_a_zero_score_or_valid_native_failure(case, adapter, monkeypatch):
    session = make_episode(case, adapter)

    def invalid():
        return TaskResult(False, native_score=NativeScore(float('nan'), 'fixture.invalid'))

    monkeypatch.setattr(session.evaluator, 'evaluate', invalid)
    result = session.close()
    assert result.status == 'error' and 'Native score' in result.error
    assert result.native_score is None and result.native_success is None


def test_hard_deadline_cannot_export_a_later_score_as_in_budget(tmp_path):
    trace = Tracer()
    score = NativeScore(100., 'fixture.late_measurement')
    trace.write('runtime', 'episode', EpisodeResult('native_success', True, 1,
                                                   native_score=score).to_dict())
    now = time.monotonic()
    session = SimpleNamespace(result=RunResult({'id': 'late'}), trace=trace,
        device_finished_s=now, deadline=now - 1, device_clock_domain=None,
        started=now - 2, output=tmp_path,
        settings=SimpleNamespace(case_timeout_s=1, codex_auth_file=None), close=lambda: None)
    result = collect_result(session)
    assert result.codex_status == 'case_timeout'
    assert result.native_success is None and result.native_score is None
    assert json.loads((tmp_path / 'result.json').read_text())['native_score'] is None


def test_actor_socket_cannot_read_native_score_even_by_requesting_close(case, adapter, tmp_path, monkeypatch):
    session = make_episode(case, adapter)
    score = NativeScore(50., 'fixture.private_grader', 'revision')
    monkeypatch.setattr(session.evaluator, 'evaluate', lambda: TaskResult(False, native_score=score))
    events = tmp_path / 'private-events.jsonl'
    with tempfile.TemporaryDirectory(prefix='uc-score-', dir='/tmp') as short, events.open('w') as stream:
        socket_path = Path(short) / 'device.sock'
        session.trace = Tracer(stream=stream)
        process = multiprocessing.get_context('fork').Process(target=serve, args=(session, socket_path))
        process.start()
        try:
            deadline = time.monotonic() + 5
            while not socket_path.exists() and process.is_alive() and time.monotonic() < deadline:
                time.sleep(.01)
            assert socket_path.exists()
            for command in ('connect', 'state'):
                reply = request(socket_path, command)
                assert 'native_score' not in json.dumps(public_value(reply))
                assert 'private_grader' not in json.dumps(public_value(reply))
            closed = request(socket_path, 'close')
            assert 'native_score' not in closed and closed['native_success'] is False
            process.join(5)
            assert process.exitcode == 0
        finally:
            if process.is_alive():
                process.terminate()
                process.join(5)
    episode = next(json.loads(line)['payload'] for line in events.read_text().splitlines()
                   if json.loads(line)['kind'] == 'episode')
    assert episode['native_score']['value'] == 50.
