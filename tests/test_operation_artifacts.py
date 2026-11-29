"""Prepared public values survive script boundaries without another inference."""
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import warnings

import numpy as np
import pytest

from disproof_rua.robot import artifacts
from disproof_rua.types import Object, Pose, Region, Result
from disproof_rua.utils import public_value
from test_camera import scene
from test_grasp_proposals import robot_and_proposal


@pytest.fixture
def context(monkeypatch):
    value = {'session': '/tmp/owned-session.sock', 'controls': 0}
    monkeypatch.setattr(artifacts, '_session_context', lambda: dict(value))
    return value


def test_public_operation_inputs_round_trip_without_losing_sdk_types(tmp_path, context):
    body = Object(measurement=Region(7, Pose((.1, .2, .3), (0., 0., 0., 1.)), (.02, .03, .04)))
    value = {'carried': body, 'target': body.pose, 'via': [body.pose], 'pair': (.3, .4),
             'margin': np.float32(.02), 'attempts': np.int64(3)}
    path = tmp_path / 'transfer.json'
    artifacts.save_artifact(path, value)
    loaded = artifacts.load_artifact(path)
    assert isinstance(loaded['carried'], Object)
    assert isinstance(loaded['carried'].measurement, Region)
    assert isinstance(loaded['target'], Pose) and isinstance(loaded['pair'], tuple)
    assert public_value(loaded) == public_value(value)


def test_saved_values_load_in_an_independent_python_process(tmp_path, context):
    path = tmp_path / 'operation.json'
    artifacts.save_artifact(path, {'goal': Pose((.1, .2, .3), (0., 0., 0., 1.))})
    program = '''from disproof_rua.robot import artifacts
from disproof_rua.types import Pose
import sys
artifacts._session_context=lambda: {'session':'/tmp/owned-session.sock','controls':0}
data=artifacts.load_artifact(sys.argv[1])
assert isinstance(data['goal'], Pose)
assert tuple(data['goal'].position)==(.1,.2,.3)
print('typed goal restored')
'''
    environment = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / 'src'))
    result = subprocess.run([sys.executable, '-c', program, str(path)], env=environment,
                            capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert 'typed goal restored' in result.stdout


def test_an_existing_batch_cannot_be_replaced(tmp_path, context):
    path = tmp_path / 'batch.json'
    artifacts.save_artifact(path, {'choice': 1})
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        artifacts.save_artifact(path, {'choice': 2})
    assert path.read_bytes() == before


def test_session_mismatch_is_rejected_and_control_changes_warn(tmp_path, context):
    path = tmp_path / 'input.json'
    value = Pose((.1, .2, .3), (0., 0., 0., 1.))
    artifacts.save_artifact(path, value)
    context['controls'] = 1
    with pytest.warns(UserWarning, match='physical control command was issued'):
        assert artifacts.load_artifact(path) == value
    context['session'] = '/tmp/other-session.sock'
    with pytest.raises(ValueError, match='another session'):
        artifacts.load_artifact(path)


def test_candidate_saving_preserves_both_sources_and_all_distinct_options(tmp_path, context):
    robot, device, _, _ = robot_and_proposal()
    frame = scene(sequence=7)
    mask = np.zeros(frame.rgb.shape[:2], dtype=bool)
    mask[20:36, 16:32] = True
    path = tmp_path / 'grasps.json'
    options = robot.propose_grasps(frame, (150., 180., 350., 400.), mask=mask,
                                  max_candidates=None, save_path=path)
    loaded = artifacts.load_artifact(path)
    assert {c['source'] for c in options['candidates']} == {'geometry', 'graspgenx'}
    assert public_value(loaded) == public_value(options)
    assert len({c['candidate_id'] for c in loaded['candidates']}) == len(options['candidates'])
    assert len(device.inputs) == 1 and device.commands == []
    for candidate in options['candidates']:
        item = artifacts.load_grasp_candidate(path, candidate['candidate_id'])
        assert item['target'] == candidate['target'] and item['pregrasp'] == candidate['pregrasp']
        assert item['score_kind'] == candidate['score_kind']
    assert len(device.inputs) == 1  # Reads never rerun either candidate generator.
    with pytest.raises(FileExistsError):
        robot.propose_grasps(frame, (150., 180., 350., 400.), mask=mask, save_path=path)
    assert len(device.inputs) == 1  # Reject reused paths before another inference.


def test_restored_candidate_executes_the_same_existing_grasp_contract(tmp_path, context):
    first, direct_device, _, candidate = robot_and_proposal()
    saved, saved_device, _, _ = robot_and_proposal()
    candidate.update(candidate_id='C0', opening=1., source='graspgenx', score_kind='model_confidence')
    original = deepcopy(candidate)
    path = tmp_path / 'chosen.json'
    artifacts.save_artifact(path, {'candidates': [candidate]}, kind='grasp_proposals')
    restored = artifacts.load_grasp_candidate(path, 'C0')
    assert first.grasp_proposal(original).success
    assert saved.grasp_proposal(restored).success
    assert direct_device.commands == saved_device.commands
    assert saved_device.inputs == []
    usage = [json.loads(line) for line in path.with_suffix('.json.artifact-usage.jsonl').read_text().splitlines()]
    assert [row['operation'] for row in usage] == ['save', 'load', 'select', 'execute']


def test_bad_format_and_unknown_candidate_do_not_execute_anything(tmp_path, context):
    path = tmp_path / 'invalid.json'
    path.write_text('{"format":"unknown"}')
    with pytest.raises(ValueError, match='format'):
        artifacts.load_artifact(path)
    path.unlink()
    artifacts.save_artifact(path, {'candidates': []}, kind='grasp_proposals')
    with pytest.raises(ValueError, match='Expected one'):
        artifacts.load_grasp_candidate(path, 'C999')


def saved_choice(tmp_path):
    _, _, _, candidate = robot_and_proposal()
    candidate.update(candidate_id='C0', opening=1.)
    path = tmp_path / 'candidates.json'
    artifacts.save_artifact(path, {'candidates': [candidate]}, kind='grasp_proposals')
    return path, artifacts.load_grasp_candidate(path, 'C0')


def test_history_retains_results_but_only_displays_a_compact_latest_summary(tmp_path, context):
    path, candidate = saved_choice(tmp_path)
    request = {'targets': [candidate['target']], 'opening': 1.}
    for _ in range(20):
        artifacts.record_candidate_result(candidate, 'check',
            {'status': 'not_found', 'stages': [{'reason': 'ik_search'}]}, inputs=request)
    history = artifacts.load_grasp_candidate(path, 'C0')['history']
    assert 'not_found' in history and 'ik_search' in history and 'count=20' in history
    assert 'later physical control' not in history and len(history) < 250
    context['controls'] += 1
    artifacts.record_candidate_result(candidate, 'execute',
        Result('failure', 'Grasp approach stopped: measured arrival incomplete'), inputs=request)
    history = artifacts.load_grasp_candidate(path, 'C0')['history']
    assert 'not_found' in history and 'approach stopped' in history
    assert 'later physical control issued' in history
    assert len(history.splitlines()) <= 3 and len(history) < 500
    # A new check is not blocked by an earlier failure; old receipts remain.
    artifacts.record_candidate_result(candidate, 'check', {'status': 'found'}, inputs=request)
    history = artifacts.load_grasp_candidate(path, 'C0')['history']
    assert 'Last check' in history and 'found' in history and 'not_found' not in history
    assert 'approach stopped' in history
    records = path.with_suffix('.json.artifact-usage.jsonl').read_text()
    assert 'ik_search' in records


def test_route_opening_and_control_context_do_not_merge_distinct_checks(tmp_path, context):
    path, candidate = saved_choice(tmp_path)
    for request in [{'targets': [candidate['target']], 'opening': 1.},
                    {'targets': [candidate['pregrasp'], candidate['target']], 'opening': 1.},
                    {'targets': [candidate['target']], 'opening': .5}]:
        artifacts.record_candidate_result(candidate, 'check', {'status': 'found'}, inputs=request)
    events = [json.loads(line) for line in path.with_suffix('.json.artifact-usage.jsonl').read_text().splitlines()]
    checks = [event for event in events if event['operation'] == 'check']
    assert len({event['query'] for event in checks}) == 3
    assert 'count=1' in artifacts.load_grasp_candidate(path, 'C0')['history']
    context['controls'] += 1
    artifacts.record_candidate_result(candidate, 'check', {'status': 'found'}, inputs=request)
    assert 'count=1' in artifacts.load_grasp_candidate(path, 'C0')['history']


def test_batch_loading_does_not_trigger_observation_inference_or_control(tmp_path, context, monkeypatch):
    robot, device, _, candidate = robot_and_proposal()
    path = tmp_path / 'candidates.json'
    artifacts.save_artifact(path, {'candidates': [dict(candidate, candidate_id=name)
        for name in ['C0', 'C1']]}, kind='grasp_proposals')
    reads = []
    def current_context():
        reads.append(dict(context))
        return dict(context)
    monkeypatch.setattr(artifacts, '_session_context', current_context)
    context['controls'] = 1
    with warnings.catch_warnings(record=True) as emitted:
        candidates = artifacts.load_grasp_candidates(path)
    assert not emitted and len(reads) == 1
    assert [item['candidate_id'] for item in candidates] == ['C0', 'C1']
    assert all('state may differ' in item['history'] for item in candidates)
    assert device.commands == [] and device.inputs == []
    events = [json.loads(line)['operation'] for line in path.with_suffix('.json.artifact-usage.jsonl').read_text().splitlines()]
    assert events == ['save', 'load']


def test_history_recording_fault_cannot_replace_physical_feedback(tmp_path, context, monkeypatch):
    path, candidate = saved_choice(tmp_path)
    def unavailable():
        raise RuntimeError('state unavailable')
    monkeypatch.setattr(artifacts, '_session_context', unavailable)
    artifacts.record_candidate_result(candidate, 'execute', Result('failure', 'Partial motion'), inputs={})
    monkeypatch.setattr(artifacts, '_session_context', lambda: dict(context))
    history = artifacts.load_grasp_candidate(path, 'C0')['history']
    assert 'Partial motion' in history and 'context unavailable' in history
