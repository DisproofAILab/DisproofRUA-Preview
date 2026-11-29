"""Saved camera observations support offline, reproducible multi-view estimates."""
import json

import pytest

from tools.scene_audit import materialize
from disproof_rua.camera import SceneMemory


def save_observation(root, sequence, camera, centre_x, *, depth=False):
    path = root / 'snapshots' / str(sequence) / 'observation.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'id': camera, 'frame': {
        'sequence': sequence, 'width': 100, 'height': 100, 'depth': depth,
        'intrinsics': [[100, 0, 50], [0, 100, 50], [0, 0, 1]],
        'world_from_camera': [[1, 0, 0, centre_x], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    }}))
    return path


def test_labels_can_refer_to_older_frames_and_measure_named_landmarks(tmp_path):
    first = save_observation(tmp_path, 0, 'head', 0.)
    second = save_observation(tmp_path, 1, 'wrist', .1, depth=True)
    newer = save_observation(tmp_path, 2, 'wrist', .1)
    directory = tmp_path / 'scene_memory'
    memory = SceneMemory(directory)
    assert memory.get('cup') is None and not directory.exists()

    memory.label(newer, {'cup': {'left': (40, 50), 'right': (60, 50)}}, expected_sequence=2)
    assert memory.measure('cup', 'left', 'right') is None
    memory.label(second, {'cup': {'left': (39, 50), 'right': (59, 50)}}, expected_sequence=1)
    memory.label(first, {'cup': {'left': (50, 50), 'right': (70, 50)}}, expected_sequence=0)

    reopened = SceneMemory(directory)
    cup = reopened.get('cup')
    assert cup['landmarks']['left']['estimate']['position_m'] == pytest.approx([0., 0., 1.])
    assert reopened.measure('cup', 'left', 'right') == pytest.approx(.2)
    frames = cup['landmarks']['left']['contributing_frames']
    assert [(frame['camera'], frame['sequence'], frame['label_revision']) for frame in frames] == [
        ('head', 0, 3), ('wrist', 2, 1)]
    assert (directory / frames[0]['observation']).resolve() == first
    assert [path.name for path in directory.iterdir()] == ['events.jsonl']


def test_mark_moved_invalidates_only_the_named_object_and_rejects_stale_frames(tmp_path):
    first = save_observation(tmp_path, 0, 'head', 0.)
    second = save_observation(tmp_path, 1, 'wrist', .1)
    after = save_observation(tmp_path, 2, 'head', 0.)
    memory = SceneMemory(tmp_path / 'scene_memory')
    memory.label(first, {'cup': {'rim': [50, 50]}, 'plate': {'edge': [50, 50]}}, expected_sequence=0)
    memory.label(second, {'cup': {'rim': [40, 50]}, 'plate': {'edge': [40, 50]}}, expected_sequence=1)
    with pytest.raises(ValueError, match='cutoff predates'):
        memory.mark_moved('cup', after_sequence=0)
    memory.mark_moved('cup', after_sequence=1)
    assert memory.get('cup') == {'epoch': 1, 'landmarks': {}}
    assert memory.get('plate')['landmarks']['edge']['estimate']['position_m'] == pytest.approx([0., 0., 1.])

    original = memory.journal.read_bytes()
    with pytest.raises(ValueError, match='Capture predates movement'):
        memory.label(second, {'cup': {'rim': [40, 50]}}, expected_sequence=1)
    assert memory.journal.read_bytes() == original
    memory.label(after, {'cup': {'rim': [55, 50]}}, expected_sequence=2)
    assert memory.get('cup')['landmarks']['rim']['estimate'] is None


def test_audit_flags_missing_and_overwritten_references_without_changing_geometry(tmp_path):
    first = save_observation(tmp_path, 0, 'head', 0.)
    second = save_observation(tmp_path, 1, 'wrist', .1)
    memory = SceneMemory(tmp_path / 'scene_memory')
    memory.label(first, {'cup': {'rim': [50, 50]}}, expected_sequence=0)
    memory.label(second, {'cup': {'rim': [40, 50]}}, expected_sequence=1)
    geometry = memory.get('cup')
    memory.mark_moved('cup', after_sequence=1)
    original = memory.journal.read_bytes()
    first.unlink()  # Replay uses the calibration frozen with the label, not the image directory.
    replacement = save_observation(tmp_path, 2, 'wrist', .2)
    second.write_bytes(replacement.read_bytes())

    latest = materialize(memory.journal, tmp_path / 'audit')
    history = [json.loads(line) for line in (tmp_path / 'audit/scene-history.jsonl').read_text().splitlines()]
    assert len(history) == 3 and history[-1] == latest
    assert history[0]['objects']['cup']['landmarks']['rim']['estimate'] is None
    audited = history[1]['objects']['cup']
    frames = audited['landmarks']['rim']['contributing_frames']
    assert [frame.pop('observation_status') for frame in frames] == ['missing', 'mismatch']
    assert audited == geometry
    assert latest['objects']['cup']['landmarks'] == {}
    assert memory.journal.read_bytes() == original


def test_invalid_labels_do_not_change_the_journal(tmp_path):
    first = save_observation(tmp_path, 0, 'head', 0.)
    memory = SceneMemory(tmp_path / 'scene_memory')
    memory.label(first, {'cup': {'rim': [50, 50]}}, expected_sequence=0)
    original = memory.journal.read_bytes()
    with pytest.raises(ValueError, match='Invalid.*pixel'):
        memory.label(first, {'cup': {'rim': [100, 50]}}, expected_sequence=0)
    invalid = tmp_path / 'uncalibrated.json'
    invalid.write_text(json.dumps({'id': 'head', 'frame': {'sequence': 1}}))
    with pytest.raises(ValueError, match='observation with calibration'):
        memory.label(invalid, {'cup': {'rim': [50, 50]}}, expected_sequence=1)
    assert memory.journal.read_bytes() == original


def test_interrupted_journal_preserves_the_committed_history_for_audit(tmp_path):
    observation = save_observation(tmp_path, 0, 'head', 0.)
    memory = SceneMemory(tmp_path / 'scene_memory')
    memory.label(observation, {'cup': {'rim': [50, 50]}}, expected_sequence=0)
    expected = memory.get('cup')
    with memory.journal.open('ab') as stream:
        stream.write(b'{"kind":"\xe4')
    assert memory.get('cup') == expected
    audit = materialize(memory.journal, tmp_path / 'audit')
    audited_frame = audit['objects']['cup']['landmarks']['rim']['contributing_frames'][0]
    assert audited_frame.pop('observation_status') == 'verified'
    assert audit['revision'] == 1 and audit['objects']['cup'] == expected
    with pytest.raises(ValueError, match='Incomplete scene memory record'):
        memory.mark_moved('cup', after_sequence=0)


def test_label_rejects_a_reused_observation_path_with_a_new_sequence(tmp_path):
    first = save_observation(tmp_path, 0, 'head', 0.)
    replacement = save_observation(tmp_path, 1, 'head', .1)
    first.write_bytes(replacement.read_bytes())
    memory = SceneMemory(tmp_path / 'scene_memory')

    with pytest.raises(ValueError, match='Expected frame 0, found frame 1'):
        memory.label(first, {'cup': {'rim': [50, 50]}}, expected_sequence=0)
    assert not memory.journal.exists()
    memory.label(first, {'cup': {'rim': [40, 50]}}, expected_sequence=1)
    assert memory.get('cup')['landmarks']['rim']['last_seen_sequence'] == 1


def test_non_rigid_calibration_does_not_poison_an_existing_estimate(tmp_path):
    first = save_observation(tmp_path, 0, 'head', 0.)
    second = save_observation(tmp_path, 1, 'wrist', .1)
    invalid = save_observation(tmp_path, 2, 'wrist', .2)
    metadata = json.loads(invalid.read_text())
    metadata['frame']['world_from_camera'][0][0] = 2.
    invalid.write_text(json.dumps(metadata))
    memory = SceneMemory(tmp_path / 'scene_memory')
    memory.label(first, {'cup': {'rim': [50, 50]}}, expected_sequence=0)
    memory.label(second, {'cup': {'rim': [40, 50]}}, expected_sequence=1)
    expected = memory.get('cup')
    assert expected['landmarks']['rim']['estimate']['position_m'] == pytest.approx([0., 0., 1.])
    original = memory.journal.read_bytes()

    with pytest.raises(ValueError, match='rigid world_from_camera'):
        memory.label(invalid, {'cup': {'rim': [30, 50]}}, expected_sequence=2)
    assert memory.journal.read_bytes() == original
    assert memory.get('cup') == expected
