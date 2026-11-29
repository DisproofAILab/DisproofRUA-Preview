"""Camera-local snapshots and native filesystem behavior, independent of robot skills."""
import json
from dataclasses import replace

import pytest

from devices import make_episode, TaskDouble
from disproof_rua.types import OperationStopped, Pose, Object, Region
from disproof_rua.camera import Camera
from disproof_rua.robot import Robot
from disproof_rua.camera import library as camera_library
from disproof_rua.utils import public_value
from test_session import attached


def detected(frame, x=0.):
    return Object(measurement=Region(frame.sequence, Pose((x, 0., .3), (0., 0., 0., 1.)), (.04, .04, .08)),
                  bbox=(100., 100., 200., 200.))


@pytest.fixture
def connection(case, adapter, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    session = make_episode(case, adapter)
    connection = attached(session, monkeypatch)
    yield connection
    session.close()


def test_startup_has_devices_but_no_perception_or_global_objects(connection, adapter, tmp_path):
    assert isinstance(connection.robot, Robot) and not isinstance(connection.robot, Object)
    assert all(isinstance(camera, Camera) and not isinstance(camera, Object) for camera in connection.cameras.values())
    assert connection.error is None and set(connection.to_dict()) == {'error', 'robot', 'cameras', 'budget'}
    assert connection.budget is None  # This fixture has no native control-step evaluator.
    assert not hasattr(connection, 'objects') and not hasattr(connection, 'get')
    assert not hasattr(connection.robot, 'observe')
    assert adapter.observations == 0 and list(tmp_path.iterdir()) == []
    assert all(c.frame is None and not hasattr(c, 'objects') and not hasattr(c, 'cached_objects')
               for c in connection.cameras.values())


def test_observation_returns_objects_usable_by_robot_skills(connection, adapter, monkeypatch):
    monkeypatch.setattr(camera_library, 'detect_objects', lambda frame: [detected(frame)])
    camera = connection.cameras['scene']
    result = camera.observe(save_path='latest')
    assert result.success
    target = result.value['objects'][0]
    assert isinstance(target, Object) and target is camera.get(target.id)
    adapter.state = replace(adapter.state, gripper=replace(adapter.state.gripper, holding=True))
    assert connection.robot.pick(target).success
    assert adapter.observations == 1


def test_robot_updates_do_not_refresh_cameras_or_change_old_measurements(connection, adapter):
    scene, wrist = connection.cameras.values()
    assert scene.observe(save_path='scene').success
    previous, old_state = scene.frame, connection.robot.state
    connection.robot.set_gripper(.5)
    assert connection.robot.state.effectors['arm'].gripper.opening == .5 and old_state.effectors['arm'].gripper.opening == 1.
    assert scene.frame is previous and wrist.frame is None
    assert wrist.observe(save_path='wrist').success
    assert wrist.frame.sequence == 1 and scene.frame.sequence == 0
    assert adapter.captured == ['scene', 'wrist']


def test_each_camera_replaces_its_own_objects_without_matching(connection, adapter, monkeypatch):
    monkeypatch.setattr(camera_library, 'detect_objects', lambda frame: [detected(frame, frame.sequence / 10)])
    scene, wrist = connection.cameras.values()
    first = scene.observe(save_path='scene').value['objects'][0]
    other = wrist.observe(save_path='wrist').value['objects'][0]
    assert first.region.sequence != other.region.sequence and first.id != other.id
    latest = scene.observe(save_path='scene').value['objects'][0]
    assert latest.id != first.id and latest.pose.position[0] == .2
    assert first.pose.position[0] == 0 and wrist.get(other.id) is other
    with pytest.raises(ValueError):
        scene.get(first.id)
    with pytest.raises(ValueError):
        scene.get(other.id)


def test_objects_disappear_without_changing_old_snapshots(connection, monkeypatch, tmp_path):
    camera = connection.cameras['scene']
    old = camera.observe(save_path='before').value['objects']
    saved = (tmp_path / 'before/observation.json').read_bytes()
    monkeypatch.setattr(camera_library, 'detect_objects', lambda frame: [])
    latest = camera.observe(save_path='after').value['objects']
    assert old and latest == ()
    assert (tmp_path / 'before/observation.json').read_bytes() == saved


def test_capture_sequence_is_owned_by_harness(connection, adapter):
    camera = connection.cameras['scene']
    adapter.sequence = 2
    camera.observe(save_path='before')
    before = camera.frame
    adapter.sequence = 1
    result = camera.observe(save_path='after')
    assert result.success and camera.located
    assert camera.frame.sequence == before.sequence + 1


def test_observe_paths_follow_normal_python_cwd(connection, monkeypatch, tmp_path):
    camera = connection.cameras['scene']
    assert not hasattr(camera, 'session_root')
    child = tmp_path / 'programs'
    child.mkdir()
    monkeypatch.chdir(child)
    result = camera.observe(save_path='images')
    assert result.success and result.value['raw'] == 'images/raw.jpg'
    assert (child / result.value['raw']).is_file()
    assert not (tmp_path / 'images').exists()
    saved = json.loads((child / result.value['observation']).read_text())
    assert saved['id'] == 'scene' and set(saved['files']) == {'raw', 'annotated', 'observation'}
    assert saved['objects'] == public_value(result.value['objects'])
    assert 'robot' not in saved and 'cameras' not in saved
    assert camera.observe(save_path=str(tmp_path / 'absolute')).success


def test_observe_reports_filesystem_failure_and_requires_path(connection, tmp_path):
    camera = connection.cameras['scene']
    with pytest.raises(TypeError, match='save_path'):
        camera.observe()
    (tmp_path / 'occupied').write_text('keep')
    result = camera.observe(save_path='occupied')
    assert not result.success and (tmp_path / 'occupied').read_text() == 'keep'
