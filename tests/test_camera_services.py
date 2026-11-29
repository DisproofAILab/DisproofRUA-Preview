"""Segmentation and RGB reconstruction through the camera service boundary."""
from dataclasses import replace
import hashlib
import json

import httpx
import numpy as np
import pytest

from adapter.common import perception
from adapter.common.perception import with_segmentation
from disproof_rua.camera.library import measure_mask
from disproof_rua.camera.reconstruction import select_surface, validated_surfaces
from disproof_rua.server import Episode, assemble_connection
from disproof_rua.types import AdapterSetup, CameraFrame, CameraSpec, OperationStopped, RobotSpec
from devices import DeviceCamera, DeviceRobot
from test_camera import scene
from test_session import attached


def test_mask_excludes_background_without_inventing_hidden_depth():
    frame = scene(sequence=7)
    mask = np.zeros(frame.depth.shape, dtype=bool)
    mask[20:36, 16:32] = True
    measured = measure_mask(frame, mask, (250, 280))
    assert measured.sequence == 7
    assert measured.pose.position[2] == pytest.approx(.3)
    with pytest.raises(ValueError, match='too little'):
        measure_mask(replace(frame, depth=np.zeros_like(frame.depth)), mask)
    with pytest.raises(ValueError, match='boolean'):
        measure_mask(frame, mask.astype(np.uint8))


def test_inference_refusal_preserves_sample_and_segmentation_can_feed_existing_pick(adapter, monkeypatch, tmp_path):
    setup = AdapterSetup(RobotSpec(DeviceRobot, adapter, {'effectors': {'arm': .08}}),
                         {'scene': CameraSpec(DeviceCamera, adapter)})
    assert with_segmentation(setup, None) is setup
    connection = assemble_connection(with_segmentation(setup, 'http://127.0.0.1:1234'))
    camera = connection.cameras['scene']
    frame = scene(sequence=3)
    camera._update(frame, [])

    def refused(*args):
        raise OperationStopped('unknown', 'unavailable')

    monkeypatch.setattr(camera.actions, 'segment_mask', refused)
    with pytest.raises(OperationStopped):
        camera.segment_region((150, 180, 350, 400), save_path=str(tmp_path/'bad'), seed=(250,280))
    assert camera.frame is frame and camera.located
    mask = np.zeros(frame.depth.shape, dtype=bool)
    mask[20:36, 16:32] = True
    monkeypatch.setattr(camera.actions, 'segment_mask', lambda *args: {'mask': mask, 'score': .9,
                        'model': 'test-mask', 'rgb_sha256': hashlib.sha256(frame.rgb.tobytes()).hexdigest()})
    target = camera.segment_region((150,180,350,400), save_path=str(tmp_path/'ok'), seed=(250,280))
    assert target.region.sequence == 3 and target.camera_id == 'scene'
    assert camera.frame is frame and camera._cached_objects == ()
    assert (tmp_path/'ok/mask.png').exists() and (tmp_path/'ok/foreground.png').exists()
    saved = json.loads((tmp_path/'ok/measurement.json').read_text())
    assert saved['prediction']['model'] == 'test-mask'
    adapter.state = replace(adapter.state, gripper=replace(adapter.state.gripper, holding=True))
    assert connection.robot.pick(target).success


def test_recoverable_model_error_preserves_both_rpc_camera_caches(adapter, monkeypatch, tmp_path):
    setup = AdapterSetup(RobotSpec(DeviceRobot, adapter, {'effectors': {'arm': .08}}),
                         {'scene': CameraSpec(DeviceCamera, adapter)})
    episode = Episode(assemble_connection(with_segmentation(setup, 'http://127.0.0.1:1234')))
    try:
        connection = attached(episode, monkeypatch)
        camera = connection.cameras['scene']
        assert camera.observe(save_path=str(tmp_path/'before')).success
        sample, objects = camera.frame, camera._cached_objects

        def unavailable(*args, **kwargs):
            raise httpx.ConnectError('offline')

        monkeypatch.setattr(httpx, 'post', unavailable)
        with pytest.raises(OperationStopped, match='unavailable'):
            camera.segment_region((100,100,400,400), save_path=str(tmp_path/'failed'))
        assert camera.frame is sample and camera._cached_objects == objects and camera.located
        assert episode.connection.cameras['scene'].located and connection.error is None
    finally:
        episode.close()


def view_at(x: float) -> CameraFrame:
    pose = np.eye(4)
    pose[0, 3] = x
    intrinsics = np.array([[100., 0., 48.], [0., 100., 36.], [0., 0., 1.]])
    return CameraFrame(np.zeros((72, 96, 3), dtype=np.uint8), None, intrinsics, pose)


def estimate(frame: CameraFrame, distance: float) -> dict:
    # Deliberately return a different grid than the RGB/SAM mask.
    return {'depth_m': np.full((36, 48), distance, dtype=np.float32),
            'confidence': np.ones((36, 48), dtype=np.float32),
            'intrinsics': np.diag([.5, .5, 1.]) @ frame.intrinsics}


def test_mask_transfer_respects_model_intrinsics_and_corroboration():
    frames = [view_at(0.), view_at(.12)]
    surfaces = validated_surfaces(frames, [estimate(frame, 1.) for frame in frames])
    mask = np.zeros((72, 96), dtype=bool)
    mask[24:48, 32:65] = True
    points, background, coverage = select_surface(frames[0], surfaces[0], mask, seed=(500., 500.))
    assert np.allclose(points[:, 2], 1.) and coverage > .9
    assert points[:, 0].min() >= -.16 and points[:, 0].max() <= .16
    assert len(background) > len(points)
    for second, distance in [(frames[0], 1.), (frames[1], 1.3)]:
        bad = validated_surfaces([frames[0], second], [estimate(frames[0], 1.), estimate(second, distance)])
        assert not bad[0].valid.any()
        with pytest.raises(ValueError, match='supported by another view'):
            select_surface(frames[0], bad[0], mask)


def test_sdk_rgb_mask_geometry_and_old_frame_refusal(adapter, monkeypatch, tmp_path):
    views = {'head': view_at(0.), 'wrist': view_at(.12)}
    calls = []

    def image_request(endpoint, arguments):
        calls.append(endpoint)
        if endpoint.endswith('/segment'):
            mask = np.zeros((72, 96), dtype=bool)
            mask[24:48, 32:65] = True
            rgb = arguments['rgb']
            return {'mask': mask, 'rgb_sha256': hashlib.sha256(rgb.tobytes()).hexdigest()}
        assert endpoint.endswith('/reconstruct')
        assert all(set(payload) == {'rgb', 'intrinsics', 'world_from_camera'} for payload in arguments['views'])
        return {'model': 'test-estimator', 'estimates': [estimate(frame, 1.) for frame in views.values()]}

    monkeypatch.setattr(perception, 'image_request', image_request)
    setup = AdapterSetup(RobotSpec(DeviceRobot, adapter, {'effectors': {'arm': .08}}),
                         {name: CameraSpec(DeviceCamera, adapter) for name in views})
    setup = perception.with_segmentation(setup, 'http://sam', reconstruction_endpoint='http://rgb',
                                         capture_views=lambda: views)
    episode = Episode(assemble_connection(setup))
    try:
        connection = attached(episode, monkeypatch)
        camera = connection.cameras['head']
        assert camera.observe(save_path=str(tmp_path / 'observe')).success
        frame = camera.frame
        assert frame is not None and frame.depth is None
        box = (300., 300., 700., 700.)
        result = camera.segment_mask(box)
        assert calls == ['http://sam/segment']
        geometry = camera.reconstruct_region(box, mask=result['mask'])
        assert geometry['sequence'] == frame.sequence
        assert geometry['source'] == 'calibrated_rgb_multiview'
        target = camera.segment_region(box, save_path=str(tmp_path / 'target'))
        assert target.region.pose.position[2] == pytest.approx(1.)
        with np.load(tmp_path / 'target' / 'sample.npz') as sample:
            assert 'points' in sample and 'depth' not in sample
        assert calls.count('http://rgb/reconstruct') == 1
        assert camera.frame.depth is None
        views = {**views, 'wrist': replace(views['wrist'], world_from_camera=view_at(.2).world_from_camera)}
        with pytest.raises(OperationStopped, match='snapshot has changed'):
            camera.reconstruct_region(box, mask=result['mask'])
        assert connection.error is None
    finally:
        episode.close()
