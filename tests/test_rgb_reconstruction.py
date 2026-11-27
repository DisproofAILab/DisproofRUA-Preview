"""Calibrated RGB geometry is corroborated, explicit and bound to its observation."""
from dataclasses import replace
import hashlib

import numpy as np
import pytest

from adapter.common import perception
from unicraft.camera.reconstruction import select_surface, validated_surfaces
from unicraft.server import Episode, assemble_connection
from unicraft.types import AdapterSetup, CameraFrame, CameraSpec, OperationStopped, RobotSpec
from devices import DeviceCamera, DeviceRobot
from test_session import attached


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
