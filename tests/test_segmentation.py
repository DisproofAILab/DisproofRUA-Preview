"""Prompted masks keep measured depth, source samples and device boundaries intact."""
from dataclasses import replace
import hashlib
import json

import numpy as np
import pytest
import httpx

from adapter.common.perception import with_segmentation
from unicraft.camera.library import measure_mask
from unicraft.server import Episode, assemble_connection
from unicraft.types import AdapterSetup, CameraSpec, OperationStopped, RobotSpec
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
