"""Public RGB-D candidate detection, without segmentation IDs or object truth."""
from dataclasses import replace

import numpy as np

from unicraft.types import CameraFrame
from unicraft.utils import public_value
from unicraft.camera import Camera, RegionMeasurement
from unicraft.camera.library import detect_objects


def scene(*, extra=False, sequence=0):
    rgb = np.full((96, 96, 3), 150, dtype=np.uint8)
    depth = np.full((96, 96), .8)
    for left in (16, 62):
        depth[20:36, left:left + 16] = .7
        rgb[20:36, left:left + 16] = (220, 20, 20)
    if extra:
        depth[60:76, 40:56] = .72
        rgb[60:76, 40:56] = (20, 20, 220)
    intrinsics = np.array([[120., 0., 47.5], [0., 120., 47.5], [0., 0., 1.]])
    transform = np.diag([1., -1., -1., 1.])
    transform[2, 3] = 1.
    return CameraFrame(rgb, depth, intrinsics, transform, sequence)


def test_two_identical_appearances_remain_spatially_distinct():
    candidates = detect_objects(scene())
    red = [candidate for candidate in candidates if candidate.pose.position[2] > .29]
    assert len(red) == 2
    assert abs(red[0].region.pose.position[0] - red[1].region.pose.position[0]) > .2
    assert all(candidate.region.pose.position[2] > .29 for candidate in red)
    assert any(candidate.region.pose.position[2] < .21 for candidate in candidates)


def test_new_visible_surface_becomes_a_candidate_with_current_sequence():
    initial = detect_objects(scene())
    latest = detect_objects(scene(extra=True, sequence=15))
    assert len(latest) == len(initial) + 1
    added = [candidate for candidate in latest if abs(candidate.pose.position[2] - .28) < .001]
    assert len(added) == 1
    assert added[0].region.sequence == 15


def test_missing_or_invalid_depth_does_not_invent_geometry():
    frame = scene()
    assert detect_objects(replace(frame, depth=None)) == []
    assert detect_objects(replace(frame, depth=np.zeros((96, 96)))) == []
    assert detect_objects(replace(frame, depth=np.full((96, 96), np.nan))) == []


def test_no_depth_change_detections_are_deterministic():
    observed = scene(sequence=3)
    first, second = detect_objects(observed), detect_objects(observed)
    assert len(first) == len(second)
    assert all(public_value(a.measurement) == public_value(b.measurement)
               and a.bbox == b.bbox
               for a, b in zip(first, second))


def test_region_measurement_needs_only_an_existing_frame():
    class MeasurementCamera(RegionMeasurement, Camera):
        pass

    camera = MeasurementCamera.initialize(object(), id='scene')
    frame = scene(sequence=7)
    camera._update(frame, [])
    measured = camera.measure_region((180., 220., 300., 320.))
    assert measured.camera_id == 'scene' and measured.region.sequence == 7
    assert camera.frame is frame and camera._cached_objects == ()
