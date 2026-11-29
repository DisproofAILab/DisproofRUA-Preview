"""Camera observation and measurement from calibrated public frames."""
from dataclasses import replace

import numpy as np
import pytest

from disproof_rua.types import CameraFrame, OperationStopped
from disproof_rua.utils import public_value
from disproof_rua.camera import Camera, RegionMeasurement
from disproof_rua.camera.library import detect_objects, point_cloud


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


def test_depth_projection_uses_calibration(adapter):
    points = point_cloud(adapter.frame)
    assert np.allclose(points[16, 16], [0., 0., .3])
    assert np.allclose(points[16, 17], [.003, 0., .3])


class PointCamera(RegionMeasurement, Camera):
    pass


@pytest.fixture
def camera() -> PointCamera:
    return PointCamera.initialize(object(), id='scene')


@pytest.fixture
def frame() -> CameraFrame:
    rgb = np.zeros((80, 160, 3), dtype=np.uint8)
    intrinsics = np.array([[200., 0., 80.], [0., 160., 40.], [0., 0., 1.]])
    transform = np.diag([1., -1., -1., 1.])
    transform[:3, 3] = [1., 2., 3.]
    return CameraFrame(rgb, None, intrinsics, transform, sequence=7)


@pytest.mark.parametrize('native_depth', [False, True])
def test_measures_known_plane_from_calibrated_frame(camera, frame, native_depth):
    if native_depth:
        frame = replace(frame, depth=np.full(frame.rgb.shape[:2], .25))
    camera._update(frame, [])

    point = camera.measure_point((750., 250.), plane_z_m=1.)

    assert point == {'position_m': pytest.approx((1.4, 2.25, 1.)),
                     'source': 'calibrated_ray_plane', 'plane_z_m': 1.,
                     'sequence': 7, 'camera_id': 'scene'}
    assert camera.frame is frame


def test_measurement_requires_available_current_frame(camera, frame):
    camera._update(frame, [])
    camera._unavailable()

    with pytest.raises(OperationStopped, match='Observe this camera') as failure:
        camera.measure_point((500., 500.), plane_z_m=1.)

    assert failure.value.status == 'unknown'


@pytest.mark.parametrize('pixel', [(float('nan'), 250.), (1000., 250.)])
def test_measurement_rejects_invalid_pixel(camera, frame, pixel):
    camera._update(frame, [])
    with pytest.raises(ValueError, match='inside the image'):
        camera.measure_point(pixel, plane_z_m=1.)


def test_measurement_requires_finite_plane_height(camera, frame):
    camera._update(frame, [])
    with pytest.raises(ValueError, match='known horizontal plane'):
        camera.measure_point((500., 500.), plane_z_m=float('nan'))


@pytest.mark.parametrize('plane_z_m', [3., 4.])
def test_measurement_rejects_plane_not_in_front(camera, frame, plane_z_m):
    camera._update(frame, [])
    with pytest.raises(OperationStopped, match='forward image ray') as failure:
        camera.measure_point((500., 500.), plane_z_m=plane_z_m)
    assert failure.value.status == 'unknown'


def test_measurement_rejects_parallel_ray(camera, frame):
    transform = frame.world_from_camera.copy()
    transform[:3, :3] = [[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]]
    camera._update(replace(frame, world_from_camera=transform), [])

    with pytest.raises(OperationStopped, match='parallel') as failure:
        camera.measure_point((500., 500.), plane_z_m=1.)

    assert failure.value.status == 'unknown'


def test_measurement_rejects_nonrigid_calibration(camera, frame):
    transform = frame.world_from_camera.copy()
    transform[0, 0] = 2.
    camera._update(replace(frame, world_from_camera=transform), [])

    with pytest.raises(OperationStopped, match='calibrated image ray is unavailable') as failure:
        camera.measure_point((500., 500.), plane_z_m=1.)

    assert failure.value.status == 'unknown'
