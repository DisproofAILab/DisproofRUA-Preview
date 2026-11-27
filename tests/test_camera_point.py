"""Measure known world planes using one calibrated image without depth."""
from dataclasses import replace

import numpy as np
import pytest

from unicraft.camera import Camera, RegionMeasurement
from unicraft.types import CameraFrame, OperationStopped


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
