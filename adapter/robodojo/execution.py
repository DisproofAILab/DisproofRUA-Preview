"""Native joint-branch selection and observed-scene checks for RoboDojo playback."""
from __future__ import annotations

from math import ceil, floor

import numpy as np

from unicraft.camera.library import point_cloud


def nearest_joint_goal(goal: np.ndarray, current: np.ndarray, bounds: np.ndarray,
                       revolute: np.ndarray) -> np.ndarray:
    """Choose equivalent revolute endpoints inside the measured native limits.

    This changes the endpoint sent to the native joint planner, never unwraps
    an already collision-checked path or changes a bounded joint's limits.
    """
    result = np.asarray(goal, dtype=float).copy()
    for index, (value, before, limits, turns) in enumerate(zip(result, current, bounds, revolute)):
        if not turns:
            continue
        low, high = limits
        first = ceil((low - value) / (2 * np.pi))
        last = floor((high - value) / (2 * np.pi))
        if first <= last:
            shift = int(np.clip(round((before - value) / (2 * np.pi)), first, last))
            result[index] = value + shift * 2 * np.pi
    return result


class ExecutionPathGuard:
    """Check the actual native joint samples against current public RGB-D.

    No task labels, evaluator poses, hidden object meshes or object identity
    enter this guard. The same calibrated cuRobo workers used by the
    public advisory API check both arms and the executable path without IK.
    """

    def __init__(self, workers, cameras, hands):
        self.workers = workers
        self.cameras = cameras
        self.hands = hands
        self.last_report = None

    def observed_points(self):
        clouds = []
        for camera, actions in self.cameras.items():
            frame = actions.capture(camera=camera)
            points = point_cloud(frame)
            valid = np.isfinite(points).all(axis=2) & np.isfinite(frame.depth) & (frame.depth > 0)
            clouds.append(points[valid])
        points = np.concatenate(clouds) if clouds else np.empty((0, 3))
        if not len(points):
            raise ValueError('Execution collision checking needs a current calibrated depth observation')
        # Voxelization bounds transport cost, retaining real measured surfaces.
        _, indices = np.unique(np.floor(points / .008).astype(np.int64), axis=0, return_index=True)
        return points[indices]

    def check(self, playback, scenes, unbound_effectors=(), *, points=None):
        if points is None:
            points = self.observed_points()
        count = len(next(iter(playback.values())))
        trajectory = [{f'{arm}_{joint}': float(value)
                       for arm, path in playback.items()
                       for joint, value in zip(self.hands[arm].arm_joints_name, path[index])}
                      for index in range(count)]
        worker = self.workers[next(iter(playback))]
        report = worker.check_joint_path(trajectory, points, execution_scenes=scenes,
                                        unbound_effectors=unbound_effectors)
        self.last_report = report
        return report
