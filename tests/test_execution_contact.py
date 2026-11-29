"""Observed contact geometry and optional CUDA execution regressions."""

from itertools import product
import os
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from adapter.common.curobo_geometry import observed_boxes, occupancy_report, outside_contact, payload_geometry
from adapter.common.motion_analysis import CuroboPlanner
from disproof_rua.types import Pose, Region


def region(position, extent, rotation=Rotation.identity()):
    return {'pose': {'position': list(position), 'quaternion': rotation.as_quat().tolist()},
            'extent': list(extent)}


def test_contact_patch_keeps_forbidden_surface_in_same_voxel():
    points = np.array([[.0005, .001, .001], [.006, .001, .001]])
    contact = region((0., 0., 0.), (.001, .001, .001))
    (observed,), cell = observed_boxes(points)
    retained = outside_contact(points, contact)
    (blocked,), _ = observed_boxes(retained)
    assert np.allclose(retained, points[1:])
    assert blocked == observed
    assert blocked['pose'][3:] == [1., 0., 0., 0.]
    assert cell == .008


def test_oriented_contact_respects_axes_and_finite_uncertainty():
    points = np.array([[0., .045, .002], [.045, 0., .002], [0., .045, .009]])
    contact = region((0., 0., 0.), (.1, .024, .002), Rotation.from_euler('z', 90, degrees=True))
    assert np.allclose(outside_contact(points, contact), points[1:])


def test_voxel_budget_coarsens_without_dropping_sparse_return():
    points = np.asarray(list(product(np.linspace(-1., 1., 11), repeat=3)))
    (cells, size) = observed_boxes(points, capacity=125)
    assert len(cells) <= 125
    assert size > .008
    centres = np.asarray([box['pose'][:3] for box in cells])
    assert np.all(np.any(np.max(np.abs(points[:, None] - centres[None, :]), axis=-1) <= size / 2 + 1e-9, axis=1))
    with pytest.raises(ValueError, match='finite'):
        observed_boxes(np.array([[0, 0, np.nan]]))


def test_refining_cells_recovers_start_clearance_without_erasing_close_returns():
    near = [.014, .004, .004]
    points = np.asarray([near, *[[x, .1, .3] for x in [.04, .048, .056, .064, .072]]])
    robot = np.array([[.001, .004, .004, .006]])
    coarse, size = observed_boxes(points, capacity=4)
    refined, edge = observed_boxes(points, capacity=4, near_robot=robot)
    assert size == edge == .016

    def gap(point, box):
        return np.linalg.norm(np.maximum(np.abs(np.asarray(point) - box['pose'][:3]) - np.asarray(box['dims']) / 2, 0.))

    assert min(gap(robot[0, :3], box) for box in coarse) < robot[0, 3]
    assert min(gap(robot[0, :3], box) for box in refined) > robot[0, 3]
    assert all(min(gap(point, box) for box in refined) < 1e-8 for point in points)
    assert len(refined) <= 4 and occupancy_report(refined, edge)['refined_obstacle_voxels'] == 1


def test_fine_cell_bounds_points_and_has_positive_size_at_grid_edges():
    points = np.array([[.007, .008, .008], [.2, .3, .4]])
    robot = np.array([[-.005, .008, .008, .010]])
    (coarse, far), _ = observed_boxes(points)
    (fine, unchanged), cell = observed_boxes(points, near_robot=robot)

    def first_x(shape):
        return shape['pose'][0] - shape['dims'][0] / 2

    assert cell == .008
    assert far == unchanged
    assert first_x(coarse) < .005 < first_x(fine)
    assert first_x(fine) < points[0, 0]
    assert all(0. < edge <= .002 + 1e-9 for edge in fine['dims'])


def test_refinement_keeps_returns_when_no_subdivision_budget_is_left():
    points = np.array([[.001, .004, .004], [.012, .004, .004], [.030, .004, .004]])
    robot = np.array([[-.01, .004, .004, .012]])
    boxes, edge = observed_boxes(points, capacity=2, near_robot=robot)
    assert edge == .016 and len(boxes) == 2
    centre = np.asarray(boxes[0]['pose'][:3])
    half = np.asarray(boxes[0]['dims']) / 2
    assert np.all(np.abs(points[:2] - centre) <= half)
    assert np.all(half > 0)


def test_load_spheres_cover_measured_oriented_box():
    rotation = Rotation.from_euler('xyz', [20., 70., -25.], degrees=True)
    position, extent = (.3, -.1, .6), (.08, .03, .12)
    centres, radius = payload_geometry(region(position, extent, rotation))
    vertices = np.asarray(list(product(*[(lo / -2, lo / 2) for lo in extent])))
    vertices = rotation.apply(vertices) + position
    assert centres.shape == (27, 3)
    assert np.all(np.linalg.norm(vertices[:, None] - centres[None, :], axis=2).min(axis=1) < radius)


def test_curobo_fk_cross_arm_collision_and_observed_contact(tmp_path):
    python = os.environ.get('DISPROOF_RUA_TEST_CUROBO_PYTHON')
    if python is None:
        pytest.importorskip('curobo.kinematics', reason='Requires the shared CUDA planner environment')
        import torch
        if not torch.cuda.is_available():
            pytest.skip('Requires GPU')
        python = sys.executable
    path = tmp_path / 'robot.urdf'
    path.write_text("""<robot name="two_arms">
      <link name="base"/><link name="left_tip"/><link name="right_tip"/>
      <link name="left_finger"/><link name="right_finger"/>
      <joint name="left_slide" type="prismatic"><parent link="base"/><child link="left_tip"/>
        <origin xyz="0 0 0.3"/><axis xyz="1 0 0"/>
        <limit lower="-0.3" upper="0.3" effort="10" velocity="0.5"/></joint>
      <joint name="right_slide" type="prismatic"><parent link="base"/><child link="right_tip"/>
        <origin xyz="0.4 0 0.3"/><axis xyz="-1 0 0"/>
        <limit lower="-0.3" upper="0.3" effort="10" velocity="0.5"/></joint>
      <joint name="left_jaw" type="prismatic"><parent link="left_tip"/><child link="left_finger"/>
        <origin xyz="0 0 0.08"/><axis xyz="0 1 0"/>
        <limit lower="0" upper="0.03" effort="10" velocity="0.5"/></joint>
      <joint name="right_jaw" type="prismatic"><parent link="right_tip"/><child link="right_finger"/>
        <origin xyz="0 0 0.08"/><axis xyz="0 1 0"/>
        <limit lower="0" upper="0.03" effort="10" velocity="0.5"/></joint>
      </robot>""")
    bindings = {arm: {'arm_joints': [arm + '_slide'], 'finger_joints': [arm + '_jaw'],
                      'tcp_body': arm + '_tip', 'tcp_position': [0., 0., .08],
                      'tcp_quaternion': [0., 0., 0., 1.]}
                for arm in ('left', 'right')}
    spheres = {link: [{'center': [0., 0., 0.], 'radius': .02}]
               for arm in bindings for link in (arm + '_tip', arm + '_finger')}
    description = {'path': str(path), 'tcp_bindings': bindings, 'collision_spheres': spheres, **bindings['left']}
    joints = {'left_slide': 0., 'right_slide': 0., 'left_jaw': 0., 'right_jaw': 0.}
    planner = CuroboPlanner(python, tmp_path, description, lambda: {'joints': joints})
    try:
        pose = planner.fk(joints, ['left_finger'])['left_finger']
        assert pose.position == pytest.approx((0., 0., .38))
        first, second = planner.fk_samples([joints, {**joints, 'left_slide': .1}], ['left_finger'])
        assert first['left_finger'] == pose
        assert second['left_finger'].position == pytest.approx((.1, 0., .38))
        empty = np.empty((0, 3))
        safe = [{'left_slide': .10, 'right_slide': .10}]
        assert planner.check_joint_path(safe, empty)['status'] == 'unknown'
        crossed = [*safe, {'left_slide': .2, 'right_slide': .2}]
        hit = planner.check_joint_path(crossed, empty)
        assert hit['sample_index'] == 1 and hit['collision']['kind'] == 'self'
        points = np.asarray([[.1, 0., .38]])
        assert planner.check_joint_path(safe, points)['collision']['kind'] == 'observed_environment'
        goal = Region(0, Pose((.1, 0., .38), (0., 0., 0., 1.)), (.02, .02, .02))
        assert planner.check_joint_path(safe, points, execution_scenes={'right': {'contact': goal}})['status'] == 'collision'
        assert planner.check_joint_path(safe, points, execution_scenes={'left': {'contact': goal}})['status'] == 'clear'
        load = Region(0, Pose((0., 0., .45), (0., 0., 0., 1.)), (.02, .02, .02))
        high_points = np.asarray([[.1, 0., .45]])
        assert planner.check_joint_path(safe, high_points)['status'] == 'clear'
        loaded = planner.check_joint_path(safe, high_points, execution_scenes={'left': {'carried': load}})
        assert loaded['collision']['kind'] == 'observed_environment'
        assert planner.check_joint_path(safe, high_points)['status'] == 'clear'
        background = np.asarray(list(product(np.linspace(-.9, -.3, 32), np.linspace(.3, 1., 40), [1.2])))
        near_parked_jaw = [[.4235, 0., .38]]
        room = np.vstack((background, near_parked_jaw))
        assert planner.check_joint_path([joints], room)['status'] == 'clear'
        assert planner.check_joint_path([joints], np.asarray(near_parked_jaw))['status'] == 'clear'
        towards_obstacle = {**joints, 'right_slide': -.01}
        contact = planner.check_joint_path([joints, towards_obstacle], room)
        assert contact['collision']['kind'] == 'observed_environment' and contact['sample_index'] == 1
        hit = planner.check_joint_path(safe, np.vstack((room, points)))
        assert hit['collision']['kind'] == 'observed_environment'
        assert hit['scope']['resolution_m'] > .008
        target = Pose((.07, 0., .38), (0., 0., 0., 1.))
        direct_target = Pose((.18, 0., .38), (0., 0., 0., 1.))
        far_fixture = Region(0, Pose((1., 1., 1.), (0., 0., 0., 1.)), (.1, .1, .1))
        direct = planner.plan({'left': direct_target}, empty, obstacles=(far_fixture,), direct=True)
        assert direct['status'] == 'found'
        travel = [0., *(sample['left_slide'] for sample in direct['trajectory'])]
        assert travel[-1] == pytest.approx(.18, abs=.003)
        assert len(direct['trajectory']) * direct['dt'] > .25
        assert max(abs(np.diff(travel))) <= direct['dt'] * .5 + 1e-7
        assert planner.check_joint_path(direct['trajectory'], empty, obstacles=(far_fixture,))['status'] == 'clear'
        blocker = Region(0, Pose((.027, 0., .38), (0., 0., 0., 1.)), (.006, .006, .006))
        assert planner.check_joint_path(direct['trajectory'], empty, obstacles=(blocker,))['status'] == 'collision'
        plan = planner.plan({'left': target}, empty)
        assert plan['status'] == 'found'
        assert set(plan['trajectory'][-1]) == {'left_slide'}
        assert plan['trajectory'][-1]['left_slide'] == pytest.approx(.07, abs=.006)
        joints['right_jaw'] = .01
        assert planner.plan({'left': target}, empty)['status'] == 'found'
        unreachable = Pose((.50, 0., .38), (0., 0., 0., 1.))
        rejected = planner.analyze([target, unreachable], empty, effector='left', carried=None, contact=None)
        assert rejected['status'] == 'not_found' and rejected['stage'] == 'planning'
        assert rejected['reason'] == 'curobo_no_trajectory_result'
        assert rejected['waypoint_index'] == 1 and len(rejected['stages']) == 1
    finally:
        planner.close()
