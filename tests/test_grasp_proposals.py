"""Grasp execution, explicit recovery and model inputs obey the same contracts."""
from dataclasses import replace
import hashlib
import json

import numpy as np
import pytest
from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation

from disproof_rua.robot import Grasping, GraspProposals, Motion, GripperMotion, Robot
from disproof_rua.robot.actions import GraspInference
from disproof_rua.robot.library import check_grasp_geometry, geometric_grasps, grasp_poses, rank_grasps, similar_grasp
from disproof_rua.types import AdapterSetup, RobotSpec, Object, OperationStopped, Pose, Region, Result
from disproof_rua.camera.library import foreground_cloud
from adapter.common.grasp_model import with_grasp_model, geometry_at_opening
from disproof_rua.server import Episode, assemble_connection
from devices import ActionsDouble, DeviceRobot
from test_camera import scene
from test_session import attached


class ModelDevice(ActionsDouble, GraspInference):
    def __init__(self):
        super().__init__(False)
        self.inputs = []
        self.inference_openings = []

    def set_gripper(self, opening, *, effector, **kwargs):
        result = super().set_gripper(opening, effector=effector, **kwargs)
        self.state = replace(self.state, gripper=replace(self.state.gripper, holding=opening == 0))
        return result

    def read_grasp_geometry(self, *, effector, opening=1.):
        return {'model_base_to_native_tcp_m': [0., 0., 0.],
                'sweep_volume_params': {'offset_open': [0., 0., 0.], 'extents_open': [.2, .2, .2]},
                'collision_bodies': [], 'collision_radius_m': .2, 'entry_opening': opening}

    def infer_grasps(self, points, *, effector, opening=1.):
        self.inputs.append(points.copy())
        self.inference_openings.append(opening)
        matrix = np.diag([1., -1., -1., 1.])
        matrix[:3, 3] = points.mean(axis=0)
        return {'grasps': matrix[None], 'scores': np.array([.9]), 'request_id': 'saved-model-output',
                'geometry': self.read_grasp_geometry(effector=effector, opening=opening), 'provenance': {'model': 'fixture'}}


class ModelRobot(GraspProposals, Grasping, Motion, GripperMotion, Robot):
    pass


def robot_and_proposal():
    device = ModelDevice()
    robot = ModelRobot.initialize(device, effectors={'arm': .08})
    target = Object(measurement=Region(0, Pose((.1, .2, .3), (0., 0., 0., 1.)), (.02, .02, .02)))
    above, contact = grasp_poses(target.region, device.state.pose, .08, .08, .015)
    return robot, device, target, {'pregrasp': above, 'target': contact, 'effector': 'arm'}


def test_analytic_and_model_grasps_share_execution_and_native_tolerances():
    robot, analytic, target, _ = robot_and_proposal()
    assert robot.grasp(target).success
    other, learned, _, proposal = robot_and_proposal()
    assert other.grasp_proposal(proposal).success
    assert analytic.commands == learned.commands
    assert all(arguments['position_tolerance_m'] == .01
               for name, arguments in learned.commands if name == 'move_tcp')
    assert learned.state.pose == proposal['target']  # Neither entrypoint lifts.


def test_model_contact_precision_is_explicit_and_shared():
    robot, device, _, proposal = robot_and_proposal()
    assert robot.grasp_proposal(proposal, position_tolerance_m=.002, rotation_tolerance_rad=.03).success
    movements = [args for name, args in device.commands if name == 'move_tcp']
    assert movements[0]['position_tolerance_m'] == .01
    assert movements[1]['position_tolerance_m'] == .002
    assert movements[1]['rotation_tolerance_rad'] == .03


def test_failed_descent_keeps_measured_pose_and_resumes_without_reopening(monkeypatch):
    robot, device, _, proposal = robot_and_proposal()
    original = device.move_tcp
    interrupted = False

    def stop_once(target, **kwargs):
        nonlocal interrupted
        result = original(target, **kwargs)
        if target == proposal['target'] and not interrupted:
            interrupted = True
            measured = replace(target, position=(target.position[0], target.position[1], target.position[2] + .02))
            device.state = replace(device.state, pose=measured)
            return Result('failure', 'Contact motion stopped', measured)
        return result

    monkeypatch.setattr(device, 'move_tcp', stop_once)
    result = robot.grasp_proposal(proposal)
    assert result.status == 'failure' and result.value == device.state.pose
    assert 'descent' in result.message and 'Completed: opening and approach' in result.message
    assert 'new station or path' in result.message
    assert all(args['opening'] == 1 for name, args in device.commands if name == 'set_gripper')
    device.commands.clear()
    assert robot.grasp_proposal(proposal, resume=True).success
    assert [name for name, _ in device.commands] == ['move_tcp', 'set_gripper']
    assert device.commands[-1][1]['opening'] == 0


def test_resume_rejects_an_existing_load_and_an_unrelated_pose_without_actions():
    robot, device, _, proposal = robot_and_proposal()
    assert robot.grasp_proposal(proposal).success
    device.commands.clear()
    assert robot.grasp_proposal(proposal, resume=True).status == 'unknown'
    assert device.commands == []
    device.state = replace(device.state, pose=Pose((3., 2., 1.), (0., 0., 0., 1.)),
                           gripper=replace(device.state.gripper, opening=1., holding=False))
    assert robot.grasp_proposal(proposal, resume=True).status == 'unknown'
    assert device.commands == []


def test_small_pose_error_does_not_override_a_native_failure(monkeypatch):
    robot, device, _, proposal = robot_and_proposal()
    original = device.move_tcp

    def fail_final(target, **kwargs):
        result = original(target, **kwargs)
        if target == proposal['target']:
            measured = replace(target, position=(target.position[0], target.position[1], target.position[2] + .007))
            device.state = replace(device.state, pose=measured)
            return Result('failure', 'Native arrival unconfirmed', measured)
        return result

    monkeypatch.setattr(device, 'move_tcp', fail_final)
    assert robot.grasp_proposal(proposal).status == 'failure'
    assert not any(name == 'set_gripper' and args['opening'] == 0 for name, args in device.commands)


def candidate(x, score=.9):
    return {'target': Pose((x, 0., .3), (0., 0., 0., 1.)),
            'pregrasp': Pose((x, 0., .4), (0., 0., 0., 1.)),
            'score': score, 'screen': {'warnings': []}}


def test_failed_approaches_are_advisory_and_do_not_survive_implicit_global_state():
    current = Pose((0., 0., .5), (0., 0., 0., 1.))
    first, different = candidate(0.), candidate(.1, .8)
    selected = rank_grasps([first, different], current, avoid=[first])
    assert selected[0]['target'] == different['target']
    assert selected[1]['selection']['previously_failed_approach']
    assert rank_grasps([first], current, avoid=[first])[0]['target'] == first['target']
    assert rank_grasps([first, different], current)[0]['target'] == first['target']
    assert 'selection' not in first


def test_candidates_keep_distinct_entries_and_do_not_fill_the_list_with_duplicates():
    current = Pose((0., 0., .5), (0., 0., 0., 1.))
    selected = rank_grasps([candidate(0.), candidate(.0001, .95), candidate(.001, .89), candidate(.1, .8)], current)
    assert len(selected) == 3


def test_half_turn_equivalence_requires_explicit_hardware_symmetry():
    first = candidate(0.)
    rotated = {**first, 'target': replace(first['target'], quaternion=(0., 0., 1., 0.))}
    assert not similar_grasp(first, rotated)
    assert similar_grasp(first, rotated, symmetric_jaws=True)


def test_collision_checks_use_roles_instead_of_native_mesh_names():
    target = Pose((0., 0., 0.), (0., 0., 0., 1.))
    above = replace(target, position=(0., 0., -.08))
    points = np.zeros((12, 3))
    planes = [[1., 0., 0., -.01], [-1., 0., 0., -.01], [0., 1., 0., -.01],
              [0., -1., 0., -.01], [0., 0., 1., -.01], [0., 0., -1., -.01]]
    geometry = {'model_base_to_native_tcp_m': [0., 0., 0.], 'collision_radius_m': .2,
                'sweep_volume_params': {'offset_open': [0., 0., 0.], 'extents_open': [.1, .1, .1]},
                'collision_bodies': [{'name': 'arbitrary_mesh_identifier', 'role': 'palm',
                                      'bounds': [[-.01]*3, [.01]*3], 'planes': planes}]}
    result = check_grasp_geometry(above, target, points, KDTree(points), None, geometry)
    assert not result['valid'] and result['body'] == 'arbitrary_mesh_identifier'
    geometry['collision_bodies'][0]['role'] = 'finger'
    assert check_grasp_geometry(above, target, points, KDTree(points), None, geometry)['valid']


def test_diagnostic_lift_warnings_do_not_disqualify_contact_grasps():
    current = Pose((0., 0., .5), (0., 0., 0., 1.))
    first, other = candidate(0.), candidate(.1, .8)
    first['screen']['warnings'] = [{'reason': 'observed_palm_lift_collision'}]
    assert rank_grasps([first, other], current)[0]['target'] == first['target']


def test_model_sees_object_body_while_contact_selection_only_filters_proposals():
    robot, device, _, _ = robot_and_proposal()
    frame = scene(sequence=7)
    mask = np.zeros(frame.rgb.shape[:2], dtype=bool)
    mask[20:36, 16:32] = True
    result = robot.propose_grasps(frame, (150., 180., 350., 400.), mask=mask,
                                 contact_bbox=(180., 220., 250., 300.), opening=.5)
    assert len(device.inputs) == 1 and len(device.inputs[0]) == 256
    assert device.inference_openings == [.5]
    assert all(c['opening'] == .5 for c in result['candidates'])
    assert 9 <= result['contact_points'] < result['input_points']
    assert result['candidates'] and result['candidates'][0]['observation_sequence'] == 7
    assert device.commands == []
    with pytest.raises(ValueError, match='contact geometry'):
        robot.propose_grasps(frame, (150., 180., 350., 400.), mask=mask,
                             contact_bbox=(800., 800., 900., 900.))
    assert len(device.inputs) == 1 and device.commands == []


def test_explicit_object_box_clips_a_broader_supplied_mask():
    frame = scene()
    mask = np.zeros(frame.rgb.shape[:2], dtype=bool)
    mask[20:36, 16:32] = mask[20:36, 62:78] = True
    points, _ = foreground_cloud(frame, (150., 180., 350., 400.), mask=mask)
    assert len(points) == 256


def test_rgb_only_geometry_reaches_the_grasp_model_without_moving():
    robot, device, _, _ = robot_and_proposal()
    measured = scene(sequence=7)
    box = (150., 180., 350., 400.)
    points, background = foreground_cloud(measured, box, seed=(240., 280.))
    frame = replace(measured, depth=None)
    device.state = replace(device.state, gripper=replace(device.state.gripper, opening=None,
                                                         width_m=None, commanded_opening=1.))
    geometry = {'source': 'calibrated_rgb_multiview', 'sequence': 7,
                'rgb_sha256': hashlib.sha256(frame.rgb.tobytes()).hexdigest(),
                'points': points, 'background': background}
    result = robot.propose_grasps(frame, box, geometry=geometry)
    assert result['sources']['graspgenx']['generated'] == 1
    assert len(device.inputs) == 1 and np.array_equal(device.inputs[0], points)
    assert device.commands == [] and frame.depth is None
    with pytest.raises(ValueError, match='match the selected camera frame'):
        robot.propose_grasps(replace(frame, sequence=8), box, geometry=geometry)


def test_optional_model_capability_round_trips_without_consuming_motion_budget(tmp_path, monkeypatch):
    device = ModelDevice()
    setup = AdapterSetup(RobotSpec(DeviceRobot, device, {'effectors': {'arm': .08}}))
    assert with_grasp_model(setup, None, None) is setup
    calibration = device.infer_grasps(np.zeros((9, 3)), effector='arm')['geometry']
    geometry_file = tmp_path / 'geometry.json'
    geometry_file.write_text(json.dumps(calibration))
    episode = Episode(assemble_connection(with_grasp_model(setup, 'http://127.0.0.1:1', str(geometry_file))))
    try:
        connection = attached(episode, monkeypatch)
        output = connection.robot.actions.infer_grasps(np.zeros((9, 3)), effector='arm', opening=.5)
        assert output['grasps'].shape == (1, 4, 4) and episode.action_count == 0
        assert output['geometry']['entry_opening'] == .5
        assert connection.robot.actions.read_gripper_width(effector='arm', opening=.5) == .04
        assert episode.action_count == 0
        _, _, _, proposal = robot_and_proposal()
        assert connection.robot.grasp_proposal(proposal).success
        assert episode.action_count == 4
        assert connection.robot.state.effectors['arm'].gripper.holding
    finally:
        episode.close()


def test_inference_unavailability_does_not_disable_native_motion(tmp_path, monkeypatch):
    device = ModelDevice()
    setup = AdapterSetup(RobotSpec(DeviceRobot, device, {'effectors': {'arm': .08}}))
    geometry_file = tmp_path / 'geometry.json'
    geometry_file.write_text(json.dumps(device.infer_grasps(np.zeros((9, 3)), effector='arm')['geometry']))
    episode = Episode(assemble_connection(with_grasp_model(setup, 'http://127.0.0.1:1', str(geometry_file))))

    def unavailable(*args, **kwargs):
        raise OperationStopped('unknown', 'Model service unavailable')

    monkeypatch.setattr(device, 'infer_grasps', unavailable)
    try:
        connection = attached(episode, monkeypatch)
        with pytest.raises(OperationStopped, match='unavailable'):
            connection.robot.actions.infer_grasps(np.zeros((9, 3)), effector='arm')
        assert connection.error is None and episode.action_count == 0
        assert connection.robot.move_to(Pose((0., 0., .5), (0., 0., 0., 1.))).success
    finally:
        episode.close()


def test_surface_entries_keep_sideways_directions_and_distinct_wrists():
    y, z = np.meshgrid(np.linspace(-.02, .02, 9), np.linspace(.28, .32, 9))
    points = np.column_stack((np.full(y.size, .1), y.ravel(), z.ravel()))
    current = Pose((.4, 0., .4), (0., 0., 0., 1.))
    candidates = geometric_grasps(points, current, .08, .06, .008,
                                  viewpoint=(.5, 0., .3), symmetric_jaws=True)
    surface = [c for c in candidates if 'surface_approach' in c['geometry_parameters']]
    assert surface and any(np.dot(Rotation.from_quat(c['target'].quaternion).as_matrix()[:, 2],
                                  (-1., 0., 0.)) > .99 for c in surface)
    ranked = rank_grasps(candidates, current, limit=12)
    assert any('surface_approach' in c['geometry_parameters'] for c in ranked)
    assert any(c['geometry_parameters'].get('jaw_half_turn') for c in ranked)
    for c in surface:
        direction = Rotation.from_quat(c['target'].quaternion).as_matrix()[:, 2]
        assert np.allclose(np.asarray(c['target'].position) - c['pregrasp'].position, direction * .068)


def test_entry_geometry_translates_fingers_without_mutating_calibration():
    _, device, _, _ = robot_and_proposal()
    geometry = device.read_grasp_geometry(effector='arm')
    geometry['sweep_volume_params'].update(extents_mid=[.1, .2, .2], offset_mid=[0., 0., 0.])
    body = {'name': 'finger', 'role': 'finger', 'bounds': [[.04, 0., 0.], [.05, .01, .1]],
            'planes': [[-1., 0., 0., .04], [1., 0., 0., -.05]],
            'closing_translation_m': [-.04, 0., 0.]}
    geometry['collision_bodies'] = [body]
    halfway = geometry_at_opening(geometry, .5)
    assert halfway['sweep_volume_params']['extents_open'] == [.1, .2, .2]
    assert np.allclose(halfway['sweep_volume_params']['extents_mid'], [.05, .2, .2])
    assert np.allclose(halfway['collision_bodies'][0]['bounds'][0], [.02, 0., 0.])
    planes = np.asarray(halfway['collision_bodies'][0]['planes'])
    assert np.all(planes[:, :3] @ [.025, 0., 0.] + planes[:, 3] <= 1e-9)
    assert geometry['collision_bodies'][0]['bounds'][0][0] == .04
    del body['closing_translation_m']
    with pytest.raises(OperationStopped, match='calibrated finger travel'):
        geometry_at_opening(geometry, .5)


def test_selected_entry_opening_is_executed_and_measured(monkeypatch):
    robot, device, _, proposal = robot_and_proposal()
    proposal['opening'] = .5
    assert robot.grasp_proposal(proposal).success
    assert [args['opening'] for name, args in device.commands if name == 'set_gripper'] == [.5, 0.]
    robot, device, _, proposal = robot_and_proposal()
    original = device.set_gripper

    def wrong_opening(opening, **kwargs):
        original(opening, **kwargs)
        device.state = replace(device.state, gripper=replace(device.state.gripper, opening=.2))
        return Result('success')

    monkeypatch.setattr(device, 'set_gripper', wrong_opening)
    assert robot.grasp_proposal(proposal).status == 'unknown'
    assert not any(name == 'move_tcp' for name, _ in device.commands)


def test_contact_feedback_distinguishes_stall_from_collision_without_extra_motion(monkeypatch):
    robot, device, _, proposal = robot_and_proposal()
    assert robot.grasp_proposal(proposal).success
    before = device.state.pose
    device.commands.clear()

    def stalled(target, **kwargs):
        device.commands.append(('move_tcp', {'target': target}))
        return Result('failure', 'Not reached', before)

    monkeypatch.setattr(device, 'move_tcp', stalled)
    result = robot.pull((1., 0., 0.), distance=.1)
    assert result.status == 'failure' and result.value == before
    assert 'insufficient forward TCP progress' in result.message
    assert '0.0000/0.1000 m' in result.message and 'holding=True' in result.message
    assert 'collision' not in result.message and len(device.commands) == 1
    result = robot.turn_about((before.position[0] - .2, before.position[1], before.position[2]),
                              (0., 0., 1.), .4)
    assert result.value == before and 'insufficient angular TCP progress' in result.message
    assert '0.0000/0.4000 rad' in result.message and 'wrist error=' in result.message


def test_ordinary_grasp_uses_calibrated_width_including_closed_pad_gap(monkeypatch):
    robot, device, target, _ = robot_and_proposal()
    monkeypatch.setattr(device, 'read_gripper_width', lambda *, effector, opening: .02 + .06 * opening)
    target = replace(target, measurement=replace(target.region, extent=(.046, .046, .02)))
    assert robot.grasp(target, opening=.5).success
    assert device.commands[0][1]['opening'] == .5
