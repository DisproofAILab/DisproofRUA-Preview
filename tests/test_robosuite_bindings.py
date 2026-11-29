"""Optional native checks: run in the isolated robosuite 1.5.2 environment."""
from dataclasses import replace
from importlib.metadata import version
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('robosuite')
if version('robosuite') != '1.5.2':
    pytest.skip('Requires the separate robosuite 1.5.2 environment', allow_module_level=True)

from adapter.robosuite.binding import (make_env, calibrate_grippers, RoboSuiteRobotActions, open_adapter)
from adapter.robosuite.grasp import export_grasp_geometry, opening_configuration, validate_opening_samples
import adapter.robosuite.grasp as grasp_geometry
from disproof_rua.client import decode, encode
from disproof_rua.server import assemble_connection, Episode
from disproof_rua.types import OperationStopped


@pytest.fixture(scope='module', params=['Sawyer', 'Baxter', 'Tiago'])
def hand_config(request, tmp_path_factory):
    robot = request.param
    directory = tmp_path_factory.mktemp(robot)
    case = {'task': 'Lift' if robot == 'Sawyer' else 'TwoArmLift', 'embodiment': robot, 'seed': 71}
    env = make_env(case)
    try:
        env.reset()
        calibration = calibrate_grippers(env)
        geometry = export_grasp_geometry(RoboSuiteRobotActions(env, calibration))
    finally:
        env.close()
    for name, data in [('calibration', calibration), ('geometry', geometry)]:
        (directory / (name + '.json')).write_text(json.dumps(data))
    return {'case': case, 'gripper_calibration_path': str(directory / 'calibration.json'),
            'grasp_geometry_path': str(directory / 'geometry.json')}


def test_measured_jaw_curves_and_scratch_fk_match_native_hardware(hand_config):
    with open_adapter(hand_config) as setup:
        robot = assemble_connection(setup).robot
        actions = robot.actions
        env = actions.native_env
        assert hasattr(robot, 'propose_grasps')
        for name in actions.arms:
            for opening in [.25, .5, .75, 1.]:
                assert actions.set_gripper(opening, effector=name, duration_s=8., tolerance=.003).success
                grip = actions.read_gripper(effector=name)
                before = (env.sim.data.qpos.copy(), env.sim.data.ctrl.copy(), env.sim.data.time, setup.evaluator.steps)
                geometry = actions.read_grasp_geometry(effector=name, opening=opening)
                assert abs(geometry['sweep_volume_params']['extents_open'][0] - grip.width_m) < .002
                # Requested 0.003 normalized tolerance, plus sub-mm native
                # end-stop overshoot hidden by normalized [0, 1] clipping.
                assert abs(actions.read_gripper_width(effector=name, opening=opening) - grip.width_m) < .001
                assert np.array_equal(before[0], env.sim.data.qpos)
                assert np.array_equal(before[1], env.sim.data.ctrl)
                assert before[2:] == (env.sim.data.time, setup.evaluator.steps)
                binding = actions.grasp_geometry['effectors'][name]
                for _, vertices, planes in actions.grasp_geometry_model.posed(binding, name, grip.opening):
                    assert np.max(vertices @ planes[:, :3].T + planes[:, 3]) < 1e-6
            if len(actions.arms) == 2:
                other = next(n for n in actions.arms if n != name)
                with pytest.raises(ValueError, match='does not match'):
                    actions.grasp_geometry_model.validate(actions.grasp_geometry['effectors'][other], name)


def test_unknown_effector_is_recoverable_and_does_not_advance_simulation(hand_config):
    with open_adapter(hand_config) as setup:
        connection = assemble_connection(setup)
        episode = Episode(connection, evaluator=setup.evaluator, case_timeout_s=None)
        actions = connection.robot.actions
        valid = next(iter(actions.arms))
        invalid = 'right' if list(actions.arms) == ['arm'] else 'arm'
        before = (actions.native_env.sim.data.time, setup.evaluator.steps)
        rejected = episode.action('robot', 'read_tcp', kwargs={'effector': invalid})
        assert rejected['error']['type'] == 'operation'
        assert connection.error is None and episode.stop_reason() is None
        measured = episode.action('robot', 'read_tcp', kwargs={'effector': valid})
        assert measured['error'] is None
        with pytest.raises(OperationStopped, match='declared effector'):
            actions.analyze_motion([measured['value']], np.empty((0, 3)), effector=invalid)
        assert before == (actions.native_env.sim.data.time, setup.evaluator.steps)


def test_intended_jaw_curve_reaches_inference_and_real_curobo(hand_config, monkeypatch):
    python = os.environ.get('DISPROOF_RUA_TEST_CUROBO_PYTHON')
    if python is None:
        pytest.skip('Set DISPROOF_RUA_TEST_CUROBO_PYTHON to check the isolated cuRobo worker')
    received = []

    def inference_boundary(url, *, json, **kwargs):
        payload = decode(json)
        received.append(payload['sweep_volume_params'])
        cloud = np.asarray(payload['points'], dtype=np.float32)
        prediction = {'grasps': np.eye(4)[None], 'scores': np.array([.5]),
                      'provenance': {'points_sha256': hashlib.sha256(cloud.tobytes()).hexdigest()}}
        return SimpleNamespace(is_error=False, json=lambda: {'value': encode(prediction)})

    monkeypatch.setattr('adapter.common.grasp_model.httpx.post', inference_boundary)
    config = {**hand_config, 'curobo_python': python, 'grasp_model_endpoint': 'http://127.0.0.1:1'}
    with open_adapter(config) as setup:
        actions = setup.robot.actions
        env = actions.native_env
        for name in actions.arms:
            for opening in [.25, .5, .75, 1.]:
                assert actions.set_gripper(opening, effector=name, duration_s=8., tolerance=.003).success
                before = (env.sim.data.qpos.copy(), env.sim.data.ctrl.copy(), env.sim.data.time, setup.evaluator.steps)
                configured = opening_configuration(actions.calibration[name], opening)
                geometry = actions.read_grasp_geometry(effector=name, opening=opening)
                prediction = actions.infer_grasps(np.zeros((9, 3)), effector=name, opening=opening)
                assert prediction['grasps'].shape == (1, 4, 4)
                assert received[-1] == geometry['sweep_volume_params']
                report = actions.analyze_motion([actions.read_tcp(effector=name)], np.empty((0, 3)),
                                                effector=name, opening=opening)
                assert report['libraries']['curobo']
                assert report['assumed_gripper_joints'] == configured['joints']
                binding = actions.grasp_geometry['effectors'][name]
                actions.grasp_geometry_model.posed(binding, name, opening)
                for joint, expected in report['assumed_gripper_joints'].items():
                    index = env.sim.model.joint_name2id(joint)
                    assert actions.grasp_geometry_model.data.qpos[env.sim.model.jnt_qposadr[index]] == expected
                assert np.array_equal(before[0], env.sim.data.qpos)
                assert np.array_equal(before[1], env.sim.data.ctrl)
                assert before[2:] == (env.sim.data.time, setup.evaluator.steps)
            measured = actions.analyze_motion([actions.read_tcp(effector=name)], np.empty((0, 3)), effector=name)
            assert measured['assumed_opening'] is None
            for joint, value in measured['assumed_gripper_joints'].items():
                assert value == float(env.sim.data.get_joint_qpos(joint))


def test_incomplete_or_inconsistent_jaw_calibration_is_rejected(hand_config):
    calibration = json.loads(Path(hand_config['gripper_calibration_path']).read_text())
    for hand in calibration['effectors'].values():
        joints = tuple(hand['opening_samples'][0]['joints'])
        missing = {k: v for k, v in hand.items() if k != 'opening_samples'}
        with pytest.raises(ValueError, match='Recalibrate'):
            validate_opening_samples(missing, joints)
        corrupt = json.loads(json.dumps(hand))
        corrupt['opening_samples'][1]['width_m'] += .01
        with pytest.raises(ValueError, match='consistent measured'):
            validate_opening_samples(corrupt, joints)
        with pytest.raises(ValueError, match='consistent measured'):
            validate_opening_samples(hand, ['unrelated_hand_joint'])
        for opening in [float('nan'), -.1, 1.1]:
            with pytest.raises(ValueError, match='normalized'):
                opening_configuration(hand, opening)


def test_hardware_fingerprint_tolerates_roundoff_but_detects_geometry_changes(hand_config, monkeypatch):
    with open_adapter(hand_config) as setup:
        actions = setup.robot.actions
        name = next(iter(actions.arms))
        original = grasp_geometry.collision_vertices
        reference = grasp_geometry.hardware_signature(actions, name)

        def rounded_vertices(model, geom):
            points = original(model, geom).copy()
            points[0, 1] += 1e-17
            return points

        monkeypatch.setattr(grasp_geometry, 'collision_vertices', rounded_vertices)
        assert grasp_geometry.hardware_signature(actions, name) == reference

        def changed_vertices(model, geom):
            points = original(model, geom).copy()
            points[0, 1] += .0001
            return points

        monkeypatch.setattr(grasp_geometry, 'collision_vertices', changed_vertices)
        assert grasp_geometry.hardware_signature(actions, name) != reference


@pytest.mark.parametrize('robot,task', [('Sawyer', 'Wipe'), ('Baxter', 'TwoArmPegInHole'), ('Tiago', 'TwoArmPegInHole')])
def test_fixed_tools_ignore_global_grasp_service_without_fabricating_grippers(robot, task):
    config = {'case': {'task': task, 'embodiment': robot, 'seed': 72},
              'grasp_model_endpoint': 'http://127.0.0.1:1', 'grasp_geometry_path': '/unused/fixed-tool.json'}
    with open_adapter(config) as setup:
        body = assemble_connection(setup).robot
        assert not body.max_opening_m
        assert all(arm.gripper is None for arm in body.state.effectors.values())
        assert not hasattr(body, 'set_gripper') and not hasattr(body, 'propose_grasps')


def test_tiago_moves_in_world_coordinates_after_elevation(hand_config):
    if hand_config['case']['embodiment'] != 'Tiago':
        pytest.skip('Only Tiago has a mobile lifting support')
    with open_adapter(hand_config) as setup:
        body = assemble_connection(setup).robot
        start = body.actions.read_elevation()
        assert body.adjust_height(start.height_m + .03).success
        pose = body.actions.read_base()
        target = replace(pose, position=(pose.position[0] - .08, pose.position[1], pose.position[2]))
        result = body.navigate(target, timeout_s=12.)
        assert result.success, result
        assert abs(result.value.position[0] - pose.position[0]) > .04
        assert abs(body.actions.read_elevation().height_m - (start.height_m + .03)) < .01
        for name in body.home:
            assert body.return_home(effector=name).success
