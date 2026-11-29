"""Official RoboDojo contracts without Isaac, GPU or a model rollout."""
from contextlib import nullcontext
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from shutil import copyfile
import sys
from types import ModuleType, SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from adapter.common import perception
from adapter.robodojo import deploy, official
from test_robodojo_geometry import x5_assets
from disproof_rua import runner
from disproof_rua.client import request
from disproof_rua.server import Episode, assemble_connection
from disproof_rua.types import AdapterSetup, EpisodeEnded, Pose, Region, RobotSpec
from disproof_rua.utils import public_value


INSTRUCTION = "  ## Description\nUse the current randomized target.\n\n## Scoring\nPublic conditions.\n"


def observation(*, used=None, command=.8, offset=0.):
    rgb = np.zeros((4, 6, 3), dtype=np.uint8)
    views = {name: {"color": rgb, "intrinsic_matrix": [[100., 0., 3.], [0., 100., 2.], [0., 0., 1.]],
                    "extrinsic_matrix": np.eye(4)}
             for name in ("cam_head", "cam_left_wrist", "cam_right_wrist", "cam_extra")}
    state = {f"{side}_ee_pose": [offset, 0., .4, 1., 0., 0., 0.] for side in ("left", "right")}
    state.update({f"{side}_arm_joint_state": tuple(np.arange(6) + offset) for side in ("left", "right")})
    state.update({"left_ee_joint_state": [.1], "right_ee_joint_state": [.9], "hidden_body_pose": [5]})
    return {
        "vision": views, "state": state, "action": {"left_ee_joint_state": [command]},
        "instruction": "Short instruction is not the model task input.",
        "extra_info": {"detailed_instruction": INSTRUCTION, "private_checker": 89.},
        "additional_info": {"frequency": 25, **({"budget": {"limit": 50, "used": used}} if used is not None else {})},
    }


@pytest.fixture
def urdf(tmp_path, monkeypatch):
    path = tmp_path / "x5.urdf"
    fingers = ''.join(f'<joint name="joint{i}"><limit lower="0" upper=".044"/></joint>' for i in (7, 8))
    path.write_text(f'<robot name="x5">{fingers}</robot>')
    path.with_name('robot_config.yml').write_text('gripper_scale: [-0.01, 0.044]\ngripper_move: {sign: 1}\n')
    monkeypatch.setattr(official, "grasp_point_geometry",
                        lambda path: {"offset_m": .15, "closed_pad_gap_m": .0008})
    return path


def test_official_observation_keeps_all_cameras_and_joints_but_not_grading():
    obs = observation()
    snapshot = official.public_snapshot(obs)
    assert official.detailed_instruction(obs) == INSTRUCTION
    assert set(snapshot["cameras"]) == {"scene", "left_wrist", "right_wrist", "cam_extra"}
    frame = snapshot["cameras"]["left_wrist"]
    np.testing.assert_array_equal(frame.world_from_camera, np.diag([1., -1., -1., 1.]))
    assert frame.depth is None
    _, joints, jaw = snapshot["effectors"]["left"]
    assert joints == (0., 1., 2., 3., 4., 5.)
    assert jaw.commanded_opening == .8 and jaw.opening is jaw.width_m is jaw.holding is None
    assert "holding" not in public_value(jaw)
    assert snapshot["budget"] is None
    assert "private_checker" not in repr(snapshot) and "hidden_body_pose" not in repr(snapshot)


def test_no_fallback_to_short_text_or_depth():
    obs = observation()
    obs["extra_info"].pop("detailed_instruction")
    with pytest.raises(ValueError, match="detailed_instruction"):
        official.detailed_instruction(obs)
    obs["vision"]["cam_extra"]["depth"] = np.ones((4, 6))
    with pytest.raises(ValueError, match="RGB-only.*cam_extra"):
        official.public_snapshot(obs)


def test_measurement_and_budget_follow_official_feedback(urdf):
    sent = []
    peer = SimpleNamespace(send=sent.append, recv=lambda: official.public_snapshot(observation(used=1, offset=.05)))
    source = official.OfficialEpisode(peer, official.public_snapshot(observation(used=0)))
    actions = official.OfficialRobotActions(source, urdf, [-.01, .044], 1)
    robot = official.OfficialRoboDojoRobot.initialize(actions, effectors={"left": .0888, "right": .0888})
    assert robot.state.effectors["left"].joint_positions == (0., 1., 2., 3., 4., 5.)
    before = actions.read_tcp(effector="left")
    target = Pose((before.position[0] + .05, *before.position[1:]), before.quaternion)
    result = robot.move_to(target, effector="left")
    assert result.success
    assert sent[0]["left_ee_pose"] == pytest.approx([.05, 0., .4, 1., 0., 0., 0.])
    assert sent[0]["right_ee_pose"] == pytest.approx([0., 0., .4, 1., 0., 0., 0.])
    assert (source.steps, source.step_limit) == (1, 50)
    peer.recv = lambda: None
    with pytest.raises(EpisodeEnded, match="official_episode_ended"):
        source.step(sent[0])
    assert source.step_limit is None and source.evaluate() is None


@pytest.mark.parametrize('action_type', ['ee', 'joint'])
def test_official_adapter_builds_the_public_dual_x5_model_only_for_joint_control(x5_assets, monkeypatch, action_type):
    urdf = x5_assets / 'X5A.urdf'
    model = ET.parse(urdf)
    model.getroot().extend(ET.fromstring('''<robot>
      <link name="base"/>
      <joint name="joint1" type="revolute">
        <parent link="base"/><child link="link6"/><limit lower="-1" upper="1"/>
      </joint>
    </robot>'''))
    ET.SubElement(model.find("joint[@name='joint8']"), 'mimic', {'joint': 'joint7'})
    visual = ET.SubElement(model.find("link[@name='link6']"), 'visual')
    ET.SubElement(ET.SubElement(visual, 'geometry'), 'mesh', {'filename': 'package://x5/meshes/link6.STL'})
    model.write(urdf)
    sphere = {'center': [0., 0., 0.], 'radius': .02}
    urdf.with_name('curobo_tmp.yml').write_text(
        'robot_cfg:\n  kinematics:\n    collision_spheres:\n      link6: [{center: [0., 0., 0.], radius: .02}]\n'
        '    self_collision_ignore:\n      base: [link8]\n')

    snapshot = official.public_snapshot(observation(used=0))
    peer = SimpleNamespace(recv=lambda: {'instruction': INSTRUCTION, 'snapshot': snapshot})
    monkeypatch.setattr(official, 'Client', lambda *a, **kw: nullcontext(peer))
    planner_models, closed = [], []

    def planner(python, directory, description, read_state, **kwargs):
        planner_models.append(description)

        def fk(joints, links):
            assert set(links) == {'left_link6', 'right_link6'}
            assert joints == read_state()['joints']
            assert joints['right_joint7'] == pytest.approx(.0386)
            return {f'{hand}_link6': snapshot['effectors'][hand][0] for hand in ('left', 'right')}

        return SimpleNamespace(fk=fk, close=lambda: closed.append(directory.is_dir()))

    monkeypatch.setattr(official, 'CuroboPlanner', planner)
    config = {'action_type': action_type, 'x5_urdf': urdf, 'episode_socket': x5_assets / 'episode.sock',
              'case': {'instruction': INSTRUCTION}, 'gripper_scale': [-.01, .044], 'gripper_sign': 1}
    if action_type == 'joint':
        config.update(curobo_python='unused', x5_mounts=[
            {'default_root_pos': [0., .2, 0.], 'default_root_rot': [1., 0., 0., 0.]},
            {'default_root_pos': [0., -.2, 0.], 'default_root_rot': [2**-.5, 0., 0., 2**-.5]},
        ], x5_robot_config={'arm_joints_name': ['joint1'], 'gripper_joints_name': ['joint7', 'joint8'],
                            'gripper_move': {'mimic': ['joint8', 1., 0.]}, 'ee_link': 'link6'})

    with official.open_adapter(config) as setup:
        if action_type == 'ee':
            assert type(setup.robot.actions) is official.OfficialRobotActions
            assert not planner_models
            return
        assert isinstance(setup.robot.actions, official.PlannedOfficialActions)
        (description,) = planner_models
        path = Path(description['path'])
        merged = ET.parse(path)
        mesh_path = str((x5_assets / 'meshes/link6.STL').resolve())
        for hand, y, yaw in [('left', .2, 0.), ('right', -.2, np.pi / 2)]:
            mount = merged.find(f"joint[@name='{hand}_world']")
            assert mount.find('parent').get('link') == 'disproof_rua_world'
            assert mount.find('child').get('link') == f'{hand}_base'
            assert list(map(float, mount.find('origin').get('xyz').split())) == pytest.approx([0., y, 0.])
            assert list(map(float, mount.find('origin').get('rpy').split())) == pytest.approx([0., 0., yaw])
            assert merged.find(f"joint[@name='{hand}_joint8']/mimic").get('joint') == f'{hand}_joint7'
            flange = merged.find(f"link[@name='{hand}_link6']")
            assert [mesh.get('filename') for mesh in flange.iter('mesh')] == [mesh_path, mesh_path]
            binding = description['tcp_bindings'][hand]
            assert binding['tcp_body'] == f'{hand}_link6'
            assert binding['tcp_position'] == pytest.approx([.15007, 0., 0.])
            assert description['joint_limits'][f'{hand}_joint1'] == [-1., 1.]
            assert description['finger_positions'][f'{hand}_joint7'] == [0., .044]
            assert description['collision_spheres'][f'{hand}_link6'] == [sphere]
            assert (f'{hand}_base', f'{hand}_link8') in description['disabled_collision_pairs']
        assert all(left.split('_')[0] == right.split('_')[0]
                   for left, right in description['disabled_collision_pairs'])
    assert closed == [True] and not path.parent.exists()


def test_camera_reconstruction_is_not_used_for_motion(urdf, monkeypatch, tmp_path):
    obs = observation(used=0)
    obs['vision'] = {}
    for name, x in [('cam_head', 0.), ('cam_left_wrist', .12)]:
        extrinsics = np.eye(4)
        extrinsics[0, 3] = x
        obs['vision'][name] = {'color': np.zeros((48, 64, 3), dtype=np.uint8),
                               'intrinsic_matrix': [[100., 0., 32.], [0., 100., 24.], [0., 0., 1.]],
                               'extrinsic_matrix': extrinsics}
    updated = {**observation(used=1, offset=.02), 'vision': obs['vision']}
    replies = iter([{'instruction': INSTRUCTION, 'snapshot': official.public_snapshot(obs)},
                    official.public_snapshot(updated)])
    sent, image_calls, motion_calls = [], [], []
    peer = SimpleNamespace(recv=lambda: next(replies), send=sent.append)
    monkeypatch.setattr(official, 'Client', lambda *a, **kw: nullcontext(peer))
    monkeypatch.setattr(official, '_x5_planner_description', lambda *a: {})
    monkeypatch.setattr(official.PlannedOfficialActions, 'verify_planner_frame', lambda *a: None)

    def reconstruct(endpoint, arguments):
        image_calls.append(endpoint)
        return {'model': 'test-estimator', 'estimates': [
            {'depth_m': np.ones(view['rgb'].shape[:2]), 'confidence': np.ones(view['rgb'].shape[:2]),
             'intrinsics': view['intrinsics']} for view in arguments['views']]}

    monkeypatch.setattr(perception, 'image_request', reconstruct)

    def plan(targets, points, *, obstacles, **kwargs):
        motion_calls.append(('plan', points.shape, len(obstacles)))
        return {'status': 'found', 'trajectory': [{'left_joint1': .02}]}

    def check(trajectory, points, *, obstacles, **kwargs):
        motion_calls.append(('check', points.shape, len(obstacles)))
        return {'status': 'clear'}

    planner = SimpleNamespace(plan=plan, check_joint_path=check, close=lambda: None)
    monkeypatch.setattr(official, 'CuroboPlanner', lambda *a, **kw: planner)
    config = {'action_type': 'joint', 'x5_urdf': urdf, 'episode_socket': tmp_path / 'episode.sock',
              'case': {'instruction': INSTRUCTION}, 'gripper_scale': [-.01, .044], 'gripper_sign': 1,
              'x5_robot_config': {'arm_joints_name': [f'joint{i}' for i in range(1, 7)],
                                  'gripper_joints_name': ['joint7', 'joint8'],
                                  'gripper_move': {'mimic': ['joint8', 1., 0.]}},
              'x5_mounts': {}, 'curobo_python': 'unused', 'segmentation_endpoint': 'http://sam',
              'reconstruction_endpoint': 'http://rgb',
              'fixed_obstacles': [{'position': [0., 0., -.04], 'quaternion': [0., 0., 0., 1.],
                                   'extent': [1., 1., .08]}]}
    with official.open_adapter(config) as setup:
        connection = assemble_connection(setup)
        robot, camera = connection.robot, connection.cameras['scene']
        start = robot.state.effectors['left'].pose
        target = Pose((start.position[0] + .02, *start.position[1:]), start.quaternion)
        assert camera.observe(save_path=str(tmp_path / 'observation')).success
        assert robot.check_motion(target, effector='left')['status'] == 'found'
        assert not image_calls and not sent

        geometry = camera.reconstruct_region((250., 250., 750., 750.))
        assert len(geometry['points']) >= 9 and camera.frame.depth is None
        assert image_calls == ['http://rgb/reconstruct'] and not sent

        assert robot.move_to(target, effector='left').success
        assert motion_calls == [('plan', (0, 3), 1), ('check', (0, 3), 1)] * 2
        assert image_calls == ['http://rgb/reconstruct']
        assert sent[0]['left_arm_joint_state'][0] == pytest.approx(.02)


@pytest.mark.parametrize("blocked", [False, True])
def test_planned_controller_transmits_only_checked_joint_samples(urdf, blocked):
    sent, checked = [], []
    source = official.OfficialEpisode(SimpleNamespace(send=sent.append,
        recv=lambda: official.public_snapshot(observation(used=1, offset=.05))),
        official.public_snapshot(observation(used=0)))
    robot_config = {'arm_joints_name': [f'joint{i}' for i in range(1, 7)],
                    'gripper_joints_name': ['joint7', 'joint8'], 'gripper_move': {'mimic': ['joint8', 1., 0.]}}
    actions = official.PlannedOfficialActions(source, urdf, [-.01, .044], 1, robot_config, ())
    path = {name: idx + .01 for idx, name in enumerate(actions.arm_names['left'])}

    def check(samples, points, **kwargs):
        checked.extend(samples)
        return ({'status': 'collision', 'collision': {'kind': 'observed_environment'}, 'sample_index': 0}
                if blocked else {'status': 'clear'})

    actions.planner = SimpleNamespace(plan=lambda *a, **kw: {'status': 'found', 'trajectory': [path], 'dt': .04},
                                      check_joint_path=check)
    before = actions.read_tcp(effector='left')
    target = Pose((before.position[0] + .05, *before.position[1:]), before.quaternion)
    result = actions.move_tcp(target, effector='left')
    sample = {**path, **dict(zip(actions.arm_names['right'], range(6)))}
    assert checked == [sample]
    if blocked:
        assert not result.success and not sent
        assert 'No motion was sent' in result.message
        assert 'collision validation' in result.message and 'joint sample 0' in result.message
        assert result.value == before and source.steps == 0
    else:
        assert result.success
        assert sent[0]['left_arm_joint_state'] == list(path.values())
        assert sent[0]['right_arm_joint_state'] == list(range(6))
        assert not any(key.endswith('ee_pose') for key in sent[0])


@pytest.mark.parametrize('reason, message', [
    ('curobo_ik_not_found', 'no inverse kinematics solution for this target'),
    ('curobo_ik_outside_joint_limits', 'no joint solution inside the joint limits'),
    ('budget', 'only 1 fit the remaining budget'),
    ('tracking', 'Motion was sent but did not reach the target tolerance'),
])
def test_planned_controller_reports_where_movement_failed(urdf, reason, message):
    sent = []
    start = 49 if reason == 'budget' else 0
    peer = SimpleNamespace(send=sent.append,
                           recv=lambda: official.public_snapshot(observation(used=start + 1)))
    source = official.OfficialEpisode(peer, official.public_snapshot(observation(used=start)))
    config = {'arm_joints_name': [f'joint{i}' for i in range(1, 7)],
              'gripper_joints_name': ['joint7', 'joint8'], 'gripper_move': {'mimic': ['joint8', 1., 0.]}}
    actions = official.PlannedOfficialActions(source, urdf, [-.01, .044], 1, config, ())
    path = dict(zip(actions.arm_names['left'], range(6)))
    if reason in {'budget', 'tracking'}:
        plan = {'status': 'found', 'trajectory': [path] * (2 if reason == 'budget' else 1)}
    else:
        plan = {'status': 'not_found', 'stage': 'ik', 'reason': reason}
    actions.planner = SimpleNamespace(plan=lambda *a, **kw: plan,
                                      check_joint_path=lambda *a, **kw: {'status': 'clear'})
    before = actions.read_tcp(effector='left')
    target = Pose((.1, *before.position[1:]), before.quaternion)

    result = actions.move_tcp(target, effector='left', timeout_s=.04 if reason == 'tracking' else 8.)

    assert result.status == 'failure' and result.value == before and message in result.message
    assert len(sent) == (1 if reason == 'tracking' else 0)
    assert source.steps == start + len(sent)


@pytest.mark.parametrize('distance, rejected, paired', [(.02, False, False), (.10, False, False),
                                                         (.02, True, False), (.10, True, False), (.10, False, True)])
def test_motion_only_attempts_the_requested_target(urdf, distance, rejected, paired):
    sent, planned, checked = [], [], []
    peer = SimpleNamespace(send=sent.append,
                           recv=lambda: official.public_snapshot(observation(used=len(sent), offset=distance)))
    episode = official.OfficialEpisode(peer, official.public_snapshot(observation(used=0)))
    config = {'arm_joints_name': [f'joint{i}' for i in range(1, 7)],
              'gripper_joints_name': ['joint7', 'joint8'], 'gripper_move': {'mimic': ['joint8', 1., 0.]}}
    actions = official.PlannedOfficialActions(episode, urdf, [-.01, .044], 1, config, ())
    targets = {}
    for hand in ('left', 'right') if paired else ('left',):
        before = actions.read_tcp(effector=hand)
        targets[hand] = Pose((before.position[0] + distance, *before.position[1:]), before.quaternion)
    sample = {actions.arm_names[hand][0]: distance for hand in targets}

    def plan(goals, points, *, direct, **kwargs):
        planned.append((goals, direct))
        return {'status': 'found', 'trajectory': [sample]}

    def check(samples, points, **kwargs):
        checked.extend(samples)
        return {'status': 'collision', 'sample_index': 0} if rejected else {'status': 'clear'}

    actions.planner = SimpleNamespace(plan=plan, check_joint_path=check)
    if not paired:
        preview = actions.analyze_motion([targets['left']], np.empty((0, 3)), effector='left')
        assert preview['status'] == ('not_found' if rejected else 'found')
        assert 'trajectory' not in preview and not sent and episode.steps == 0
        assert planned == [(targets, True)]
        planned.clear()
        checked.clear()

    result = (actions.move_tcps(targets, timeout_s=.04) if paired else
              actions.move_tcp(targets['left'], effector='left', timeout_s=.04))
    assert planned == [(targets, True)] and len(checked) == 1
    assert result.success == (not rejected)
    assert episode.steps == len(sent) == (0 if rejected else 1)
    if sent:
        for hand in targets:
            assert sent[0][f'{hand}_arm_joint_state'][0] == checked[0][actions.arm_names[hand][0]] == distance


@pytest.fixture
def preview_rig(urdf, request):
    sent, planned, checked, fk_inputs = [], [], [], []
    native_steps = getattr(request, 'param', 2)
    offsets = [0., .02, .05] if native_steps == 2 else np.linspace(0., .05, native_steps + 1).tolist()
    peer = SimpleNamespace(send=sent.append, recv=lambda: official.public_snapshot(
        observation(used=len(sent), offset=offsets[min(len(sent), native_steps)])))
    source = official.OfficialEpisode(peer, official.public_snapshot(observation(used=0)))
    config = {'arm_joints_name': [f'joint{i}' for i in range(1, 7)],
              'gripper_joints_name': ['joint7', 'joint8'], 'gripper_move': {'mimic': ['joint8', 1., 0.]}}
    actions = official.PlannedOfficialActions(source, urdf, [-.01, .044], 1, config, ())
    left_joint = actions.arm_names['left'][0]

    def plan(goals, points, *, direct, **kwargs):
        planned.append((goals, direct))
        return {'status': 'found', 'trajectory': [{left_joint: offset} for offset in offsets[1:]]}

    def check(samples, points, **kwargs):
        checked.extend(samples)
        return {'status': 'clear', 'scope': {'obstacle_voxels': 0, 'static_obstacles': 1}}

    def fk_samples(joint_samples, links):
        joint_samples, links = [dict(joints) for joints in joint_samples], tuple(links)
        fk_inputs.append((joint_samples, links))
        output = []
        for joints in joint_samples:
            x = joints[left_joint]
            lateral = .03 if x == .02 else 0.
            output.append({link: Pose((x, lateral, .4), (0., 0., 0., 1.)) for link in links})
        return output

    actions.planner = SimpleNamespace(
        plan=plan, check_joint_path=check, fk_samples=fk_samples,
        description={'tcp_bindings': {'left': {'tcp_body': 'left_flange'}}},
    )
    before = actions.read_tcp(effector='left')
    target = Pose((before.position[0] + offsets[-1], *before.position[1:]), before.quaternion)
    connection = assemble_connection(AdapterSetup(RobotSpec(
        official.PlannedOfficialRoboDojoRobot, actions, {'effectors': {'left': .0888, 'right': .0888}}), {}))
    return SimpleNamespace(
        actions=actions, connection=connection, source=source, target=target, before=before,
        sent=sent, planned=planned, checked=checked, fk_inputs=fk_inputs,
    )


def test_move_preview_reports_model_geometry_and_executes_checked_samples_once(preview_rig):
    rig = preview_rig
    episode = Episode(rig.connection, rig.source, max_actions=3)
    try:
        reply = episode.action('robot', 'plan_move', (rig.target,), {'effector': 'left'})
        assert reply['error'] is None
        preview = reply['value']
        assert preview['status'] == 'found' and preview['plan_id']
        assert 'trajectory' not in preview
        assert preview['native_steps'] == 2
        assert preview['stages'][0]['scope']['obstacle_voxels'] == 0
        assert preview['commanded_opening'] == pytest.approx(.8)
        assert preview['model_jaw_width_m'] == pytest.approx(.0672)
        assert [sample['step'] for sample in preview['samples']] == [0, 1, 2]
        assert np.array([sample['tcp']['position'] for sample in preview['samples']]) == pytest.approx(
            np.array([rig.before.position, (.17, .03, .4), rig.target.position]))
        for sample in preview['samples']:
            pads = np.asarray(sample['gripper_pad_positions_m'])
            assert pads.mean(axis=0) == pytest.approx(sample['tcp']['position'])
            assert pads[1] - pads[0] == pytest.approx((0., .0672, 0.))
        [(fk_samples, links)] = rig.fk_inputs
        assert links == ('left_flange',)
        for checked, fk_joints in zip(rig.checked, fk_samples[1:], strict=True):
            assert {name: fk_joints[name] for name in checked} == checked
        assert rig.planned == [({'left': rig.target}, True)]
        assert (episode.action_count, rig.source.steps, rig.sent) == (0, 0, [])

        reply = episode.action('robot', 'execute_move', (preview['plan_id'],))
        assert reply['error'] is None
        assert reply['value'].success and reply['value'].value == rig.target
        assert (episode.action_count, rig.source.steps) == (1, 2)
        assert len(rig.planned) == 1 and len(rig.checked) == 2
        for command, sample in zip(rig.sent, rig.checked, strict=True):
            for hand in ('left', 'right'):
                assert command[f'{hand}_arm_joint_state'] == [
                    sample[name] for name in rig.actions.arm_names[hand]]

        reused = episode.action('robot', 'execute_move', (preview['plan_id'],))
        assert reused['error'] is None and not reused['value'].success
        assert rig.source.steps == len(rig.sent) == 2
    finally:
        episode.close()


@pytest.mark.parametrize('preview_rig', [10], indirect=True)
@pytest.mark.parametrize(('options', 'expected_count'), [
    ({}, 8),
    ({'sample_count': 2}, 2),
    ({'sample_count': None}, 11),
    ({'sample_count': 50}, 11),
], ids=['default', 'endpoints', 'all', 'clipped'])
def test_move_preview_sample_count_preserves_checked_route(preview_rig, options, expected_count):
    rig = preview_rig
    robot = rig.connection.robot
    preview = robot.plan_move(rig.target, effector='left', **options)
    assert preview['status'] == 'found'
    assert preview['native_steps'] == len(rig.checked) == 10
    steps = [sample['step'] for sample in preview['samples']]
    assert len(steps) == expected_count and steps == sorted(set(steps))
    assert (steps[0], steps[-1]) == (0, 10)
    if expected_count == 11:
        assert steps == list(range(11))
    [(fk_samples, links)] = rig.fk_inputs
    assert len(fk_samples) == expected_count and links == ('left_flange',)
    assert fk_samples[0] == rig.actions.read_planning_state()['joints']
    for step, fk_joints in zip(steps[1:], fk_samples[1:], strict=True):
        checked = rig.checked[step - 1]
        assert {name: fk_joints[name] for name in checked} == checked
    assert not rig.sent and rig.source.steps == 0

    assert robot.execute_move(preview['plan_id']).success
    assert rig.source.steps == len(rig.sent) == 10 and len(rig.planned) == 1


@pytest.mark.parametrize('sample_count', [0, 1, True, 2.0, '2'])
def test_move_preview_rejects_invalid_sample_count_before_planning(preview_rig, sample_count):
    rig = preview_rig
    preview = rig.connection.robot.plan_move(rig.target, effector='left', sample_count=sample_count)
    assert preview['status'] == 'not_found' and 'plan_id' not in preview
    assert not rig.planned and not rig.checked and not rig.fk_inputs and not rig.sent


@pytest.mark.parametrize('options', [
    {'timeout_s': '8'}, {'position_tolerance_m': None}, {'rotation_tolerance_rad': True},
])
def test_move_preview_rejects_invalid_motion_limits_before_planning(preview_rig, options):
    rig = preview_rig
    preview = rig.connection.robot.plan_move(rig.target, effector='left', **options)
    assert preview['status'] == 'not_found' and 'plan_id' not in preview
    assert not rig.planned and not rig.checked and not rig.fk_inputs and not rig.sent


def test_failed_preview_preserves_latest_successful_plan(preview_rig):
    rig = preview_rig
    robot = rig.connection.robot
    first = robot.plan_move(rig.target, effector='left')
    latest = robot.plan_move(rig.target, effector='left')
    rig.actions.planner.check_joint_path = lambda *args, **kwargs: {'status': 'collision'}
    rejected = robot.plan_move(rig.target, effector='left')

    assert rejected['status'] == 'not_found' and 'plan_id' not in rejected
    assert not robot.execute_move(first['plan_id']).success
    assert not rig.sent
    assert robot.execute_move(latest['plan_id']).success
    assert len(rig.sent) == 2


@pytest.mark.parametrize('change', ['step', 'scene'])
def test_move_preview_rejects_stale_plan_without_motion_or_replanning(preview_rig, change):
    rig = preview_rig
    robot = rig.connection.robot
    preview = robot.plan_move(rig.target, effector='left')
    if change == 'step':
        assert rig.actions.hold(duration_s=.04).success
    else:
        rig.actions.set_motion_scene(effector='right', contact=Region(0, rig.before, (.02, .02, .02)))
    sent_before = rig.sent.copy()
    result = robot.execute_move(preview['plan_id'])
    assert result.status == 'failure' and 'Preview the move again' in result.message
    assert rig.sent == sent_before and len(rig.planned) == 1 and len(rig.checked) == 2


def test_rejected_move_preview_has_no_executable_plan(preview_rig):
    rig = preview_rig
    rig.actions.planner.check_joint_path = lambda *args, **kwargs: {
        'status': 'collision', 'collision': {'kind': 'self'}, 'sample_index': 1,
    }
    preview = rig.connection.robot.plan_move(rig.target, effector='left')
    assert preview['status'] == 'not_found'
    assert 'plan_id' not in preview
    assert preview['stages'][0]['sample_index'] == 1
    assert not rig.fk_inputs and not rig.sent and rig.source.steps == 0


@pytest.fixture
def staged_policy(monkeypatch, tmp_path):
    """Load the staged policy without requiring the optional XPolicyLab checkout."""
    class ModelTemplate:
        pass

    template = ModuleType("XPolicyLab.model_template")
    template.ModelTemplate = ModelTemplate
    monkeypatch.setitem(sys.modules, template.__name__, template)

    source = Path(deploy.__file__).parent / "xpolicylab" / "model.py"
    staged = tmp_path / "model.py"
    copyfile(source, staged)
    spec = spec_from_file_location("staged_robodojo_model", staged)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    assert issubclass(module.Model, ModelTemplate)
    return module


@pytest.mark.parametrize("actor_exit", [None, "completed", "finish", "provider_failure"],
                         ids=["native-end", "agent-completed", "agent-finish", "provider-error"])
def test_official_episode_preserves_native_termination(staged_policy, monkeypatch, x5_assets, tmp_path,
                                                      settings, actor_exit):
    monkeypatch.setattr(staged_policy, "load_settings", lambda path: settings)
    config = x5_assets / 'robot_config.yml'
    with config.open('a') as stream:
        stream.write('gripper_scale: [-0.01, 0.044]\ngripper_move: {sign: 1}\n')
    received = []

    def agent(session):
        assert session.case["instruction"] == INSTRUCTION
        assert session.settings.max_actions is None
        assert session.settings.max_requests is None
        assert session.settings.case_timeout_s is None
        assert request(session.socket, "connect")["budget"] == {"used": 0, "limit": 50, "remaining": 50}
        jaw = request(session.socket, "action", device="robot", name="set_gripper",
                      kwargs={"effector": "left", "opening": 0., "duration_s": .04})
        received.append(jaw)
        assert request(session.socket, "state")["stop_reason"] is None
        if actor_exit == "completed":
            return runner.RunResult(session.case, codex_status="completed")
        if actor_exit == "finish":
            assert request(session.socket, "finish") == {}
            state = request(session.socket, "state")
            assert state["stop_reason"] == "model_done" and state["native_success"] is None
            assert state["budget"] == {"used": 1, "limit": 50, "remaining": 49}
            return runner.RunResult(session.case, codex_status="interrupted")
        if actor_exit == "provider_failure":
            return runner.RunResult(session.case, error="Model provider unavailable")
        end = request(session.socket, "action", device="robot", name="hold", kwargs={"duration_s": .04})
        assert end["error"]["message"] == "official_episode_ended"
        state = request(session.socket, "state")
        assert state["stop_reason"] == "official_episode_ended"
        assert state["native_success"] is None and "native_score" not in state
        return runner.RunResult(session.case)

    monkeypatch.setattr(runner, "execute_client", agent)
    policy = staged_policy.Model({"action_type": "ee", "env_cfg_type": "arx_x5", "disproof_rua_settings": "unused",
                                  "x5_urdf": str(x5_assets / "X5A.urdf"), "disproof_rua_output": str(tmp_path / "archive")})
    executed = []
    passive = actor_exit in {"completed", "finish"}
    end_at = 3 if passive else 2
    native = SimpleNamespace(num_envs=1, step_lim=50, take_action_cnt=[0],
                             is_episode_end=lambda: len(executed) == end_at)

    def take_action(action):
        executed.append(action)
        native.take_action_cnt[0] += 1

    def get_obs():
        command = executed[-1]["left_ee_joint_state"][0] if executed else .8
        return observation(command=command, offset=len(executed) / 100)  # Stock obs has no budget.

    calls = []
    def call(*, func_name, obs=None):
        calls.append(func_name)
        if func_name == "update_obs":
            policy.update_obs(obs)
        elif func_name == "trial_end":
            assert obs == {}
            policy.on_trial_end({"internal_score": 100})
        else:
            return getattr(policy, func_name)()

    native.take_action, native.get_obs = take_action, get_obs
    client = SimpleNamespace(call=call)
    if actor_exit == "provider_failure":
        with pytest.raises(RuntimeError, match="Model provider unavailable"):
            deploy.eval_one_episode(native, client)
        assert len(executed) == 1 and policy.trial is None
        return

    deploy.eval_one_episode(native, client)
    assert executed[0]["left_ee_joint_state"] == [0.]
    assert len(executed) == native.take_action_cnt[0] == end_at and native.step_lim == 50
    if passive:
        hold = executed[1]
        assert executed[2] == hold and calls.count("update_obs") == calls.count("get_action") == 2
        assert hold == {
            "left_arm_joint_state": pytest.approx([.01, 1.01, 2.01, 3.01, 4.01, 5.01]),
            "right_arm_joint_state": pytest.approx([.01, 1.01, 2.01, 3.01, 4.01, 5.01]),
            "left_ee_joint_state": [0.], "right_ee_joint_state": [.9],
        }
    reply, = received
    assert reply["value"].status == "unknown"
    assert reply["value"].value.commanded_opening == 0.
    assert reply["value"].value.opening is None
    assert reply["budget"] == {"used": 1, "limit": 50, "remaining": 49}
    assert policy.trial is None


def test_deploy_never_executes_past_native_termination():
    actions, calls = [], []
    command = {"left_ee_pose": [0., 0., 0., 1., 0., 0., 0.]}
    raw_obs = {"additional_info": {"frequency": 25}}
    env = SimpleNamespace(num_envs=1, step_lim=2, take_action_cnt=[0], get_obs=lambda: raw_obs)
    env.is_episode_end = lambda: env.take_action_cnt[0] == env.step_lim

    def take_action(action):
        actions.append(action)
        env.take_action_cnt[0] += 1

    env.take_action = take_action

    def call(*, func_name, obs=None):
        calls.append((func_name, obs))
        if func_name == "get_action":
            return None if len(calls) == 3 else [command]

    deploy.eval_one_episode(env, SimpleNamespace(call=call))
    assert actions == [command, command]
    assert raw_obs == {"additional_info": {"frequency": 25}}
    assert calls == [("reset", None),
                     ("update_obs", {"additional_info": {"frequency": 25, "budget": {"used": 0, "limit": 2}}}),
                     ("get_action", None),
                     ("get_action", None),
                     ("update_obs", {"additional_info": {"frequency": 25, "budget": {"used": 1, "limit": 2}}}),
                     ("get_action", None), ("trial_end", {})]


def test_action_poll_expires_without_changing_pending_feedback(staged_policy):
    action = {'left_ee_joint_state': [0.]}
    trial = object.__new__(staged_policy._Trial)
    trial.awaiting_feedback = False
    trial.peer = SimpleNamespace(poll=lambda wait: True, recv=lambda: action)
    trial._actor_finished = lambda: False
    assert trial.take_action(timeout_s=0.) is None
    assert trial.awaiting_feedback is False
    assert trial.take_action(timeout_s=.1) == [action]
    assert trial.awaiting_feedback is True
