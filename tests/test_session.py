"""Device execution keeps measured effects even when commands fail or clients leave."""
from abc import ABC, abstractmethod
from dataclasses import replace
import json
import time

import pytest

from disproof_rua import client
from devices import make_episode, TaskDouble
from disproof_rua.types import BackendError, EpisodeEnded, OperationStopped, Pose, Result
from disproof_rua.robot.actions import CartesianMotion, GripperControl
from devices import DeviceRobot
from devices import ActionsDouble


def attached(session, monkeypatch):
    def request(path, command, **kwargs):
        return getattr(session, command)(**kwargs)
    monkeypatch.setenv('DISPROOF_RUA_SOCKET', '/unused-test-socket')
    monkeypatch.setattr(client, 'request', request)
    return client.connect()


def test_unlimited_wall_clock_keeps_native_and_action_limits(case, adapter):
    session = make_episode(case, adapter, case_timeout_s=None, max_actions=1)
    assert session.deadline == float('inf')
    assert session.stop_reason() is None
    session.action('robot', 'set_gripper', args=(.5,), kwargs={'effector': 'arm'})
    assert session.stop_reason() == 'action_limit'
    session.close()


def test_native_budget_refreshes_without_spending_control_steps(case, adapter, monkeypatch):
    session = make_episode(case, adapter)
    session.evaluator.step_limit = 3
    used = [0]
    monkeypatch.setattr(type(session.evaluator), 'steps', property(lambda self: used[0]))
    connection = attached(session, monkeypatch)
    assert connection.budget == {'used': 0, 'limit': 3, 'remaining': 3}
    assert session.state()['budget'] == connection.budget
    assert used[0] == 0
    original = adapter.set_gripper
    def move(*args, **kwargs):
        used[0] += 2
        return original(*args, **kwargs)
    adapter.set_gripper = move
    connection.robot.set_gripper(.5)
    assert connection.budget == {'used': 2, 'limit': 3, 'remaining': 1}
    assert attached(session, monkeypatch).budget == connection.budget
    used[0] = 3
    session.evaluator.truncated = True
    assert attached(session, monkeypatch).budget == {'used': 3, 'limit': 3, 'remaining': 0}
    assert session.state()['stop_reason'] == 'horizon'
    session.close()


@pytest.mark.parametrize('native_ended', [False, True])
def test_finish_stops_control_without_changing_native_result(case, adapter, monkeypatch, native_ended):
    session = make_episode(case, adapter)
    session.evaluator.step_limit = 30
    connection = attached(session, monkeypatch)
    connection.robot.set_gripper(.5)
    session.evaluator.native_success = native_ended
    budget = connection.budget
    assert connection.finish() is None
    connection.finish()  # Idempotent and does not close the status socket yet.
    state = session.state()
    reason = 'native_success' if native_ended else 'model_done'
    assert state['episode_ended'] and state['stop_reason'] == reason
    assert state['budget'] == budget and state['native_success'] is native_ended
    with pytest.raises(EpisodeEnded, match=reason):
        client.connect().robot.set_gripper(.8)
    assert session.action_count == 1 and len(adapter.commands) == 1
    result = session.close()
    assert result.status == reason and result.sim_steps == 1
    assert result.native_success is native_ended
    events = [json.loads(line) for line in session.trace.records]
    assert sum(e['kind'] == 'finish_requested' for e in events) == (not native_ended)


def test_disabled_action_budget_still_obeys_native_termination(case, adapter):
    session = make_episode(case, adapter, max_actions=None, case_timeout_s=None)
    for _ in range(257):
        reply = session.action('robot', 'set_gripper', args=(.5,), kwargs={'effector': 'arm'})
        assert reply.get('error') is None
    assert session.action_count == 257 and session.stop_reason() is None
    session.evaluator.truncated = True
    assert session.stop_reason() == 'horizon'
    reply = session.action('robot', 'set_gripper', args=(.5,), kwargs={'effector': 'arm'})
    assert reply['error'] == {'type': 'ended', 'message': 'horizon'}
    assert session.action_count == 257
    session.close()


def test_native_failure_terminates_before_the_execution_horizon(case, adapter, monkeypatch):
    from disproof_rua.types import TaskResult
    session = make_episode(case, adapter)
    monkeypatch.setattr(session.evaluator, 'evaluate', lambda: TaskResult(False, terminated=True))
    assert session.stop_reason() == 'native_failure'
    assert session.state()['episode_ended'] is True
    response = session.action('robot', 'set_gripper', args=(0.,), kwargs={'effector': 'arm'})
    assert response['error'] == {'type': 'ended', 'message': 'native_failure'}
    assert session.action_count == 0
    assert session.close().status == 'native_failure'


@pytest.mark.parametrize('direct', [False, True])
@pytest.mark.parametrize('outcome', ['success', 'failure', 'unknown', 'stopped', 'crash', 'timeout'])
def test_all_action_outcomes_refresh_actual_state(case, adapter, monkeypatch, direct, outcome):
    measured = Pose((.1, .2, .45), adapter.state.pose.quaternion)
    def move(target, **kwargs):
        adapter.state = replace(adapter.state, pose=measured)
        if outcome == 'crash':
            raise RuntimeError('controller fault after motion')
        if outcome == 'timeout':
            time.sleep(.2)
        if outcome == 'stopped':
            raise OperationStopped('failure', 'Stopped partway')
        return Result(outcome, 'Measured partial motion')
    adapter.move_tcp = move
    session = make_episode(case, adapter, action_timeout_s=.03)
    connection = attached(session, monkeypatch)
    before = connection.robot.state
    target = Pose((.1, .2, .8), measured.quaternion)
    def run():
        return (connection.robot.actions.move_tcp(target, effector='arm') if direct else connection.robot.move_to(target))
    if outcome in {'crash', 'timeout'}:
        with pytest.raises(BackendError, match='controller fault|timed out'):
            run()
    else:
        result = run()
        assert result.status == ('failure' if outcome == 'stopped' else outcome)
    assert connection.robot.pose == session.connection.robot.pose == measured
    assert before.pose.position[2] == .4 and connection.robot.located
    assert adapter.observations == 0 and session.action_count == 1
    assert json.loads(session.trace.records[-1])['payload']['robot']['state']['pose']['position'][2] == .45
    timings = [json.loads(line)['payload'] for line in session.trace.records
               if json.loads(line)['kind'] == 'robotics_timing']
    assert all(item['ended_s'] >= item['started_s'] for item in timings)
    if outcome == 'timeout':
        assert sum(item['ended_s'] - item['started_s'] for item in timings) >= .02
    session.close()


@pytest.mark.parametrize('outcome', ['success', 'failure', 'crash'])
@pytest.mark.parametrize('sensor', ['exception', 'invalid'])
def test_refresh_failure_never_hides_original_error(case, adapter, monkeypatch, outcome, sensor):
    original = adapter.set_gripper
    def move(*args, **kwargs):
        original(*args, **kwargs)
        if outcome == 'crash':
            raise RuntimeError('original controller failure')
        return Result(outcome, 'original action result')
    def read(*, effector):
        if adapter.sequence:
            if sensor == 'invalid':
                return None
            raise RuntimeError('measurement failed')
        return adapter.state.gripper
    adapter.set_gripper, adapter.read_gripper = move, read
    session = make_episode(case, adapter)
    connection = attached(session, monkeypatch)
    before = connection.robot.state
    with pytest.raises(BackendError if outcome == 'crash' else OperationStopped,
                       match='state refresh failed:.*(measurement failed|requires measured)') as error:
        connection.robot.set_gripper(.5)
    if outcome == 'crash':
        assert 'original controller failure' in str(error.value)
    elif outcome == 'failure':
        assert 'Action failure: original action result' in str(error.value)
    assert adapter.state.gripper.opening == .5
    assert not connection.robot.located and connection.robot.state is before
    with pytest.raises(OperationStopped, match='unavailable'):
        _ = connection.robot.pose
    session.close()


def test_failed_perception_keeps_snapshot_unavailable_after_reconnect(case, adapter, monkeypatch, tmp_path):
    from disproof_rua.camera import library as camera_library
    session = make_episode(case, adapter)
    connection = attached(session, monkeypatch)
    camera = connection.cameras['scene']
    observed = camera.observe(save_path=str(tmp_path / 'first'))
    assert observed.success
    old = observed.value['objects'][0]
    def failed(frame):
        raise ValueError('perception failed after capture')
    monkeypatch.setattr(camera_library, 'detect_objects', failed)
    assert not camera.observe(save_path=str(tmp_path / 'second')).success
    reconnected = client.connect().cameras['scene']
    assert reconnected.status == camera.status == 'missing'
    assert not reconnected.get(old.id).located and old.located
    assert not (tmp_path / 'second').exists() and adapter.observations == 2
    session.close()


@pytest.mark.parametrize('fault', ['device', 'connection'])
def test_camera_device_faults_raise_ordinary_exceptions(case, adapter, monkeypatch, tmp_path, fault):
    session = make_episode(case, adapter)
    connection = attached(session, monkeypatch)
    def broken(*args, **kwargs):
        raise OSError('camera disconnected')
    if fault == 'device':
        adapter.capture = broken
    else:
        monkeypatch.setattr(client, 'request', broken)
    with pytest.raises(BackendError, match='camera disconnected'):
        connection.cameras['scene'].observe(save_path=str(tmp_path / 'image'))
    assert connection.cameras['scene'].status == 'missing' and connection.error
    assert not (tmp_path / 'image').exists()
    session.close()


def test_operation_failure_is_inspectable_and_next_action_can_run(case, adapter, monkeypatch):
    adapter.fail_motion = True
    session = make_episode(case, adapter)
    connection = attached(session, monkeypatch)
    result = connection.robot.return_home()
    assert result.status == 'failure'
    assert connection.robot.set_gripper(.8).success
    assert connection.robot.state.effectors['arm'].gripper.opening == .8 and session.action_count == 2
    session.close()


@pytest.mark.parametrize('ending', ['native_success', 'horizon', 'action_limit', 'case_timeout'])
def test_service_limits_cannot_be_bypassed_by_a_new_connection(case, adapter, monkeypatch, ending):
    session = make_episode(case, adapter, max_actions=1 if ending == 'action_limit' else 10)
    connection = attached(session, monkeypatch)
    connection.robot.set_gripper(.5)
    session.evaluator.native_success = ending == 'native_success'
    session.evaluator.truncated = ending == 'horizon'
    if ending == 'case_timeout':
        session.deadline = time.monotonic() - 1
    connection = client.connect()
    assert connection.robot.state.effectors['arm'].gripper.opening == .5
    with pytest.raises(EpisodeEnded, match=ending):
        connection.robot.set_gripper(.8)
    assert session.close().status == ending and session.action_count == 1


def test_only_declared_actions_are_exposed_and_bad_arguments_do_not_move(case, adapter, monkeypatch):
    session = make_episode(case, adapter)
    connection = attached(session, monkeypatch)
    with pytest.raises(TypeError):
        connection.robot.actions.move_tcp(nonexistent=True)
    with pytest.raises(KeyError):
        session.action('robot', 'reset')
    assert session.action_count == 0 and not adapter.commands
    assert not hasattr(session, 'execute_program')
    session.close()


class PulseActions(ABC):
    @abstractmethod
    def pulse(self, strength: int) -> Result: ...


class PulseAdapter(ActionsDouble, PulseActions):
    def pulse(self, strength):
        self.state = replace(self.state, gripper=replace(self.state.gripper, opening=strength / 10))
        return Result('success')


def test_new_action_interface_works_without_a_fixed_transport_registry(case, monkeypatch):
    from disproof_rua.robot import Robot, Motion, GripperMotion, actions as actions_module
    from disproof_rua.robot.skills import motion

    class PulseSkill:
        required_actions = (PulseActions,)

        def pulse_twice(self, strength):
            first = self.actions.pulse(strength)
            return self.actions.pulse(strength) if first.success else first

    # A new public SDK capability/interface needs no transport registration.
    monkeypatch.setattr(PulseActions, '__module__', actions_module.__name__)
    monkeypatch.setattr(actions_module, 'PulseActions', PulseActions, raising=False)
    monkeypatch.setattr(PulseSkill, '__module__', motion.__name__)
    monkeypatch.setattr(motion, 'PulseSkill', PulseSkill, raising=False)

    class PrivateHardware(Motion, GripperMotion, PulseSkill, Robot):
        pass

    session = make_episode(case, PulseAdapter(), robot_type=PrivateHardware)
    connection = attached(session, monkeypatch)
    assert connection.robot.pulse_twice(3).success
    assert connection.robot.state.effectors['arm'].gripper.opening == .3 and session.action_count == 2
    session.close()


def test_overlapping_interfaces_bind_once(case, adapter, monkeypatch):
    class Extended(CartesianMotion):
        pass
    from disproof_rua.robot import actions as actions_module
    monkeypatch.setattr(Extended, '__module__', actions_module.__name__)
    monkeypatch.setattr(actions_module, 'Extended', Extended, raising=False)
    monkeypatch.setattr(DeviceRobot, 'required_actions', (CartesianMotion, Extended, GripperControl))
    # This test device implements the extended ABC without changing transport code.
    Extended.register(ActionsDouble)
    session = make_episode(case, adapter)
    connection = attached(session, monkeypatch)
    assert connection.robot.return_home().success and session.action_count == 1
    session.close()


def test_conflicting_interfaces_fail_before_execution(case, adapter, monkeypatch):
    class Conflicting(ABC):
        @abstractmethod
        def read_tcp(self) -> Pose: ...
    Conflicting.register(ActionsDouble)
    monkeypatch.setattr(DeviceRobot, 'required_actions', (CartesianMotion, Conflicting))
    task = TaskDouble(adapter)
    with pytest.raises(TypeError, match='Conflicting'):
        make_episode(case, adapter, task=task)
    assert task.closed and not adapter.commands


def test_close_failures_are_archived_and_cleanup_is_idempotent(case, adapter):
    session = make_episode(case, adapter)
    session.evaluator.close_error = True
    result = session.close()
    assert result.status == 'error' and 'cleanup' in result.error
    assert session.close() is result
    assert json.loads(session.trace.records[-1])['payload']['error'] == result.error


def test_robotics_timer_excludes_client_work_and_counts_native_calls_once(case, adapter, monkeypatch):
    session = make_episode(case, adapter)
    original = adapter.set_gripper
    def slow_gripper(*args, **kwargs):
        time.sleep(.03)
        return original(*args, **kwargs)
    monkeypatch.setattr(adapter, 'set_gripper', slow_gripper)
    with session.trace.span('harness', 'task_timing'):
        connection = attached(session, monkeypatch)
        connection.robot.set_gripper(.5)
        time.sleep(.06)  # Perception, file handling or other client-side computation.
    measured = session.trace.timings()
    assert measured['robotics_time_s'] >= .03
    assert measured['agent_tools_time_s'] >= .06
    assert measured['model_time_s'] == measured['model_robotics_overlap_s'] == 0
    assert measured['task_time_s'] == pytest.approx(
        measured['robotics_time_s'] + measured['agent_tools_time_s'])
    session.close()


def test_episode_end_mid_action_keeps_measurements_without_device_fault(case, adapter, monkeypatch):
    session = make_episode(case, adapter)
    measured = replace(adapter.state, pose=Pose((.1, .2, .5), (0., 0., 0., 1.)))

    def move(*args, **kwargs):
        adapter.state = measured
        session.evaluator.native_success = True
        raise EpisodeEnded('native_success')

    adapter.move_tcp = move
    connection = attached(session, monkeypatch)
    with pytest.raises(EpisodeEnded, match='native_success'):
        connection.robot.return_home()
    assert connection.robot.state.effectors['arm'] == measured and connection.error is None
    result = session.close()
    assert result.native_success and result.status == 'native_success'


def test_evaluation_failure_still_closes_task(case, adapter, monkeypatch):
    session = make_episode(case, adapter)

    def fail():
        raise RuntimeError('evaluator failed')

    monkeypatch.setattr(session.evaluator, 'evaluate', fail)
    result = session.close()
    assert session.evaluator.closed and result.native_success is None
    assert result.status == 'error' and 'evaluator failed' in result.error


def test_device_specific_motion_default_is_visible_and_executed(case, adapter, monkeypatch):
    import inspect
    from disproof_rua.server import describe_device
    original = adapter.move_tcp
    def move(target, *, effector, timeout_s=10., position_tolerance_m=.01,
             rotation_tolerance_rad=.12, stop_on_stall=False):
        return original(target, effector=effector, timeout_s=timeout_s,
                        position_tolerance_m=position_tolerance_m,
                        rotation_tolerance_rad=rotation_tolerance_rad, stop_on_stall=stop_on_stall)
    adapter.move_tcp = move
    session = make_episode(case, adapter)
    connection = attached(session, monkeypatch)
    signature = inspect.signature(connection.robot.actions.move_tcp)
    assert signature.parameters['timeout_s'].default == 10.
    assert 'timeout_s: float = 10.0' in describe_device(session.connection.robot)['actions']['move_tcp']['signature']
    connection.robot.move_to(Pose((.1, .2, .7), (0., 0., 0., 1.)))
    assert adapter.commands[-1][1]['timeout_s'] == 10.
    session.close()
