"""Task lifecycle and per-tick budgets are independent of device drivers."""
import numpy as np
import pytest

from disproof_rua.types import EpisodeEnded

pytest.importorskip('libero.libero')

from adapter.libero_pro import binding as benchmark


@pytest.fixture
def native_task(tmp_path, case, monkeypatch):
    environments = []

    class NativeEnvironment:
        success_at = None
        fail_reset = False

        def __init__(self, **kwargs):
            self.steps = 0
            self.closed = False
            self.resets = 0
            environments.append(self)

        def seed(self, seed):
            self.seed_value = seed

        def reset(self):
            self.resets += 1
            if self.fail_reset:
                raise RuntimeError('reset failed')

        def set_init_state(self, state):
            self.initial_state = state

        def step(self, action):
            self.steps += 1
            return {'steps': self.steps}

        def check_success(self):
            return self.success_at is not None and self.steps >= self.success_at

        def close(self):
            self.closed = True

    monkeypatch.setattr(benchmark, 'OffScreenRenderEnv', NativeEnvironment)
    monkeypatch.setattr(benchmark.torch, 'load', lambda *args, **kwargs: [np.zeros(3)])
    task_case = {**case, 'benchmark': 'libero_pro', 'task': 'suite/task', 'max_steps': 12}
    for directory, suffix in [('bddl_files', '.bddl'), ('init_files', '.pruned_init')]:
        path = tmp_path / 'libero/libero' / directory / ('suite/task' + suffix)
        path.parent.mkdir(parents=True)
        path.touch()
    yield benchmark, NativeEnvironment, environments, task_case, tmp_path


@pytest.mark.parametrize('ending', ['horizon', 'native_success'])
def test_native_step_budget_interrupts_inside_a_long_action(native_task, ending):
    benchmark, native_type, environments, case, root = native_task
    if ending == 'native_success':
        native_type.success_at = 11
    task = benchmark.LiberoTask(case)
    task.initialize(root)
    native_env = task.native_env
    assert native_env.resets == 1 and task.steps == 10
    # A driver uses only the ordinary SDK method; it has no task/step dependency.
    with pytest.raises(EpisodeEnded, match=ending):
        for _ in range(100):
            native_env.step(np.zeros(7))
    assert native_env.steps == task.steps == (11 if ending == 'native_success' else 12)
    assert task.evaluate().success == (ending == 'native_success')
    task.close()
    task.close()
    assert native_env.closed
    with pytest.raises(EpisodeEnded, match='closed'):
        native_env.step(np.zeros(7))


@pytest.mark.parametrize('failure', ['reset', 'initial_state', 'already_successful'])
def test_failed_native_initialization_closes_resources(native_task, failure):
    benchmark, native_type, environments, case, root = native_task
    if failure == 'reset':
        native_type.fail_reset = True
    elif failure == 'initial_state':
        case = {**case, 'initial_state': 5}
    else:
        native_type.success_at = 1
    with pytest.raises((ValueError, RuntimeError)):
        benchmark.LiberoTask(case).initialize(root)
    assert len(environments) == 1 and environments[0].closed


def test_changed_frozen_libero_input_is_rejected_before_native_start(native_task):
    benchmark, native_type, environments, case, root = native_task
    case = {**case, 'bddl_sha256': 'incorrect-frozen-hash'}
    with pytest.raises(ValueError, match='Frozen LIBERO input changed'):
        benchmark.LiberoTask(case).initialize(root)
    assert environments == []


def test_frozen_libero_asset_paths_bind_to_the_current_installation(native_task, tmp_path):
    benchmark, native_type, environments, case, root = native_task
    xml = ('<mujoco><asset>'
           '<texture file="/old/checkout/libero/libero/assets/wall.png"/>'
           '<mesh file="/old/env/robosuite/models/assets/arm.stl"/>'
           '</asset></mujoco>')
    relocated = benchmark._relocate_model_xml(xml, tmp_path / 'libero/libero')
    assert str(tmp_path / 'libero/libero/assets/wall.png') in relocated
    assert '/old/checkout/' not in relocated and '/old/env/' not in relocated
    assert '/models/assets/arm.stl' in relocated
    assert '/old/checkout/' in xml  # Frozen input bytes remain unchanged.
