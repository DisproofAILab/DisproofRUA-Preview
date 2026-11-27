"""Reproduce Isaac's teleport side effect with real USD drives and a fake native motor."""
from math import pi
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from adapter.robodojo.reset import synchronize_saved_drives, synchronized_native_drive_reset


@pytest.fixture
def native_types(monkeypatch):
    pytest.importorskip('pxr.UsdPhysics', reason='Requires the optional OpenUSD Python bindings')
    for name in ['isaacsim', 'isaacsim.core', 'isaacsim.core.utils', 'isaacsim.core.utils.types',
                 'env', 'env.scene_manager', 'env.scene_manager.objects', 'env.scene_manager.objects.articulation']:
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules['isaacsim.core.utils.types'].ArticulationAction = SimpleNamespace


def passive(drive_type='linear', scale=1.):
    from pxr import Usd, UsdPhysics

    class NativeTensor:
        def __init__(self, values, dtype, device):
            assert device == 'cpu'
            self.values = np.asarray(values, dtype=dtype)

    class Passive:
        def __init__(self):
            self.stage = Usd.Stage.CreateInMemory()
            schema = UsdPhysics.PrismaticJoint if drive_type == 'linear' else UsdPhysics.RevoluteJoint
            self.joint = schema.Define(self.stage, '/Button/Joint')
            self.lower, self.upper = (-.00504, .005) if drive_type == 'linear' else (-45., 90.)
            self.joint.CreateLowerLimitAttr(self.lower)
            self.joint.CreateUpperLimitAttr(self.upper)
            self.drive = UsdPhysics.DriveAPI.Apply(self.joint.GetPrim(), drive_type)
            self.target = .006 if drive_type == 'linear' else 60.
            self.drive.CreateTargetPositionAttr(self.target)
            self.initial_drive_targets = {'/Button/Joint': self.target}
            self.dof_names = ['Joint', 'UncontrolledJoint']
            self.live_targets = np.array([.002902489, .8])
            self.other_parameters = {'gain': 1500., 'damping': 100., 'velocity_target': .7, 'mass': .01}
            self.steps = 0
            self._articulation_view = SimpleNamespace(
                _backend_utils=SimpleNamespace(convert=NativeTensor), _device='cpu')

        def reset_drive_targets(self):
            self.drive.GetTargetPositionAttr().Set(self.target)

        def apply_saved_pose(self):
            # Exact behavior in Isaac Sim 5.1 Articulation.set_joint_positions:
            # a teleport also sets the live drive target to the teleported pose.
            self.live_targets[0] = .002902489
            self.reset_drive_targets()

        def _iter_drive_joint_prims(self):
            return [(self.joint.GetPrim(), drive_type)]

        def get_joint_info(self, name):
            factor = scale if drive_type == 'linear' else pi/180
            return {'lower': self.lower*factor, 'upper': self.upper*factor}

        def apply_action(self, action):
            assert isinstance(action.joint_indices, NativeTensor)
            assert isinstance(action.joint_positions, NativeTensor)
            self.live_targets[action.joint_indices.values] = action.joint_positions.values

    return Passive()


def test_native_reset_restores_live_drive_instead_of_only_usd(native_types):
    obj = passive()
    obj.apply_saved_pose()
    assert obj.drive.GetTargetPositionAttr().Get() == pytest.approx(.006)
    assert obj.live_targets[0] == pytest.approx(.002902489)
    original = type(obj).reset_drive_targets
    sys.modules['env.scene_manager.objects.articulation'].ArticulationObject = type(obj)
    before = dict(obj.other_parameters)
    with synchronized_native_drive_reset():
        obj.apply_saved_pose()
    assert obj.live_targets == pytest.approx([.006, .8])
    assert obj.other_parameters == before and obj.steps == 0
    assert type(obj).reset_drive_targets is original
    obj.apply_saved_pose()
    assert obj.live_targets[0] == pytest.approx(.002902489)


@pytest.mark.parametrize('drive_type,scale,expected', [('linear', .2, .0012), ('angular', 1., pi/3)])
def test_saved_drive_uses_native_joint_units(native_types, drive_type, scale, expected):
    obj = passive(drive_type, scale)
    synchronize_saved_drives(obj)
    assert obj.live_targets[0] == pytest.approx(expected)
    assert obj.live_targets[1] == .8 and obj.steps == 0


def test_reset_hook_is_restored_when_native_reset_raises(native_types):
    obj = passive()
    original = type(obj).reset_drive_targets
    sys.modules['env.scene_manager.objects.articulation'].ArticulationObject = type(obj)
    with pytest.raises(RuntimeError, match='reset failed'):
        with synchronized_native_drive_reset():
            obj.apply_saved_pose()
            raise RuntimeError('reset failed')
    assert type(obj).reset_drive_targets is original


def test_missing_saved_target_does_not_drive_an_unrequested_joint(native_types):
    obj = passive()
    obj.initial_drive_targets.clear()
    before = obj.live_targets.copy()
    synchronize_saved_drives(obj)
    np.testing.assert_array_equal(obj.live_targets, before)
