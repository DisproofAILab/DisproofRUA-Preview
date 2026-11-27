"""Keep RoboDojo's saved passive drives consistent with Isaac Sim's live targets."""
from contextlib import contextmanager
from math import isfinite, pi

import numpy as np


def synchronize_saved_drives(articulation):
    """Restore declared reset targets through the native control API, without stepping.

    Isaac Sim 5.1's joint-position teleport also overwrites live motor targets.
    Authoring a USD target afterwards does not necessarily restore that buffer.
    Only the saved targets that RoboDojo itself requested to reset are applied;
    gains, velocity targets, masses, limits and collision settings are untouched.
    """
    from isaacsim.core.utils.types import ArticulationAction
    from pxr import Gf, UsdGeom, UsdPhysics

    indices, positions = [], []
    for prim, drive_type in articulation._iter_drive_joint_prims():
        path = str(prim.GetPath())
        if path not in articulation.initial_drive_targets or prim.GetName() not in articulation.dof_names:
            continue
        value = float(articulation.initial_drive_targets[path])
        if not isfinite(value):
            raise ValueError('Saved native drive target must be finite')
        joint = UsdPhysics.RevoluteJoint(prim) if drive_type == 'angular' else UsdPhysics.PrismaticJoint(prim)
        low, high = joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()
        measured = articulation.get_joint_info(prim.GetName())
        # Runtime bounds include native angular units and any authored length
        # scale. Use the same conversion for targets instead of assuming metres
        # for every asset or passing USD degrees to a radians-based controller.
        if low is not None and high is not None and isfinite(low) and isfinite(high) and high > low:
            scale = (measured['upper'] - measured['lower']) / (high - low)
        elif drive_type == 'angular':
            scale = pi / 180
        else:
            scale = UsdGeom.GetStageMetersPerUnit(prim.GetStage())
            parents = joint.GetBody0Rel().GetTargets()
            if parents:
                body = prim.GetStage().GetPrimAtPath(parents[0])
                matrix = UsdGeom.XformCache().GetLocalToWorldTransform(body)
                axis = np.eye(3)['XYZ'.index(joint.GetAxisAttr().Get())]
                direction = Gf.Rotation(joint.GetLocalRot0Attr().Get()).TransformDir(Gf.Vec3d(*axis))
                scale *= np.linalg.norm(matrix.TransformDir(direction))
        if not isfinite(scale) or scale <= 0:
            raise ValueError('Native drive target units do not match finite joint limits')
        indices.append(articulation.dof_names.index(prim.GetName()))
        positions.append(value * scale)
    if indices:
        view = articulation._articulation_view
        backend = view._backend_utils
        positions = backend.convert(np.asarray(positions), dtype='float32', device=view._device)
        indices = backend.convert(np.asarray(indices), dtype='int64', device=view._device)
        articulation.apply_action(ArticulationAction(joint_positions=positions, joint_indices=indices))


@contextmanager
def synchronized_native_drive_reset():
    """Synchronize at the original reset point, before native settling and grading."""
    from env.scene_manager.objects.articulation import ArticulationObject

    original = ArticulationObject.reset_drive_targets

    def reset(articulation):
        original(articulation)
        synchronize_saved_drives(articulation)

    ArticulationObject.reset_drive_targets = reset
    try:
        yield
    finally:
        ArticulationObject.reset_drive_targets = original
