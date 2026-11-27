"""Read native robot-only CAD/FK for calibrated GraspGenX hardware bindings.

The model frame uses +X jaw closing and +Z approach, with its origin at the
common finger ancestor. FK queries use copies of qpos: no drive targets,
simulator state assignments, rendering or physics steps occur here.
"""
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation


def hardware_signature(actions, effector: str) -> str:
    hand = actions.hands[effector]
    native = actions.native_robot
    urdf = Path(getattr(native, effector + '_urdf_path'))
    values = {'urdf_sha256': hashlib.sha256(urdf.read_bytes()).hexdigest(),
              'effector': effector, 'closed': float(hand['closed']), 'opened': float(hand['opened']),
              'public_axes': 'jaw_x_approach_z_v1',
              'native_global_rotation': np.asarray(getattr(native, effector + '_global_trans_matrix')).tolist(),
              'native_delta_rotation': np.asarray(getattr(native, effector + '_delta_matrix')).tolist(),
              'native_tcp_bias_m': float(getattr(native, effector + '_gripper_bias')),
              'joints': [[joint.name, float(ratio), float(offset)]
                         for joint, ratio, offset in getattr(native, effector + '_gripper')]}
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def collision_vertices(shape) -> np.ndarray:
    """Read scaled collision vertices in the containing link's local frame."""
    if hasattr(shape, 'get_vertices'):
        points = np.asarray(shape.get_vertices(), dtype=float) * shape.get_scale()
    elif hasattr(shape, 'get_half_size'):
        points = np.asarray(list(product((-1., 1.), repeat=3))) * shape.get_half_size()
    else:
        raise ValueError(f'Unsupported native gripper collision shape: {type(shape).__name__}')
    pose = shape.get_local_pose().to_transformation_matrix()
    return points @ pose[:3, :3].T + pose[:3, 3]


def link_poses(actions, effector: str, links, *, opening: float | None = None) -> dict:
    planner = actions.motion_analysis[effector]
    prefix = actions.motion_prefixes[effector]
    joints = planner.read_state()['joints']
    if opening is not None:
        hand = actions.hands[effector]
        position = hand['closed'] + opening * (hand['opened'] - hand['closed'])
        for joint, ratio, bias in getattr(actions.native_robot, effector + '_gripper'):
            joints[prefix + joint.name] = position * ratio + bias
    poses = planner.fk(joints, [prefix + name for name in links])
    result = {}
    for name, pose in poses.items():
        matrix = np.eye(4)
        matrix[:3, :3] = Rotation.from_quat(pose.quaternion).as_matrix()
        matrix[:3, 3] = pose.position
        result[name.removeprefix(prefix)] = matrix
    return result


def _posed_vertices(actions, effector, opening, bodies, offset):
    tcp = actions.read_tcp(effector=effector)
    world_from_model = np.eye(4)
    world_from_model[:3, :3] = Rotation.from_quat(tcp.quaternion).as_matrix()
    world_from_model[:3, 3] = np.asarray(tcp.position) - world_from_model[:3, :3] @ offset
    model_from_world = np.linalg.inv(world_from_model)
    poses = link_poses(actions, effector, {body['link'] for body in bodies}, opening=opening)
    posed = []
    for body in bodies:
        matrix = model_from_world @ poses[body['link']]
        vertices = np.asarray(body['vertices']) @ matrix[:3, :3].T + matrix[:3, 3]
        posed.append((body, vertices))
    return posed


def _sweep_box(posed):
    """Bound the common distal inner-finger space, not the palm or outer CAD."""
    sides = [np.concatenate([v for body, v in posed if body.get('finger_side') == side])
             for side in (0, 1)]
    sides.sort(key=lambda points: float(np.median(points[:, 0])))
    end = min(float(points[:, 2].max()) for points in sides)
    start = max(float(points[:, 2].min()) for points in sides)
    start = max(start, end - .02)
    tips = [points[points[:, 2] >= start - 1e-6] for points in sides]
    low = np.array([tips[0][:, 0].max(), max(p[:, 1].min() for p in tips), start])
    high = np.array([tips[1][:, 0].min(), min(p[:, 1].max() for p in tips), end])
    if (high[1:] - low[1:] <= .004).any():
        raise ValueError('Native finger CAD does not establish a shared distal contact volume')
    high[0] = max(high[0], low[0] + .0001)  # Closed-jaw geometry remains readable.
    # Micrometre precision also keeps one stable inference sampler per jaw shape.
    return np.round(high - low, 6).tolist(), np.round((high + low) / 2, 6).tolist(), round(end, 6)


def calibrated_geometry(actions, binding, effector: str, opening: float = 1.) -> dict:
    """Evaluate exact native FK at the requested opening, including revolute jaws."""
    if not np.isfinite(opening) or not 0 <= opening <= 1:
        raise ValueError('Use a finite normalized gripper opening in [0, 1]')
    offset = np.asarray(binding['model_base_to_native_tcp_m'])
    posed = _posed_vertices(actions, effector, opening, binding['native_bodies'], offset)
    midway = _posed_vertices(actions, effector, opening / 2, binding['native_bodies'], offset)
    extent, center, fingertip = _sweep_box(posed)
    mid_extent, mid_center, _ = _sweep_box(midway)
    bodies = []
    for body, vertices in posed:
        hull = ConvexHull(vertices)
        bodies.append({'name': body['name'], 'role': body['role'],
                       'bounds': [vertices.min(0).tolist(), vertices.max(0).tolist()],
                       'planes': hull.equations.tolist()})
    return {'source': 'Native robot-only collision CAD and non-mutating cuRobo FK',
            'hardware_signature': binding['hardware_signature'],
            'model_base_to_native_tcp_m': offset.tolist(),
            'sweep_volume_params': {'extents_open': extent, 'offset_open': center,
                                   'extents_mid': mid_extent, 'offset_mid': mid_center,
                                   'fingertip_depth': fingertip},
            'collision_bodies': bodies,
            'collision_radius_m': max(float(np.linalg.norm(v, axis=1).max()) for _, v in posed),
            'opening_calibrated': True, 'entry_opening': opening,
            'symmetric_jaws': False,
            'collision_scope': 'Observed points against calibrated gripper only; not full-arm planning'}


def calibrate_gripper(actions, effector: str) -> dict:
    """Export native gripper meshes and TCP mapping without changing qpos."""
    hand = actions.hands[effector]
    entity = hand['entity']
    links = entity.get_links()
    parents = {joint.child_link.name: joint.parent_link
               for joint in entity.get_joints() if joint.parent_link is not None}
    roots = [joint.child_link for joint, _, _ in getattr(actions.native_robot, effector + '_gripper')]

    def ancestors(link):
        names = []
        while link is not None:
            names.append(link.name)
            link = parents.get(link.name)
        return names

    chains = [ancestors(link) for link in roots]
    palm_name = next(name for name in chains[0] if all(name in chain for chain in chains))
    palm = next(link for link in links if link.name == palm_name)
    tcp = actions.read_tcp(effector=effector)
    rotation = Rotation.from_quat(tcp.quaternion).as_matrix()
    offset = rotation.T @ (np.asarray(tcp.position) - palm.pose.p)
    bodies = []
    for link in links:
        if palm_name not in ancestors(link):
            continue
        finger = next((i for i, ids in enumerate(hand['fingers'])
                       if link.entity.per_scene_id in ids), None)
        for index, shape in enumerate(link.get_collision_shapes()):
            bodies.append({'name': f'{link.name}_{index}', 'link': link.name,
                           'role': 'palm' if finger is None else 'finger', 'finger_side': finger,
                           'vertices': collision_vertices(shape).tolist()})
    if not bodies or not all(any(b['finger_side'] == i for b in bodies) for i in (0, 1)):
        raise ValueError('Native hardware needs collision CAD for both finger branches')
    binding = {'hardware_signature': hardware_signature(actions, effector),
               'model_base_to_native_tcp_m': offset.tolist(), 'native_bodies': bodies}
    return {**calibrated_geometry(actions, binding, effector), 'native_bodies': bodies}
