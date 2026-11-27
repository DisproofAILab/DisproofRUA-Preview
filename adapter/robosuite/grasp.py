"""Robot-only collision geometry and non-mutating MuJoCo FK for grasp tools."""
import hashlib
from itertools import product
import json

# Public C-extension exports are absent from the older simulator's type stubs.
from mujoco import MjData, mj_kinematics, mjtGeom, mjtJoint  # pyright: ignore[reportAttributeAccessIssue]
import numpy as np
from scipy.spatial import ConvexHull


def validate_opening_samples(calibration, joint_names):
    """One measured width/drive/joint curve is authoritative for this native hand."""
    samples = calibration.get('opening_samples', [])
    openings = [sample['opening'] for sample in samples]
    if (len(samples) < 3 or not np.isfinite(openings).all()
            or np.any(np.diff(openings) <= 0) or openings[0] != 0. or openings[-1] != 1.):
        raise ValueError('Recalibrate the hand: measured jaw samples must span closed to open')
    width_range = calibration['open_gap_m'] - calibration['closed_gap_m']
    if width_range <= .005:
        raise ValueError('Measured jaw travel must exceed 5 mm')
    for sample in samples:
        if (set(sample['joints']) != set(joint_names)
                or not np.isfinite(list(sample['joints'].values())).all()
                or not np.isfinite(sample['command_fraction'])
                or not 0 <= sample['command_fraction'] <= 1
                or not np.isclose(sample['width_m'], calibration['closed_gap_m']
                                  + sample['opening'] * width_range, atol=1e-8)):
            raise ValueError('Jaw calibration must contain consistent measured joints, drive and width')


def opening_configuration(calibration, opening):
    """Resolve normalized physical gap through the measured native hand curve."""
    if not np.isfinite(opening) or not 0 <= opening <= 1:
        raise ValueError('Use a normalized gripper opening in [0, 1]')
    samples = calibration['opening_samples']
    x = [sample['opening'] for sample in samples]
    return {'joints': {joint: float(np.interp(opening, x, [s['joints'][joint] for s in samples]))
                       for joint in samples[0]['joints']},
            'command_fraction': float(np.interp(opening, x, [s['command_fraction'] for s in samples])),
            'width_m': float(np.interp(opening, x, [s['width_m'] for s in samples]))}


def hardware_signature(actions, effector):
    """Fingerprint compiled collision hardware, independent of scene and pose."""
    sim = actions.native_env.sim
    model = sim.model._model
    gripper = actions.native_robot.gripper[actions.arms[effector]]
    calibration = actions.calibration[effector]
    payload = {'native_from_tcp_rotation': np.round(actions._rotation(effector), 10).tolist(),
               'jaw_reference_m': [calibration['closed_gap_m'], calibration['open_gap_m']],
               'opening_samples': calibration['opening_samples'],
               'bodies': [], 'geoms': [], 'joints': []}
    root = sim.model.body_name2id(gripper.root_body)
    bodies = set()
    for body in range(root, model.nbody):
        parent = body
        while parent and parent != root:
            parent = model.body_parentid[parent]
        if parent == root:
            bodies.add(body)
    for name in gripper.contact_geoms:
        geom = sim.model.geom_name2id(name)
        bodies.add(int(model.geom_bodyid[geom]))
        payload['geoms'].append({'name': name, 'type': int(model.geom_type[geom]),
            'position': model.geom_pos[geom].tolist(), 'quaternion': model.geom_quat[geom].tolist(),
            'contype': int(model.geom_contype[geom]), 'conaffinity': int(model.geom_conaffinity[geom]),
            'vertices': collision_vertices(model, geom).tolist()})
    for name in gripper.joints:
        joint = sim.model.joint_name2id(name)
        bodies.add(int(model.jnt_bodyid[joint]))
        payload['joints'].append({'name': name, 'type': int(model.jnt_type[joint]),
            'axis': model.jnt_axis[joint].tolist(), 'position': model.jnt_pos[joint].tolist(),
            'range': model.jnt_range[joint].tolist()})
    for body in sorted(bodies):
        payload['bodies'].append({'name': sim.model.body_id2name(body),
            'position': model.body_pos[body].tolist(), 'quaternion': model.body_quat[body].tolist()})
    site = actions.native_robot.eef_site_id[actions.arms[effector]]
    payload['tcp_site'] = {'body': sim.model.body_id2name(model.site_bodyid[site]),
        'position': model.site_pos[site].tolist(), 'quaternion': model.site_quat[site].tolist()}
    def canonical_numbers(value):
        # libm/compiler roundoff also affects mesh poses and the sign of zero.
        # Canonicalize the hash only; keep full-precision execution/CAD data.
        if isinstance(value, float):
            rounded = round(value, 10)
            return 0. if rounded == 0 else rounded
        if isinstance(value, list):
            return [canonical_numbers(item) for item in value]
        if isinstance(value, dict):
            return {key: canonical_numbers(item) for key, item in value.items()}
        return value

    return hashlib.sha256(json.dumps(canonical_numbers(payload), sort_keys=True).encode()).hexdigest()


def collision_vertices(model, geom):
    if model.geom_type[geom] == mjtGeom.mjGEOM_BOX:
        return np.asarray(list(product((-1., 1.), repeat=3))) * model.geom_size[geom]
    if model.geom_type[geom] == mjtGeom.mjGEOM_MESH:
        mesh = model.geom_dataid[geom]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        return np.asarray(model.mesh_vert[start:start + count], dtype=float).copy()
    if model.geom_type[geom] == mjtGeom.mjGEOM_CYLINDER:
        # Circumscribed polygon: screening conservatively encloses the native
        # cylinder, with <0.15 mm radial excess for the Rethink palm.
        theta = np.arange(32) * (2 * np.pi / 32)
        radius = model.geom_size[geom, 0] / np.cos(np.pi / 32)
        circle = radius * np.column_stack((np.cos(theta), np.sin(theta)))
        return np.concatenate([np.column_stack((circle, np.full(32, z)))
                               for z in (-model.geom_size[geom, 1], model.geom_size[geom, 1])])
    raise ValueError(f'Unsupported native gripper collision shape {geom}: type {model.geom_type[geom]}')


class GripperGeometry:
    """Own scratch FK data; robot state, drive targets and physics stay untouched."""
    def __init__(self, actions):
        self.actions = actions
        self.model = actions.native_env.sim.model._model
        self.data = MjData(self.model)

    def validate(self, binding, effector):
        if binding['hardware_signature'] != hardware_signature(self.actions, effector):
            raise ValueError(f'Grasp geometry does not match the native hand: {effector}')

    def posed(self, binding, effector, opening):
        arm = self.actions.arms[effector]
        self.data.qpos[:] = self.actions.native_env.sim.data.qpos
        joints = opening_configuration(self.actions.calibration[effector], opening)['joints']
        for joint, value in joints.items():
            index = self.actions.native_env.sim.model.joint_name2id(joint)
            self.data.qpos[self.model.jnt_qposadr[index]] = value
        mj_kinematics(self.model, self.data)
        site = self.actions.native_robot.eef_site_id[arm]
        rotation = self.data.site_xmat[site].reshape(3, 3) @ self.actions._rotation(effector)
        root = self.data.site_xpos[site] - rotation @ np.asarray(binding['model_base_to_native_tcp_m'])
        result = []
        for body in binding['native_bodies']:
            geom = self.actions.native_env.sim.model.geom_name2id(body['name'])
            matrix = rotation.T @ self.data.geom_xmat[geom].reshape(3, 3)
            position = rotation.T @ (self.data.geom_xpos[geom] - root)
            points = np.asarray(body['vertices']) @ matrix.T + position
            planes = np.asarray(body['planes']).copy()
            planes[:, :3] = planes[:, :3] @ matrix.T
            planes[:, 3] -= planes[:, :3] @ position
            result.append((body, points, planes))
        return result

    @staticmethod
    def sweep_box(posed):
        pads = [np.concatenate([points for body, points, _ in posed if body['pad_side'] == side])
                for side in (0, 1)]
        pads.sort(key=lambda points: float(np.median(points[:, 0])))
        low = np.array([pads[0][:, 0].max(), max(p[:, 1].min() for p in pads), max(p[:, 2].min() for p in pads)])
        high = np.array([pads[1][:, 0].min(), min(p[:, 1].max() for p in pads), min(p[:, 2].max() for p in pads)])
        if (high[1:] - low[1:] <= .002).any():
            raise ValueError('Native pads do not establish a common contact volume')
        high[0] = max(high[0], low[0] + .0001)  # Closed geometry remains readable.
        return np.round(high - low, 6).tolist(), np.round((high + low) / 2, 6).tolist(), float(high[2])

    def read(self, binding, effector, opening=1.):
        if not np.isfinite(opening) or not 0 <= opening <= 1:
            raise ValueError('Use a normalized gripper opening in [0, 1]')
        posed = self.posed(binding, effector, opening)
        extent, center, tip = self.sweep_box(posed)
        mid_extent, mid_center, _ = self.sweep_box(self.posed(binding, effector, opening / 2))
        bodies = [{'name': body['name'], 'role': body['role'],
                   'bounds': [points.min(0).tolist(), points.max(0).tolist()], 'planes': planes.tolist()}
                  for body, points, planes in posed]
        return {'source': 'Native robot collision meshes and independent measured jaw samples; scratch MuJoCo FK',
            'hardware_signature': binding['hardware_signature'],
            'model_base_to_native_tcp_m': binding['model_base_to_native_tcp_m'],
            'collision_bodies': bodies,
            'collision_radius_m': max(float(np.linalg.norm(points, axis=1).max()) for _, points, _ in posed),
            'sweep_volume_params': {'extents_open': extent, 'offset_open': center,
                'extents_mid': mid_extent, 'offset_mid': mid_center, 'fingertip_depth': tip,
                'gripper_type': binding['gripper_type']},
            'symmetric_jaws': False, 'opening_calibrated': True, 'entry_opening': opening,
            'collision_scope': 'Observed points against the nominal calibrated hand; actual passive/load '
                               'configuration may differ. Not full-arm planning'}

    def export(self, effector):
        actions = self.actions
        arm = actions.arms[effector]
        native = actions.native_env.sim
        gripper = actions.native_robot.gripper[arm]
        root = native.model.body_name2id(gripper.root_body)
        rotation = np.asarray(actions._rotation(effector))
        site = actions.native_robot.eef_site_id[arm]
        public_rotation = native.data.site_xmat[site].reshape(3, 3) @ rotation
        offset = public_rotation.T @ (native.data.site_xpos[site] - native.data.body_xpos[root])
        finger_bodies = {self.model.jnt_bodyid[native.model.joint_name2id(j)] for j in gripper.joints}
        bodies = []
        for name in gripper.contact_geoms:
            geom = native.model.geom_name2id(name)
            if not self.model.geom_contype[geom] and not self.model.geom_conaffinity[geom]:
                continue
            body, finger = self.model.geom_bodyid[geom], False
            while body != root and body:
                finger |= body in finger_bodies
                body = self.model.body_parentid[body]
            vertices = collision_vertices(self.model, geom)
            bodies.append({'name': name, 'role': 'finger' if finger else 'palm',
                'pad_side': next((side for side, ids in enumerate(actions.pads[effector]) if geom in ids), None),
                'vertices': vertices.tolist(), 'planes': ConvexHull(vertices).equations.tolist()})
        if not bodies or not any(b['role'] == 'palm' for b in bodies):
            raise ValueError('Native hand needs explicit palm collision geometry')
        binding = {'hardware_signature': hardware_signature(actions, effector),
            'model_base_to_native_tcp_m': offset.tolist(), 'native_bodies': bodies,
            'gripper_type': int(any(self.model.jnt_type[native.model.joint_name2id(j)] == mjtJoint.mjJNT_HINGE
                                    for j in gripper.joints))}
        self.validate(binding, effector)
        return {**self.read(binding, effector), **binding}


def export_grasp_geometry(actions):
    """Export CAD using the existing measured jaw curve; do not move the robot."""
    model = GripperGeometry(actions)
    bindings = {}
    for effector in actions.calibration:
        bindings[effector] = model.export(effector)
    return {'effectors': bindings}
