"""Assemble the dual X5 model from public robot assets, never a task scene."""

from pathlib import Path
import xml.etree.ElementTree as ET

from scipy.spatial.transform import Rotation

from .motion import _append_fixed_root, _prefixed_tree


def dual_x5_description(urdf: Path, mounts: list, robot_config: dict, directory: Path,
                        hands: tuple[str, ...], offset: float, link_from_tcp) -> dict:
    if len(mounts) != len(hands):
        raise ValueError('The public X5 installation must provide both arm mounts')
    merged = ET.Element('robot', {'name': 'unicraft_official_x5'})
    ET.SubElement(merged, 'link', {'name': 'unicraft_world'})
    limits, pairs, groups, tcp_bindings, finger_positions = {}, [], [], {}, {}
    model, collision_spheres = _collision_model(urdf), {}
    rotation = Rotation.from_matrix(link_from_tcp).as_quat().tolist()
    for hand, mount in zip(hands, mounts):
        prefix = hand + '_'
        tree, root, disabled = _prefixed_tree(urdf, prefix)
        _append_fixed_root(merged, root, [*mount['default_root_pos'], *mount['default_root_rot']], prefix + 'world')
        merged.extend(item for item in tree if item.tag in {'link', 'joint', 'material'})
        pairs.extend(disabled)
        collision_spheres.update({prefix + link: spheres for link, spheres in model.get('collision_spheres', {}).items()})
        pairs.extend((prefix + first, prefix + second)
                     for first, others in model.get('self_collision_ignore', {}).items() for second in others)
        arm = [prefix + name for name in robot_config['arm_joints_name']]
        fingers = [prefix + name for name in robot_config['gripper_joints_name']]
        for joint in tree.findall('joint'):
            name, limit = joint.attrib['name'], joint.find('limit')
            if name not in (*arm, *fingers):
                continue
            if limit is None:
                raise ValueError(f'Public X5 model has no joint limits for {name}')
            limits[name] = [float(limit.attrib['lower']), float(limit.attrib['upper'])]
        groups.extend([[name] for name in (*arm, *fingers)])
        finger_positions.update({name: limits[name] for name in fingers})
        tcp_bindings[hand] = {'arm_joints': arm, 'finger_joints': fingers,
                              'tcp_body': prefix + robot_config['ee_link'],
                              'tcp_position': [offset, 0., 0.], 'tcp_quaternion': rotation}
    path = directory / 'dual_x5.urdf'
    ET.ElementTree(merged).write(path)
    return {'format': 'urdf', 'path': str(path), 'joint_groups': groups,
            'joint_limits': limits, 'disabled_collision_pairs': pairs,
            'collision_spheres': collision_spheres,
            **tcp_bindings[hands[0]], 'tcp_bindings': tcp_bindings,
            'finger_groups': [binding['finger_joints'] for binding in tcp_bindings.values()],
            'finger_positions': finger_positions}


def _collision_model(urdf: Path) -> dict:
    calibration = urdf.with_name('curobo_tmp.yml')
    if not calibration.is_file():
        return {}
    import yaml

    # Reuse the benchmark's public compact arm and camera model. The common
    # worker fits only the missing jaw links and still checks between arms.
    return yaml.safe_load(calibration.read_text())['robot_cfg']['kinematics']
