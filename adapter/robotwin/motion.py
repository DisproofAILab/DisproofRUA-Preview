"""Bind both native SAPIEN articulations to the existing cuRobo worker."""
from contextlib import contextmanager, ExitStack
from dataclasses import replace
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull

from adapter.common.motion_analysis import CuroboPlanner
from adapter.robotwin.grasp import collision_vertices
from disproof_rua.client import device_capabilities
from disproof_rua.robot import Feasibility, Robot


def _mesh_path(filename: str, urdf: Path) -> str:
    path = Path(filename.removeprefix('file://').removeprefix('package://'))
    candidates = [path] if path.is_absolute() else []
    for root in (urdf.parent, *urdf.parents):
        candidates.append(root / path)
        if len(path.parts) > 1:
            candidates.append(root.joinpath(*path.parts[1:]))
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate.resolve())
    raise ValueError(f'Native robot mesh is missing: {filename}')


def _native_collisions(tree, entity, directory, index):
    """Preserve native convex decomposition instead of hulling an entire CAD link."""
    links = {link.name: link for link in entity.get_links()}
    for element in tree.findall('link'):
        link = links[element.attrib['name']]
        shapes = link.get_collision_shapes()
        collisions = element.findall('collision')
        meshes = []
        for shape in shapes:
            try:
                meshes.append(collision_vertices(shape))
            except ValueError:
                # URDF primitives retain their original axis/shape conversion.
                # Mesh links must use the native decomposition, never a broad
                # whole-link convex hull that fills real mechanical gaps.
                if any(collision.find('geometry/mesh') is not None for collision in collisions):
                    raise
                meshes = None
                break
        if meshes is None:
            continue
        for collision in collisions:
            element.remove(collision)
        for number, vertices in enumerate(meshes):
            hull = ConvexHull(vertices)
            mesh = directory / f'robot{index}_{link.name}_{number}.obj'
            with mesh.open('w') as stream:
                for point in vertices:
                    stream.write('v ' + ' '.join(map(str, point)) + '\n')
                for face in hull.simplices:
                    stream.write('f ' + ' '.join(str(int(i) + 1) for i in face) + '\n')
            collision = ET.SubElement(element, 'collision')
            ET.SubElement(ET.SubElement(collision, 'geometry'), 'mesh', filename=str(mesh))


def export_hardware(actions, directory: Path):
    """Merge private robot URDFs under their measured fixed world poses."""
    native = actions.native_robot
    entities, indices, descriptions = [], {}, []
    for arm, hand in actions.hands.items():
        entity = hand['entity']
        if entity not in entities:
            entities.append(entity)
            descriptions.append(Path(getattr(native, arm + '_urdf_path')).resolve())
        indices[arm] = entities.index(entity)
    merged = ET.Element('robot', {'name': 'disproof_rua_native_dual_arm'})
    ET.SubElement(merged, 'link', {'name': 'disproof_rua_world'})
    disabled, groups, limits = [], [], {}
    for index, (entity, path) in enumerate(zip(entities, descriptions)):
        prefix = f'r{index}_'
        tree = ET.fromstring(path.read_text())
        _native_collisions(tree, entity, directory, index)
        child_links = {child.attrib['link'] for joint in tree.findall('joint')
                       for child in joint.findall('child')}
        root_link = next(link.attrib['name'] for link in tree.findall('link')
                         if link.attrib['name'] not in child_links)
        active = {joint.name: joint for joint in entity.get_active_joints()}
        for joint in entity.get_active_joints():
            groups.append([prefix + joint.name])
            low, high = joint.get_limits()[0]
            if np.isfinite([low, high]).all():
                limits[prefix + joint.name] = [float(low), float(high)]
        srdf_path = getattr(native, next(arm for arm, i in indices.items() if i == index) + '_srdf_path')
        srdf = Path(srdf_path) if srdf_path is not None else None
        if srdf is not None and srdf.is_file():
            for pair in ET.fromstring(srdf.read_text()).findall('disable_collisions'):
                disabled.append([prefix + pair.attrib['link1'], prefix + pair.attrib['link2']])
        for joint in tree.findall('joint'):
            parent, child = joint.find('parent'), joint.find('child')
            if parent is None or child is None:
                raise ValueError('Native URDF joint is missing a parent or child link')
            disabled.append([prefix + parent.attrib['link'], prefix + child.attrib['link']])
            if joint.get('type') == 'continuous' and joint.get('name') in active:
                bounds = active[joint.attrib['name']].get_limits()[0]
                if not np.isfinite(bounds).all():
                    continue
                joint.set('type', 'revolute')
                limit = joint.find('limit')
                if limit is None:
                    limit = ET.SubElement(joint, 'limit', {'effort': '1000', 'velocity': '1000'})
                limit.set('lower', str(float(bounds[0])))
                limit.set('upper', str(float(bounds[1])))
        for element in tree.iter():
            if element.tag in ('link', 'joint', 'material') and element.get('name'):
                element.set('name', prefix + element.attrib['name'])
            for field in ('link', 'joint'):
                if element.tag in ('parent', 'child', 'mimic') and element.get(field):
                    element.set(field, prefix + element.attrib[field])
            if element.tag == 'mesh':
                element.set('filename', _mesh_path(element.attrib['filename'], path))
        for element in tree:
            if element.tag in ('link', 'joint', 'material'):
                merged.append(element)
        world_joint = ET.SubElement(merged, 'joint', {'name': prefix + 'world', 'type': 'fixed'})
        ET.SubElement(world_joint, 'parent', {'link': 'disproof_rua_world'})
        ET.SubElement(world_joint, 'child', {'link': prefix + root_link})
        pose = entity.get_pose()
        rpy = Rotation.from_quat(np.asarray(pose.q)[[1, 2, 3, 0]]).as_euler('xyz')
        ET.SubElement(world_joint, 'origin', {'xyz': ' '.join(map(str, pose.p)),
                                            'rpy': ' '.join(map(str, rpy))})
    path = directory / 'hardware.urdf'
    path.write_text(ET.tostring(merged, encoding='unicode'))
    return path, entities, indices, groups, limits, disabled


@contextmanager
def robotwin_planners(actions, python: str):
    """Share calibrated GPU models with feasibility and gripper geometry."""
    native = actions.native_robot
    with tempfile.TemporaryDirectory(prefix='disproof-rua-robotwin-motion-') as temporary, ExitStack() as stack:
        directory = Path(temporary)
        path, entities, indices, groups, limits, disabled = export_hardware(actions, directory)
        bindings, finger_positions = {}, {}
        actions.motion_prefixes = {arm: f'r{index}_' for arm, index in indices.items()}
        for arm, hand in actions.hands.items():
            prefix = actions.motion_prefixes[arm]
            tip = getattr(native, arm + '_ee').child_link
            tcp = actions.read_tcp(effector=arm)
            world_from_tcp = np.eye(4)
            world_from_tcp[:3, :3] = Rotation.from_quat(tcp.quaternion).as_matrix()
            world_from_tcp[:3, 3] = tcp.position
            tip_from_tcp = np.linalg.inv(tip.pose.to_transformation_matrix()) @ world_from_tcp
            jaws = getattr(native, arm + '_gripper')
            finger_positions.update({prefix + joint.name: [float(hand['closed'] * ratio + offset),
                                                           float(hand['opened'] * ratio + offset)]
                                     for joint, ratio, offset in jaws})
            bindings[arm] = {'arm_joints': [prefix + j.name for j in getattr(native, arm + '_arm_joints')],
                'finger_joints': [prefix + j.name for j, _, _ in jaws], 'tcp_body': prefix + tip.name,
                'tcp_position': tip_from_tcp[:3, 3].tolist(),
                'tcp_quaternion': Rotation.from_matrix(tip_from_tcp[:3, :3]).as_quat().tolist()}

        def read_state():
            return {'joints': {f'r{i}_' + joint.name: float(value)
                               for i, entity in enumerate(entities)
                               for joint, value in zip(entity.get_active_joints(), entity.get_qpos())}}

        description = {'format': 'urdf', 'path': str(path), 'joint_groups': groups,
                       'joint_limits': limits, 'disabled_collision_pairs': disabled,
                       'finger_groups': [binding['finger_joints'] for binding in bindings.values()],
                       'finger_positions': finger_positions, 'tcp_bindings': bindings, **next(iter(bindings.values()))}
        planner = CuroboPlanner(python, directory, description, read_state)
        stack.callback(planner.close)
        actions.motion_analysis.update(dict.fromkeys(actions.hands, planner))
        try:
            yield directory
        finally:
            actions.motion_analysis.clear()
            actions.motion_prefixes.clear()


@contextmanager
def with_robotwin_motion_analysis(setup, python: str | None):
    if python is None:
        yield setup
        return
    with robotwin_planners(setup.robot.actions, python) as directory:
        skills = device_capabilities(setup.robot.device_type)
        robot = type('Analyzed' + setup.robot.device_type.__name__, (Feasibility, *skills, Robot), {})
        yield replace(setup, robot=replace(setup.robot, device_type=robot),
                      private_paths=(*setup.private_paths, directory))
