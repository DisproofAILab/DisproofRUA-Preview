"""Bind the native dual ARX-X5 description to the shared cuRobo worker."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import re
from typing import Any
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from adapter.common.motion_analysis import CuroboPlanner, pose_dict
from unicraft.client import device_capabilities
from unicraft.robot import Feasibility, Robot
from unicraft.types import AdapterSetup, action_interfaces


def _mesh_path(filename: str, urdf: Path) -> str:
    path = Path(filename.removeprefix("file://").removeprefix("package://"))
    candidates = [path] if path.is_absolute() else []
    for root in (urdf.parent, *urdf.parents):
        candidates.append(root / path)
        if len(path.parts) > 1:
            candidates.append(root.joinpath(*path.parts[1:]))
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate.resolve())
    raise ValueError(f"Native ARX-X5 mesh is missing: {filename}")


def _native_mesh(body: Any, role: str, output: Path) -> Path | None:
    """Export authored USD geometry in its measured link frame, without stepping."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics  # pyright: ignore[reportMissingImports]

    if not body.IsValid():
        return None
    transforms = UsdGeom.XformCache()
    world_to_body = transforms.GetLocalToWorldTransform(body).GetInverse()
    vertices, faces = [], []
    for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        relative = str(prim.GetPath().MakeRelativePath(body.GetPath())).split('/')
        collision = prim.HasAPI(UsdPhysics.CollisionAPI) or 'collisions' in relative
        if role == 'collision' and not collision:
            continue
        # Visible native meshes can also carry CollisionAPI. They must still
        # mask the robot's actual rendered surface in RGB-D observations.
        if role == 'visual' and UsdGeom.Imageable(prim).ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        mesh = UsdGeom.Mesh(prim)
        body_from_mesh = transforms.GetLocalToWorldTransform(prim) * world_to_body
        points = mesh.GetPointsAttr().Get()
        if points is None:
            continue
        offset = len(vertices)
        vertices.extend(body_from_mesh.Transform(Gf.Vec3d(*map(float, point))) for point in points)
        indices = list(mesh.GetFaceVertexIndicesAttr().Get())
        cursor = 0
        for count in mesh.GetFaceVertexCountsAttr().Get():
            polygon = indices[cursor:cursor + count]
            faces.extend((offset + polygon[0] + 1, offset + polygon[i] + 1, offset + polygon[i + 1] + 1)
                         for i in range(1, count - 1))
            cursor += count
    if not faces:
        return None
    with output.open('w') as stream:
        for point in vertices:
            stream.write('v ' + ' '.join(map(str, point)) + '\n')
        for face in faces:
            stream.write('f ' + ' '.join(map(str, face)) + '\n')
    return output


def _prefixed_tree(source: Path, prefix: str, *, native_root_expression: str | None = None,
                   directory: Path | None = None) -> tuple[ET.Element, str, list[tuple[str, str]]]:
    tree = ET.fromstring(source.read_text())
    native_root = None
    if native_root_expression is not None and directory is not None:
        import omni.usd  # pyright: ignore[reportMissingImports]
        matches = [prim for prim in omni.usd.get_context().get_stage().Traverse()
                   if re.fullmatch(native_root_expression, str(prim.GetPath()))]
        if len(matches) != 1:
            raise ValueError(f'Expected one native hardware root: {native_root_expression}')
        native_root = matches[0]
    for link in tree.findall('link'):
        for role in ('visual', 'collision'):
            entries = link.findall(role)
            if native_root is not None and directory is not None:
                output = directory / (prefix + link.attrib['name'] + '_' + role + '.obj')
                path = _native_mesh(native_root.GetChild(link.attrib['name']), role, output)
                if path is not None:
                    for entry in entries:
                        link.remove(entry)
                    geometry = ET.SubElement(ET.SubElement(link, role), 'geometry')
                    ET.SubElement(geometry, 'mesh', {'filename': str(path)})
                    continue
            try:
                for mesh in (mesh for entry in entries for mesh in entry.findall('.//mesh')):
                    mesh.set('filename', _mesh_path(mesh.attrib['filename'], source))
            except ValueError:
                if native_root_expression is None or directory is None:
                    raise
                if native_root is None:
                    import omni.usd  # pyright: ignore[reportMissingImports]
                    matches = [prim for prim in omni.usd.get_context().get_stage().Traverse()
                               if re.fullmatch(native_root_expression, str(prim.GetPath()))]
                    if len(matches) != 1:
                        raise ValueError(f'Expected one native hardware root: {native_root_expression}')
                    native_root = matches[0]
                # Some auxiliary robot URDFs reference ROS meshes not shipped
                # with the benchmark. Use the actual native USD body instead;
                # do not silently omit collision geometry or substitute a robot.
                output = directory / (prefix + link.attrib['name'] + '_' + role + '.obj')
                path = _native_mesh(native_root.GetChild(link.attrib['name']), role, output)
                if path is None and role == 'collision':
                    raise ValueError(f'No native collision geometry for {link.attrib["name"]}')
                for entry in entries:
                    link.remove(entry)
                if path is not None:
                    geometry = ET.SubElement(ET.SubElement(link, role), 'geometry')
                    ET.SubElement(geometry, 'mesh', {'filename': str(path)})
    links = {element.attrib["name"] for element in tree.findall("link")}
    children = set()
    for joint in tree.findall("joint"):
        child = joint.find("child")
        if child is None or "link" not in child.attrib:
            raise ValueError("Native ARX-X5 URDF joint is missing its child link")
        children.add(child.attrib["link"])
    roots = links - children
    if len(roots) != 1:
        raise ValueError("Native ARX-X5 URDF must have exactly one root link")
    disabled = []
    for element in tree.iter():
        if element.tag in {"link", "joint", "material"} and element.get("name"):
            element.set("name", prefix + element.attrib["name"])
        if element.tag in {"parent", "child", "mimic"} and element.get("link"):
            element.set("link", prefix + element.attrib["link"])
        if element.tag == "mimic" and element.get("joint"):
            element.set("joint", prefix + element.attrib["joint"])
        if element.tag == "mesh" and element.get("filename"):
            element.set("filename", _mesh_path(element.attrib["filename"], source))
    for joint in tree.findall("joint"):
        parent, child = joint.find("parent"), joint.find("child")
        if parent is not None and child is not None:
            disabled.append((parent.attrib["link"], child.attrib["link"]))
    return tree, prefix + next(iter(roots)), disabled


def _append_fixed_root(merged: ET.Element, root: str, pose: list[float], name: str) -> None:
    position = pose[:3]
    rotation = Rotation.from_quat(np.asarray(pose[3:])[[1, 2, 3, 0]]).as_euler("xyz")
    joint = ET.SubElement(merged, "joint", {"name": name, "type": "fixed"})
    ET.SubElement(joint, "parent", {"link": "unicraft_world"})
    ET.SubElement(joint, "child", {"link": root})
    ET.SubElement(joint, "origin", {"xyz": " ".join(map(str, position)), "rpy": " ".join(map(str, rotation))})


def _native_joint_limits(actions, robot: Any) -> dict[str, list[float]]:
    key = actions.native_env.robot_manager.robot_key[
        actions.native_env.robot_manager.robot_list.index(robot)
    ]
    names = list(key.joint_names)
    limits = np.asarray(key.data.joint_pos_limits[0].cpu(), dtype=float)
    native_names = [*robot.arm_joints_name, *robot.gripper_joints_name]
    result = {}
    for name in native_names:
        if name not in names:
            raise ValueError(f"Native joint {name} is absent from the ARX-X5 articulation")
        low, high = limits[names.index(name)]
        if np.isfinite([low, high]).all() and low < high:
            result[name] = [float(low), float(high)]
    return result


def export_hardware(actions, directory: Path, *, native_meshes: bool = True) -> dict[str, dict]:
    """Merge the two native ARX-X5 URDFs under their episode-local roots."""
    merged = ET.Element("robot", {"name": "unicraft_robodojo_arx_x5"})
    ET.SubElement(merged, "link", {"name": "unicraft_world"})
    common = {"joint_groups": [], "joint_limits": {}, "disabled_collision_pairs": []}
    bindings = {}
    manager = actions.native_env.robot_manager
    finger_groups = []
    for index, robot in enumerate(manager.robot_list):
        effector = next((name for name, hand in actions.hands.items() if hand is robot), None)
        source = Path(robot.urdf_path).resolve(strict=True)
        prefix = f"{effector}_" if effector is not None else f"support{index}_"
        tree, root, disabled = _prefixed_tree(source, prefix,
            native_root_expression=str(manager.robot_key[index].cfg.prim_path) if native_meshes else None,
            directory=directory)
        limits = _native_joint_limits(actions, robot)
        for name, (low, high) in limits.items():
            joint = tree.find(f"joint[@name='{prefix + name}']/limit")
            if joint is not None:
                joint.set('lower', str(low))
                joint.set('upper', str(high))
        for item in tree:
            if item.tag in {"link", "joint", "material"}:
                merged.append(item)
        measured_root = manager.get_link_pose(robot, root.removeprefix(prefix),
                                              env_idx_list=[0], is_relative=True)[0]
        _append_fixed_root(merged, root, list(measured_root), prefix + "world")
        names = [*robot.arm_joints_name, *robot.gripper_joints_name]
        common["joint_groups"].extend([[prefix + name] for name in names])
        common["joint_limits"].update({prefix + name: limit for name, limit in limits.items()})
        common["disabled_collision_pairs"].extend(
            [list(pair) for pair in disabled]
        )
        finger_groups.append([prefix + name for name in robot.gripper_joints_name])
        if effector is None:
            continue  # Support robots are collision geometry, never policy effectors.
        # Planning uses physical jaw travel, not the native command preload
        # beyond the closed stop. This matches measured public openings.
        closed, opened = actions._jaw_limits(robot)
        ratio, offset = robot.gripper_move["mimic"][1:]
        bindings[effector] = {
            "arm_joints": [prefix + name for name in robot.arm_joints_name],
            "finger_joints": [prefix + name for name in robot.gripper_joints_name],
            "finger_positions": {
                prefix + robot.gripper_joints_name[0]: [closed, opened],
                prefix + robot.gripper_joints_name[1]: [closed * ratio + offset, opened * ratio + offset],
            },
            "tcp_body": prefix + robot.ee_link_name,
            "tcp_position": [float(actions.tcp_offsets[effector]), 0.0, 0.0],
            "tcp_quaternion": Rotation.from_matrix(actions.link_from_tcp_rotation).as_quat().tolist(),
        }
    path = directory / "arx_x5.urdf"
    path.write_text(ET.tostring(merged, encoding="unicode"))
    return {
        effector: {
            "format": "urdf",
            "path": str(path),
            "convex_collision_meshes": False,
            **common,
            **binding,
            "finger_groups": finger_groups,
            "tcp_bindings": bindings,
        }
        for effector, binding in bindings.items()
    }


@contextmanager
def with_robodojo_motion_analysis(setup: AdapterSetup, python: str | None):
    """Expose feasibility only when a separate cuRobo environment is configured."""
    if python is None:
        yield setup
        return
    actions = setup.robot.actions
    with tempfile.TemporaryDirectory(prefix="unicraft-robodojo-motion-") as temporary:
        directory = Path(temporary)
        descriptions = export_hardware(actions, directory)
        description = next(iter(descriptions.values()))
        description["finger_positions"] = {joint: limits for binding in descriptions.values()
                                          for joint, limits in binding["finger_positions"].items()}

        def read_state() -> dict:
            joints = {}
            manager = actions.native_env.robot_manager
            for index, robot in enumerate(manager.robot_list):
                hand = next((name for name, effector in actions.hands.items() if effector is robot), f'support{index}')
                arm = manager.get_joint(robot, env_idx_list=[0])[0]
                fingers = manager.get_end_effector_real_val(robot, env_idx_list=[0])[0]
                joints.update({f'{hand}_{joint}': float(value) for joint, value in
                               zip((*robot.arm_joints_name, *robot.gripper_joints_name), (*arm, *fingers))})
            return {'joints': joints, 'tcp_by_effector': {name: pose_dict(actions.read_tcp(effector=name))
                                                        for name in actions.hands}}

        worker = CuroboPlanner(python, directory, description, read_state, device=f'cuda:{actions.task.device_id}',
                               frequency=float(actions.native_env.obs_manager.collect_freq))
        try:
            actions.motion_analysis.update(dict.fromkeys(actions.hands, worker))
            skills = device_capabilities(setup.robot.device_type)
            robot = type("Analyzed" + setup.robot.device_type.__name__, (Feasibility, *skills, Robot),
                         {'required_actions': action_interfaces(setup.robot.device_type)})
            yield replace(setup, robot=replace(setup.robot, device_type=robot),
                          private_paths=(*setup.private_paths, directory))
        finally:
            actions.motion_analysis.clear()
            worker.close()
