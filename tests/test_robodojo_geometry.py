"""Physical X5 TCP checks over small, analytic collision meshes."""
import json
from pathlib import Path
import shutil
import struct
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import yaml

from adapter.robodojo.geometry import grasp_point_geometry, grasp_point_offset, stl_vertices
from tools.calibrate_robodojo_grippers import calibrate


def _box_stl(path: Path, low, high):
    vertices = [(x, y, z) for x in (low[0], high[0])
                for y in (low[1], high[1]) for z in (low[2], high[2])]
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5),
             (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6),
             (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    data = bytearray(80) + struct.pack('<I', len(faces))
    for face in faces:
        points = [value for index in face for value in vertices[index]]
        data.extend(struct.pack('<12fH', 0., 0., 0., *points, 0))
    path.write_bytes(data)


@pytest.fixture
def x5_assets(tmp_path):
    meshes = tmp_path / 'meshes'
    meshes.mkdir()
    _box_stl(meshes / 'link6.STL', (-.01, -.03, -.02), (.08, .03, .02))
    _box_stl(meshes / 'link7.STL', (.056, -.0245, -.01), (.071, -.0215, .01))
    _box_stl(meshes / 'link8.STL', (.056, .0215, -.01), (.071, .0245, .01))
    links = ''.join(
        f'<link name="link{i}"><collision><geometry>'
        f'<mesh filename="meshes/link{i}.STL"/></geometry></collision></link>'
        for i in (6, 7, 8))
    joints = ''.join(
        f'<joint name="joint{i}" type="prismatic"><parent link="link6"/>'
        f'<child link="link{i}"/><origin xyz=".08657 {side * .0249} 0"/>'
        f'<axis xyz="0 {side} 0"/><limit lower="0" upper=".044"/></joint>'
        for i, side in ((7, 1), (8, -1)))
    (tmp_path / 'X5A.urdf').write_text(f'<robot name="x5">{links}{joints}</robot>')
    (tmp_path / 'robot_config.yml').write_text(yaml.safe_dump({
        'urdf_path': 'X5A.urdf', 'gripper_joints_name': ['joint7', 'joint8'],
        'ee_link': 'link6', 'gripper_bias': .145,
    }))
    return tmp_path


def test_tcp_comes_from_opposed_contact_faces_not_legacy_bias(x5_assets):
    measurement = grasp_point_geometry(x5_assets / 'X5A.urdf')
    # joint origin + centre of the 15 mm gripping pad.
    expected = .08657 + (.056 + .071) / 2
    assert measurement['offset_m'] == pytest.approx(expected, abs=1e-8)
    assert grasp_point_offset(x5_assets / 'X5A.urdf') == pytest.approx(expected, abs=1e-8)
    assert measurement['flange_to_tcp_m'] == pytest.approx([expected, 0, 0], abs=1e-8)
    assert measurement['pad_depth_m'] == pytest.approx(.015, abs=1e-8)
    assert measurement['closed_pad_gap_m'] == pytest.approx(.0008, abs=1e-8)
    assert len(measurement['source_files_sha256']) == 3


def test_calibrated_grasp_tcp_and_contact_volume_use_the_same_measured_pad(x5_assets):
    geometry = calibrate(x5_assets)
    assert geometry['native_legacy_gripper_bias_m'] == .145
    assert geometry['model_base_to_native_tcp_m'] == pytest.approx([0, 0, .15007], abs=1e-8)
    volume = geometry['sweep_volume_params']
    assert volume['extents_open'] == pytest.approx([.0888, .02, .015], abs=1e-8)
    assert volume['extents_mid'][0] == pytest.approx(.0448, abs=1e-8)
    assert volume['offset_open'][2] == pytest.approx(.15007, abs=1e-8)
    assert np.isfinite(np.asarray(geometry['collision_bodies'][0]['planes'])).all()
    # A serialized calibration retains its measurement and source provenance.
    saved = json.loads(json.dumps(geometry))
    assert saved['public_tcp_measurement']['offset_m'] == pytest.approx(.15007, abs=1e-8)


def test_tcp_rejects_finger_motion_that_changes_tool_depth(x5_assets):
    path = x5_assets / 'X5A.urdf'
    tree = ET.parse(path)
    axis = tree.find("joint[@name='joint7']/axis")
    assert axis is not None
    axis.set('xyz', '1 0 0')
    tree.write(path)
    with pytest.raises(ValueError, match='without changing grasp-point depth'):
        grasp_point_geometry(path)


def test_tcp_requires_both_fingers_to_share_a_contact_span(x5_assets):
    path = x5_assets / 'X5A.urdf'
    tree = ET.parse(path)
    origin = tree.find("joint[@name='joint8']/origin")
    assert origin is not None
    origin.set('xyz', '.20 -.0249 0')
    tree.write(path)
    with pytest.raises(ValueError, match='no shared forward grasp span'):
        grasp_point_geometry(path)


def test_tcp_rejects_missing_or_nonparallel_hardware(x5_assets):
    with pytest.raises(ValueError, match='exactly two distinct'):
        grasp_point_geometry(x5_assets / 'X5A.urdf', ('joint7', 'joint7'))
    with pytest.raises(ValueError, match='finger joints are missing'):
        grasp_point_geometry(x5_assets / 'X5A.urdf', ('joint7', 'unknown'))


def test_binary_mesh_reader_rejects_truncated_cad(tmp_path):
    path = tmp_path / 'bad.STL'
    path.write_bytes(bytes(80) + struct.pack('<I', 1))
    with pytest.raises(ValueError, match='STL size'):
        stl_vertices(path)


def test_calibration_is_identical_after_assets_move_to_another_host_root(x5_assets):
    first = calibrate(x5_assets)
    copied = x5_assets.parent / (x5_assets.name + '_copied')
    shutil.copytree(x5_assets, copied)
    assert calibrate(copied) == first
