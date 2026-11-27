"""Validate grasp commands and RGB-only verification in an independent MuJoCo scene."""

import argparse
from collections.abc import Callable
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from adapter.common.grasp_model import infer_grasps
from adapter.common.motion_analysis import CuroboPlanner, pose_dict
from adapter.common.mujoco_model import export_robot
from adapter.common.perception import RGBReconstruction, image_request
from unicraft.camera.reconstruction import select_surface
from unicraft.camera.triangulation import PointEstimate, RayObservation, triangulate
from unicraft.robot import Feasibility, Grasping, Robot
from unicraft.robot.actions import CartesianMotion, ExecutionScene, GripperControl, MotionAnalysis
from unicraft.types import CameraFrame, GripperState, OperationStopped, Pose, Region, Result
from unicraft.utils import write_json


FIXTURE = Path(__file__).with_name('fixtures') / 'rgb_contact.xml'
CAMERAS = ('front', 'left', 'right')
SLIDES = ('slide_x', 'slide_y', 'slide_z')
JAWS = ('jaw_left', 'jaw_right')
IDENTITY = (0., 0., 0., 1.)
DOWN = (1., 0., 0., 0.)
HERTZ = 20


class ProbeRobot(Grasping, Feasibility, Robot):
    pass


class CompiledRobot:
    """Adapt the compiled MuJoCo arrays to the shared robot-only exporter."""

    def __init__(self, model):
        self.model = model

    def __getattr__(self, name):
        return getattr(self.model, name)

    def body_name2id(self, name):
        return self.model.body(name).id

    def joint_id2name(self, index):
        return self.model.joint(index).name


def robot_description(model, work: Path) -> dict:
    robot = ET.parse(FIXTURE).find('worldbody/body[@name="slide_x"]')
    assert robot is not None
    fragment = ET.tostring(robot, encoding='unicode')
    path, _ = export_robot(CompiledRobot(model), f'<mujoco><worldbody>{fragment}</worldbody></mujoco>', work)
    spheres = {}
    for name in ('palm', *JAWS):
        geom = model.geom(name)
        # A row of bounded half-boxes covers each physical gripper collider.
        count = 9 if name == 'palm' else 3
        half = geom.size.copy()
        axis = 0 if name == 'palm' else 2
        half[axis] /= count
        radius = float(np.linalg.norm(half))
        centres = np.repeat(geom.pos[None], count, axis=0)
        centres[:, axis] += np.linspace(-geom.size[axis] + half[axis], geom.size[axis] - half[axis], count)
        spheres[name] = [{'center': point.tolist(), 'radius': radius} for point in centres]
    return {'path': str(path), 'arm_joints': list(SLIDES), 'finger_joints': list(JAWS),
            'tcp_body': 'palm', 'tcp_position': [0., 0., 0.], 'tcp_quaternion': list(DOWN),
            'finger_positions': {name: model.joint(name).range.tolist() for name in JAWS},
            'collision_spheres': spheres}


class Gantry(CartesianMotion, GripperControl, MotionAnalysis, ExecutionScene):
    """Use calibrated robot state and observed geometry, without reading the object."""

    def __init__(self, model, data):
        self.model, self.data = model, data
        self.planner: CuroboPlanner | None = None
        self.observed_points = np.empty((0, 3))
        self.context: dict[str, Region | None] = {'contact': None, 'carried': None}
        table = model.geom('table')
        self.obstacles = (Region(0, Pose(tuple(table.pos), IDENTITY), tuple(table.size * 2)),)
        self.opening = 1.
        self.ticks = 0
        self.events = []
        self.after_closure: Callable[[], None] | None = None
        self.substeps = round(1. / HERTZ / model.opt.timestep)
        for name, position in zip((*SLIDES, *JAWS), (-.12, .015, .13, .034, .034)):
            data.joint(name).qpos[0] = position
            data.actuator(name).ctrl[0] = position
        mujoco.mj_step(model, data, nstep=80)

    def advance(self, ticks: int) -> None:
        mujoco.mj_step(self.model, self.data, nstep=ticks * self.substeps)
        self.ticks += ticks

    def planning_state(self) -> dict:
        return {'joints': {name: float(self.data.joint(name).qpos[0]) for name in (*SLIDES, *JAWS)},
                'tcp': pose_dict(self.read_tcp(effector='arm'))}

    def read_tcp(self, *, effector):
        site = self.data.site('tcp')
        return Pose(tuple(site.xpos), tuple(Rotation.from_matrix(site.xmat.reshape(3, 3)).as_quat()))

    def read_gripper(self, *, effector):
        return GripperState(commanded_opening=self.opening)

    def read_gripper_width(self, *, effector, opening=1.):
        return .010 + .068 * opening

    def set_gripper(self, opening, *, effector, duration_s=.8, tolerance=.05):
        if not 0. <= opening <= 1.:
            raise ValueError('Use a normalized opening')
        for name in JAWS:
            low, high = self.model.joint(name).range
            self.data.actuator(name).ctrl[0] = low + (high - low) * opening
        self.opening = opening
        self.advance(max(1, round(HERTZ * duration_s)))
        self.events.append({'kind': 'jaw_command', 'opening': opening, 'tick': self.ticks})
        if opening == 0. and self.after_closure is not None:
            self.after_closure()
        return Result('unknown', 'Command acknowledged, holding is not measured', self.read_gripper(effector=effector),
                      command_accepted=True)

    def read_motion_scene(self, *, effector):
        return self.context.copy()

    def set_motion_scene(self, *, effector, carried=None, contact=None):
        self.context = {'carried': carried, 'contact': contact}
        return {'status': 'configured'}

    def analyze_motion(self, targets, points, *, effector, carried=None, contact=None, opening=None):
        assert self.planner is not None
        report = self.planner.analyze(targets, points if len(points) else self.observed_points, carried=carried,
                                      contact=contact, opening=opening, obstacles=self.obstacles, effector=effector)
        self.events.append({'kind': 'candidate', 'tick': self.ticks, 'report': report})
        return report

    def move_tcp(self, target, *, effector, timeout_s=8., position_tolerance_m=.006,
                 rotation_tolerance_rad=.12, stop_on_stall=False):
        assert self.planner is not None
        scenes = {effector: self.context}
        plan = self.planner.plan({effector: target}, self.observed_points, execution_scenes=scenes,
                                 obstacles=self.obstacles)
        self.events.append({'kind': 'plan', 'target': target, 'tick': self.ticks,
                            'report': {field: value for field, value in plan.items() if field != 'trajectory'}})
        if plan['status'] != 'found':
            return Result('failure', 'No shared cuRobo plan', self.read_tcp(effector=effector))
        path = plan['trajectory']
        limit = round(timeout_s * HERTZ)
        if len(path) > limit:
            return Result('failure', 'Path exceeds the native move budget', self.read_tcp(effector=effector))
        report = self.planner.check_joint_path(path, self.observed_points, execution_scenes=scenes,
                                               obstacles=self.obstacles)
        self.events.append({'kind': 'path_check', 'commands': len(path), 'tick': self.ticks, 'report': report})
        if report['status'] != 'clear':
            return Result('failure', 'Shared cuRobo did not clear the exact path', self.read_tcp(effector=effector))
        for joints in path:
            for name, position in joints.items():
                self.data.actuator(name).ctrl[0] = position
            self.advance(1)
        self.advance(min(8, limit - len(path)))
        measured = self.read_tcp(effector=effector)
        distance = float(np.linalg.norm(np.subtract(measured.position, target.position)))
        angle = (Rotation.from_quat(measured.quaternion) * Rotation.from_quat(target.quaternion).inv()).magnitude()
        self.events.append({'kind': 'arrival', 'tick': self.ticks, 'measured': measured, 'error_m': distance})
        status = 'success' if distance <= position_tolerance_m and angle <= rotation_tolerance_rad else 'failure'
        return Result(status, f'Measured position error {distance:.4f} m', measured)


def capture_views(model, data, renderer, sequence: int, output: Path) -> dict[str, CameraFrame]:
    views = {}
    for index, name in enumerate(CAMERAS):
        renderer.update_scene(data, camera=name)
        image = renderer.render()
        height, width = image.shape[:2]
        focal = height / (2 * np.tan(np.deg2rad(model.camera(name).fovy[0]) / 2))
        intrinsic = np.array([[focal, 0, (width - 1) / 2], [0, focal, (height - 1) / 2], [0, 0, 1]])
        camera = data.camera(name)
        extrinsic = np.eye(4)
        extrinsic[:3, :3] = camera.xmat.reshape(3, 3) @ np.diag([1., -1., -1.])
        extrinsic[:3, 3] = camera.xpos
        frame = CameraFrame(image, None, intrinsic, extrinsic, sequence + index)
        views[name] = frame
        Image.fromarray(frame.rgb).save(output / f'{sequence:02}_{name}.png')
        write_json(output / f'{sequence:02}_{name}.json',
                   {**frame.to_dict(), 'intrinsics': intrinsic, 'world_from_camera': extrinsic})
    return views


def marked_point(views: dict[str, CameraFrame], channel: int) -> PointEstimate | None:
    """Match one printed RGB fiducial using the scene-memory triangulator."""
    rays = []
    for frame in views.values():
        selected = frame.rgb[:, :, channel]
        other = np.max(frame.rgb[:, :, [axis for axis in range(3) if axis != channel]], axis=2)
        y, x = np.nonzero((selected > 95) & (other < selected * .42))
        if len(x) >= 8:
            rays.append(RayObservation((float(np.mean(x)), float(np.mean(y))),
                                       frame.intrinsics, frame.world_from_camera))
    return triangulate(rays)


def marked_surface(views: dict[str, CameraFrame]) -> tuple[np.ndarray, list[float]] | None:
    estimates = [marked_point(views, channel) for channel in range(3)]
    if any(estimate is None for estimate in estimates):
        return None
    found = [estimate for estimate in estimates if estimate is not None]
    return np.array([estimate.position_m for estimate in found]), [estimate.reprojection_rmse_px for estimate in found]


def marker_center(markers: np.ndarray) -> np.ndarray:
    return (markers[1] + markers[2]) / 2


def measured_contact(markers: np.ndarray) -> tuple[np.ndarray, Region, float]:
    palm = marker_center(markers) - [0., 0., .012]
    span = float(np.linalg.norm(markers[1] - markers[0]))
    # The visible top patch gives an approach centre. Local contact allowance
    # widens the patch slightly for the fingers, not a claim about hidden faces.
    return palm, Region(0, Pose(tuple(palm), IDENTITY), (span + .016, .046, .036)), span


def occlude_after_probe(model, data):
    """Move two opaque lens covers in a test intervention independent of the object."""
    for body, name in zip(('lens_cover', 'second_lens_cover'), CAMERAS[:2]):
        camera = data.camera(name)
        rotation = camera.xmat.reshape(3, 3)
        cover = int(model.body(body).mocapid[0])
        data.mocap_pos[cover] = camera.xpos - rotation[:, 2] * .075
        data.mocap_quat[cover] = np.roll(Rotation.from_matrix(rotation).as_quat(), 1)
    mujoco.mj_forward(model, data)


def tool_diagnostics(views, segmentation_endpoint, reconstruction_endpoint, grasp_endpoint):
    """Exercise configured models on the rendered RGB, independently of candidate choice."""
    if not segmentation_endpoint and not reconstruction_endpoint and not grasp_endpoint:
        return {}
    if not segmentation_endpoint or not reconstruction_endpoint:
        raise ValueError('Model probe needs both SAM and reconstruction endpoints')
    frame = views['front']
    mask_hint = frame.rgb[:, :, 0] > frame.rgb[:, :, 2] * 1.9
    y, x = np.nonzero(mask_hint & (frame.rgb[:, :, 0] > 115))
    if not len(x):
        raise RuntimeError('RGB target is not visible in model probe')
    height, width = frame.rgb.shape[:2]
    box = (max(0, x.min() - 3) / width * 1000, max(0, y.min() - 3) / height * 1000,
           min(width, x.max() + 4) / width * 1000, min(height, y.max() + 4) / height * 1000)
    try:
        segments = image_request(segmentation_endpoint.rstrip('/') + '/segment',
                                 {'rgb': frame.rgb, 'bbox': box, 'seed': None})
        mask = np.asarray(segments['mask'], dtype=bool)
        if not mask.any():
            raise ValueError('SAM returned an empty mask')
        reconstruction = RGBReconstruction(reconstruction_endpoint, lambda: views)
        surfaces, provenance = reconstruction.surfaces(views)
        points, _, coverage = select_surface(frame, surfaces['front'], mask)
        report = {'status': 'success', 'mask_pixels': int(mask.sum()), 'supported_points': len(points),
                  'coverage': coverage, 'reconstruction': provenance}
        if grasp_endpoint:
            width = .078
            geometry = {'sweep_volume_params': {'extents_open': [width, .024, .022],
                        'offset_open': [0., 0., .013], 'extents_mid': [.044, .024, .022],
                        'offset_mid': [0., 0., .013], 'fingertip_depth': .024}}
            grasps = infer_grasps(grasp_endpoint, geometry, points)
            report['grasp_model'] = {'request_id': grasps['request_id'], 'candidates': len(grasps['scores']),
                                     'provenance': grasps['provenance']}
        return report
    except (OperationStopped, ValueError) as error:
        return {'status': 'unknown', 'reason': str(error)}


def run_case(args, name: str) -> dict:
    output = args.output / name
    output.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(FIXTURE))
    data = mujoco.MjData(model)
    hardware = Gantry(model, data)
    # This body query belongs to the evaluator and never enters Robot or camera inputs.
    initial_z = float(data.body('scored_object').xpos[2])
    with mujoco.Renderer(model, height=480, width=640) as renderer:
        views = capture_views(model, data, renderer, 0, output)
        observed = marked_surface(views)
        if observed is None:
            raise RuntimeError('The initial calibrated RGB cannot recover the three input markers')
        markers, errors = observed
        result = {'case': name, 'native_depth': False, 'initial_markers_m': markers,
                  'reprojection_rmse_px': errors, 'mode': 'render_preflight' if args.render_only else 'physical'}
        if args.render_only:
            return result
        if name == 'easy':
            result['model_probe'] = tool_diagnostics(views, args.segmentation_endpoint,
                                                     args.reconstruction_endpoint, args.grasp_endpoint)
        hardware.observed_points = markers
        prelift_observations: list[PointEstimate | None] = []

        def observe_closed_gripper():
            prelift_observations.append(marked_point(capture_views(model, data, renderer, 3, output), 0))

        hardware.after_closure = observe_closed_gripper
        planner = CuroboPlanner(args.planner_python, output, robot_description(model, output),
                                hardware.planning_state, frequency=HERTZ)
        hardware.planner = planner
        try:
            robot = ProbeRobot.initialize(hardware, effectors={'arm': hardware.read_gripper_width(effector='arm')})
            position, contact, span = measured_contact(markers)
            axes = [(0., 1., 0.)] if name == 'infeasible' else [(0., 1., 0.), (1., 0., 0.)]
            attempt = robot.grasp_at(tuple(position), approach=(0., 0., -1.), closing_axes=axes,
                                     span_m=span + .018, contact=contact,
                                     clearance=.06, probe_lift_m=.02, step_budget=250)
            result['grasp_at'] = attempt.to_dict()
            before_lift = attempt.value.get('before_lift') if isinstance(attempt.value, dict) else None
            if name == 'occluded':
                occlude_after_probe(model, data)
            before = prelift_observations[-1] if prelift_observations else None
            after = marked_point(capture_views(model, data, renderer, 6, output), 0)
            result['object_before_lift_m'] = None if before is None else before.position_m
            result['object_after_lift_m'] = None if after is None else after.position_m
            if isinstance(before_lift, Pose):
                vision = robot.verify_grasp(before_lift, None if before is None else tuple(before.position_m),
                    None if after is None else tuple(after.position_m), tolerance_m=.005, effector='arm')
                result['verify_grasp'] = vision.to_dict()
            result['native_ticks'] = hardware.ticks
            result['operations'] = hardware.events
        finally:
            planner.close()
    # Evaluation happens after control. Only its summary is written to the report.
    lift = float(data.body('scored_object').xpos[2]) - initial_z
    result['independent_evaluation'] = {'object_lift_m': lift, 'physically_lifted': lift >= .012}
    visible_status = result.get('verify_grasp', {}).get('status')
    if name == 'infeasible':
        rejected = any(event['kind'] == 'candidate' and event['report']['status'] == 'not_found'
                       for event in hardware.events)
        result['passed'] = rejected and hardware.ticks == 0 and abs(lift) < .001
    else:
        expected = 'success' if name == 'easy' else 'unknown'
        result['passed'] = lift >= .012 and attempt.status == 'unknown' and visible_status == expected
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--planner-python')
    parser.add_argument('--case', choices=['easy', 'infeasible', 'occluded', 'all'], default='all')
    parser.add_argument('--segmentation-endpoint')
    parser.add_argument('--reconstruction-endpoint')
    parser.add_argument('--grasp-endpoint')
    parser.add_argument('--require-models', action='store_true')
    parser.add_argument('--render-only', action='store_true')
    args = parser.parse_args()
    if not args.render_only and not args.planner_python:
        parser.error('Physical validation requires the shared GPU planner runtime')
    if args.require_models and not all((args.segmentation_endpoint, args.reconstruction_endpoint, args.grasp_endpoint)):
        parser.error('Provide all three model endpoints to require their real outputs')
    cases = ('easy', 'infeasible', 'occluded') if args.case == 'all' else (args.case,)
    results = []
    for case in cases:
        result = run_case(args, case)
        write_json(args.output / case / 'report.json', result)
        results.append(result)
    write_json(args.output / 'report.json', results)
    for result in results:
        print(result['case'], result.get('passed', 'rendered'), result.get('independent_evaluation', {}), flush=True)
    physical_ok = args.render_only or all(result['passed'] for result in results)
    models_ok = not args.require_models or bool(results[0].get('model_probe', {}).get('grasp_model', {}).get('candidates'))
    if not physical_ok or not models_ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
