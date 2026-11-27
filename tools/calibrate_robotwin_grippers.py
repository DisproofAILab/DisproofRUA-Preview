"""Export and qualify both native grippers using hardware CAD and FK only."""
import argparse
import json
from pathlib import Path

import numpy as np

from adapter.robotwin.binding import RoboTwinTask, RoboTwinRobotActions
from adapter.robotwin.grasp import calibrate_gripper, calibrated_geometry, collision_vertices, link_poses
from adapter.robotwin.motion import robotwin_planners


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    config.pop('grasp_geometry_path', None)
    task = RoboTwinTask(config)
    try:
        actions = RoboTwinRobotActions(task.native_env, task.native_env.robot)
        before = task.state_hash()
        positions = {arm: hand['entity'].get_qpos().copy() for arm, hand in actions.hands.items()}
        bindings, checks = {}, []
        with robotwin_planners(actions, config['curobo_python']):
            for arm in actions.hands:
                binding = calibrate_gripper(actions, arm)
                bindings[arm] = binding
                checks.append({'effector': arm, 'native_declared_opening_m': actions.hands[arm]['max_width'],
                               'cad_distal_opening_m': binding['sweep_volume_params']['extents_open'][0]})
                for opening in (0., .25, .5, .75, 1.):
                    geometry = calibrated_geometry(actions, binding, arm, opening)
                    checks.append({'effector': arm, 'opening': opening,
                        'sweep_volume_params': geometry['sweep_volume_params'],
                        'collision_bodies': len(geometry['collision_bodies']),
                        'hardware_signature': binding['hardware_signature']})
                # Same public hardware geometry must survive a different arm pose.
                hand = actions.hands[arm]
                links = hand['entity'].get_links()
                poses = link_poses(actions, arm, [link.name for link in links])
                error = max(float(np.max(np.abs(poses[link.name] - link.pose.to_transformation_matrix())))
                            for link in links)
                if error > 1e-4:
                    raise ValueError(f'Native FK does not reproduce measured links: {arm}, {error}')
                checks.append({'effector': arm, 'native_fk_max_matrix_error': error})
                aabb_errors = []
                calibrated_links = {body['link'] for body in binding['native_bodies']}
                for link in links:
                    if link.name not in calibrated_links:
                        continue
                    matrix = link.pose.to_transformation_matrix()
                    vertices = np.concatenate([collision_vertices(shape) for shape in link.get_collision_shapes()])
                    world = vertices @ matrix[:3, :3].T + matrix[:3, 3]
                    reconstructed = np.array([world.min(0), world.max(0)])
                    aabb_errors.append(float(np.max(np.abs(reconstructed - link.compute_global_aabb_tight()))))
                aabb_error = max(aabb_errors)
                if aabb_error > .001:
                    raise ValueError(f'Native collision mesh bounds disagree: {arm}, {aabb_error} m')
                checks.append({'effector': arm, 'native_collision_aabb_max_error_m': aabb_error})
        if task.state_hash() != before or any(not np.array_equal(
                actions.hands[arm]['entity'].get_qpos(), qpos) for arm, qpos in positions.items()):
            raise ValueError('Gripper calibration changed the native physical state')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({'effectors': bindings}, indent=2) + '\n')
        receipt = {'case': config['case'], 'checks': checks, 'native_state_unchanged': True,
                   'source': 'Known robot hardware only; no object poses or geometry'}
        args.output.with_suffix('.verified.json').write_text(json.dumps(receipt, indent=2) + '\n')
        print(json.dumps({'calibration': str(args.output), 'checks': len(checks), 'physics_unchanged': True}))
    finally:
        task.close()


if __name__ == '__main__':
    main()
