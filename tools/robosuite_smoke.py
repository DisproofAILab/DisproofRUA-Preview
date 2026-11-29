"""Local calibration and native interface checks, separate from formal transfer cases."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from typing import Any

import numpy as np

from adapter.robosuite.binding import (ROBOTS, SINGLE_TASKS, DUAL_TASKS, make_env, calibrate_grippers,
                               RoboSuiteRobotActions)
from adapter.robosuite.grasp import export_grasp_geometry
from disproof_rua.server import create_episode
from disproof_rua.settings import RuntimeSettings
from disproof_rua.types import Pose
from disproof_rua.utils import Tracer, public_value


def calibrate(output):
    for robot in ROBOTS:
        env = make_env({'task': 'Lift' if robot == 'Sawyer' else 'TwoArmLift',
                        'embodiment': robot, 'seed': 2026111201, 'max_steps': 2400})
        try:
            env.reset()
            data = calibrate_grippers(env)
            (output / (robot + '_calibration.json')).write_text(json.dumps(data, indent=2))
            # CAD export reuses the measured curve without another drive sweep.
            geometry = export_grasp_geometry(RoboSuiteRobotActions(env, data))
            (output / (robot + '_grasp_geometry.json')).write_text(json.dumps(geometry, indent=2))
        finally:
            env.close()


def check(output, planning_python=None):
    reports = []
    for robot in ROBOTS:
        tasks = SINGLE_TASKS if robot == 'Sawyer' else DUAL_TASKS
        for task in tasks:
            config = {'case': {'id': f'smoke_{robot}_{task}', 'task': task, 'embodiment': robot,
                               'seed': 2026111202, 'max_steps': 2400},
                      'gripper_calibration_path': str(output / (robot + '_calibration.json'))}
            # Check kinematics on one ordinary configuration per body and on fixed tools.
            if task in ('Lift', 'TwoArmLift', 'Wipe', 'TwoArmPegInHole'):
                config['curobo_python'] = planning_python
            episode = create_episode(RuntimeSettings(Path('adapter/robosuite/binding.py').resolve(), config,
                                                       case_timeout_s=None), Tracer(compact=True))
            try:
                body: Any = episode.connection.robot  # Capabilities are assembled by the adapter.
                before = body._read_state()
                targets = {name: replace(arm.pose, position=(arm.pose.position[0], arm.pose.position[1],
                                                            arm.pose.position[2] + .025))
                           for name, arm in before.effectors.items()}
                if len(targets) == 2:
                    motion = body.actions.move_tcps(targets, position_tolerance_m=.005)
                else:
                    motion = body.move_to(next(iter(targets.values())))
                assert motion.success, (robot, task, motion)
                assert body.return_home(effector=next(iter(targets))).success
                fixed = task in ('Wipe', 'TwoArmPegInHole')
                if fixed:
                    assert not body.max_opening_m
                    assert all(arm.gripper is None for arm in before.effectors.values())
                    assert not hasattr(body, 'set_gripper')
                    assert 'set_gripper' not in episode.methods['robot']
                else:
                    for name in targets:
                        assert body.set_gripper(.5, effector=name).success
                        measured = body.actions.read_gripper(effector=name)
                        assert abs(measured.opening - .5) <= .05, measured
                        body.move_to(body.actions.read_tcp(effector=name), effector=name)
                        assert abs(body.actions.read_gripper(effector=name).opening - .5) <= .08
                        assert body.set_gripper(1., effector=name).success
                calibration = {}
                if planning_python and config.get('curobo_python'):
                    for name in targets:
                        analysis = body.check_motion(body.actions.read_tcp(effector=name), effector=name)
                        calibration[name] = analysis['calibration']
                        assert calibration[name]['position_error_m'] < 1e-4, analysis
                        assert calibration[name]['rotation_error_rad'] < 1e-4, analysis
                camera = episode.connection.cameras['scene']
                frame = camera.actions.capture(camera='scene')
                assert frame.rgb.shape == (256, 256, 3) and frame.depth.shape == (256, 256)
                height = None
                if robot == 'Tiago' and task == 'TwoArmLift':
                    original = body.actions.read_elevation().height_m
                    raised = body.adjust_height(min(original + .06, .3))
                    assert raised.success, raised
                    for name in targets:
                        assert body.return_home(effector=name).success
                        if planning_python:
                            a = body.check_motion(body.actions.read_tcp(effector=name), effector=name)
                            assert a['calibration']['position_error_m'] < 1e-4
                    pose = body.actions.read_base()
                    # Move away from the table; a blocked chassis is not a
                    # valid test of the base velocity/frame binding.
                    target = replace(pose, position=(pose.position[0] - .08, pose.position[1], pose.position[2]))
                    navigation = body.navigate(target, timeout_s=10.)
                    # Keep a native blocked-motion result as an explicit
                    # qualification limitation, never silently mark it reached.
                    height = {'before_m': original, 'raised': raised, 'navigation': navigation}
                passed = height is None or height['navigation'].success
                row = public_value({'robot': robot, 'task': task, 'passed': passed, 'fixed_tool': fixed,
                    'state': before, 'calibration': calibration, 'height': height})
                reports.append(row)
                (output / 'native_checks.json').write_text(json.dumps(reports, indent=2))
                print(json.dumps({'robot': robot, 'task': task, 'passed': passed}), flush=True)
            finally:
                episode.close()
    if any(not row['passed'] for row in reports):
        raise SystemExit('Native checks have unresolved failures; inspect native_checks.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['calibrate', 'check'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--planning-python')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == 'calibrate':
        calibrate(args.output)
    else:
        check(args.output, args.planning_python)


if __name__ == '__main__':
    main()
