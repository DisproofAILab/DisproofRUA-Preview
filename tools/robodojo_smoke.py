"""Check one RoboDojo adapter binding without querying a language model.

The smoke test verifies native reset, RGB-D calibration, episode-local poses,
single/paired no-op Cartesian actions, and each explicitly configured optional
service.  It intentionally records no task outcome: it is an infrastructure
gate, not an evaluation rollout.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from unicraft.server import assemble_connection, load_adapter
from unicraft.camera.library import point_cloud
from unicraft.client import action_methods
from unicraft.types import Pose
from unicraft.utils import public_value


def _service_health(endpoint: str | None) -> dict[str, Any] | None:
    if endpoint is None:
        return None
    reply = httpx.get(endpoint.rstrip("/"), timeout=20.0, trust_env=False)
    reply.raise_for_status()
    payload = reply.json()
    if not payload.get("ready"):
        raise ValueError(f"Service is not ready: {endpoint}")
    return payload


def run(config: dict[str, Any], adapter_path: Path) -> dict[str, Any]:
    """Run only alignment checks; this never sends a task-solving policy."""
    required = ('segmentation_endpoint', 'grasp_model_endpoint', 'grasp_geometry_path', 'curobo_python')
    if any(not config.get(key) for key in required):
        raise ValueError('The full smoke gate requires segmentation, grasp inference and motion analysis')
    adapter = load_adapter(adapter_path)
    resources = ExitStack()
    try:
        print('Opening native environment and optional bindings', flush=True)
        setup = resources.enter_context(adapter.open_adapter(config))
        connection = assemble_connection(setup)
        import omni.graph.core as og  # pyright: ignore[reportMissingImports]
        conveyor_version = og.GraphRegistry().get_node_type_version('isaacsim.asset.gen.conveyor.IsaacConveyor')
        if conveyor_version is None or conveyor_version < 1:
            raise ValueError('Native conveyor graph nodes are unavailable')
        print('Native environment assembled; checking measured actions', flush=True)
        evaluator = setup.evaluator
        if evaluator is None:
            raise ValueError("RoboDojo smoke test requires native task evaluation")
        before = evaluator.evaluate()
        if before.success or before.truncated or before.terminated:
            raise ValueError("Native case is already terminal after reset")
        actions = connection.robot.actions
        import carb  # pyright: ignore[reportMissingImports]
        import torch  # Native runtime only, after Isaac's app has been launched.
        requested = int(config.get('device_id', 0))
        tensor_device = evaluator.native_env.robot_manager.robot_key[0].data.joint_pos.device
        active_gpu = carb.settings.get_settings().get('/renderer/activeGpu')
        # RoboDojo's native scene config defaults to CPU physics. Preserve
        # that backend; the requested GPU selects RTX rendering, not a new
        # simulation backend for this benchmark.
        expected_device = str(evaluator.native_env.sim_config.get('device', 'cpu'))
        if str(tensor_device) != expected_device:
            raise ValueError(f'Native physics tensors use {tensor_device}, expected {expected_device}')
        if active_gpu is not None and int(active_gpu) != requested:
            raise ValueError(f'Vulkan active GPU {active_gpu} differs from requested CUDA GPU {requested}')
        multi_gpu = carb.settings.get_settings().get('/renderer/multiGpu/enabled')
        if multi_gpu:
            raise ValueError('Each scheduled worker must render on only its assigned GPU')
        gpu = {'requested_index': requested, 'joint_tensor_device': str(tensor_device),
               'renderer_active_gpu': active_gpu,
               'multi_gpu_rendering': multi_gpu,
               'cuda_uuid': str(torch.cuda.get_device_properties(requested).uuid)}
        planner_devices = {name: str(planner.device_cfg.device)
                           for name, planner in evaluator.native_env.robot_manager.planner.items()}
        if not planner_devices or any(device != f'cuda:{requested}' for device in planner_devices.values()):
            raise ValueError(f'Native motion planners do not use assigned GPU {requested}: {planner_devices}')
        if torch.cuda.current_device() != requested:
            raise ValueError('CUDA graph capture device differs from the assigned planner device')
        gpu['planner_devices'] = planner_devices
        start_steps = evaluator.steps
        if 'hold' not in action_methods(connection.robot):
            raise ValueError('Optional service assembly dropped the native hold capability')
        actions.hold(.08)
        if evaluator.steps != start_steps + 2:
            raise ValueError('A .08 s hold must consume exactly two native 25 Hz control steps')
        closure = actions.set_gripper(0., effector='left')
        closed = actions.read_gripper(effector='left')
        reopened = actions.set_gripper(1., effector='left')
        if not closure.success or closed.holding is not None or not reopened.success:
            raise ValueError(f'Empty-hand gripper calibration failed: {closure}, {closed}, {reopened}')
        print('Native hold and empty-hand gripper checks passed; capturing RGB-D', flush=True)
        frames, samples = {}, {}
        for name, camera in connection.cameras.items():
            frame = camera.actions.capture(camera=name)
            if frame.depth is None or not np.isfinite(frame.intrinsics).all():
                raise ValueError(f"{name} does not provide finite calibrated RGB-D")
            frames[name] = {
                "shape": list(frame.rgb.shape),
                "valid_depth": int(np.isfinite(frame.depth).sum()),
                "world_from_camera": np.round(frame.world_from_camera, 7).tolist(),
            }
            samples[name] = frame
        current = {name: actions.read_tcp(effector=name) for name in connection.robot.max_opening_m}
        # Nonzero free-space movement exercises the actual native controller.
        # A zero-distance request may legitimately complete without any tick.
        target = Pose(tuple(np.asarray(current['left'].position) + [0., 0., .02]), current['left'].quaternion)
        single = actions.move_tcp(target, effector="left", position_tolerance_m=.003)
        paired = actions.move_tcps(current, position_tolerance_m=.003)
        if not single.success or not paired.success:
            raise ValueError(f"Native action mapping failed: single={single}, paired={paired}")
        # Exercise repeated CUDA graph use on both arms, rather than only the
        # first successful planner call after warmup.
        for _ in range(3):
            for name, home in current.items():
                raised = Pose(tuple(np.asarray(home.position) + [0., 0., .02]), home.quaternion)
                outward = actions.move_tcp(raised, effector=name, position_tolerance_m=.003)
                returned = actions.move_tcp(home, effector=name, position_tolerance_m=.003)
                if not outward.success or not returned.success:
                    raise ValueError(f'Repeated native planner calls failed for {name}: {outward}, {returned}')
        print('RGB-D and Cartesian checks passed; invoking optional services', flush=True)
        calculation_steps = evaluator.steps
        services = {
            "sam2": _service_health(config.get("segmentation_endpoint")),
            "graspgenx": _service_health(config.get("grasp_model_endpoint")),
        }
        if config.get("grasp_geometry_path"):
            services["grasp_geometry"] = {
                name: actions.read_grasp_geometry(effector=name)
                for name in connection.robot.max_opening_m
            }
        frame = samples['scene']
        camera = connection.cameras['scene']
        segmentation = camera.actions.segment_mask(frame, (400., 400., 600., 600.), (500., 500.))
        if segmentation['mask'].shape != frame.rgb.shape[:2]:
            raise ValueError('Segmentation mask does not match the captured image')
        cloud = point_cloud(frame)
        points = cloud[segmentation['mask'] & np.isfinite(cloud).all(axis=2)]
        if len(points) < 9:
            raise ValueError('The captured RGB-D sample did not provide a usable inference cloud')
        prediction = actions.infer_grasps(points[::max(1, len(points) // 20000)], effector='left')
        services['grasp_inference'] = {'candidates': len(prediction['scores']), 'provenance': prediction['provenance']}
        if config.get("curobo_python"):
            services["curobo"] = {
                name: actions.analyze_motion([actions.read_tcp(effector=name)], np.empty((0, 3)), effector=name)
                for name in current
            }
        if evaluator.steps != calculation_steps:
            raise ValueError('A perception or feasibility calculation advanced the native environment')
        return public_value(
            {
                "status": "adapter_ready",
                "case": config["case"],
                "instruction_sha256": hashlib.sha256(setup.evaluator.instruction.encode()).hexdigest(),
                "native_steps_before": start_steps,
                "native_steps_after": evaluator.steps,
                "empty_hand_gripper": empty,
                "native_runtime": {"physics_dt_s": float(evaluator.native_env.dt),
                                   "control_hz": float(evaluator.native_env.obs_manager.collect_freq),
                                   "conveyor_node_version": conveyor_version},
                "gpu_binding": gpu,
                "frames": frames,
                "services": services,
                "robot_actions": list(action_methods(connection.robot)),
                "instruction": setup.evaluator.instruction,
                "final_native_state": evaluator.evaluate(),
            }
        )
    except BaseException as exc:
        print(f'Native binding check failed: {type(exc).__name__}: {exc}', flush=True)
        raise
    finally:
        resources.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, default=Path("adapter/robodojo/binding.py"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = run(json.loads(args.config.read_text()), args.adapter.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
