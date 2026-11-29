# Disproof RUA

The current release is **DisproofRUA-Preview**.

Disproof RUA lets an Agent control robots through Python Skills shared across
benchmarks. Adapters translate Skills into native device Actions. The Harness
runs the Agent and records each session.

- [SDK and examples](src/disproof_rua/codex/template/AGENTS.md)
- [RoboDojo Sim Agent Track](adapter/robodojo/README.md)

## Install

Use Python 3.11 and install the SDK from this checkout.

```bash
python -m pip install -e ".[dev]"
```

Use a separate environment for each simulator. For RoboDojo, follow the
[XPolicyLab deployment guide](adapter/robodojo/README.md). For a standalone
benchmark run, select the corresponding [adapter](adapter/).

| Benchmark | Setup |
| --- | --- |
| LIBERO-PRO | Install `.[dev,libero]` and the pinned LIBERO-PRO checkout below. |
| RoboCasa | Use a native RoboCasa environment with `adapter/robocasa/binding.py`. |
| RoboSuite | Install `.[dev,robosuite]` and generate the robot calibration with `tools.robosuite_smoke`. |
| RoboTwin | Use its native Linux/NVIDIA environment and generate gripper geometry with `tools.calibrate_robotwin_grippers`. |

For LIBERO-PRO, complete the simulator's first-use setup after installing the
checkout:

```bash
git clone https://github.com/Zxy-MLlab/LIBERO-PRO.git /path/to/LIBERO-PRO
git -C /path/to/LIBERO-PRO checkout eafdb809426b13153aa1e4c42d6601844217dfec
python -m pip install -e ".[dev,libero]"
python -m pip install --no-deps --config-settings editable_mode=compat -e /path/to/LIBERO-PRO
```

RoboSuite's `calibrate` and `check` commands write and validate per-robot
calibration. Set `gripper_calibration_path` to the corresponding JSON file.
For RoboTwin, the calibration input is a native adapter configuration
with `root` and a training `case`. Use its output as `grasp_geometry_path`.

```bash
python -m tools.robosuite_smoke calibrate --output /path/to/calibration
python -m tools.robosuite_smoke check --output /path/to/calibration
python -m tools.calibrate_robotwin_grippers --config /path/to/device.json \
  --output /path/to/dual-gripper-calibration.json
```

## Run a standalone case

Prepare a separate Python environment for the Agent.

```bash
bash tools/setup_agent_python.sh /absolute/path/to/agent-env
```

Put your runtime settings in `.disproof_rua/private.json` or outside the checkout.
For example, use the following fields for Codex login and LIBERO-PRO:

```json
{
  "codex_path": "/absolute/path/to/codex",
  "codex_auth_file": "~/.codex/auth.json",
  "model": "gpt-6-astra",
  "reasoning_effort": "high",
  "runtime_python": "/absolute/path/to/simulator-env/bin/python",
  "agent_python": "/absolute/path/to/agent-env/bin/python",
  "adapter_path": "/absolute/path/to/DisproofRUA/adapter/libero_pro/binding.py",
  "adapter_config": {"root": "/absolute/path/to/LIBERO-PRO"}
}
```

For API access, configure `base_url` and `api_key` instead of
`codex_auth_file`. Keep credentials and runtime settings out of Git.

```bash
/path/to/simulator-env/bin/python -m disproof_rua.runner /path/to/case.json \
  --settings .disproof_rua/private.json --output /path/to/runs/new-attempt
```

Use a new output directory per run. The optional SSH launcher
`python -m tools.remote_runtime run` accepts the same case and output arguments
with a settings file containing `remote_device`. Set `save_trace=true` when
you need a detailed private trace.

## Device API

Inside an active session, connect to the robot and cameras via the SDK.

```python
from disproof_rua import connect

connection = connect()
observation = connection.cameras["scene"].observe(save_path="snapshots/start")
print(observation)
print(connection.robot.state)
```

Robot state refreshes after control actions. Camera capture is explicit.
For multi-view landmarks, see the
[SceneMemory example](src/disproof_rua/codex/template/examples/measure_with_cameras.md).
Use `python -m tools.scene_audit JOURNAL OUTPUT_DIR` to inspect a saved journal.

## Optional model services

Run model services in separate environments from the simulator. Configure their
endpoints in the adapter that uses them.

| Service | Environment and weights | Command |
| --- | --- | --- |
| SAM 2.1 | Torch 2.6 and torchvision 0.21. Install `.[perception]` with `SAM2_BUILD_CUDA=0` and `--no-build-isolation`. Use the [Hiera-Tiny checkpoint](https://github.com/facebookresearch/sam2#model-description). | `python -m tools.perception_server --checkpoint /path/to/sam2.1_hiera_tiny.pt --device cuda` |
| DA3 | Python 3.11 CUDA environment with [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4) and [DA3-BASE](https://huggingface.co/depth-anything-3/DA3-BASE) weights. | `python -m tools.reconstruction_server --model /path/to/DA3-BASE` |
| GraspGenX | Linux/NVIDIA environment with upstream revision `b9429097728cb1c430dd78b92edf17ba318aad03` and matching checkpoints. | `python -m tools.grasp_model_server --checkpoints /path/to/checkpoints` |

Use the adapter's declared capabilities to discover the available Skills.
For motion planning, use the adapter's matching CUDA/cuRobo environment.

## Source layout

| Path | Responsibility |
| --- | --- |
| `src/disproof_rua/robot/`, `src/disproof_rua/camera/` | Shared state, Actions, Skills and geometry |
| `src/disproof_rua/client.py` | Session SDK |
| `src/disproof_rua/server.py`, `runner.py`, `codex/` | Device service, session lifecycle and model execution |
| `adapter/` | Benchmark and hardware integration |

Run the regression suite with `python -m pytest -q`. Type checking is available
with `python -m pyright` in the corresponding development environment.
