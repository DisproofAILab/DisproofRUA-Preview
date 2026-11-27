# UniCraft V2

UniCraft exposes shared Python Skills for robot manipulation and perception.
An Orchestrator composes these Skills during each rollout; external adapters bind
low-level Actions to native devices. The Harness manages task lifecycle, budgets,
source snapshots, recovery and session records.

## Structure

| Path | Responsibility |
|---|---|
| `src/unicraft/robot/` | Robot state, Action contracts, parallel Skills and geometry helpers |
| `src/unicraft/camera/` | Camera capture contracts, measurement Skills and multi-view memory |
| `src/unicraft/types.py` | Shared measurements, results and device declarations |
| `src/unicraft/client.py` | `connect()` and the shared `Connection` access object |
| `src/unicraft/server.py`, `runner.py`, `codex/` | Private device service, session lifecycle and model execution |
| `adapter/<benchmark>/binding.py` | Native entry points for `libero_pro`, `robocasa`, `robodojo`, `robosuite` and `robotwin`, with benchmark-only helpers alongside |
| `adapter/common/` | Shared segmentation, grasp inference and motion-analysis bindings |
| `tools/remote_runtime.py` | SSH deployment, reconnects, log collection and worker cleanup |
| `tests/` | Maintained regression tests for the SDK, adapters and Harness |

For the implementation, start with `types.py` and `client.py`, then read the
robot/camera Skills and one adapter. `runner.py`, `server.py` and `codex/` manage
execution.

Skills own reusable strategy, feedback and recovery. Libraries calculate over
explicit inputs. Adapters own native device bindings and benchmark initialization,
restoration and success checks. Hardware classes compose shared Skills directly;
benchmark-specific classes stay outside `src/`.

For an existing private run configuration, replace `adapter/<benchmark>.py`
with `adapter/<benchmark>/binding.py` in `adapter_path`. Keep deployment settings
and calibration data outside the adapter source packages.

## Install

Use Python 3.11. For the core SDK and tests, run `python -m pip install -e ".[dev]"`
from the checkout. Use a separate environment for each benchmark's native dependencies.
For LIBERO-PRO:

```bash
python3.11 -m venv .venv-libero
.venv-libero/bin/python -m pip install -e ".[dev,libero]"
git clone https://github.com/Zxy-MLlab/LIBERO-PRO.git /path/to/LIBERO-PRO
git -C /path/to/LIBERO-PRO checkout eafdb809426b13153aa1e4c42d6601844217dfec
.venv-libero/bin/python -m pip install --no-deps --config-settings editable_mode=compat -e /path/to/LIBERO-PRO
.venv-libero/bin/python -c "import libero.libero"
```

Complete LIBERO's first-use setup before launching a case. RoboTwin requires a
compatible Linux/NVIDIA environment. The local RoboDojo development adapter uses
the pinned Isaac Sim 5.1 runtime on Linux/NVIDIA, installed with
`tools/setup_robodojo.sh`. It preserves native layouts, dynamic
tasks and reward checks, exposes calibrated RGB-D and advances native 25 Hz control
ticks. RoboDojo cases must declare the native step limit (`horizon_multiplier: 1`).
The adapter does not enable fingertip contact reporting. Gripper feedback shows
measured opening and jaw width, without a `holding` field. Check grasps in the camera.
`tools/robodojo_smoke.py` checks the hardware and optional services before
model rollouts. The services can be run separately as described below.
The separate [RoboDojo Sim Agent Track entry](adapter/robodojo/README.md) accepts
official observations and actions via XPolicyLab without starting Isaac on the policy host.

For standalone robosuite, install `.[dev,robosuite]` in a separate `.venv-robosuite`
environment (1.5.2 with MuJoCo 3.3.1). `adapter/robosuite/binding.py` assembles Sawyer,
Baxter and Tiago from shared Skills. Native Wipe and TwoArmPegInHole retain their
fixed tools: their gripper state is `None` and no gripper Skills are exposed.
Run `python -m tools.robosuite_smoke calibrate --output /path/to/calibration`, then
`python -m tools.robosuite_smoke check --output /path/to/calibration` in that
environment. Pass the resulting `<Robot>_calibration.json` as
`gripper_calibration_path`. Calibration also exports `<Robot>_grasp_geometry.json`,
including per-hand collision shapes and measured jaw curves. Set
`grasp_geometry_path` and `grasp_model_endpoint` to expose optional geometric /
GraspGenX proposals. Optional `curobo_python` and `segmentation_endpoint`
bind the shared CUDA motion planner and SAM 2.1 service. Fixed tools expose no grasp
capability. Initialization follows the native data collector's compiled-XML reset;
the base binding uses measured kinematics and native actuator friction parameters.
Smoke checks are separate from formal task-success evaluations.

Prepare the Agent's public SDK environment outside private worktrees and result
directories with `bash tools/setup_agent_python.sh /absolute/path/to/agent-env`.
Set `agent_python` to that environment's `bin/python`; `runtime_python` remains
the private simulator interpreter. Dependencies and access are checked before
model execution, and both interpreters are recorded in the result.

Create a private `.unicraft/private.json` with absolute paths. For the local Codex login:

```json
{
  "codex_path": "/absolute/path/to/codex",
  "model": "gpt-6-astra",
  "reasoning_effort": "high",
  "codex_auth_file": "~/.codex/auth.json",
  "max_requests": 200,
  "max_output_tokens": null,
  "runtime_python": "/absolute/path/to/.venv-libero/bin/python",
  "agent_python": "/absolute/path/to/agent-env/bin/python",
  "adapter_path": "/absolute/path/to/adapter/libero_pro/binding.py",
  "adapter_config": {"root": "/absolute/path/to/LIBERO-PRO"},
  "case_timeout_s": null
}
```

Each session uses an isolated temporary Codex home. The original login is not
modified. For API execution, use `base_url`, `model` and `api_key` or
`api_key_pool` instead of `codex_auth_file`. Keep credentials outside Git and run
`chmod 600 .unicraft/private.json`. Settings are defined in
[settings.py](src/unicraft/settings.py); API key pool handling is in
[credentials.py](src/unicraft/codex/credentials.py).

## Run

Choose a directory outside the repository for results. Run a benchmark case
with its instruction and explicit native step budget:

```bash
UNICRAFT_RUNS_DIR="$HOME/UniCraft-runs/$(basename "$PWD")"
mkdir -p "$UNICRAFT_RUNS_DIR"
.venv-libero/bin/python -m unicraft.runner /path/to/case.json \
  --settings .unicraft/private.json --output "$UNICRAFT_RUNS_DIR/new-attempt"
```

For GPU benchmarks, run the Actor, public Python environment, native simulator
and optional services on the GPU host. Skills communicate through local sockets
and loopback service addresses. For RoboDojo evaluation through the official
client, follow the [XPolicyLab deployment instructions](adapter/robodojo/README.md).

An optional split deployment keeps the Actor on the launching host and connects
to an SSH device. Add `remote_device` settings and use:

```bash
.venv-libero/bin/python -m tools.remote_runtime run /path/to/case.json \
  --settings .unicraft/remote.json --output "$UNICRAFT_RUNS_DIR/new-remote-attempt"
```

This SSH launcher freezes the SDK, adapter and worker, forwards the device
socket, collects a JSON summary and cleans up the worker. Instance rental and
destruction are managed separately.

By default, `result.json` contains the case, native outcome, budgets, model and
runtime configuration, source hashes, usage and action counters. Full remote
archives and detailed traces are disabled; set `save_trace=true` for debugging.
Agent-created programs and observations remain in its local workspace.
Use a new output directory for each attempt.

### Multi-view camera memory

Any Agent can use `SceneMemory` from `unicraft.camera` without a run setting.
Use `camera.observe(save_path=...)` to save each image and its calibration under
a distinct path. After viewing the RGB image, pass the observation path and
named original-image pixel coordinates to `memory.label()` along with the
frame number saved from `result.value["sequence"]` at capture time. You can
label earlier saved images after newer captures, including images from another
camera in the same episode.

```python
from unicraft.camera import SceneMemory

memory = SceneMemory("scene_memory")
# Use the pixels you marked and the sequence numbers returned by your captures.
memory.label("snapshots/head/observation.json", {"cup": {"rim": (210, 160)}}, expected_sequence=0)
memory.label("snapshots/wrist/observation.json", {"cup": {"rim": (110, 126)}}, expected_sequence=1)
print(memory.get("cup"))
```

Use matching object and landmark IDs in images taken from different camera
positions while the object is stationary. `measure()` returns the distance
between two estimable landmarks in metres. Robot actions stay in the robot SDK.
After an object moves, call `mark_moved()` with the last pre-move capture sequence
and take new observations. Later scripts can reopen the same `scene_memory/`
directory. The event journal is the only persisted state.

Multi-view memory uses RGB labels and calibration, not depth. The local
RoboDojo adapter supports native RGB-D and can disable depth capture with
`adapter_config.calibrated_rgb`. The official RoboDojo policy always uses RGB
and can reconstruct surface geometry from calibrated views. Both modes support
camera memory.

Run the auditor from the repository to reconstruct every revision using the same
geometry as the Agent. Observation paths are relative to the journal directory.
The auditor flags missing observations or mismatched camera IDs and sequences
without changing the geometry reconstructed from the journal.

```bash
python -m tools.scene_audit /path/to/episode/scene_memory/events.jsonl /path/to/audit
```

For older CLI journals containing interaction or hypothesis events, run the
auditor from that rollout's frozen code version.

## Device API

```python
from unicraft import connect

connection = connect()
observation = connection.cameras["scene"].observe(save_path="snapshots/start")
print(observation)
print(connection.robot.state)
```

`connect()` attaches to the existing episode without resetting it. Robot state
refreshes after control actions. Camera capture is explicit: `observe()` returns
Objects in `result.value["objects"]`; `get(id)` reads the latest observation cache.
Run scripts serially. Physical effects survive script exits and errors.

The complete actor-facing API is in the
[session instructions](src/unicraft/codex/template/AGENTS.md). Device integration
uses `open_adapter(config)` yielding `AdapterSetup`, `RobotSpec` and `CameraSpec`.
The server validates Skill Action requirements once during assembly. Native
resources are created and closed by the adapter's context manager.

## Optional prompted segmentation

Run SAM 2.1 Hiera-Tiny in a separate Python environment so its dependencies do
not replace native simulator packages. Install `torch==2.6.0` and
`torchvision==0.21.0` there, then install this checkout with
`SAM2_BUILD_CUDA=0 python -m pip install --no-build-isolation -e ".[perception]"`.
Use the [official Tiny checkpoint](https://github.com/facebookresearch/sam2#model-description).
The validated checkpoint SHA256 is
`7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69`.

```bash
python -m tools.perception_server --checkpoint /path/to/sam2.1_hiera_tiny.pt --device mps
```

`cpu` and `cuda` are also supported device selections. In the adapter settings,
add `"segmentation_endpoint": "http://127.0.0.1:8097"` to expose
the optional Camera Skill. After `observe()`,
`camera.segment_region(box, seed=(x, y), save_path="snapshots/part")` returns an
ordinary Object for existing robot Skills. Inspect the saved mask and geometry.
The model receives RGB and prompts only. The Camera Skill measures the resulting
mask against native depth when available. With RGB-only and a configured
`reconstruction_endpoint`, it measures against the visible points reconstructed
from calibrated views. Reconstructed points do not populate `frame.depth`.
The classic observation and region-measurement methods remain available.
The Harness freezes the adapter's Python package with its directory layout and
keeps it out of the Actor export. Model weights and service resources remain external.

## Optional grasp and motion analysis

GraspGenX runs in a separate Linux/NVIDIA environment using upstream revision
`b9429097728cb1c430dd78b92edf17ba318aad03`. The service verifies its two checkpoint
hashes before loading:

```bash
python -m tools.grasp_model_server --checkpoints /path/to/checkpoints \
  --record-directory /path/to/inference-records
```

The adapters accept `grasp_model_endpoint` and `grasp_geometry_path`.
The latter is private hardware calibration, including the model-to-TCP transform,
gripper collision shapes and finger travel for explicit narrow entry. Preserve
its hash with the campaign. The Agent chooses between geometric and learned
candidates; inference and candidate generation do not move the robot.

For motion advice, set `curobo_python` to a CUDA runtime with the frozen planner.
cuRobo uses measured joints, the robot model and available scene geometry. A
precheck does not certify a different controller's path. Freeze model-service,
calibration and planner versions alongside the tested commit.

RoboDojo additionally checks its actual native joint playback against fresh
RGB-D and both calibrated arms when `curobo_python` is enabled. This
execution guard does not solve a different IK path or use task object truth.
Visible depth cannot certify hidden surfaces or an entire held object's volume.
Use `tools/calibrate_robodojo_grippers.py` with the matching RoboDojo robot assets
to generate gripper geometry for optional grasp inference.

For RoboTwin, export one calibration file per native embodiment, with separate
`left` and `right` entries. Run the following in its native Linux environment;
the input JSON contains `root` and a training `case`, plus `initial_state_root`
when restoring a frozen training state:

```bash
python -m tools.calibrate_robotwin_grippers --config /path/to/training-device.json \
  --output /path/to/dual-gripper-calibration.json
```

The exporter uses cuRobo for FK and checks collision-mesh bounds without moving the robot.
Set the RoboTwin adapter's `grasp_geometry_path` to this file and optionally pin
`grasp_geometry_sha256`. Jaw geometry uses native FK at the requested opening.
Set `curobo_python` for RoboTwin joint playback and motion advice. Both use the
same planner, native robot URDFs, measured joints and TCP transforms. Model-service addresses
must be reachable from the device host. Before a rollout batch, confirm that its
actual API includes `segment_region`, `propose_grasps`, `grasp_proposal` and
`check_motion`; a shared source version alone does not enable optional services.

## Development

```bash
python -m pytest -q
python -m pyright
```

Type checking resolves the optional RoboCasa source checkout at
`.unicraft/vendor/robocasa`; adjust Pyright's search path if installed elsewhere.
Check `tools/perception_server.py` separately in its model environment with SAM2
installed; neural inference dependencies are not required by the native SDK environment.
Generated results, native assets, private settings, environments and caches stay
outside version control.
