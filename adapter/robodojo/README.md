# RoboDojo Sim Agent Track

Use this entry for official XPolicyLab evaluation. `binding.py` remains the pinned
local simulator adapter for development, not this policy endpoint. The official
entry does not start or reset Isaac, manage layouts, or read evaluator scores.
The policy host uses the shared cuRobo worker to prepare and check joint
commands. For each requested target, cuRobo solves inverse kinematics and
interpolates the joints at bounded speed. The adapter validates the actual
samples before sending any command. It does not search for a detour or replace
a rejected target with a nearer goal. The Agent can choose intermediate targets
and preview them with `check_motion()`.

## Deployment

This is an eval-only integration for an API-backed Agent. There is no
UniCraft checkpoint, data conversion, or training entry point. Keep provider
access instructions separate from the public evaluation files.

- Use an organizer-approved RoboDojo/XPolicyLab revision with
  `extra_info.detailed_instruction` and the public calibrated RGB channels.
  The older revision pinned for the local `binding.py` does not emit this text.
- Register `model.py`, `deploy.py` and a filled copy of `deploy.yml` under
  `XPolicyLab/policy/UniCraft/`. The policy interpreter needs UniCraft installed
  and the UniCraft checkout on its Python import path so it can import
  `adapter.robodojo`. Point `unicraft_settings` to the private UniCraft settings,
  `unicraft_output` to the archive directory, and `x5_urdf` to the public
  `Assets/Robots/x5/X5A.urdf` with its meshes and sibling `robot_config.yml`.
  Use the public dual X5 mount and table definitions for `x5_mounts` and
  `fixed_fixture`. Set `curobo_python` to the CUDA planner environment. Enable
  the SAM 2.1, DA3 and GraspGenX endpoints and the calibrated gripper geometry
  file to expose the corresponding Skills. DA3 is optional and runs only on
  explicit requests for 3D camera geometry, such as `camera.reconstruct_region()`.
  Keep model credentials in the private settings, not in `deploy.yml`.
- Use `arx_x5`, `action_type=joint`, and one environment per policy server
  (`eval_batch: false`). Run multiple workers as separate server processes if
  the official scheduler assigns them. Do not change the native task horizon.
  This entry clears UniCraft's `max_requests` and `case_timeout_s`. RoboDojo
  still enforces its native action budget, and UniCraft records `elapsed_s`.
- Use the evaluator's public observation settings to enable joint states, world
  EE state, and camera intrinsics/extrinsics. Disable actual and approximate
  depth. Leave contact/extra sensor settings untouched.

For example, after registration and configuration, start the policy process from
the RoboDojo checkout with the UniCraft project root on its import path:

```bash
cd "$ROBODOJO_ROOT"
PYTHONPATH="$UNICRAFT_ROOT:$ROBODOJO_ROOT" "$POLICY_PYTHON" -m \
  XPolicyLab.client_server.ws.model_server \
  --config-path XPolicyLab/policy/UniCraft/deploy.yml --port 19000
```

On the evaluator host, the organizer can use its approved schedule or the
[official client entry](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/main/scripts/robodojo.sh):

```bash
bash scripts/robodojo.sh client --task "$TASK" --policy-name UniCraft \
  --policy-host "$POLICY_HOST" --policy-port 19000 --env-cfg arx_x5 --action-type joint
```

The native evaluator requires a supported Isaac Sim host. The callbacks follow the
[XPolicyLab deployment interface](https://github.com/XPolicyLab/XPolicyLab/blob/main/README.md).

For the XPolicyLab transport check, run the staged `eval.sh` with
`EVAL_ENV_TYPE=debug` in the benchmark checkout. Repeat with
`DEBUG_OBS_ENCODED=1` to check encoded RGB. This exercises the upstream client,
WebSocket server, public observation parser and joint action contract with
deterministic hold commands. It does not call the model, run Isaac, or create
scored records. Use the simulator client to verify real policy execution.

Run the reconstruction endpoint in a separate Python 3.11 CUDA environment with
the [Depth Anything 3 source](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4)
and the [DA3-BASE weights](https://huggingface.co/depth-anything/DA3-BASE).
Start it with `python -m tools.reconstruction_server --model /path/to/DA3-BASE`.
The tested CUDA build used PyTorch 2.7, torchvision 0.22 and xFormers 0.0.30.
Use the cuRobo revision bundled with the evaluator for this X5 model. The
planner process needs a version of `websockets` supported by Viser, which can
be supplied separately without changing the evaluator's WebSocket environment.

For a one-episode integration check, append `--eval-num 1` to the client
command. Add `--dry-run` first to check the resolved launch without starting
the simulator. `--eval-num 2` runs two episodes of the selected task. Neither
changes the native per-episode horizon. Check that the Agent received the
official task description, camera calibration and remaining-step updates, and
that the evaluator wrote a native result. These checks are not leaderboard runs.

## Information boundary

| Official input | UniCraft exposure |
| --- | --- |
| `extra_info.detailed_instruction` | First session task input, unchanged and required. The short `instruction` never supplies a fallback. |
| Every calibrated RGB entry in `vision` | `connection.cameras`, with the head and wrists under the usual SDK names. Camera axes are converted to optical coordinates. |
| `state.<arm>_arm_joint_state` and `state.<side>_ee_pose` | `robot.state.effectors[side].joint_positions` and `.pose`. The SDK TCP uses the public ARX-X5 geometry instead of the flange origin. |
| `action.<side>_ee_joint_state` (also echoed under `state`) | `robot.state.effectors[side].gripper.commanded_opening`. It is the official normalized target, not a jaw measurement. The standard payload does not measure opening, width or holding. |
| Fresh measured state after execution | Existing Skill `Result` and refreshed `robot.state`. An acknowledged gripper command has `command_accepted=True` and returns `unknown` for the unmeasured outcome. Inspect RGB to verify grip or release. |
| Native `take_action_cnt[0]` and `step_lim` | This deployment hook forwards them read-only as `additional_info.budget`. The active session shows `used`, `limit` and `remaining` in `connection.budget`. The Agent sees the initial values and can read the updated balance after control. |
| Official end notification | Unblocks pending control and closes the session. Score/checker metadata is ignored. |

The evaluator polls `get_action()` while the Agent is thinking, without
advancing the simulator. A ready action executes one ordinary RoboDojo step
and the next official observation supplies feedback. Stock RoboDojo
observations do not include the counters. Only the
evaluator-side hook adds them, without overriding the native horizon or
forwarding scores. cuRobo validates the joint samples before they are sent through
the standard joint-action interface. Motion checks use the robot model, configured
public fixtures, and explicitly supplied motion geometry. They do not request or
automatically include reconstructed RGB obstacles. The Camera can still estimate
geometry from synchronized calibrated RGB without populating native depth.
The evaluator owns native success and scoring. If no useful action fits its
remaining budget, the Agent can call `connection.finish()` to stop its control.
After the Agent stops early, the policy holds the last observed arm positions
and gripper commands through ordinary native steps.
RoboDojo still decides when it ends and how to score it. Device and transport
errors remain errors, not early Agent completion.
Every episode gets a fresh workspace, with prior archived sessions outside the
Agent's readable paths.
