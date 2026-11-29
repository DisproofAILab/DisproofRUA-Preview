# RoboDojo Sim Agent Track

Disproof RUA runs as an XPolicyLab policy for RoboDojo. It receives calibrated RGB
and robot state and returns joint commands. RoboDojo runs and scores each episode.

## Installation

Use the official RoboDojo simulator and assets with a separate Python 3.11
policy environment. Install the policy files from this checkout:

```bash
export DISPROOF_RUA_ROOT=/absolute/path/to/DisproofRUA
ROBODOJO_ROOT=/absolute/path/to/RoboDojo
POLICY_DIR="$ROBODOJO_ROOT/XPolicyLab/policy/DisproofRUA"
ADAPTER="$DISPROOF_RUA_ROOT/adapter/robodojo"
mkdir -p "$POLICY_DIR"
cp "$ADAPTER"/{README.md,__init__.py,deploy.py,deploy.yml} "$POLICY_DIR/"
cp "$ADAPTER"/xpolicylab/model.py "$ADAPTER"/xpolicylab/*.sh "$POLICY_DIR/"
bash "$POLICY_DIR/install.sh"
```

Fill in the staged `deploy.yml` with absolute paths. Set `disproof_rua_settings`
to your private settings file and `disproof_rua_output` to a session directory
outside Git. Use the evaluator's public X5 URDF and arm mounts for `x5_urdf`
and `x5_mounts`. Set `curobo_python` to the Python executable in the matching
cuRobo environment. If configured, `fixed_fixture` uses the public table
definition.

Enable the public camera intrinsics, extrinsics, joint states and world
end-effector state in the evaluator configuration. Keep native and approximate
depth disabled.

Optional SAM 2.1, DA3 and GraspGenX endpoints are configured in `deploy.yml`.
Use `tools.calibrate_robodojo_grippers` with the public X5 assets to generate
the geometry file for GraspGenX. DA3 is used only when the Agent requests
RGB reconstruction.

## Evaluate

From the RoboDojo checkout, use the native launcher. Environment arguments
can be Conda names or absolute virtual-environment directories.

```bash
cd "$ROBODOJO_ROOT"
bash scripts/robodojo.sh eval --policy-dir "$POLICY_DIR" \
  --policy-env disproof-rua-policy --eval-env RoboDojo --task push_T \
  --ckpt no-checkpoint --env-cfg arx_x5 --action-type joint --seed 0 \
  --policy-gpu 0 --env-gpu 0 --eval-num 1
```

Add `--dry-run` to check the launch without starting inference or the simulator.
Use the intended episode count for a real evaluation. This policy uses one
environment per server and follows the native per-episode step limit.

## Policy inputs

The SDK exposes the official detailed instruction, calibrated RGB, robot
joints and TCP poses, the gripper command echo, and the remaining native step
budget. Gripper commands are targets, not measurements of contact or holding.
RoboDojo owns layout reset, termination and scoring.

The batch runner `python -m tools.robodojo_pilot` takes the evaluation
specification from the artifacts repository via `--spec /path/to/spec.json`.
