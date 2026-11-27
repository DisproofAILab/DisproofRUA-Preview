# RoboDojo reproducibility pilot

This is a local evaluation, not a leaderboard result. Both replicates use the
same seed, task list, source commit, model, tool stack, and native evaluator.
Each replicate runs 340 episodes on one GPU. The 22 non-Generalization tasks
run 10 episodes each. The 12 Generalization tasks run 5 standard and 5
`_random` episodes each. Across both replicates this is 680 episodes, not 680
distinct layouts.

## Prepare both machines

Use the same UniCraftV2 release commit and the RoboDojo/XPolicyLab revisions in
[spec.json](spec.json). Install the official RoboDojo simulator and assets,
an XPolicyLab policy environment, and a separate UniCraft Agent Python.
The staged policy exposes the same deployment files as an XPolicyLab policy
package. It delegates simulation, resets, control-step accounting, and scoring
to the official RoboDojo CLI.
Install both packages into the policy environment before staging, for example
`conda run -n unicraft-policy python -m pip install -e "$PWD" -e "/absolute/RoboDojo/XPolicyLab"`.

In the public evaluator configuration `env_cfg/arx_x5.yml`, enable
`observation.vision.intrinsic_matrix` and `extrinsic_matrix`. Keep both depth
flags false and all other official settings unchanged. Keep the original
layout directory intact.

Prepare a local filled copy of [deploy.yml](../../../adapter/robodojo/deploy.yml)
with absolute paths. Use the pinned evaluator's X5 URDF, dual X5 mounts, and
table. Generate the gripper geometry from the same public robot assets. Start
the cuRobo runtime and the SAM2.1, DA3 and GraspGenX services as described in
[the adapter notes](../../../adapter/robodojo/README.md). The GraspGenX server
must be started from this release so its health response includes the loaded
weight checksums. Keep DA3 on demand, not on the action path.

The private UniCraft settings must select `gpt-6.2-astra`, `high`,
`max_output_tokens: null`, and a prepared non-root `agent_user`. Do not copy
credentials across machines or commit private settings. The policy host needs
the Linux privileges required by the existing Agent isolation path. Use the
same application versions and inference settings on both machines. Record the
agreed immutable versions or checksums in one shared, non-secret stack JSON
with string keys `codex`, `curobo`, `sam2`, `da3`, `graspgenx`, and
`sim_assets` (include Isaac Sim/Isaac Lab versions with the simulator asset
release). Do not guess or use moving labels such as `latest`. Model weights
and simulators are installed separately. The pilot checks actual Codex and
layout file hashes, public control geometry, service weight checksums and
DA3 resolution, and the package sets for policy and simulator in addition
to the version declarations. For simulation, provide either Conda environments
or absolute Python virtual-environment directories with pip installed.

Run these commands from the UniCraftV2 checkout. Use `replicate-01` or
`replicate-02` to reproduce the corresponding evaluation replicate. Keep the
local working directory outside both repositories and unreadable by the
evaluated Agent.

```bash
REPLICATE=replicate-01
RD=/absolute/RoboDojo
WORK=/absolute/private/pilot-680-replicate-01
RELEASE=<shared-full-UniCraftV2-commit>
PILOT=(python -m tools.robodojo_pilot --robodojo "$RD" --work "$WORK" --replicate "$REPLICATE")

"${PILOT[@]}" stage --deploy /absolute/private/deploy.yml \
  --stack /absolute/pilot-stack.json --release "$RELEASE" \
  --policy-env unicraft-policy --sim-env RoboDojo
```

**Compare the full profile hash printed by stage on both machines before any
paid inference.** A mismatch is a configuration problem, not a reason to
override the check. Profiles omit credential values and host-specific paths.

```bash
PROFILE=<agreed-stage-profile-hash>
"${PILOT[@]}" run --profile "$PROFILE" --policy-env unicraft-policy \
  --sim-env RoboDojo --gpu 0 --task push_T --dry-run
"${PILOT[@]}" run --profile "$PROFILE" --policy-env unicraft-policy \
  --sim-env RoboDojo --gpu 0
"${PILOT[@]}" status
"${PILOT[@]}" export
```

The real run starts the standard evaluation once per task variant. Omit
`--task` for all 46 variants or repeat it for an explicit subset. Running a
subset does not lower the 340-episode requirement. Completed variants are
skipped. An incomplete variant is resumed with its original run ID and full
target count, never with a new run sized to the remaining episodes. Keep
`WORK` and the original RoboDojo `eval_result` (including any resume manifest)
backed up before stopping or replacing a host. A policy service error exits
the local launch rather than allowing the evaluator to silently skip additional
layouts. Task failures with official scores remain valid results. The pilot
validates the result and audit records for each task variant before advancing.

## Evaluation records

Only after all 340 valid outcomes and their receipts have been verified,
`export` produces one replica's public directory. Each task has its original
RoboDojo `_result.json` and one subdirectory per layout with the audited
episode metadata, accepted joint and gripper commands, and selected structured
events. Observed poses and joints in those records come from the official RGB
policy observation, not from scene or checker state. These records let readers
review the commands, not recreate a video or prove deterministic model output.

The public export excludes screenshots, videos, raw traces, credentials, and
simulator layouts. When both replicate directories are present,
`python -m tools.robodojo_pilot verify-pair` checks the profile, rollout counts,
layout IDs, and distinct session IDs.
