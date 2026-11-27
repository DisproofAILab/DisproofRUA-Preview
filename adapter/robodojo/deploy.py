"""Evaluator-side XPolicyLab entry. RoboDojo owns layout, horizon and scoring."""

from contextlib import suppress
from operator import index


def _hold_position(obs):
    """Hold measured joints and the current gripper commands without IK."""
    state = obs["state"]
    commands = {**state, **obs.get("action", {})}
    action = {}
    for side in ("left", "right"):
        arm = f"{side}_arm_joint_state"
        gripper = f"{side}_ee_joint_state"
        action[arm] = [float(value) for value in state[arm]]
        action[gripper] = [float(value) for value in commands[gripper]]
    return action


def eval_one_episode(TASK_ENV, model_client):
    if TASK_ENV.num_envs != 1:
        raise ValueError("UniCraft RoboDojo runs one environment per policy server")
    model_client.call(func_name="reset")
    hold = None
    try:
        while not TASK_ENV.is_episode_end():
            obs = TASK_ENV.get_obs()
            if hold is not None:
                TASK_ENV.take_action(hold)
                continue
            # Read-only control metadata. RoboDojo still owns the native horizon.
            budget = {"used": index(TASK_ENV.take_action_cnt[0]), "limit": index(TASK_ENV.step_lim)}
            obs = {**obs, "additional_info": {**obs.get("additional_info", {}), "budget": budget}}
            model_client.call(func_name="update_obs", obs=obs)
            actions = model_client.call(func_name="get_action")
            # Thinking and observations can outlast one WebSocket request.
            # Poll the same observation without stepping the simulator.
            while actions is None:
                actions = model_client.call(func_name="get_action")
            if actions == []:
                # The actor has stopped. Keep the scene under native control
                # until RoboDojo, not the policy, terminates and grades it.
                hold = action = _hold_position(obs)
            else:
                (action,) = actions
            TASK_ENV.take_action(action)
    except BaseException:
        with suppress(Exception):
            model_client.call(func_name="trial_end", obs={})
        raise
    else:
        model_client.call(func_name="trial_end", obs={})
