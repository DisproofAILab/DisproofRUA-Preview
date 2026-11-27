"""XPolicyLab transport fixture. Never loaded for native RoboDojo rollouts."""
from adapter.robodojo.deploy import _hold_position
from adapter.robodojo.official import public_snapshot


class DebugModel:
    """Check RGB decoding, public observations and ARX-X5 joint actions without inference."""

    def __init__(self, model_cfg):
        if (model_cfg["env_cfg_type"] != "arx_x5" or model_cfg["action_type"] != "joint"
                or model_cfg.get("eval_batch", False)):
            raise ValueError("UniCraft transport debug requires arx_x5 joint, one environment")
        self.reset()

    def reset(self):
        self.action = None

    def update_obs(self, obs):
        # The stock debug fixture uses placeholder poses, dummy depth and a
        # legacy extrinsics spelling. Only normalize this synthetic input.
        vision = {
            name: {"color": frame["color"], "intrinsic_matrix": frame["intrinsic_matrix"],
                   "extrinsic_matrix": frame.get("extrinsic_matrix", frame.get("extrinsics_matrix"))}
            for name, frame in obs["vision"].items()
        }
        state = dict(obs["state"])
        for side in ("left", "right"):
            key = f"{side}_ee_pose"
            state[key] = [*state[key][:3], 1., 0., 0., 0.]
        public_snapshot({**obs, "vision": vision, "state": state})
        self.action = _hold_position(obs)

    def get_action(self):
        if self.action is None:
            raise ValueError("Debug step is missing its observation")
        action = self.action
        self.action = None
        return [action]

    def on_trial_end(self, result=None):
        self.reset()


def eval_debug_episode(env, model_client):
    model_client.call(func_name="reset")
    while not env.is_episode_end():
        model_client.call(func_name="update_obs", obs=env.get_obs())
        (action,) = model_client.call(func_name="get_action")
        env.take_action(action)
    model_client.call(func_name="trial_end", obs={})
