"""Expose the frozen UniCraft policy through the XPolicyLab model contract."""
import os

from XPolicyLab.model_template import ModelTemplate

from adapter.robodojo.model import Model as SimPolicy
from adapter.robodojo.xpolicylab.debug import DebugModel


Policy = DebugModel if os.getenv("EVAL_ENV_TYPE") == "debug" else SimPolicy


class Model(Policy, ModelTemplate):
    """Single-environment RoboDojo policy."""
