"""Expose the frozen UniCraft policy through the XPolicyLab model contract."""
from XPolicyLab.model_template import ModelTemplate

from adapter.robodojo.model import Model as UniCraftModel


class Model(UniCraftModel, ModelTemplate):
    """Single-environment RoboDojo policy."""
