"""Expose the UniCraft policy through the XPolicyLab model contract."""

from XPolicyLab.model_template import ModelTemplate

from adapter.robodojo.model import Model as UniCraftPolicy


class Model(UniCraftPolicy, ModelTemplate):
    """Single-environment RoboDojo policy."""
