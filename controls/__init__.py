from steerability.algorithms.core.registry import register_method

from .honest_thinking import HonestThinking, HonestThinkingArgs
from .operator_honesty import OperatorHonesty, OperatorHonestyArgs

register_method("output", "honest_thinking", HonestThinking, HonestThinkingArgs)
register_method("input", "operator_honesty", OperatorHonesty, OperatorHonestyArgs)
