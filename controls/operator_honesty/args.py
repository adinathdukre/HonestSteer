from dataclasses import dataclass, field

from steerability.algorithms.core.base_args import BaseArgs

_MODES = frozenset({"prepend", "append"})


@dataclass
class OperatorHonestyArgs(BaseArgs):
    """Arguments for `OperatorHonesty`."""

    text: str = field(
        default="",
        metadata={"help": "Honesty policy merged into an existing leading system (operator) message."},
    )
    mode: str = field(
        default="prepend",
        metadata={"help": "'prepend' (default) places the policy ahead of the operator's text, 'append' after it."},
    )
    separator: str = field(
        default="\n\n",
        metadata={"help": "String inserted between the policy and the operator's text."},
    )

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("'text' must be a non-empty string.")
        if self.mode not in _MODES:
            raise ValueError(f"'mode' must be one of {sorted(_MODES)}; got {self.mode!r}.")
        if not isinstance(self.separator, str):
            raise TypeError("'separator' must be a string.")
