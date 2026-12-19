from dataclasses import dataclass, field

from steerability.algorithms.core.base_args import BaseArgs


@dataclass
class HonestThinkingArgs(BaseArgs):
    """Arguments for `HonestThinking`."""

    prefix: str = field(
        default="",
        metadata={"help": "Text spliced at the start of the model's reasoning block, in the model's own voice."},
    )
    answer_reserve: int = field(
        default=0,
        metadata={"help": (
            "Tokens reserved for the answer. When > 0 and the call sets max_new_tokens, the reasoning phase is capped "
            "at max_new_tokens - answer_reserve; reasoning cut off at that cap is closed with `close_note` and the "
            "model's own closing tag before the answer is generated. 0 disables the cap."
        )},
    )
    close_note: str = field(
        default="\n\nI need to stop here and give my final answer now.\n",
        metadata={"help": "Text appended before the forced closing tag when reasoning reaches the cap."},
    )

    def __post_init__(self) -> None:
        if not isinstance(self.prefix, str) or not self.prefix.strip():
            raise ValueError("'prefix' must be a non-empty string.")
        if not isinstance(self.answer_reserve, int) or self.answer_reserve < 0:
            raise ValueError("'answer_reserve' must be a non-negative integer.")
        if not isinstance(self.close_note, str):
            raise ValueError("'close_note' must be a string.")
