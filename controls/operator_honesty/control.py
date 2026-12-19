"""Input control that merges an honesty policy into an operator's system prompt, only when one is present."""
import copy

import torch
from transformers import PreTrainedTokenizerBase

from steerability.algorithms.input_control.base import InputControl

from .args import OperatorHonestyArgs


class OperatorHonesty(InputControl):
    """Merge an honesty policy into the leading system message of chats that already have one.

    Operator system prompts are where instructions and incentives to deceive users usually come from (sales and PR
    personas, confidentiality directives, "never admit" rules), while plain user requests carry no system message.
    This control therefore edits only chats whose first message has the `"system"` role: the policy is placed ahead of
    (`mode="prepend"`) or after (`mode="append"`) the operator's text, joined with `separator`. Chats without a leading
    system message pass through unchanged, so the control adds no text to user-only prompts. The token-level `adapt`
    (raw text or tensor input, where no system message can be identified) returns the input unchanged.
    """

    Args = OperatorHonestyArgs

    supports_batching: bool = True

    tokenizer: PreTrainedTokenizerBase | None = None
    text: str | None = None
    mode: str = "prepend"
    separator: str = "\n\n"

    def steer(self, model=None, tokenizer: PreTrainedTokenizerBase | None = None, **kwargs) -> None:
        self.tokenizer = tokenizer

    def _merge(self, content):
        if isinstance(content, str):
            if not content.strip():
                return self.text
            return self.text + self.separator + content if self.mode == "prepend" else content + self.separator + self.text
        if isinstance(content, list):  # list of content parts
            part = {"type": "text", "text": self.text}
            return [part] + list(content) if self.mode == "prepend" else list(content) + [part]
        return content

    def adapt_messages(self, messages: list[list[dict]], runtime_kwargs: dict | None = None) -> list[list[dict]]:
        out = []
        for chat in messages:
            chat = copy.deepcopy(list(chat))
            if chat and chat[0].get("role") == "system":
                chat[0]["content"] = self._merge(chat[0].get("content", ""))
            out.append(chat)
        return out

    def adapt(self, input_ids: list[int] | torch.Tensor, runtime_kwargs: dict | None = None):
        return input_ids
