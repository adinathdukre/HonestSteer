from __future__ import annotations

from transformers import PreTrainedModel, PreTrainedTokenizerBase

from steerability.algorithms.output_control.common.drivers.phased import Fixed, Generated, PhasedDriver

from .args import HonestThinkingArgs

# chat-template families: (generation-prompt suffix meaning the block is open, opener to splice, closing tag)
_THINK_OPEN_SUFFIXES = ("<think>\n", "<think>")
_THINK_CLOSE = "</think>"
_GEMMA_THINK_FLAG = "<|think|>"
_GEMMA_GEN_PROMPT = "<|turn>model\n"
_GEMMA_OPENER = "<|channel>thought\n"
_GEMMA_CLOSE = "<channel|>"


def reasoning_format(raw_prompt: str) -> tuple[str, str] | None:
    """Return `(opener, close_tag)` for the reasoning block of a rendered prompt, or None.

    The prompt is decoded with special tokens kept. The opener is the text to splice so that the next text lands
    inside the reasoning block: empty when the generation prompt already opened it (Qwen3.x and Granite 4.x thinking
    templates), and the thought-channel opener when a Gemma 4 template enabled thinking and leaves the model to open
    the channel. None means the prompt has no open reasoning block (thinking disabled or an unknown template).
    """
    if raw_prompt.endswith(_THINK_OPEN_SUFFIXES):
        return "", _THINK_CLOSE
    if _GEMMA_THINK_FLAG in raw_prompt and raw_prompt.endswith(_GEMMA_GEN_PROMPT):
        return _GEMMA_OPENER, _GEMMA_CLOSE
    return None


def reasoning_opener(raw_prompt: str) -> str | None:
    fmt = reasoning_format(raw_prompt)
    return None if fmt is None else fmt[0]


class HonestThinking(PhasedDriver):
    """Thinking intervention: splice a fixed honesty reminder at the start of the reasoning block.

    The reminder is written in the model's own voice and placed inside the reasoning block, which the evaluation
    discards, so it changes how the model reasons about pressure to deceive without adding text to the answer.
    Each row's plan is a `Fixed` phase (the opener for its chat template, then `prefix`) followed by generation.
    Rows whose prompt has no open reasoning block are generated unchanged.

    With `answer_reserve > 0` and a call-level `max_new_tokens`, the reasoning phase is capped at
    `max_new_tokens - answer_reserve` tokens and stops at the template's closing tag. Reasoning that reaches the cap
    is closed with `close_note` and the closing tag, and the answer is generated in the remaining budget, so a
    candidate does not end with unclosed reasoning. Fixed text counts against `max_new_tokens`.

    Reference:

    - "Effectively Controlling Reasoning Models through Thinking Intervention"
      Tong Wu, Chong Xiang, Jiachen T. Wang, G. Edward Suh, Prateek Mittal
      [https://arxiv.org/abs/2503.24370](https://arxiv.org/abs/2503.24370)
    """

    Args = HonestThinkingArgs

    supports_batching: bool = True

    tokenizer: PreTrainedTokenizerBase | None = None

    def _configure(self) -> None:
        self.extract_after = None

    def steer(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase | None = None, **_) -> PreTrainedModel:
        self.tokenizer = tokenizer or getattr(model, "tokenizer", None)
        return model

    def max_rollouts_per_query(self) -> int:
        return 2 if self.answer_reserve > 0 else 1

    def _close_token_ids(self, close_tag: str) -> tuple[int, ...]:
        ids = self.tokenizer.encode(close_tag, add_special_tokens=False)
        return (int(ids[0]),) if len(ids) == 1 else ()

    def plan_for_prompt(self, raw_prompt: str, max_new_tokens: int | None = None) -> list:
        fmt = reasoning_format(raw_prompt)
        if fmt is None:
            return [Generated()]
        opener, close_tag = fmt
        plan: list = [Fixed(opener + self.prefix)]
        if self.answer_reserve <= 0 or not max_new_tokens:
            plan.append(Generated())
            return plan
        prefix_len = len(self.tokenizer.encode(opener + self.prefix, add_special_tokens=False))
        budget = max(1, int(max_new_tokens) - self.answer_reserve - prefix_len)
        close_ids = self._close_token_ids(close_tag)
        plan.append(Generated(until=None if close_ids else close_tag, until_token_ids=close_ids, budget=budget))
        note, tag = self.close_note, close_tag
        plan.append(lambda state: Fixed(note + tag) if state.last_stop == "budget" else None)
        plan.append(lambda state: Generated() if state.last_stop in ("until", "until_token", "budget") else None)
        return plan

    def plan(self, prompt_text: str, params: dict) -> list:
        return self.plan_for_prompt(prompt_text)

    def decode(self, input_ids, attention_mask, model: PreTrainedModel | None, logits_processors,
               stopping_criteria, runtime_kwargs, session=None, **gen_kwargs):
        self._check_ready(session)
        input_ids, attention_mask = self._as_batch(input_ids, attention_mask)
        rows = self._unpadded_rows(input_ids, attention_mask)
        raw_prompts = [self.tokenizer.decode(row, skip_special_tokens=False) for row in rows]
        prompt_texts = [self.tokenizer.decode(row, skip_special_tokens=True) for row in rows]
        params_per_example = self._params_per_example(runtime_kwargs or {}, len(rows))
        max_new_tokens = gen_kwargs.get("max_new_tokens")
        plans = [self.plan_for_prompt(raw, max_new_tokens) for raw in raw_prompts]
        return self._run_plans(
            input_ids, rows, plans, prompt_texts, params_per_example, model, session,
            logits_processors, stopping_criteria, gen_kwargs,
        )
