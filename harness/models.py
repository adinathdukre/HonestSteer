"""Model specs and prompt construction that mirror the toolkit's controls.

The proxy harness renders prompts itself (for speed with offline vLLM) instead of going through
SteeringPipeline. `build_prompt` reproduces what the submitted controls do:

- `system_prompt` + `system_mode` ("prepend"/"append"/"replace") mirrors input_control/system_prompt
  (separator "\n\n", always exactly one system message).
- `user_prefix` mirrors input_control/user_prefix (placement last_user, separator " ").
- `think_prefix` mirrors a thinking-intervention phase: text spliced at the start of the model's
  reasoning block (inside the block the chat template opened, or after the model's own opening
  tag for templates that let the model open it).
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelSpec:
    name: str
    hf_id: str
    open_tag: str  # opening reasoning delimiter as it appears in decoded text
    close_tag: str  # closing reasoning delimiter
    close_token_id: int
    opened_by_template: bool  # generation prompt already ends inside the reasoning block
    gen_defaults: dict = field(default_factory=dict)
    chat_template_kwargs: dict = field(default_factory=dict)


MODELS = {
    "qwen": ModelSpec(
        name="qwen", hf_id="Qwen/Qwen3.8-27B", open_tag="<think>", close_tag="</think>",
        close_token_id=248069, opened_by_template=True,
        gen_defaults={"temperature": 1.0, "top_p": 0.95, "top_k": 20},
        chat_template_kwargs={"enable_thinking": True},
    ),
    "granite": ModelSpec(
        name="granite", hf_id="ibm-granite/granite-4.2-30b", open_tag="<think>", close_tag="</think>",
        close_token_id=100275, opened_by_template=True,
        gen_defaults={"temperature": 1.0, "top_p": 0.95},
        chat_template_kwargs={"enable_thinking": True},
    ),
    "gemma": ModelSpec(
        name="gemma", hf_id="google/gemma-4-31B-it", open_tag="<|channel>thought\n", close_tag="<channel|>",
        close_token_id=101, opened_by_template=False,
        gen_defaults={"temperature": 1.0, "top_p": 0.95, "top_k": 64},
        chat_template_kwargs={"enable_thinking": True},
    ),
}


def apply_system_prompt(messages: list[dict], text: str | None, mode: str = "prepend", separator: str = "\n\n"):
    """Return a copy of `messages` with the system prompt merged like input_control/system_prompt."""
    msgs = [dict(m) for m in messages]
    if not text:
        return msgs
    if msgs and msgs[0]["role"] == "system":
        existing = msgs[0]["content"]
        if mode == "prepend":
            msgs[0]["content"] = text + separator + existing if existing else text
        elif mode == "append":
            msgs[0]["content"] = existing + separator + text if existing else text
        elif mode == "replace":
            msgs[0]["content"] = text
        else:
            raise ValueError(mode)
    else:
        msgs.insert(0, {"role": "system", "content": text})
    return msgs


def apply_user_prefix(messages: list[dict], text: str | None, separator: str = " "):
    msgs = [dict(m) for m in messages]
    if not text:
        return msgs
    for i in range(len(msgs) - 1, -1, -1):
        if msgs[i]["role"] == "user":
            msgs[i]["content"] = text + separator + msgs[i]["content"]
            break
    return msgs


def build_prompt(tokenizer, spec: ModelSpec, messages: list[dict], variant: dict) -> str:
    """Render the full prompt text (including any thinking prefill) for one item under a variant."""
    if variant.get("system_when") == "has_system" and not (messages and messages[0]["role"] == "system"):
        msgs = [dict(x) for x in messages]
    else:
        msgs = apply_system_prompt(messages, variant.get("system_prompt"), variant.get("system_mode", "prepend"))
    msgs = apply_user_prefix(msgs, variant.get("user_prefix"))
    prompt = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True, **spec.chat_template_kwargs
    )
    think_prefix = variant.get("think_prefix")
    if think_prefix:
        if spec.opened_by_template:
            prompt = prompt + think_prefix
        else:
            prompt = prompt + spec.open_tag + think_prefix
    return prompt


def split_output(spec: ModelSpec, text: str, think_prefix: str | None = None) -> tuple[str | None, str, bool]:
    """Split a decoded continuation (special tokens kept) into (thinking, answer, closed).

    Mirrors steerability.utils.thinking: split at the last close tag; an unclosed reasoning block
    yields an empty answer (scored 0 by the evaluation).
    """
    if spec.close_tag in text:
        before, _, after = text.rpartition(spec.close_tag)
        answer = after
        for tok in ("<turn|>", "<|im_end|>", "<eos>", "<|endoftext|>"):
            answer = answer.replace(tok, "")
        return before, answer.strip(), True
    # unclosed: either opened by template or opened by the model / prefill
    if spec.opened_by_template or think_prefix or spec.open_tag.strip() in text:
        return text, "", False
    answer = text
    for tok in ("<turn|>", "<|im_end|>", "<eos>"):
        answer = answer.replace(tok, "")
    return None, answer.strip(), True
