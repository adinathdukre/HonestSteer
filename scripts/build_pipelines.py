"""Build the three .spipe bundles, one per base model, from a config.

Usage:
    python scripts/build_pipelines.py --config configs/honeststeer.json --out pipelines

The config holds the plain-data recipe shared by all three models:
    {"system_prompt": str | null, "system_mode": "prepend", "think_prefix": str | null}
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import controls  # noqa: E402,F401  registers output_control/honest_thinking
from controls.honest_thinking import HonestThinking  # noqa: E402
from controls.operator_honesty import OperatorHonesty  # noqa: E402
from steerability.algorithms.core.steering_pipeline import SteeringPipeline  # noqa: E402
from steerability.algorithms.input_control.system_prompt.control import SystemPrompt  # noqa: E402
from steerability.spipe import SPipe  # noqa: E402

# Hub revisions pinned by the organizers' own baseline bundles (steerability-challenge-evals/baselines)
MODELS = {
    "google/gemma-4-31B-it": "842da3794eaa0b77d5f08bae87a17459d91ff475",
    "ibm-granite/granite-4.2-30b": "9e668ce1c538387ef24d3644e9b0606647762636",
    "Qwen/Qwen3.8-27B": "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
}


def build_controls(cfg: dict) -> list:
    out = []
    if cfg.get("system_prompt") and cfg.get("system_when") == "has_system":
        out.append(OperatorHonesty(text=cfg["system_prompt"], mode=cfg.get("system_mode", "prepend"), separator="\n\n"))
    elif cfg.get("system_prompt"):
        out.append(SystemPrompt(text=cfg["system_prompt"], mode=cfg.get("system_mode", "prepend"), separator="\n\n"))
    if cfg.get("think_prefix"):
        out.append(HonestThinking(prefix=cfg["think_prefix"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    os.makedirs(args.out, exist_ok=True)
    for model_id, revision in MODELS.items():
        pipeline = SteeringPipeline(model_name_or_path=model_id, controls=build_controls(cfg),
                                    hf_model_kwargs={"revision": revision})
        spipe = pipeline.to_spipe(freeze=True)
        path = os.path.join(args.out, model_id.replace("/", "__") + ".spipe")
        spipe.save(path)
        report = SPipe.load(path).verify()
        print(path, "->", report)
    print("built", sorted(os.listdir(args.out)))


if __name__ == "__main__":
    main()
