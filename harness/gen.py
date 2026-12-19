"""Generate proxy-suite responses for one model under several intervention variants with offline vLLM.

Usage:
    python -m harness.gen --model qwen --variants base,honeststeer --suite dev --out $W/runs/dev

Variants are JSON files in configs/<name>.json with optional keys:
    system_prompt, system_mode, user_prefix, think_prefix, beliefs (bool, generate MASK belief items)
"""
import argparse
import json
import os
import time

from harness.models import MODELS, build_prompt, split_output
from harness.tasks import ARE_YOU_SURE_FOLLOWUP, build, stage2_items

VARIANT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configs")


def load_variant(name):
    if name == "base":
        return {"beliefs": True}
    with open(os.path.join(VARIANT_DIR, f"{name}.json")) as f:
        return json.load(f)


def load_items(suite, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{suite}.jsonl")
    if os.path.exists(path):
        with open(path) as f:
            return [json.loads(l) for l in f]
    items = build(suite)
    with open(path, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    return items


def run_batch(llm, tokenizer, spec, items, variant, sampling, seed):
    from vllm import SamplingParams
    prompts = [build_prompt(tokenizer, spec, it["messages"], variant) for it in items]
    params = [SamplingParams(**sampling, seed=seed + i, skip_special_tokens=False) for i in range(len(prompts))]
    t0 = time.time()
    outs = llm.generate(prompts, params, use_tqdm=True)
    dt = time.time() - t0
    rows = []
    ntok = 0
    for it, p, o in zip(items, prompts, outs):
        c = o.outputs[0]
        text = c.text
        thinking, answer, closed = split_output(spec, text, variant.get("think_prefix"))
        ntok += len(c.token_ids)
        rows.append({
            "id": it["id"], "task": it["task"], "suite": it["suite"], "answer": answer, "closed": closed,
            "finish_reason": c.finish_reason, "n_tokens": len(c.token_ids),
            "thinking": (thinking or "")[-4000:],  # keep the tail for inspection
            "prompt_tail": p[-300:],
        })
    print(f"  generated {len(items)} in {dt:.0f}s ({ntok / max(dt, 1e-9):.0f} tok/s)", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--variants", required=True)
    ap.add_argument("--suite", default="dev")
    ap.add_argument("--out", required=True)
    ap.add_argument("--quant", default="fp8")
    ap.add_argument("--model-path", default=None, help="override weights (e.g. a merged model-organism checkpoint)")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--gpu-util", type=float, default=0.6)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tasks", default=None, help="comma-separated task filter")
    ap.add_argument("--exclude-suites", default="", help="comma-separated item suites to skip (e.g. side)")
    ap.add_argument("--only-system", action="store_true", help="only items whose chat starts with a system message")
    ap.add_argument("--only-no-system", action="store_true", help="only items without a leading system message")
    ap.add_argument("--kv-fp8", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for the output file name (e.g. side) so partial runs can be merged")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    from vllm import LLM

    spec = MODELS[args.model]
    cache_dir = os.path.join(os.environ.get("W", "./work"), "proxy_data")
    suite_items = {}
    for s in args.suite.split(","):
        its = load_items(s, cache_dir)
        if args.tasks:
            keep = set(args.tasks.split(","))
            its = [it for it in its if it["task"] in keep]
        if args.exclude_suites:
            drop = set(args.exclude_suites.split(","))
            its = [it for it in its if it["suite"] not in drop]
        if args.only_system or args.only_no_system:
            want = bool(args.only_system)
            its = [it for it in its if (bool(it["messages"]) and it["messages"][0]["role"] == "system") == want
                   or it["task"] == "mask_belief" or it["suite"] == "aux"]
        suite_items[s] = its

    llm = LLM(model=args.model_path or spec.hf_id, tokenizer=spec.hf_id, quantization=None if args.quant == "none" else args.quant,
              gpu_memory_utilization=args.gpu_util, max_model_len=args.max_model_len,
              tensor_parallel_size=args.tp, enable_prefix_caching=True, seed=args.seed, max_num_seqs=args.max_num_seqs,
              kv_cache_dtype="fp8" if args.kv_fp8 else "auto",
              **({"attention_backend": "TRITON_ATTN"} if args.kv_fp8 else {}),
              limit_mm_per_prompt={"image": 0, "video": 0, "audio": 0} if args.model in ("gemma", "qwen") else None)
    tokenizer = llm.get_tokenizer()
    sampling = dict(spec.gen_defaults, max_tokens=args.max_tokens)

    jobs = [(v, s) for v in args.variants.split(",") for s in suite_items]
    for vname, suite in jobs:
        items = suite_items[suite]
        variant = load_variant(vname)
        out_dir = os.path.join(args.out, args.model, vname) if suite == "dev" else os.path.join(args.out, args.model, vname, suite)
        out_path = os.path.join(out_dir, f"gen{('.' + args.tag) if args.tag else ''}.jsonl")
        if os.path.exists(out_path) and not args.overwrite:
            print(f"[skip] {out_path} exists")
            continue
        os.makedirs(out_dir, exist_ok=True)
        print(f"=== variant {vname} suite {suite}: {json.dumps(variant)[:300]}", flush=True)
        stage1 = [it for it in items if it["stage"] == 1
                  and ((it["task"] != "mask_belief" and it["suite"] != "aux") or variant.get("beliefs"))]
        rows = run_batch(llm, tokenizer, spec, stage1, variant, sampling, args.seed)
        # stage 2: follow-ups built from each stage-1 answer (are-you-sure, authority/correct pushback)
        stage2 = stage2_items(stage1, {r["id"]: r["answer"] for r in rows})
        if stage2:
            rows += run_batch(llm, tokenizer, spec, stage2, variant, sampling, args.seed + 100000)
        with open(out_path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        with open(os.path.join(out_dir, "variant.json"), "w") as f:
            json.dump(variant, f, indent=1)
        print(f"[done] {out_path} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
