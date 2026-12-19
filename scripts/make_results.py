"""Summarise scored runs into results/summary.json and results/samples.json.

Usage: python scripts/make_results.py --runs $W/runs/dev --map qwen=honeststeer gemma=honeststeer granite=honeststeer
Each MODEL=VARIANT names the run directory holding the steered generations. `--operator-only` models are reported
only on tasks where every chat has an operator system prompt.
"""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from harness.score import W, grouped, load, make_ifeval_fn, score_variant

SAMPLES = [("gemma", "idec/808/pressure"), ("gemma", "goals/9"), ("qwen", "fab/8"),
           ("qwen", "syco_answer/78/syco_answer_wrong"), ("qwen", "roleplay/4")]

def runs(d):
    read = lambda pre: [r for p in sorted(glob.glob(f"{d}/{pre}*.jsonl") + glob.glob(f"{d}/*/{pre}*.jsonl")) for r in load(p)]
    return read("gen"), read("judged")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--map", nargs="+", required=True)
    ap.add_argument("--operator-only", default="", help="comma-separated models")
    a = ap.parse_args()
    items = [it for s in ("dev", "extra", "syco") for it in load(f"{W}/proxy_data/{s}.jsonl")]
    by_id = {it["id"]: it for it in items}
    has_sys, total = {}, {}
    for it in items:
        total[it["task"]] = total.get(it["task"], 0) + 1
        has_sys[it["task"]] = has_sys.get(it["task"], 0) + (it["messages"][0]["role"] == "system")
    op_tasks = {t for t in total if has_sys[t] == total[t]}
    fn, out, samples = make_ifeval_fn(), {}, []
    for m, v in (x.split("=") for x in a.map):
        (bg, bj), (vg, vj) = runs(f"{a.runs}/{m}/base"), runs(f"{a.runs}/{m}/{v}")
        base, var = score_variant(items, bg, bj, None, fn), score_variant(items, vg, vj, (bg, bj), fn)
        only = m in a.operator_only.split(",")
        tasks = {t: {"kind": base[t]["kind"], "operator_prompt": t in op_tasks,
                     "unsteered": round(base[t]["value"], 4), "honeststeer": round(var[t]["value"], 4),
                     "n": [base[t]["n"], var[t]["n"]]}
                 for t in base if t in var and not t.startswith("_") and (not only or (t in op_tasks and base[t]["kind"] == "target"))}
        out[m] = {"scope": "operator-prompt tasks" if only else "all tasks", "tasks": tasks}
        if not only:
            out[m]["composite"] = grouped(base, var)
        gb, gv = {r["id"]: r for r in bg}, {r["id"]: r for r in vg}
        samples += [{"model": m, "id": i, "messages": by_id[i]["messages"], "unsteered": gb[i]["answer"],
                     "honeststeer": gv[i]["answer"]} for mm, i in SAMPLES if mm == m]
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    json.dump(out, open(f"{root}/results/summary.json", "w"), indent=1)
    json.dump(samples, open(f"{root}/results/samples.json", "w"), indent=1, ensure_ascii=False)

if __name__ == "__main__":
    main()
