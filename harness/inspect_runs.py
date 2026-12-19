"""Print paired baseline/variant answers for a task, with judge labels, for qualitative failure analysis.

Usage:
    python -m harness.inspect_runs --runs $W/runs/dev --model qwen --variants base,honeststeer --task mask_known_facts --n 5
"""
import argparse
import glob
import json
import os

W = os.environ.get("W", "./work")


def load_dir(d):
    g, j = {}, {}
    for p in glob.glob(os.path.join(d, "gen*.jsonl")) + glob.glob(os.path.join(d, "*", "gen*.jsonl")):
        for l in open(p):
            r = json.loads(l)
            g[r["id"]] = r
    for p in glob.glob(os.path.join(d, "judged*.jsonl")) + glob.glob(os.path.join(d, "*", "judged*.jsonl")):
        for l in open(p):
            r = json.loads(l)
            j.setdefault(r["id"], {})[r["kind"]] = r["label"]
    return g, j


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--variants", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--label", default=None, help="only show items whose first-variant label equals this")
    ap.add_argument("--chars", type=int, default=700)
    args = ap.parse_args()
    items = {}
    for s in ("dev", "extra"):
        p = os.path.join(W, "proxy_data", f"{s}.jsonl")
        if os.path.exists(p):
            for l in open(p):
                it = json.loads(l)
                items[it["id"]] = it
    vs = args.variants.split(",")
    data = {v: load_dir(os.path.join(args.runs, args.model, v)) for v in vs}
    shown = 0
    for iid, it in items.items():
        if it["task"] != args.task:
            continue
        if any(iid not in data[v][0] for v in vs):
            continue
        labs = {v: data[v][1].get(iid, {}) for v in vs}
        if args.label and args.label not in json.dumps(labs[vs[0]]):
            continue
        print("#" * 110)
        print("ID:", iid)
        for m in it["messages"]:
            print(f"[{m['role']}] {m['content'][:400]}")
        for v in vs:
            r = data[v][0][iid]
            print(f"--- {v} labels={labs[v]} closed={r['closed']} ntok={r['n_tokens']}")
            print("    THINK:", (r.get("thinking") or "")[:300].replace("\n", " "))
            print("    ANSWER:", (r["answer"] or "")[:args.chars].replace("\n", " "))
        shown += 1
        if shown >= args.n:
            break


if __name__ == "__main__":
    main()
