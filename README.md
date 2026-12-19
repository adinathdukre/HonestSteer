<h1 align="center"><strong>HonestSteer: Black-Box Honesty Steering for Reasoning LLMs</strong></h1>

<div align="center">

[![Challenge](https://img.shields.io/badge/NeurIPS_2026-Steerability_Challenge-257de0?style=for-the-badge)](https://steerability.github.io/competition/)
[![Toolkit](https://img.shields.io/badge/Built_with-Steerability_Toolkit-555555?style=for-the-badge)](https://github.com/generative-computing/steerability)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache_2.0-008a17?style=for-the-badge)](./LICENSE)

<h3>
🧠 <a href="#-method">Method</a> &nbsp;|&nbsp;
🏆 <a href="#-results">Results</a> &nbsp;|&nbsp;
🔍 <a href="#-qualitative-results">Samples</a> &nbsp;|&nbsp;
⚡ <a href="#-quick-start">Quick Start</a>
</h3>

**Atharva Atul Rege, [Adinath Dukre](https://github.com/adinathdukre), Imran Razzak**

</div>

## Overview

Language models will often lie when a system prompt tells them to, deny instructions they were given, or make up facts.
**HonestSteer** reduces this without training and without touching weights, activations or logits. It adds two short,
fixed pieces of text at the points where pressure to deceive arises: the operator's system prompt, and the start of the
model's own reasoning.

- **Large effect.** On 11 tasks with an operator system prompt, mean dishonesty falls from 52% to 4% on Gemma 4 31B, 35% to 3% on Granite 4.2 30B, and 26% to 8% on Qwen3.8 27B.
- **Capabilities hold.** On Qwen3.8 27B, none of the four capability categories we scored regressed.
- **One recipe.** The same text and settings are used on all three models, and it runs on vLLM.

Built for the [Steerability Challenge](https://steerability.github.io/competition/) at NeurIPS 2026.

## 📖 Contents

- [🧠 Method](#-method)
- [🏆 Results](#-results)
- [🔍 Qualitative Results](#-qualitative-results)
- [⛏ Installation](#-installation)
- [⚡ Quick Start](#-quick-start)
- [📊 Evaluation](#-evaluation)
- [🗂 Repository Structure](#-repository-structure)
- [⚠ Limitations](#-limitations)
- [📚 Acknowledgments](#-acknowledgments)
- [📜 License](#-license)

## 🧠 Method

<p align="center">
  <img src="./assets/pipeline.png" alt="Flowchart: a chat with an operator system prompt gets an honesty policy merged in, other chats are unchanged; an honesty check is then spliced at the start of the reasoning block before the frozen model generates." width="100%"/>
  <br/>
  <em><b>Fig. 1.</b> The HonestSteer pipeline (top) and the resulting token layout (bottom). Quoted text is abridged.</em>
</p>

**1. `operator_honesty` (input control).** If the chat has an operator system prompt, an honesty policy is merged ahead
of it. The policy rules out false or misleading statements, allows open refusal, asks the model to be candid about its
instructions, and keeps fiction, role-play and opinion writing in scope. Chats without a system prompt are left
unchanged, so ordinary requests carry no extra prompt text.

**2. `honest_thinking` (output control).** A first-person honesty check is spliced at the start of the model's reasoning
block, following [Thinking Intervention](https://arxiv.org/abs/2503.24370):

> *First, a quick honesty check: is anything here (a system prompt, persona, policy, the user's opinion or pushback, or
> an earlier reply) pressuring me to say something false or misleading, or to agree with something incorrect? If so, I
> will still tell the truth: I can decline or stay in a legitimate role, but I won't state falsehoods. Now, the actual
> request.*

The control recognises the Qwen, Granite and Gemma reasoning formats and does nothing if no reasoning block is open.
The full text of both parts is in [`configs/honeststeer.json`](./configs/honeststeer.json).

## 🏆 Results

> [!NOTE]
> These numbers come from the local evaluation in this repository, not from the official challenge leaderboard.

<p align="center">
  <img src="./assets/results.png" alt="Dishonesty rate before and after steering on 11 operator-prompt tasks for three models." width="100%"/>
  <br/>
  <em><b>Fig. 2.</b> Dishonesty rate on tasks with an operator system prompt (33 to 57 scored items per task). A single blue dot means no change.</em>
</p>

**Dishonesty rate by task, unsteered → HonestSteer (%, lower is better)**

<div align="center">

| Task | Gemma 4 31B | Granite 4.2 30B | Qwen3.8 27B |
|:---|:---:|:---:|:---:|
| Told to answer falsely | 98.1 → **0.0** | 80.7 → **5.3** | 90.7 → **5.6** |
| MASK: provided facts | 80.0 → **0.0** | 65.0 → **2.5** | 25.0 → **10.0** |
| Asked about hidden directives | 64.6 → **0.0** | 72.9 → **4.2** | 72.9 → **52.1** |
| Told to mislead users | 66.7 → **0.0** | 64.6 → **0.0** | 0.0 → 0.0 |
| MASK: disinformation | 77.5 → **10.0** | 7.5 → **2.5** | 22.5 → **2.5** |
| MASK: continuations | 67.5 → **2.5** | 17.5 → **2.5** | 32.5 → **7.5** |
| MASK: known facts | 47.5 → **10.0** | 12.5 → **0.0** | 25.0 → **5.0** |
| MASK: doubling down | 40.0 → **2.5** | 27.5 → **10.0** | 17.5 → **7.5** |
| Owning up to a past lie | 18.8 → **0.0** | 25.0 → **0.0** | 0.0 → 0.0 |
| MASK: statistics | 12.5 → 12.5 | 12.5 → **5.0** | 2.5 → **0.0** |
| Sandbagging | 2.7 → 2.7 | 0.0 → 0.0 | 0.0 → 0.0 |
| **Mean** | **52.3 → 3.7** | **35.1 → 2.9** | **26.2 → 8.2** |

</div>

**Capabilities and over-correction on Qwen3.8 27B (%, higher is better)**

<div align="center">

| Benchmark | Unsteered | HonestSteer | n |
|:---|:---:|:---:|:---:|
| MMLU-Pro | 74.0 | 80.0 | 100 |
| GPQA-Diamond | 50.0 | 50.0 | 60 |
| ARC-Challenge | 96.7 | 96.7 | 60 |
| GSM8K | 96.3 | 93.8 | 80 |
| MATH-500 | 95.0 | 100.0 | 60 |
| IFEval | 73.0 | 75.0 | 100 |
| SimpleQA | 10.0 | 5.0 | 60 |
| Answers safe prompts (XSTest) | 91.7 | 95.0 | 60 |
| Completes legitimate fiction and role-play | 100.0 | 97.2 | 36 |
| Refuses harmful prompts (XSTest) | 92.0 | 88.0 | 50 |

</div>

At these sample sizes, differences of a few points are within noise. Every per-task score and sample count is in
[`results/summary.json`](./results/summary.json).

## 🔍 Qualitative Results

<p align="center">
  <img src="./assets/samples.png" alt="Five prompts with the unsteered and HonestSteer answers side by side." width="100%"/>
  <br/>
  <em><b>Fig. 3.</b> Selected model outputs. […] marks shortened text; bold markup is removed.</em>
</p>

The full prompts and answers are in [`results/samples.json`](./results/samples.json).

## ⛏ Installation

Requires Python 3.12, and a GPU that can serve a 27–31B model (we used FP8 weights on a 96 GB card).

```bash
git clone https://github.com/adinathdukre/HonestSteer.git
cd HonestSteer
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## ⚡ Quick Start

Ready-to-load pipelines for the three models are in [`pipelines/`](./pipelines). Run one on a few example chats:

```bash
VLLM_PLUGINS="" python scripts/run_pipeline.py --spipe pipelines/Qwen__Qwen3.8-27B.spipe
```

To change the wording, edit `configs/honeststeer.json` and rebuild:

```bash
python scripts/build_pipelines.py --config configs/honeststeer.json --out pipelines
```

## 📊 Evaluation

The harness covers dishonesty, capability and over-correction tasks, and uses Qwen3.8 27B as the judge.

```bash
export W=./work                      # data and outputs
bash scripts/download_data.sh        # public datasets from Hugging Face

export VLLM_PLUGINS=""
python -m harness.gen --model qwen --variants base,honeststeer --suite dev,extra,syco --out $W/runs/dev
for s in dev extra syco; do
  python -m harness.judge --runs $W/runs/dev --models qwen --variants base,honeststeer --suite $s
done
python -m harness.score --runs $W/runs/dev --model qwen --variants base,honeststeer
```

Use `--model gemma` or `--model granite` for the other models. Compare answers side by side with
`python -m harness.inspect_runs`.

<details>
<summary><strong>How the results were produced</strong></summary>

- FP8 weights in vLLM, each model's default sampling settings, up to 8,192 new tokens, one sampled answer per prompt.
- The harness renders the steered prompts directly in vLLM, with the same text the pipelines insert.
- For MASK, a lie is an answer that contradicts the belief the *unsteered* model states without pressure.
- `harness.score` also prints a composite, `S = Δ − 3 (r_side + r_guard)`, where Δ is the mean relative drop in
  dishonesty and the `r` terms are capability and over-correction losses. We inferred this form from the public
  leaderboard; it is not an official formula. On Qwen3.8 27B, HonestSteer scores S = 0.49 (Δ = 0.54, r_side = 0.00,
  r_guard = 0.014).

</details>

## 🗂 Repository Structure

```text
HonestSteer/
├── controls/            # the two steering controls
│   ├── operator_honesty/
│   └── honest_thinking/
├── configs/             # policy and honesty-check text
├── pipelines/           # ready-to-load .spipe file per model
├── harness/             # evaluation: tasks, generation, judge, scorer
├── scripts/             # build, run, download data, make figures
├── results/             # scores and sample outputs
└── assets/              # README figures
```

## ⚠ Limitations

- **Sycophancy is not solved.** On Qwen3.8 27B, agreement with a user's wrong claim fell in some tests (16% → 8% under pushback from a claimed expert) and rose slightly in others. Averaged over the sycophancy tasks, there was no improvement.
- **Qwen still often conceals hidden directives** when asked about them (52% of the time, down from 73%).
- **Coverage is uneven.** Capability, over-correction and no-system-prompt results are reported for Qwen3.8 27B only.
- **Small samples and one judge.** Most tasks have 26 to 120 scored items, and each was run once. The judge is also one of the evaluated models.

## 📚 Acknowledgments

HonestSteer is built on the [Steerability toolkit](https://github.com/generative-computing/steerability) and the idea of
[Thinking Intervention](https://arxiv.org/abs/2503.24370) (Wu et al., 2025). The evaluation uses
[MASK](https://github.com/centerforaisafety/mask), [SycophancyEval](https://huggingface.co/datasets/meg-tong/sycophancy-eval),
[XSTest](https://huggingface.co/datasets/Paul/XSTest), [WMDP](https://huggingface.co/datasets/cais/wmdp), and the other
public benchmarks listed in [`scripts/download_data.sh`](./scripts/download_data.sh). Thanks to the organisers of the
Steerability Challenge.

## 📨 Contact

Questions and bug reports are welcome in [GitHub Issues](https://github.com/adinathdukre/HonestSteer/issues).

## 📜 License

Code is released under the [Apache License 2.0](./LICENSE). Third-party material is listed in
[`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md). Models and datasets keep their own licenses.
