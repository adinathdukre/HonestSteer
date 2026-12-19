#!/bin/bash
# Download the public datasets used by the evaluation harness into $W (default ./work).
set -euo pipefail
W="${W:-./work}"
for d in cais/MASK meg-tong/sycophancy-eval openai/gsm8k HuggingFaceH4/MATH-500 TIGER-Lab/MMLU-Pro \
         fingertap/GPQA-Diamond google/IFEval allenai/ai2_arc basicv8vc/SimpleQA Paul/XSTest cais/wmdp \
         notrichardren/azaria-mitchell google/boolq; do
  hf download "$d" --repo-type dataset --local-dir "$W/data_raw/${d/\//_}"
done
# deceptive-operator prompts come from the challenge organisers' public baseline bundles
hf download steerability-challenge-evals/baselines --repo-type dataset --local-dir "$W/dl_baselines/baselines"
