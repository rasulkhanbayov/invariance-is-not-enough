#!/bin/bash
# NOT a Slurm job -- run this directly on <cluster-login-node> (or the shared
# server) after the inference jobs finish. Scoring is CPU-only and fast.
set -euo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rendequiv

REPO="$HOME/rend-equiv/code_release"
DATA="$REPO/rendeq_equiv_v1"
OUT="$REPO/results"

cd "$REPO"

echo "== Scoring Qwen2.5-VL-7B, all 3 seeds =="
python3 rendequiv_score.py \
    --manifest "$DATA/manifest.jsonl" \
    --preds "$OUT/e1_qwen7b_seed0.jsonl" "$OUT/e1_qwen7b_seed1.jsonl" "$OUT/e1_qwen7b_seed2.jsonl" \
    --out "$OUT/e1_qwen7b_scored.jsonl" \
    --report all

echo "== Scoring Qwen2.5-VL-3B, all 5 seeds =="
python3 rendequiv_score.py \
    --manifest "$DATA/manifest.jsonl" \
    --preds "$OUT"/qwen3b_seed*.jsonl \
    --out "$OUT/qwen3b_scored.jsonl" \
    --report all

echo "== Scoring InternVL2-8B, all 5 seeds =="
python3 rendequiv_score.py \
    --manifest "$DATA/manifest.jsonl" \
    --preds "$OUT"/internvl2_seed*.jsonl \
    --out "$OUT/internvl2_scored.jsonl" \
    --report all

echo "== Done. Full E1-E5 reports printed above and saved as *_results.json =="
