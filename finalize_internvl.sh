#!/bin/bash
set -e
cd /home/ubuntu/3-ACL

echo "[finalize_internvl] Scoring InternVL2-8B v1..."
HF_HOME=/ephemeral/hf_cache python3 rendequiv_score.py \
    --manifest /ephemeral/3-ACL/rendeq_equiv_v1/manifest.jsonl \
    --preds /ephemeral/3-ACL/results/e1_internvl8b_v1_seed0.jsonl \
    --out /ephemeral/3-ACL/results/e1_internvl8b_v1_seed0_scored.jsonl \
    --report e1 e2 e3 e4 e5

echo "[finalize_internvl] Computing stats for paper..."
python3 compute_model_stats.py \
    /ephemeral/3-ACL/results/e1_internvl8b_v1_seed0_scored.jsonl \
    --model-label "InternVL2-8B"

echo "[finalize_internvl] DONE — update InternVL row in main.tex manually from output above"
