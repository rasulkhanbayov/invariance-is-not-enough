#!/bin/bash
# After 3B v1 inference: score 3B, then start InternVL2-8B
set -e
cd /home/ubuntu/3-ACL

echo "[post3b] Scoring 3B v1..."
python3 rendequiv_score.py \
    --manifest /ephemeral/3-ACL/rendeq_equiv_v1/manifest.jsonl \
    --preds /ephemeral/3-ACL/results/e1_qwen3b_v1_seed0.jsonl \
    --out /ephemeral/3-ACL/results/e1_qwen3b_v1_seed0_scored.jsonl \
    --report e1 e2 e3 e4 e5

echo "[post3b] Starting InternVL2-8B on v1..."
python3 rendequiv_infer.py \
    --manifest /ephemeral/3-ACL/rendeq_equiv_v1/manifest.jsonl \
    --img-dir /ephemeral/3-ACL/rendeq_equiv_v1/images \
    --model OpenGVLab/InternVL2-8B \
    --out /ephemeral/3-ACL/results/e1_internvl8b_v1_seed0.jsonl \
    --seed 0 --backend hf

echo "[post3b] Scoring InternVL2-8B v1..."
python3 rendequiv_score.py \
    --manifest /ephemeral/3-ACL/rendeq_equiv_v1/manifest.jsonl \
    --preds /ephemeral/3-ACL/results/e1_internvl8b_v1_seed0.jsonl \
    --out /ephemeral/3-ACL/results/e1_internvl8b_v1_seed0_scored.jsonl \
    --report e1 e2 e3 e4 e5

echo "[post3b] ALL DONE"
