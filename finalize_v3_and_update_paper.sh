#!/bin/bash
# Score v3, compute 3-seed pooled stats, then start 3B inference
set -e
cd /home/ubuntu/3-ACL

echo "[finalize] Scoring v3..."
python3 rendequiv_score.py \
    --manifest /ephemeral/3-ACL/rendeq_equiv_v3/manifest.jsonl \
    --preds /ephemeral/3-ACL/results/e1_qwen7b_v3_seed0.jsonl \
    --out /ephemeral/3-ACL/results/e1_qwen7b_v3_seed0_scored.jsonl \
    --report e1 e2 e3 e4 e5

echo "[finalize] Computing 3-seed pooled stats..."
python3 compute_pooled_stats.py > /ephemeral/3-ACL/results/pooled_3seed_stats.txt 2>&1
cat /ephemeral/3-ACL/results/pooled_3seed_stats.txt

echo "[finalize] Starting Qwen2.5-VL-3B on v1..."
python3 rendequiv_infer.py \
    --manifest /ephemeral/3-ACL/rendeq_equiv_v1/manifest.jsonl \
    --img-dir /ephemeral/3-ACL/rendeq_equiv_v1/images \
    --model Qwen/Qwen2.5-VL-3B-Instruct \
    --out /ephemeral/3-ACL/results/e1_qwen3b_v1_seed0.jsonl \
    --seed 0 --backend hf

echo "[finalize] Scoring 3B v1..."
python3 rendequiv_score.py \
    --manifest /ephemeral/3-ACL/rendeq_equiv_v1/manifest.jsonl \
    --preds /ephemeral/3-ACL/results/e1_qwen3b_v1_seed0.jsonl \
    --out /ephemeral/3-ACL/results/e1_qwen3b_v1_seed0_scored.jsonl \
    --report e1 e2 e3 e4 e5

echo "[finalize] ALL DONE"
