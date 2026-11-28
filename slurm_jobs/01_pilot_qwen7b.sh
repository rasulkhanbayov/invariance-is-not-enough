#!/bin/bash -l
#SBATCH -J rendequiv_pilot_qwen7b
#SBATCH -o pilot_qwen7b_%j.out
#SBATCH -e pilot_qwen7b_%j.err
#SBATCH -p gpu-A100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=40000MB
#SBATCH -A <your-slurm-account>
#SBATCH -q <your-slurm-qos>
#SBATCH -t 02:00:00

# STEP 1 of the run sequence: a 50-instance pilot on ONE model, per
# EXPERIMENT_PLAN.md's own Phase 3 gate. Run this BEFORE any full-scale job.
# Checks: parse-success >= 95% base / >= 90% edit, and a non-degenerate ECS
# distribution. If this fails, STOP and fix the harness before scaling up.

set -euo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rendequiv
module load cuda12.1/toolkit/12.1.1 2>/dev/null || true

REPO="$HOME/rend-equiv/code_release"
DATA="$REPO/rendeq_equiv_v1"
OUT="$REPO/results"
mkdir -p "$OUT"

cd "$REPO"
python3 rendequiv_infer.py \
    --manifest "$DATA/manifest.jsonl" \
    --img-dir  "$DATA/images" \
    --model    Qwen/Qwen2.5-VL-7B-Instruct \
    --out      "$OUT/pilot_qwen7b_seed0.jsonl" \
    --seed 0 --n 50 --backend hf

echo "== pilot done. Check parse-success rates printed above. =="
echo "== If base >= 95% and edit >= 90%, proceed to 02_full_qwen7b.sh =="
