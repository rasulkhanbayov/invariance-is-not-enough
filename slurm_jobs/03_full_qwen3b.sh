#!/bin/bash -l
#SBATCH -J rendequiv_qwen3b
#SBATCH -o qwen3b_seed%a_%j.out
#SBATCH -e qwen3b_seed%a_%j.err
#SBATCH -p gpu-A100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32000MB
#SBATCH -A <your-slurm-account>
#SBATCH -q <your-slurm-qos>
#SBATCH -t 06:00:00
#SBATCH --array=0-4

# STEP 3a: replication model #1, 5 seeds (paper's N=1500 = 300 x 5 seeds).

set -euo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rendequiv
module load cuda12.1/toolkit/12.1.1 2>/dev/null || true

REPO="$HOME/rend-equiv/code_release"
OUT="$REPO/results"
mkdir -p "$OUT"

SEED=$SLURM_ARRAY_TASK_ID

# CRITICAL: see the matching comment in 02_full_qwen7b.sh. Each data seed is
# a SEPARATE generated dataset (07_generate_data_seeds.sh), not just a
# differently-labeled inference run against the same seed=0 images.
if [ "$SEED" -eq 0 ]; then
    DATA="$REPO/rendeq_equiv_v1"
else
    DATA="$REPO/rendeq_equiv_v1_seed${SEED}"
fi
if [ ! -f "$DATA/manifest.jsonl" ]; then
    echo "ERROR: $DATA/manifest.jsonl does not exist. Run 07_generate_data_seeds.sh first." >&2
    exit 1
fi

cd "$REPO"
python3 rendequiv_infer.py \
    --manifest "$DATA/manifest.jsonl" \
    --img-dir  "$DATA/images" \
    --model    Qwen/Qwen2.5-VL-3B-Instruct \
    --out      "$OUT/qwen3b_seed${SEED}.jsonl" \
    --seed $SEED --backend hf
