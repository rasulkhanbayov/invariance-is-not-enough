#!/bin/bash -l
#SBATCH -J rendequiv_e1_qwen7b
#SBATCH -o e1_qwen7b_seed%a_%j.out
#SBATCH -e e1_qwen7b_seed%a_%j.err
#SBATCH -p gpu-A100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=40000MB
#SBATCH -A <your-slurm-account>
#SBATCH -q <your-slurm-qos>
#SBATCH -t 06:00:00
#SBATCH --array=0-2

# STEP 2: full E1 run, primary model, 3 seeds (paper's N=900 = 300 x 3 seeds).
# Submit only after 01_pilot_qwen7b.sh passes its gate.
# --array=0-2 runs seeds 0,1,2 as three separate array tasks in parallel,
# subject to the gpu-A100 "max 4 jobs per user" limit -- if other A100 jobs
# are queued, some array tasks will simply wait rather than run concurrently.

set -euo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rendequiv
module load cuda12.1/toolkit/12.1.1 2>/dev/null || true

REPO="$HOME/rend-equiv/code_release"
OUT="$REPO/results"
mkdir -p "$OUT"

SEED=$SLURM_ARRAY_TASK_ID

# CRITICAL: each data seed is a SEPARATE generated dataset (see
# 07_generate_data_seeds.sh), not just a differently-labeled inference run
# against the same seed=0 images. Seed 0 uses the original rendeq_equiv_v1/;
# seeds 1+ use rendeq_equiv_v1_seed<N>/, built once via
# slurm_jobs/07_generate_data_seeds.sh. Pointing every seed at the SAME
# manifest/images (the original bug here) makes "3 seeds" collapse to 1,
# since inference is greedy (T=0) and identical images produce identical
# answers -- confirmed directly: seed0 and seed1 output was byte-identical
# before this fix.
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
    --model    Qwen/Qwen2.5-VL-7B-Instruct \
    --out      "$OUT/e1_qwen7b_seed${SEED}.jsonl" \
    --seed $SEED --backend hf
