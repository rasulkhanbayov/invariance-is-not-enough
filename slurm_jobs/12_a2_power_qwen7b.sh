#!/bin/bash -l
#SBATCH -J a2_power7b
#SBATCH -o a2_power_qwen7b_seed%a_%j.out
#SBATCH -e a2_power_qwen7b_seed%a_%j.err
#SBATCH -p gpu-A100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -A <your-slurm-account>
#SBATCH -q <your-slurm-qos>
#SBATCH --mem=40000MB
#SBATCH -t 01:30:00
#SBATCH --array=5-28%4
# A-2 (pre-registered, CONFIRMATORY): full pipeline (base + 7 restylings + edits) on the new numeric-only seeds 5-28,
# primary model, same script and settings as 02_full_qwen7b.sh. Data: rendeq_power_seed<N>/ (built by prep_gpu_runs.py power).
set -euo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rendequiv
module load cuda12.1/toolkit/12.1.1 2>/dev/null || true
REPO="$HOME/rend-equiv"
cd "$REPO"
SEED=$SLURM_ARRAY_TASK_ID
python3 rendequiv_infer.py --manifest rendeq_power_seed${SEED}/manifest.jsonl --img-dir rendeq_power_seed${SEED}/images \
    --model Qwen/Qwen2.5-VL-7B-Instruct --out results/power_qwen7b_seed${SEED}.jsonl --seed $SEED --backend hf
