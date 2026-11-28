#!/bin/bash -l
#SBATCH -J a1_table
#SBATCH -o a1_table_%a_%j.out
#SBATCH -e a1_table_%a_%j.err
#SBATCH -p gpu-A100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -A <your-slurm-account>
#SBATCH -q <your-slurm-qos>
#SBATCH --mem=40000MB
#SBATCH -t 01:00:00
#SBATCH --array=0-1
# A-1 (pre-registered, acl2027_resubmission/analyses/preregistration_gpu_runs.md):
# each question asked over the chart's data table as TEXT. Task 0 = Qwen2.5-VL-7B (seeds 0-2), task 1 = Qwen2.5-VL-3B (seeds 0-4).
set -euo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rendequiv
module load cuda12.1/toolkit/12.1.1 2>/dev/null || true
REPO="$HOME/rend-equiv"
cd "$REPO"
if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
  python3 a1_table_infer.py --model Qwen/Qwen2.5-VL-7B-Instruct --tables a_runs/tables_seed{0,1,2}.jsonl --out results/a1_table_qwen7b.jsonl
else
  python3 a1_table_infer.py --model Qwen/Qwen2.5-VL-3B-Instruct --tables a_runs/tables_seed{0,1,2,3,4}.jsonl --out results/a1_table_qwen3b.jsonl
fi
