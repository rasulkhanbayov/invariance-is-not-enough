#!/bin/bash -l
#SBATCH -J a2_power_internvl2
#SBATCH -o a2_power_internvl2_seed%a_%j.out
#SBATCH -e a2_power_internvl2_seed%a_%j.err
#SBATCH -p gpu-A100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -A <your-slurm-account>
#SBATCH -q <your-slurm-qos>
#SBATCH --mem=40000MB
#SBATCH -t 01:30:00
#SBATCH --array=5-28%4
# A-2 SECONDARY (optional): the same new seeds on OpenGVLab/InternVL2-8B. Submit only after 12_a2_power_qwen7b.sh if GPU time allows.
set -euo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rendequiv
module load cuda12.1/toolkit/12.1.1 2>/dev/null || true
REPO="$HOME/rend-equiv"
cd "$REPO"
SEED=$SLURM_ARRAY_TASK_ID
python3 rendequiv_infer.py --manifest rendeq_power_seed${SEED}/manifest.jsonl --img-dir rendeq_power_seed${SEED}/images \
    --model OpenGVLab/InternVL2-8B --out results/power_internvl2_seed${SEED}.jsonl --seed $SEED --backend hf
