#!/bin/bash -l
#SBATCH -J rendequiv_qwen3vl30b
#SBATCH -o qwen3vl30b_seed%a_%j.out
#SBATCH -e qwen3vl30b_seed%a_%j.err
#SBATCH -p gpu-H200
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=80000MB
#SBATCH -A <your-slurm-account>
#SBATCH -q <your-slurm-qos>
#SBATCH -t 08:00:00
#SBATCH --array=0-2

# STEP 4 (B12): one current-generation model, per EXPERIMENTS_AUDIT.txt.
# Qwen3-VL-30B-A3B is a MoE model on a newer transformers code path than
# Qwen2_5_VLForConditionalGeneration -- rendequiv_infer.py's _HFEngine does
# NOT yet have a branch for it. DO NOT run this until that branch is added
# (see the note this script prints below) -- it will currently fall through
# to the generic AutoModelForCausalLM path and likely fail on the vision
# tower. Needs 80GB-class memory, hence H200 not A100.
# Only 3 seeds here (not 5) to keep this addition proportionate -- adjust if
# you want full parity with the 3B/InternVL2 replication depth.

set -euo pipefail
echo "!! CHECK rendequiv_infer.py has a Qwen3-VL branch before running this. !!"
echo "!! As shipped, only Qwen2.5-VL and InternVL2 are handled explicitly.  !!"
read -p "Confirmed the harness supports Qwen3-VL-30B? [y/N] " ans
[[ "$ans" == "y" ]] || { echo "Aborting."; exit 1; }

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rendequiv
module load cuda12.1/toolkit/12.1.1 2>/dev/null || true

REPO="$HOME/rend-equiv/code_release"
DATA="$REPO/rendeq_equiv_v1"
OUT="$REPO/results"
mkdir -p "$OUT"

SEED=$SLURM_ARRAY_TASK_ID

cd "$REPO"
python3 rendequiv_infer.py \
    --manifest "$DATA/manifest.jsonl" \
    --img-dir  "$DATA/images" \
    --model    Qwen/Qwen3-VL-30B-A3B-Instruct \
    --out      "$OUT/qwen3vl30b_seed${SEED}.jsonl" \
    --seed $SEED --backend hf
