#!/bin/bash -l
#SBATCH -J a3_bigoffset
#SBATCH -o a3_bigoffset_%a_%j.out
#SBATCH -e a3_bigoffset_%a_%j.err
#SBATCH -p gpu-A100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH -A <your-slurm-account>
#SBATCH -q <your-slurm-qos>
#SBATCH --mem=40000MB
#SBATCH -t 00:45:00
#SBATCH --array=0-12%4
# A-3 (pre-registered): offset edit with delta = mean plotted value (seed dir bigoffset_manifest.jsonl, built by
# prep_gpu_runs.py bigoffset), base + edit only (--no-invariance). Tasks 0-2: Qwen2.5-VL-7B seeds 0-2;
# 3-7: Qwen2.5-VL-3B seeds 0-4; 8-12: InternVL2-8B seeds 0-4.
set -euo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rendequiv
module load cuda12.1/toolkit/12.1.1 2>/dev/null || true
REPO="$HOME/rend-equiv"
cd "$REPO"
T=$SLURM_ARRAY_TASK_ID
if   [ $T -le 2 ]; then MID=Qwen/Qwen2.5-VL-7B-Instruct; TAG=qwen7b;    SEED=$T
elif [ $T -le 7 ]; then MID=Qwen/Qwen2.5-VL-3B-Instruct; TAG=qwen3b;    SEED=$((T-3))
else                     MID=OpenGVLab/InternVL2-8B;      TAG=internvl2; SEED=$((T-8)); fi
if [ "$SEED" -eq 0 ]; then D=rendeq_equiv_v1; else D=rendeq_equiv_v1_seed${SEED}; fi
python3 rendequiv_infer.py --manifest $D/bigoffset_manifest.jsonl --img-dir $D/images --model $MID \
    --out results/bigoffset_${TAG}_seed${SEED}.jsonl --seed $SEED --backend hf --no-invariance
