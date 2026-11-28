#!/bin/bash -l
#SBATCH -J rendequiv_selfconsist_qwen7b
#SBATCH -o selfconsist_qwen7b_seed0_%j.out
#SBATCH -e selfconsist_qwen7b_seed0_%j.err
#SBATCH -p gpu-A100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=40000MB
#SBATCH -A <your-slurm-account>
#SBATCH -q <your-slurm-qos>
#SBATCH -t 06:00:00

# Self-consistency (K=8 @ T=0.7) + semantic-entropy baseline, on Qwen2.5-VL-7B
# seed 0 -- the primary model/seed already analyzed in PHASE2_RESULTS.md.
#
# CONFIRMED BUG THIS CLOSES: main.tex's Table 2 / prose report self-
# consistency's IBEM detection as "0.000". That number was never a real
# measurement -- it came from build_per_seed_csv.py's `sc_rate` column,
# which that file's own docstring says is ALWAYS written empty/NaN because
# K=8-at-T=0.7 resampling was never actually run. This job runs it for real,
# on the BASE rendering only (self-consistency needs no edit images).
# Semantic entropy is scored for free from the same K=8 samples per
# baselines.py's semantic_entropy() docstring ("Uses exactly the
# samples you already drew for self-consistency").
#
# Run AFTER 02_full_qwen7b.sh (results/e1_qwen7b_seed0.jsonl must already
# exist -- this job's scoring step reuses its record_type="ecs"+"invariance"
# rows ONLY to compute rea/correct_base/ibem_flag, i.e. the SAME IBEM
# population definition already used for REA/ECS/logprob elsewhere in the
# paper -- so these new numbers are directly comparable, not a re-derivation).
#
# NOTE: as of this job being written, a live HF-transformers run of this
# exact script was ALSO started directly on the dev box (P100, with partial
# CPU offload since the 7B model does not fully fit in 16GB) and produced
# real, correctly-parsed samples with genuine per-sample variation in a
# smoke test. This Slurm job exists as the faster/cleaner A100 path and as
# a fallback in case the dev-box run does not finish in time.

set -euo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rendequiv
module load cuda12.1/toolkit/12.1.1 2>/dev/null || true

REPO="$HOME/rend-equiv/code_release"
DATA="$REPO/rendeq_equiv_v1"
OUT="$REPO/results"
mkdir -p "$OUT"

if [ ! -f "$OUT/e1_qwen7b_seed0.jsonl" ]; then
    echo "ERROR: $OUT/e1_qwen7b_seed0.jsonl does not exist. Run 02_full_qwen7b.sh first." >&2
    exit 1
fi

cd "$REPO"

# Step 1: new inference -- K=8 samples at T=0.7 of the BASE rendering only,
# for all 300 instances in seed 0's manifest (2400 new forward passes).
python3 rendequiv_selfconsist_infer.py \
    --manifest "$DATA/manifest.jsonl" \
    --img-dir  "$DATA/images" \
    --model    Qwen/Qwen2.5-VL-7B-Instruct \
    --out      "$OUT/selfconsist_qwen7b_seed0.jsonl" \
    --seed 0 --k-samples 8 --sc-temperature 0.7 --backend hf

echo "== self-consistency inference done. Check parse-success rate printed above. =="
echo "== If parse-success >= 90%, proceeding to scoring. =="

# Step 2: offline scoring -- computes self-consistency agreement rate (modal
# and pairwise) and semantic entropy (baselines.py, unmodified)
# per instance, joins against the EXISTING e1_qwen7b_seed0.jsonl for the
# IBEM gate, and reports detection at matched FPR (same machinery as
# run_missing_experiments.py's b2_matched_fpr(), via
# rendequiv_metrics.py's detection_at_matched_fpr()).
python3 rendequiv_selfconsist_score.py \
    --manifest "$DATA/manifest.jsonl" \
    --invariance-preds "$OUT/e1_qwen7b_seed0.jsonl" \
    --selfconsist-preds "$OUT/selfconsist_qwen7b_seed0.jsonl" \
    --out "$OUT/selfconsist_qwen7b_seed0_scored.jsonl" \
    --seed 0

echo "== scoring done. See $OUT/selfconsist_qwen7b_seed0_scored_results.json for the headline numbers. =="
