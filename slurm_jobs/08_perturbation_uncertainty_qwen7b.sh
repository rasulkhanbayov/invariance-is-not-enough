#!/bin/bash -l
#SBATCH -J rendequiv_perturb_qwen7b
#SBATCH -o perturb_qwen7b_seed0_%j.out
#SBATCH -e perturb_qwen7b_seed0_%j.err
#SBATCH -p gpu-A100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=40000MB
#SBATCH -A <your-slurm-account>
#SBATCH -q <your-slurm-qos>
#SBATCH -t 02:00:00

# B11 / EXPERIMENTS_AUDIT.txt M1: VL-Uncertainty-style perturbation-
# uncertainty baseline, the second independent invariance-family method
# (alongside REA/cosmetic re-rendering), on Qwen2.5-VL-7B seed 0 -- the
# primary model/seed already analyzed in PHASE2_RESULTS.md.
#
# This is a FIRST PASS / baseline check: --n 100 instances (of the 300 in
# rendeq_equiv_v1), 3 new (reworded-question, restyled-image) forward passes
# per instance = 300 new forward passes total, not a full-scale replication.
# See generator_build/rendequiv_perturb_infer.py's module docstring for the
# exact perturbation-pairing design and why P=3 (not P x K=24) is sufficient.
#
# Run AFTER 02_full_qwen7b.sh (results/e1_qwen7b_seed0.jsonl must already
# exist -- this job reuses its record_type="invariance" rows for 4 of the
# 7 pooled answers per instance; it does not require the "ecs" rows).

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

# Step 1: new inference (300 new forward passes: 100 instances x 3 reworded
# text variants, each paired with an existing re-rendering style 1/2/3).
python3 rendequiv_perturb_infer.py \
    --manifest "$DATA/manifest.jsonl" \
    --img-dir  "$DATA/images" \
    --model    Qwen/Qwen2.5-VL-7B-Instruct \
    --out      "$OUT/perturb_qwen7b_seed0.jsonl" \
    --seed 0 --n 100 --backend hf

echo "== perturbation inference done. Check parse-success rate printed above. =="
echo "== If parse-success >= 90%, proceeding to scoring. =="

# Step 2: offline scoring -- pools the 3 new answers/instance with the
# existing style-only (style_idx 4-7) answers from e1_qwen7b_seed0.jsonl,
# computes perturbation_uncertainty() (baselines.py, unmodified),
# and reports its IBEM detection rate next to REA's 0.000 on the same
# population (same manifest, same seed, same IBEM definition as
# rendequiv_score.py: REA >= 0.75 AND base answer wrong).
python3 rendequiv_perturb_score.py \
    --manifest "$DATA/manifest.jsonl" \
    --invariance-preds "$OUT/e1_qwen7b_seed0.jsonl" \
    --perturb-preds    "$OUT/perturb_qwen7b_seed0.jsonl" \
    --out              "$OUT/perturb_qwen7b_seed0_scored.jsonl" \
    --seed 0

echo "== scoring done. See $OUT/perturb_qwen7b_seed0_scored_results.json for the headline numbers. =="
