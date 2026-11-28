#!/bin/bash -l
#SBATCH -J rendequiv_b9_cyclic
#SBATCH -o b9_cyclic_qwen7b_%j.out
#SBATCH -e b9_cyclic_qwen7b_%j.err
#SBATCH -p gpu-A100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=40000MB
#SBATCH -A <your-slurm-account>
#SBATCH -q <your-slurm-qos>
#SBATCH -t 02:00:00

# B9 (version2/RED_FLAGS.txt): Corollary 5 / cor:design in version2/main.tex
# predicts cyclic relabeling beats swap_labels for label-permutation errors
# once a chart has m >= 5 categories (undetectable set shrinks from
# 2(m-2)! to m -- at m=6, 48 down to 6). Untested until this job. The B9
# dataset (rendeq_edits_b9.py::build_b9_dataset) forces m=6 categories on
# every instance (comparison/extremum qtypes only -- the only qtypes
# swap_labels/cyclic_relabel apply to) and attaches BOTH an edit_swap_labels
# edit and the new edit_cyclic_relabel edit to the SAME base data per
# instance, so this is a matched-pair comparison, not two separate samples.
#
# This job runs real Qwen2.5-VL-7B inference on that dataset. The manifest
# already carries both edits per instance in its "edits" list, and
# rendequiv_infer.py (unmodified) iterates rec["edits"] generically -- it
# does not care that "cyclic_relabel" is a new operator name, so no changes
# to the shared inference harness were needed.
#
# Run AFTER rendeq_edits_b9.py --build has produced
# generator_build/results/b9_cyclic_relabel/manifest.jsonl (done locally in
# this session; see the B9 handoff report for confirmation of instance
# count and verify-fail count).
#
# Scoring: uses rendequiv_score_b9.py, NOT the shared rendequiv_score.py.
# Reason (discovered while building this dataset, not assumed): the shared
# apply_phi_g()'s "permutation" branch is hardcoded to params['label_i']/
# ['label_j'] (swap_labels' contract). cyclic_relabel's answer-transform is
# stored as params['phi_map'] (an m-way old-label->new-label map -- there is
# no single swapped pair for an m-cycle), so the shared scorer would
# silently mis-score every cyclic_relabel record as phi_g=identity, and its
# e3_report pools both operators under one phi_type=="permutation" bucket
# instead of reporting them separately. rendequiv_score_b9.py reuses the
# shared loaders (load_manifest_gt, load_preds, answers_equal) and the same
# IBEM gate (REA >= 0.75 AND base wrong) unmodified, but adds a correct
# per-operator phi_g dispatch and a matched-pair swap-vs-cyclic report.

set -euo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rendequiv
module load cuda12.1/toolkit/12.1.1 2>/dev/null || true

REPO="$HOME/rend-equiv/code_release"
DATA="$REPO/results/b9_cyclic_relabel"
OUT="$REPO/results"
mkdir -p "$OUT"

if [ ! -f "$DATA/manifest.jsonl" ]; then
    echo "ERROR: $DATA/manifest.jsonl does not exist. Run rendeq_edits_b9.py --build first." >&2
    exit 1
fi

cd "$REPO"

# Step 1: inference (base render + swap_labels edit + cyclic_relabel edit,
# per instance; K cosmetic re-renderings too, for the REA/IBEM gate).
python3 rendequiv_infer.py \
    --manifest "$DATA/manifest.jsonl" \
    --img-dir  "$DATA/images" \
    --model    Qwen/Qwen2.5-VL-7B-Instruct \
    --out      "$OUT/b9_cyclic_qwen7b_seed0.jsonl" \
    --seed 0 --backend hf

echo "== B9 inference done. Check parse-success rates printed above. =="

# Step 2: offline scoring -- swap_labels vs cyclic_relabel detection rate
# on the IBEM (systematic-error) subpopulation, matched-pair (same
# instances, both operators), via the B9-specific scorer (see note above).
python3 rendequiv_score_b9.py \
    --manifest "$DATA/manifest.jsonl" \
    --preds    "$OUT/b9_cyclic_qwen7b_seed0.jsonl" \
    --out      "$OUT/b9_cyclic_qwen7b_seed0_scored.jsonl"

echo "== B9 scoring done. See $OUT/b9_cyclic_qwen7b_seed0_scored_results.json =="
echo "== and the printed report above for swap_labels vs cyclic_relabel detection rates. =="
