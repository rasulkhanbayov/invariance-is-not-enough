#!/bin/bash
# NOT a Slurm job -- this is pure CPU work (matplotlib rendering, no GPU).
# Run it ONLY on the shared server (<shared-server-hostname>), NEVER on <cluster-login-node>.
# <cluster-login-node> automatically kills long-running or heavy user processes
# (per the the GPU cluster guide -- confirmed directly: it killed conda itself
# mid-activation when this script was first run there by mistake). This
# script's four --build calls take several minutes each, which is exactly
# the kind of process <cluster-login-node> will not let survive.
#   ssh <username>@<shared-server-hostname>
#   cd "$HOME/rend-equiv/slurm_jobs"
#   bash 07_generate_data_seeds.sh
# It uses the rendequiv conda env, which already has correctly matched
# numpy/matplotlib/pillow (unlike this box's system Python, which conflicts).
#
# WHY THIS EXISTS: the original rendeq_equiv_v1/ dataset was built ONCE with
# seed=0. rendequiv_infer.py's --seed only labels inference OUTPUT for
# tracking purposes; it does NOT resample new chart data. Since inference is
# greedy (T=0), running "3 seeds" of inference against the SAME seed=0
# images produced byte-identical answers every time -- confirmed directly:
# seed0 and seed1 output files were identical row-for-row. The paper's
# claimed N=900 (Qwen2.5-VL-7B, 3 data seeds) and N=1500 (3B, InternVL2-8B,
# 5 data seeds) require GENUINELY INDEPENDENT chart data per seed, which
# means separate --build runs with different --seed values at the DATA
# GENERATION step, not just different --seed labels at the INFERENCE step.
#
# This builds seeds 1-4 (seed 0 already exists at rendeq_equiv_v1/).
# Seeds 1-2 are needed for the 3-seed Qwen2.5-VL-7B run.
# Seeds 1-4 are needed for the 5-seed Qwen2.5-VL-3B and InternVL2-8B runs.
# Building 1-4 once here covers both cases; the 7B run simply uses a subset.
set -euo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rendequiv

REPO="$HOME/rend-equiv/code_release"
cd "$REPO"

# rendequiv env may not have matplotlib/pillow yet (it was set up for the
# HF/torch inference side, not the data-generation side, which was
# previously run on the dev box's system Python). Install if missing.
# The shallow "import matplotlib, PIL" check isn't enough: matplotlib pulls
# in submodules lazily (matplotlib.category -> dateutil.parser -> six) that
# only fail once rendeq_generator.py actually imports matplotlib.pyplot, not
# at a bare `import matplotlib`. Found the hard way: this check passed once
# and the actual --build call still crashed on a missing `six`. Always
# reinstall/upgrade rather than gate on a check that can't see transitive
# deps; pip no-ops quickly if everything is already satisfied.
pip install --upgrade matplotlib pillow python-dateutil six

for SEED in 1 2 3 4; do
    OUT="$REPO/rendeq_equiv_v1_seed${SEED}"
    if [ -f "$OUT/manifest.jsonl" ]; then
        echo "== seed $SEED already built at $OUT, skipping =="
        continue
    fi
    echo "== building seed $SEED =="
    python3 rendeq_edits.py --build "$OUT" --n-per-family 50 --K 8 --seed "$SEED"
done

echo
echo "== all seeds built. Verify each: =="
for SEED in 1 2 3 4; do
    META="$REPO/rendeq_equiv_v1_seed${SEED}/build_meta.json"
    if [ -f "$META" ]; then
        echo "seed $SEED:"
        python3 -c "import json; m=json.load(open('$META')); print(f\"  n_written={m['n_written']} n_skipped={m['n_skipped']} n_verify_fails={m['n_verify_fails']}\")"
    fi
done
