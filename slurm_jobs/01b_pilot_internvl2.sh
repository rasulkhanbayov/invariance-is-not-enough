#!/bin/bash -l
#SBATCH -J rendequiv_pilot_internvl2
#SBATCH -o pilot_internvl2_%j.out
#SBATCH -e pilot_internvl2_%j.err
#SBATCH -p gpu-A100
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=40000MB
#SBATCH -A <your-slurm-account>
#SBATCH -q <your-slurm-qos>
#SBATCH -t 02:00:00

# Pilot gate for InternVL2-8B, mirroring 01_pilot_qwen7b.sh's pattern.
# Run this BEFORE resubmitting the full 04_full_internvl2.sh array job.
#
# This exists because the ORIGINAL full run (results/internvl2_seed{0..4}.jsonl)
# was silently broken: every record was the caught exception string
# "ERROR: 'CLIPImageProcessor' object has no attribute 'convert_tokens_to_ids'"
# rather than a real model answer -- the job exited 0, so nothing failed loudly.
# Root cause (fixed in rendequiv_infer.py): the InternVL2 code path called
# tokenizer methods (convert_tokens_to_ids, decode, text tokenization) on
# self.processor, which AutoProcessor.from_pretrained silently resolved to an
# image-only CLIPImageProcessor for this model (AutoTokenizer failed
# internally due to a missing sentencepiece dependency, then the fallback
# swallowed that failure). Fix: a separate self.tokenizer via AutoTokenizer,
# used for all text-side operations; self.processor is no longer used for
# text at all in the InternVL branch. A second latent bug (response not
# sliced to remove the echoed prompt, unlike the working Qwen branch) was
# also fixed alongside it.
#
# The fix was validated with an isolated CPU-only tokenizer-path test
# (passed) but NOT with a live end-to-end GPU generation, because the dev
# machine used to build the fix has only a single, often-shared 16GB P100
# that OOMs loading this 8B model in bf16. This pilot is that missing
# end-to-end check, on real gpu-A100 hardware with proper headroom.
#
# Checks: parse-success >= 95% base / >= 90% edit (same bar as the Qwen
# pilot), AND -- more importantly for this specific bug -- that base_raw is
# NOT the literal string starting with "ERROR:" for any record. A parse
# failure and a caught-exception-as-output are different failure modes and
# both are checked below.

set -euo pipefail
source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate rendequiv
module load cuda12.1/toolkit/12.1.1 2>/dev/null || true

REPO="$HOME/rend-equiv/code_release"
DATA="$REPO/rendeq_equiv_v1"
OUT="$REPO/results"
mkdir -p "$OUT"

cd "$REPO"
python3 rendequiv_infer.py \
    --manifest "$DATA/manifest.jsonl" \
    --img-dir  "$DATA/images" \
    --model    OpenGVLab/InternVL2-8B \
    --out      "$OUT/_pilot_internvl2_fix_check_seed0.jsonl" \
    --seed 0 --n 20 --backend hf

echo
echo "== pilot done. Checking for the specific bug this pilot exists to catch =="
N_ERROR=$(grep -c '"base_raw": "ERROR:' "$OUT/_pilot_internvl2_fix_check_seed0.jsonl" || true)
N_TOTAL=$(wc -l < "$OUT/_pilot_internvl2_fix_check_seed0.jsonl")
echo "Records with base_raw starting 'ERROR:' : $N_ERROR / $N_TOTAL"
if [ "$N_ERROR" -gt 0 ]; then
    echo "FAIL: the exact original bug (or a similar caught exception) is still present."
    echo "Do NOT proceed to the full 5-seed re-run. Inspect $OUT/_pilot_internvl2_fix_check_seed0.jsonl"
    echo "and pilot_internvl2_*.err before doing anything else."
else
    echo "PASS: no caught-exception records. Now check parse-success rates printed"
    echo "above by rendequiv_infer.py itself (base >= 95%, edit >= 90%)."
    echo "If both gates pass, proceed to the full re-run:"
    echo "  sbatch 04_full_internvl2.sh"
fi
