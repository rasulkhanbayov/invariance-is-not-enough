#!/usr/bin/env python3
"""
rendequiv_perturb_score.py
============================
Offline scorer for the VL-Uncertainty-style perturbation-uncertainty
baseline (RED_FLAGS.txt B11 / EXPERIMENTS_AUDIT.txt Part 1 M1).

Run this AFTER real inference has produced a
rendequiv_perturb_infer.py output JSONL (record_type="perturbation").

It reuses, unmodified:
  - rendequiv_score.py's answers_equal(), REA_THRESHOLD, load_manifest_gt(),
    score_instance() (for REA / correct_base / IBEM flag -- the SAME
    definitions already used for the REA and ECS baselines, so this new
    signal's IBEM detection rate is directly comparable, not a re-derivation)
  - rendequiv_perturb_infer.py's pool_perturbation_answers() (the documented
    combined image+text entropy pool)
  - baselines.py's perturbation_uncertainty() (entropy scorer,
    unmodified, per the task's "reuse, don't reimplement" constraint)

LABEL-FREE DISCIPLINE: identical to rendequiv_score.py -- ground truth
(answer, phi_answer) is loaded ONLY here, for offline scoring, never during
inference.

Usage:
    python rendequiv_perturb_score.py \\
        --manifest generator_build/rendeq_equiv_v1/manifest.jsonl \\
        --invariance-preds generator_build/results/e1_qwen7b_seed0.jsonl \\
        --perturb-preds generator_build/results/perturb_qwen7b_seed0.jsonl \\
        --out /path/to/perturb_qwen7b_seed0_scored.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rendequiv_score import (
    load_manifest_gt, load_preds, score_instance, UNPARSEABLE, REA_THRESHOLD,
)
from rendequiv_perturb_infer import pool_perturbation_answers
from baselines import perturbation_uncertainty

ECS_THRESHOLD = 0.5  # kept identical to rendequiv_score.py's flag convention:
                      # a score BELOW threshold means "flagged as unreliable"


def run_perturbation_scoring(
    manifest_path: str,
    invariance_pred_paths: List[str],
    perturb_pred_paths: List[str],
    out_path: str,
    seed: int = 0,
    flag_threshold: float = -0.5,
):
    """Compute perturbation_uncertainty() per instance and report its IBEM
    detection rate next to REA's, on the SAME population (same manifest,
    same seed, same IBEM definition: REA >= 0.75 AND base answer wrong).

    flag_threshold: perturbation_uncertainty() returns NEGATIVE entropy
    (higher = more confident, per baselines.py's convention, matching REA/ECS
    sign). A natural label-free flag rule is "flag as unreliable if score is
    below some threshold" -- i.e. entropy is high / confidence is low. We
    default to -0.5 as a middle-of-range cut given the discrete K=7-sample
    pool; report the FULL score distribution too so the threshold choice is
    inspectable rather than load-bearing on its own.
    """
    print(f"[perturb-score] loading ground truth from {manifest_path} (single seed={seed}) ...")
    gt_single = load_manifest_gt(manifest_path)
    gt = {(seed, iid): v for iid, v in gt_single.items()}

    print(f"[perturb-score] loading invariance (REA) preds from {invariance_pred_paths} ...")
    inv_preds = load_preds(invariance_pred_paths)

    print(f"[perturb-score] loading NEW perturbation preds from {perturb_pred_paths} ...")
    all_perturb_records: List[Dict[str, Any]] = []
    for p in perturb_pred_paths:
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                all_perturb_records.append(json.loads(line))
    n_perturb_instances = len(set(r["instance_id"] for r in all_perturb_records))
    print(f"[perturb-score] {len(all_perturb_records)} new perturbation records "
          f"across {n_perturb_instances} instances")

    # Flatten all invariance records (across the seed's files) for pooling
    all_inv_records: List[Dict[str, Any]] = []
    for (s, iid), recs in inv_preds.items():
        if s != seed:
            continue
        all_inv_records.extend(r for r in recs if r.get("record_type") == "invariance")

    pool = pool_perturbation_answers(all_perturb_records, all_inv_records)

    scored = []
    n_skipped = 0
    for iid in sorted(set(r["instance_id"] for r in all_perturb_records)):
        gt_info = gt.get((seed, iid))
        if gt_info is None:
            n_skipped += 1
            continue
        recs = inv_preds.get((seed, iid), [])
        if not recs:
            n_skipped += 1
            continue
        base_score = score_instance(iid, gt_info, recs)  # gives rea, correct_base, ibem_flag
        if base_score is None:
            n_skipped += 1
            continue

        answers = pool.get(iid, [])
        atype = gt_info["answer_type"]
        if len(answers) < 2:
            n_skipped += 1
            continue

        if atype == "numeric":
            try:
                numeric_answers = [float(a) for a in answers]
                pu_score = perturbation_uncertainty(numeric_answers, numeric=True)
            except ValueError:
                n_skipped += 1
                continue
        else:
            pu_score = perturbation_uncertainty(answers, numeric=False)

        base_score["perturbation_uncertainty"] = pu_score
        base_score["n_pool_answers"] = len(answers)
        base_score["data_seed"] = seed
        scored.append(base_score)

    print(f"[perturb-score] scored {len(scored)} instances ({n_skipped} skipped)")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for s in scored:
            fh.write(json.dumps(s, default=str) + "\n")
    print(f"[perturb-score] saved scored records -> {out_path}")

    # ------------------------------------------------------------------
    # Headline comparison: perturbation_uncertainty flag rate on IBEM vs
    # REA's own flag rate on the SAME population (should be exactly 0 by
    # construction of the IBEM gate itself: IBEM requires REA >= 0.75).
    # ------------------------------------------------------------------
    ibem = [s for s in scored if s["ibem_flag"]]
    non_ibem = [s for s in scored if not s["ibem_flag"]]

    print(f"\n=== Perturbation-uncertainty vs REA on IBEM (N_total={len(scored)}) ===")
    print(f"IBEM subpopulation: {len(ibem)} ({100*len(ibem)/len(scored):.1f}%)" if scored else "no scored instances")

    if ibem:
        ibem_rea = [s["rea"] for s in ibem]
        rea_flag_rate = float(np.mean([v < REA_THRESHOLD for v in ibem_rea]))

        ibem_pu = [s["perturbation_uncertainty"] for s in ibem]
        pu_flag_rate = float(np.mean([v < flag_threshold for v in ibem_pu]))

        print(f"REA flag rate on IBEM (should be ~0 by definition):            {rea_flag_rate:.3f}")
        print(f"Perturbation-uncertainty flag rate on IBEM (threshold={flag_threshold}): {pu_flag_rate:.3f}")
        print(f"\nPerturbation-uncertainty score distribution on IBEM (N={len(ibem)}):")
        print(f"  mean={np.mean(ibem_pu):.3f}  std={np.std(ibem_pu):.3f}  "
              f"min={np.min(ibem_pu):.3f}  max={np.max(ibem_pu):.3f}")
        print(f"  fraction exactly 0.0 (all {7 if True else ''} pooled answers agreed): "
              f"{np.mean(np.array(ibem_pu) == 0.0):.3f}")

        print(f"\nCorollary 3 prediction: perturbation_uncertainty flags ~0% of IBEM, "
              f"same as REA's 0.000 (see PHASE2_RESULTS.md Section 4, B2 table).")
        result_summary = {
            "n_scored": len(scored), "n_ibem": len(ibem), "n_non_ibem": len(non_ibem),
            "rea_flag_rate_on_ibem": rea_flag_rate,
            "perturbation_uncertainty_flag_rate_on_ibem": pu_flag_rate,
            "perturbation_uncertainty_mean_on_ibem": float(np.mean(ibem_pu)),
            "flag_threshold": flag_threshold,
        }
    else:
        print("IBEM IS EMPTY in this sample -- cannot compute detection rate. "
              "Likely cause: sample too small (IBEM was only ~13% of the full "
              "300-instance seed-0 population in PHASE2_RESULTS.md, i.e. ~39 "
              "instances -- a random N=50-100 subsample may draw few or none). "
              "Re-run with a larger --n or a fixed instance list matching known "
              "IBEM instance_ids from results/e1_qwen7b_seed0.jsonl's scored output.")
        result_summary = {"n_scored": len(scored), "n_ibem": 0}

    results_path = out_path.replace(".jsonl", "_results.json")
    with open(results_path, "w", encoding="utf-8") as fh:
        json.dump(result_summary, fh, indent=2, default=str)
    print(f"\n[perturb-score] summary saved -> {results_path}")

    return result_summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Perturbation-uncertainty scorer (3-ACL, B11/M1)")
    ap.add_argument("--manifest", required=True,
                    help="Single manifest.jsonl for the seed used (e.g. rendeq_equiv_v1/manifest.jsonl for seed 0)")
    ap.add_argument("--invariance-preds", required=True, nargs="+",
                    help="Existing rendequiv_infer.py output(s) with record_type=invariance rows "
                         "(e.g. results/e1_qwen7b_seed0.jsonl)")
    ap.add_argument("--perturb-preds", required=True, nargs="+",
                    help="New rendequiv_perturb_infer.py output(s) with record_type=perturbation rows")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--flag-threshold", type=float, default=-0.5)
    args = ap.parse_args()

    run_perturbation_scoring(
        manifest_path=args.manifest,
        invariance_pred_paths=args.invariance_preds,
        perturb_pred_paths=args.perturb_preds,
        out_path=args.out,
        seed=args.seed,
        flag_threshold=args.flag_threshold,
    )
