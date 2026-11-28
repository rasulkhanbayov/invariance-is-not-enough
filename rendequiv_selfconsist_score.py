#!/usr/bin/env python3
"""
rendequiv_selfconsist_score.py
================================
Offline scorer for the self-consistency (K=8 @ T=0.7) and semantic-entropy
baselines, computed from REAL rendequiv_selfconsist_infer.py output.

Fixes the confirmed bug: main.tex's Table 2 / prose currently report
self-consistency's IBEM detection as "0.000", sourced from
build_per_seed_csv.py's `sc_rate` column, which that file's own docstring
says is ALWAYS written empty/NaN because self-consistency was never run.
This script performs the real measurement.

Reuses, unmodified:
  - rendequiv_score.py's load_manifest_gt(), load_preds(), score_instance(),
    answers_equal(), REA_THRESHOLD, UNPARSEABLE
    (score_instance gives rea / correct_base / ibem_flag from the EXISTING
    e1_qwen7b_seed0.jsonl "ecs"+"invariance" records -- the SAME IBEM
    population definition already used for REA/ECS/logprob in
    PHASE2_RESULTS.md: REA >= 0.75 AND base answer wrong)
  - rendequiv_selfconsist_infer.py's pool_selfconsist_answers() (groups the
    K parsed samples per instance)
  - baselines.py's semantic_entropy() (entropy scorer, unmodified)
  - rendequiv_metrics.py's detection_at_matched_fpr() (the SAME
    matched-FPR machinery run_missing_experiments.py's b2_matched_fpr() uses,
    so these new numbers are computed the identical way as the paper's other
    baselines, not a bespoke re-derivation)

SELF-CONSISTENCY "AGREEMENT RATE" -- the definition used here, and why:
  For each instance, agreement rate = (fraction of the K parsed samples
  that agree with the MODAL answer among those K samples), i.e. the same
  "rate of agreement with the most common answer" notion Wang et al. (2022)
  use for self-consistency's majority vote confidence, and structurally the
  same notion of "agreement rate" REA already uses in this codebase (REA
  agreement rate = fraction of K re-renderings agreeing with the BASE
  answer -- see rendequiv_score.py::score_instance). We use modal-answer
  agreement here rather than base-vs-others agreement because self-
  consistency (unlike REA) has no privileged "base" draw among its K
  samples -- all K are equally exchangeable stochastic draws of the same
  input, so anchoring on one arbitrary draw (e.g. sample_idx==0) would
  bias the rate low whenever that one draw happens to be a minority
  answer. This is a documented modeling choice, not the only defensible
  one: an alternative is mean pairwise agreement (fraction of all K*(K-1)/2
  pairs that agree), which is monotonically related to modal-agreement for
  small K but not identical. Both are reported in the per-instance JSONL
  (`sc_rate_modal`, `sc_rate_pairwise`) so a reviewer can check sensitivity;
  the headline number uses `sc_rate_modal` as the primary "sc_rate" signal,
  matching the column name build_per_seed_csv.py already reserves for it.

LABEL-FREE DISCIPLINE: identical to rendequiv_score.py -- ground truth
(answer, phi_answer) is loaded ONLY here, for offline scoring, never during
inference.

Usage:
    python rendequiv_selfconsist_score.py \\
        --manifest generator_build/rendeq_equiv_v1/manifest.jsonl \\
        --invariance-preds generator_build/results/e1_qwen7b_seed0.jsonl \\
        --selfconsist-preds generator_build/results/selfconsist_qwen7b_seed0.jsonl \\
        --out generator_build/results/selfconsist_qwen7b_seed0_scored.jsonl \\
        --seed 0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rendequiv_score import (
    load_manifest_gt, load_preds, score_instance, UNPARSEABLE, REA_THRESHOLD,
)
from rendequiv_selfconsist_infer import pool_selfconsist_answers
from baselines import semantic_entropy
from rendequiv_metrics import detection_at_matched_fpr, auroc


def _modal_agreement_rate(answers: List[str], answer_type: str) -> float:
    """Fraction of K samples agreeing with the modal (most common) answer,
    where 'agreement' uses the SAME tolerant answers_equal() (numeric rel.
    tolerance / case-insensitive string match) as REA and ECS elsewhere in
    this codebase -- not brittle exact-string matching.
    """
    from rendequiv_score import answers_equal
    if not answers:
        return float("nan")
    best_count = 0
    for cand in answers:
        cnt = sum(1 for a in answers if answers_equal(a, cand, answer_type))
        if cnt > best_count:
            best_count = cnt
    return best_count / len(answers)


def _pairwise_agreement_rate(answers: List[str], answer_type: str) -> float:
    """Fraction of all unordered pairs among the K samples that agree,
    using the same tolerant answers_equal()."""
    from rendequiv_score import answers_equal
    n = len(answers)
    if n < 2:
        return float("nan")
    agree = 0
    total = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += 1
            if answers_equal(answers[i], answers[j], answer_type):
                agree += 1
    return agree / total if total else float("nan")


def run_selfconsist_scoring(
    manifest_path: str,
    invariance_pred_paths: List[str],
    selfconsist_pred_paths: List[str],
    out_path: str,
    seed: int = 0,
):
    print(f"[sc-score] loading ground truth from {manifest_path} (seed={seed}) ...")
    gt_single = load_manifest_gt(manifest_path)
    gt = {(seed, iid): v for iid, v in gt_single.items()}

    print(f"[sc-score] loading REA/ECS preds (for IBEM gate) from {invariance_pred_paths} ...")
    inv_preds = load_preds(invariance_pred_paths)

    print(f"[sc-score] loading REAL self-consistency preds from {selfconsist_pred_paths} ...")
    all_sc_records: List[Dict[str, Any]] = []
    for p in selfconsist_pred_paths:
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                all_sc_records.append(json.loads(line))
    n_sc_instances = len(set(r["instance_id"] for r in all_sc_records))
    print(f"[sc-score] {len(all_sc_records)} self-consistency records across {n_sc_instances} instances")

    pool = pool_selfconsist_answers(all_sc_records)

    scored = []
    n_skipped = 0
    for iid in sorted(set(r["instance_id"] for r in all_sc_records)):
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

        sc_rate_modal = _modal_agreement_rate(answers, atype)
        sc_rate_pairwise = _pairwise_agreement_rate(answers, atype)

        if atype == "numeric":
            try:
                numeric_answers = [float(a) for a in answers]
                se_score = semantic_entropy(numeric_answers, numeric=True)
            except ValueError:
                n_skipped += 1
                continue
        else:
            se_score = semantic_entropy(answers, numeric=False)

        base_score["sc_rate"] = sc_rate_modal          # matches build_per_seed_csv.py's column name
        base_score["sc_rate_modal"] = sc_rate_modal
        base_score["sc_rate_pairwise"] = sc_rate_pairwise
        base_score["semantic_entropy"] = se_score
        base_score["n_sc_samples"] = len(answers)
        base_score["data_seed"] = seed
        scored.append(base_score)

    print(f"[sc-score] scored {len(scored)} instances ({n_skipped} skipped)")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for s in scored:
            fh.write(json.dumps(s, default=str) + "\n")
    print(f"[sc-score] saved scored records -> {out_path}")

    # ------------------------------------------------------------------
    # Headline: matched-FPR detection on IBEM, computed the SAME way as
    # run_missing_experiments.py's b2_matched_fpr(), for self-consistency
    # AND semantic entropy, at FPR=0.14 (and a few neighbors for context).
    # ------------------------------------------------------------------
    correct = np.array([1 if s["correct_base"] else 0 for s in scored], dtype=int)
    rea = np.array([s["rea"] for s in scored], dtype=float)
    sc_rate = np.array([s["sc_rate"] for s in scored], dtype=float)
    se = np.array([s["semantic_entropy"] for s in scored], dtype=float)

    ibem = (~np.isnan(rea)) & (rea >= REA_THRESHOLD) & (correct == 0)
    n_ibem = int(ibem.sum())
    print(f"\n=== Self-consistency & semantic entropy vs IBEM (N_total={len(scored)}) ===")
    print(f"IBEM subpopulation: n={n_ibem} ({100*n_ibem/len(scored):.1f}%)" if scored else "no scored instances")

    result_summary: Dict[str, Any] = {
        "n_scored": len(scored), "n_ibem": n_ibem, "data_seed": seed,
    }

    if n_ibem == 0:
        print("IBEM IS EMPTY -- cannot compute detection rate. Check --n / instance overlap "
              "with e1_qwen7b_seed0.jsonl's own IBEM population (expected ~39 for full N=300, seed0, "
              "per PHASE2_RESULTS.md Section 6's per-seed IBEM breakdown '39, 29, 29').")
        results_path = out_path.replace(".jsonl", "_results.json")
        with open(results_path, "w", encoding="utf-8") as fh:
            json.dump(result_summary, fh, indent=2, default=str)
        return result_summary

    sig = {"self-consistency": sc_rate, "semantic entropy": se, "REA": rea}
    for fpr in (0.05, 0.10, 0.14, 0.25):
        res = detection_at_matched_fpr(sig, correct, ibem, fpr)
        cells = "  ".join(f"{k}={v['detection']:.3f} (realized_fpr={v['realized_fpr']:.3f})"
                           for k, v in res.items())
        print(f"  target FPR {fpr:.2f}: {cells}")
        if abs(fpr - 0.14) < 1e-9:
            result_summary["matched_fpr_0.14"] = {
                k: {"detection": v["detection"], "realized_fpr": v["realized_fpr"],
                    "threshold": v["threshold"]}
                for k, v in res.items()
            }

    # AUROC contribution (signal separating correct vs incorrect overall,
    # not just on IBEM) -- reported for completeness per the task's ask.
    valid_sc = ~np.isnan(sc_rate)
    valid_se = ~np.isnan(se)
    auroc_sc = auroc(sc_rate[valid_sc], correct[valid_sc]) if valid_sc.sum() > 1 else float("nan")
    auroc_se = auroc(se[valid_se], correct[valid_se]) if valid_se.sum() > 1 else float("nan")
    print(f"\nAUROC (correct vs incorrect, overall N={len(scored)}):")
    print(f"  self-consistency: {auroc_sc:.3f}")
    print(f"  semantic entropy : {auroc_se:.3f}")
    result_summary["auroc_self_consistency"] = float(auroc_sc)
    result_summary["auroc_semantic_entropy"] = float(auroc_se)

    results_path = out_path.replace(".jsonl", "_results.json")
    with open(results_path, "w", encoding="utf-8") as fh:
        json.dump(result_summary, fh, indent=2, default=str)
    print(f"\n[sc-score] summary saved -> {results_path}")

    return result_summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Self-consistency + semantic-entropy scorer, computed from REAL K=8@T=0.7 inference (3-ACL)")
    ap.add_argument("--manifest", required=True,
                    help="Single manifest.jsonl for the seed used (e.g. rendeq_equiv_v1/manifest.jsonl for seed 0)")
    ap.add_argument("--invariance-preds", required=True, nargs="+",
                    help="Existing rendequiv_infer.py output(s), e.g. results/e1_qwen7b_seed0.jsonl "
                         "(used ONLY for rea/correct_base/ibem_flag via score_instance -- the SAME IBEM "
                         "population definition as the rest of the paper)")
    ap.add_argument("--selfconsist-preds", required=True, nargs="+",
                    help="New rendequiv_selfconsist_infer.py output(s) with record_type=selfconsist rows")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    run_selfconsist_scoring(
        manifest_path=args.manifest,
        invariance_pred_paths=args.invariance_preds,
        selfconsist_pred_paths=args.selfconsist_preds,
        out_path=args.out,
        seed=args.seed,
    )
