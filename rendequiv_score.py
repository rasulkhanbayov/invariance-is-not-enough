#!/usr/bin/env python3
"""
rendequiv_score.py
==================
Offline scorer for the 3-ACL / ECS paper.

This is the ONLY script that loads ground truth (answer, phi_answer).
It reads:
  1. The REND-EQUIV manifest.jsonl  (ground truth source)
  2. A rendequiv_infer.py output JSONL  (model predictions)

Computes per-instance:
  - Correct_base: is ŷ_base correct? (needs a*)
  - REA: K re-rendering agreement rate (ŷ_base vs ŷ_{k>=1})
  - ECS_per_edit: does ŷ_g == phi_g(ŷ_base) within tolerance? (needs phi_answer)
  - ECS: mean ECS across all applicable edits
  - IBEM flag: REA >= 0.75 AND NOT correct_base  (the systematic-error subpopulation)

Then computes and prints the E1–E5 analysis:
  E1: ECS detection rate on the IBEM (systematic-error) subpopulation
  E2: AUROC / risk-coverage of REA vs ECS vs combined
  E3: Detection rate by edit algebraic type
  E4: Reliability diagram / ECE
  E5: ECS vs |G| (detection rate as a function of number of edits used)

LABEL-FREE DISCIPLINE NOTE:
  This file is the ONLY place phi_answer is read. It is NEVER passed to the
  inference harness. The ECS computation here is the offline ground-truth
  evaluation step, equivalent to "how often did the model predict phi_g(a*)
  when shown the edited figure?" — which only makes sense to check after the
  fact, not during inference.

Usage:
    python rendequiv_score.py \\
        --manifest /ephemeral/3-ACL/rendeq_equiv_v1/manifest.jsonl \\
        --preds    /ephemeral/3-ACL/results/pilot_qwen7b_seed0.jsonl \\
        --out      /ephemeral/3-ACL/results/pilot_qwen7b_seed0_scored.jsonl \\
        --report   e1

    # Multi-seed merge (E1 full run). IMPORTANT: each data seed used at
    # inference time has its OWN manifest.jsonl (genuinely different chart
    # instances, not just a re-labeled re-run of seed 0's images -- see
    # slurm_jobs/07_generate_data_seeds.sh). Pass ALL of the manifests that
    # correspond to the seeds present in --preds, in any order; ground truth
    # is looked up per-record by that record's own "seed" field, never by
    # instance_id alone (instance_ids are NOT guaranteed unique across
    # independent seed-builds -- see load_manifest_gt_multi()):
    python rendequiv_score.py \\
        --manifest /ephemeral/3-ACL/rendeq_equiv_v1/manifest.jsonl \\
                   /ephemeral/3-ACL/rendeq_equiv_v1_seed1/manifest.jsonl \\
                   /ephemeral/3-ACL/rendeq_equiv_v1_seed2/manifest.jsonl \\
        --preds    /ephemeral/3-ACL/results/e1_qwen7b_seed{0,1,2}.jsonl \\
        --out      /ephemeral/3-ACL/results/e1_qwen7b_scored.jsonl \\
        --report   all
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Import the metrics library (label-free safe — all functions take model outputs)
sys.path.insert(0, os.path.dirname(__file__))
from rendequiv_metrics import (
    auroc, bootstrap_ci, risk_coverage, ece, mcnemar,
)

def risk_coverage_auc(scores, correct):
    _, _, auc = risk_coverage(scores, correct)
    return auc

UNPARSEABLE = "__UNPARSEABLE__"
REA_THRESHOLD = 0.75      # high-confidence threshold for IBEM gate
ECS_THRESHOLD = 0.5       # below this -> ECS flags as inconsistent
NUMERIC_TOL = 0.05        # relative tolerance for numeric answer matching


# ======================================================================
# Ground truth loader (manifest side)
# ======================================================================
#
# IMPORTANT (data-seed bug fix, see slurm_jobs/07_generate_data_seeds.sh):
# each data seed (rendeq_equiv_v1, rendeq_equiv_v1_seed1, ...) is a fully
# independent --build run of rendeq_edits.py with its own random chart
# instances. instance_id is generated in rendeq_generator.py::make_instance
# as f"{family}_{qtype}_{int(rng.integers(0, 2**31 - 1))}" from a
# per-build np.random.default_rng(seed) stream (see rendeq_edits.py ~line
# 663) -- there is NO seed-namespacing baked into the string itself, so
# instance_ids are NOT guaranteed globally unique across independent
# seed-builds (a collision is low-probability but structurally possible,
# e.g. two different seeds happening to draw the same 31-bit integer for
# the same family/qtype). Therefore ground truth MUST be keyed by
# (seed, instance_id), never by instance_id alone, and predictions must be
# matched against the ground truth for their OWN "seed" field -- never
# pooled across manifests by instance_id, which could silently score a
# seed-1 prediction against seed-0's (different) ground truth if the IDs
# ever collided.


def _infer_manifest_seed(manifest_path: str) -> int:
    """Determine which data seed a manifest.jsonl belongs to.

    Authoritative source: build_meta.json (written by rendeq_edits.py
    --build) sitting next to manifest.jsonl, which records the exact
    --seed the build used. Falls back to parsing a trailing "_seed<N>" in
    the containing directory name (seed 0 has no suffix, e.g.
    rendeq_equiv_v1/) only if build_meta.json is missing or unreadable.
    Raises if neither source yields a seed -- silently guessing here is
    exactly the kind of mistake this fix exists to prevent.
    """
    manifest_dir = os.path.dirname(os.path.abspath(manifest_path))
    meta_path = os.path.join(manifest_dir, "build_meta.json")
    if os.path.isfile(meta_path):
        try:
            with open(meta_path, encoding="utf-8") as fh:
                meta = json.load(fh)
            if "seed" in meta:
                return int(meta["seed"])
        except (json.JSONDecodeError, OSError, ValueError, TypeError):
            pass

    base = os.path.basename(manifest_dir.rstrip("/"))
    m = re.search(r"_seed(\d+)$", base)
    if m:
        return int(m.group(1))
    if base == "rendeq_equiv_v1" or base.endswith("rendeq_equiv_v1"):
        return 0

    raise ValueError(
        f"Cannot determine data seed for manifest {manifest_path!r}: "
        f"no usable build_meta.json in {manifest_dir!r} and directory name "
        f"{base!r} has no _seed<N> suffix. Refusing to guess."
    )


def load_manifest_gt(manifest_path: str) -> Dict[str, Dict[str, Any]]:
    """Load the ground truth from a SINGLE manifest: {instance_id -> gt}.

    Kept for backward compatibility (single-seed callers, e.g. the
    _test_load_manifest_gt.py smoke check) and as the building block used
    by load_manifest_gt_multi(). This is the ONLY function that reads
    phi_answer/answer out of a manifest.jsonl.
    """
    gt: Dict[str, Dict[str, Any]] = {}
    with open(manifest_path, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            iid = rec["instance_id"]
            phi_map = {}
            for edit in rec.get("edits", []):
                phi_map[edit["edit_id"]] = {
                    "phi_answer": edit["phi_answer"],
                    "phi_type": edit["phi_type"],
                    "operator": edit["operator"],
                    "params": edit["params"],
                }
            gt[iid] = {
                "answer": rec["answer"]["value"],
                "answer_type": rec["answer"]["answer_type"],
                "family": rec["family"],
                "qtype": rec["question"]["qtype"],
                "edit_phi": phi_map,
            }
    return gt


def load_manifest_gt_multi(
    manifest_paths: List[str],
) -> Dict[Tuple[int, str], Dict[str, Any]]:
    """Load and merge ground truth across one-or-more per-seed manifests.

    Returns {(seed, instance_id) -> gt}. The seed for each manifest is
    determined by _infer_manifest_seed() (from build_meta.json, not by
    trusting caller ordering), so this is safe to call with manifests in
    any order and is the single correct implementation of "load ground
    truth across multiple seed-specific manifests" -- both
    rendequiv_score.py and build_per_seed_csv.py use this (the latter by
    importing it), so there is no second, divergent copy of this logic.

    Raises ValueError if the same seed is seen twice (e.g. the same
    manifest passed in twice by mistake) or if two manifests claim the
    same seed number, since that would silently make one seed's ground
    truth invisible.
    """
    merged: Dict[Tuple[int, str], Dict[str, Any]] = {}
    seen_seeds: Dict[int, str] = {}
    for path in manifest_paths:
        seed = _infer_manifest_seed(path)
        if seed in seen_seeds:
            raise ValueError(
                f"Both {seen_seeds[seed]!r} and {path!r} resolve to data "
                f"seed {seed} -- refusing to merge, this would silently "
                f"discard one manifest's ground truth. Check --manifest args."
            )
        seen_seeds[seed] = path
        single_gt = load_manifest_gt(path)
        for iid, gt_info in single_gt.items():
            merged[(seed, iid)] = gt_info
    return merged


# ======================================================================
# Prediction loader
# ======================================================================

def load_preds(pred_paths: List[str]) -> Dict[Tuple[int, str], List[Dict[str, Any]]]:
    """Load prediction records, grouped by (seed, instance_id).

    Keyed by the record's OWN "seed" field (written by rendequiv_infer.py
    --seed), not by instance_id alone -- this is what lets score_instance()
    be matched against the correct seed's manifest even if instance_ids
    were ever to collide across independent seed-builds (see the note
    above load_manifest_gt_multi()).
    """
    preds: Dict[Tuple[int, str], List[Dict[str, Any]]] = defaultdict(list)
    for path in pred_paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                preds[(int(rec["seed"]), rec["instance_id"])].append(rec)
    return preds


# ======================================================================
# Answer comparison
# ======================================================================

def answers_equal(a: str, b: str, answer_type: str) -> bool:
    """Check if two (possibly stringified) answers are equal.
    For numeric: relative tolerance NUMERIC_TOL.
    For categorical: case-insensitive strip comparison.
    """
    if a == UNPARSEABLE or b == UNPARSEABLE:
        return False
    if answer_type == "numeric":
        try:
            fa = float(str(a).replace(",", ""))
            fb = float(str(b).replace(",", ""))
            if abs(fb) < 1e-9:
                return abs(fa - fb) < 1e-9
            return abs(fa - fb) / abs(fb) <= NUMERIC_TOL
        except ValueError:
            return False
    else:
        return str(a).strip().lower() == str(b).strip().lower()


# ======================================================================
# Per-instance scoring
# ======================================================================

def score_instance(iid: str, gt: Dict[str, Any],
                   recs: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Compute all signals for one instance.

    ECS_per_edit: for each edit, does ŷ_g == phi_g(ŷ_base) within tolerance?
    ECS (overall): mean of ECS_per_edit across non-unparseable edits.
    REA: agreement rate across K invariance re-renderings.
    correct_base: is ŷ_base correct?
    """
    atype = gt["answer_type"]
    a_star = gt["answer"]

    # Separate ECS and invariance records
    ecs_recs = [r for r in recs if r.get("record_type") == "ecs"]
    inv_recs = [r for r in recs if r.get("record_type") == "invariance"]

    if not ecs_recs and not inv_recs:
        return None

    # Base answer: take from the base render record (style_idx == 0) in invariance,
    # or from the ecs records' base_parsed field (all should share the same base).
    # If both available, use inv_recs[0] (style_idx=0) as the canonical base.
    base_parsed = UNPARSEABLE
    base_lp = None
    for r in inv_recs:
        if r.get("style_idx", -1) == 0:
            base_parsed = r.get("base_parsed", UNPARSEABLE)
            base_lp = r.get("base_mean_logprob")
            break
    if base_parsed == UNPARSEABLE and ecs_recs:
        base_parsed = ecs_recs[0].get("base_parsed", UNPARSEABLE)
        base_lp = ecs_recs[0].get("base_mean_logprob")

    correct_base = answers_equal(base_parsed, str(a_star), atype) if base_parsed != UNPARSEABLE else False

    # REA: fraction of K re-renderings that agree with the base parsed answer
    if inv_recs:
        other_parsed = [
            r["base_parsed"] for r in inv_recs
            if r.get("style_idx", -1) != 0 and r["base_parsed"] != UNPARSEABLE
        ]
        if other_parsed and base_parsed != UNPARSEABLE:
            agree = [answers_equal(p, base_parsed, atype) for p in other_parsed]
            rea = float(np.mean(agree))
        else:
            rea = float("nan")
    else:
        rea = float("nan")

    # ECS per edit: does ŷ_g == phi_g(ŷ_base)?
    ecs_by_edit: Dict[str, float] = {}
    for r in ecs_recs:
        edit_id = r.get("edit_id")
        if not edit_id:
            continue
        edit_parsed = r.get("edit_parsed", UNPARSEABLE)
        phi_info = gt["edit_phi"].get(edit_id)
        if not phi_info:
            continue
        phi_answer = phi_info["phi_answer"]

        # phi_g(ŷ_base): we approximate this as phi_g(base_parsed) using the phi_answer
        # direction: is ŷ_g consistent with phi_answer applied to ŷ_base?
        # ECS(e) = 1 if answers_equal(ŷ_g, phi_g(ŷ_base)), 0 otherwise.
        # We compute phi_g(ŷ_base) directly from the edit's known phi_type and params.
        phi_g_of_base = apply_phi_g(
            base_parsed, phi_info["phi_type"], phi_info["params"], atype
        )
        if phi_g_of_base is None or phi_g_of_base == UNPARSEABLE:
            continue

        ecs_val = 1.0 if answers_equal(str(edit_parsed), str(phi_g_of_base), atype) else 0.0
        ecs_by_edit[edit_id] = ecs_val

    ecs_overall = float(np.mean(list(ecs_by_edit.values()))) if ecs_by_edit else float("nan")

    # ECS by algebraic type
    ecs_by_type: Dict[str, List[float]] = defaultdict(list)
    for edit_id, val in ecs_by_edit.items():
        phi_info = gt["edit_phi"].get(edit_id)
        if phi_info:
            ecs_by_type[phi_info["phi_type"]].append(val)
    ecs_mean_by_type = {t: float(np.mean(v)) for t, v in ecs_by_type.items()}

    # IBEM flag: high-confidence (REA >= threshold) but wrong
    ibem_flag = (not np.isnan(rea) and rea >= REA_THRESHOLD and not correct_base)

    return {
        "instance_id": iid,
        "family": gt["family"],
        "qtype": gt["qtype"],
        "answer_type": atype,
        "base_parsed": base_parsed,
        "correct_base": correct_base,
        "rea": rea,
        "ecs": ecs_overall,
        "ecs_by_edit": ecs_by_edit,
        "ecs_by_type": ecs_mean_by_type,
        "ibem_flag": ibem_flag,
        "base_mean_logprob": base_lp,
        "n_ecs_edits": len(ecs_by_edit),
        "n_inv_renderings": len(inv_recs),
    }


def apply_phi_g(base_val: str, phi_type: str, params: Dict[str, Any],
                answer_type: str) -> Optional[str]:
    """Apply the edit's answer-transform to the model's base answer.
    This is phi_g(ŷ_base) — used only for offline ECS computation.
    """
    if base_val == UNPARSEABLE:
        return UNPARSEABLE
    if phi_type == "identity":
        return base_val
    if phi_type == "multiplicative":
        c = float(params.get("c", 1.0))
        try:
            return str(round(float(base_val) * c, 4))
        except (ValueError, TypeError):
            return UNPARSEABLE
    if phi_type == "additive":
        # The effective delta for grouped/stacked bar is pre-stored in phi_answer
        # and we replicate it here via the per-instance eff_delta in params.
        # For simplicity: use the phi_answer directly (it's the correct answer after edit),
        # and compute phi_g(ŷ_base) as ŷ_base + eff_delta.
        # eff_delta may not be in params (only delta is stored); we recover it from
        # the ratio phi_answer / a_star * ... but we don't have a_star here.
        # Safe approach: store eff_delta in params at build time.
        eff_delta = float(params.get("eff_delta", params.get("delta", 0.0)))
        try:
            return str(round(float(base_val) + eff_delta, 4))
        except (ValueError, TypeError):
            return UNPARSEABLE
    if phi_type == "permutation":
        label_i = params.get("label_i", "")
        label_j = params.get("label_j", "")
        if str(base_val).strip().lower() == str(label_i).strip().lower():
            return label_j
        if str(base_val).strip().lower() == str(label_j).strip().lower():
            return label_i
        return base_val
    if phi_type == "ordinal":
        # answer changes from deleted_label -> runner_up
        runner_up = params.get("runner_up", "")
        return runner_up  # phi_g of any categorical answer = runner_up label
    return UNPARSEABLE


# ======================================================================
# Analysis functions
# ======================================================================

def e1_report(scored: List[Dict[str, Any]], bootstrap_n: int = 2000,
              seed: int = 0) -> Dict[str, Any]:
    """E1: ECS detection on the IBEM (systematic-error) subpopulation.
    IBEM = high-REA (>= 0.75) AND wrong.
    """
    ibem = [s for s in scored if s["ibem_flag"] and not np.isnan(s["ecs"])]
    non_ibem = [s for s in scored if not s["ibem_flag"] and not np.isnan(s["ecs"])]

    print(f"\n=== E1: ECS on IBEM (systematic-error) subpopulation ===")
    print(f"Total scored instances:   {len(scored)}")
    print(f"IBEM subpopulation:        {len(ibem)} "
          f"({100*len(ibem)/len(scored):.1f}%)")
    if not ibem:
        print("IBEM IS EMPTY — invariance blind spot not present in this dataset/model.")
        print("FLAG: investigate model accuracy and REA distribution.")
        return {"n_ibem": 0}

    # ECS flag rate on IBEM: how often is ECS < threshold (model is inconsistent = flagged)
    ibem_ecs = [s["ecs"] for s in ibem]
    ibem_flag_rate = float(np.mean([v < ECS_THRESHOLD for v in ibem_ecs]))
    flag_vals = np.array([float(v < ECS_THRESHOLD) for v in ibem_ecs])
    _, ci_lo, ci_hi = bootstrap_ci(flag_vals, stat=np.mean, n_boot=bootstrap_n, seed=seed)
    ci = (ci_lo, ci_hi)

    # Invariance / REA flag rate on IBEM (by construction = 0 since REA >= 0.75)
    ibem_rea = [s["rea"] for s in ibem]
    rea_flag_rate = float(np.mean([v < REA_THRESHOLD for v in ibem_rea]))

    # On non-IBEM (correct instances): what fraction does ECS (correctly) NOT flag?
    if non_ibem:
        non_ibem_ecs = [s["ecs"] for s in non_ibem]
        non_ibem_flag_rate = float(np.mean([v < ECS_THRESHOLD for v in non_ibem_ecs]))
    else:
        non_ibem_flag_rate = float("nan")

    print(f"\nOn IBEM subpopulation:")
    print(f"  REA flag rate (should be ~0 by def):  {rea_flag_rate:.3f}")
    print(f"  ECS flag rate (paper's claim):         {ibem_flag_rate:.3f}  "
          f"95% CI [{ci[0]:.3f}, {ci[1]:.3f}]")
    print(f"\nOn non-IBEM (correct) instances:")
    print(f"  ECS false-flag rate (FPR):             {non_ibem_flag_rate:.3f}")
    print(f"\nWIN condition: ECS flag rate >> REA flag rate on IBEM, CI excludes 0.")
    win = ibem_flag_rate > 0.1 and ci[0] > 0.01
    print(f"WIN: {'YES' if win else 'NO (reframe as controlled study)'}")

    return {
        "n_ibem": len(ibem), "n_non_ibem": len(non_ibem),
        "ibem_ecs_flag_rate": ibem_flag_rate,
        "ibem_rea_flag_rate": rea_flag_rate,
        "non_ibem_ecs_flag_rate": non_ibem_flag_rate,
        "ibem_ecs_ci": list(ci),
        "win": win,
    }


def e2_report(scored: List[Dict[str, Any]]) -> Dict[str, Any]:
    """E2: AUROC / risk-coverage — REA vs ECS vs combined, all instances."""
    valid = [s for s in scored
             if not np.isnan(s["rea"]) and not np.isnan(s["ecs"])
             and s["correct_base"] is not None]
    if not valid:
        print("\n=== E2: No valid instances with both REA and ECS ===")
        return {}

    correct = np.array([int(s["correct_base"]) for s in valid])
    rea_scores = np.array([s["rea"] for s in valid])
    ecs_scores = np.array([s["ecs"] for s in valid])
    combined = np.minimum(rea_scores, ecs_scores)

    def safe_auroc(s, c):
        try:
            return auroc(s, c)
        except Exception:
            return float("nan")

    auc_rea = safe_auroc(rea_scores, correct)
    auc_ecs = safe_auroc(ecs_scores, correct)
    auc_comb = safe_auroc(combined, correct)

    rc_rea = risk_coverage_auc(rea_scores, correct)
    rc_ecs = risk_coverage_auc(ecs_scores, correct)
    rc_comb = risk_coverage_auc(combined, correct)

    print(f"\n=== E2: AUROC / Risk-Coverage (N={len(valid)}) ===")
    print(f"{'Signal':<20} {'AUROC':>8} {'RC-AUC':>8}")
    print(f"{'REA (invariance)':<20} {auc_rea:>8.3f} {rc_rea:>8.3f}")
    print(f"{'ECS (equivariance)':<20} {auc_ecs:>8.3f} {rc_ecs:>8.3f}")
    print(f"{'Combined min(REA,ECS)':<20} {auc_comb:>8.3f} {rc_comb:>8.3f}")
    print(f"\nClaim: combined >= REA on both metrics.")

    return {
        "n_valid": len(valid),
        "auroc_rea": auc_rea, "auroc_ecs": auc_ecs, "auroc_combined": auc_comb,
        "rc_auc_rea": rc_rea, "rc_auc_ecs": rc_ecs, "rc_auc_combined": rc_comb,
    }


def e3_report(scored: List[Dict[str, Any]]) -> Dict[str, Any]:
    """E3: Detection by edit algebraic type. Tests Proposition 1 empirically."""
    print(f"\n=== E3: ECS Detection by Edit Algebraic Type (N={len(scored)}) ===")
    ibem = [s for s in scored if s["ibem_flag"]]
    if not ibem:
        print("IBEM is empty — skip E3.")
        return {}

    type_stats: Dict[str, Dict] = {}
    all_types = set()
    for s in ibem:
        all_types.update(s["ecs_by_type"].keys())

    for phi_type in sorted(all_types):
        vals = [s["ecs_by_type"][phi_type] for s in ibem if phi_type in s["ecs_by_type"]]
        if not vals:
            continue
        flag_rate = float(np.mean([v < ECS_THRESHOLD for v in vals]))
        type_stats[phi_type] = {
            "n": len(vals),
            "flag_rate": flag_rate,
            "mean_ecs": float(np.mean(vals)),
        }
        print(f"  {phi_type:<18} N={len(vals):4d}  flag_rate={flag_rate:.3f}  mean_ECS={np.mean(vals):.3f}")

    print(f"\nProposition 1: no single type catches all; diverse suite dominates any one.")
    return type_stats


def e4_report(scored: List[Dict[str, Any]], n_bins: int = 10) -> Dict[str, Any]:
    """E4: Reliability + ECE for REA vs combined, focusing on high-confidence region."""
    valid = [s for s in scored
             if not np.isnan(s["rea"]) and not np.isnan(s["ecs"])]
    if not valid:
        print("\n=== E4: No valid instances ===")
        return {}

    correct = np.array([int(s["correct_base"]) for s in valid])
    rea_s = np.array([s["rea"] for s in valid])
    ecs_s = np.array([s["ecs"] for s in valid])
    combined_s = np.minimum(rea_s, ecs_s)

    try:
        ece_rea, _ = ece(rea_s, correct, n_bins=n_bins)
        ece_comb, _ = ece(combined_s, correct, n_bins=n_bins)
    except Exception as ex:
        ece_rea = ece_comb = float("nan")

    print(f"\n=== E4: Calibration (N={len(valid)}) ===")
    print(f"ECE (REA):           {ece_rea:.4f}")
    print(f"ECE (combined):      {ece_comb:.4f}")
    print(f"Claim: combined ECE <= REA ECE (better calibrated).")

    # High-confidence region (REA >= 0.75)
    hi_conf = [s for s in valid if s["rea"] >= REA_THRESHOLD]
    if hi_conf:
        hc_correct = np.array([int(s["correct_base"]) for s in hi_conf])
        hc_rea = np.array([s["rea"] for s in hi_conf])
        hc_combined = np.minimum(np.array([s["rea"] for s in hi_conf]),
                                  np.array([s["ecs"] for s in hi_conf]))
        try:
            ece_rea_hc, _ = ece(hc_rea, hc_correct, n_bins=max(3, n_bins // 2))
            ece_comb_hc, _ = ece(hc_combined, hc_correct, n_bins=max(3, n_bins // 2))
        except Exception:
            ece_rea_hc = ece_comb_hc = float("nan")
        print(f"\nHigh-confidence region (REA >= 0.75, N={len(hi_conf)}):")
        print(f"ECE (REA):      {ece_rea_hc:.4f}")
        print(f"ECE (combined): {ece_comb_hc:.4f}")
        print(f"Accuracy in hi-conf region: {np.mean(hc_correct):.3f}")

    return {
        "ece_rea": ece_rea, "ece_combined": ece_comb,
        "n_valid": len(valid), "n_hi_conf": len(hi_conf) if hi_conf else 0,
    }


def e5_report(scored: List[Dict[str, Any]]) -> Dict[str, Any]:
    """E5: Sensitivity to |G| — how many edits are needed for reliable detection?"""
    ibem = [s for s in scored if s["ibem_flag"]]
    if not ibem:
        print("\n=== E5: IBEM is empty — skip ===")
        return {}

    # For each instance, collect per-edit ECS values
    all_edit_ids = set()
    for s in ibem:
        all_edit_ids.update(s["ecs_by_edit"].keys())
    n_max = len(all_edit_ids)

    print(f"\n=== E5: Sensitivity to |G| (IBEM N={len(ibem)}) ===")
    print(f"{'|G|':>5}  {'flag_rate':>12}  {'N_instances':>12}")

    results = {}
    for g_size in range(1, n_max + 1):
        flag_rates = []
        for s in ibem:
            edit_vals = list(s["ecs_by_edit"].values())
            if not edit_vals:
                continue
            # Use first g_size edits (ordered as they appear in the dict)
            subset = edit_vals[:g_size]
            ecs_sub = float(np.mean(subset))
            flag_rates.append(int(ecs_sub < ECS_THRESHOLD))
        if flag_rates:
            rate = float(np.mean(flag_rates))
            print(f"{g_size:>5}  {rate:>12.3f}  {len(flag_rates):>12}")
            results[g_size] = {"flag_rate": rate, "n": len(flag_rates)}

    print(f"\nClaim: flag rate saturates; marginal gain of edit {n_max} over {n_max-1} < 5%.")
    return results


# ======================================================================
# Main scoring pipeline
# ======================================================================

def run_scoring(
    manifest_paths: List[str],
    pred_paths: List[str],
    out_path: str,
    reports: List[str] = ("e1", "e2", "e3", "e4", "e5"),
    bootstrap_n: int = 2000,
    seed: int = 0,
):
    print(f"[score] Loading ground truth from {manifest_paths} ...")
    gt = load_manifest_gt_multi(manifest_paths)
    n_seeds_gt = len(set(k[0] for k in gt))
    print(f"[score] {len(gt)} instances with ground truth across {n_seeds_gt} data seed(s)")

    print(f"[score] Loading predictions from {pred_paths} ...")
    preds = load_preds(pred_paths)
    n_seeds_preds = len(set(k[0] for k in preds))
    print(f"[score] {len(preds)} instances with predictions across {n_seeds_preds} data seed(s)")

    print(f"[score] Scoring ...")
    scored = []
    n_skipped = 0
    for (data_seed, iid), gt_info in gt.items():
        recs = preds.get((data_seed, iid), [])
        if not recs:
            n_skipped += 1
            continue
        s = score_instance(iid, gt_info, recs)
        if s is not None:
            s["data_seed"] = data_seed
            scored.append(s)
        else:
            n_skipped += 1

    print(f"[score] Scored {len(scored)} instances ({n_skipped} skipped / no preds)")

    # Save scored records
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for s in scored:
            fh.write(json.dumps(s, default=str) + "\n")
    print(f"[score] Saved {len(scored)} scored records to {out_path}")

    # Summary stats
    n_correct = sum(1 for s in scored if s["correct_base"])
    acc = n_correct / len(scored) if scored else 0
    valid_rea = [s["rea"] for s in scored if not np.isnan(s["rea"])]
    valid_ecs = [s["ecs"] for s in scored if not np.isnan(s["ecs"])]
    n_ibem = sum(1 for s in scored if s["ibem_flag"])
    print(f"\n=== Summary ===")
    print(f"Accuracy (base render):  {acc:.3f}  ({n_correct}/{len(scored)})")
    if valid_rea:
        print(f"REA mean:                {np.mean(valid_rea):.3f}  "
              f"(N={len(valid_rea)}, >= 0.75: "
              f"{100*np.mean(np.array(valid_rea) >= REA_THRESHOLD):.1f}%)")
    if valid_ecs:
        print(f"ECS mean:                {np.mean(valid_ecs):.3f}  (N={len(valid_ecs)})")
    print(f"IBEM (high-REA + wrong): {n_ibem}  ({100*n_ibem/len(scored):.1f}%)")

    results = {"summary": {"n_scored": len(scored), "accuracy": acc,
                            "n_ibem": n_ibem, "ibem_rate": n_ibem/len(scored)}}

    # Run requested experiments
    report_fns = {
        "e1": lambda: e1_report(scored, bootstrap_n=bootstrap_n, seed=seed),
        "e2": lambda: e2_report(scored),
        "e3": lambda: e3_report(scored),
        "e4": lambda: e4_report(scored),
        "e5": lambda: e5_report(scored),
    }
    for key in reports:
        if key in report_fns:
            results[key] = report_fns[key]()

    # Save full results JSON
    results_path = out_path.replace(".jsonl", "_results.json")
    with open(results_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=str)
    print(f"\n[score] Full results saved to {results_path}")

    return results


# ======================================================================
# CLI
# ======================================================================

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Offline ECS scorer (3-ACL)")
    ap.add_argument("--manifest", required=True, nargs="+",
                    help="One or more REND-EQUIV manifest.jsonl paths -- one per "
                         "data seed referenced in --preds (e.g. rendeq_equiv_v1/"
                         "manifest.jsonl for seed 0, rendeq_equiv_v1_seed1/manifest.jsonl "
                         "for seed 1, ...). Each is a genuinely independent chart "
                         "dataset; ground truth is looked up per-prediction by that "
                         "prediction's own seed, matched against the manifest whose "
                         "build_meta.json records that same seed.")
    ap.add_argument("--preds", required=True, nargs="+",
                    help="One or more rendequiv_infer.py output JSONL files (multi-seed merge)")
    ap.add_argument("--out", required=True, help="Output scored JSONL path")
    ap.add_argument("--report", nargs="+", default=["e1"],
                    choices=["e1", "e2", "e3", "e4", "e5", "all"],
                    help="Which experiment reports to print (default: e1)")
    ap.add_argument("--bootstrap-n", type=int, default=2000,
                    help="Bootstrap samples for CI (default 2000)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    reports = ["e1", "e2", "e3", "e4", "e5"] if "all" in args.report else args.report

    run_scoring(
        manifest_paths=args.manifest,
        pred_paths=args.preds,
        out_path=args.out,
        reports=reports,
        bootstrap_n=args.bootstrap_n,
        seed=args.seed,
    )
