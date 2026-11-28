#!/usr/bin/env python3
"""
rendequiv_score_b9.py
======================
B9-specific offline scorer: swap_labels vs cyclic_relabel detection rate on
the SAME matched-pair instances (generator_build/results/b9_cyclic_relabel/
manifest.jsonl, built by rendeq_edits_b9.py).

WHY NOT rendequiv_score.py DIRECTLY (found during B9 implementation, not
assumed): rendequiv_score.py's apply_phi_g() 'permutation' branch is
hardcoded to params['label_i']/['label_j'] (the swap_labels contract) --

    if phi_type == "permutation":
        label_i = params.get("label_i", "")
        label_j = params.get("label_j", "")
        ...

edit_cyclic_relabel (rendeq_edits_b9.py) stores its answer-transform as
params['phi_map'] (an OLD-label -> NEW-label dict for all m labels), not
label_i/label_j -- there is no pair of "the two swapped labels" for an
m-cycle. Calling the shared apply_phi_g on a cyclic_relabel edit record
would silently look up label_i="" / label_j="" (both absent), match
neither, and fall through to `return base_val` (identity) for EVERY
cyclic-relabel record -- a silent wrong-answer bug, not a crash. Also,
rendequiv_score.py's e3_report groups ECS by `phi_type` ("permutation" for
BOTH operators), which would pool swap_labels and cyclic_relabel into one
number instead of the paired comparison B9 needs.

This module reuses rendequiv_score.py's loaders (load_manifest_gt,
load_preds, answers_equal) UNMODIFIED (imported, not copied) and adds:
  - apply_phi_g_b9(): dispatches on `operator` (not just phi_type), with a
    correct cyclic_relabel branch using phi_map.
  - score_b9(): per-instance, per-operator detection using the SAME
    correct_base/REA/IBEM gate as rendequiv_score.py (REA >= 0.75 AND base
    wrong), so the systematic-error population definition is identical to
    the paper's existing IBEM definition -- just applied to this smaller,
    m=6-only, matched-pair dataset instead of the full 300/family build.

Usage:
    python rendequiv_score_b9.py \\
        --manifest generator_build/results/b9_cyclic_relabel/manifest.jsonl \\
        --preds    generator_build/results/b9_cyclic_qwen7b_seed0.jsonl \\
        --out      generator_build/results/b9_cyclic_qwen7b_seed0_scored_b9.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rendequiv_score import (
    load_manifest_gt, load_preds, answers_equal, UNPARSEABLE,
    REA_THRESHOLD, ECS_THRESHOLD,
)
from rendequiv_metrics import bootstrap_ci


def apply_phi_g_b9(base_val: str, operator: str, phi_type: str,
                    params: Dict[str, Any]) -> Optional[str]:
    """Correct phi_g(base_val) dispatch for THIS dataset's two operators.

    swap_labels: identical semantics/params to rendequiv_score.py's
    apply_phi_g (label_i/label_j) -- kept in lockstep on purpose, this is
    not a redefinition, just inlined so this file has no silent dependency
    on the shared function's 'permutation' branch changing under it.

    cyclic_relabel: uses params['phi_map'] (old_label -> new_label for every
    label in the m-cycle), built exactly as rendeq_edits_b9.py::
    edit_cyclic_relabel constructs it: phi_map[old_labels[k]] = new_labels[k].
    """
    if base_val == UNPARSEABLE:
        return UNPARSEABLE
    if operator == "swap_labels":
        label_i = params.get("label_i", "")
        label_j = params.get("label_j", "")
        bv = str(base_val).strip().lower()
        if bv == str(label_i).strip().lower():
            return label_j
        if bv == str(label_j).strip().lower():
            return label_i
        return base_val
    if operator == "cyclic_relabel":
        phi_map = params.get("phi_map", {})
        # case-insensitive match against phi_map keys, mirroring swap's
        # case-insensitive label_i/label_j comparison above
        bv = str(base_val).strip().lower()
        for k, v in phi_map.items():
            if str(k).strip().lower() == bv:
                return v
        return base_val
    return UNPARSEABLE


def score_b9(manifest_path: str, pred_paths: List[str]) -> List[Dict[str, Any]]:
    gt = load_manifest_gt(manifest_path)
    preds = load_preds(pred_paths)  # keyed by (seed, instance_id)

    scored = []
    for (seed, iid), recs in preds.items():
        if iid not in gt:
            continue
        gt_info = gt[iid]
        atype = gt_info["answer_type"]
        a_star = gt_info["answer"]

        ecs_recs = [r for r in recs if r.get("record_type") == "ecs"]
        inv_recs = [r for r in recs if r.get("record_type") == "invariance"]
        if not ecs_recs and not inv_recs:
            continue

        base_parsed = UNPARSEABLE
        for r in inv_recs:
            if r.get("style_idx", -1) == 0:
                base_parsed = r.get("base_parsed", UNPARSEABLE)
                break
        if base_parsed == UNPARSEABLE and ecs_recs:
            base_parsed = ecs_recs[0].get("base_parsed", UNPARSEABLE)

        correct_base = (answers_equal(base_parsed, str(a_star), atype)
                         if base_parsed != UNPARSEABLE else False)

        if inv_recs:
            other_parsed = [r["base_parsed"] for r in inv_recs
                             if r.get("style_idx", -1) != 0
                             and r["base_parsed"] != UNPARSEABLE]
            if other_parsed and base_parsed != UNPARSEABLE:
                rea = float(np.mean([answers_equal(p, base_parsed, atype) for p in other_parsed]))
            else:
                rea = float("nan")
        else:
            rea = float("nan")

        ibem_flag = (not np.isnan(rea) and rea >= REA_THRESHOLD and not correct_base)

        # per-operator ECS (should be exactly one swap_labels + one
        # cyclic_relabel record per instance in this dataset)
        ecs_by_operator: Dict[str, float] = {}
        for r in ecs_recs:
            edit_id = r.get("edit_id")
            operator = r.get("edit_operator")
            phi_info = gt_info["edit_phi"].get(edit_id)
            if not phi_info:
                continue
            phi_g_of_base = apply_phi_g_b9(base_parsed, operator,
                                            phi_info["phi_type"], phi_info["params"])
            if phi_g_of_base is None or phi_g_of_base == UNPARSEABLE:
                continue
            edit_parsed = r.get("edit_parsed", UNPARSEABLE)
            ecs_val = 1.0 if answers_equal(str(edit_parsed), str(phi_g_of_base), atype) else 0.0
            ecs_by_operator[operator] = ecs_val

        scored.append({
            "instance_id": iid, "seed": seed,
            "family": gt_info["family"], "qtype": gt_info["qtype"],
            "base_parsed": base_parsed, "correct_base": correct_base,
            "rea": rea, "ibem_flag": ibem_flag,
            "ecs_by_operator": ecs_by_operator,
        })
    return scored


def report_b9(scored: List[Dict[str, Any]], bootstrap_n: int = 2000, seed: int = 0) -> Dict[str, Any]:
    print(f"\n=== B9: swap_labels vs cyclic_relabel on m=6 label-permutation instances ===")
    print(f"Total scored instances: {len(scored)}")

    n_ibem = sum(1 for s in scored if s["ibem_flag"])
    print(f"IBEM (systematic-error) subpopulation: {n_ibem} "
          f"({100*n_ibem/len(scored):.1f}%)" if scored else "N/A")

    def _flag_rate_for(op: str, population: List[Dict[str, Any]]):
        vals = [s["ecs_by_operator"][op] for s in population if op in s["ecs_by_operator"]]
        if not vals:
            return None, 0, (float("nan"), float("nan"))
        flags = np.array([float(v < ECS_THRESHOLD) for v in vals])
        rate = float(np.mean(flags))
        if len(flags) >= 2:
            _, lo, hi = bootstrap_ci(flags, stat=np.mean, n_boot=bootstrap_n, seed=seed)
        else:
            lo, hi = float("nan"), float("nan")
        return rate, len(vals), (lo, hi)

    results: Dict[str, Any] = {"n_scored": len(scored), "n_ibem": n_ibem}

    for label, population in [
        ("IBEM (systematic-error) subpopulation", [s for s in scored if s["ibem_flag"]]),
        ("ALL scored instances (reduced form, no IBEM gate)", scored),
    ]:
        print(f"\n--- Population: {label} (N={len(population)}) ---")
        pop_result = {}
        for op in ("swap_labels", "cyclic_relabel"):
            rate, n, (lo, hi) = _flag_rate_for(op, population)
            if rate is None:
                print(f"  {op:16s}: no scored edits")
                pop_result[op] = None
                continue
            print(f"  {op:16s}: flag_rate={rate:.3f}  n={n:4d}  95% CI [{lo:.3f}, {hi:.3f}]")
            pop_result[op] = {"flag_rate": rate, "n": n, "ci": [lo, hi]}
        results[label] = pop_result

        # matched-pair: instances where BOTH operators have a scored edit
        matched = [s for s in population
                   if "swap_labels" in s["ecs_by_operator"] and "cyclic_relabel" in s["ecs_by_operator"]]
        if matched:
            swap_flag = np.array([float(s["ecs_by_operator"]["swap_labels"] < ECS_THRESHOLD) for s in matched])
            cyc_flag = np.array([float(s["ecs_by_operator"]["cyclic_relabel"] < ECS_THRESHOLD) for s in matched])
            print(f"  matched-pair N={len(matched)}: "
                  f"swap flags {int(swap_flag.sum())}/{len(matched)}, "
                  f"cyclic flags {int(cyc_flag.sum())}/{len(matched)}, "
                  f"cyclic-only flags {int(((cyc_flag==1)&(swap_flag==0)).sum())}, "
                  f"swap-only flags {int(((swap_flag==1)&(cyc_flag==0)).sum())}")
            results[label + " [matched]"] = {
                "n_matched": len(matched),
                "swap_flags": int(swap_flag.sum()),
                "cyclic_flags": int(cyc_flag.sum()),
                "cyclic_only_flags": int(((cyc_flag == 1) & (swap_flag == 0)).sum()),
                "swap_only_flags": int(((swap_flag == 1) & (cyc_flag == 0)).sum()),
            }

    print("\nPrediction under test (Corollary 5 / cor:design): cyclic_relabel flag_rate "
          "> swap_labels flag_rate on the IBEM population (label-confusion errors the "
          "swap can structurally never see, per Prop. perm's 2(m-2)!-vs-m centralizer argument).")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="B9 scorer: swap_labels vs cyclic_relabel")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--preds", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bootstrap-n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    scored = score_b9(args.manifest, args.preds)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        for s in scored:
            fh.write(json.dumps(s, default=str) + "\n")
    print(f"[score_b9] Saved {len(scored)} scored records to {args.out}")

    results = report_b9(scored, bootstrap_n=args.bootstrap_n, seed=args.seed)
    results_path = args.out.replace(".jsonl", "_results.json")
    with open(results_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, default=str)
    print(f"[score_b9] Full results saved to {results_path}")
