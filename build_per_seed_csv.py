#!/usr/bin/env python3
"""
build_per_seed_csv.py
======================
Converts raw per-seed prediction JSONL (rendequiv_infer.py output) into the
per-(instance, seed) CSV schema run_missing_experiments.py (version2 bundle)
expects:

    template_id, seed, family, question_type, correct, rea, ecs, logprob,
    sc_rate, correct_edit_<op>, resid_<op>, applies_<op>

This does NOT reimplement REA/ECS scoring logic from scratch -- it imports
and reuses rendequiv_score.py's own score_instance()/apply_phi_g()/
answers_equal() so the per-seed numbers here are computed by the exact same
code already validated against the pooled multi-seed scoring we ran
earlier. The only new logic is (a) doing this PER SEED instead of pooled
across seeds, since run_missing_experiments.py's clustered bootstrap needs
one row per (instance, seed), and (b) reshaping the result into flat CSV
columns including per-operator correct_edit_<op> and resid_<op>.

Ground truth loading also reuses rendequiv_score.py's
load_manifest_gt_multi(), which merges one-or-more per-seed
manifest.jsonl files keyed by (seed, instance_id) -- NOT by instance_id
alone, since instance_id (assigned in rendeq_generator.py::make_instance
from a per-build RNG stream) is not guaranteed globally unique across
independent --seed data builds. There is intentionally only ONE
implementation of "load ground truth across multiple seed-specific
manifests" (in rendequiv_score.py); this file does not maintain its own
copy.

sc_rate (self-consistency) is NOT available: the actual GPU-cluster runs never
performed K=8 resampling at T=0.7 (that is a separate, not-yet-run baseline
per RED_FLAGS.txt B11/M2). This column is written as empty/NA throughout,
which run_missing_experiments.py's b2_matched_fpr() handles by skipping the
self-consistency row rather than crashing (see its `col(rows, "sc_rate")`
returning None when absent... actually it IS present as a header here since
this converter always writes it, so it will contain empty strings which
`col()` maps to np.nan -- this is intentional so the CSV is self-documenting
about what is and is not available, rather than silently omitting the column).

Usage:
    python3 build_per_seed_csv.py \\
        --manifest rendeq_equiv_v1/manifest.jsonl rendeq_equiv_v1_seed1/manifest.jsonl \\
                   rendeq_equiv_v1_seed2/manifest.jsonl \\
        --model-name qwen7b \\
        --preds results/e1_qwen7b_seed0.jsonl results/e1_qwen7b_seed1.jsonl results/e1_qwen7b_seed2.jsonl \\
        --out results/e1_qwen7b_per_seed.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from typing import Any, Dict, List

from rendequiv_score import (
    load_manifest_gt_multi, score_instance, apply_phi_g, answers_equal, UNPARSEABLE,
)


def load_preds_by_seed(pred_paths: List[str]) -> Dict[float, Dict[str, List[Dict[str, Any]]]]:
    """Group prediction records by (seed -> instance_id -> [records]).

    Mirrors rendequiv_score.py's load_preds() but keeps seeds separate
    instead of merging everything into one instance_id -> records dict,
    since that pooled view is exactly what discards the per-seed structure
    run_missing_experiments.py's clustering needs.
    """
    by_seed: Dict[float, Dict[str, List[Dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for path in pred_paths:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                by_seed[rec["seed"]][rec["instance_id"]].append(rec)
    return by_seed


def build_rows(manifest_paths: List[str], pred_paths: List[str]) -> List[Dict[str, Any]]:
    # Keyed by (seed, instance_id) -- NOT instance_id alone -- because
    # instance_id is not guaranteed globally unique across independent
    # per-seed --build runs (see rendequiv_score.py's load_manifest_gt_multi
    # docstring). This is the single shared implementation of that lookup;
    # do not reintroduce a second, single-manifest load_manifest_gt() call
    # here even for the common single-seed case.
    gt = load_manifest_gt_multi(manifest_paths)
    by_seed = load_preds_by_seed(pred_paths)

    all_ops: set = set()
    for seed_recs in by_seed.values():
        for recs in seed_recs.values():
            for r in recs:
                if r.get("record_type") == "ecs" and r.get("edit_operator"):
                    all_ops.add(r["edit_operator"])
    all_ops = sorted(all_ops)

    rows = []
    for seed, instances in sorted(by_seed.items()):
        for iid, recs in instances.items():
            gt_info = gt.get((int(seed), iid))
            if gt_info is None:
                continue
            scored = score_instance(iid, gt_info, recs)
            if scored is None:
                continue

            row: Dict[str, Any] = {
                "template_id": iid,
                "seed": seed,
                "family": scored["family"],
                "question_type": scored["qtype"],
                "correct": int(scored["correct_base"]),
                "rea": scored["rea"],
                "ecs": scored["ecs"],
                "logprob": scored["base_mean_logprob"],
                "sc_rate": "",  # not available -- see module docstring
            }

            ecs_recs = [r for r in recs if r.get("record_type") == "ecs"]
            atype = gt_info["answer_type"]
            base_parsed = scored["base_parsed"]

            for op in all_ops:
                op_recs = [r for r in ecs_recs if r.get("edit_operator") == op]
                if not op_recs:
                    row[f"applies_{op}"] = 0
                    row[f"correct_edit_{op}"] = ""
                    row[f"resid_{op}"] = ""
                    continue
                row[f"applies_{op}"] = 1
                r = op_recs[0]
                edit_id = r.get("edit_id")
                edit_parsed = r.get("edit_parsed", UNPARSEABLE)
                phi_info = gt_info["edit_phi"].get(edit_id)

                # correct_edit_<op>: is the EDITED render's answer correct
                # against the edit's OWN ground-truth phi_answer (the true
                # post-edit correct answer, i.e. a genuine correctness check,
                # not the label-free ECS residual check).
                if phi_info is not None and edit_parsed != UNPARSEABLE:
                    correct_edit = answers_equal(str(edit_parsed),
                                                 str(phi_info["phi_answer"]), atype)
                    row[f"correct_edit_{op}"] = int(correct_edit)
                else:
                    row[f"correct_edit_{op}"] = ""

                # resid_<op>: 1 if this edit produced a DETECTABLE residual,
                # i.e. ECS for this specific edit was 0 (edited answer did
                # NOT match phi_g(base_answer)) -- same definition
                # score_instance() already uses for ecs_by_edit.
                if edit_id in scored["ecs_by_edit"]:
                    row[f"resid_{op}"] = int(scored["ecs_by_edit"][edit_id] == 0.0)
                else:
                    row[f"resid_{op}"] = ""

            rows.append(row)

    return rows, all_ops


def write_csv(rows: List[Dict[str, Any]], all_ops: List[str], out_path: str) -> None:
    fieldnames = ["template_id", "seed", "family", "question_type", "correct",
                  "rea", "ecs", "logprob", "sc_rate"]
    for op in all_ops:
        fieldnames += [f"applies_{op}", f"correct_edit_{op}", f"resid_{op}"]

    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True, nargs="+",
                    help="One or more REND-EQUIV manifest.jsonl paths -- one per "
                         "data seed referenced in --preds (see rendequiv_score.py "
                         "--manifest help for details).")
    ap.add_argument("--preds", required=True, nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-name", default="")
    args = ap.parse_args()

    rows, all_ops = build_rows(args.manifest, args.preds)
    if not rows:
        sys.exit("no rows produced -- check manifest/preds paths")
    write_csv(rows, all_ops, args.out)
    print(f"[build_per_seed_csv] {args.model_name}: wrote {len(rows)} rows "
          f"({len(set(r['seed'] for r in rows))} seeds, "
          f"{len(set(r['template_id'] for r in rows))} unique templates) "
          f"-> {args.out}")
    print(f"[build_per_seed_csv] operators found: {all_ops}")
