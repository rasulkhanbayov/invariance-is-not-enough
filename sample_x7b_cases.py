#!/usr/bin/env python3
"""
sample_x7b_cases.py
====================
Samples wrong-answer instances for X7(b): hand-labeling a systematic-error
population by algebraic error type (affine / permutation / other),
INDEPENDENT of REA, to fix the circularity RED_FLAGS.txt B13 and
EXPERIMENTS_AUDIT.txt X7(b) identify in the current IBEM definition
(REA >= 0.75 AND wrong -- itself an invariance-signal-based selection).

Samples proportionally across all three models from EVERY base-wrong
instance (not just REA-based IBEM), across all available seeds, and packages
each sampled case with everything needed to judge its error type by eye:
question text, correct answer, the model's wrong base answer, and its
answer under each edit operator (scale/offset/delete_max/swap_labels/zoom)
-- the edit-response pattern is often the clearest signal of error type
(e.g. an answer that shifts by exactly the offset amount is transparently
additive; an answer that never changes under any edit but differs from the
correct one in a way that tracks a specific other label is transparently a
permutation-type confusion).

Usage:
    python3 sample_x7b_cases.py --out x7b_sample.json \\
        --n-qwen7b 80 --n-qwen3b 70 --n-internvl2 50 --seed 0
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
from collections import defaultdict
from typing import Any, Dict, List

MODEL_CONFIG = {
    "qwen7b": {
        "csv": "results/e1_qwen7b_per_seed.csv",
        "manifests": ["rendeq_equiv_v1", "rendeq_equiv_v1_seed1", "rendeq_equiv_v1_seed2"],
        "preds_by_seed": {
            0: "results/e1_qwen7b_seed0.jsonl",
            1: "results/e1_qwen7b_seed1.jsonl",
            2: "results/e1_qwen7b_seed2.jsonl",
        },
        "display_name": "Qwen2.5-VL-7B",
    },
    "qwen3b": {
        "csv": "results/qwen3b_per_seed.csv",
        "manifests": ["rendeq_equiv_v1", "rendeq_equiv_v1_seed1", "rendeq_equiv_v1_seed2",
                      "rendeq_equiv_v1_seed3", "rendeq_equiv_v1_seed4"],
        "preds_by_seed": {i: f"results/qwen3b_seed{i}.jsonl" for i in range(5)},
        "display_name": "Qwen2.5-VL-3B",
    },
    "internvl2": {
        "csv": "results/internvl2_per_seed.csv",
        "manifests": ["rendeq_equiv_v1", "rendeq_equiv_v1_seed1", "rendeq_equiv_v1_seed2",
                      "rendeq_equiv_v1_seed3", "rendeq_equiv_v1_seed4"],
        "preds_by_seed": {i: f"results/internvl2_seed{i}.jsonl" for i in range(5)},
        "display_name": "InternVL2-8B",
    },
}


def load_manifest_gt(paths: List[str]) -> Dict[str, Dict[str, Any]]:
    gt = {}
    for path in paths:
        full = os.path.join(path, "manifest.jsonl")
        with open(full, encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                gt[rec["instance_id"]] = rec
    return gt


def load_ecs_records(pred_path: str) -> Dict[str, List[Dict[str, Any]]]:
    """instance_id -> list of ecs-type prediction records for that instance."""
    by_instance = defaultdict(list)
    with open(pred_path, encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            if rec.get("record_type") == "ecs":
                by_instance[rec["instance_id"]].append(rec)
    return by_instance


def sample_model(model_key: str, n: int, rng: random.Random, repo: str) -> List[Dict[str, Any]]:
    cfg = MODEL_CONFIG[model_key]
    csv_path = os.path.join(repo, cfg["csv"])
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    wrong_rows = [r for r in rows if r["correct"] == "0"]
    print(f"[{model_key}] {len(wrong_rows)} wrong-answer rows available "
          f"(pooled across seeds, independent of REA)")

    if len(wrong_rows) < n:
        print(f"[{model_key}] WARNING: only {len(wrong_rows)} available, "
              f"requested {n}. Sampling all of them.")
        n = len(wrong_rows)

    sampled = rng.sample(wrong_rows, n)

    manifest_paths = [os.path.join(repo, m) for m in cfg["manifests"]]
    gt = load_manifest_gt(manifest_paths)

    ecs_cache: Dict[int, Dict[str, List[Dict[str, Any]]]] = {}

    cases = []
    for row in sampled:
        iid = row["template_id"]
        seed = int(float(row["seed"]))
        if seed not in ecs_cache:
            pred_path = os.path.join(repo, cfg["preds_by_seed"][seed])
            ecs_cache[seed] = load_ecs_records(pred_path)
        ecs_recs = ecs_cache[seed].get(iid, [])
        gt_info = gt.get(iid)
        if gt_info is None:
            continue

        edits = []
        for r in ecs_recs:
            edits.append({
                "operator": r.get("edit_operator"),
                "phi_type": r.get("edit_phi_type"),
                "edit_params": r.get("edit_params"),
                "edit_image": r.get("edit_image"),
                "edit_raw": r.get("edit_raw"),
                "edit_parsed": r.get("edit_parsed"),
            })

        base_image = ecs_recs[0]["base_image"] if ecs_recs else gt_info["renderings"][0]["image"]
        base_raw = ecs_recs[0]["base_raw"] if ecs_recs else None

        cases.append({
            "case_id": f"{model_key}__{iid}__seed{seed}",
            "model": model_key,
            "model_display_name": cfg["display_name"],
            "instance_id": iid,
            "seed": seed,
            "family": gt_info["family"],
            "qtype": gt_info["question"]["qtype"],
            "question_text": gt_info["question"]["text"],
            "answer_type": gt_info["answer"]["answer_type"],
            "correct_answer": gt_info["answer"]["value"],
            "base_image": base_image,
            "base_raw": base_raw,
            "base_parsed": row["base_parsed"] if "base_parsed" in row else None,
            "rea": row["rea"],
            "edits": edits,
            "manifest_dir": next(m for m in cfg["manifests"]
                                 if os.path.exists(os.path.join(repo, m, "images", base_image))),
        })

    return cases


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-qwen7b", type=int, default=80)
    ap.add_argument("--n-qwen3b", type=int, default=70)
    ap.add_argument("--n-internvl2", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repo", default=os.path.dirname(os.path.abspath(__file__)))
    args = ap.parse_args()

    rng = random.Random(args.seed)

    all_cases = []
    all_cases += sample_model("qwen7b", args.n_qwen7b, rng, args.repo)
    all_cases += sample_model("qwen3b", args.n_qwen3b, rng, args.repo)
    all_cases += sample_model("internvl2", args.n_internvl2, rng, args.repo)

    rng.shuffle(all_cases)  # so labeling isn't done in model-blocked order

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(all_cases, f, indent=2, default=str)

    print(f"\nTotal cases sampled: {len(all_cases)}")
    from collections import Counter
    print("By model:", Counter(c["model"] for c in all_cases))
    print(f"Written to {args.out}")
