#!/usr/bin/env python3
"""
chartqa_pilot_offset.py
========================
Second-edit-type extension of the real-figure pilot (chartqa_pilot.py),
run for the EACL 2027 rebuttal in response to Reviewer mUMT's W5: the
original ChartQA pilot tests only a single multiplicative (x2 scale) edit,
so it cannot show whether the scale-vs-offset non-significance finding
(Table 1, Section 6 of the paper) also holds on real, non-synthetic
figures rather than only on REND-EQUIV's synthetic charts.

This driver reuses chartqa_pilot.py's extraction, re-plotting, parsing,
and tolerance-matching helpers UNCHANGED (imported, not reimplemented) so
the two pilots share identical extraction quality and scoring semantics;
only the edit itself and its answer-transform differ.

WHY A SEPARATE SCRIPT RATHER THAN EXTENDING run_pilot() IN PLACE: the
original chartqa_pilot.py produced the numbers already reported in the
paper's Appendix (Real-figure pilot); editing it in place risks silently
changing that pipeline's behavior or provenance. This script is a
standalone driver that shares its helpers by import, so the original
pilot's code path and output are untouched.

THE OFFSET-DELTA PROBLEM AND HOW IT IS RESOLVED HERE:
REND-EQUIV's own edit_offset() (rendeq_edits.py) uses a small FIXED delta
(10.0), appropriate because REND-EQUIV's synthetic data generator controls
the value range across all instances. Real ChartQA values span roughly
-74 to 150 million in this pilot's own extracted sample (median 34, mean
~137,000, dominated by a few huge-magnitude charts) -- a fixed +10 would
be far below the 5% relative-tolerance noise floor on large-magnitude
charts and could dominate on small-magnitude ones. This driver instead
uses a PER-CHART RELATIVE delta: delta = 0.10 * mean(extracted_values),
i.e. an offset sized at 10% of that specific chart's own value scale,
computed from the extracted data (known before any model is queried,
exactly as REND-EQUIV fixes its own delta before inference). This mirrors
the existing scale edit's design (a fixed multiplicative factor scales
naturally with any magnitude); an additive edit has no such
magnitude-free choice, so this driver makes the relative-sizing choice
explicit rather than reusing REND-EQUIV's synthetic-data constant
unmodified, which would silently under- or over-power the edit here.

Same scope restriction as the x2 scale pilot and as edit_offset() itself:
only numeric, value-read-style ChartQA questions are in scope (categorical
questions and, additionally here, questions whose answer is a computed
difference between two values -- for which an additive shift to all
values cancels by construction, matching rendeq_edits.py's own
"difference: offset cancels" branch -- are recorded with an explicit
skip status, not silently dropped or forced through).

Usage:
    python3 chartqa_pilot_offset.py --n 300 --seed 0 \\
        --api-key-file "./.env" \\
        --out chartqa_pilot_offset_n300.jsonl
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from openrouter_engine import OpenRouterEngine
from chartqa_pilot import (
    EXTRACTION_MODEL,
    EVALUATED_MODELS,
    VALUE_READ_PROMPT,
    extract_table,
    replot_bar,
    parse_numeric_answer,
    numeric_close,
    chartqa_label_numeric,
    UNPARSEABLE,
)

DELTA_FRACTION = 0.10  # offset = 10% of this chart's own mean extracted value


def _is_difference_style_query(query: str) -> bool:
    """Heuristic scope filter matching rendeq_edits.py's own 'difference:
    offset cancels' branch: a query asking for a DIFFERENCE between two
    plotted values is unaffected by a uniform additive shift (the delta
    cancels), so ECS under this edit carries no signal for such questions,
    exactly as edit_offset() returns phi_g=identity (eff_delta=0) for
    qtype='arithmetic', op='difference' rather than treating it as a
    detectable case. ChartQA has no qtype field, so this is a keyword
    heuristic over the free-form question text; it is intentionally
    conservative (a query it misses simply keeps eff_delta as computed,
    which is the correct behavior for a true value-read/sum/mean question
    and only wrong -- silently uninformative, not wrong in sign -- for a
    missed difference-style question).
    """
    q = query.lower()
    return any(kw in q for kw in (
        "difference", "how much more", "how much less", "how much greater",
        "how much smaller", "gap between", "margin between",
    ))


def run_pilot_offset(n: int, seed: int, api_key_file: str, out_path: str,
                      img_dir: str, snapshot_note: str) -> Dict[str, Any]:
    from datasets import load_dataset

    os.makedirs(img_dir, exist_ok=True)
    print(f"[pilot-offset] loading ChartQA test split ...")
    ds = load_dataset("HuggingFaceM4/ChartQA", split="test")
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ds), size=min(n, len(ds)), replace=False)

    extraction_engine = OpenRouterEngine(EXTRACTION_MODEL, api_key_file=api_key_file)
    eval_engines = {
        name: OpenRouterEngine(model_id, api_key_file=api_key_file)
        for name, model_id in EVALUATED_MODELS.items()
    }

    run_meta = {
        "run_timestamp_utc": datetime.datetime.utcnow().isoformat() + "Z",
        "extraction_model": EXTRACTION_MODEL,
        "evaluated_models": EVALUATED_MODELS,
        "edit_type": "offset",
        "delta_fraction": DELTA_FRACTION,
        "delta_rule": "delta = delta_fraction * mean(extracted_values), per-instance",
        "n_sampled": int(len(idx)),
        "seed": seed,
        "snapshot_note": snapshot_note,
    }

    rows = []
    n_extraction_ok = 0
    n_extraction_failed = 0
    n_skipped_categorical = 0
    n_skipped_difference_style = 0
    dropped_records = []

    with open(out_path, "w", encoding="utf-8") as out_fh:
        for pos, i in enumerate(idx):
            ex = ds[int(i)]
            image = ex["image"]
            query = ex["query"]
            gt_numeric = chartqa_label_numeric(ex.get("label"))

            if gt_numeric is None:
                n_skipped_categorical += 1
                out_fh.write(json.dumps({
                    "chartqa_index": int(i), "status": "skipped_categorical",
                    "query": query, "gt_label": ex.get("label"),
                }) + "\n")
                continue

            if _is_difference_style_query(query):
                n_skipped_difference_style += 1
                out_fh.write(json.dumps({
                    "chartqa_index": int(i), "status": "skipped_difference_style",
                    "query": query, "gt_label": ex.get("label"),
                }) + "\n")
                continue

            base_img_path = os.path.join(img_dir, f"chartqa_{i}_orig.png")
            image.convert("RGB").save(base_img_path)

            extracted, extraction_raw = extract_table(extraction_engine, base_img_path)

            if extracted is None:
                n_extraction_failed += 1
                dropped_records.append({
                    "chartqa_index": int(i),
                    "query": query,
                    "gt_label": ex.get("label"),
                    "extraction_raw": extraction_raw,
                })
                out_fh.write(json.dumps({
                    "chartqa_index": int(i), "status": "extraction_failed",
                    "query": query, "gt_label": ex.get("label"),
                    "extraction_raw": extraction_raw,
                }) + "\n")
                continue

            n_extraction_ok += 1
            labels, values = extracted["labels"], extracted["values"]

            base_replot_path = os.path.join(img_dir, f"chartqa_{i}_base_replot.png")
            replot_bar(labels, values, base_replot_path)

            # Per-chart relative delta, fixed BEFORE any model is queried
            # (mirrors REND-EQUIV's own generator, which fixes delta from
            # the data at generation time, never from a model's answer).
            mean_val = float(np.mean(values))
            delta = DELTA_FRACTION * mean_val
            edited_values = [round(v + delta, 4) for v in values]
            edited_replot_path = os.path.join(img_dir, f"chartqa_{i}_offset_replot.png")
            replot_bar(labels, edited_values, edited_replot_path)

            prompt = VALUE_READ_PROMPT.format(question=query)

            for model_name, engine in eval_engines.items():
                try:
                    base_raw, base_lp = engine.generate_one(prompt, base_replot_path,
                                                            temperature=0.0,
                                                            max_new_tokens=256)
                except Exception as exc:
                    base_raw, base_lp = f"__API_ERROR__: {exc}", None
                base_parsed = parse_numeric_answer(base_raw)

                try:
                    edit_raw, edit_lp = engine.generate_one(prompt, edited_replot_path,
                                                            temperature=0.0,
                                                            max_new_tokens=256)
                except Exception as exc:
                    edit_raw, edit_lp = f"__API_ERROR__: {exc}", None
                edit_parsed = parse_numeric_answer(edit_raw)

                # ECS: label-free, references the model's OWN base answer.
                # phi_g(base) = base + delta, where delta is the SAME
                # per-chart value fixed above (not re-derived from the
                # model's answer).
                if base_parsed != UNPARSEABLE and edit_parsed != UNPARSEABLE:
                    try:
                        phi_of_base = str(round(float(base_parsed) + delta, 4))
                        ecs = 1.0 if numeric_close(edit_parsed, phi_of_base) else 0.0
                    except ValueError:
                        ecs = None
                else:
                    ecs = None

                correct_base = (
                    numeric_close(base_parsed, str(gt_numeric))
                    if base_parsed != UNPARSEABLE and gt_numeric is not None else None
                )

                row = {
                    "chartqa_index": int(i),
                    "status": "ok",
                    "model": model_name,
                    "query": query,
                    "extraction_raw": extraction_raw,
                    "extracted_labels": labels,
                    "extracted_values": values,
                    "gt_label": ex.get("label"),
                    "gt_numeric": gt_numeric,
                    "base_raw": base_raw,
                    "base_parsed": base_parsed,
                    "base_mean_logprob": base_lp,
                    "edit_raw": edit_raw,
                    "edit_parsed": edit_parsed,
                    "edit_mean_logprob": edit_lp,
                    "phi_type": "additive",
                    "delta": delta,
                    "mean_extracted_value": mean_val,
                    "ecs": ecs,
                    "correct_base": correct_base,
                }
                rows.append(row)
                out_fh.write(json.dumps(row, default=str) + "\n")

            if (pos + 1) % 10 == 0:
                print(f"[pilot-offset] {pos+1}/{len(idx)} sampled | "
                      f"extraction ok={n_extraction_ok} failed={n_extraction_failed}")

    n_in_scope = n_extraction_ok + n_extraction_failed
    n_sampled_total = n_in_scope + n_skipped_categorical + n_skipped_difference_style
    extraction_rate = n_extraction_ok / n_in_scope if n_in_scope else 0.0

    summary: Dict[str, Any] = {
        **run_meta,
        "n_sampled_total": n_sampled_total,
        "n_skipped_categorical": n_skipped_categorical,
        "n_skipped_difference_style": n_skipped_difference_style,
        "n_in_scope_numeric": n_in_scope,
        "n_extraction_ok": n_extraction_ok,
        "n_extraction_failed": n_extraction_failed,
        "extraction_success_rate": extraction_rate,
    }

    print(f"\n{'='*70}\nPILOT-OFFSET SUMMARY\n{'='*70}")
    print(f"Sampled: {n_sampled_total}  Skipped (categorical): {n_skipped_categorical}  "
          f"Skipped (difference-style): {n_skipped_difference_style}  "
          f"In-scope (numeric): {n_in_scope}")
    print(f"Extraction OK: {n_extraction_ok} ({extraction_rate:.1%} of in-scope) "
          f"Failed: {n_extraction_failed}")

    for model_name in EVALUATED_MODELS:
        model_rows = [r for r in rows if r["model"] == model_name]
        n_m = len(model_rows)
        ecs_vals = [r["ecs"] for r in model_rows if r["ecs"] is not None]
        correct_vals = [r["correct_base"] for r in model_rows if r["correct_base"] is not None]
        acc = float(np.mean(correct_vals)) if correct_vals else float("nan")
        ecs_fail_rate = float(np.mean([v == 0.0 for v in ecs_vals])) if ecs_vals else float("nan")
        print(f"\n{model_name}: N={n_m}  base accuracy={acc:.3f} "
              f"(n_scored={len(correct_vals)})  ECS-inconsistent rate="
              f"{ecs_fail_rate:.3f} (n_scored={len(ecs_vals)})")
        summary[model_name] = {
            "n": n_m, "accuracy": acc, "n_accuracy_scored": len(correct_vals),
            "ecs_inconsistent_rate": ecs_fail_rate, "n_ecs_scored": len(ecs_vals),
        }

    print(f"\n--- Dropped (extraction-failed) population, N={len(dropped_records)} ---")
    dropped_gt = [chartqa_label_numeric(d["gt_label"]) for d in dropped_records]
    dropped_gt = [g for g in dropped_gt if g is not None]
    summary["dropped_population"] = {
        "n_dropped": len(dropped_records),
        "n_dropped_with_parseable_gt": len(dropped_gt),
        "note": ("Dropped instances never reached the evaluated models (extraction "
                 "failed upstream), so no base/edit answers or accuracy exist for "
                 "them; reported for the same reason as the x2 scale pilot's "
                 "identical block."),
    }
    summary["known_scope_caveat"] = (
        f"The offset edit's phi_g = base_answer + delta uses "
        f"delta = {DELTA_FRACTION:.0%} of the chart's own mean extracted value, "
        "fixed per-instance before any model is queried, because ChartQA charts "
        "span roughly 6 orders of magnitude in this sample (min -74, max "
        "1.5e8) and REND-EQUIV's fixed delta=10 (calibrated to its own "
        "synthetic data's controlled range) would be uninformative on most "
        "real charts. As with the x2 scale pilot, some numeric ChartQA "
        "questions ask for a count or a derived quantity whose correct answer "
        "does not shift additively the way a value read-off does; the "
        "difference-style keyword filter above catches the one such case "
        "edit_offset() itself special-cases (a query asking for the "
        "difference between two values, for which an additive shift cancels "
        "by construction), but is not an exhaustive classifier for every "
        "possible derived-quantity question, matching the same caveat the "
        "x2 scale pilot already states for its own edit."
    )

    results_path = out_path.replace(".jsonl", "_summary.json")
    with open(results_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)
    print(f"\n[pilot-offset] summary saved to {results_path}")
    print(f"[pilot-offset] per-row results saved to {out_path}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="ChartQA real-figure pilot, offset edit (rebuttal extension)")
    ap.add_argument("--n", type=int, default=100, help="instances to sample")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--api-key-file", required=True)
    ap.add_argument("--out", required=True, help="output JSONL path")
    ap.add_argument("--img-dir", default=None,
                    help="where to save chart images (default: alongside --out)")
    ap.add_argument("--snapshot-note", default="",
                    help="free-text note on API snapshot dates / versions")
    args = ap.parse_args()

    img_dir = args.img_dir or (os.path.splitext(args.out)[0] + "_images")
    run_pilot_offset(args.n, args.seed, args.api_key_file, args.out, img_dir,
                      args.snapshot_note)
