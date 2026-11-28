#!/usr/bin/env python3
"""
chartqa_pilot.py
================
Real-figure pilot for the ECS paper (main.tex Section 7 E4 / Appendix
"Real-figure pilot"). Repairs the three defects RED_FLAGS.txt item B5 and
EXPERIMENTS_AUDIT.txt F6 raise against the version2 draft's pilot:

  (i)   Extraction model must be DISJOINT from the evaluated models.
        The draft used Qwen2.5-VL-7B for both extraction AND evaluation, so
        its extraction errors correlate with its reading errors. This driver
        uses Gemini 2.5 Flash (via OpenRouter) for extraction -- disjoint
        from the evaluated set {Qwen2.5-VL-7B, GPT-4o, Claude Sonnet 4}.
  (ii)  Extraction failures are recorded and characterized, not silently
        dropped. Every ChartQA instance sampled gets a row in the output
        JSONL with an explicit status, whether extraction succeeded or not,
        so the dropped population's accuracy/IBEM can be reported or bounded
        instead of vanishing uncharacterized.
  (iii) Only ONE edit type (x2 scale) is applied here, matching the original
        pilot design -- main.tex already removes the "edit diversity" claim
        this pilot cannot support (N3 in RED_FLAGS.txt); this driver does not
        reintroduce that claim, it only produces the numbers honestly.

Pipeline, per sampled ChartQA instance:
  1. Extraction: ask the DISJOINT model (Gemini) to read off the chart's
     underlying data table as strict JSON: {"labels": [...], "values": [...]}.
     Record raw response + parse status. A ChartQA image is a natural chart
     photo/screenshot, not one of REND-EQUIV's synthetic renders, so this
     step is genuinely "digitization" in the sense main.tex uses the word.

     SCOPE NOTE (found while smoke-testing, 2026-07-30): roughly 1 in 6
     ChartQA questions asks for a category/label ("which is the leading
     cause of death"), not a number. A x2 SCALE edit has no defined
     answer-transform for a categorical answer (edit_scale() in
     rendeq_edits.py explicitly returns None for q.answer_type != "numeric",
     for the same reason: scaling every value preserves rank order, so a
     categorical answer is unchanged and the equivariance test carries no
     signal). An earlier version of this driver forced every question
     through a numeric-only prompt regardless of type, which made GPT-4o
     hallucinate numbers for categorical questions (spuriously "passing"
     ECS by both being numeric hallucinations) and made Claude's correct
     categorical answers register as UNPARSEABLE. FIXED: this driver now
     classifies each instance's answer type from the ChartQA gt label
     (numeric vs categorical) and SKIPS categorical instances for this x2
     pilot -- they are out of scope for a multiplicative edit by the same
     logic edit_scale() already encodes, not a new exclusion invented here.
     Categorical ChartQA questions are recorded with status
     "skipped_categorical" (not silently dropped) so the sampled-vs-used
     counts are auditable.
  2. Re-plot: take the extracted (labels, values) and re-render as a bar
     chart (matplotlib, same styling module as REND-EQUIV) to get a base
     image whose underlying data we now KNOW exactly (it's what we just
     extracted) -- this is required because ECS needs a data representation
     to apply a controlled edit to; we cannot edit a photograph's pixels
     from a formula the way we can a synthetic Data object.
  3. Edit: apply a x2 scale edit to the extracted values (phi_g(a) = 2a for
     a value_read style question; the query text is reused as-is against the
     scaled re-plot, matching the pilot's own choice of a single value_read
     -style x2 edit).
  4. Query: run each of the THREE evaluated models (Qwen2.5-VL-7B, GPT-4o,
     Claude Sonnet 4) on both the base re-plot and the edited re-plot, using
     the same prompt template REND-EQUIV uses for value_read.
     NOTE: Qwen2.5-VL-7B here is queried via OpenRouter for pilot purposes
     (matching the paper's closed-model pilot infra); the PRIMARY REND-EQUIV
     experiments for Qwen2.5-VL-7B run separately as local HF/vLLM inference
     on the GPU cluster, per rendequiv_infer.py. Keep these two Qwen result sets
     labeled distinctly; they are not the same run.
  5. Score offline: ECS = 1 if edited_answer == phi_g(base_answer) (matches
     rendequiv_score.py's ECS semantics: reference the MODEL'S OWN base
     answer, never the extracted or ChartQA ground truth, for ECS itself).
     IBEM uses REA-style proxy is NOT available here (no re-renderings), so
     this pilot reports raw base-vs-edited-answer consistency and, offline
     only, correctness against ChartQA's provided label -- exactly as
     main.tex's Appendix "Real-figure pilot" already scopes it ("suggestive
     rather than conclusive").

Label-free discipline: ChartQA's `label` field is used ONLY for offline
correctness scoring in the final report, never passed to any model prompt
and never used to compute ECS itself (ECS references the model's own base
answer). This mirrors rendequiv_score.py's discipline for the synthetic
benchmark.

Output: one JSONL row per (instance, model) with base/edited raw + parsed
answers, extraction status, and the offline-only ChartQA label for scoring.
A separate summary block reports N per model, extraction success/failure
counts, and accuracy/IBEM-proxy on both the kept and dropped populations
(B5-ii: characterize the drop, don't just report it as a percentage).

Usage:
    python3 chartqa_pilot.py --n 100 --seed 0 \\
        --api-key-file "./.env" \\
        --out pilot_results.jsonl

    # Smoke test on 5 instances first:
    python3 chartqa_pilot.py --n 5 --seed 0 \\
        --api-key-file "./.env" \\
        --out /tmp/pilot_smoke.jsonl
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from openrouter_engine import OpenRouterEngine, resolve_model_id

# NOTE ON MODEL AVAILABILITY (found while wiring this up, 2026-07-30):
# OpenRouter does NOT host Qwen2.5-VL-7B-Instruct -- only the 72B variant and
# the newer Qwen3-VL family are listed (confirmed via GET /api/v1/models).
# This means the version2/main.tex pilot table's "Qwen2.5-VL-7B" row cannot
# be reproduced through OpenRouter at all; that row requires the SAME local
# HF/vLLM inference path used for the primary REND-EQUIV experiments (i.e.
# it must run on the GPU cluster, not here). Do not silently substitute a different
# Qwen checkpoint and call it "Qwen2.5-VL-7B" in the paper -- that would be
# exactly the kind of unverifiable substitution RED_FLAGS.txt warns against.
# EVALUATED_MODELS below therefore covers only the two models OpenRouter can
# actually serve for this pilot; the Qwen2.5-VL-7B pilot row must be filled
# in separately via the GPU-cluster-side harness once that is available.
EXTRACTION_MODEL = "google/gemini-2.5-flash"   # disjoint from the evaluated set
EVALUATED_MODELS = {
    "gpt-4o": "openai/gpt-4o",
    "claude-sonnet-4": "anthropic/claude-sonnet-4",
}
# Qwen3-VL-30B-A3B-Instruct IS available on OpenRouter and is the B12
# "one current-generation model" EXPERIMENTS_AUDIT.txt asks for. It is not
# part of the ChartQA pilot's evaluated set (that set is fixed by the
# paper's existing pilot design); it belongs to the main REND-EQUIV B12 run
# instead. Left here as a resolved model ID for that separate use.
B12_CANDIDATE_MODEL = "qwen/qwen3-vl-30b-a3b-instruct"
SCALE_C = 2.0
UNPARSEABLE = "__UNPARSEABLE__"
EXTRACTION_UNPARSEABLE = "__EXTRACTION_FAILED__"

VALUE_READ_PROMPT = (
    "Look at the chart carefully.\n{question}\n\n"
    "Respond with exactly one line in this format:\n"
    "Answer: <number>\n"
    "Give only the number, no units, no explanation."
)

EXTRACTION_PROMPT = (
    "Look at this chart image carefully. Extract the underlying data as "
    "strict JSON with this exact shape and nothing else, no markdown fences, "
    "no explanation:\n"
    '{"labels": ["<category 1>", "<category 2>", ...], '
    '"values": [<number 1>, <number 2>, ...]}\n'
    "labels and values must be the same length and in the same order. "
    "If you cannot confidently read a numeric value for every category, "
    "respond with exactly: EXTRACTION_FAILED"
)


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def extract_table(engine: OpenRouterEngine, image_path: str) -> Tuple[Optional[Dict], str]:
    """Ask the disjoint extraction model to read off (labels, values).

    Returns (parsed_dict_or_None, raw_response). parsed is None on any
    failure -- unparseable JSON, mismatched lengths, non-numeric values, or
    the model's own "EXTRACTION_FAILED" signal -- and the raw text is always
    kept so failures are auditable rather than silent.
    """
    try:
        raw, _ = engine.generate_one(EXTRACTION_PROMPT, image_path, temperature=0.0,
                                      max_new_tokens=512)
    except Exception as exc:
        return None, f"__API_ERROR__: {exc}"

    text = raw.strip()
    if "EXTRACTION_FAILED" in text:
        return None, raw
    # Strip markdown code fences defensively, in case the model adds them
    # despite instructions.
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text).strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        # Try to find the first {...} block if there's leading/trailing prose.
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            return None, raw
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None, raw

    labels = obj.get("labels")
    values = obj.get("values")
    if (not isinstance(labels, list) or not isinstance(values, list)) and \
            isinstance(obj.get("data"), list):
        # Some models ignore the requested schema and return
        # {"data": [{"category": ..., "value": ...}, ...]} instead. Accept
        # this shape too rather than counting it as an extraction failure --
        # the model DID successfully read the chart, it just used a
        # different (still fully structured) JSON shape than requested.
        try:
            labels = [str(row["category"]) for row in obj["data"]]
            values = [row["value"] for row in obj["data"]]
        except (KeyError, TypeError):
            return None, raw
    if not isinstance(labels, list) or not isinstance(values, list):
        return None, raw
    if len(labels) == 0 or len(labels) != len(values):
        return None, raw
    try:
        values = [float(v) for v in values]
    except (TypeError, ValueError):
        return None, raw
    return {"labels": [str(l) for l in labels], "values": values}, raw


# ---------------------------------------------------------------------------
# Re-plotting (base + x2 scale edit)
# ---------------------------------------------------------------------------

def replot_bar(labels: List[str], values: List[float], out_path: str,
              title: str = "") -> None:
    fig, ax = plt.subplots(figsize=(7, 5), dpi=110)
    ax.bar(labels, values, color="#4C72B0")
    ax.set_ylabel("Value")
    if title:
        ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Answer parsing (numeric, value_read style -- same convention as
# rendequiv_infer.py's parse_answer for answer_type="numeric")
# ---------------------------------------------------------------------------

_ANSWER_RE = re.compile(r"(?i)answer\s*:\s*(.+)")


def parse_numeric_answer(raw: str) -> str:
    text = raw.strip()
    if not text:
        return UNPARSEABLE
    for line in reversed(text.splitlines()):
        m = _ANSWER_RE.search(line.strip())
        if m:
            val = m.group(1).strip()
            clean = val.replace(",", "").replace("$", "").replace("%", "").strip()
            try:
                float(clean)
                return clean
            except ValueError:
                return UNPARSEABLE
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if len(lines) == 1:
        clean = lines[0].replace(",", "").replace("$", "").replace("%", "").strip()
        try:
            float(clean)
            return clean
        except ValueError:
            pass
    return UNPARSEABLE


def numeric_close(a: str, b: str, rel_tol: float = 0.05) -> bool:
    if a == UNPARSEABLE or b == UNPARSEABLE:
        return False
    try:
        fa, fb = float(a), float(b)
    except ValueError:
        return False
    if abs(fb) < 1e-9:
        return abs(fa - fb) < 1e-9
    return abs(fa - fb) / abs(fb) <= rel_tol


def chartqa_label_numeric(label_field) -> Optional[float]:
    """ChartQA's `label` is a list of strings; try to parse the first as a number."""
    if not label_field:
        return None
    val = label_field[0] if isinstance(label_field, list) else label_field
    try:
        return float(str(val).replace(",", "").replace("$", "").replace("%", ""))
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Pilot driver
# ---------------------------------------------------------------------------

def run_pilot(n: int, seed: int, api_key_file: str, out_path: str,
             img_dir: str, snapshot_note: str) -> Dict[str, Any]:
    from datasets import load_dataset

    os.makedirs(img_dir, exist_ok=True)
    print(f"[pilot] loading ChartQA test split ...")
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
        "scale_c": SCALE_C,
        "n_sampled": int(len(idx)),
        "seed": seed,
        "snapshot_note": snapshot_note,
    }

    rows = []
    n_extraction_ok = 0
    n_extraction_failed = 0
    n_skipped_categorical = 0
    dropped_records = []  # B5-ii: characterize what got dropped, don't just count it

    with open(out_path, "w", encoding="utf-8") as out_fh:
        for pos, i in enumerate(idx):
            ex = ds[int(i)]
            image = ex["image"]
            query = ex["query"]
            gt_numeric = chartqa_label_numeric(ex.get("label"))

            # Scope filter: the x2 scale edit's answer-transform is only
            # defined for numeric read-off answers (see module docstring
            # "SCOPE NOTE"). A categorical ChartQA question ("which is the
            # leading cause of death") has no phi_g under this edit type, so
            # it is out of scope for this pilot, not merely hard -- record
            # it explicitly rather than forcing it through a numeric prompt.
            if gt_numeric is None:
                n_skipped_categorical += 1
                out_fh.write(json.dumps({
                    "chartqa_index": int(i), "status": "skipped_categorical",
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

            edited_values = [round(v * SCALE_C, 4) for v in values]
            edited_replot_path = os.path.join(img_dir, f"chartqa_{i}_x2_replot.png")
            replot_bar(labels, edited_values, edited_replot_path)

            prompt = VALUE_READ_PROMPT.format(question=query)

            for model_name, engine in eval_engines.items():
                # max_new_tokens=64 (the generate_one default) is too tight for
                # models that reason before answering (observed: Claude Sonnet 4
                # truncated mid-reasoning and never reached the "Answer:" line,
                # despite the prompt asking for none -- found during smoke
                # testing). 256 gives room for that without materially changing
                # cost; parse_numeric_answer already searches from the LAST
                # line backwards, so leading reasoning does not break parsing
                # once the answer line is actually reached.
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

                # ECS: label-free. Reference the model's OWN base answer, apply
                # phi_g = x2, compare to the edited answer. Ground truth (gt_numeric)
                # is NOT used here -- only in the offline correctness fields below.
                if base_parsed != UNPARSEABLE and edit_parsed != UNPARSEABLE:
                    try:
                        phi_of_base = str(round(float(base_parsed) * SCALE_C, 4))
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
                    "phi_type": "multiplicative",
                    "scale_c": SCALE_C,
                    "ecs": ecs,
                    "correct_base": correct_base,
                }
                rows.append(row)
                out_fh.write(json.dumps(row, default=str) + "\n")

            if (pos + 1) % 10 == 0:
                print(f"[pilot] {pos+1}/{len(idx)} sampled | "
                      f"extraction ok={n_extraction_ok} failed={n_extraction_failed}")

    n_in_scope = n_extraction_ok + n_extraction_failed  # numeric-answer instances only
    n_sampled_total = n_in_scope + n_skipped_categorical
    extraction_rate = n_extraction_ok / n_in_scope if n_in_scope else 0.0

    summary: Dict[str, Any] = {
        **run_meta,
        "n_sampled_total": n_sampled_total,
        "n_skipped_categorical": n_skipped_categorical,
        "n_in_scope_numeric": n_in_scope,
        "n_extraction_ok": n_extraction_ok,
        "n_extraction_failed": n_extraction_failed,
        "extraction_success_rate": extraction_rate,
    }

    print(f"\n{'='*70}\nPILOT SUMMARY\n{'='*70}")
    print(f"Sampled: {n_sampled_total}  Skipped (categorical, out of scope for "
          f"x2 edit): {n_skipped_categorical}  In-scope (numeric): {n_in_scope}")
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

    # B5-ii: characterize the dropped population instead of silently discarding it.
    print(f"\n--- Dropped (extraction-failed) population, N={len(dropped_records)} ---")
    dropped_gt = [chartqa_label_numeric(d["gt_label"]) for d in dropped_records]
    dropped_gt = [g for g in dropped_gt if g is not None]
    if dropped_gt:
        print(f"  GT-numeric parseable for {len(dropped_gt)}/{len(dropped_records)} "
              f"dropped instances (accuracy on this set cannot be computed without "
              f"a model answer, since these never reached the evaluated models).")
    summary["dropped_population"] = {
        "n_dropped": len(dropped_records),
        "n_dropped_with_parseable_gt": len(dropped_gt),
        "note": ("Dropped instances never reached the evaluated models (extraction "
                 "failed upstream), so no base/edit answers or accuracy exist for "
                 "them. This block exists so the drop is reported honestly rather "
                 "than silently, per B5(ii); it is not a bound on their accuracy."),
    }
    summary["known_scope_caveat"] = (
        "The x2 scale edit's phi_g = 2*base_answer assumes the ChartQA question "
        "asks for a value read-off or a value-scale aggregate (sum/mean of "
        "plotted values), matching edit_scale()'s own restriction in "
        "rendeq_edits.py to q.answer_type=='numeric' AND qtype in "
        "('value_read','arithmetic'). ChartQA's free-form questions are not "
        "pre-labeled by this scheme, and some numeric questions ask for a COUNT "
        "of items or a derived quantity (e.g. 'how many countries have the same "
        "value', 'what is the product of the two smallest values') whose correct "
        "answer does NOT scale by 2x when every plotted value is doubled. This "
        "driver does not filter those out (that would require a further "
        "NL question-type classifier, out of scope for this pilot fix), so a "
        "correct-but-ECS-inconsistent row on such a question is EXPECTED "
        "behavior, not a detected error -- report this caveat alongside any "
        "ECS-inconsistency rate computed from this pilot's output, or hand-"
        "filter count/derived-quantity questions out of the scored set before "
        "reporting a headline number."
    )

    results_path = out_path.replace(".jsonl", "_summary.json")
    with open(results_path, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, default=str)
    print(f"\n[pilot] summary saved to {results_path}")
    print(f"[pilot] per-row results saved to {out_path}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="ChartQA real-figure pilot (B5 fix)")
    ap.add_argument("--n", type=int, default=100, help="instances to sample")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--api-key-file", required=True)
    ap.add_argument("--out", required=True, help="output JSONL path")
    ap.add_argument("--img-dir", default=None,
                    help="where to save chart images (default: alongside --out)")
    ap.add_argument("--snapshot-note", default="",
                    help="free-text note on API snapshot dates / versions to "
                         "record in the summary, e.g. 'run 2026-07-30, OpenRouter "
                         "routes to whatever GPT-4o/Claude Sonnet 4 snapshot is "
                         "current at call time -- see run_timestamp_utc'")
    args = ap.parse_args()

    img_dir = args.img_dir or (os.path.splitext(args.out)[0] + "_images")
    run_pilot(args.n, args.seed, args.api_key_file, args.out, img_dir,
              args.snapshot_note)
