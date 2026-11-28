#!/usr/bin/env python3
"""
rendequiv_perturb_infer.py
============================
New inference driver for the SECOND invariance-family baseline
(RED_FLAGS.txt B11 / EXPERIMENTS_AUDIT.txt Part 1 M1): VL-Uncertainty-style
perturbation uncertainty, which perturbs BOTH the image and the question text
in semantics-preserving ways and measures answer entropy across perturbations.

Reuses rendequiv_infer.py's model-loading, prompt-template and answer-parsing
machinery (`build_engine`, `PROMPT_TEMPLATES`, `parse_answer`, `_run_one`,
`load_model_view`) rather than reimplementing any of it. Only new code here
is the perturbation-pairing loop and the new `record_type: "perturbation"`
output row, which follows the exact same field conventions as the existing
`record_type: "invariance"` rows in rendequiv_infer.py's `run_inference()`.

DESIGN DECISION -- how text rewordings combine with the existing K=8 image
style perturbations into ONE entropy pool (do not skip this section before
using the output):

  VL-Uncertainty's own design (arXiv:2411.11919) treats "semantically
  equivalent perturbation of BOTH the visual and textual prompt" as a SINGLE
  combined perturbation axis, not two separate axes to be crossed
  exhaustively. Exhaustively crossing P text rewordings with all K=8 styles
  would cost P*K new forward passes per instance; that is not necessary and
  not what VL-Uncertainty does.

  This driver instead:
    1. Runs P=3 NEW forward passes per instance: reworded-question variant i
       (i=0,1,2, from rendequiv_perturb.make_text_perturbations) shown
       together with EXISTING re-rendering style_idx = i+1 (i.e. styles 1,2,3
       of the already-rendered K=8 set -- never style_idx=0, which is the
       unperturbed base image/question pair used elsewhere as ŷ_base). Each
       of these 3 new rows perturbs the image AND the text simultaneously,
       exactly matching VL-Uncertainty's "both visual and textual prompt"
       protocol, at 3 new passes/instance rather than 24.
    2. At scoring time (see compute_perturbation_uncertainty() below), the
       entropy pool for perturbation_uncertainty() is the union of:
         - these 3 new (reworded-question, restyled-image) answers, AND
         - the answers already on file for the OTHER K-1-3=4 remaining
           cosmetic-only re-renderings (style_idx 4-7) from
           results/e1_qwen7b_seed0.jsonl's `record_type: "invariance"` rows
           (base-question, restyled-image -- image-only perturbation,
           already real inference, zero new cost).
       This pools BOTH perturbation types (joint image+text, and image-only)
       into one entropy computation per instance, which is what
       "perturbation uncertainty" as a single combined signal means here --
       we are not required to perturb text on every sample for the entropy
       to reflect a semantics-preserving-perturbation axis; VL-Uncertainty's
       own ablations pool heterogeneous perturbation types into one score.
       This is documented explicitly rather than left implicit, since it is
       a design choice, not the literal published protocol.
    3. style_idx=0 (the base render, unperturbed text) is DELIBERATELY
       EXCLUDED from the entropy pool, matching how REA excludes it too
       (REA is computed over renderings 1..7 against style_idx=0 as the
       reference, not from a pool that includes it) -- so perturbation
       uncertainty and REA are pooled the same way relative to the base
       answer.

  This keeps new GPU cost to P=3 passes/instance (vs. the 24 a full P x K
  cross-product would need), while still directly combining a real textual
  perturbation with a real visual one in every new sample, per instance.

LABEL-FREE DISCIPLINE: identical to rendequiv_infer.py. `answer` and
`phi_answer` are never loaded here; only `load_model_view()` (which strips
them) is used to build the model-facing records.

USAGE:
    python rendequiv_perturb_infer.py \\
        --manifest /path/to/rendeq_equiv_v1/manifest.jsonl \\
        --img-dir  /path/to/rendeq_equiv_v1/images \\
        --model    Qwen/Qwen2.5-VL-7B-Instruct \\
        --out      /path/to/results/perturb_qwen7b_seed0.jsonl \\
        --seed 0 --n 100 --backend hf
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rendequiv_infer import (
    PROMPT_TEMPLATES, UNPARSEABLE, parse_answer, load_model_view,
    build_engine, _run_one, _HFEngine,
)
from rendequiv_perturb import (
    make_text_perturbations, get_instruction_variant, PerturbationVerificationError,
)

P_TEXT_VARIANTS = 3  # number of reworded-question variants per instance


def _build_prompt(qtype: str, question_text: str, instruction_idx: int) -> str:
    """Same PROMPT_TEMPLATES machinery as rendequiv_infer.py, but with the
    fixed 'Look at the chart carefully.' instruction line swapped for a
    verified synonym variant (see rendequiv_perturb.INSTRUCTION_VARIANTS).
    This is a pure surface-form substitution of the INSTRUCTION, not the
    question -- it carries no entity content, so no verification is needed
    for it (verify only the question-text substitution, which does).
    """
    tmpl = PROMPT_TEMPLATES.get(qtype, PROMPT_TEMPLATES["value_read"])
    original_instruction = "Look at the chart carefully."
    new_instruction = get_instruction_variant(instruction_idx)
    tmpl = tmpl.replace(original_instruction, new_instruction, 1)
    return tmpl.format(question=question_text)


def run_perturbation_inference(
    manifest_path: str,
    img_dir: str,
    model_id: str,
    out_path: str,
    n: Optional[int] = None,
    seed: int = 0,
    temperature: float = 0.0,
    max_new_tokens: int = 64,
    gpu_memory_utilization: float = 0.90,
    backend: str = "auto",
    family: Optional[str] = None,
    p_text: int = P_TEXT_VARIANTS,
):
    """Runs P new (reworded-question, restyled-image) forward passes per
    instance and writes record_type="perturbation" rows, structurally
    parallel to rendequiv_infer.py's record_type="invariance" rows.
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    records = load_model_view(manifest_path, n=n, family_filter=family)
    print(f"[perturb-infer] loaded {len(records)} instances | model={model_id} seed={seed}")
    print(f"[perturb-infer] P_text={p_text} new passes/instance | out={out_path}")

    engine = build_engine(model_id, gpu_memory_utilization, backend)

    n_written = 0
    n_parsed = 0
    n_total = 0
    n_verify_fail = 0

    with open(out_path, "w", encoding="utf-8") as out_fh:
        for rec_idx, rec in enumerate(records):
            iid = rec["instance_id"]
            fam = rec["family"]
            question = rec["question"]
            qtype = question["qtype"]
            atype = question["answer_type"]
            original_qtext = question["text"]

            renderings = rec["renderings"]  # K=8 already-rendered style images

            try:
                reworded_variants = make_text_perturbations(question, p=p_text)
            except PerturbationVerificationError as exc:
                # Should not happen -- every qtype/params shape in the real
                # manifests was validated in rendequiv_perturb.py's self-test
                # (300/300 x 5 seeds, 0 failures). If it ever does, SKIP this
                # instance rather than silently using an unverified question,
                # and count it so it shows up in the run summary.
                print(f"[perturb-infer] VERIFY FAIL on {iid}: {exc}")
                n_verify_fail += 1
                continue

            for i, reworded_text in enumerate(reworded_variants):
                style_idx = i + 1  # styles 1,2,3 -- never style 0 (the base)
                if style_idx >= len(renderings):
                    continue
                rend = renderings[style_idx]
                img_path = os.path.join(img_dir, rend["image"])

                prompt = _build_prompt(qtype, reworded_text, instruction_idx=i)

                t0 = time.perf_counter()
                try:
                    raw, lp = _run_one(engine, prompt, img_path, temperature, max_new_tokens)
                except Exception as exc:
                    raw, lp = f"ERROR: {exc}", None
                latency = time.perf_counter() - t0
                parsed = parse_answer(raw, atype)
                n_total += 1
                if parsed != UNPARSEABLE:
                    n_parsed += 1

                out_rec = {
                    "instance_id": iid,
                    "family": fam,
                    "qtype": qtype,
                    "answer_type": atype,
                    "question_text": original_qtext,
                    "model": model_id,
                    "seed": seed,
                    "record_type": "perturbation",
                    # perturbation-specific fields
                    "reword_variant_idx": i,
                    "reworded_question_text": reworded_text,
                    "instruction_variant_idx": i,
                    "style_idx": style_idx,
                    "style": rend.get("style", {}),
                    "image": rend["image"],
                    "raw": raw,
                    "parsed": parsed,
                    "mean_logprob": lp,
                    "latency_s": latency,
                }
                out_fh.write(json.dumps(out_rec) + "\n")
                n_written += 1

            if (rec_idx + 1) % 10 == 0 or rec_idx == len(records) - 1:
                pr = n_parsed / n_total if n_total else 0
                print(f"[perturb-infer] {rec_idx+1}/{len(records)} instances | "
                      f"parse-rate={pr:.1%} | {n_written} records written | "
                      f"{n_verify_fail} verify-fail skips")

    print(f"\n[perturb-infer] DONE: {n_written} records -> {out_path}")
    parse_rate = n_parsed / n_total if n_total else 0
    print(f"[perturb-infer] parse-success: {n_parsed}/{n_total} = {parse_rate:.1%}")
    if n_verify_fail:
        print(f"[perturb-infer] WARNING: {n_verify_fail} instances skipped on "
              f"verification failure -- investigate before trusting results.")
    if parse_rate < 0.90:
        print(f"[perturb-infer] WARNING: parse-success {parse_rate:.1%} < 90% "
              f"-- check prompt/parser before scoring.")

    return {
        "n_written": n_written, "n_total": n_total, "n_parsed": n_parsed,
        "parse_rate": parse_rate, "n_verify_fail": n_verify_fail,
    }


# ---------------------------------------------------------------------------
# Scoring helper: pools NEW perturbation answers with EXISTING invariance
# (style-only) answers into one entropy set per instance, then calls
# baselines.py's perturbation_uncertainty() unmodified.
# ---------------------------------------------------------------------------

def pool_perturbation_answers(
    perturb_records: List[Dict[str, Any]],
    invariance_records: List[Dict[str, Any]],
) -> Dict[str, List[str]]:
    """Group answers per instance_id from BOTH new perturbation rows and
    the EXISTING style-only invariance rows (style_idx 4..7, i.e. those NOT
    consumed by the new reworded-question pairing at style_idx 1..3), per
    the design documented in this module's docstring. style_idx=0 (base) is
    excluded from both, matching how REA excludes the base from its own
    agreement computation.

    Returns {instance_id: [answer_1, answer_2, ...]} ready for
    baselines.perturbation_uncertainty().
    """
    pool: Dict[str, List[str]] = {}

    for r in perturb_records:
        if r.get("record_type") != "perturbation":
            continue
        iid = r["instance_id"]
        if r["parsed"] != UNPARSEABLE:
            pool.setdefault(iid, []).append(r["parsed"])

    used_style_idxs = set(range(1, P_TEXT_VARIANTS + 1))  # {1,2,3}
    for r in invariance_records:
        if r.get("record_type") != "invariance":
            continue
        style_idx = r.get("style_idx", -1)
        if style_idx == 0 or style_idx in used_style_idxs:
            continue  # base excluded; styles already used by text-pairing excluded (no double count)
        iid = r["instance_id"]
        parsed = r.get("base_parsed", UNPARSEABLE)
        if parsed != UNPARSEABLE:
            pool.setdefault(iid, []).append(parsed)

    return pool


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Perturbation-uncertainty (VL-Uncertainty-style) inference driver (3-ACL, B11/M1)")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--model", required=True,
                    help="HF model ID, e.g. Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=None,
                    help="Limit to first N instances (start with ~50-100)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--backend", choices=["auto", "hf", "vllm"], default="auto")
    ap.add_argument("--family", default=None)
    ap.add_argument("--p-text", type=int, default=P_TEXT_VARIANTS,
                    help="Number of reworded-question variants per instance (default 3)")
    args = ap.parse_args()

    run_perturbation_inference(
        manifest_path=args.manifest,
        img_dir=args.img_dir,
        model_id=args.model,
        out_path=args.out,
        n=args.n,
        seed=args.seed,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        gpu_memory_utilization=args.gpu_mem,
        backend=args.backend,
        family=args.family,
        p_text=args.p_text,
    )
