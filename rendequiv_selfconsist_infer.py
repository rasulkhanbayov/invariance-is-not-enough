#!/usr/bin/env python3
"""
rendequiv_selfconsist_infer.py
================================
Inference driver for the self-consistency baseline (K=8 samples at T=0.7 on
the BASE rendering) that the paper's Experiments section CLAIMS was run but
never was.

CONFIRMED BUG THIS FILE FIXES: `build_per_seed_csv.py` always writes the
`sc_rate` CSV column as an empty string (see its own docstring: "sc_rate
(self-consistency) is NOT available: the actual GPU-cluster runs never
performed K=8 resampling at T=0.7"). `run_missing_experiments.py`'s
`col()` maps that empty string to `np.nan`, and `b2_matched_fpr()` silently
turned that all-NaN column into a reported "0.000" detection rate. That
0.000 in Table 2 / main.tex prose is NOT a measurement -- self-consistency
inference has never actually been run. This script runs it for real.

WHY BASE-ONLY: self-consistency (Wang et al. 2022) asks "does the model
agree with itself across repeated stochastic decodes of the SAME input?"
It needs no edit images and no re-renderings -- only K independent T=0.7
samples of the base (renderings[0]) image + question. This is therefore
cheaper than REA (K=8 renderings, 1 forward pass each) and does not touch
the edit machinery in rendequiv_infer.py at all.

Reuses, unmodified, from rendequiv_infer.py:
  - load_model_view()   (label-free manifest loading: answer/phi_answer stripped)
  - build_engine(), _HFEngine, _run_one()   (model loading + a single generate call)
  - PROMPT_TEMPLATES, parse_answer(), UNPARSEABLE

The only new logic here is the K-sample-at-T=0.7 loop and the new
`record_type: "selfconsist"` output row, which follows the same field
conventions as rendequiv_infer.py's `record_type: "invariance"` rows
(base_image/base_raw/base_parsed etc.), plus a `sample_idx` field for the
K=8 draws.

FREE BONUS (per baselines.py's semantic_entropy() docstring:
"Uses exactly the samples you already drawn for self-consistency"): the
SAME 8 samples drawn here are reused, unmodified, by
baselines.semantic_entropy() at scoring time. No separate
inference run is needed for semantic entropy -- see
rendequiv_selfconsist_score.py.

LABEL-FREE DISCIPLINE: identical to rendequiv_infer.py. `answer` and
`phi_answer` are never loaded here; only `load_model_view()` (which strips
them) is used to build the model-facing records.

Following the existing project convention (see rendequiv_perturb_infer.py),
this is a NEW sibling script -- it does not modify rendequiv_infer.py's
`run_inference()`, which is already validated and used by the main E1/E2
pipeline.

Usage:
    python rendequiv_selfconsist_infer.py \\
        --manifest /path/to/rendeq_equiv_v1/manifest.jsonl \\
        --img-dir  /path/to/rendeq_equiv_v1/images \\
        --model    Qwen/Qwen2.5-VL-7B-Instruct \\
        --out      /path/to/results/selfconsist_qwen7b_seed0.jsonl \\
        --seed 0 --k-samples 8 --sc-temperature 0.7 --backend hf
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

K_SAMPLES_DEFAULT = 8
SC_TEMPERATURE_DEFAULT = 0.7


def run_selfconsist_inference(
    manifest_path: str,
    img_dir: str,
    model_id: str,
    out_path: str,
    n: Optional[int] = None,
    seed: int = 0,
    k_samples: int = K_SAMPLES_DEFAULT,
    sc_temperature: float = SC_TEMPERATURE_DEFAULT,
    max_new_tokens: int = 64,
    gpu_memory_utilization: float = 0.90,
    backend: str = "auto",
    family: Optional[str] = None,
):
    """Runs K independent T=sc_temperature samples of the BASE rendering per
    instance and writes record_type="selfconsist" rows, one row per
    (instance, sample_idx in 0..K-1).

    NOTE on sampling independence: each call to `_run_one` with
    temperature>0 triggers a fresh `do_sample=True` multinomial draw inside
    `_HFEngine.generate_one` (confirmed: no manual seeding is threaded
    through, so torch's global RNG state advances between calls -- the K
    calls are independent samples, not K copies of one greedy decode).
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    records = load_model_view(manifest_path, n=n, family_filter=family)
    print(f"[selfconsist-infer] loaded {len(records)} instances | model={model_id} seed={seed}")
    print(f"[selfconsist-infer] K={k_samples} samples/instance at T={sc_temperature} | out={out_path}")

    engine = build_engine(model_id, gpu_memory_utilization, backend)

    n_written = 0
    n_parsed = 0
    n_total = 0

    with open(out_path, "w", encoding="utf-8") as out_fh:
        for rec_idx, rec in enumerate(records):
            iid = rec["instance_id"]
            fam = rec["family"]
            qtype = rec["question"]["qtype"]
            atype = rec["question"]["answer_type"]
            qtext = rec["question"]["text"]
            tmpl = PROMPT_TEMPLATES.get(qtype, PROMPT_TEMPLATES["value_read"])
            prompt = tmpl.format(question=qtext)

            base_rend = rec["renderings"][0]
            base_img = os.path.join(img_dir, base_rend["image"])

            for k in range(k_samples):
                t0 = time.perf_counter()
                try:
                    raw, lp = _run_one(engine, prompt, base_img,
                                        sc_temperature, max_new_tokens)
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
                    "question_text": qtext,
                    "model": model_id,
                    "seed": seed,
                    "record_type": "selfconsist",
                    "sample_idx": k,
                    "sc_temperature": sc_temperature,
                    "base_image": base_rend["image"],
                    "base_raw": raw,
                    "base_parsed": parsed,
                    "base_mean_logprob": lp,
                    "latency_base_s": latency,
                    # answer / phi_answer ABSENT — loaded offline by the
                    # scorer only, per the label-free discipline.
                }
                out_fh.write(json.dumps(out_rec) + "\n")
                n_written += 1

            if (rec_idx + 1) % 10 == 0 or rec_idx == len(records) - 1:
                pr = n_parsed / n_total if n_total else 0
                print(f"[selfconsist-infer] {rec_idx+1}/{len(records)} instances | "
                      f"parse-rate={pr:.1%} | {n_written} records written")

    print(f"\n[selfconsist-infer] DONE: {n_written} records -> {out_path}")
    parse_rate = n_parsed / n_total if n_total else 0
    print(f"[selfconsist-infer] parse-success: {n_parsed}/{n_total} = {parse_rate:.1%}")
    if parse_rate < 0.90:
        print(f"[selfconsist-infer] WARNING: parse-success {parse_rate:.1%} < 90% "
              f"-- check prompt/parser before scoring.")

    return {
        "n_written": n_written, "n_total": n_total, "n_parsed": n_parsed,
        "parse_rate": parse_rate,
    }


# ---------------------------------------------------------------------------
# Scoring helper: group the K sampled answers per instance_id
# ---------------------------------------------------------------------------

def pool_selfconsist_answers(
    sc_records: List[Dict[str, Any]],
) -> Dict[str, List[str]]:
    """Group parsed answers per instance_id from record_type="selfconsist"
    rows. Returns {instance_id: [answer_0, ..., answer_{K-1}]} (unparseable
    samples dropped, matching how rendequiv_perturb_infer.py's
    pool_perturbation_answers() and REA both drop UNPARSEABLE draws before
    computing agreement/entropy).
    """
    pool: Dict[str, List[str]] = {}
    for r in sc_records:
        if r.get("record_type") != "selfconsist":
            continue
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
        description="Self-consistency (K=8 @ T=0.7) inference driver (3-ACL, fixes the false sc_rate=0.000 claim)")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--model", required=True,
                    help="HF model ID, e.g. Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=None,
                    help="Limit to first N instances (default: all in manifest)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k-samples", type=int, default=K_SAMPLES_DEFAULT)
    ap.add_argument("--sc-temperature", type=float, default=SC_TEMPERATURE_DEFAULT)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--backend", choices=["auto", "hf", "vllm"], default="auto")
    ap.add_argument("--family", default=None)
    # Accept and ignore --self-consistency for interface parity with the
    # task's suggested flag name; this script IS the self-consistency mode.
    ap.add_argument("--self-consistency", action="store_true",
                    help=argparse.SUPPRESS)
    args = ap.parse_args()

    run_selfconsist_inference(
        manifest_path=args.manifest,
        img_dir=args.img_dir,
        model_id=args.model,
        out_path=args.out,
        n=args.n,
        seed=args.seed,
        k_samples=args.k_samples,
        sc_temperature=args.sc_temperature,
        max_new_tokens=args.max_new_tokens,
        gpu_memory_utilization=args.gpu_mem,
        backend=args.backend,
        family=args.family,
    )
