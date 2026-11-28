#!/usr/bin/env python3
"""Standalone single-instance validation for the InternVL2 tokenizer fix.

Builds _HFEngine("OpenGVLab/InternVL2-8B") (imported, not reimplemented, from
rendequiv_infer.py) and calls generate_one on one real chart image to confirm
we get back a real text response rather than the
"ERROR: 'CLIPImageProcessor' object has no attribute 'convert_tokens_to_ids'"
failure recorded in the original broken run.
"""
import os
import sys
import time

sys.path.insert(0, os.path.expanduser("~/rend-equiv/code_release"))

from rendequiv_infer import _HFEngine  # noqa: E402

IMG = os.path.expanduser(
    "~/rend-equiv/code_release/"
    "rendeq_equiv_v1/images/bar_arithmetic_103607450__s0.png"
)
PROMPT = (
    "Look at the chart carefully. What is the value of the tallest bar? "
    "Respond with exactly one line: Answer: <number>"
)

if __name__ == "__main__":
    t0 = time.perf_counter()
    engine = _HFEngine("OpenGVLab/InternVL2-8B")
    print(f"[test] engine built in {time.perf_counter() - t0:.1f}s")

    t1 = time.perf_counter()
    raw, lp = engine.generate_one(PROMPT, IMG, temperature=0.0, max_new_tokens=64)
    dt = time.perf_counter() - t1

    print("=" * 70)
    print(f"RAW RESPONSE ({dt:.2f}s): {raw!r}")
    print(f"MEAN LOGPROB: {lp}")
    print("=" * 70)
