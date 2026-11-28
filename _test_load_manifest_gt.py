#!/usr/bin/env python3
"""Tiny verification script: confirm rendequiv_score.py's load_manifest_gt
can load our manifest.jsonl without KeyErrors, and print the first record."""
import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rendequiv_score import load_manifest_gt

MANIFEST = sys.argv[1] if len(sys.argv) > 1 else "/tmp/test_build/manifest.jsonl"

gt = load_manifest_gt(MANIFEST)
print(f"Loaded {len(gt)} instances from {MANIFEST} with no KeyErrors.")
first_iid = next(iter(gt))
print(f"\nFirst record (instance_id={first_iid}):")
print(json.dumps(gt[first_iid], indent=2, default=str))
