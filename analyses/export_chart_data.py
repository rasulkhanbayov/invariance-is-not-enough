"""Exports the plotted data of every released instance (the manifests carry questions and answers but not the chart
values). Regenerates each data seed with the generator's own rng stream (prep_gpu_runs.regenerate, which reproduces the
released instance ids exactly) and writes data/chart_data/seed{S}.jsonl for the seeds that have a manifest here.
Run from the release root:  python analyses/export_chart_data.py"""
import json, os, sys
import numpy as np
sys.path.insert(0, ".")
from prep_gpu_runs import regenerate
def plain(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, (np.floating, np.integer)): return x.item()
    if isinstance(x, (list, tuple)): return [plain(v) for v in x]
    if isinstance(x, dict): return {k: plain(v) for k, v in x.items()}
    return x
SEEDS = {s: ("rendeq_equiv_v1" if s == 0 else f"rendeq_equiv_v1_seed{s}") for s in range(5)} | {s: f"rendeq_power_seed{s}" for s in range(5, 29)}
os.makedirs("data/chart_data", exist_ok=True)
for s, d in SEEDS.items():
    ids = {json.loads(l)["instance_id"] for l in open(f"{d}/manifest.jsonl")}
    n = 0
    with open(f"data/chart_data/seed{s}.jsonl", "w") as out:
        for inst, _ in regenerate(s):
            if inst.instance_id not in ids: continue
            out.write(json.dumps({"seed": s, "instance_id": inst.instance_id, "data": plain(vars(inst.data))}) + "\n"); n += 1
    assert n == len(ids), (s, n, len(ids))
    print(f"seed {s}: {n} instances (all manifest ids found)")
