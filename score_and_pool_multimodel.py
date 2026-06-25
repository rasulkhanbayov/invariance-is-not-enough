"""
Score v2+v3 for 3B and InternVL2-8B, then compute pooled stats (v1+v2+v3)
for each model and print LaTeX rows for Table 1.
"""
import json, subprocess, numpy as np, os, sys
from pathlib import Path
from sklearn.metrics import roc_auc_score

MANIFEST_V = {
    "v1": "/ephemeral/3-ACL/rendeq_equiv_v1/manifest.jsonl",
    "v2": "/ephemeral/3-ACL/rendeq_equiv_v2/manifest.jsonl",
    "v3": "/ephemeral/3-ACL/rendeq_equiv_v3/manifest.jsonl",
}
RESULTS = "/ephemeral/3-ACL/results"
MODELS = {
    "qwen3b":   "Qwen/Qwen2.5-VL-3B-Instruct",
    "internvl8b": "OpenGVLab/InternVL2-8B",
}


def score_if_needed(tag, seed_dir):
    preds = f"{RESULTS}/e1_{tag}_{seed_dir}_seed0.jsonl"
    scored = f"{RESULTS}/e1_{tag}_{seed_dir}_seed0_scored.jsonl"
    if Path(scored).exists():
        n = sum(1 for _ in open(scored))
        if n >= 300:
            print(f"[skip] {scored} already exists ({n} records)")
            return scored
    manifest = MANIFEST_V[seed_dir]
    cmd = [
        sys.executable, "rendequiv_score.py",
        "--manifest", manifest,
        "--preds", preds,
        "--out", scored,
        "--report", "e1",
    ]
    print(f"[score] {tag} {seed_dir} ...")
    subprocess.run(cmd, check=True, cwd="/home/ubuntu/3-ACL")
    return scored


def load_scored(path):
    return [json.loads(l) for l in open(path)]


def bootstrap_auroc_ci(scores, correct, n=2000, seed=42):
    rng = np.random.default_rng(seed)
    scores, correct = np.array(scores), np.array(correct)
    aurocs = []
    for _ in range(n):
        idx = rng.integers(0, len(scores), size=len(scores))
        s, c = scores[idx], correct[idx]
        if len(np.unique(c)) < 2:
            continue
        aurocs.append(roc_auc_score(c, s))
    aurocs = np.array(aurocs)
    return float(np.mean(aurocs)), float(np.percentile(aurocs, 2.5)), float(np.percentile(aurocs, 97.5))


def risk_coverage_auc(scores, correct, n_thresh=200):
    thresholds = np.linspace(min(scores), max(scores), n_thresh)
    rc_pts = []
    for t in sorted(thresholds, reverse=True):
        covered = [(s, c) for s, c in zip(scores, correct) if s >= t]
        if not covered:
            continue
        cov = len(covered) / len(scores)
        risk = 1 - np.mean([c for _, c in covered])
        rc_pts.append((cov, risk))
    if not rc_pts:
        return float("nan")
    rc_pts.sort()
    return float(np.trapz([p[1] for p in rc_pts], [p[0] for p in rc_pts]))


def pooled_metrics(tag, seed_dirs=("v1", "v2", "v3")):
    all_recs = []
    for sd in seed_dirs:
        scored = f"{RESULTS}/e1_{tag}_{sd}_seed0_scored.jsonl"
        all_recs.extend(load_scored(scored))
    n = len(all_recs)
    correct = np.array([int(r["correct_base"]) for r in all_recs])
    rea = np.array([float(r["rea"]) for r in all_recs])
    ecs = np.array([float(r["ecs"]) for r in all_recs])
    combined = np.minimum(rea, ecs)

    ibem_mask = np.array([bool(r.get("ibem_flag", False)) for r in all_recs])
    n_ibem = ibem_mask.sum()

    comb_auroc = roc_auc_score(correct, combined)
    comb_rc = risk_coverage_auc(combined, correct)

    if n_ibem > 0:
        ecs_ibem = ecs[ibem_mask]
        flag_rate = float((ecs_ibem < 0.5).sum() / n_ibem)
        rng = np.random.default_rng(42)
        samps = [(ecs_ibem[rng.integers(0, n_ibem, n_ibem)] < 0.5).mean() for _ in range(2000)]
        lo, hi = np.percentile(samps, [2.5, 97.5])
    else:
        flag_rate = lo = hi = float("nan")

    print(f"\n=== {tag} pooled N={n} ===")
    print(f"IBEM: {n_ibem}/{n} ({n_ibem/n:.3f})")
    print(f"ECS flag on IBEM: {flag_rate:.3f} [{lo:.3f}, {hi:.3f}]")
    print(f"Combined AUROC: {comb_auroc:.3f}  RC-AUC: {comb_rc:.3f}")
    print(f"\nLaTeX row:")
    model_label = "Qwen2.5-VL-3B" if "3b" in tag else "InternVL2-8B"
    print(f"{model_label} REA$\\wedge$ECS & {comb_auroc:.3f} & {flag_rate:.3f} & {comb_rc:.3f} \\\\")
    return {"tag": tag, "n": n, "n_ibem": int(n_ibem),
            "comb_auroc": comb_auroc, "comb_rc": comb_rc,
            "ecs_ibem_flag": flag_rate, "ci_lo": lo, "ci_hi": hi}


def main():
    for tag in ["qwen3b", "internvl8b"]:
        for sd in ["v2", "v3"]:
            score_if_needed(tag, sd)
        pooled_metrics(tag)


if __name__ == "__main__":
    main()
