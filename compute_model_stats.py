"""
Compute E1-E5 stats for any scored JSONL (single seed, single model).
Usage: python3 compute_model_stats.py <scored.jsonl> [--model-label "Qwen2.5-VL-3B"]
"""
import argparse, json, numpy as np
from sklearn.metrics import roc_auc_score


def load_jsonl(path):
    return [json.loads(l) for l in open(path)]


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


def bootstrap_auroc_ci(scores, correct, n=2000, rng_seed=42):
    rng = np.random.default_rng(rng_seed)
    scores = np.array(scores)
    correct = np.array(correct)
    aurocs = []
    for _ in range(n):
        idx = rng.integers(0, len(scores), size=len(scores))
        s, c = scores[idx], correct[idx]
        if len(np.unique(c)) < 2:
            continue
        aurocs.append(roc_auc_score(c, s))
    aurocs = np.array(aurocs)
    return float(np.mean(aurocs)), float(np.percentile(aurocs, 2.5)), float(np.percentile(aurocs, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scored_path")
    ap.add_argument("--model-label", default="Model")
    args = ap.parse_args()

    recs = load_jsonl(args.scored_path)
    n = len(recs)
    print(f"\n=== {args.model_label} | N={n} ===")

    correct = np.array([int(r["correct_base"]) for r in recs])
    rea = np.array([float(r["rea"]) for r in recs])
    ecs = np.array([float(r["ecs"]) for r in recs])
    combined = np.minimum(rea, ecs)
    logprob = np.array([float(r.get("base_mean_logprob", 0)) for r in recs])

    acc = correct.mean()
    print(f"Accuracy: {acc:.3f}")

    # IBEM
    ibem_mask = (rea >= 0.75) & (correct == 0)
    n_ibem = ibem_mask.sum()
    ibem_pct = n_ibem / n
    print(f"IBEM: {n_ibem}/{n} ({ibem_pct:.3f})")

    if n_ibem > 0:
        # ECS flag on IBEM (ECS < 0.5 means equivariance failure → flag)
        ecs_ibem = ecs[ibem_mask]
        ecs_flag_rate = float((ecs_ibem < 0.5).sum() / n_ibem)

        # Bootstrap CI for ECS flag rate on IBEM
        rng = np.random.default_rng(42)
        flag_samples = []
        for _ in range(2000):
            idx = rng.integers(0, n_ibem, size=n_ibem)
            flag_samples.append((ecs_ibem[idx] < 0.5).mean())
        flag_samples = np.array(flag_samples)
        ecs_flag_lo, ecs_flag_hi = np.percentile(flag_samples, [2.5, 97.5])

        print(f"ECS flag on IBEM: {ecs_flag_rate:.3f} [{ecs_flag_lo:.3f}, {ecs_flag_hi:.3f}]")
    else:
        ecs_flag_rate = float("nan")
        ecs_flag_lo = ecs_flag_hi = float("nan")
        print("ECS flag on IBEM: N/A (IBEM=0)")

    # E1 AUROCs
    def safe_auroc(scores, labels):
        valid = ~np.isnan(scores) & ~np.isnan(labels)
        s, l = scores[valid], labels[valid]
        if len(np.unique(l)) < 2:
            return float("nan")
        return roc_auc_score(l, s)

    rea_auroc = safe_auroc(rea, correct)
    ecs_auroc = safe_auroc(ecs, correct)
    comb_auroc = safe_auroc(combined, correct)
    lp_auroc = safe_auroc(logprob, correct)

    rea_rc = risk_coverage_auc(rea, correct)
    ecs_rc = risk_coverage_auc(ecs, correct)
    comb_rc = risk_coverage_auc(combined, correct)
    lp_rc = risk_coverage_auc(logprob, correct)

    print(f"\nE1 AUROCs:")
    print(f"  Token logprob: {lp_auroc:.3f} | RC-AUC={lp_rc:.3f}")
    print(f"  REA:           {rea_auroc:.3f} | RC-AUC={rea_rc:.3f}")
    print(f"  ECS:           {ecs_auroc:.3f} | RC-AUC={ecs_rc:.3f}")
    print(f"  REA∧ECS:       {comb_auroc:.3f} | RC-AUC={comb_rc:.3f}")

    # Logprob IBEM detection (using median threshold)
    if n_ibem > 0:
        lp_thresh = float(np.median(logprob))
        lp_ibem_flag = float((logprob[ibem_mask] < lp_thresh).sum() / n_ibem)
        print(f"  Logprob IBEM detect (median thresh): {lp_ibem_flag:.3f}")
    else:
        lp_ibem_flag = float("nan")

    # E3: ECS flag by edit type
    edit_type_stats = {}
    for r in recs:
        if not ibem_mask[recs.index(r)]:
            continue
        by_type = r.get("ecs_by_type", {})
        for etype, score in by_type.items():
            if etype not in edit_type_stats:
                edit_type_stats[etype] = []
            edit_type_stats[etype].append(float(score))

    print(f"\nE3 edit type ECS flag rates on IBEM:")
    for etype, scores in sorted(edit_type_stats.items()):
        flagged = sum(1 for s in scores if s < 0.5)
        total = len(scores)
        print(f"  {etype}: {flagged}/{total} ({flagged/total:.3f})")

    print(f"\nLaTeX Table 1 row:")
    print(f"\\text{{{args.model_label}}} ECS & {ecs_auroc:.3f} & {ecs_flag_rate:.3f} & {ecs_rc:.3f} \\\\")
    print(f"\\text{{{args.model_label}}} REA$\\wedge$ECS & {comb_auroc:.3f} & {ecs_flag_rate:.3f} & {comb_rc:.3f} \\\\")


if __name__ == "__main__":
    main()
