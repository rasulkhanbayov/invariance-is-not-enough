"""Compute B3 (self-consistency) stats from sc_full results, merged with scored v1."""
import json, numpy as np
from sklearn.metrics import roc_auc_score

def load_jsonl(path):
    return [json.loads(l) for l in open(path)]

def risk_coverage_auc(scores, correct, n_thresh=200):
    """RC-AUC: lower is better. score = confidence (higher = more confident correct)."""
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
        return float('nan')
    rc_pts.sort()
    covs = [p[0] for p in rc_pts]
    risks = [p[1] for p in rc_pts]
    return float(np.trapz(risks, covs))

def bootstrap_auroc_ci(scores, correct, n=2000, rng_seed=42):
    rng = np.random.default_rng(rng_seed)
    scores = np.array(scores); correct = np.array(correct)
    n_samples = len(scores)
    aurocs = []
    for _ in range(n):
        idx = rng.integers(0, n_samples, size=n_samples)
        s, c = scores[idx], correct[idx]
        if len(np.unique(c)) < 2:
            continue
        aurocs.append(roc_auc_score(c, s))
    aurocs = np.array(aurocs)
    return float(np.mean(aurocs)), float(np.percentile(aurocs, 2.5)), float(np.percentile(aurocs, 97.5))

def main():
    scored = load_jsonl("/ephemeral/3-ACL/results/e1_qwen7b_seed0_scored.jsonl")
    sc_recs = load_jsonl("/ephemeral/3-ACL/results/b3_sc_full_v1.jsonl")

    sc_by_iid = {r["instance_id"]: r["sc_rate"] for r in sc_recs}
    matched = [(r, sc_by_iid[r["instance_id"]]) for r in scored if r["instance_id"] in sc_by_iid]
    print(f"Matched {len(matched)}/{len(scored)} scored instances with SC results")

    correct = np.array([int(r["correct_base"]) for r, _ in matched])
    sc_rates = np.array([sc for _, sc in matched])
    ibem_mask = np.array([bool(r.get("ibem_flag", False)) for r, _ in matched])

    # AUROC
    auroc, lo, hi = bootstrap_auroc_ci(sc_rates, correct)
    print(f"B3 AUROC: {auroc:.3f} [{lo:.3f}, {hi:.3f}]")

    # RC-AUC
    rcauc = risk_coverage_auc(sc_rates, correct)
    print(f"B3 RC-AUC: {rcauc:.3f}")

    # IBEM detection
    n_ibem = ibem_mask.sum()
    if n_ibem > 0:
        ibem_sc = sc_rates[ibem_mask]
        # SC flags with LOW sc_rate (inconsistency = low confidence)
        ibem_flag_rate = float((ibem_sc < 0.75).sum() / n_ibem)
        print(f"IBEM N={n_ibem}, SC flag rate (sc<0.75): {ibem_flag_rate:.3f}")
    else:
        ibem_flag_rate = float("nan")
        print("IBEM N=0 in this subset")

    print(f"\nLaTeX row (Table 1):")
    print(f"Self-consist.\\ (resample) & {auroc:.3f} & {ibem_flag_rate:.3f} & {rcauc:.3f} \\\\")

if __name__ == "__main__":
    main()
