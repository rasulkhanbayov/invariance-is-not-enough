"""Adversarial audit, B8 follow-up: bootstrap CIs for AUROC differences computed WITHIN question type
(size-weighted mean of per-type AUROCs; types where everything is right or wrong are skipped). 1000 paired resamples."""
import json, sys
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from exclusions import drop, skip
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from rendequiv_metrics import auroc
def wauc(s, c, qt):
    num = den = 0.0
    for q in np.unique(qt):
        m = qt == q
        if 0 < c[m].mean() < 1: num += auroc(s[m], c[m]) * m.sum(); den += m.sum()
    return num / den
for m in ("e1_qwen7b", "qwen3b", "internvl2"):
    d = pd.read_csv(f"results/{m}_per_seed.csv")
    d = drop(d)
    d = d[d.ecs.notna() & d.rea.notna() & d.logprob.notna()].reset_index(drop=True)
    c = d.correct.values.astype(int); qt = d.question_type.values; S = {"REA": d.rea.values, "ECS": d.ecs.values, "logprob": d.logprob.values}
    S["REA^ECS"] = np.minimum(S["REA"], S["ECS"]); n = len(c); rng = np.random.default_rng(0)
    pairs = (("REA", "REA^ECS"), ("logprob", "REA^ECS"), ("REA", "ECS"), ("logprob", "ECS"))
    boots = {p: [] for p in pairs}
    for _ in range(1000):
        s = rng.integers(0, n, n)
        for a, b in pairs: boots[(a, b)].append(wauc(S[b][s], c[s], qt[s]) - wauc(S[a][s], c[s], qt[s]))
    print(f"{m}: within-type AUROC " + "  ".join(f"{k} {wauc(v, c, qt):.3f}" for k, v in S.items()))
    for a, b in pairs:
        lo, hi = np.percentile(boots[(a, b)], [2.5, 97.5])
        print(f"   {b} - {a}: {wauc(S[b], c, qt) - wauc(S[a], c, qt):+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print("   per type (n, accuracy, AUROC REA/ECS/logprob/REA^ECS): " + " | ".join(
        f"{q} {int((qt==q).sum())} {c[qt==q].mean():.2f} " + "/".join(f"{auroc(S[k][qt==q], c[qt==q]):.2f}" for k in S) for q in np.unique(qt) if 0 < c[qt==q].mean() < 1))
