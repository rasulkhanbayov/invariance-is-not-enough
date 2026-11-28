"""Claim-evidence audit (prompt 7): uncertainty for headline claims that the paper states without an interval,
plus one control. Existing per-instance CSVs only, no new inference. Pie value_read excluded. Run from the release root.
1. Paired instance-level bootstrap CIs (2000 resamples) on AUROC differences: comb vs each single signal, ECS vs REA/logprob.
2. Control: is ECS a better complement to REA than token logprob? Label-free rank combination
   min(F_REA(REA), F_X(X)), F = empirical CDF over all instances (no labels), for X in {ECS, logprob}.
3. RC-AUC difference comb vs REA, bootstrap CI.
4. Matched-FPR IBEM detection (5%, 15%): bootstrap CIs for ECS, logprob and ECS - logprob, threshold re-selected per resample."""
import sys
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from exclusions import drop, skip
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from rendequiv_metrics import auroc, risk_coverage, detection_at_matched_fpr
from scipy.stats import rankdata
B = 2000
def ecdf(x): return rankdata(x, method="max") / len(x)
def boot(fn, n, seed=0):
    rng = np.random.default_rng(seed); out = []
    for _ in range(B): out.append(fn(rng.integers(0, n, n)))
    out = np.array(out, float); return np.nanpercentile(out, [2.5, 97.5])
for m in ("e1_qwen7b", "qwen3b", "internvl2"):
    d = pd.read_csv(f"results/{m}_per_seed.csv")
    d = drop(d)
    d = d[d.ecs.notna() & d.rea.notna() & d.logprob.notna()].reset_index(drop=True)
    c = d.correct.values.astype(int); rea, ecs, lp = d.rea.values, d.ecs.values, d.logprob.values
    comb = np.minimum(rea, ecs); rk_e = np.minimum(ecdf(rea), ecdf(ecs)); rk_l = np.minimum(ecdf(rea), ecdf(lp))
    S = {"REA": rea, "ECS": ecs, "logprob": lp, "REA^ECS": comb, "rank(REA^ECS)": rk_e, "rank(REA^logprob)": rk_l}
    n = len(c); print(f"\n== {m}  N={n}")
    print("   AUROC " + "  ".join(f"{k}={auroc(v, c):.3f}" for k, v in S.items()))
    for a, b in (("logprob", "REA^ECS"), ("REA", "REA^ECS"), ("REA", "ECS"), ("logprob", "ECS"), ("rank(REA^logprob)", "rank(REA^ECS)"), ("rank(REA^logprob)", "REA^ECS")):
        lo, hi = boot(lambda s: auroc(S[b][s], c[s]) - auroc(S[a][s], c[s]), n)
        print(f"   AUROC {b} - {a}: {auroc(S[b], c) - auroc(S[a], c):+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
    rc = lambda s, x: risk_coverage(x[s], c[s])[2]
    lo, hi = boot(lambda s: rc(s, comb) - rc(s, rea), n)
    print(f"   RC-AUC REA^ECS - REA: {risk_coverage(comb, c)[2] - risk_coverage(rea, c)[2]:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  (negative = better)")
    ib = (rea >= .75) & (c == 0)
    for bud in (.05, .15):
        def det(s, name):
            o = detection_at_matched_fpr({name: S[name][s]}, c[s], ib[s], bud); return o[name]["detection"]
        pe, pl = det(np.arange(n), "ECS"), det(np.arange(n), "logprob")
        ce = boot(lambda s: det(s, "ECS"), n, 1); cl = boot(lambda s: det(s, "logprob"), n, 2); cd = boot(lambda s: det(s, "ECS") - det(s, "logprob"), n, 3)
        print(f"   IBEM detection at {int(bud*100)}% budget: ECS {pe:.3f} [{ce[0]:.3f},{ce[1]:.3f}]  logprob {pl:.3f} [{cl[0]:.3f},{cl[1]:.3f}]  diff {pe-pl:+.3f} [{cd[0]:+.3f},{cd[1]:+.3f}]")

print("\n5. Sensitivity of the IBEM results to the REA cutoff (0.75 = at least 6 of 7 agree; 1.0 = all 7 agree)")
import json
MANS = {0: "rendeq_equiv_v1"} | {s: f"rendeq_equiv_v1_seed{s}" for s in range(1, 5)}
OP = {}
for s_, dd in MANS.items():
    for l in open(f"{dd}/manifest.jsonl"):
        r = json.loads(l); OP[(s_, r["instance_id"])] = r["question"]["params"].get("op", "")
for m in ("e1_qwen7b", "qwen3b", "internvl2"):
    d = pd.read_csv(f"results/{m}_per_seed.csv")
    d = drop(d)
    nod = np.array([OP[(s_, t)] != "difference" for s_, t in zip(d.seed, d.template_id)])
    for thr in (0.75, 1.0):
        ib = ((d.rea >= thr - 1e-9) & (d.correct == 0)).values
        def rate(op, extra=None):
            msk = ib & (d[f"applies_{op}"].fillna(0).values == 1) & d[f"resid_{op}"].notna().values
            if extra is not None: msk &= extra
            return int((d[f"resid_{op}"].values[msk] == 1).sum()), int(msk.sum())
        z, w, sc, of = rate("zoom"), rate("swap_labels"), rate("scale"), rate("offset", nod)
        anyr = (d[[c_ for c_ in d.columns if c_.startswith("resid_")]].fillna(0).sum(axis=1) > 0).values
        print(f"   {m:10s} REA>={thr:.2f}: IBEM n={ib.sum():3d}  zoom {z[0]}/{z[1]}  swap {w[0]}/{w[1]}  scale {sc[0]}/{sc[1]}  offset {of[0]}/{of[1]}"
              f"  ECS<0.5 {int((d.ecs.values < .5)[ib].sum())}/{ib.sum()}  any-residual {int(anyr[ib].sum())}/{ib.sum()}")

print("\n6. Power planning for the paired numeric-vs-identity sign test (exact binomial, two-sided alpha 0.05, power 0.8)")
from scipy.stats import binom
def n_needed(p, alpha=.05, power=.8):
    for n in range(10, 2000):
        k = int(binom.ppf(alpha / 2, n, .5))           # reject if X <= k-1 or X >= n-k+1 (symmetric)
        while binom.cdf(k, n, .5) > alpha / 2: k -= 1
        pw = binom.cdf(k, n, p) + binom.sf(n - k - 1, n, p)
        if pw >= power: return n
for nm, a, b, ninst in (("Qwen2.5-VL-7B", 13, 8, 27), ("Qwen2.5-VL-3B", 19, 11, 41), ("InternVL2-8B", 12, 4, 32)):
    p = a / (a + b); nd = n_needed(p); per = (a + b) / ninst
    print(f"   {nm}: observed share numeric-higher among discordant {p:.2f}; discordant pairs needed {nd}; "
          f"numeric IBEM instances needed ~{nd/per:.0f} (now {ninst}, {per:.2f} discordant per instance)")
