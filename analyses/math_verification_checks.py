"""Mathematical verification (prompt 6). Run from the release root with the rendequiv env.
1. Recompute every interval / p-value the paper states for Table 1 and the restriction paragraph.
2. Instance-level robustness: edits on one instance are NOT independent, but the paper's Fisher tests treat
   edit applications as independent units. Re-test each ordering claim with instance as the unit:
   (a) numeric vs identity: paired exact sign test on numeric IBEM instances (mean numeric residual vs zoom residual)
   (b) numeric vs swap: permutation test (100k) on disjoint instance sets, per-instance mean numeric residual vs swap residual
   (c) scale vs offset: exact McNemar on instances carrying both
3. Composition remark in S_5 for adjacent vs non-adjacent swaps; REA levels; a*=0 cases; zero targets."""
import json, itertools, math
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from exclusions import drop, skip
import numpy as np, pandas as pd
from scipy.stats import fisher_exact, binomtest, beta as B
MANS = {0: "rendeq_equiv_v1"} | {s: f"rendeq_equiv_v1_seed{s}" for s in range(1, 5)}
OP = {}
for s, d in MANS.items():
    for l in open(f"{d}/manifest.jsonl"):
        r = json.loads(l); OP[(s, r["instance_id"])] = r["question"]["params"].get("op", "")
def cp(k, n, a=.05): return (0.0 if k == 0 else B.ppf(a/2, k, n-k+1), 1.0 if k == n else B.ppf(1-a/2, k+1, n-k))
def F(k1, n1, k2, n2): return fisher_exact([[k1, n1-k1], [k2, n2-k2]])[1]
print("1. stated statistics (primary model)")
for nm, k, n in (("zoom", 13, 60), ("swap", 2, 31), ("offset on difference", 1, 6), ("delete-max", 4, 24), ("offset", 10, 21), ("scale", 20, 27), ("no edit fires", 28, 60)):
    lo, hi = cp(k, n); print(f"   {nm:22s} {k}/{n} = {k/n:.3f}  CP95 [{lo:.3f}, {hi:.3f}]")
for nm, a in (("numeric vs zoom", (30, 48, 13, 60)), ("numeric vs swap", (30, 48, 2, 31)), ("scale vs offset", (20, 27, 10, 21)),
              ("restriction: numeric vs non-numeric, before", (30, 48, 15, 91)), ("restriction: after", (28, 45, 12, 88))):
    p = F(*a); print(f"   {nm:45s} Fisher p={p:.3g}  x3={min(1, 3*p):.3g}")
rng = np.random.default_rng(0)
print("\n2. instance-level tests (IBEM, pie value_read excluded; offset on difference questions counted as identity, not numeric)")
for m in ("e1_qwen7b", "qwen3b", "internvl2"):
    d = pd.read_csv(f"results/{m}_per_seed.csv")
    d = drop(d)
    d = d[(d.rea >= .75) & (d.correct == 0)].reset_index(drop=True)
    nod = np.array([OP[(s, t)] != "difference" for s, t in zip(d.seed, d.template_id)])
    rs = np.where(d.applies_scale == 1, d.resid_scale, np.nan)
    ro = np.where((d.applies_offset == 1) & nod, d.resid_offset, np.nan)
    rz = np.where(d.applies_zoom == 1, d.resid_zoom, np.nan)
    rw = np.where(d.applies_swap_labels == 1, d.resid_swap_labels, np.nan)
    num = np.nanmean(np.vstack([rs, ro]), axis=0)          # per-instance share of numeric edits firing
    isnum = ~np.isnan(num)
    # edit-level pooled (what the paper reports)
    kn, nn = int(np.nansum(rs) + np.nansum(ro)), int((~np.isnan(rs)).sum() + (~np.isnan(ro)).sum())
    kz, nz = int(np.nansum(rz)), int((~np.isnan(rz)).sum()); kw, nw = int(np.nansum(rw)), int((~np.isnan(rw)).sum())
    print(f" {m}: IBEM n={len(d)}; edit-level numeric {kn}/{nn}, zoom {kz}/{nz}, swap {kw}/{nw}")
    print(f"   edit-level Fisher x3: num>zoom {min(1,3*F(kn,nn,kz,nz)):.2g}  num>swap {min(1,3*F(kn,nn,kw,nw)):.2g}")
    # (a) paired sign test on numeric instances
    diff = num[isnum] - rz[isnum]; pos, neg = int((diff > 0).sum()), int((diff < 0).sum())
    pa = binomtest(pos, pos + neg, .5).pvalue if pos + neg else 1.0
    print(f"   (a) numeric vs zoom, paired on {isnum.sum()} numeric instances: numeric higher on {pos}, zoom higher on {neg}; sign test p={pa:.2g} x3={min(1,3*pa):.2g}")
    # (b) permutation test, disjoint instances
    x, y = num[isnum], rw[~np.isnan(rw)]; obs = x.mean() - y.mean(); pool = np.concatenate([x, y]); nx = len(x); cnt = 0; R = 100000
    for _ in range(R):
        rng.shuffle(pool); cnt += abs(pool[:nx].mean() - pool[nx:].mean()) >= abs(obs) - 1e-12
    pb = (cnt + 1) / (R + 1)
    print(f"   (b) numeric ({nx} inst, mean {x.mean():.3f}) vs swap ({len(y)} inst, mean {y.mean():.3f}): permutation p={pb:.2g} x3={min(1,3*pb):.2g}")
    # (c) McNemar scale vs offset
    both = ~np.isnan(rs) & ~np.isnan(ro); b10, b01 = int(((rs == 1) & (ro == 0) & both).sum()), int(((rs == 0) & (ro == 1) & both).sum())
    pc = binomtest(b10, b10 + b01, .5).pvalue if b10 + b01 else 1.0
    print(f"   (c) scale vs offset on {both.sum()} instances: scale-only {b10}, offset-only {b01}; exact McNemar p={pc:.2g} x3={min(1,3*pc):.2g}")

print("\n3. composition remark in S_5")
def comp(p, q): return tuple(p[q[i]] for i in range(len(q)))
def cent(G, P): return [e for e in P if all(comp(e, g) == comp(g, e) for g in G)]
P5 = list(itertools.permutations(range(5))); cyc = (1, 2, 3, 4, 0)
for a, b in ((0, 1), (0, 2)):
    s = list(range(5)); s[a], s[b] = b, a; s = tuple(s)
    print(f"   swap ({a} {b}) with cycle (0 1 2 3 4): jointly {len(cent([s, cyc], P5))}; composition s.c {len(cent([comp(s, cyc)], P5))}, c.s {len(cent([comp(cyc, s)], P5))}")
print("\n4. REA levels that are not k/7 (unparseable restylings shrink the denominator)")
for m in ("e1_qwen7b", "qwen3b", "internvl2"):
    d = pd.read_csv(f"results/{m}_per_seed.csv"); v = d.rea.dropna().values
    off = ~np.isclose((v * 7) % 1, 0) & ~np.isclose((v * 7) % 1, 1)
    ib_alt = ((d.rea >= .75) & (d.correct == 0)).values & np.r_[off, np.zeros(len(d) - len(off), bool)] if len(off) == len(d) else None
    print(f"   {m}: {int(off.sum())} of {len(v)} rows have REA not a multiple of 1/7; values {sorted(set(np.round(v[off], 3)))}")
print("\n5. zero targets in ECS comparisons (code then requires exact equality)")
for m in ("e1_qwen7b", "qwen3b", "internvl2"):
    z = n = 0
    for sd in ([0, 1, 2] if m == "e1_qwen7b" else range(5)):
        for l in open(f"results/{m}_seed{sd}.jsonl"):
            r = json.loads(l)
            if r.get("record_type") != "ecs" or r.get("answer_type") != "numeric": continue
            try: b = float(str(r["base_parsed"]).replace(",", ""))
            except Exception: continue
            n += 1; z += abs(b) < 1e-9
    print(f"   {m}: numeric edit comparisons with base answer 0: {z} of {n}")

print("\n6. zoom firing on numeric vs categorical IBEM errors (why the edit-level numeric-vs-zoom gap is confounded)")
for m in ("e1_qwen7b", "qwen3b", "internvl2"):
    d = pd.read_csv(f"results/{m}_per_seed.csv")
    d = drop(d)
    d = d[(d.rea >= .75) & (d.correct == 0)]
    for at, qs in (("numeric", ("value_read", "arithmetic")), ("categorical", ("extremum", "comparison", "trend_sign"))):
        s = d[d.question_type.isin(qs) & (d.applies_zoom == 1)]
        print(f"   {m:10s} zoom fires on {at:11s} IBEM errors: {int(s.resid_zoom.sum())}/{len(s)}")

print("\n7. ChartQA pilot: scale vs offset inconsistency, paired on items answered in both runs (exact McNemar)")
def load(f):
    out = {}
    for l in open(f):
        r = json.loads(l)
        if r.get("status") == "ok" and r.get("ecs") not in (None, ""): out[(r["model"], r["chartqa_index"])] = float(r["ecs"])
    return out
A, Bo = load("results/chartqa_pilot_n300.jsonl"), load("results/chartqa_pilot_offset_n300.jsonl")
for mod in sorted({k[0] for k in A}):
    ks = [k for k in A if k[0] == mod and k in Bo]
    s_only = sum(A[k] == 0 and Bo[k] == 1 for k in ks); o_only = sum(A[k] == 1 and Bo[k] == 0 for k in ks)
    p = binomtest(s_only, s_only + o_only, .5).pvalue if s_only + o_only else 1.0
    print(f"   {mod}: {len(ks)} paired items; inconsistent under scale {sum(A[k]==0 for k in ks)}, under offset {sum(Bo[k]==0 for k in ks)}; discordant {s_only}/{o_only}; McNemar p={p:.2g}")

print("\n8. robustness of the paired numeric-vs-zoom comparison on numeric IBEM errors")
from scipy.stats import wilcoxon
for m in ("e1_qwen7b", "qwen3b", "internvl2"):
    d = pd.read_csv(f"results/{m}_per_seed.csv")
    d = drop(d)
    d = d[(d.rea >= .75) & (d.correct == 0)].reset_index(drop=True)
    nod = np.array([OP[(s, t)] != "difference" for s, t in zip(d.seed, d.template_id)])
    out = []
    for nm, msk, col in (("scale", d.applies_scale == 1, "resid_scale"), ("offset", (d.applies_offset == 1) & nod, "resid_offset")):
        s = d[msk & (d.applies_zoom == 1)]
        b10, b01 = int(((s[col] == 1) & (s.resid_zoom == 0)).sum()), int(((s[col] == 0) & (s.resid_zoom == 1)).sum())
        out.append(f"{nm} vs zoom: {int(s[col].sum())}/{len(s)} vs {int(s.resid_zoom.sum())}/{len(s)}, discordant {b10}/{b01}, McNemar p={binomtest(b10, b10+b01, .5).pvalue:.2g}")
    rs = np.where(d.applies_scale == 1, d.resid_scale, np.nan); ro = np.where((d.applies_offset == 1) & nod, d.resid_offset, np.nan)
    num = np.nanmean(np.vstack([rs, ro]), axis=0); k = ~np.isnan(num)
    diff = num[k] - d.resid_zoom.values[k]; w = wilcoxon(diff[diff != 0]).pvalue
    print(f"   {m}: " + " | ".join(out) + f" | Wilcoxon on per-instance differences p={w:.2g}")

print("\n9. Table 2 note g: matched-FPR thresholds of ECS and min(REA,ECS), primary model, 5% budget (flag score <= t)")
d = pd.read_csv("results/e1_qwen7b_per_seed.csv"); d = drop(d)
c = d.correct.values; comb = np.minimum(d.rea.values, d.ecs.values)
for nm, s in (("ECS", d.ecs.values), ("min(REA,ECS)", comb), ("REA", d.rea.values)):
    best = max((t for t in np.unique(s[~np.isnan(s)]) if np.nanmean(s[c == 1] <= t) <= .05 + 1e-12), default=None)
    print(f"   {nm}: largest threshold within 5% = {best}")
