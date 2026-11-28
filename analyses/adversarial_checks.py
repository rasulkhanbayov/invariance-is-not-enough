"""Adversarial audit (prompt 8): skeptical-reviewer checks on EXISTING outputs only (no inference).
B1 logprob format confound: outputs mix 'Answer: 83' and '83'; the stored mean logprob averages over all generated
   tokens, so the near-certain prefix tokens shift the score for format reasons. Label-free fix: percentile of logprob
   WITHIN each format group (bare / prefixed).
B2 Is ECS's gain just more re-rendering? ECS_data drops the zoom edit (instances with no data edit get 1.0, i.e. no
   evidence). Controls: REA^zoom (REA plus one more restyling, the zoom answer).
B3 Equal compute: REA from only 3 restylings (4 passes, as ECS) vs ECS; REA_3^ECS vs REA_7.
B4 Detection of ALL wrong answers (not only IBEM) at matched FPR 5/15%.
B5 Combination rule: min vs mean vs product of REA and ECS.
B6 Correctness tolerance 2/5/10% (labels change; signals fixed).
B7 Claude Sonnet 5: data edits vs the identity edit on the same wrong answers, and false flags.
Paired instance-level bootstrap, 1000 resamples. Pie value_read excluded. Run from the release root."""
import json, sys
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from exclusions import drop, skip
import numpy as np, pandas as pd
from collections import defaultdict
from scipy.stats import rankdata, binomtest
sys.path.insert(0, ".")
from rendequiv_metrics import auroc, detection_at_matched_fpr
from rendequiv_score import load_manifest_gt, apply_phi_g, answers_equal, UNPARSEABLE
MANS = {0: "rendeq_equiv_v1"} | {s: f"rendeq_equiv_v1_seed{s}" for s in range(1, 5)}
MODELS = {"e1_qwen7b": [0, 1, 2], "qwen3b": range(5), "internvl2": range(5)}
NB = 1000
def pct_within(x, grp):
    out = np.empty(len(x))
    for g in np.unique(grp):
        m = grp == g; out[m] = rankdata(x[m], method="average") / m.sum()
    return out
def ecdf(x): return rankdata(x, method="max") / len(x)
def ci(fn, n, seed=0):
    rng = np.random.default_rng(seed); v = [fn(rng.integers(0, n, n)) for _ in range(NB)]
    return np.percentile(v, [2.5, 97.5])
def num(x):
    try: return float(str(x).replace(",", ""))
    except Exception: return None
def close(u, v, tol): return u is not None and abs(u - v) <= tol * max(abs(v), 1e-9) if abs(v) > 1e-9 else (u is not None and abs(u - v) < 1e-9)

for m, seeds in MODELS.items():
    d = pd.read_csv(f"results/{m}_per_seed.csv")
    extra = []
    for sd in seeds:
        gt = load_manifest_gt(f"{MANS[sd]}/manifest.jsonl"); st = defaultdict(dict)
        for l in open(f"results/{m}_seed{sd}.jsonl"):
            r = json.loads(l)
            if r.get("record_type") == "invariance": st[r["instance_id"]][int(r["style_idx"])] = r
        for iid, by in st.items():
            if 0 not in by: continue
            b = by[0]["base_parsed"]; at = gt[iid]["answer_type"]
            oth = [by[k]["base_parsed"] for k in range(1, 8) if k in by and by[k]["base_parsed"] != UNPARSEABLE]
            o3 = [by[k]["base_parsed"] for k in range(1, 4) if k in by and by[k]["base_parsed"] != UNPARSEABLE]
            rea7 = np.mean([answers_equal(o, b, at) for o in oth]) if oth and b != UNPARSEABLE else np.nan
            rea3 = np.mean([answers_equal(o, b, at) for o in o3]) if o3 and b != UNPARSEABLE else np.nan
            a = gt[iid]["answer"]
            cor = {t: (close(num(b), float(a), t) if at == "numeric" else answers_equal(b, str(a), at)) if b != UNPARSEABLE else False for t in (.02, .05, .10)}
            extra.append(dict(seed=sd, template_id=iid, prefixed=str(by[0]["base_raw"]).strip().lower().startswith("answer"),
                              rea7=rea7, rea3=rea3, c02=cor[.02], c05=cor[.05], c10=cor[.10]))
    d = d.merge(pd.DataFrame(extra), on=["seed", "template_id"], how="left", validate="one_to_one")
    assert np.allclose(d.rea.fillna(-1), d.rea7.fillna(-1)), "REA reconstruction failed"
    assert (d.c05.astype(int) == d.correct).all(), "correctness reconstruction failed"
    d = drop(d)
    d = d[d.ecs.notna() & d.rea.notna() & d.logprob.notna()].reset_index(drop=True)
    c = d.correct.values.astype(int); n = len(c); rea, ecs, lp = d.rea.values, d.ecs.values, d.logprob.values
    fmt = d.prefixed.values.astype(int); comb = np.minimum(rea, ecs)
    print(f"\n######## {m}  N={n}  (REA and correctness reconstructed exactly from raw answers)")
    # B1
    acc_p, acc_b = c[fmt == 1].mean(), c[fmt == 0].mean()
    print(f" B1 format: prefixed {fmt.sum()} (accuracy {acc_p:.3f}), bare {n - fmt.sum()} (accuracy {acc_b:.3f}); "
          f"mean logprob prefixed {lp[fmt == 1].mean():.3f}, bare {lp[fmt == 0].mean():.3f}")
    lpa = pct_within(lp, fmt)
    for nm, s_ in (("logprob (as reported)", lp), ("logprob ranked within format", lpa), ("ECS", ecs)):
        print(f"    AUROC {nm}: {auroc(s_, c):.3f}" + "".join(f" | within {'prefixed' if g else 'bare'} {auroc(s_[fmt == g], c[fmt == g]):.3f}" for g in (0, 1)))
    lo, hi = ci(lambda s: auroc(ecs[s], c[s]) - auroc(lpa[s], c[s]), n)
    print(f"    ECS - format-ranked logprob: {auroc(ecs, c) - auroc(lpa, c):+.3f} [{lo:+.3f}, {hi:+.3f}]")
    rk_e, rk_l = np.minimum(ecdf(rea), ecdf(ecs)), np.minimum(ecdf(rea), ecdf(lpa))
    lo, hi = ci(lambda s: auroc(rk_e[s], c[s]) - auroc(rk_l[s], c[s]), n, 1)
    print(f"    rank(REA^ECS) {auroc(rk_e, c):.3f} vs rank(REA^format-ranked logprob) {auroc(rk_l, c):.3f}: {auroc(rk_e, c) - auroc(rk_l, c):+.3f} [{lo:+.3f}, {hi:+.3f}]")
    ib = (rea >= .75) & (c == 0)
    for bud in (.05, .15):
        o = detection_at_matched_fpr({"ECS": ecs, "logprob": lp, "logprob_fmt": lpa}, c, ib, bud)
        print(f"    IBEM at {int(bud*100)}%: " + "  ".join(f"{k} {v['detection']:.3f}@{v['realized_fpr']:.3f}" for k, v in o.items()))
    # B2
    data_ops = ["delete_max", "offset", "scale", "swap_labels"]
    R = np.vstack([np.where(d[f"applies_{op}"].fillna(0).values == 1, d[f"resid_{op}"].values, np.nan) for op in data_ops])
    has = (~np.isnan(R)).any(axis=0)
    ecs_data = np.where(has, 1 - np.nanmean(np.where(np.isnan(R), np.nan, R), axis=0) if has.any() else 1.0, 1.0)
    zoom_ok = 1 - d.resid_zoom.fillna(0).values
    comb_data = np.minimum(rea, ecs_data); rea_zoom = np.minimum(rea, zoom_ok)
    print(f" B2 AUROC: REA {auroc(rea, c):.3f} | REA^zoom (one more restyling) {auroc(rea_zoom, c):.3f} | REA^ECS {auroc(comb, c):.3f} | REA^ECS without zoom {auroc(comb_data, c):.3f}")
    for a_, b_, nm in ((rea, comb_data, "REA^ECS-no-zoom - REA"), (rea_zoom, comb_data, "REA^ECS-no-zoom - REA^zoom"), (comb_data, comb, "zoom's extra contribution")):
        lo, hi = ci(lambda s: auroc(b_[s], c[s]) - auroc(a_[s], c[s]), n, 2)
        print(f"    {nm}: {auroc(b_, c) - auroc(a_, c):+.3f} [{lo:+.3f}, {hi:+.3f}]")
    # B3
    r3 = d.rea3.values; ok3 = ~np.isnan(r3)
    print(f" B3 equal compute (4 passes each): REA_3 AUROC {auroc(r3[ok3], c[ok3]):.3f} vs ECS {auroc(ecs[ok3], c[ok3]):.3f}; "
          f"REA_3^ECS (7 passes) {auroc(np.minimum(r3, ecs)[ok3], c[ok3]):.3f} vs REA_7 (8 passes) {auroc(rea[ok3], c[ok3]):.3f}")
    r3f = np.where(ok3, r3, rea)
    lo3, hi3 = ci(lambda s: auroc(ecs[s], c[s]) - auroc(r3f[s], c[s]), n, 5)
    print(f"    ECS - REA_3 (same 4 passes): {auroc(ecs, c) - auroc(r3f, c):+.3f} [{lo3:+.3f}, {hi3:+.3f}]")
    lo, hi = ci(lambda s: auroc(np.minimum(r3, ecs)[s], c[s]) - auroc(rea[s], c[s]), n, 3)
    print(f"    REA_3^ECS - REA_7: {auroc(np.minimum(r3, ecs), c) - auroc(rea, c):+.3f} [{lo:+.3f}, {hi:+.3f}]")
    # B4
    allerr = c == 0
    for bud in (.05, .15):
        o = detection_at_matched_fpr({"REA": rea, "ECS": ecs, "logprob": lp, "logprob_fmt": lpa, "REA^ECS": comb}, c, allerr, bud)
        print(f" B4 all errors at {int(bud*100)}%: " + "  ".join(f"{k} {v['detection']:.3f}@{v['realized_fpr']:.3f}" for k, v in o.items()))
    # B8 within question type: does any signal win only by predicting the question type?
    qt = d.question_type.values; w = []
    for nm, s_ in (("REA", rea), ("ECS", ecs), ("logprob", lp), ("REA^ECS", comb)):
        vals = [(auroc(s_[qt == q], c[qt == q]), (qt == q).sum()) for q in np.unique(qt) if 0 < c[qt == q].mean() < 1]
        w.append(f"{nm} {sum(a * k for a, k in vals) / sum(k for _, k in vals):.3f}")
    prior = pd.Series(c).groupby(qt).transform("mean").values
    print(f" B8 AUROC within question type (size-weighted): " + "  ".join(w) + f" | question-type accuracy alone (uses labels): {auroc(prior, c):.3f}")
    # B5
    print(f" B5 combination rule AUROC: min {auroc(comb, c):.3f}  mean {auroc((rea + ecs) / 2, c):.3f}  product {auroc(rea * ecs, c):.3f}")
    # B6
    for t in ("c02", "c10"):
        cc = d[t].values.astype(int)
        lo, hi = ci(lambda s: auroc(comb[s], cc[s]) - auroc(rea[s], cc[s]), n, 4)
        print(f" B6 correctness at {t[1:]}%: accuracy {cc.mean():.3f}; AUROC REA {auroc(rea, cc):.3f} ECS {auroc(ecs, cc):.3f} logprob {auroc(lp, cc):.3f} "
              f"REA^ECS {auroc(comb, cc):.3f}; gain over REA {auroc(comb, cc) - auroc(rea, cc):+.3f} [{lo:+.3f}, {hi:+.3f}]")

# B7 Claude Sonnet 5 (seed 0, equivariance only): data edits vs identity edit on the same wrong answers
print("\n######## Claude Sonnet 5, seed 0")
gt = load_manifest_gt(f"{MANS[0]}/manifest.jsonl"); P = defaultdict(list)
OPQ = {json.loads(l)["instance_id"]: json.loads(l)["question"]["params"].get("op", "") for l in open(f"{MANS[0]}/manifest.jsonl")}
for l in open("results/claudesonnet5_seed0.jsonl"):
    r = json.loads(l); P[r["instance_id"]].append(r)
rows = []
for iid, recs in P.items():
    if skip(0, iid): continue
    g = gt.get(iid); b = recs[0].get("base_parsed", UNPARSEABLE)
    if not g or b in (UNPARSEABLE, None): continue
    row = {"wrong": not answers_equal(str(b), str(g["answer"]), g["answer_type"]), "num": g["answer_type"] == "numeric"}
    for r in recs:
        eid, op = r.get("edit_id"), r.get("edit_operator")
        if not eid or eid not in g["edit_phi"]: continue
        e = r.get("edit_parsed", UNPARSEABLE)
        if e in (UNPARSEABLE, None): continue
        ph = g["edit_phi"][eid]; tt = apply_phi_g(str(b), ph["phi_type"], ph["params"], g["answer_type"])
        if tt in (None, UNPARSEABLE): continue
        if op == "offset" and OPQ[iid] == "difference": op = "offset_diff"
        row[op] = int(not answers_equal(str(e), str(tt), g["answer_type"]))
    rows.append(row)
S = pd.DataFrame(rows)
data = S[["scale", "offset", "swap_labels", "delete_max"]].max(axis=1, skipna=True)
for nm, msk in (("all wrong", S.wrong), ("numeric wrong", S.wrong & S.num)):
    sub = S[msk & S.zoom.notna()]; dd = data[sub.index]
    print(f"  {nm} (n={len(sub)}): zoom fires {int(sub.zoom.sum())}, any data edit fires {int(dd.sum())}; "
          f"data-only {int(((dd == 1) & (sub.zoom == 0)).sum())}, zoom-only {int(((dd == 0) & (sub.zoom == 1)).sum())}")
cor = S[~S.wrong & S.zoom.notna()]
print(f"  correct (n={len(cor)}): zoom fires {int(cor.zoom.sum())}, any data edit fires {int(data[cor.index].sum())}")
num_w = S[S.wrong & S.num & S.scale.notna() & S.zoom.notna()]
b10, b01 = int(((num_w.scale == 1) & (num_w.zoom == 0)).sum()), int(((num_w.scale == 0) & (num_w.zoom == 1)).sum())
print(f"  scale vs zoom on numeric wrong answers: scale-only {b10}, zoom-only {b01}, McNemar p={binomtest(b10, b10 + b01, .5).pvalue if b10 + b01 else 1:.2g}")
