"""Analysis of the pre-registered GPU runs A-1..A-4 (preregistration_gpu_runs.md). Written before any output existed.
Run from the release root with the rendequiv env:
    python analyses/analyze_gpu_runs.py
Sections whose output files are missing are skipped with a message."""
import json, os, sys
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from exclusions import drop, skip
import numpy as np, pandas as pd
from collections import defaultdict
from scipy.stats import binomtest, rankdata
sys.path.insert(0, ".")
from rendequiv_metrics import auroc, detection_at_matched_fpr
from rendequiv_score import load_manifest_gt, score_instance, apply_phi_g, answers_equal, UNPARSEABLE
MANS = {0: "rendeq_equiv_v1"} | {s: f"rendeq_equiv_v1_seed{s}" for s in range(1, 5)}
TAGS = {"qwen7b": ("e1_qwen7b", [0, 1, 2]), "qwen3b": ("qwen3b", range(5)), "internvl2": ("internvl2", range(5))}
NB = 1000; rng = np.random.default_rng(0)
OPQ = {}
for s_, d_ in MANS.items():
    for l in open(f"{d_}/manifest.jsonl"):
        r = json.loads(l); OPQ[(s_, r["instance_id"])] = r["question"]["params"].get("op", "")

def wauc(s, c, qt):
    num = den = 0.0
    for q in np.unique(qt):
        m = qt == q
        if 0 < c[m].mean() < 1: num += auroc(s[m], c[m]) * m.sum(); den += m.sum()
    return num / den
def ci_diff(f, n):
    v = []
    for _ in range(NB):
        s = rng.integers(0, n, n); v.append(f(s))
    return np.percentile(v, [2.5, 97.5])
def ecdf(x): return rankdata(x, method="max") / len(x)
def load_csv(tag):
    d = pd.read_csv(f"results/{TAGS[tag][0]}_per_seed.csv")
    return drop(d)
def base_answers(tag):
    out = {}
    for sd in TAGS[tag][1]:
        for l in open(f"results/{TAGS[tag][0]}_seed{sd}.jsonl"):
            r = json.loads(l)
            if r.get("record_type") == "invariance" and int(r.get("style_idx", -1)) == 0: out[(sd, r["instance_id"])] = r["base_parsed"]
    return out
def mcnemar(a, b):
    x, y = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    return x, y, (binomtest(x, x + y, .5).pvalue if x + y else 1.0)

# ------------------------------------------------------------------ A-1
print("=" * 30, "A-1 text-over-table cross-check")
for tag in ("qwen7b", "qwen3b"):
    f = f"results/a1_table_{tag}.jsonl"
    if not os.path.exists(f): print(f"  {tag}: {f} missing, skipped"); continue
    T = {(int(r["seed"]), r["instance_id"]): r["table_parsed"] for r in map(json.loads, open(f))}
    d = load_csv(tag); B = base_answers(tag); gts = {s: load_manifest_gt(f"{MANS[s]}/manifest.jsonl") for s in TAGS[tag][1]}
    agree, tcor = [], []
    for s, t in zip(d.seed, d.template_id):
        g = gts[s][t]; tp = T.get((s, t), UNPARSEABLE); b = B[(s, t)]
        agree.append(int(tp != UNPARSEABLE and b != UNPARSEABLE and answers_equal(str(tp), str(b), g["answer_type"])))
        tcor.append(int(tp != UNPARSEABLE and answers_equal(str(tp), str(g["answer"]), g["answer_type"])))
    d["agree"], d["tcor"] = agree, tcor
    d = d[d.ecs.notna() & d.rea.notna()].reset_index(drop=True)
    c = d.correct.values.astype(int); qt = d.question_type.values; ag = d.agree.values.astype(float); e = d.ecs.values; rea = d.rea.values; n = len(c)
    print(f"  {tag}: N={n} table-answer accuracy {d.tcor.mean():.3f} (chart accuracy {c.mean():.3f}); agreement {ag.mean():.3f}")
    print(f"    pooled AUROC agree {auroc(ag, c):.3f}  ECS {auroc(e, c):.3f} | within type agree {wauc(ag, c, qt):.3f}  ECS {wauc(e, c, qt):.3f}")
    lo, hi = ci_diff(lambda s: wauc(ag[s], c[s], qt[s]) - wauc(e[s], c[s], qt[s]), n)
    print(f"    PRIMARY within-type AUROC agree - ECS: {wauc(ag, c, qt) - wauc(e, c, qt):+.3f} [{lo:+.3f}, {hi:+.3f}]")
    ra, re_ = np.minimum(rea, ag), np.minimum(rea, e)
    lo, hi = ci_diff(lambda s: auroc(ra[s], c[s]) - auroc(re_[s], c[s]), n)
    print(f"    min(REA,agree) {auroc(ra, c):.3f} vs min(REA,ECS) {auroc(re_, c):.3f}: {auroc(ra, c) - auroc(re_, c):+.3f} [{lo:+.3f}, {hi:+.3f}]")
    ib = (rea >= .75) & (c == 0)
    for bud in (.05, .15):
        o = detection_at_matched_fpr({"agree": ag, "ECS": e}, c, ib, bud)
        print(f"    IBEM at {int(bud*100)}%: " + "  ".join(f"{k} {v['detection']:.3f}@{v['realized_fpr']:.3f}" for k, v in o.items()))
    print("    by type (n, table acc, chart acc, AUROC agree/ECS): " + " | ".join(
        f"{q} {int((qt==q).sum())} {d.tcor.values[qt==q].mean():.2f} {c[qt==q].mean():.2f} " +
        (f"{auroc(ag[qt==q], c[qt==q]):.2f}/{auroc(e[qt==q], c[qt==q]):.2f}" if 0 < c[qt == q].mean() < 1 else "n/a") for q in np.unique(qt)))

# ------------------------------------------------------------------ A-2
print("=" * 30, "A-2 power: numeric edits vs zoom on the same invariance-blind errors")
def score_power(tag, seeds, manifest_dir, prefix):
    rows = []
    for sd in seeds:
        f = f"results/{prefix}_seed{sd}.jsonl"
        if not os.path.exists(f): continue
        gt = load_manifest_gt(f"{manifest_dir(sd)}/manifest.jsonl"); ops = {}
        for l in open(f"{manifest_dir(sd)}/manifest.jsonl"):
            r = json.loads(l); ops[r["instance_id"]] = r["question"]["params"].get("op", "")
        recs = defaultdict(list)
        for l in open(f): r = json.loads(l); recs[r["instance_id"]].append(r)
        for iid, rr in recs.items():
            g = gt[iid]
            if g["answer_type"] != "numeric" or skip(sd, iid, g["family"], g["qtype"], {"op": ops[iid]}): continue
            sc = score_instance(iid, g, rr)
            if sc is None or np.isnan(sc["rea"]): continue
            res = {g["edit_phi"][k]["operator"]: 1 - v for k, v in sc["ecs_by_edit"].items()}
            num = [res[o] for o in ("scale",) if o in res] + ([res["offset"]] if "offset" in res and ops[iid] != "difference" else [])
            rows.append(dict(seed=sd, iid=iid, wrong=not sc["correct_base"], rea=sc["rea"], zoom=res.get("zoom", np.nan),
                             scale=res.get("scale", np.nan), offset=res.get("offset", np.nan) if ops[iid] != "difference" else np.nan,
                             num=np.mean(num) if num else np.nan))
    return pd.DataFrame(rows)
def a2_report(D, label, one_sided):
    if D.empty: print(f"  {label}: no outputs, skipped"); return
    P = D[D.wrong & (D.rea >= .75) & D.zoom.notna() & D.num.notna()]
    diff = P.num - P.zoom; pos, neg = int((diff > 0).sum()), int((diff < 0).sum())
    p = binomtest(pos, pos + neg, .5, alternative="greater" if one_sided else "two-sided").pvalue if pos + neg else 1.0
    s = P[P.scale.notna()]; o = P[P.offset.notna()]
    xs, ys, ps = mcnemar(s.scale.values, s.zoom.values); xo, yo, po = mcnemar(o.offset.values, o.zoom.values)
    print(f"  {label}: numeric instances {len(D)}, invariance-blind numeric errors {len(P)} (planned >= 177); "
          f"numeric higher {pos}, zoom higher {neg}, ties {len(P) - pos - neg}; sign test {'one' if one_sided else 'two'}-sided p={p:.3g}")
    print(f"     rates: numeric edits {np.nanmean(P[['scale','offset']].values):.3f}, zoom {P.zoom.mean():.3f} | "
          f"scale vs zoom {xs}/{ys} p={ps:.2g} | offset vs zoom {xo}/{yo} p={po:.2g}")
new7 = score_power("qwen7b", range(5, 29), lambda s: f"rendeq_power_seed{s}", "power_qwen7b")
a2_report(new7, "PRIMARY Qwen2.5-VL-7B, new seeds 5-28", True)
old7 = score_power("qwen7b", [0, 1, 2], lambda s: MANS[s], "e1_qwen7b")
if not new7.empty: a2_report(pd.concat([old7, new7]), "secondary: pooled with seeds 0-2", False)
for tag in ("qwen3b", "internvl2"):
    a2_report(score_power(tag, range(5, 29), lambda s: f"rendeq_power_seed{s}", f"power_{tag}"), f"secondary {tag}, new seeds", False)

# ------------------------------------------------------------------ A-3
print("=" * 30, "A-3 larger offset (delta = mean plotted value)")
for tag in ("qwen7b", "qwen3b", "internvl2"):
    files = [f"results/bigoffset_{tag}_seed{s}.jsonl" for s in TAGS[tag][1]]
    if not all(os.path.exists(f) for f in files): print(f"  {tag}: outputs missing, skipped"); continue
    B = base_answers(tag); big, same = {}, []
    for s, f in zip(TAGS[tag][1], files):
        gt = load_manifest_gt(f"{MANS[s]}/bigoffset_manifest.jsonl")
        for r in map(json.loads, open(f)):
            k = (s, r["instance_id"]); ob = B[k]; same.append(r["base_parsed"] == ob)
            ph = gt[r["instance_id"]]["edit_phi"][r["edit_id"]]
            t = apply_phi_g(ob, ph["phi_type"], ph["params"], "numeric")
            big[k] = int(not (t not in (None, UNPARSEABLE) and answers_equal(str(r["edit_parsed"]), str(t), "numeric")))
    d = load_csv(tag); d["big"] = [big.get((s, t), np.nan) for s, t in zip(d.seed, d.template_id)]
    m = d.big.notna() & d.resid_zoom.notna() & d.resid_offset.notna()
    c = d.correct.values.astype(int); ib = ((d.rea >= .75) & (d.correct == 0)).values
    print(f"  {tag}: {int(d.big.notna().sum())} instances; re-run base answer equals original on {np.mean(same):.3f}")
    P = d[m & ib]; xz, yz, pz = mcnemar(P.big.values, P.resid_zoom.values); xo, yo, po = mcnemar(P.big.values, P.resid_offset.values)
    print(f"    {'PRIMARY ' if tag == 'qwen7b' else ''}numeric IBEM (n={len(P)}): big {int(P.big.sum())}, offset+10 {int(P.resid_offset.sum())}, zoom {int(P.resid_zoom.sum())} | "
          f"big vs zoom {xz}/{yz} p={pz:.2g} | big vs +10 {xo}/{yo} p={po:.2g}")
    C = d[m & (d.correct == 1)]; xc, yc, pc = mcnemar(C.big.values, C.resid_offset.values)
    print(f"    false flags on correct answers (n={len(C)}): big {int(C.big.sum())}, +10 {int(C.resid_offset.sum())} (McNemar {xc}/{yc} p={pc:.2g})")
    ops = ["delete_max", "offset", "scale", "swap_labels", "zoom"]
    R = np.vstack([d[f"resid_{o}"].values for o in ops]).astype(float)
    Rb = R.copy(); Rb[ops.index("offset")] = np.where(d.big.notna(), d.big.values, R[ops.index("offset")])
    e0, e1 = 1 - np.nanmean(R, axis=0), 1 - np.nanmean(Rb, axis=0); k = ~np.isnan(e0) & ~np.isnan(e1); qt = d.question_type.values
    print(f"    ECS AUROC with +10 {auroc(e0[k], c[k]):.3f} vs with big offset {auroc(e1[k], c[k]):.3f}; within type {wauc(e0[k], c[k], qt[k]):.3f} vs {wauc(e1[k], c[k], qt[k]):.3f}")

# ------------------------------------------------------------------ A-4
print("=" * 30, "A-4 answer-only white-box baselines")
for tag in ("qwen7b", "qwen3b"):
    f = f"results/a4_tf_{tag}.jsonl"
    if not os.path.exists(f): print(f"  {tag}: {f} missing, skipped"); continue
    A = pd.DataFrame(map(json.loads, open(f))); A["stored"] = A.stored_mean_logprob.astype(float)
    chk_full, chk_ne = np.median(np.abs(A.tf_full_mean - A.stored)), np.median(np.abs(A.tf_mean_no_end - A.stored))
    print(f"  {tag}: reproduction check, median |teacher-forced - stored| = {chk_full:.4f} (all tokens), {chk_ne:.4f} (no end token); "
          f"pre-registered threshold 0.01 -> {'PASS' if min(chk_full, chk_ne) < 0.01 else 'FAIL, analysis stops'}")
    if min(chk_full, chk_ne) >= 0.01: continue
    d = load_csv(tag).merge(A.rename(columns={"instance_id": "template_id"}), on=["seed", "template_id"], how="left")
    d = d[d.ecs.notna() & d.rea.notna() & d.value_mean.notna()].reset_index(drop=True)
    c = d.correct.values.astype(int); qt = d.question_type.values; n = len(c); e = d.ecs.values; rea = d.rea.values
    S = {"value_mean": d.value_mean.values, "value_min": d.value_min.values, "neg_entropy": -d.value_entropy_mean.values,
         "stored_logprob": d.logprob.values, "ECS": e}
    print("    pooled AUROC " + "  ".join(f"{k} {auroc(v, c):.3f}" for k, v in S.items()))
    print("    within-type  " + "  ".join(f"{k} {wauc(v, c, qt):.3f}" for k, v in S.items()))
    x = S["value_mean"]; lo, hi = ci_diff(lambda s: wauc(x[s], c[s], qt[s]) - wauc(e[s], c[s], qt[s]), n)
    print(f"    {'PRIMARY ' if tag == 'qwen7b' else ''}within-type answer-only mean logprob - ECS: {wauc(x, c, qt) - wauc(e, c, qt):+.3f} [{lo:+.3f}, {hi:+.3f}]")
    rl, re_ = np.minimum(ecdf(rea), ecdf(x)), np.minimum(ecdf(rea), ecdf(e))
    lo, hi = ci_diff(lambda s: auroc(re_[s], c[s]) - auroc(rl[s], c[s]), n)
    print(f"    rank(REA^ECS) {auroc(re_, c):.3f} vs rank(REA^answer-only logprob) {auroc(rl, c):.3f}: {auroc(re_, c) - auroc(rl, c):+.3f} [{lo:+.3f}, {hi:+.3f}]")
