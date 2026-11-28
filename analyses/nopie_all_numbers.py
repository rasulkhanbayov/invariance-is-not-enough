"""Every data-derived number in trustnlp2027/main_styled.tex, computed twice:
ALL (as in the reviewed paper) and NOPIE (pie value_read instances excluded,
because pie charts print rounded percentages while the question is scored
against the raw value, which the chart never shows; see pie_valueread_check.py).

The ALL column is a reproduction check: each number must match the paper before
the NOPIE number next to it is trusted. Run from the release root with the
rendequiv env:
    python analyses/nopie_all_numbers.py .
"""
import json, sys
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from exclusions import drop, skip
from collections import Counter, defaultdict
import numpy as np, pandas as pd
GB = sys.argv[1]; sys.path.insert(0, GB)
from rendequiv_metrics import (auroc, risk_coverage, ece, bootstrap_ci, paired_bootstrap_auroc_diff,
                               detection_at_matched_fpr, clopper_pearson, fisher_exact_2x2)

OPS = ["zoom", "swap_labels", "delete_max", "offset", "scale"]
MODELS = ("e1_qwen7b", "qwen3b", "internvl2")
def ispie(fam, qt): return (fam == "pie") & (qt == "value_read")
def f3(x): return f"{x:.3f}"

def recon_ecs(d, drop=()):
    """ECS = share of applicable edits with no residual (Eq. 2)."""
    num = np.zeros(len(d)); den = np.zeros(len(d))
    for op in OPS:
        if op in drop: continue
        a = (d[f"applies_{op}"].fillna(0).values == 1) & ~d[f"resid_{op}"].isna().values
        num += np.where(a, 1 - d[f"resid_{op}"].fillna(0).values, 0); den += a
    with np.errstate(invalid="ignore"): return np.where(den > 0, num / np.maximum(den, 1), np.nan)

def any_all(d):
    anyf = np.zeros(len(d), bool); allf = np.ones(len(d), bool); has = np.zeros(len(d), bool)
    for op in OPS:
        a = (d[f"applies_{op}"].fillna(0).values == 1) & ~d[f"resid_{op}"].isna().values
        r = d[f"resid_{op}"].fillna(0).values == 1
        anyf |= a & r; allf &= ~a | r; has |= a
    return anyf, allf & has

def block(d, tag, model):
    P = print
    c = d.correct.values.astype(int); rea, ecs, lp = d.rea.values, d.ecs.values, d.logprob.values
    comb = np.minimum(rea, ecs); ib = (rea >= .75) & (c == 0); tid = d.template_id.values
    P(f"\n######## {model} {tag}  N={len(d)} acc={c.mean():.3f} IBEM={ib.sum()} ({100*ib.mean():.1f}% of N)")
    # AUROC, RC-AUC
    P("  AUROC  REA=%s ECS=%s logprob=%s comb=%s" % tuple(f3(auroc(s, c)) for s in (rea, ecs, lp, comb)))
    P("  RC-AUC REA=%s ECS=%s comb=%s" % tuple(f3(risk_coverage(s, c)[2]) for s in (rea, ecs, comb)))
    for b in (.05, .15):
        o = detection_at_matched_fpr({"REA": rea, "ECS": ecs, "logprob": lp, "comb": comb}, c, ib, b)
        P(f"  budget {b:.2f}: " + "  ".join(f"{k}={v['detection']:.3f}@{v['realized_fpr']:.3f}" for k, v in o.items()))
    P(f"  thr0.5: ECS on IBEM={(ecs<.5)[ib].mean():.3f} ({(ecs<.5)[ib].sum()}/{ib.sum()}) FPR={(ecs<.5)[c==1].mean():.3f}"
      f" | comb on IBEM={(comb<.5)[ib].mean():.3f} same_set={np.array_equal((ecs<.5)&ib,(comb<.5)&ib)}")
    # per-seed
    ps = [(s, g.correct.mean(), auroc(np.minimum(g.rea.values, g.ecs.values), g.correct.values.astype(int)))
          for s, g in d.groupby("seed")]
    P("  per-seed acc=" + "/".join(f"{a:.3f}" for _, a, _ in ps) + "  comb AUROC=" + "/".join(f"{x:.3f}" for *_, x in ps)
      + f"  SD(comb)={np.std([x for *_, x in ps]):.4f}  SD(acc)={np.std([a for _, a, _ in ps]):.4f}")
    g, lo, hi = paired_bootstrap_auroc_diff(rea, comb, c, n_boot=2000, cluster=tid)
    P(f"  comb-REA AUROC gain {g:+.3f} [{lo:+.3f},{hi:+.3f}] clustered")
    # ECE with clustered CI
    idx = np.arange(len(d)).astype(float)
    def ece_ci(conf, corr, nb, mask):
        ii = idx[mask]; cl = tid[mask]
        st = lambda v: ece(conf[v.astype(int)], corr[v.astype(int)], n_bins=nb)[0]
        return bootstrap_ci(ii, stat=st, n_boot=2000, cluster=cl)
    hc = rea >= .75
    for nm, s in (("REA", rea), ("comb", comb)):
        m1, l1, h1 = ece_ci(s, c, 10, np.ones(len(d), bool)); m2, l2, h2 = ece_ci(s, c, 5, hc)
        P(f"  ECE {nm}: overall {m1:.3f} [{l1:.3f},{h1:.3f}]  hi-conf(n={hc.sum()}) {m2:.3f} [{l2:.3f},{h2:.3f}]")
    # per-edit, CIs
    cells = {}
    for op in OPS:
        sel = ib & (d[f"applies_{op}"].fillna(0).values == 1) & ~d[f"resid_{op}"].isna().values
        k = int((d[f"resid_{op}"].values[sel] == 1).sum()); n = int(sel.sum()); cells[op] = (k, n)
        lo_, hi_ = clopper_pearson(k, n)
        P(f"  per-edit {op:12s} {k:3d}/{n:<3d} rate={k/max(n,1):.3f} CI[{lo_:.3f},{hi_:.3f}]")
    kn = cells["offset"][0] + cells["scale"][0]; nn = cells["offset"][1] + cells["scale"][1]
    kx = cells["zoom"][0] + cells["swap_labels"][0]; nx = cells["zoom"][1] + cells["swap_labels"][1]
    P(f"  numeric {kn}/{nn} vs non-numeric {kx}/{nx}: Fisher p={fisher_exact_2x2(kn, nn, kx, nx):.3g}")
    pso = fisher_exact_2x2(*cells["scale"], *cells["offset"])
    P(f"  scale vs offset: p={pso:.4f} x3={min(1,3*pso):.4f}")
    psw = fisher_exact_2x2(*cells["swap_labels"], kn, nn)
    P(f"  swap vs numeric pooled: p={psw:.4f} ; swap rate {cells['swap_labels'][0]/max(cells['swap_labels'][1],1):.3f} vs numeric {kn/max(nn,1):.3f}")
    # restriction: edited answer also wrong
    rk = {}
    for op in OPS:
        sel = ib & (d[f"applies_{op}"].fillna(0).values == 1) & ~d[f"resid_{op}"].isna().values & (d[f"correct_edit_{op}"].values == 0)
        rk[op] = (int((d[f"resid_{op}"].values[sel] == 1).sum()), int(sel.sum()))
    P("  restricted (edited also wrong): " + "  ".join(f"{op}={k}/{n}" for op, (k, n) in rk.items()))
    a1 = rk["offset"][0] + rk["scale"][0]; b1 = rk["offset"][1] + rk["scale"][1]
    a2 = rk["zoom"][0] + rk["swap_labels"][0]; b2 = rk["zoom"][1] + rk["swap_labels"][1]
    P(f"  restricted numeric {a1}/{b1} vs non-numeric {a2}/{b2}: p={fisher_exact_2x2(a1, b1, a2, b2):.3g}")
    # difficulty deltas
    dd = []
    for op in OPS:
        ce = d[f"correct_edit_{op}"].values; m = ~np.isnan(ce)
        dd.append(f"{op}={100*(ce[m].mean()-c[m].mean()):+.1f}")
    P("  difficulty (edited-base, points): " + "  ".join(dd))
    # reconstruction and leave-one-out
    rec = recon_ecs(d); ok = np.allclose(np.nan_to_num(rec, nan=-1), np.nan_to_num(ecs, nan=-1), atol=1e-6)
    P(f"  ECS reconstruction exact: {ok} (max diff {np.nanmax(np.abs(rec-ecs)):.2e})")
    lo1 = []
    for op in OPS:
        e2 = recon_ecs(d, drop=(op,)); f = e2 < .5
        lo1.append(f"-{op}={100*f[ib].mean():.1f}/{100*f[c==1].mean():.1f}")
    P("  leave-one-out det/FPR: " + "  ".join(lo1))
    anyf, allf = any_all(d)
    P(f"  any-edit {100*anyf[ib].mean():.1f}/{100*anyf[c==1].mean():.1f}  all-edit {100*allf[ib].mean():.1f}/{100*allf[c==1].mean():.1f}"
      f"  oracle det {100*anyf[ib].mean():.1f} FPR {100*allf[c==1].mean():.1f}")
    esc = ib & ~anyf; lo_, hi_ = clopper_pearson(int(esc.sum()), int(ib.sum()))
    P(f"  no residual at all: {esc.sum()}/{ib.sum()} = {100*esc.mean()/max(ib.mean(),1e-9):.1f}% CI[{100*lo_:.1f},{100*hi_:.1f}]")
    # CV: train seed 0, test other seeds; grid 0.1..0.9, criterion Youden on IBEM detection - FPR
    s0 = d.seed.values == d.seed.min(); st = ~s0; grid = np.round(np.arange(.1, 1.0, .1), 2)
    def rates(t, m): f = ecs < t; return f[ib & m].mean(), f[(c == 1) & m].mean()
    J = [(rates(t, s0)[0] - rates(t, s0)[1], t) for t in grid]; tb = max(J)[1]
    P(f"  CV train-seed Youden(IBEM det - FPR) per t: " + " ".join(f"{t}:{j:.3f}" for j, t in J) + f"  -> picks {tb}")
    for t in sorted({.5, tb}):
        r = rates(t, st); P(f"     test seeds t={t}: IBEM det {100*r[0]:.1f}% FPR {100*r[1]:.1f}%")
    # concentration
    fq = Counter(zip(d.family.values[ib], d.question_type.values[ib]))
    P("  IBEM by family: " + str(dict(Counter(d.family.values[ib]).most_common())))
    P("  IBEM by qtype:  " + str(dict(Counter(d.question_type.values[ib]).most_common())))
    # aggregation subset: arithmetic or pie
    sub = (d.question_type.values == "arithmetic") | (d.family.values == "pie")
    ibs = ib & sub
    P(f"  agg subset (arith|pie): n={sub.sum()} IBEM%={100*ibs.sum()/sub.sum():.1f} ECS<0.5 on IBEM={100*(ecs<.5)[ibs].mean():.1f}%"
      f" REA AUROC={auroc(rea[sub], c[sub]):.3f} comb AUROC={auroc(comb[sub], c[sub]):.3f} ECS AUROC={auroc(ecs[sub], c[sub]):.3f}")
    sub2 = d.question_type.values == "arithmetic"; ibs2 = ib & sub2
    P(f"  arithmetic only: n={sub2.sum()} IBEM%={100*ibs2.sum()/sub2.sum():.1f} ECS<0.5 on IBEM={100*(ecs<.5)[ibs2].mean():.1f}%"
      f" ({(ecs<.5)[ibs2].sum()}/{ibs2.sum()}) REA AUROC={auroc(rea[sub2], c[sub2]):.3f} comb AUROC={auroc(comb[sub2], c[sub2]):.3f}")
    # per family
    for fam, g in sorted(d.groupby("family"), key=lambda kv: -((kv[1].rea >= .75) & (kv[1].correct == 0)).mean()):
        gc = g.correct.values.astype(int); gi = (g.rea.values >= .75) & (gc == 0)
        P(f"   fam {fam:12s} N={len(g)} acc={gc.mean():.2f} IBEM%={100*gi.mean():.1f} ECS<0.5 on IBEM={(g.ecs.values<.5)[gi].sum()}/{gi.sum()}"
          f"  AUROC ECS={auroc(g.ecs.values, gc):.3f} comb={auroc(np.minimum(g.rea.values, g.ecs.values), gc):.3f} REA={auroc(g.rea.values, gc):.3f}")
    return cells

for m in MODELS:
    full = pd.read_csv(f"{GB}/results/{m}_per_seed.csv")
    for tag, d in (("ALL", full), ("NOPIE", drop(full))):
        block(d, tag, m)

# ---------------- seed 0 self-consistency / semantic entropy (primary model)
print("\n######## SEED 0 baselines (primary model)")
R = [json.loads(l) for l in open(f"{GB}/results/selfconsist_qwen7b_seed0_scored.jsonl")]
for tag, RR in (("ALL", R), ("NOPIE", [r for r in R if not skip(0, r["instance_id"], r["family"], r["qtype"])])):
    c0 = np.array([int(r["correct_base"]) for r in RR]); rea0 = np.array([r["rea"] for r in RR], float)
    sig = {"ECS": np.array([r["ecs"] for r in RR], float), "logprob": np.array([r["base_mean_logprob"] for r in RR], float),
           "SC": np.array([r["sc_rate"] for r in RR], float), "SE": np.array([r["semantic_entropy"] for r in RR], float),
           "negSE": -np.array([r["semantic_entropy"] for r in RR], float), "REA": rea0}
    ib0 = (rea0 >= .75) & (c0 == 0)
    print(f"  {tag} N={len(RR)} IBEM={ib0.sum()} AUROC " + " ".join(f"{k}={auroc(v, c0):.3f}" for k, v in sig.items()))
    for b in (.05, .15):
        o = detection_at_matched_fpr(sig, c0, ib0, b)
        print(f"   budget {b}: " + "  ".join(f"{k}={v['detection']:.3f}@{v['realized_fpr']:.3f}" for k, v in o.items()))

# ---------------- hand-labeled REA-independent sample
print("\n######## Hand-labeled sample (x7b)")
S = json.load(open(f"{GB}/results/x7b_sample.json")); L = {x["case_id"]: x["label"] for x in json.load(open(f"{GB}/x7b_labeling/x7b_labels.json"))}
csv = {mm: pd.read_csv(f"{GB}/results/{mm}_per_seed.csv") for mm in MODELS}
key = {"qwen7b": "e1_qwen7b", "qwen3b": "qwen3b", "internvl2": "internvl2"}
for tag in ("ALL", "NOPIE"):
    T = defaultdict(lambda: [0, 0]); Tm = defaultdict(lambda: [0, 0]); cnt = Counter(); const = 0; keep = 0; ncat_swap = 0
    for s in S:
        if tag == "NOPIE" and skip(s["seed"], s["instance_id"], s["family"], s["qtype"]): continue
        lab = L[s["case_id"]]; cnt[(s["model"], lab)] += 1
        d = csv[key[s["model"]]]; row = d[(d.template_id == s["instance_id"]) & (d.seed == s["seed"])]
        if len(row) != 1: cnt["missing_row"] += 1; continue
        row = row.iloc[0]
        eds = {e["operator"]: e for e in s["edits"]}
        if lab == "affine":
            app = [op for op in ("scale", "offset") if row.get(f"applies_{op}") == 1 and not pd.isna(row[f"resid_{op}"])]
            if not app: continue
            hit = any(row[f"resid_{op}"] == 1 for op in app)
            bp = s["base_parsed"] if s["base_parsed"] is not None else s["base_raw"]
            if all(str(eds[o].get("edit_parsed")) == str(bp) for o in ("scale", "offset") if o in eds): const += 1
        else:
            if not (row.get("applies_swap_labels") == 1 and not pd.isna(row["resid_swap_labels"])): continue
            hit = row["resid_swap_labels"] == 1; ncat_swap += 1
            bp = s["base_parsed"] if s["base_parsed"] is not None else s["base_raw"]
            if "swap_labels" in eds and str(eds["swap_labels"].get("edit_parsed")) == str(bp): keep += 1
        T[lab][0] += int(hit); T[lab][1] += 1; Tm[(s["model"], lab)][0] += int(hit); Tm[(s["model"], lab)][1] += 1
    print(f"  {tag}: counts {dict(cnt)}")
    for lab, (k, n) in T.items():
        lo, hi = clopper_pearson(k, n); print(f"    {lab}: detected {k}/{n} = {100*k/n:.1f}% CI[{100*lo:.1f},{100*hi:.1f}]")
    print("    per model " + str({k: tuple(v) for k, v in Tm.items()}))
    print(f"    constant-answer affine (string-equal under both numeric edits): {const}; categorical-with-swap keeping label: {keep}/{ncat_swap}")

# ---------------- persistence and label-free repair (logic copied from persistence_test.py / affine_repair.py)
print("\n######## Persistence and repair")
from rendequiv_score import load_manifest_gt, answers_equal
def num(x):
    try: return float(str(x).replace(",", ""))
    except Exception: return None
def close(u, v, tol): return abs(u - v) <= tol * max(abs(v), 1e-9)
runs = [(p, s) for p, seeds in [("e1_qwen7b", [0, 1, 2]), ("qwen3b", [0, 1, 2, 3, 4]), ("internvl2", [0, 1, 2, 3, 4])] for s in seeds]
for tag in ("ALL", "NOPIE"):
    T = defaultdict(lambda: defaultdict(int))
    for model, sd in runs:
        man = f"{GB}/rendeq_equiv_v1{'' if sd == 0 else f'_seed{sd}'}/manifest.jsonl"; pred = f"{GB}/results/{model}_seed{sd}.jsonl"
        gt = load_manifest_gt(man); raw = {json.loads(l)["instance_id"]: json.loads(l) for l in open(man)}
        Pp = defaultdict(dict); B = {}
        for l in open(pred):
            r = json.loads(l)
            if r.get("edit_operator"): Pp[r["instance_id"]][r["edit_operator"]] = r; B[r["instance_id"]] = r["base_parsed"]
        for iid, by in Pp.items():
            if tag == "NOPIE" and skip(sd, iid, None, raw[iid]["question"]["qtype"], raw[iid]["question"].get("params")): continue
            g = gt.get(iid)
            if not g or g["answer_type"] != "numeric" or "scale" not in by or "offset" not in by: continue
            eds = {e["operator"]: e for e in raw[iid]["edits"]}
            if eds["scale"]["phi_type"] != "multiplicative" or eds["offset"]["phi_type"] != "additive": continue
            a = float(g["answer"]); y0, y1, y2 = num(B[iid]), num(by["scale"]["edit_parsed"]), num(by["offset"]["edit_parsed"])
            if None in (y0, y1, y2): continue
            cc = float(eds["scale"]["params"]["c"]); dl = float(eds["offset"]["params"].get("eff_delta", eds["offset"]["params"]["delta"]))
            t = T[model]
            if answers_equal(str(y0), str(a), "numeric"): continue
            t["wrong_n"] += 1
            cons = answers_equal(str(y1), str(cc * y0), "numeric") and answers_equal(str(y2), str(y0 + dl), "numeric")
            if not cons:
                t["flagged"] += 1
                if abs(y2 - y0) >= 1e-9:
                    ah = dl * (y1 - y0) / ((cc - 1) * (y2 - y0)); t["repaired"] += answers_equal(str(round(ah, 4)), str(a), "numeric")
            if abs(a) < 1e-9: continue
            al = (y1 - y0) / ((cc - 1) * a); be = y0 - al * a; p2 = al * (a + dl) + be
            for tol in (0.05, 0.10):
                if close(y2, p2, tol) or (abs(p2) < 1e-9 and abs(y2) < 1e-9): t[f"fit@{int(tol*100)}"] += 1
            t["constant"] += close(y1, y0, 0.05) and close(y2, y0, 0.05)
    for mm, t in T.items():
        n = t["wrong_n"]
        print(f"  {tag} {mm:10s} wrong={n} fit5={t['fit@5']} ({100*t['fit@5']/n:.0f}%) fit10={t['fit@10']} ({100*t['fit@10']/n:.0f}%)"
              f" constant={t['constant']} flagged={t['flagged']} repaired={t['repaired']}")

# ---------------- hand-labeled sub-counts from RAW answer strings (this reproduces the paper's 12/151 and 15/47;
# the parsed-string comparison above gives 11 and 12 and is NOT the one the paper used)
print("\n######## Hand-labeled sub-counts (raw strings)")
def nrm(x): return str(x).strip().lower().rstrip(".").strip('"')
for tag in ("ALL", "NOPIE"):
    ca = cs = ns = na = 0
    for s in S:
        if tag == "NOPIE" and skip(s["seed"], s["instance_id"], s["family"], s["qtype"]): continue
        e = {x["operator"]: x for x in s["edits"]}; lab = L[s["case_id"]]
        if lab == "affine": na += 1
        if lab == "affine" and "scale" in e and "offset" in e:
            ca += nrm(e["scale"]["edit_raw"]) == nrm(s["base_raw"]) == nrm(e["offset"]["edit_raw"])
        if lab == "permutation" and "swap_labels" in e:
            ns += 1; cs += nrm(e["swap_labels"]["edit_raw"]) == nrm(s["base_raw"])
    print(f"  {tag}: constant affine {ca}/{na}; categorical with swap keeping the same answer {cs}/{ns}")

# ---------------- extra checks used in the restated text
print("\n######## Extra checks")
for m in MODELS:
    full = pd.read_csv(f"{GB}/results/{m}_per_seed.csv")
    print(f"  {m}: rows={len(full)} unique template_id={full.template_id.nunique()} (equal => 'template-clustered' bootstrap is row-level)")
    for tag, d in (("ALL", full), ("NOPIE", drop(full))):
        ib = ((d.rea >= .75) & (d.correct == 0)).values
        def kn(op):
            s = ib & (d[f"applies_{op}"].fillna(0).values == 1) & d[f"resid_{op}"].notna().values
            return int((d[f"resid_{op}"].values[s] == 1).sum()), int(s.sum())
        z, sw, o, s = kn("zoom"), kn("swap_labels"), kn("offset"), kn("scale"); nk, nn = o[0] + s[0], o[1] + s[1]
        pz, ps = fisher_exact_2x2(nk, nn, *z), fisher_exact_2x2(nk, nn, *sw)
        anyf, _ = any_all(d); esc = d[ib & ~anyf]
        print(f"    {tag}: numeric {nk}/{nn} vs zoom {z[0]}/{z[1]} p={pz:.3g} (x3 {min(1,3*pz):.3g}); vs swap {sw[0]}/{sw[1]} p={ps:.3g} (x3 {min(1,3*ps):.3g})"
              f" | unreached IBEM by qtype {esc.question_type.value_counts().to_dict()}")
