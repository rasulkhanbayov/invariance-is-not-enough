"""Red-team follow-ups (prompt 17), on the population after exclusions.py (run with REND_EXCLUDE_AMBIGUOUS=1):
  1 the new primary flag: any data-edit residual (scale, offset outside difference questions, delete-max, swap); zoom
    and the offset on difference questions (both identity edits) reported separately; vs the old mean-rule ECS < 0.5
  2 per-edit firing on CORRECT answers (M5), and the numeric-vs-zoom comparison without the REA selection (M1),
    on the original seeds and on the pre-registered new seeds
  3 InternVL2: comparison IBEM errors where the swap fired and the model kept its label
  4 persistence interval, sample SD of per-seed values, answer-token entropy vs ECS within type (Qwen-3B)
  5 Claude Sonnet 5: any data-edit residual; unparseable edited answers per edit
Run from the release root with the rendequiv env."""
import json, os, sys
import numpy as np, pandas as pd
from collections import defaultdict
from scipy.stats import binomtest, beta
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, ".")
assert os.environ.get("REND_EXCLUDE_AMBIGUOUS") == "1", "run with REND_EXCLUDE_AMBIGUOUS=1"
src = open(os.path.join(HERE, "analyze_gpu_runs.py")).read()
exec(src.split("# ------------------------------------------------------------------ A-1")[0])       # helpers: wauc, ci_diff, load_csv, ...
exec("def score_power" + src.split("def score_power")[1].split("def a2_report")[0])
from exclusions import drop, skip
from rendequiv_score import load_manifest_gt, apply_phi_g, answers_equal, UNPARSEABLE
MANS = {0: "rendeq_equiv_v1"} | {s: f"rendeq_equiv_v1_seed{s}" for s in range(1, 5)}
def cp(k, n): return (0.0 if k == 0 else beta.ppf(.025, k, n - k + 1), 1.0 if k == n else beta.ppf(.975, k + 1, n - k))
OPS = {}
for sd in range(5):
    for l in open(f"{MANS[sd]}/manifest.jsonl"):
        r = json.loads(l); OPS[(sd, r["instance_id"])] = r["question"]["params"].get("op", "")
SEEDS = {"e1_qwen7b": (0, 1, 2), "qwen3b": range(5), "internvl2": range(5)}
for m, seeds in SEEDS.items():
    d = drop(pd.read_csv(f"results/{m}_per_seed.csv")); c = d.correct.values == 1; ib = (d.rea.values >= .75) & ~c
    diffq = np.array([OPS[(int(s), t)] == "difference" for s, t in zip(d.seed, d.template_id)])
    def fired(op): return (d[f"applies_{op}"].fillna(0).values == 1) & (d[f"resid_{op}"].fillna(0).values == 1)
    def applies(op): return (d[f"applies_{op}"].fillna(0).values == 1) & d[f"resid_{op}"].notna().values
    data = fired("scale") | (fired("offset") & ~diffq) | fired("delete_max") | fired("swap_labels")
    has_data = applies("scale") | (applies("offset") & ~diffq) | applies("delete_max") | applies("swap_labels")
    zoom = fired("zoom"); old = d.ecs.values < .5
    print(f"\n== {m}: N={len(d)} IBEM={ib.sum()} wrong={(~c).sum()}")
    for nm, f in (("any data-edit residual (new default)", data), ("zoom alone", zoom), ("data edit or zoom", data | zoom), ("mean rule ECS<0.5 (old default)", old)):
        print(f"   {nm:38s} IBEM {f[ib].sum()}/{ib.sum()} ({100*f[ib].mean():.1f}%)  all wrong {f[~c].sum()}/{(~c).sum()} ({100*f[~c].mean():.1f}%)  "
              f"false flags {f[c].sum()}/{c.sum()} ({100*f[c].mean():.1f}%)  precision {100*(~c)[f].mean():.1f}%")
    print(f"   questions with no data edit (zoom only): {(~has_data).sum()} of {len(d)}; IBEM among them {(ib & ~has_data).sum()}")
    for op, sel in (("zoom", None), ("swap_labels", None), ("delete_max", None), ("offset", ~diffq), ("offset on difference", diffq), ("scale", None)):
        o = "offset" if op.startswith("offset") else op; a = applies(o) & (sel if sel is not None else True); f = fired(o) & a
        print(f"   fires on correct: {op:22s} {f[c].sum()}/{(a & c).sum()} ({100*f[c].sum()/max((a & c).sum(),1):.1f}%) | on IBEM {f[ib].sum()}/{(a & ib).sum()}")
    # numeric vs zoom without the REA selection: per instance, share of numeric edits firing vs zoom firing (as in the paper)
    nums = np.stack([np.where(applies("scale"), fired("scale"), np.nan), np.where(applies("offset") & ~diffq, fired("offset"), np.nan)], 1)
    share = np.nanmean(nums, 1) if True else None
    ok = ~np.isnan(share) & applies("zoom")
    for nm, pop in (("all wrong numeric answers", ok & ~c), ("IBEM numeric", ok & ib), ("correct numeric answers", ok & c)):
        dd = share[pop] - zoom[pop]; pos, neg = int((dd > 0).sum()), int((dd < 0).sum())
        print(f"   numeric vs zoom, {nm:26s} n={pop.sum():4d}: numeric higher {pos}, zoom higher {neg}, sign test p={binomtest(pos, pos + neg, .5).pvalue if pos + neg else 1:.3g}"
              f" | firing rates numeric {np.nanmean(nums[pop]):.2f}, zoom {zoom[pop].mean():.2f}")
# pre-registered new seeds, without the REA selection
D = score_power("qwen7b", range(5, 29), lambda s: f"rendeq_power_seed{s}", "power_qwen7b")
for nm, P in (("all wrong numeric answers", D[D.wrong & D.zoom.notna() & D.num.notna()]), ("IBEM numeric", D[D.wrong & (D.rea >= .75) & D.zoom.notna() & D.num.notna()])):
    dd = P.num - P.zoom; pos, neg = int((dd > 0).sum()), int((dd < 0).sum())
    print(f"\nA-2 new seeds, {nm}: n={len(P)} numeric higher {pos}, zoom higher {neg}, two-sided sign p={binomtest(pos, pos + neg, .5).pvalue:.3g}; rates numeric {np.nanmean(P[['scale','offset']].values):.3f} zoom {P.zoom.mean():.3f}")
# InternVL2: comparison IBEM errors where the swap fired
d = drop(pd.read_csv("results/internvl2_per_seed.csv")); kept = fired_n = 0
for sd in range(5):
    recs = defaultdict(list)
    for l in open(f"results/internvl2_seed{sd}.jsonl"): r = json.loads(l); recs[r["instance_id"]].append(r)
    sub = d[(d.seed == sd) & (d.question_type == "comparison") & (d.rea >= .75) & (d.correct == 0) & (d.resid_swap_labels == 1)]
    for t in sub.template_id:
        sw = next(r for r in recs[t] if r.get("edit_operator") == "swap_labels"); fired_n += 1
        kept += answers_equal(str(sw["edit_parsed"]), str(sw["base_parsed"]), "categorical")
print(f"\nInternVL2 comparison IBEM errors with the swap fired: {fired_n}; model kept its label in {kept}")
# persistence interval (method_audit population: no difference questions)
for m, k, k10, n in (("e1_qwen7b", 56, 96, 147),):
    print(f"persistence {m}: fit5 {k}/{n} = {100*k/n:.1f}% CP {tuple(round(100*x,1) for x in cp(k, n))}; fit10 {k10}/{n} = {100*k10/n:.1f}% CP {tuple(round(100*x,1) for x in cp(k10, n))}")
# sample SD of per-seed values
for m, seeds in SEEDS.items():
    d = drop(pd.read_csv(f"results/{m}_per_seed.csv")); acc, comb = [], []
    for s, g in d.groupby("seed"):
        acc.append(g.correct.mean()); comb.append(auroc(np.minimum(g.rea.values, g.ecs.values), g.correct.values.astype(int)))
    print(f"per-seed {m}: sample SD accuracy {np.std(acc, ddof=1):.4f}, combined AUROC {np.std(comb, ddof=1):.4f}")
# answer-token entropy vs ECS within type, Qwen-3B (A-4 data)
A = pd.DataFrame(map(json.loads, open("results/a4_tf_qwen3b.jsonl")))
d = load_csv("qwen3b").merge(A.rename(columns={"instance_id": "template_id"}), on=["seed", "template_id"], how="left")
d = d[d.ecs.notna() & d.rea.notna() & d.value_mean.notna()].reset_index(drop=True)
c = d.correct.values.astype(int); qt = d.question_type.values; e = d.ecs.values; x = -d.value_entropy_mean.values
lo, hi = ci_diff(lambda s: wauc(x[s], c[s], qt[s]) - wauc(e[s], c[s], qt[s]), len(c))
print(f"Qwen-3B within type: answer-token entropy {wauc(x, c, qt):.3f} vs ECS {wauc(e, c, qt):.3f}: {wauc(x, c, qt) - wauc(e, c, qt):+.3f} [{lo:+.3f}, {hi:+.3f}]")
# Claude Sonnet 5
gt = load_manifest_gt("rendeq_equiv_v1/manifest.jsonl"); P = defaultdict(list)
for l in open("results/claudesonnet5_seed0.jsonl"): r = json.loads(l); P[r["instance_id"]].append(r)
tot = {"c": [0, 0], "w": [0, 0]}; unp = defaultdict(int)
for iid, recs in P.items():
    if skip(0, iid): continue
    g = gt.get(iid); b = recs[0].get("base_parsed", UNPARSEABLE)
    if not g or b in (UNPARSEABLE, None): continue
    ok = "c" if answers_equal(str(b), str(g["answer"]), g["answer_type"]) else "w"; anyd = appl = False
    for r in recs:
        eid, op = r.get("edit_id"), r.get("edit_operator")
        if not eid or not op or eid not in g["edit_phi"]: continue
        e = r.get("edit_parsed", UNPARSEABLE)
        if e in (UNPARSEABLE, None): unp[op] += 1; continue
        if op == "zoom" or (op == "offset" and OPS[(0, iid)] == "difference"): continue
        ph = g["edit_phi"][eid]; tt = apply_phi_g(str(b), ph["phi_type"], ph["params"], g["answer_type"])
        anyd |= not answers_equal(str(e), str(tt), g["answer_type"]); appl = True
    if appl: tot[ok][0] += anyd; tot[ok][1] += 1
print(f"Claude Sonnet 5: any data-edit residual on wrong {tot['w'][0]}/{tot['w'][1]}, on correct {tot['c'][0]}/{tot['c'][1]}; unparseable edited answers {dict(unp)}")
