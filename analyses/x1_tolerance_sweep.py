"""X1 (claim-evidence ledger): sensitivity of ECS to the edit-residual tolerance tau in {2, 5, 10}%.
Correctness and REA stay at 5%, so IBEM is fixed and only the ECS residuals change.
Pre-stated reading (claim_evidence_ledger.md, written before this run): if the offset edit's weakness is the
margin effect of Section 4 (offset exposes a scale error only when |alpha-1| > tau|y+delta|/|delta|), then
lowering tau should raise offset detection on numeric IBEM errors MORE than it raises zoom (identity), i.e. the
paired offset-minus-zoom gap should grow as tau falls. If the gap stays flat, the weakness is not a margin effect.
Step 0 rebuilds ECS from the raw answers at tau=5% and must match the published per-instance CSV exactly.
Run from the release root with the rendequiv env."""
import json, sys
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from exclusions import drop, skip
import numpy as np, pandas as pd
from collections import defaultdict
from scipy.stats import binomtest
sys.path.insert(0, ".")
from rendequiv_score import load_manifest_gt, apply_phi_g, UNPARSEABLE
from rendequiv_metrics import auroc, detection_at_matched_fpr
MANS = {0: "rendeq_equiv_v1"} | {s: f"rendeq_equiv_v1_seed{s}" for s in range(1, 5)}
MODELS = {"e1_qwen7b": [0, 1, 2], "qwen3b": range(5), "internvl2": range(5)}
OPS = ["delete_max", "offset", "scale", "swap_labels", "zoom"]

def eq(a, b, atype, tau):                      # answers_equal with a free numeric tolerance
    if a == UNPARSEABLE or b == UNPARSEABLE: return False
    if atype == "numeric":
        try: fa, fb = float(str(a).replace(",", "")), float(str(b).replace(",", ""))
        except ValueError: return False
        return abs(fa - fb) < 1e-9 if abs(fb) < 1e-9 else abs(fa - fb) / abs(fb) <= tau
    return str(a).strip().lower() == str(b).strip().lower()

def rescore(model, taus):
    rows = []
    for sd in MODELS[model]:
        gt = load_manifest_gt(f"{MANS[sd]}/manifest.jsonl"); recs = defaultdict(list)
        for l in open(f"results/{model}_seed{sd}.jsonl"):
            r = json.loads(l); recs[r["instance_id"]].append(r)
        for iid, rr in recs.items():
            g = gt.get(iid)
            if g is None: continue
            base = UNPARSEABLE
            for r in rr:
                if r.get("record_type") == "invariance" and int(r.get("style_idx", -1)) == 0: base = r.get("base_parsed", UNPARSEABLE); break
            ecs_r = [r for r in rr if r.get("record_type") == "ecs"]
            if base == UNPARSEABLE and ecs_r: base = ecs_r[0].get("base_parsed", UNPARSEABLE)
            row = {"seed": sd, "template_id": iid, "op": "", "a_star": g["answer"], "base": base}
            for tau in taus:
                vals = {}
                for r in ecs_r:
                    ph = g["edit_phi"].get(r.get("edit_id"))
                    if not ph: continue
                    t = apply_phi_g(base, ph["phi_type"], ph["params"], g["answer_type"])
                    if t is None or t == UNPARSEABLE: continue
                    vals[ph["operator"]] = 0.0 if eq(str(r.get("edit_parsed", UNPARSEABLE)), str(t), g["answer_type"], tau) else 1.0
                row[f"ecs_{tau}"] = 1 - np.mean(list(vals.values())) if vals else np.nan
                for op in OPS: row[f"resid_{op}_{tau}"] = vals.get(op, np.nan)
            rows.append(row)
    return pd.DataFrame(rows)

OPQ = {}
for s_, dd in MANS.items():
    for l in open(f"{dd}/manifest.jsonl"):
        r = json.loads(l); OPQ[(s_, r["instance_id"])] = r["question"]["params"].get("op", "")
TAUS = (0.02, 0.05, 0.10); B = 2000
for model in MODELS:
    csv = pd.read_csv(f"results/{model}_per_seed.csv")
    rs = rescore(model, TAUS)
    d = csv.merge(rs, on=["seed", "template_id"], how="left", validate="one_to_one")
    # Step 0: exact reconstruction at 5%
    ok_e = np.allclose(d.ecs.fillna(-1).values, d["ecs_0.05"].fillna(-1).values)
    ok_r = all(np.array_equal(d[f"resid_{op}"].fillna(-1).values, d[f"resid_{op}_0.05"].fillna(-1).values) for op in OPS)
    print(f"\n== {model}: rows {len(d)}; reconstruction at 5% matches CSV: ecs {ok_e}, residuals {ok_r}")
    if not (ok_e and ok_r): sys.exit("reconstruction failed, stopping")
    d = drop(d)
    nod = np.array([OPQ[(s_, t)] != "difference" for s_, t in zip(d.seed, d.template_id)])
    c = d.correct.values.astype(int); rea = d.rea.values; ib = (rea >= .75) & (c == 0)
    numq = d.question_type.isin(["value_read", "arithmetic"]).values
    base5 = {}
    for tau in (0.05, 0.02, 0.10):          # 5% first: it is the reference for the AUROC-change intervals
        e = d[f"ecs_{tau}"].values; comb = np.minimum(rea, e); keep = ~np.isnan(e) & ~np.isnan(rea)
        def rate(op, msk):
            v = d[f"resid_{op}_{tau}"].values; m = msk & ~np.isnan(v); return int(v[m].sum()), int(m.sum())
        z, sc, of, ofd, sw = rate("zoom", ib), rate("scale", ib), rate("offset", ib & nod), rate("offset", ib & ~nod), rate("swap_labels", ib)
        zc, scc, ofc = rate("zoom", (c == 1) & numq), rate("scale", c == 1), rate("offset", (c == 1) & nod)
        # paired on numeric IBEM errors carrying both numeric edits
        R = lambda op: d[f"resid_{op}_{tau}"].values
        both = ib & nod & ~np.isnan(R("scale")) & ~np.isnan(R("offset")) & ~np.isnan(R("zoom"))
        def mcn(a, b, m):
            x, y = int(((a == 1) & (b == 0) & m).sum()), int(((a == 0) & (b == 1) & m).sum())
            return x, y, (binomtest(x, x + y, .5).pvalue if x + y else 1.0)
        o_z = mcn(R("offset"), R("zoom"), both); s_z = mcn(R("scale"), R("zoom"), both)
        print(f"  tau={int(tau*100):2d}%  IBEM: zoom {z[0]}/{z[1]}  swap {sw[0]}/{sw[1]}  offset {of[0]}/{of[1]}  offset-on-diff {ofd[0]}/{ofd[1]}  scale {sc[0]}/{sc[1]}")
        print(f"          correct answers fired: zoom(numeric q) {zc[0]}/{zc[1]}  offset {ofc[0]}/{ofc[1]}  scale {scc[0]}/{scc[1]}")
        print(f"          paired on {both.sum()} numeric IBEM errors: offset-only {o_z[0]} vs zoom-only {o_z[1]} (McNemar p={o_z[2]:.2g}); "
              f"scale-only {s_z[0]} vs zoom-only {s_z[1]} (p={s_z[2]:.2g})")
        a_e, a_c = auroc(e[keep], c[keep]), auroc(comb[keep], c[keep])
        anyr = np.nansum(np.vstack([R(op) for op in OPS]), axis=0) > 0
        line = (f"          AUROC ECS {a_e:.3f}  REA^ECS {a_c:.3f} | ECS<0.5: IBEM {int((e < .5)[ib].sum())}/{ib.sum()} FPR {np.mean((e < .5)[c == 1]):.3f}"
                f" | any residual: IBEM {int(anyr[ib].sum())}/{ib.sum()} FPR {np.mean(anyr[c == 1]):.3f}")
        for bud in (.05, .15):
            o = detection_at_matched_fpr({"ECS": np.where(keep, e, 1.0)}, c, ib, bud)["ECS"]
            line += f" | IB{int(bud*100)} {o['detection']:.3f}@{o['realized_fpr']:.3f}"
        print(line)
        if tau == 0.05: base5 = {"e": e, "comb": comb, "keep": keep}
        else:
            rng = np.random.default_rng(0); n = len(c); diffs = []
            for _ in range(B):
                s = rng.integers(0, n, n); k = keep[s] & base5["keep"][s]
                diffs.append(auroc(comb[s][k], c[s][k]) - auroc(base5["comb"][s][k], c[s][k]))
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            print(f"          REA^ECS AUROC change vs 5%: {a_c - auroc(base5['comb'][keep], c[keep]):+.3f} [{lo:+.3f}, {hi:+.3f}]")

# persistence share at fit tolerance 2/5/10% (primary model; same population and fit as the paper, 155 errors)
print("\n== persistence fit share, primary model, wrong numeric answers with both numeric edits, no difference questions")
def num(x):
    try: return float(str(x).replace(",", ""))
    except Exception: return None
cnt = defaultdict(int)
for sd in (0, 1, 2):
    man = f"{MANS[sd]}/manifest.jsonl"; gt = load_manifest_gt(man); raw = {json.loads(l)["instance_id"]: json.loads(l) for l in open(man)}
    Pp, Bs = defaultdict(dict), {}
    for l in open(f"results/e1_qwen7b_seed{sd}.jsonl"):
        r = json.loads(l)
        if r.get("edit_operator"): Pp[r["instance_id"]][r["edit_operator"]] = r; Bs[r["instance_id"]] = r["base_parsed"]
    for iid, by in Pp.items():
        if skip(sd, iid) or OPQ[(sd, iid)] == "difference": continue
        g = gt.get(iid)
        if not g or g["answer_type"] != "numeric" or "scale" not in by or "offset" not in by: continue
        eds = {e["operator"]: e for e in raw[iid]["edits"]}; a = float(g["answer"])
        y0, y1, y2 = num(Bs[iid]), num(by["scale"]["edit_parsed"]), num(by["offset"]["edit_parsed"])
        if None in (y0, y1, y2) or abs(y0 - a) <= .05 * abs(a): continue
        cnt["wrong"] += 1
        if abs(a) < 1e-9: continue
        cc = float(eds["scale"]["params"]["c"]); dl = float(eds["offset"]["params"]["eff_delta"])
        al = (y1 - y0) / ((cc - 1) * a); be = y0 - al * a; p2 = al * (a + dl) + be
        for tol in TAUS: cnt[tol] += abs(y2 - p2) <= tol * max(abs(p2), 1e-9)
print("  " + "  ".join(f"{int(t*100)}%: {cnt[t]}/{cnt['wrong']} ({100*cnt[t]/cnt['wrong']:.0f}%)" for t in TAUS))
