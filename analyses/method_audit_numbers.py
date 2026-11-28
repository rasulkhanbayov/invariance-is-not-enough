"""Numbers for the method audit (trustnlp2027/method_audit.md). Pie value_read excluded throughout.
On 'difference' questions the offset cancels (eff_delta = 0), so that edit is an identity edit, not an
additive one. This script recomputes every per-edit-type number with those offsets moved out of the
offset row. ECS itself is unchanged. Run from the release root:
    python analyses/method_audit_numbers.py ."""
import json, sys
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from exclusions import drop, skip
from collections import Counter, defaultdict
GB = sys.argv[1]; sys.path.insert(0, GB)
import numpy as np, pandas as pd
from rendequiv_metrics import fisher_exact_2x2 as F, clopper_pearson as CP
from rendequiv_score import load_manifest_gt, apply_phi_g, answers_equal, UNPARSEABLE
MANS = {0: "rendeq_equiv_v1"} | {s: f"rendeq_equiv_v1_seed{s}" for s in range(1, 5)}
OP = {}; NG = []
for s, d in MANS.items():
    for l in open(f"{GB}/{d}/manifest.jsonl"):
        r = json.loads(l); OP[(s, r["instance_id"])] = r["question"]["params"].get("op", "")
        if s < 3: NG.append(len(r["edits"]))
print(f"mean |G| over seeds 0-2 (released primary-model set): {np.mean(NG):.3f}  (all five seeds give the same to 3 d.p.)")

def kn(d, ib, op, extra=None):
    s = ib & (d[f"applies_{op}"].fillna(0).values == 1) & d[f"resid_{op}"].notna().values
    if extra is not None: s &= extra
    return int((d[f"resid_{op}"].values[s] == 1).sum()), int(s.sum())

for m in ("e1_qwen7b", "qwen3b", "internvl2"):
    d = pd.read_csv(f"{GB}/results/{m}_per_seed.csv")
    d = drop(d)
    nodiff = np.array([OP[(s, t)] != "difference" for s, t in zip(d.seed, d.template_id)])
    ib = ((d.rea >= .75) & (d.correct == 0)).values
    print(f"\n== {m}  REA levels: {sorted(set(np.round(d.rea.dropna(), 4)))[:9]}")
    z, sw, dm, sc = kn(d, ib, "zoom"), kn(d, ib, "swap_labels"), kn(d, ib, "delete_max"), kn(d, ib, "scale")
    of = kn(d, ib, "offset", nodiff); ofd = kn(d, ib, "offset", ~nodiff)
    for nm, (k, n) in (("zoom", z), ("swap", sw), ("delete_max", dm), ("offset (no difference)", of), ("offset on difference = identity", ofd), ("scale", sc)):
        lo, hi = CP(k, n); print(f"  {nm:32s} {k:3d}/{n:<3d} rate={k/max(n,1):.3f} CI[{lo:.3f},{hi:.3f}]")
    nk, nn = sc[0] + of[0], sc[1] + of[1]
    p1, p2, p3 = F(nk, nn, *z), F(nk, nn, *sw), F(*sc, *of)
    print(f"  numeric {nk}/{nn} vs zoom: p={p1:.3g} x3={min(1,3*p1):.3g} | vs swap: p={p2:.3g} x3={min(1,3*p2):.3g} | scale vs offset p={p3:.3f} x3={min(1,3*p3):.3f}")
    ce = lambda op: d[f"correct_edit_{op}"].values == 0
    rz, rs, rd, rsc = kn(d, ib, "zoom", ce("zoom")), kn(d, ib, "swap_labels", ce("swap_labels")), kn(d, ib, "delete_max", ce("delete_max")), kn(d, ib, "scale", ce("scale"))
    ro = kn(d, ib, "offset", nodiff & ce("offset"))
    a1, b1, a2, b2 = sc[0] + of[0], sc[1] + of[1], z[0] + sw[0], z[1] + sw[1]
    c1, e1, c2, e2 = rsc[0] + ro[0], rsc[1] + ro[1], rz[0] + rs[0], rz[1] + rs[1]
    print(f"  restriction: zoom {z}->{rz} swap {sw}->{rs} delete {dm}->{rd} offset {of}->{ro} scale {sc}->{rsc}")
    print(f"     numeric vs non-numeric {a1}/{b1} vs {a2}/{b2} p={F(a1,b1,a2,b2):.2g} -> {c1}/{e1} vs {c2}/{e2} p={F(c1,e1,c2,e2):.2g}")
    # difficulty for offset with and without difference questions
    for tag, msk in (("all offset", np.ones(len(d), bool)), ("offset no-diff", nodiff)):
        x = d.correct_edit_offset.values; mm = ~np.isnan(x) & msk
        print(f"  difficulty {tag}: {100*(x[mm].mean()-d.correct.values[mm].mean()):+.1f} points")

# persistence and repair excluding difference questions (offset shift is 0 there, so the test degenerates)
print("\n== persistence / repair, pie value_read and difference questions excluded")
def num(x):
    try: return float(str(x).replace(",", ""))
    except Exception: return None
def close(u, v, tol): return abs(u - v) <= tol * max(abs(v), 1e-9)
for model, seeds in (("e1_qwen7b", [0, 1, 2]), ("qwen3b", range(5)), ("internvl2", range(5))):
    t = Counter()
    for sd in seeds:
        man = f"{GB}/{MANS[sd]}/manifest.jsonl"; gt = load_manifest_gt(man); raw = {json.loads(l)["instance_id"]: json.loads(l) for l in open(man)}
        Pp = defaultdict(dict); B = {}
        for l in open(f"{GB}/results/{model}_seed{sd}.jsonl"):
            r = json.loads(l)
            if r.get("edit_operator"): Pp[r["instance_id"]][r["edit_operator"]] = r; B[r["instance_id"]] = r["base_parsed"]
        for iid, by in Pp.items():
            if skip(sd, iid) or OP[(sd, iid)] == "difference": continue
            g = gt.get(iid)
            if not g or g["answer_type"] != "numeric" or "scale" not in by or "offset" not in by: continue
            eds = {e["operator"]: e for e in raw[iid]["edits"]}
            a = float(g["answer"]); y0, y1, y2 = num(B[iid]), num(by["scale"]["edit_parsed"]), num(by["offset"]["edit_parsed"])
            if None in (y0, y1, y2) or answers_equal(str(y0), str(a), "numeric"): continue
            cc = float(eds["scale"]["params"]["c"]); dl = float(eds["offset"]["params"]["eff_delta"])
            t["wrong"] += 1
            if not (answers_equal(str(y1), str(cc * y0), "numeric") and answers_equal(str(y2), str(y0 + dl), "numeric")):
                t["flagged"] += 1
                if abs(y2 - y0) >= 1e-9: t["repaired"] += answers_equal(str(round(dl * (y1 - y0) / ((cc - 1) * (y2 - y0)), 4)), str(a), "numeric")
            if abs(a) < 1e-9: continue
            al = (y1 - y0) / ((cc - 1) * a); be = y0 - al * a; p2 = al * (a + dl) + be
            for tol in (.05, .10): t[f"fit{int(tol*100)}"] += close(y2, p2, tol) or (abs(p2) < 1e-9 and abs(y2) < 1e-9)
            t["constant"] += close(y1, y0, .05) and close(y2, y0, .05)
    n = t["wrong"]
    print(f"  {model:10s} wrong={n} fit5={t['fit5']} ({100*t['fit5']/n:.0f}%) fit10={t['fit10']} ({100*t['fit10']/n:.0f}%) constant={t['constant']} flagged={t['flagged']} repaired={t['repaired']}")

# Claude Sonnet 5, seed 0, pie value_read excluded; offset on difference questions reported separately
print("\n== Claude Sonnet 5 (seed 0)")
gt = load_manifest_gt(f"{GB}/rendeq_equiv_v1/manifest.jsonl"); P = defaultdict(list)
for l in open(f"{GB}/results/claudesonnet5_seed0.jsonl"):
    r = json.loads(l); P[r["instance_id"]].append(r)
st = defaultdict(lambda: {"c": [0, 0], "w": [0, 0]}); inst = {"c": [0, 0], "w": [0, 0]}
for iid, recs in P.items():
    if skip(0, iid): continue
    g = gt.get(iid); b = recs[0].get("base_parsed", UNPARSEABLE)
    if not g or b in (UNPARSEABLE, None): continue
    ok = "c" if answers_equal(str(b), str(g["answer"]), g["answer_type"]) else "w"; anyf = anyapp = False
    for r in recs:
        eid, op = r.get("edit_id"), r.get("edit_operator")
        if not eid or not op or eid not in g["edit_phi"]: continue
        e = r.get("edit_parsed", UNPARSEABLE)
        if e in (UNPARSEABLE, None): continue
        ph = g["edit_phi"][eid]; tt = apply_phi_g(str(b), ph["phi_type"], ph["params"], g["answer_type"])
        if tt in (None, UNPARSEABLE): continue
        f = not answers_equal(str(e), str(tt), g["answer_type"])
        key = "offset(difference=identity)" if op == "offset" and OP[(0, iid)] == "difference" else op
        st[key][ok][0] += f; st[key][ok][1] += 1; anyf |= f; anyapp = True
    if anyapp: inst[ok][0] += anyf; inst[ok][1] += 1
print(f"  base accuracy {inst['c'][1]}/{inst['c'][1]+inst['w'][1]}")
for op in ["zoom", "swap_labels", "delete_max", "offset", "offset(difference=identity)", "scale"]:
    x = st[op]; print(f"  {op:28s} wrong {x['w'][0]}/{x['w'][1]}  correct {x['c'][0]}/{x['c'][1]}")
print(f"  ANY edit: wrong {inst['w'][0]}/{inst['w'][1]}  correct {inst['c'][0]}/{inst['c'][1]}")
