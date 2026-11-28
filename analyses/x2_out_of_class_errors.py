"""X2 (claim-evidence ledger): what do the errors outside the affine class look like?
Population (fixed before looking): primary model, wrong numeric answers with both numeric edits, no difference
questions (the 155 of the persistence test), that fit NO single affine map even at 10% tolerance.
Mechanical categories, assigned in this order:
  A wrong item   - value read-off whose base answer is within 5% of another plotted quantity (another item, a group total,
                   or a single segment), not of the asked one. Chance rate: the same test against the candidate set of a
                   random other chart of the same family and question type (200 draws per error).
  B corrected    - the model answers at least one numeric-edited chart correctly, so the error did not persist.
  C ignores edit - under exactly one numeric edit the answer stays within 5% of the base answer.
  D other.
Examples: the first error of each category by (seed, instance id); plus the first InternVL2 comparison error whose
swap fired. Run from the release root with the rendequiv env."""
import json, sys
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from exclusions import drop, skip
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, ".")
import rendeq_edits as RE
from rendequiv_score import load_manifest_gt, apply_phi_g, answers_equal, UNPARSEABLE
MANS = {0: "rendeq_equiv_v1"} | {s: f"rendeq_equiv_v1_seed{s}" for s in range(1, 5)}

def regenerate(seed):                       # same rng stream as verify_edit_transforms.py
    rng = np.random.default_rng(seed); out = {}
    for fam in RE.PLOT_FAMILIES:
        cnt = att = 0
        while cnt < 50 and att < 250:
            att += 1
            diff = RE.Difficulty(n_series=int(rng.integers(3, 6)), n_points=int(rng.integers(5, 9)),
                                 precision=int(rng.integers(0, 2)),
                                 near_tie_gap=float(rng.choice([1.0, 2.0])) if rng.random() < 0.25 else None,
                                 overlap=float(rng.uniform(0, 0.5)))
            inst = RE.make_instance(rng, fam, diff, K=8)
            if RE.self_check_instance(inst): continue
            edits = RE.build_edit_suite(inst.data, inst.question, inst.answer, rng)
            if not edits: continue
            out[inst.instance_id] = inst; cnt += 1
    return out
def num(x):
    try: return float(str(x).replace(",", ""))
    except Exception: return None
def close(u, v, tol=.05): return abs(u - v) <= tol * max(abs(v), 1e-9)
def candidates(inst):
    v = np.asarray(inst.data.values, float); c = list(v.ravel())
    if v.ndim == 2: c += list(v.sum(axis=0)) + list(v.sum(axis=1))
    return np.array(c)

rows = []; INST = {}
for sd in (0, 1, 2):
    man = f"{MANS[sd]}/manifest.jsonl"; gt = load_manifest_gt(man); raw = {json.loads(l)["instance_id"]: json.loads(l) for l in open(man)}
    regen = regenerate(sd); assert set(regen) == set(gt), "regeneration mismatch"
    for k, v in regen.items(): INST[(sd, k)] = v
    P, Bs = defaultdict(dict), {}
    for l in open(f"results/e1_qwen7b_seed{sd}.jsonl"):
        r = json.loads(l)
        if r.get("edit_operator"): P[r["instance_id"]][r["edit_operator"]] = r; Bs[r["instance_id"]] = r["base_parsed"]
    for iid, by in P.items():
        g = gt[iid]; q = raw[iid]["question"]
        if skip(sd, iid, None, q["qtype"], q["params"]) or q["params"].get("op") == "difference": continue
        if g["answer_type"] != "numeric" or "scale" not in by or "offset" not in by: continue
        a = float(g["answer"]); eds = {e["operator"]: e for e in raw[iid]["edits"]}
        y0, y1, y2 = num(Bs[iid]), num(by["scale"]["edit_parsed"]), num(by["offset"]["edit_parsed"])
        if None in (y0, y1, y2) or close(y0, a): continue
        cc = float(eds["scale"]["params"]["c"]); dl = float(eds["offset"]["params"]["eff_delta"])
        fit10 = False
        if abs(a) > 1e-9:
            al = (y1 - y0) / ((cc - 1) * a); be = y0 - al * a; fit10 = close(y2, al * (a + dl) + be, .10)
        rows.append(dict(seed=sd, iid=iid, fam=g["family"], qtype=g["qtype"], text=q["text"], a=a, y0=y0, y1=y1, y2=y2,
                         t1=float(eds["scale"]["phi_answer"]), t2=float(eds["offset"]["phi_answer"]), c=cc, dl=dl, fit10=fit10,
                         zoom=num(by["zoom"]["edit_parsed"]) if "zoom" in by else None))
print(f"wrong numeric answers with both edits: {len(rows)}; fit at 10%: {sum(r['fit10'] for r in rows)}")
out = [r for r in rows if not r["fit10"]]
# category features
rng = np.random.default_rng(0)
pool = defaultdict(list)
for (sd, iid), inst in INST.items(): pool[(inst.data.family, inst.question.qtype)].append((sd, iid))
hits = chance = nvr = 0
for r in out:
    inst = INST[(r["seed"], r["iid"])]; cand = candidates(inst); cand = cand[~np.array([close(x, r["a"]) for x in cand])]
    r["A"] = r["qtype"] == "value_read" and any(close(r["y0"], x) for x in cand)
    if r["qtype"] == "value_read":
        nvr += 1; hits += r["A"]
        others = [k for k in pool[(r["fam"], r["qtype"])] if k != (r["seed"], r["iid"])]
        draws = [others[i] for i in rng.integers(0, len(others), 200)]
        chance += np.mean([any(close(r["y0"], x) for x in candidates(INST[k])) for k in draws])
    r["B"] = close(r["y1"], r["t1"]) or close(r["y2"], r["t2"])
    r["C"] = close(r["y1"], r["y0"]) != close(r["y2"], r["y0"])
    r["cat"] = "B corrected on an edit" if r["B"] else "C ignores one edit" if r["C"] else "D other"
    # (A was pre-specified as the first category, but it turned out to be at chance level, see the printout,
    #  so it is reported only as a property and not used to assign categories.)
print(f"outside the affine class even at 10%: {len(out)}")
print(f"  value read-offs among them: {nvr}; matching another plotted quantity: {hits} (chance against other charts: {chance:.1f} expected)")
print("  properties (overlapping): wrong item", sum(r["A"] for r in out), "| corrected on an edited chart", sum(r["B"] for r in out),
      "| ignores exactly one edit", sum(r["C"] for r in out))
print("  categories (first match):", dict(Counter(r["cat"] for r in out)))
print("  by family:", dict(Counter(r["fam"] for r in out)), "| by question type:", dict(Counter(r["qtype"] for r in out)))
print("\nexamples (first per category by seed, id):")
for cat in ("B corrected on an edit", "C ignores one edit", "D other"):
    ex = sorted([r for r in out if r["cat"] == cat], key=lambda r: (r["seed"], r["iid"]))
    if not ex: continue
    r = ex[0]; inst = INST[(r["seed"], r["iid"])]
    print(f"  [{cat}] seed {r['seed']} {r['iid']} | {r['text']} | a*={r['a']}")
    print(f"     base {r['y0']} | x{r['c']:g}: true {r['t1']}, answer {r['y1']}, ECS target {r['c']*r['y0']:.4g} | +{r['dl']:g}: true {r['t2']}, answer {r['y2']}, ECS target {r['y0']+r['dl']:.4g} | zoom answer {r['zoom']}")
    print(f"     data labels {inst.data.labels} values {np.round(np.asarray(inst.data.values, float), 1).tolist()}")
# InternVL2 comparison example
print("\nInternVL2 comparison error with the swap fired (first by seed, id):")
done = False
for sd in range(5):
    gt = load_manifest_gt(f"{MANS[sd]}/manifest.jsonl"); recs = defaultdict(list)
    for l in open(f"results/internvl2_seed{sd}.jsonl"):
        r = json.loads(l); recs[r["instance_id"]].append(r)
    for iid in sorted(recs):
        g = gt[iid]
        if g["qtype"] != "comparison" or skip(sd, iid, g.get("family"), g["qtype"]): continue
        inv = [r for r in recs[iid] if r.get("record_type") == "invariance"]
        base = next((r["base_parsed"] for r in inv if int(r.get("style_idx", -1)) == 0), None)
        others = [r["base_parsed"] for r in inv if int(r.get("style_idx", -1)) != 0 and r["base_parsed"] != UNPARSEABLE]
        if base is None or answers_equal(base, str(g["answer"]), "categorical"): continue
        rea = np.mean([answers_equal(o, base, "categorical") for o in others]) if others else 0
        if rea < .75: continue
        sw = next((r for r in recs[iid] if r.get("edit_operator") == "swap_labels"), None)
        if sw is None: continue
        ph = g["edit_phi"][sw["edit_id"]]; tgt = apply_phi_g(base, ph["phi_type"], ph["params"], "categorical")
        if answers_equal(str(sw["edit_parsed"]), str(tgt), "categorical"): continue
        print(f"  seed {sd} {iid} | {recs[iid][0]['question_text']} | true {g['answer']} | base {base} (REA {rea:.2f}) | "
              f"after swap: true {ph['phi_answer']}, answer {sw['edit_parsed']}, ECS target {tgt}")
        done = True; break
    if done: break

# Log-axis pattern seen in the examples: answers with one significant digit (1, 2, 5, 20, 50, 100 ...), i.e. gridline values.
def one_digit(x):
    if x is None or x <= 0: return False
    m = x / 10 ** np.floor(np.log10(x)); return abs(m - round(m)) < 1e-9
print("\nshare of answers with one significant digit (gridline-like values)")
for nm, grp in (("log-axis, outside the class", [r for r in out if r["fam"] == "log_axis"]),
                ("other families, outside the class", [r for r in out if r["fam"] != "log_axis"]),
                ("log-axis, fitting the class", [r for r in rows if r["fit10"] and r["fam"] == "log_axis"])):
    ans = [x for r in grp for x in (r["y0"], r["y1"], r["y2"])]; tru = [x for r in grp for x in (r["a"], r["t1"], r["t2"])]
    print(f"  {nm}: model answers {sum(map(one_digit, ans))}/{len(ans)}, true answers {sum(map(one_digit, tru))}/{len(tru)}")

# How many of the out-of-class errors are invariance-blind (REA >= 0.75)? Compare with those inside the class.
import pandas as pd
csv = pd.read_csv("results/e1_qwen7b_per_seed.csv").set_index(["seed", "template_id"])
for nm, grp in ((f"outside the class ({len(out)})", out), (f"inside the class at 10% ({sum(r['fit10'] for r in rows)})", [r for r in rows if r["fit10"]])):
    rr = [csv.loc[(r["seed"], r["iid"])] for r in grp]
    ib = sum(x.rea >= .75 for x in rr); fl = sum(x.ecs < .5 for x in rr); anyr = sum((x[["resid_scale", "resid_offset", "resid_zoom"]].fillna(0) > 0).any() for x in rr)
    print(f"{nm}: invariance-blind {ib}; ECS<0.5 {fl}; any residual {anyr}")
