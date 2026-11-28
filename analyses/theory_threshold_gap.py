"""Theory audit (prompt 5): does the default ECS threshold inherit Theorem 4's completeness?
Theorem 4 needs only ONE of scale/offset to fire. ECS < 0.5 needs MORE THAN HALF of the edits to fire, so with
zoom in the suite (|G|=3) an error caught by exactly one numeric edit has ECS = 2/3 and is not flagged.
Also: magnitude of correct numeric answers, which sets the tolerance margins of the offset edit.
Pie value_read excluded. Run from the release root with the rendequiv env."""
import json, sys
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from exclusions import drop, skip
import numpy as np, pandas as pd
from collections import Counter
MANS = {0: "rendeq_equiv_v1"} | {s: f"rendeq_equiv_v1_seed{s}" for s in range(1, 5)}
OP, ANS = {}, {}
for s, d in MANS.items():
    for l in open(f"{d}/manifest.jsonl"):
        r = json.loads(l); k = (s, r["instance_id"])
        OP[k] = r["question"]["params"].get("op", ""); ANS[k] = (r["answer_type"] if "answer_type" in r else r["question"].get("answer_type"), r.get("answer", r["question"].get("answer")))
for m in ("e1_qwen7b", "qwen3b", "internvl2"):
    d = pd.read_csv(f"results/{m}_per_seed.csv")
    d = drop(d)
    ib = (d.rea >= .75) & (d.correct == 0)
    flag05 = d.ecs < 0.5
    res = d[[c for c in d.columns if c.startswith("resid_")]].fillna(0)
    anyr = res.sum(axis=1) > 0
    print(f"\n== {m}: IBEM n={ib.sum()}  ECS<0.5 {int((ib&flag05).sum())}  any-residual {int((ib&anyr).sum())}")
    nodiff = np.array([OP[(s, t)] != "difference" for s, t in zip(d.seed, d.template_id)])
    both = ib & (d.applies_scale == 1) & (d.applies_offset == 1) & nodiff
    pat = Counter()
    for i in np.where(both)[0]:
        pat[(int(d.resid_scale[i] == 1), int(d.resid_offset[i] == 1), int(d.resid_zoom[i] == 1), bool(flag05[i]))] += 1
    print(f"  numeric IBEM with both numeric edits (no difference questions): n={both.sum()}")
    print("  (scale fires, offset fires, zoom fires, flagged at 0.5): count")
    for k in sorted(pat): print(f"    {k}: {pat[k]}")
    one = sum(v for k, v in pat.items() if k[0] + k[1] == 1); one_missed = sum(v for k, v in pat.items() if k[0] + k[1] == 1 and not k[3])
    print(f"  exactly one numeric edit fires: {one}, of which NOT flagged at 0.5: {one_missed}")
    allnum = sum(v for k, v in pat.items() if k[0] + k[1] >= 1)
    print(f"  at least one numeric edit fires (Theorem 4's rule): {allnum}/{both.sum()}; flagged at 0.5: {sum(v for k,v in pat.items() if k[3])}")
# magnitudes of correct numeric answers (non-difference value_read/arithmetic, seeds 0-2)
vals = []
for s in range(3):
    for l in open(f"{MANS[s]}/manifest.jsonl"):
        r = json.loads(l); q = r["question"]
        if q["answer_type"] != "numeric": continue
        if skip(s, r["instance_id"], r.get("family"), q["qtype"], q.get("params")): continue
        if OP[(s, r["instance_id"])] == "difference": continue
        vals.append(abs(float(r["answer"]["value"])))
vals = np.array(vals)
print(f"\n|a*| for numeric non-difference questions, seeds 0-2 (n={len(vals)}): quartiles {np.percentile(vals,[25,50,75]).round(1)}")
for yv in np.percentile(vals, [25, 50, 75]):
    print(f"  |a*|={yv:.0f}: offset(+10) exposes alpha only if |alpha-1|>{0.05*(yv+10)/10:.2f}; scale(x2) exposes beta only if |beta|>{0.1*yv:.1f}")

# per-instance margins with the real offset shift (n*Delta or k*n*Delta), seeds 0-2
need, bneed = [], []
for s in range(3):
    for l in open(f"{MANS[s]}/manifest.jsonl"):
        r = json.loads(l); q = r["question"]
        if q["answer_type"] != "numeric" or skip(s, r["instance_id"], r.get("family"), q["qtype"], q.get("params")): continue
        a = float(r["answer"]["value"])
        for e in r["edits"]:
            if e["operator"] == "offset":
                dl = float(e["phi_answer"]) - a
                if abs(dl) > 1e-9: need.append(0.05 * abs(a + dl) / abs(dl))
            if e["operator"] == "scale": bneed.append(0.1 * abs(a))
need, bneed = np.array(need), np.array(bneed)
print(f"\nnon-identity offset edits (n={len(need)}): smallest |alpha-1| the offset can expose at 5%, quartiles {np.percentile(need,[25,50,75]).round(2)}")
print(f"scale edits (n={len(bneed)}): smallest |beta| the scale can expose at 5% (= 0.1|a*|), quartiles {np.percentile(bneed,[25,50,75]).round(1)}")

# ECS levels are k/|G| with |G|<=3, so every level below 1 is <= 2/3: is ECS < 0.70 the any-residual rule?
print()
for m in ("e1_qwen7b", "qwen3b", "internvl2"):
    d = pd.read_csv(f"results/{m}_per_seed.csv")
    d = drop(d)
    d = d[d.ecs.notna()]
    anyr = d[[c for c in d.columns if c.startswith("resid_")]].fillna(0).sum(axis=1) > 0
    print(f"{m}: rows {len(d)}, (ECS<0.70) == any residual on {int(((d.ecs < 0.70) == anyr).sum())}; levels below 1: {sorted(set(d.ecs.round(4)) - {1.0})}")
    ib = (d.rea >= .75) & (d.correct == 0)
    sw = ib & (d.applies_swap_labels == 1) & d.resid_swap_labels.notna()
    for qt in ("comparison", "extremum"):
        s = sw & (d.question_type == qt)
        print(f"   IBEM swap on {qt}: fired {int((d.resid_swap_labels[s] == 1).sum())}/{int(s.sum())}")

# When the swap fires on an invariance-blind COMPARISON error, did the model keep its base label?
print()
for m, seeds in (("e1_qwen7b", [0, 1, 2]), ("qwen3b", range(5)), ("internvl2", range(5))):
    d = pd.read_csv(f"results/{m}_per_seed.csv")
    ib = (d.rea >= .75) & (d.correct == 0) & (d.question_type == "comparison") & (d.resid_swap_labels == 1)
    keys = set(zip(d.seed[ib], d.template_id[ib]))
    same = other = 0
    for sd in seeds:
        for l in open(f"results/{m}_seed{sd}.jsonl"):
            r = json.loads(l)
            if r.get("record_type") != "ecs" or r.get("edit_operator") != "swap_labels": continue
            if (int(r["seed"]), r["instance_id"]) not in keys: continue
            if str(r["edit_parsed"]).strip().lower() == str(r["base_parsed"]).strip().lower(): same += 1
            else: other += 1
    print(f"{m}: IBEM comparison errors where the swap fired: {len(keys)}; edited answer = base label {same}, different {other}")
