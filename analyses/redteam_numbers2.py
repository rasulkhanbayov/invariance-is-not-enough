"""Red-team follow-ups, part 2 (run with REND_EXCLUDE_AMBIGUOUS=1 from the release root):
per-family counts under the new flag; hand-sample zoom rates; runner-up premise and label keeping on the cleaned set;
brute-force check of objection M2 (pointwise vs class-level undetectable permutations for a swap and an m-cycle)."""
import json, os, sys, itertools
import numpy as np, pandas as pd
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, ".")
assert os.environ.get("REND_EXCLUDE_AMBIGUOUS") == "1"
from exclusions import drop, skip
from rendequiv_score import answers_equal
MANS = {0: "rendeq_equiv_v1"} | {s: f"rendeq_equiv_v1_seed{s}" for s in range(1, 5)}
OPS, MAN = {}, {}
for sd in range(5):
    for l in open(f"{MANS[sd]}/manifest.jsonl"):
        r = json.loads(l); OPS[(sd, r["instance_id"])] = r["question"]["params"].get("op", ""); MAN[(sd, r["instance_id"])] = r
def flags(d):
    diffq = np.array([OPS[(int(s), t)] == "difference" for s, t in zip(d.seed, d.template_id)])
    f = lambda op: (d[f"applies_{op}"].fillna(0).values == 1) & (d[f"resid_{op}"].fillna(0).values == 1)
    return f("scale") | (f("offset") & ~diffq) | f("delete_max") | f("swap_labels")
d = drop(pd.read_csv("results/e1_qwen7b_per_seed.csv")); d["flag"] = flags(d); ib = (d.rea >= .75) & (d.correct == 0)
print("per family (primary): N, accuracy %, IBEM n (%), flagged by any data edit on IBEM")
for fam, g in d.groupby("family"):
    gi = ib[g.index]; print(f"   {fam:12s} N={len(g)} acc={100*g.correct.mean():.1f} IBEM={int(gi.sum())} ({100*gi.mean():.1f}%) flagged {int(g.flag[gi].sum())}/{int(gi.sum())}")
for m, seeds in {"e1_qwen7b": (0, 1, 2), "qwen3b": range(5), "internvl2": range(5)}.items():
    d = drop(pd.read_csv(f"results/{m}_per_seed.csv")); ib = (d.rea >= .75) & (d.correct == 0)
    base, swap = {}, {}
    for sd in seeds:
        for l in open(f"results/{m}_seed{sd}.jsonl"):
            r = json.loads(l); base.setdefault((sd, r["instance_id"]), r["base_parsed"])
            if r.get("edit_operator") == "swap_labels": swap[(sd, r["instance_id"])] = r["edit_parsed"]
    ru = n = 0; kept = fired = 0
    for r in d[ib & (d.applies_swap_labels == 1)].itertuples():
        k = (int(r.seed), r.template_id); p = [e for e in MAN[k]["edits"] if e["operator"] == "swap_labels"][0]["params"]
        gold = MAN[k]["answer"]["value"]; other = p["label_j"] if p["label_i"] == gold else p["label_i"]
        if r.question_type == "extremum": n += 1; ru += answers_equal(str(base[k]), other, "categorical")
        if r.resid_swap_labels == 1: fired += 1; kept += answers_equal(str(swap[k]), str(base[k]), "categorical")
    print(f"{m}: IBEM extremum errors naming the runner-up {ru}/{n}; swap fired on {fired} IBEM label errors, model kept its label in {kept}")
# hand sample (REA-independent), zoom firing by answer type
S = json.load(open("results/x7b_sample.json")); key = {"qwen7b": "e1_qwen7b", "qwen3b": "qwen3b", "internvl2": "internvl2"}
csv = {k: pd.read_csv(f"results/{v}_per_seed.csv") for k, v in key.items()}; z = defaultdict(lambda: [0, 0]); per = defaultdict(int)
for s in S:
    if skip(s["seed"], s["instance_id"], s["family"], s["qtype"]): continue
    row = csv[s["model"]]; row = row[(row.template_id == s["instance_id"]) & (row.seed == s["seed"])].iloc[0]; per[s["model"]] += 1
    t = "numeric" if s["answer_type"] == "numeric" else "categorical"
    if row.applies_zoom == 1 and not pd.isna(row.resid_zoom): z[t][0] += int(row.resid_zoom == 1); z[t][1] += 1
print("hand sample after exclusions:", dict(per), "| zoom fires:", {k: f"{v[0]}/{v[1]}" for k, v in z.items()})
# M2: pointwise (at the true answer a*) vs class-level undetectable permutations
for m in (3, 4, 5, 6):
    perms = list(itertools.permutations(range(m))); sw = {0: 1, 1: 0}; swap = tuple(sw.get(i, i) for i in range(m)); cyc = tuple((i + 1) % m for i in range(m))
    a = 0
    for nm, ph in (("swap (0 1)", swap), ("m-cycle", cyc)):
        point = [e for e in perms if e[ph[a]] == ph[e[a]]]; cls = [e for e in perms if all(e[ph[x]] == ph[e[x]] for x in range(m))]
        wrong = [e for e in point if e[a] != a]
        print(f"   m={m} {nm:10s}: pointwise at a*=0 {len(point):4d} (wrong-answer errors {len(wrong):3d} of {sum(e[a] != a for e in perms)}) | centralizer {len(cls)}")
# perturbation-uncertainty probe (seed 0): its invariance-blind errors after the exclusions
R = [json.loads(l) for l in open("results/perturb_qwen7b_seed0_scored.jsonl")]
ib = [r for r in R if r["ibem_flag"]]; keep = [r for r in ib if not skip(r["data_seed"], r["instance_id"], r["family"], r["qtype"])]
print(f"perturbation probe: {len(R)} instances, IBEM {len(ib)}, after exclusions {len(keep)}; flagged (pu < -0.5) among kept {sum(r['perturbation_uncertainty'] < -0.5 for r in keep)}")
