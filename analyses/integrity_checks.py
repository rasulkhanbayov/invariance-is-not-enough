"""Integrity audit (prompt 15). Checks the premise behind 'swaps should reach few label errors' (Sec. 4):
a persistent permutation error escapes the swap when it confuses the two swapped labels. On comparison questions every
wrong answer is the other swapped label. On extremum questions the swap exchanges the two largest items, so the premise
holds when a wrong extremum answer names the runner-up. Counts, per model, the wrong extremum answers (all, and IBEM)
whose base answer is the runner-up, and how often the swap fires on each kind.
Run from the release root with the rendequiv env."""
import json, sys
from collections import defaultdict
import pandas as pd
sys.path.insert(0, ".")
from rendequiv_score import answers_equal
MANS = {0: "rendeq_equiv_v1"} | {s: f"rendeq_equiv_v1_seed{s}" for s in range(1, 5)}
MODELS = {"e1_qwen7b": (0, 1, 2), "qwen3b": (0, 1, 2, 3, 4), "internvl2": (0, 1, 2, 3, 4)}
for m, seeds in MODELS.items():
    csv = pd.read_csv(f"results/{m}_per_seed.csv")
    key = {(int(r.seed), r.template_id): r for r in csv.itertuples()}
    cnt = defaultdict(int)
    for sd in seeds:
        man = {json.loads(l)["instance_id"]: json.loads(l) for l in open(f"{MANS[sd]}/manifest.jsonl")}
        for iid, x in man.items():
            if x["question"]["qtype"] != "extremum": continue
            row = key.get((sd, iid))
            if row is None or row.correct == 1: continue
            fn = f"results/{m}_seed{sd}.jsonl"
            sw = [e for e in x["edits"] if e["operator"] == "swap_labels"]
            if not sw: continue
            p = sw[0]["params"]; top, second = x["answer"]["value"], (p["label_j"] if p["label_i"] == x["answer"]["value"] else p["label_i"])
            cnt[("base", sd, iid)] = (top, second, row.rea >= .75, row.resid_swap_labels)
    # base answers
    for sd in seeds:
        for l in open(f"results/{m}_seed{sd}.jsonl"):
            r = json.loads(l); k = ("base", sd, r["instance_id"])
            if k in cnt and isinstance(cnt[k], tuple) and cnt[k][0] != "done":   # one comparison per instance
                top, second, ibem, rs = cnt[k]; cnt[k] = ("done", answers_equal(r["base_parsed"], second, "categorical"), ibem, rs)
    tot = defaultdict(lambda: [0, 0, 0, 0])   # n, runner-up, swap fired on runner-up, swap fired on other
    for k, v in cnt.items():
        if not (isinstance(v, tuple) and v[0] == "done"): continue
        _, ru, ibem, rs = v
        for grp in ("all", "IBEM") if ibem else ("all",):
            t = tot[grp]; t[0] += 1; t[1] += ru; t[2] += int(ru and rs == 1); t[3] += int((not ru) and rs == 1)
    for grp, (n, ru, f_ru, f_ot) in tot.items():
        print(f"{m:10s} {grp:4s} wrong extremum={n:3d}  base=runner-up {ru:3d} ({100*ru/max(n,1):.0f}%)  "
              f"swap fired: runner-up {f_ru}/{ru}, other {f_ot}/{n-ru}")
