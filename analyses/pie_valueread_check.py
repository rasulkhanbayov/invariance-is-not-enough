"""Pie value_read validity check. Pie charts print only rounded percentages (autopct "%1.0f%%",
rendeq_generator.py:884), but the gold answer to "What percentage/value does the slice ... represent?"
is the RAW value (sampled in [5,40], never printed). A reader of the printed percentage answers an
integer that is UNCHANGED under the x2 scale edit (shares are scale-invariant)."""
import sys, json, numpy as np, pandas as pd
from collections import defaultdict
GB = sys.argv[1]
MODELS = [("e1_qwen7b", [0,1,2]), ("qwen3b", [0,1,2,3,4]), ("internvl2", [0,1,2,3,4])]
for m, seeds in MODELS:
    d = pd.read_csv(f"{GB}/results/{m}_per_seed.csv"); c = d.correct.values.astype(int)
    ibem = (d.rea >= 0.75) & (c == 0)
    pv = (d.family == "pie") & (d.question_type == "value_read")
    print(f"== {m}: N={len(d)} IBEM={ibem.sum()} | pie value_read: n={pv.sum()} acc={c[pv].mean():.3f} "
          f"in IBEM={int((ibem & pv).sum())} ({(ibem & pv).sum()/ibem.sum():.1%} of IBEM) "
          f"ECS<0.5 on those={((d.ecs < 0.5) & ibem & pv).sum()}/{int((ibem & pv).sum())}")
    print("   IBEM by family/qtype:", dict(d[ibem].groupby(["family","question_type"]).size().sort_values(ascending=False).head(6)))
    # answers: base integer? unchanged under scale?
    tot = defaultdict(int)
    for s in seeds:
        P = defaultdict(dict); B = {}
        for l in open(f"{GB}/results/{m}_seed{s}.jsonl"):
            r = json.loads(l)
            if r["instance_id"].startswith("pie_value_read") and r.get("edit_operator"):
                P[r["instance_id"]][r["edit_operator"]] = r["edit_parsed"]; B[r["instance_id"]] = r["base_parsed"]
        sub = d[(d.seed == s) & pv]
        for _, row in sub.iterrows():
            iid = row.template_id; b = B.get(iid); sc = P.get(iid, {}).get("scale")
            if b is None or sc is None: continue
            try: bf, sf = float(b), float(sc)
            except ValueError: continue
            k = "wrong" if row.correct == 0 else "right"
            tot[k+"_n"] += 1; tot[k+"_int"] += bf.is_integer(); tot[k+"_unchanged_under_x2"] += (abs(bf - sf) < 1e-9)
            tot[k+"_doubled_under_x2"] += (abs(sf - 2*bf) <= 0.05*abs(2*bf))
    print("   pie value_read answers:", dict(tot))
