"""Impact of excluding the ill-posed pie value_read instances on the paper's key numbers."""
import sys, numpy as np, pandas as pd
GB = sys.argv[1]; sys.path.insert(0, GB)
from rendequiv_metrics import auroc, detection_at_matched_fpr
OPS = ["zoom", "swap_labels", "delete_max", "offset", "scale"]
for m in ("e1_qwen7b", "qwen3b", "internvl2"):
    full = pd.read_csv(f"{GB}/results/{m}_per_seed.csv")
    for tag, d in (("ALL", full), ("NO pie value_read", full[~((full.family == "pie") & (full.question_type == "value_read"))])):
        c = d.correct.values.astype(int); rea, ecs, lp = d.rea.values, d.ecs.values, d.logprob.values
        comb = np.minimum(rea, ecs); ib = (rea >= .75) & (c == 0)
        line = (f"{m:10s} {tag:18s} N={len(d)} acc={c.mean():.3f} IBEM={ib.sum():3d} | AUROC REA={auroc(rea,c):.3f} "
                f"ECS={auroc(ecs,c):.3f} logprob={auroc(lp,c):.3f} REA^ECS={auroc(comb,c):.3f} | ECS<0.5 on IBEM={(ecs<.5)[ib].mean():.3f}"
                f" (FPR {(ecs<.5)[c==1].mean():.3f})")
        print(line)
        for b in (.05, .15):
            o = detection_at_matched_fpr(dict(ECS=ecs, logprob=lp), c, ib, b)
            print(f"      budget {b:.2f}: " + "  ".join(f"{k}={v['detection']:.3f}@{v['realized_fpr']:.3f}" for k, v in o.items()))
        per = []
        for op in OPS:
            sel = ib & (d[f"applies_{op}"].fillna(0).values == 1) & ~d[f"resid_{op}"].isna().values
            per.append(f"{op}={int((d[f'resid_{op}'].values[sel]==1).sum())}/{int(sel.sum())}")
        print("      per-edit on IBEM: " + "  ".join(per))
