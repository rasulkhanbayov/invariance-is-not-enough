import sys, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1])
from rendequiv_metrics import detection_at_matched_fpr, auroc
R = sys.argv[2]
OPS = ["delete_max","offset","scale","swap_labels","zoom"]
for name in ["e1_qwen7b","qwen3b","internvl2"]:
    df = pd.read_csv(f"{R}/{name}_per_seed.csv")
    c = df.correct.values.astype(int)
    rea, ecs, lp = df.rea.values, df.ecs.values, df.logprob.values
    res = np.stack([df[f"resid_{o}"].fillna(0).values for o in OPS])
    app = np.stack([df[f"applies_{o}"].fillna(0).values for o in OPS])
    anyres = ((res*app).sum(0) > 0)
    orrule = np.where(anyres, 0.0, 1.0)          # higher = more confident
    comb = np.minimum(rea, ecs)
    ibem = (rea >= 0.75) & (c == 0)
    ok = ~np.isnan(lp)
    print(f"== {name}: N={len(df)} IBEM={ibem.sum()} acc={c.mean():.3f} logprob-nonNaN={ok.sum()}")
    print(f"   AUROC  REA={auroc(rea,c):.3f} ECS={auroc(ecs,c):.3f} min(REA,ECS)={auroc(comb,c):.3f} OR={auroc(orrule,c):.3f} logprob={auroc(lp[ok],c[ok]):.3f}")
    print(f"   ECS<0.5: det={(ecs<0.5)[ibem].mean():.3f} FPR={(ecs<0.5)[c==1].mean():.3f} | OR-rule: det={anyres[ibem].mean():.3f} FPR={anyres[c==1].mean():.3f}")
    for tf in (0.043, 0.10, 0.1404, 0.20):
        sig = dict(ECS=ecs, OR=orrule, logprob=np.where(ok, lp, np.nanmin(lp)-1))
        out = detection_at_matched_fpr(sig, c, ibem, tf)
        print(f"   target FPR<={tf}: " + "  ".join(f"{k}: det={v['detection']:.3f}@{v['realized_fpr']:.3f}" for k,v in out.items()))
