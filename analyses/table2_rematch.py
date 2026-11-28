"""Re-derive Table 2's IBEM-detection column at truly matched operating points.
Each signal gets the largest threshold whose realized FPR on correct instances is <= target;
realized FPR is reported next to every detection rate. Pooled = Qwen2.5-VL-7B, 3 seeds (N=900);
seed-0 block adds self-consistency and semantic entropy (only measured on seed 0)."""
import sys, json, numpy as np, pandas as pd
GB = sys.argv[1]; sys.path.insert(0, GB)
from rendequiv_metrics import detection_at_matched_fpr, auroc, risk_coverage
df = pd.read_csv(f"{GB}/results/e1_qwen7b_per_seed.csv")
c = df.correct.values.astype(int); rea, ecs, lp = df.rea.values, df.ecs.values, df.logprob.values
ibem = (rea >= 0.75) & (c == 0); comb = np.minimum(rea, ecs)
print(f"POOLED N={len(df)} IBEM={ibem.sum()}")
for name, s in dict(REA=rea, ECS=ecs, logprob=lp, **{"REA^ECS": comb}).items():
    print(f"  {name:8s} AUROC={auroc(s,c):.3f}")
for tf in (0.05, 0.15):
    out = detection_at_matched_fpr(dict(REA=rea, ECS=ecs, logprob=lp, **{"REA^ECS": comb}), c, ibem, tf)
    print(f"  target FPR<={tf}: " + "  ".join(f"{k}={v['detection']:.3f}@{v['realized_fpr']:.3f}" for k,v in out.items()))
R = [json.loads(l) for l in open(f"{GB}/results/selfconsist_qwen7b_seed0_scored.jsonl")]
c0 = np.array([int(r["correct_base"]) for r in R]); rea0 = np.array([r["rea"] for r in R], float)
sig0 = {"ECS": np.array([r["ecs"] for r in R], float), "logprob": np.array([r["base_mean_logprob"] for r in R], float),
        "self-consistency": np.array([r["sc_rate"] for r in R], float), "semantic entropy": np.array([r["semantic_entropy"] for r in R], float)}
ib0 = (rea0 >= 0.75) & (c0 == 0)
print(f"SEED 0 N={len(R)} IBEM={ib0.sum()}")
for tf in (0.05, 0.15):
    out = detection_at_matched_fpr(sig0, c0, ib0, tf)
    print(f"  target FPR<={tf}: " + "  ".join(f"{k}={v['detection']:.3f}@{v['realized_fpr']:.3f}" for k,v in out.items()))

for m in ("qwen3b", "internvl2"):
    d = pd.read_csv(f"{GB}/results/{m}_per_seed.csv"); cc = d.correct.values.astype(int)
    r, e, l = d.rea.values, d.ecs.values, d.logprob.values; cb = np.minimum(r, e); ib = (r >= 0.75) & (cc == 0)
    per = [auroc(np.minimum(g.rea.values, g.ecs.values), g.correct.values.astype(int)) for _, g in d.groupby("seed")]
    print(f"{m}: N={len(d)} IBEM={ib.sum()} AUROC REA={auroc(r,cc):.3f} ECS={auroc(e,cc):.3f} logprob={auroc(l,cc):.3f} "
          f"REA^ECS pooled={auroc(cb,cc):.3f} per-seed={[round(x,3) for x in per]} mean={np.mean(per):.3f}")
    for tf in (0.05, 0.15):
        out = detection_at_matched_fpr(dict(ECS=e, logprob=l, **{"REA^ECS": cb}), cc, ib, tf)
        print(f"  target FPR<={tf}: " + "  ".join(f"{k}={v['detection']:.3f}@{v['realized_fpr']:.3f}" for k,v in out.items()))
