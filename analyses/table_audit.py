"""Table audit (prompt 13 follow-up, prompt 14). Recomputes the table cells not already reproduced by
nopie_all_numbers.py / method_audit_numbers.py / claim_evidence_checks.py, from the per-seed CSVs.
Run from the release root with the rendequiv env:
    python analyses/table_audit.py
"""
import sys; sys.path.insert(0, ".")
import sys as _s, os as _o; _s.path.insert(0, _o.path.dirname(_o.path.abspath(__file__)))
from exclusions import drop, skip
import numpy as np, pandas as pd
from rendequiv_metrics import risk_coverage, auroc

def load(m):
    d = pd.read_csv(f"results/{m}_per_seed.csv")
    return drop(d)

d = load("e1_qwen7b"); c = d.correct.values.astype(int); rea, ecs = d.rea.values, d.ecs.values
comb = np.minimum(rea, ecs); ib = (rea >= .75) & (c == 0)
print(f"primary N={len(d)} IBEM={ib.sum()}")

# Table 2 note g: comb threshold within a 5% budget (flag score <= t), and its IBEM detection
ok = [t for t in np.unique(comb) if (comb <= t)[c == 1].mean() <= 0.05]
t5 = max(ok); print(f"note g: comb threshold at 5% = {t5:.4f} (2/7 = {2/7:.4f}); FPR {(comb <= t5)[c == 1].mean():.4f}; "
                    f"IBEM {(comb <= t5)[ib].sum()}/{ib.sum()}")
ok = [t for t in np.unique(ecs) if (ecs <= t)[c == 1].mean() <= 0.05]
print(f"   ECS threshold at 5% = {max(ok):.4f}, IBEM {(ecs <= max(ok))[ib].sum()}/{ib.sum()}")

# Table 2 RC column -> App C: RC-AUC of REA, ECS, comb, and paired bootstrap of ECS - REA (row level, 2000)
rc = {k: risk_coverage(s, c)[2] for k, s in (("REA", rea), ("ECS", ecs), ("comb", comb))}
print("RC-AUC " + "  ".join(f"{k}={v:.3f}" for k, v in rc.items()))
rng = np.random.default_rng(0); diffs = {"ECS-REA": [], "comb-REA": []}
for _ in range(2000):
    s = rng.integers(0, len(c), len(c)); r0 = risk_coverage(rea[s], c[s])[2]
    diffs["ECS-REA"].append(risk_coverage(ecs[s], c[s])[2] - r0); diffs["comb-REA"].append(risk_coverage(comb[s], c[s])[2] - r0)
for k, v in diffs.items():
    print(f"   {k}: {rc[k.split('-')[0]] - rc['REA']:+.3f} [{np.percentile(v, 2.5):+.3f},{np.percentile(v, 97.5):+.3f}]")

# Table 3 (per family): exact accuracy and the question types of IBEM
for fam, g in d.groupby("family"):
    gi = (g.rea >= .75) & (g.correct == 0)
    print(f"family {fam:12s} N={len(g)} correct={int(g.correct.sum())} acc={g.correct.mean():.4f} "
          f"IBEM={int(gi.sum())} ({100*gi.mean():.1f}%) flagged={int((g.ecs < .5)[gi].sum())} "
          f"comb AUROC={auroc(np.minimum(g.rea, g.ecs).values, g.correct.values.astype(int)) if g.correct.nunique() > 1 else float('nan'):.3f} "
          f"IBEM qtypes={dict(g[gi].question_type.value_counts())}")
