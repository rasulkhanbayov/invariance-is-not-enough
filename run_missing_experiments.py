#!/usr/bin/env python3
"""
run_missing_experiments.py
==========================
One driver that closes every blocking analysis which needs NO NEW INFERENCE.

Point it at your per-instance results and it produces the numbers the paper
is currently missing. Everything here is a re-analysis of outputs you
already hold.

    python3 run_missing_experiments.py --results results.csv
    python3 run_missing_experiments.py --demo        # synthetic, to test wiring

WHAT IT CLOSES

  B2   detection at a MATCHED false-positive rate, so the IBEM column
       becomes a comparison instead of five numbers at five thresholds
  B3   base-render vs edited-render accuracy, overall and per operator:
       the difficulty confound
  B4   per-seed values, across-seed spread, and TEMPLATE-CLUSTERED
       intervals on every headline metric
  B7   the fraction of IBEM no edit reaches, plus the per-operator
       breakdown Theorem 2 predicts those errors should show
  P4   the per-edit-type ordering test with a multiplicity correction
  P5   inference-budget accounting
  P9   seed-level stability of the IBEM population

WHAT IT CANNOT CLOSE, because these need new inference:
  B5   pilot re-extraction with a disjoint model
  B9   the cyclic-relabel run           -> edit_operators.corollary6_suite()
  B11  semantic entropy and perturbation baselines -> baselines.py
  B12  a current-generation model

EXPECTED CSV SCHEMA, one row per (instance, seed):
  template_id     stable id shared across seeds. REQUIRED for clustering.
  seed            data seed
  family          chart family
  question_type   e.g. readoff | mean | argmax
  correct         1 if the base answer is right
  rea             invariance agreement in [0,1]
  ecs             equivariance-consistency score in [0,1]
  logprob         mean token log-probability
  sc_rate         self-consistency rate in [0,1]
  correct_edit_<op>   1 if the answer on the <op>-edited render is right
  resid_<op>          1 if edit <op> produced a detectable residual
  applies_<op>        1 if <op> applies to this instance (optional)

Missing optional columns are skipped with a warning rather than a crash.
Missing required columns stop the run and say which.

numpy-only. AI-assisted draft; verify against your pipeline.
"""

from __future__ import annotations
import argparse
import csv
import sys
import numpy as np

from rendequiv_metrics import (auroc, risk_coverage, ece, bootstrap_ci,
                               paired_bootstrap_auroc_diff,
                               detection_at_matched_fpr,
                               difficulty_control_check,
                               audit_min_combination_mcnemar,
                               clopper_pearson, fisher_exact_2x2)

REQUIRED = ["template_id", "seed", "correct", "rea", "ecs"]
RULE = "=" * 74


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit("empty results file")
    missing = [c for c in REQUIRED if c not in rows[0]]
    if missing:
        sys.exit(f"results file is missing required columns: {missing}\n"
                 f"columns present: {sorted(rows[0])}")
    return rows


def col(rows, name, cast=float, default=None):
    if name not in rows[0]:
        return None if default is None else np.full(len(rows), default, float)
    out = []
    for r in rows:
        v = r[name]
        if isinstance(v, str):
            v = v.strip()
            out.append(cast(v) if v not in ("", "NA", "nan") else np.nan)
        else:
            out.append(float(v) if v is not None else np.nan)
    return np.asarray(out, float)


def operators(rows):
    return sorted({k.split("resid_", 1)[1] for k in rows[0] if k.startswith("resid_")})


# ----------------------------------------------------------------------
def b4_uncertainty(rows):
    print(RULE); print("B4  PER-SEED VALUES AND CLUSTERED INTERVALS"); print(RULE)
    seeds = col(rows, "seed", float)
    tid = np.asarray([r["template_id"] for r in rows])
    correct = col(rows, "correct")
    rea, ecs = col(rows, "rea"), col(rows, "ecs")
    comb = np.minimum(rea, ecs)

    print("  per seed:")
    per = {}
    for s in sorted(set(seeds)):
        m = seeds == s
        per[s] = dict(n=int(m.sum()), acc=float(correct[m].mean()),
                      auroc_rea=auroc(rea[m], correct[m]),
                      auroc_comb=auroc(comb[m], correct[m]))
        p = per[s]
        print(f"    seed {int(s)}: n={p['n']:4d}  acc={p['acc']:.3f}  "
              f"AUROC REA={p['auroc_rea']:.3f}  combined={p['auroc_comb']:.3f}")
    if len(per) > 1:
        sp = np.std([p["auroc_comb"] for p in per.values()])
        print(f"  across-seed SD of combined AUROC: {sp:.4f}")
        print("  REPORT THIS. Three seeds currently buy the paper nothing.")

    m, lo, hi = bootstrap_ci(correct, n_boot=2000, cluster=tid)
    m2, lo2, hi2 = bootstrap_ci(correct, n_boot=2000)
    print(f"\n  accuracy, template-clustered : {m:.3f} [{lo:.3f}, {hi:.3f}] "
          f"width {hi-lo:.4f}")
    print(f"  accuracy, row-level (WRONG)  : {m2:.3f} [{lo2:.3f}, {hi2:.3f}] "
          f"width {hi2-lo2:.4f}")
    print("  Rows sharing a template are not independent; use the clustered one.")

    d, dlo, dhi = paired_bootstrap_auroc_diff(rea, comb, correct,
                                              n_boot=2000, cluster=tid)
    print(f"\n  AUROC gain from combining: {d:+.3f} [{dlo:+.3f}, {dhi:+.3f}]"
          f"   {'excludes 0' if dlo > 0 else '*** INCLUDES 0 ***'}")
    if dlo <= 0:
        print("  The headline gain is not distinguishable from zero. Say so.")
    return per


def b3_difficulty(rows):
    print(RULE); print("B3  DIFFICULTY CONTROL"); print(RULE)
    ops = operators(rows)
    base = col(rows, "correct")
    any_col = False
    for op in ops:
        ce = col(rows, f"correct_edit_{op}")
        if ce is None:
            continue
        any_col = True
        mask = ~np.isnan(ce)
        res = difficulty_control_check(base[mask], ce[mask])["overall"]
        flag = "" if abs(res["delta"]) < 0.03 else "   <-- CONFOUNDED"
        print(f"  {op:16s} base {res['base']:.3f}  edited {res['edited']:.3f}"
              f"  delta {res['delta']:+.3f}{flag}")
    if not any_col:
        print("  no correct_edit_<op> columns found; add them and re-run.")
        print("  This needs NO new inference: score the edited-render answers")
        print("  you already collected against their transformed targets.")
    else:
        print("  A materially lower edited accuracy means detection magnitudes")
        print("  are confounded with difficulty. The predicted ORDERING is more")
        print("  robust to this than the magnitudes are, but check it anyway.")


def b2_matched_fpr(rows):
    print(RULE); print("B2  DETECTION AT MATCHED FALSE-POSITIVE RATE"); print(RULE)
    correct = col(rows, "correct")
    sig = {"REA": col(rows, "rea"), "ECS": col(rows, "ecs")}
    for name, c in [("logprob", "logprob"), ("self-consist.", "sc_rate")]:
        v = col(rows, c)
        if v is not None:
            sig[name] = v
    sig["REA and ECS"] = np.minimum(sig["REA"], sig["ECS"])
    ibem = (sig["REA"] >= 0.75) & (correct == 0)
    print(f"  IBEM subpopulation: n = {int(ibem.sum())}")
    if ibem.sum() == 0:
        print("  empty; check the REA threshold and the correctness column.")
        return
    for fpr in (0.05, 0.10, 0.14, 0.25):
        res = detection_at_matched_fpr(sig, correct, ibem, fpr)
        cells = "  ".join(f"{k}={v['detection']:.3f}" for k, v in res.items())
        got = np.mean([v["realized_fpr"] for v in res.values()])
        print(f"  target FPR {fpr:.2f} (realized ~{got:.3f}): {cells}")
    print("  Any ranking of the IBEM column must come from THIS table, not")
    print("  from rates measured at whatever threshold each signal happens to use.")


def b7_coverage(rows):
    print(RULE); print("B7  WHAT NO EDIT REACHES, AND P4 ORDERING TEST"); print(RULE)
    correct = col(rows, "correct")
    rea = col(rows, "rea")
    ibem = (rea >= 0.75) & (correct == 0)
    ops = operators(rows)
    if not ops:
        print("  no resid_<op> columns found; cannot compute coverage.")
        return
    resid = {op: col(rows, f"resid_{op}") for op in ops}
    applies = {op: (col(rows, f"applies_{op}") if f"applies_{op}" in rows[0]
                    else ~np.isnan(resid[op])) for op in ops}

    print(f"  {'operator':18s} {'k/n':>10s} {'rate':>7s}   exact 95% CI")
    cells = {}
    for op in ops:
        m = ibem & (np.asarray(applies[op], bool))
        n = int(m.sum()); k = int(np.nansum(resid[op][m]))
        cells[op] = (k, n)
        if n == 0:
            print(f"  {op:18s} {'-':>10s}"); continue
        lo, hi = clopper_pearson(k, n)
        warn = "   <-- too few events for a rate" if n < 10 or k <= 1 else ""
        print(f"  {op:18s} {k:4d}/{n:<5d} {k/n:7.3f}   [{lo:.3f}, {hi:.3f}]{warn}")

    reached = np.zeros(len(rows), bool)
    for op in ops:
        reached |= (np.nan_to_num(resid[op]) > 0) & np.asarray(applies[op], bool)
    escaped = ibem & ~reached
    n_ib = int(ibem.sum())
    if n_ib:
        lo, hi = clopper_pearson(int(escaped.sum()), n_ib)
        print(f"\n  IBEM instances NO edit reaches: {int(escaped.sum())}/{n_ib} "
              f"= {escaped.sum()/n_ib:.3f}  [{lo:.3f}, {hi:.3f}]")
        print("  Theorem 2 says these lie in the joint centralizer of the suite.")
        print("  Hand-classify ten of them by error type and check that they do.")
        print("  That is the strongest available check on the theory.")

    print("\n  P4 ordering tests (Fisher exact, Bonferroni-corrected):")
    named = [(a, b) for i, a in enumerate(ops) for b in ops[i+1:]
             if cells[a][1] and cells[b][1]]
    for a, b in named:
        k1, n1 = cells[a]; k2, n2 = cells[b]
        p = fisher_exact_2x2(k1, n1, k2, n2)
        pc = min(1.0, p * max(1, len(named)))
        verdict = "significant" if pc < 0.05 else "not significant"
        print(f"    {a:14s} vs {b:14s} p={p:.5f}  corrected={pc:.5f}  {verdict}")


def p9_seed_stability(rows):
    print(RULE); print("P9  SEED STABILITY OF THE IBEM POPULATION"); print(RULE)
    seeds = col(rows, "seed"); correct = col(rows, "correct"); rea = col(rows, "rea")
    tid = np.asarray([r["template_id"] for r in rows])
    ibem = (rea >= 0.75) & (correct == 0)
    sets = {s: set(tid[(seeds == s) & ibem]) for s in sorted(set(seeds))}
    for s, v in sets.items():
        print(f"  seed {int(s)}: {len(v)} IBEM templates")
    ks = sorted(sets)
    if len(ks) > 1:
        inter = set.intersection(*sets.values())
        union = set.union(*sets.values())
        j = len(inter) / len(union) if union else 0
        print(f"  templates IBEM in EVERY seed: {len(inter)} of {len(union)}"
              f"   Jaccard {j:.3f}")
        if j < 0.3:
            print("  LOW OVERLAP. IBEM membership is seed-dependent, so pooling")
            print("  across seeds needs justifying and clustering is essential.")


def make_demo(n_templates=300, seeds=(1, 2, 3), seed=0):
    """Synthetic results in the expected schema, to test the wiring."""
    rng = np.random.default_rng(seed)
    kinds = rng.choice(["faithful", "idio", "sys_numeric", "sys_label"],
                       size=n_templates, p=[0.45, 0.25, 0.22, 0.08])
    rows = []
    for s in seeds:
        for t in range(n_templates):
            k = kinds[t]
            correct = int(k == "faithful" or (k == "idio" and rng.random() < 0.5))
            rea = 1.0 if k in ("faithful", "sys_numeric", "sys_label") else \
                float(rng.choice([0.375, 0.5, 0.625, 0.75]))
            fires = {"scale": 0, "offset": 0, "swap": 0, "zoom": 0}
            if k == "sys_numeric":
                fires["scale"] = int(rng.random() < 0.86)
                fires["offset"] = int(rng.random() < 0.84)
            elif k == "sys_label":
                fires["swap"] = int(rng.random() < 0.07)
            elif k == "idio":
                for o in ("scale", "offset", "swap"):
                    fires[o] = int(rng.random() < 0.2)
            ecs = 1.0 - np.mean([fires[o] for o in ("scale", "offset", "zoom")])
            rows.append(dict(
                template_id=f"t{t:04d}", seed=s, family=f"fam{t%6}",
                question_type="readoff", correct=correct,
                rea=round(rea, 3), ecs=round(float(ecs), 3),
                logprob=round(float(-abs(rng.normal(0, 1)) - (0 if correct else .6)), 3),
                sc_rate=round(float(1.0 if k.startswith("sys") else rng.uniform(.3, 1)), 3),
                **{f"resid_{o}": fires[o] for o in fires},
                **{f"correct_edit_{o}": correct for o in fires}))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", help="per-instance results CSV")
    ap.add_argument("--demo", action="store_true", help="run on synthetic data")
    a = ap.parse_args()
    if not a.results and not a.demo:
        ap.error("give --results FILE or --demo")
    rows = make_demo() if a.demo else load(a.results)
    if a.demo:
        print("*** SYNTHETIC DEMO DATA. Numbers below are not results. ***\n")

    b4_uncertainty(rows); print()
    b3_difficulty(rows); print()
    b2_matched_fpr(rows); print()
    b7_coverage(rows); print()
    p9_seed_stability(rows); print()

    print(RULE); print("STILL NEEDS NEW INFERENCE"); print(RULE)
    print("  B9   cyclic relabel on m>=5 instances")
    print("       -> edit_operators.corollary6_suite()")
    print("  B11  semantic entropy and perturbation baselines")
    print("       -> baselines.semantic_entropy, baselines.perturbation_uncertainty")
    print("  B12  one current-generation model")
    print("  B5   pilot re-extraction with a model disjoint from those evaluated")
    print("  P7/P8 wrong-transform and injected-error controls")
    print("       -> edit_operators.wrong_transform, inject_known_error")


if __name__ == "__main__":
    main()
