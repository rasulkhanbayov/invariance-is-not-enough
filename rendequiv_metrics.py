#!/usr/bin/env python3
"""
rendequiv_metrics.py
====================
Reference implementation for "Invariance Is Not Enough" (Render-Equivariance).

Core quantities:
  - ECS (Equivariance-Consistency Score): a LABEL-FREE detector. For each edit g
    with known answer-transform phi_g, it checks whether the model's edited answer
    matches phi_g(base answer). It references the model's OWN base answer, not the
    ground truth, so it needs no labels.
  - A small library of answer-transforms phi_g by algebraic type (additive,
    multiplicative, ordinal, permutation).
  - Evaluation utilities (need ground truth, offline only): AUROC, risk-coverage,
    ECE, bootstrap CIs, McNemar.

The __main__ smoke test is a SYNTHETIC code sanity check, NOT a paper result. It
demonstrates the paper's central points:
  (1) A systematic, style-invariant error makes invariance/REA confident (=1) but
      wrong; ECS with a NON-commuting edit catches it.
  (2) Proposition 1 (commutation): an ADDITIVE error commutes with an OFFSET edit
      (NOT caught) but not with a SCALE edit (caught) -> edit diversity matters.

AI-assisted draft. Verify the math and statistics independently before use.
"""

from __future__ import annotations
import numpy as np


# ----------------------------------------------------------------------
# Answer-transforms phi_g (what the CORRECT answer does under edit g)
# ----------------------------------------------------------------------
def phi_scale(c):
    """Multiplicative: read-off value scales by c."""
    return lambda a: c * a

def phi_offset(d):
    """Additive: e.g., a mean shifts by d."""
    return lambda a: a + d

# (ordinal / permutation transforms act on label-valued answers; for the numeric
#  smoke test we use the additive/multiplicative pair that exhibits commutation.)


# ----------------------------------------------------------------------
# ECS: label-free equivariance-consistency detector
# ----------------------------------------------------------------------
def ecs_numeric(base_answer, edited_answers, phis, tau=0.05, eps=1e-9):
    """base_answer: model's answer on the base figure (its OWN answer, not GT).
    edited_answers: list of model answers on each edited figure.
    phis: list of answer-transforms phi_g (callables), aligned with edited_answers.
    Returns ECS in [0,1]: fraction of edits whose observed delta matches phi_g(base)
    within relative tolerance tau. Lower ECS => more likely unreliable."""
    assert len(edited_answers) == len(phis)
    oks = []
    for y_g, phi in zip(edited_answers, phis):
        expected = phi(base_answer)
        rel = abs(y_g - expected) / (abs(expected) + eps)
        oks.append(rel <= tau)
    return float(np.mean(oks)) if oks else 1.0


# ----------------------------------------------------------------------
# Offline evaluation utilities (need ground truth)
# ----------------------------------------------------------------------
def auroc(scores, correct):
    scores = np.asarray(scores, float); correct = np.asarray(correct, int)
    pos, neg = scores[correct == 1], scores[correct == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    order = np.argsort(scores); ranks = np.empty(len(scores)); ranks[order] = np.arange(1, len(scores)+1)
    sums = np.zeros(len(counts)); np.add.at(sums, inv, ranks); ranks = (sums/counts)[inv]
    return float((ranks[correct == 1].sum() - len(pos)*(len(pos)+1)/2) / (len(pos)*len(neg)))

def risk_coverage(scores, correct):
    scores = np.asarray(scores, float); err = 1 - np.asarray(correct, int)
    order = np.argsort(-scores); e = err[order]; n = len(scores)
    k = np.arange(1, n+1); coverage = k/n; risk = np.cumsum(e)/k
    rc_auc = float(np.sum((risk[1:]+risk[:-1])/2 * np.diff(coverage)))
    return coverage, risk, rc_auc

def ece(conf, correct, n_bins=10):
    conf = np.asarray(conf, float); correct = np.asarray(correct, int)
    bins = np.linspace(0, 1, n_bins+1); e = 0.0; n = len(conf)
    for i in range(n_bins):
        m = ((conf > bins[i]) & (conf <= bins[i+1])) if i > 0 else ((conf >= bins[i]) & (conf <= bins[i+1]))
        if m.sum(): e += m.sum()/n * abs(correct[m].mean() - conf[m].mean())
    return float(e)

def bootstrap_ci(values, stat=np.mean, n_boot=2000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed); v = np.asarray(values, float); n = len(v)
    boot = np.array([stat(v[rng.integers(0, n, n)]) for _ in range(n_boot)])
    lo, hi = np.percentile(boot, [100*alpha/2, 100*(1-alpha/2)])
    return float(stat(v)), float(lo), float(hi)

def mcnemar(correct_a, correct_b):
    a = np.asarray(correct_a, int); b = np.asarray(correct_b, int)
    b01 = int(np.sum((a == 0) & (b == 1))); b10 = int(np.sum((a == 1) & (b == 0)))
    denom = b01 + b10; chi2 = ((abs(b01-b10)-1)**2)/denom if denom else 0.0
    return b01, b10, float(chi2)


# ----------------------------------------------------------------------
# Synthetic smoke test (code sanity check, NOT a paper result)
# ----------------------------------------------------------------------
def _simulate(n=1500, seed=1, tau=0.05):
    """Three populations of a continuous read-off task with true answer a*:
      - 'faithful'  : model reads a* (correct).
      - 'idiosync'  : model reads a* + independent noise per read (sometimes wrong).
      - 'systematic': model reads a* + b for a FIXED b (style-invariant, wrong);
                       invariance/REA is fooled (always confident).
    Edits: SCALE x c (multiplicative) and OFFSET + d (additive).
    """
    rng = np.random.default_rng(seed)
    c, d, b = 2.0, 5.0, 8.0
    rows = []
    kinds = rng.choice(["faithful", "idiosync", "systematic"], size=n, p=[0.34, 0.33, 0.33])
    for kind in kinds:
        a = rng.uniform(5, 50)
        def read(true_val):
            if kind == "faithful":
                return true_val
            if kind == "systematic":
                return true_val + b           # same additive bias everywhere
            return true_val + rng.normal(0, 4) # idiosyncratic per-read noise
        base = read(a)
        y_scale = read(c * a)                  # model reads the scaled figure
        y_offset = read(a + d)                 # model reads the offset figure
        # invariance / REA: re-render same data K times (style-invariant model =>
        # systematic & faithful agree perfectly; idiosyncratic disagrees).
        reads = [read(a) for _ in range(8)]
        med = np.median(reads)
        rea = float(np.mean([abs(r - med)/(abs(med)+1e-9) <= tau for r in reads]))
        correct = int(abs(base - a)/(abs(a)+1e-9) <= tau)
        rows.append(dict(kind=kind, a=a, base=base, y_scale=y_scale,
                         y_offset=y_offset, rea=rea, correct=correct,
                         c=c, d=d))
    return rows


def _smoke_test():
    print("="*66)
    print("SMOKE TEST (synthetic; code sanity check, NOT a paper result)")
    print("="*66)
    rows = _simulate()
    tau = 0.05
    # ECS with a DIVERSE suite (scale + offset), and with each edit alone.
    for r in rows:
        phis_div = [phi_scale(r["c"]), phi_offset(r["d"])]
        r["ecs_div"]   = ecs_numeric(r["base"], [r["y_scale"], r["y_offset"]], phis_div, tau)
        r["ecs_scale"] = ecs_numeric(r["base"], [r["y_scale"]], [phi_scale(r["c"])], tau)
        r["ecs_off"]   = ecs_numeric(r["base"], [r["y_offset"]], [phi_offset(r["d"])], tau)

    import numpy as _np
    def sub(kind): return [r for r in rows if r["kind"] == kind]

    # (1) Systematic population: REA confident, accuracy ~0, ECS should catch it.
    sysp = sub("systematic")
    rea_sys = _np.mean([r["rea"] for r in sysp])
    acc_sys = _np.mean([r["correct"] for r in sysp])
    flag_div   = _np.mean([r["ecs_div"]   < 1.0 for r in sysp])   # flagged = not fully consistent
    flag_scale = _np.mean([r["ecs_scale"] < 1.0 for r in sysp])
    flag_off   = _np.mean([r["ecs_off"]   < 1.0 for r in sysp])
    print("[Systematic style-invariant error population]")
    print(f"  invariance/REA (confidence) : {rea_sys:.3f}  (HIGH -> fooled)")
    print(f"  accuracy                     : {acc_sys:.3f}  (LOW)")
    print(f"  ECS-detect (scale edit)      : {flag_scale:.3f}  -> EXPECT high: "
          f"{'OK' if flag_scale > 0.8 else 'CHECK'}")
    print(f"  ECS-detect (offset edit)     : {flag_off:.3f}  -> EXPECT ~0 "
          f"(additive error COMMUTES w/ offset, Prop.1): "
          f"{'OK' if flag_off < 0.2 else 'CHECK'}")
    print(f"  ECS-detect (diverse suite)   : {flag_div:.3f}  -> EXPECT high: "
          f"{'OK' if flag_div > 0.8 else 'CHECK'}")
    print("  -> REA is blind here; a non-commuting edit (scale) catches it.")

    # (2) Across all populations: does ECS predict correctness? Does combining help?
    rea = _np.array([r["rea"] for r in rows])
    ecs = _np.array([r["ecs_div"] for r in rows])
    comb = _np.minimum(rea, ecs)
    correct = _np.array([r["correct"] for r in rows])
    a_rea, a_ecs, a_comb = auroc(rea, correct), auroc(ecs, correct), auroc(comb, correct)
    print("[All populations: correctness prediction (AUROC)]")
    print(f"  invariance/REA only : {a_rea:.3f}")
    print(f"  ECS only            : {a_ecs:.3f}  -> EXPECT > 0.5: {'OK' if a_ecs > 0.5 else 'CHECK'}")
    print(f"  REA AND ECS (min)   : {a_comb:.3f}  -> EXPECT >= REA-only: "
          f"{'OK' if a_comb + 1e-9 >= a_rea else 'CHECK'}")
    cov, risk, rc = risk_coverage(comb, correct)
    print(f"  risk-coverage AUC (combined): {rc:.3f} (lower better)")
    m, lo, hi = bootstrap_ci(correct, n_boot=800)
    print(f"  overall accuracy 95% CI     : {m:.3f} [{lo:.3f}, {hi:.3f}]")
    print("="*66)
    print("If the EXPECT lines read OK, the implementation matches the paper's")
    print("claims on synthetic data (incl. the Prop.1 commutation effect).")
    print("Real numbers come from the runbook experiments.")
    print("="*66)


if __name__ == "__main__":
    _smoke_test()
