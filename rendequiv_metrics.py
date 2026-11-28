#!/usr/bin/env python3
"""
rendequiv_metrics.py
====================
Reference implementation and reconciliation harness for "Invariance Is Not
Enough" (Render-Equivariance).

Two jobs:

  1. Compute the paper's quantities. ECS is a LABEL-FREE detector: for each
     edit g with known answer-transform phi_g it checks whether the model's
     edited answer matches phi_g(base answer). It references the model's OWN
     base answer, never the ground truth.

  2. Audit the numbers before they go in the paper. The functions under
     "RECONCILIATION AUDITS" exist because the previous draft contained three
     errors that no amount of proofreading would have caught:

       - a McNemar result (59 gains, 0 regressions) that is arithmetically
         impossible given the reported 14% false-flag rate, because
         min(REA, ECS) <= REA pointwise and therefore only ever ADDS flags;
       - a headline detection rate compared against a baseline evaluated at a
         completely different operating point (median logprob threshold);
       - a risk-coverage AUC computed with argsort over a signal that takes
         about four distinct values, making the result depend on row order.

     Each has a checker below. Run them on the real outputs before writing a
     number into the .tex.

numpy-only. AI-assisted draft: verify the math and statistics independently.
"""

from __future__ import annotations
import math
import numpy as np


# ======================================================================
# Answer-transforms phi_g (what the CORRECT answer does under edit g)
# ======================================================================
def phi_scale(c):
    """Multiplicative: a read-off value scales by c."""
    return lambda a: c * a


def phi_offset(d):
    """Additive: e.g. a mean shifts by d."""
    return lambda a: a + d


def phi_identity():
    """Identity (zoom / axis-range change). Included as an invariance control.

    Proposition 1(a): every style-invariant error commutes with the identity,
    so this operator can never produce a residual for such an error. Including
    it in the ECS average therefore lowers sensitivity by a known amount.
    """
    return lambda a: a


def phi_permute(mapping):
    """Permutation on label-valued answers, e.g. {'A': 'B', 'B': 'A'}."""
    return lambda a: mapping.get(a, a)


# ======================================================================
# ECS: label-free equivariance-consistency detector
# ======================================================================
def ecs_numeric(base_answer, edited_answers, phis, tau=0.05, eps=1e-9):
    """Fraction of edits whose observed answer matches phi_g(base) within
    relative tolerance tau. Lower ECS means less internally consistent.

    base_answer     model's answer on the base figure (its OWN answer, not GT)
    edited_answers  model answers on each edited figure
    phis            answer-transforms, aligned with edited_answers
    """
    if len(edited_answers) != len(phis):
        raise ValueError("edited_answers and phis must be the same length")
    if not phis:
        return 1.0
    oks = []
    for y_g, phi in zip(edited_answers, phis):
        expected = phi(base_answer)
        oks.append(abs(y_g - expected) / (abs(expected) + eps) <= tau)
    return float(np.mean(oks))


def ecs_categorical(base_answer, edited_answers, phis):
    """ECS for label-valued answers: exact agreement with phi_g(base)."""
    if not phis:
        return 1.0
    return float(np.mean([y == phi(base_answer)
                          for y, phi in zip(edited_answers, phis)]))


# ======================================================================
# Offline evaluation utilities (require ground truth)
# ======================================================================
def auroc(scores, correct):
    """Tie-corrected Mann-Whitney AUROC. Higher score should mean more likely
    correct."""
    scores = np.asarray(scores, float)
    correct = np.asarray(correct, int)
    pos, neg = scores[correct == 1], scores[correct == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    _, inv, counts = np.unique(scores, return_inverse=True, return_counts=True)
    order = np.argsort(scores)
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, ranks)
    ranks = (sums / counts)[inv]
    return float((ranks[correct == 1].sum() - len(pos) * (len(pos) + 1) / 2)
                 / (len(pos) * len(neg)))


def risk_coverage(scores, correct):
    """Tie-aware risk-coverage curve and its AUC (lower is better).

    Signals like ECS take only |G|+1 distinct values. A plain argsort over such
    a signal breaks ties in whatever order the rows happen to sit in, so the
    resulting RC-AUC is not a property of the signal. This version evaluates
    coverage only at distinct score thresholds, which is order-invariant.
    Use `risk_coverage_naive` to measure how much the old version was moving.
    """
    scores = np.asarray(scores, float)
    err = 1 - np.asarray(correct, int)
    n = len(scores)
    thresholds = np.unique(scores)[::-1]
    cov, risk = [], []
    for t in thresholds:
        m = scores >= t
        k = int(m.sum())
        if k == 0:
            continue
        cov.append(k / n)
        risk.append(float(err[m].sum() / k))
    cov = np.asarray(cov)
    risk = np.asarray(risk)
    if len(cov) < 2:
        return cov, risk, float(risk[0]) if len(risk) else 0.0
    rc_auc = float(np.sum((risk[1:] + risk[:-1]) / 2 * np.diff(cov)))
    return cov, risk, rc_auc


def risk_coverage_naive(scores, correct, rng=None):
    """The order-dependent version, retained only to quantify tie sensitivity."""
    scores = np.asarray(scores, float)
    err = 1 - np.asarray(correct, int)
    n = len(scores)
    idx = np.arange(n)
    if rng is not None:
        idx = rng.permutation(n)
    s, e = scores[idx], err[idx]
    order = np.argsort(-s, kind="stable")
    e = e[order]
    k = np.arange(1, n + 1)
    coverage = k / n
    risk = np.cumsum(e) / k
    return float(np.sum((risk[1:] + risk[:-1]) / 2 * np.diff(coverage)))


def ece(conf, correct, n_bins=10):
    """Expected calibration error. Note that a signal with few distinct values
    leaves most bins empty; report the number of occupied bins alongside."""
    conf = np.asarray(conf, float)
    correct = np.asarray(correct, int)
    bins = np.linspace(0, 1, n_bins + 1)
    e, n, occupied = 0.0, len(conf), 0
    for i in range(n_bins):
        m = ((conf > bins[i]) & (conf <= bins[i + 1])) if i > 0 \
            else ((conf >= bins[i]) & (conf <= bins[i + 1]))
        if m.sum():
            occupied += 1
            e += m.sum() / n * abs(correct[m].mean() - conf[m].mean())
    return float(e), occupied


def _chi2_sf_1df(x):
    """Survival function of chi-square with 1 dof, without scipy."""
    return math.erfc(math.sqrt(max(x, 0.0) / 2.0))


def mcnemar(correct_a, correct_b):
    """Continuity-corrected McNemar with a p-value.

    Returns (b01, b10, chi2, p) where b01 counts a-wrong/b-right (gains for b)
    and b10 counts a-right/b-wrong (regressions for b).
    """
    a = np.asarray(correct_a, int)
    b = np.asarray(correct_b, int)
    b01 = int(np.sum((a == 0) & (b == 1)))
    b10 = int(np.sum((a == 1) & (b == 0)))
    denom = b01 + b10
    chi2 = ((abs(b01 - b10) - 1) ** 2) / denom if denom else 0.0
    return b01, b10, float(chi2), float(_chi2_sf_1df(chi2))


# ======================================================================
# Uncertainty, with clustering
# ======================================================================
def bootstrap_ci(values, stat=np.mean, n_boot=2000, alpha=0.05, seed=0,
                 cluster=None):
    """Percentile bootstrap CI.

    `cluster` gives a group id per observation (for this paper: the instance
    template, since the same 300 templates are re-instantiated under each data
    seed). When supplied, the bootstrap resamples whole clusters. Resampling
    rows instead treats correlated observations as independent and produces
    intervals that are too narrow.
    """
    rng = np.random.default_rng(seed)
    v = np.asarray(values, float)
    if cluster is None:
        n = len(v)
        boot = np.array([stat(v[rng.integers(0, n, n)]) for _ in range(n_boot)])
    else:
        cl = np.asarray(cluster)
        groups = [np.flatnonzero(cl == g) for g in np.unique(cl)]
        k = len(groups)
        boot = np.empty(n_boot)
        for i in range(n_boot):
            pick = rng.integers(0, k, k)
            boot[i] = stat(np.concatenate([groups[j] for j in pick]).astype(int)
                           if False else v[np.concatenate([groups[j] for j in pick])])
    lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(stat(v)), float(lo), float(hi)


def paired_bootstrap_auroc_diff(score_a, score_b, correct, n_boot=2000,
                                alpha=0.05, seed=0, cluster=None):
    """CI on AUROC(b) - AUROC(a) with the SAME resample applied to both.

    Any claim of the form "combining raises AUROC from 0.841 to 0.919" needs
    this interval. Two independently bootstrapped intervals do not answer the
    question, because the two signals are computed on the same instances.
    """
    rng = np.random.default_rng(seed)
    a = np.asarray(score_a, float)
    b = np.asarray(score_b, float)
    y = np.asarray(correct, int)
    n = len(y)
    if cluster is None:
        idx_pool = [np.arange(n)]
        draw = lambda: rng.integers(0, n, n)
    else:
        cl = np.asarray(cluster)
        groups = [np.flatnonzero(cl == g) for g in np.unique(cl)]
        k = len(groups)
        draw = lambda: np.concatenate([groups[j] for j in rng.integers(0, k, k)])
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        s = draw()
        diffs[i] = auroc(b[s], y[s]) - auroc(a[s], y[s])
    lo, hi = np.percentile(diffs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(auroc(b, y) - auroc(a, y)), float(lo), float(hi)


# ======================================================================
# RECONCILIATION AUDITS
# ======================================================================
def detection_at_matched_fpr(signals, correct, subpop_mask, target_fpr):
    """Detection rate on a subpopulation, with every signal evaluated at the
    threshold that yields the SAME false-positive rate on correct instances.

    This is the analysis the paper is missing. A raw detection rate is
    meaningless without its operating point: a median-threshold logprob flags
    half of everything, so of course it "detects" more of the error mass.

    signals      dict name -> score array (higher = more confident)
    correct      0/1 correctness
    subpop_mask  boolean mask selecting the subpopulation (e.g. IBEM)
    target_fpr   fraction of CORRECT instances allowed to be flagged
    """
    correct = np.asarray(correct, int)
    subpop_mask = np.asarray(subpop_mask, bool)
    out = {}
    for name, s in signals.items():
        s = np.asarray(s, float)
        ok = s[correct == 1]
        # Scan distinct thresholds rather than taking a quantile. Scores like
        # ECS take only |G|+1 values, and np.quantile on such a score returns a
        # threshold whose realized FPR can be far from the target.
        best = None
        for t in np.unique(s):
            flagged = s <= t
            fpr = float(flagged[ok.size and (correct == 1)].mean()) if ok.size else 0.0
            if fpr <= target_fpr + 1e-12:
                cand = (fpr, t, flagged)
                if best is None or cand[0] > best[0]:
                    best = cand
        if best is None:                     # no threshold achieves the target
            t, flagged, fpr = -np.inf, np.zeros_like(s, bool), 0.0
        else:
            fpr, t, flagged = best
        det = float(flagged[subpop_mask].mean()) if subpop_mask.any() else float("nan")
        out[name] = dict(threshold=float(t), realized_fpr=float(fpr),
                         detection=det)
    return out


def audit_min_combination_mcnemar(rea, ecs, correct, threshold):
    """Check a reported McNemar between REA and min(REA, ECS).

    Because min(REA, ECS) <= REA pointwise, at a fixed threshold the combined
    detector flags a SUPERSET of what REA flags. Therefore:
      - every newly flagged instance that was WRONG is a gain,
      - every newly flagged instance that was CORRECT is a regression.
    A reported result with many gains and zero regressions is only possible if
    ECS never dips below the threshold on a correct instance, i.e. a zero
    false-flag rate. Any paper reporting a nonzero false-flag rate alongside
    zero regressions has an inconsistency.
    """
    rea = np.asarray(rea, float)
    ecs = np.asarray(ecs, float)
    correct = np.asarray(correct, int)
    comb = np.minimum(rea, ecs)
    flag_rea = rea < threshold
    flag_comb = comb < threshold
    if not np.all(flag_comb >= flag_rea):
        raise AssertionError("min-combination flagged fewer than REA: check inputs")
    newly = flag_comb & ~flag_rea
    gains = int(np.sum(newly & (correct == 0)))
    regressions = int(np.sum(newly & (correct == 1)))
    det_correct_rea = (~flag_rea) == (correct == 1)
    det_correct_comb = (~flag_comb) == (correct == 1)
    b01, b10, chi2, p = mcnemar(det_correct_rea, det_correct_comb)
    return dict(newly_flagged=int(newly.sum()), gains=gains,
                regressions=regressions, mcnemar_b01=b01, mcnemar_b10=b10,
                chi2=chi2, p=p,
                consistent_with_zero_regressions=(regressions == 0))


def difficulty_control_check(correct_base, correct_edited, operator=None):
    """Base-render vs edited-render accuracy, overall and per operator.

    If edited figures are harder, some ECS residuals reflect difficulty rather
    than non-commutation, and the headline detection rate is confounded. This
    needs no new inference: the edited-render answers already exist.
    """
    cb = np.asarray(correct_base, int)
    ce = np.asarray(correct_edited, int)
    res = {"overall": dict(base=float(cb.mean()), edited=float(ce.mean()),
                           delta=float(ce.mean() - cb.mean()))}
    if operator is not None:
        op = np.asarray(operator)
        for o in np.unique(op):
            m = op == o
            res[str(o)] = dict(base=float(cb[m].mean()),
                               edited=float(ce[m].mean()),
                               delta=float(ce[m].mean() - cb[m].mean()))
    return res


# ======================================================================
# EXACT STATISTICS FOR SMALL CELLS
# Table 1 reports rates over as few as 6 and 15 instances. Normal-
# approximation intervals are wrong at those counts, and the ordering the
# paper claims needs a test rather than an eyeball. Both live here so every
# number in that table is reproducible from this file.
# ======================================================================
from math import comb as _comb


def clopper_pearson(k, n, alpha=0.05):
    """Exact binomial interval. Correct at k=0 and k=n, where the normal
    approximation degenerates. Table 1's 0/62 and 1/15 rows need this."""
    if n == 0:
        return 0.0, 1.0
    lo, hi = 0.0, 1.0
    if k > 0:
        a, b = 0.0, 1.0
        for _ in range(200):
            m = (a + b) / 2
            tail = sum(_comb(n, i) * m**i * (1 - m)**(n - i) for i in range(k, n + 1))
            a, b = (m, b) if tail < alpha / 2 else (a, m)
        lo = a
    if k < n:
        a, b = 0.0, 1.0
        for _ in range(200):
            m = (a + b) / 2
            tail = sum(_comb(n, i) * m**i * (1 - m)**(n - i) for i in range(0, k + 1))
            a, b = (m, b) if tail > alpha / 2 else (a, m)
        hi = a
    return lo, hi


def fisher_exact_2x2(k1, n1, k2, n2):
    """Two-sided Fisher exact p-value. Use for the per-edit-type ordering,
    where cell counts are far too small for chi-square."""
    a, b, c, d = k1, n1 - k1, k2, n2 - k2
    N = n1 + n2
    obs = _comb(a + b, a) * _comb(c + d, c) / _comb(N, a + c)
    tot = 0.0
    for x in range(0, min(a + b, a + c) + 1):
        y = a + c - x
        if 0 <= y <= c + d:
            p = _comb(a + b, x) * _comb(c + d, y) / _comb(N, a + c)
            if p <= obs + 1e-12:
                tot += p
    return min(tot, 1.0)


def centralizer_size(sigma, m):
    """|C(sigma)| in S_m by enumeration. Checks Proposition 5's closed forms
    2(m-2)! for a transposition and m for an m-cycle, and Corollary 6's
    claim that the cycle only wins for m >= 5. Exhaustive, so keep m <= 8."""
    from itertools import permutations
    comp = lambda f, g: tuple(f[g[i]] for i in range(len(g)))
    return sum(1 for e in permutations(range(m))
               if comp(e, sigma) == comp(sigma, e))


def check_permutation_theory(max_m=7):
    """Verify Proposition 5 and Corollary 6 rather than trusting them."""
    from math import factorial
    out = []
    for m in range(3, max_m + 1):
        transp = tuple([1, 0] + list(range(2, m)))
        cyc = tuple(list(range(1, m)) + [0])
        ct, cc = centralizer_size(transp, m), centralizer_size(cyc, m)
        out.append(dict(m=m, transposition=ct, predicted_t=2 * factorial(m - 2),
                        cycle=cc, predicted_c=m, cycle_better=cc < ct))
    return out


# ======================================================================
# Synthetic smoke test (code sanity check, NOT a paper result)
# ======================================================================
def _simulate(n=1500, seed=1, tau=0.05):
    """Three reader populations on a continuous read-off task:
      faithful    reads a* exactly
      idiosync    reads a* plus independent per-read noise
      systematic  reads a* + b for FIXED b (style-invariant, always wrong)
    Edits: SCALE x c (multiplicative), OFFSET + d (additive), ZOOM (identity).
    """
    rng = np.random.default_rng(seed)
    c, d, b = 2.0, 5.0, 8.0
    rows = []
    # The paper pools N=900 rows over 300 templates x 3 data seeds, so rows
    # sharing a template are not independent. Mirror that here: the reader
    # type is a property of the template, not of the row.
    n_templates = n // 5
    template_kind = rng.choice(["faithful", "idiosync", "systematic"],
                               size=n_templates, p=[0.34, 0.33, 0.33])
    templates = np.arange(n) % n_templates
    kinds = template_kind[templates]
    for i, kind in enumerate(kinds):
        a = rng.uniform(5, 50)

        def read(true_val):
            if kind == "faithful":
                return true_val
            if kind == "systematic":
                return true_val + b
            return true_val + rng.normal(0, 4)

        base = read(a)
        reads = [read(a) for _ in range(8)]
        med = np.median(reads)
        rea = float(np.mean([abs(r - med) / (abs(med) + 1e-9) <= tau for r in reads]))
        rows.append(dict(kind=kind, a=a, base=base,
                         y_scale=read(c * a), y_offset=read(a + d),
                         y_zoom=read(a),
                         rea=rea,
                         correct=int(abs(base - a) / (abs(a) + 1e-9) <= tau),
                         logprob=-abs(base - med) + rng.normal(0, 0.5),
                         c=c, d=d, template=int(templates[i])))
    return rows


def _smoke_test():
    np.seterr(all="ignore")
    line = "=" * 70
    print(line)
    print("SMOKE TEST (synthetic; code sanity check, NOT a paper result)")
    print(line)
    rows = _simulate()
    tau = 0.05
    for r in rows:
        r["ecs_full"] = ecs_numeric(
            r["base"], [r["y_scale"], r["y_offset"], r["y_zoom"]],
            [phi_scale(r["c"]), phi_offset(r["d"]), phi_identity()], tau)
        r["ecs_scale"] = ecs_numeric(r["base"], [r["y_scale"]],
                                     [phi_scale(r["c"])], tau)
        r["ecs_off"] = ecs_numeric(r["base"], [r["y_offset"]],
                                   [phi_offset(r["d"])], tau)
        r["ecs_zoom"] = ecs_numeric(r["base"], [r["y_zoom"]],
                                    [phi_identity()], tau)

    get = lambda k: np.array([r[k] for r in rows])
    correct = get("correct")
    rea, ecs_full, logprob = get("rea"), get("ecs_full"), get("logprob")
    template = get("template")

    # (1) Proposition 1 by edit type on the systematic population.
    sysp = [r for r in rows if r["kind"] == "systematic"]
    print("\n[1] Systematic style-invariant error population "
          f"(n={len(sysp)}), Prop. 1 predictions")
    print(f"  invariance/REA confidence   : {np.mean([r['rea'] for r in sysp]):.3f}  (HIGH, fooled)")
    print(f"  accuracy                    : {np.mean([r['correct'] for r in sysp]):.3f}  (LOW)")
    for key, label, expect_high in [
            ("ecs_scale", "scale edit  (multiplicative)", True),
            ("ecs_off", "offset edit (additive)     ", False),
            ("ecs_zoom", "zoom edit   (identity ctrl)", False)]:
        f = float(np.mean([r[key] < 1.0 for r in sysp]))
        ok = (f > 0.8) if expect_high else (f < 0.2)
        print(f"  detect via {label}: {f:.3f}  "
              f"[expect {'HIGH' if expect_high else '~0'}] {'OK' if ok else 'CHECK'}")
    print("  -> an additive error commutes with an additive edit and with the")
    print("     identity, and fails to commute with a multiplicative edit.")

    # (2) Tie sensitivity of risk-coverage.
    print("\n[2] Risk-coverage tie sensitivity (why the naive version is unsafe)")
    _, _, rc_tie = risk_coverage(ecs_full, correct)
    naive = [risk_coverage_naive(ecs_full, correct, np.random.default_rng(s))
             for s in range(20)]
    print(f"  tie-aware RC-AUC            : {rc_tie:.4f}  (order-invariant)")
    print(f"  naive RC-AUC over 20 shuffles: {min(naive):.4f} to {max(naive):.4f}"
          f"  spread={max(naive)-min(naive):.4f}")
    print("  -> ECS takes few distinct values, so row order moves the naive number.")

    # (3) The McNemar impossibility check.
    print("\n[3] min(REA, ECS) audit: gains and regressions at threshold 0.5")
    aud = audit_min_combination_mcnemar(rea, ecs_full, correct, threshold=0.5)
    print(f"  newly flagged {aud['newly_flagged']}, gains {aud['gains']}, "
          f"regressions {aud['regressions']}")
    print(f"  McNemar chi2={aud['chi2']:.2f}, p={aud['p']:.3g}")
    print(f"  zero-regression result plausible? {aud['consistent_with_zero_regressions']}")
    print("  -> combining can only ADD flags, so a nonzero false-flag rate")
    print("     forces a nonzero regression count.")

    # (4) Matched-FPR comparison.
    print("\n[4] IBEM-style detection at MATCHED false-positive rate")
    ibem = (rea >= 0.75) & (correct == 0)
    print(f"  subpopulation size: {int(ibem.sum())}")
    for fpr in (0.05, 0.14):
        res = detection_at_matched_fpr(
            dict(REA=rea, ECS=ecs_full, logprob=logprob), correct, ibem, fpr)
        cells = "  ".join(f"{k}={v['detection']:.3f}" for k, v in res.items())
        got = np.mean([v["realized_fpr"] for v in res.values()])
        print(f"  target FPR {fpr:.2f} (realized ~{got:.3f}): {cells}")
    print("  -> compare signals here, never at whatever threshold each happens to use.")

    # (5) Clustered vs unclustered intervals.
    print("\n[5] Clustered vs unclustered bootstrap on accuracy")
    m, lo, hi = bootstrap_ci(correct, n_boot=600, seed=0)
    mc, loc, hic = bootstrap_ci(correct, n_boot=600, seed=0, cluster=template)
    print(f"  row-level     : {m:.3f} [{lo:.3f}, {hi:.3f}]  width={hi-lo:.4f}")
    print(f"  cluster-level : {mc:.3f} [{loc:.3f}, {hic:.3f}]  width={hic-loc:.4f}")

    # (6) Paired AUROC difference.
    print("\n[6] Paired bootstrap on the AUROC gain from combining")
    comb = np.minimum(rea, ecs_full)
    dm, dlo, dhi = paired_bootstrap_auroc_diff(rea, comb, correct, n_boot=400)
    print(f"  AUROC(REA)={auroc(rea, correct):.3f}  "
          f"AUROC(min)={auroc(comb, correct):.3f}")
    print(f"  difference {dm:+.3f} [{dlo:+.3f}, {dhi:+.3f}]  "
          f"{'excludes 0' if dlo > 0 else 'INCLUDES 0'}")

    # (7) AUROC cross-check against a brute-force estimate.
    print("\n[7] AUROC implementation cross-check")
    rng = np.random.default_rng(3)
    s = rng.normal(size=400)
    y = (rng.random(400) < 0.4).astype(int)
    pos, neg = s[y == 1], s[y == 0]
    brute = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
    print(f"  vectorized {auroc(s, y):.6f} vs brute force {brute:.6f}  "
          f"{'OK' if abs(auroc(s, y) - brute) < 1e-9 else 'CHECK'}")

    # (8) Exact statistics for the small cells the paper reports.
    print("\n[8] Exact intervals and the ordering test, as used in Table 1")
    for nm, k, n in [("identity",0,62),("permutation",1,15),("ordinal",4,6),
                     ("additive",37,44),("multiplicative",38,44)]:
        lo, hi = clopper_pearson(k, n)
        print(f"  {nm:15s} {k:2d}/{n:<3d} rate {k/n:.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
    print("  ordering tests (Fisher exact, Bonferroni x3):")
    for nm, k1, n1, k2, n2 in [("numeric vs permutation",38,44,1,15),
                               ("ordinal vs permutation",4,6,1,15),
                               ("multiplicative vs additive",38,44,37,44)]:
        p = fisher_exact_2x2(k1, n1, k2, n2)
        print(f"    {nm:28s} p={p:.5f}  corrected={min(1,p*3):.5f}")

    # (9) Proposition 5 and Corollary 6, verified rather than asserted.
    print("\n[9] Permutation theory by exhaustive enumeration")
    for r in check_permutation_theory(7):
        ok = r["transposition"] == r["predicted_t"] and r["cycle"] == r["predicted_c"]
        print(f"  m={r['m']}: |C(swap)|={r['transposition']:3d} (pred {r['predicted_t']:3d})  "
              f"|C(cycle)|={r['cycle']:2d} (pred {r['predicted_c']:2d})  "
              f"{'OK' if ok else 'MISMATCH'}  cycle better: {r['cycle_better']}")

    print("\n" + line)
    print("All numbers above are synthetic. Real numbers come from the runbook")
    print("experiments. Run audits [3] and [4] on the real outputs before")
    print("writing any comparative claim into the paper.")
    print(line)


if __name__ == "__main__":
    _smoke_test()
