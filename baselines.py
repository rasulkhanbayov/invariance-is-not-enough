#!/usr/bin/env python3
"""
baselines.py
============
The label-free reliability baselines the experiments audit found missing.
Blocking item B11.

The paper currently compares against token logprob, self-consistency and
REA. Those are the elementary ones. A 2026 selective-prediction table is
expected to carry semantic uncertainty and at least one current
VLM-specific method, and their absence reads as an incomplete literature
search rather than a scope decision.

WHAT IS HERE

  semantic_entropy()        Kuhn, Gal and Farquhar (ICLR 2023). The
                            canonical black-box detector. Cluster sampled
                            answers by semantic equivalence, take the
                            entropy of the cluster distribution.
                            CHEAP FOR YOU: you already sample K=8 at T=0.7
                            for self-consistency, so the samples exist and
                            this is a re-analysis, not a re-run.

  perturbation_uncertainty() VL-Uncertainty style (arXiv:2411.11919).
                            Entropy over answers to SEMANTICS-PRESERVING
                            perturbations of the prompt and image.
                            *** This is the important one. It is an
                            INVARIANCE relation, so Theorem 2 covers it and
                            Corollary 3 predicts it flags NONE of IBEM,
                            exactly as REA does. Your paper asserts the
                            blind spot covers the whole invariance family
                            and measures it only for re-rendering. Running
                            this converts the claim into a measurement. ***

  p_true()                  Verbalized or elicited P(True). One extra pass.

  supervised_probe_ceiling() A labelled upper bound, NOT a competitor.
                            Report it to show what the label-free
                            constraint costs and to pre-empt "why not just
                            train a probe".

All scorers return HIGHER = MORE CONFIDENT, matching REA and ECS, so they
drop straight into the AUROC and risk-coverage utilities in
rendequiv_metrics.py without sign juggling.

numpy-only. AI-assisted draft; confirm each method against its source
before reporting it as that method.
"""

from __future__ import annotations
import math
import numpy as np


# ----------------------------------------------------------------------
# Semantic clustering, shared by the entropy-based scorers
# ----------------------------------------------------------------------
def cluster_numeric(answers, rel_tol=0.02):
    """Group numeric answers that agree to within a relative tolerance.

    For figure reading the semantic-equivalence relation is numeric
    agreement, which sidesteps the NLI entailment step the original
    formulation uses for free-form text. State this substitution in the
    paper; it is a simplification, not the published method.
    """
    clusters = []
    for a in answers:
        for c in clusters:
            ref = c[0]
            if abs(a - ref) <= rel_tol * (abs(ref) + 1e-9):
                c.append(a)
                break
        else:
            clusters.append([a])
    return clusters


def cluster_categorical(answers):
    """Exact-match grouping for label-valued answers."""
    out = {}
    for a in answers:
        out.setdefault(a, []).append(a)
    return list(out.values())


def _entropy(counts):
    n = sum(counts)
    if n == 0:
        return 0.0
    return -sum((k / n) * math.log(k / n) for k in counts if k > 0)


# ----------------------------------------------------------------------
# B11a. Semantic entropy
# ----------------------------------------------------------------------
def semantic_entropy(answers, numeric=True, rel_tol=0.02, normalize=True):
    """Entropy of the semantic-cluster distribution over sampled answers.

    answers   the K sampled answers for ONE instance
    returns   a CONFIDENCE score, higher = more confident, so it is the
              negated (optionally normalized) entropy

    Uses exactly the samples you already drew for self-consistency.
    """
    if len(answers) == 0:
        return 0.0
    clusters = (cluster_numeric(answers, rel_tol) if numeric
                else cluster_categorical(answers))
    H = _entropy([len(c) for c in clusters])
    if normalize:
        Hmax = math.log(len(answers)) if len(answers) > 1 else 1.0
        H = H / Hmax if Hmax > 0 else 0.0
    return -H


# ----------------------------------------------------------------------
# B11b. Perturbation-based uncertainty, the invariance-family SOTA
# ----------------------------------------------------------------------
def perturbation_uncertainty(perturbed_answers, numeric=True, rel_tol=0.02):
    """Entropy over answers to semantics-preserving perturbations.

    perturbed_answers   answers to P perturbed versions of the SAME instance,
                        where each perturbation preserves the correct answer
                        (blurred image, reworded question, restyled render)

    This is an INVARIANCE relation. Theorem 2 gives its centralizer as all
    of E, so Corollary 3 predicts it flags none of the invariance-blind
    error mass. Report its IBEM detection next to REA's 0.000. If it is
    also near zero, the generalization in your abstract stops being an
    extrapolation. If it is materially above zero, Corollary 3 is in
    trouble and you need to know before a reviewer tells you.
    """
    return semantic_entropy(perturbed_answers, numeric, rel_tol)


def make_semantics_preserving_perturbations(data, n=4, blur_levels=(0, 1, 2, 3)):
    """Descriptor of P perturbations that must not change the correct answer.

    Returns descriptors rather than rendered images, since rendering is
    generator-specific. Feed these to your renderer, collect the answers,
    and pass them to perturbation_uncertainty().

    IMPORTANT: every perturbation here must be answer-PRESERVING. If one
    changes the correct answer you have built an equivariance relation by
    accident and the comparison is void.
    """
    return [{"blur": b, "restyle_seed": i, "rephrase_temp": 0.7,
             "answer_preserving": True}
            for i, b in enumerate(blur_levels[:n])]


# ----------------------------------------------------------------------
# B11c. P(True)
# ----------------------------------------------------------------------
def p_true(logprob_true, logprob_false=None):
    """Confidence from an elicited true/false judgement on the model's answer.

    Pass the log-probability assigned to 'True'. If the 'False'
    log-probability is available the two are normalized, which is the
    better-behaved variant.
    """
    if logprob_false is None:
        return float(math.exp(logprob_true))
    a, b = math.exp(logprob_true), math.exp(logprob_false)
    return float(a / (a + b + 1e-12))


# ----------------------------------------------------------------------
# B11d. Supervised ceiling
# ----------------------------------------------------------------------
def supervised_probe_ceiling(features, correct, n_splits=5, seed=0):
    """Cross-validated logistic probe on hidden states or engineered features.

    NOT a competitor. It uses labels, so it is outside the paper's problem
    class. Report it as a labelled UPPER BOUND: it quantifies what the
    label-free constraint costs and answers "why not just train a probe"
    before a reviewer asks.

    Plain gradient descent so the file stays numpy-only.
    """
    X = np.asarray(features, float)
    y = np.asarray(correct, int)
    if X.ndim == 1:
        X = X[:, None]
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    X = np.hstack([X, np.ones((len(X), 1))])
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, n_splits)
    scores = np.zeros(len(y))
    for k in range(n_splits):
        te = folds[k]
        tr = np.concatenate([folds[j] for j in range(n_splits) if j != k])
        w = np.zeros(X.shape[1])
        for _ in range(400):
            p = 1 / (1 + np.exp(-X[tr] @ w))
            w -= 0.1 * (X[tr].T @ (p - y[tr]) / len(tr) + 1e-3 * w)
        scores[te] = 1 / (1 + np.exp(-X[te] @ w))
    return scores


# ----------------------------------------------------------------------
# Budget accounting, so the comparison is honest in both directions
# ----------------------------------------------------------------------
def inference_budget(K_rerenders=8, K_samples=8, G_edits=3, P_perturb=4):
    """Forward passes per instance for every signal in the table.

    The paper never reports this, and it cuts both ways. ECS is the
    cheapest non-trivial signal by roughly 2.25x, which is an argument
    currently left on the table. But at MATCHED budget ECS could run
    |G|=8 edits, and that number is also missing. Report both.
    """
    return {
        "token logprob": 1,
        "P(True)": 2,
        "ECS (|G|=%d)" % G_edits: G_edits + 1,
        "semantic entropy": K_samples + 1,
        "self-consistency": K_samples + 1,
        "REA (K=%d)" % K_rerenders: K_rerenders + 1,
        "perturbation uncertainty": P_perturb + 1,
        "REA and ECS": K_rerenders + G_edits + 1,
        "ECS at REA's budget": K_rerenders + 1,
    }


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print("=" * 70)
    print("BASELINE SANITY CHECKS (synthetic)")
    print("=" * 70)

    confident = [10.0, 10.05, 9.98, 10.02, 10.0, 9.99, 10.01, 10.0]
    scattered = [10.0, 3.2, 18.7, 9.9, 25.1, 1.4, 14.0, 7.7]
    print(f"  semantic entropy, tight answers   : {semantic_entropy(confident):+.3f}")
    print(f"  semantic entropy, scattered       : {semantic_entropy(scattered):+.3f}")
    print("  -> higher is more confident, so tight must exceed scattered:",
          semantic_entropy(confident) > semantic_entropy(scattered))

    print()
    print("  A SYSTEMATIC error is CONSISTENT, so entropy-based scorers")
    print("  cannot see it. That is the whole point of Theorem 2.")
    systematic_wrong = [18.0, 18.0, 18.0, 18.0, 18.0, 18.0, 18.0, 18.0]
    print(f"  semantic entropy on a consistently WRONG answer: "
          f"{semantic_entropy(systematic_wrong):+.3f}  (maximally confident)")
    print(f"  perturbation uncertainty, same answers        : "
          f"{perturbation_uncertainty(systematic_wrong):+.3f}  (also confident)")
    print("  Corollary 3 predicts both flag 0% of IBEM, exactly as REA does.")
    print("  Measuring that is blocking item B11 and the highest-value run.")

    print()
    print("=" * 70)
    print("INFERENCE BUDGET (forward passes per instance)")
    print("=" * 70)
    for k, v in sorted(inference_budget().items(), key=lambda x: x[1]):
        print(f"  {k:28s} {v:3d}")
    print("\n  ECS is the cheapest non-trivial signal. The paper does not say so.")
    print("  At matched budget ECS could run |G|=8. That is not reported either.")
