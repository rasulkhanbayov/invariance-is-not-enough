# Invariance Is Not Enough — paper bundle (ICLR-targeted follow-up)

This is the **next paper** after Render-Equivalence, written for ICLR. It attacks the
one thing the prior paper explicitly could not solve, and stays within your same
constraints: **label-free / no annotation**, **mid compute** (mostly inference plus an
optional small fine-tune), a **clean single contribution**, and an **ML-venue** shape
(reliability / selective prediction / metamorphic testing). Every empirical number is
a **placeholder** until you run the experiments in `rendequiv_runbook.txt`.

---

## The one-paragraph pitch

Invariance-based reliability (the prior Render-Equivalence work, and metamorphic
robustness frameworks like MetaRA) checks that a model's answer does **not** change
when a figure is cosmetically restyled. That has a structural blind spot: a model that
misreads a figure **systematically** (the same way regardless of style) agrees with
itself across re-renderings, so invariance rates the wrong answer as confident. The
missing half is **equivariance**: edit the figure's underlying **data** in a controlled
way (scale a series, swap two bars, offset values) and the correct answer must change
by a **known** amount. A faithful reader is equivariant; a systematic misreader, in
general, is not. The **Equivariance-Consistency Score (ECS)** checks whether the
model's answer-*delta* under a known edit matches the program-computed delta, using the
model's own base answer as reference — so it is **label-free and training-free** — and
flags exactly the confident-but-wrong answers invariance misses.

## The key idea you can defend in one line

**Proposition 1 (commutation):** an equivariance test detects a systematic error iff
that error does **not commute** with the edit's answer-transform. Invariance is the
identity transform, which every style-invariant error commutes with — hence its blind
spot. Edits of different algebraic type (additive, multiplicative, ordinal,
permutation) catch different error classes, so a **diverse edit suite** is essential.
The code's smoke test demonstrates this directly: an additive read-bias is caught by a
multiplicative (scale) edit but **not** by an additive (offset) edit.

## Why this is open — and the delta vs the closest work

The *construct* of controlled data edits with known answers is **already taken**, so
we do not claim it:
- **ChartCF (2026)** uses code-controlled edits as **training supervision** to instill
  counterfactual sensitivity.
- **MME-CC (2025)** uses deterministic data edits as a **static accuracy** task.
- **MetaRA (2026)** does metamorphic VQA robustness, but with **invariance** relations.

Our novelty is narrower and honest: equivariance-consistency as a **label-free,
training-free detector** of the **systematic style-invariant errors invariance misses**,
plus the **commutation analysis** and a **matched invariance/equivariance benchmark**
(REND-EQUIV) that measures the **invariance-blind error mass** — the error fraction
invariance rates confident but equivariance catches. Nobody reports that quantity.

## External dependency: render-equivalence (required to build the dataset)

`rendeq_edits.py` imports `rendeq_generator.py` (plot families, question programs,
samplers, base rendering) from the prior paper's repo — it is **not vendored into this
repo**. To build or regenerate REND-EQUIV you need it checked out alongside this repo:

- Repo: https://github.com/rasulkhanbayov/render-equivalence
- **Pinned commit: `126f03a`** ("experiment done") — the last commit that changed
  `rendeq_generator.py` before the numbers in this paper's draft were produced. Later
  commits (e.g. `f23abac`, "add claude.md") only touch docs and are safe, but pin to
  `126f03a` if you want to reproduce the reported numbers exactly.
- Default resolution: a sibling directory `../render-equivalence` relative to this repo
  (i.e. clone both repos into the same parent directory). Override with the
  `REND_EQUIV_REPO` env var if you check it out elsewhere.

```bash
git clone https://github.com/rasulkhanbayov/render-equivalence.git
cd render-equivalence && git checkout 126f03a
```

If this dependency is missing or at the wrong path, `rendeq_edits.py` raises an
`ImportError` with instructions — it does not silently fall back or build a different
dataset.

## Relationship to your prior paper (important)

The invariance baseline (REA) is your **own** Render-Equivalence work. In the draft it
is cited **anonymously** (`Anonymous, 2026`) for double-blind. Before submission:
- If the prior paper is published by the deadline, cite it normally.
- If it is concurrent/under review, keep it anonymized and follow the venue's
  **dual-submission and anonymity policy**. Do not write "our prior work."
- Make sure the two papers are clearly distinct (this one is detection of systematic
  errors via equivariance; that one is invariance reliability + accuracy). They are.

## Files

| File | What it is |
|---|---|
| `main.tex` | Full paper draft (ACL template, `[review]`). Compiles to 7 pages. |
| `rendeq2.bib` | Bibliography. Placeholder authors in `{{double braces}}` need real names. |
| `acl.sty`, `acl_natbib.bst` | ACL style files. |
| `main.pdf` | Pre-built PDF. |
| `main.bbl` | Precompiled bibliography (one-pass fallback). |
| `rendequiv_metrics.py` | numpy-only: ECS, answer-transforms, AUROC, risk-coverage, ECE, bootstrap, McNemar; run `python3 rendequiv_metrics.py` for the smoke test. |
| `rendequiv_runbook.txt` | Experiment protocol. **Read its top box first.** |
| `README.md` | This file. |

## Compile

```bash
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

## Switching to the ICLR template

The draft uses the ACL template because the ICLR 2027 style file is not out yet and ACL
compiles cleanly today; the body is venue-agnostic. When the ICLR 2027 CFP posts:
download `iclr2027_conference.sty`/`.bst`, replace `\usepackage[review]{acl}` with the
ICLR preamble, move the (anonymous) author block to ICLR format, and recompile. Target
deadline ~late September 2026 (VERIFY when posted).

## Run the code

```bash
python3 rendequiv_metrics.py
```

Expect a **systematic-error** block where invariance/REA confidence is 1.0 but accuracy
is 0.0, ECS-via-scale detection is high, ECS-via-offset is ~0 (the commutation effect),
and an **all-populations** block where ECS AUROC > 0.5 and combined >= invariance-only.
This is a synthetic code check, **not** a paper result.

---

## VERIFICATION CHECKLIST (before submission)

**Claims & experiments**
- [ ] Run **E1 first**: ECS detection on the high-invariance-confidence-but-wrong set.
      If it does not beat invariance there, re-scope per the runbook.
- [ ] Replace every placeholder/`--` with measured values + CIs; >= 3 seeds.
- [ ] Match baseline inference budgets; control edit difficulty (and ablate the control).
- [ ] No ground-truth leakage into ECS.

**Theory**
- [ ] Complete and independently verify Proposition 1, including the ordinal/permutation
      and stochastic-error cases in the appendix. Keep the "false negatives by
      construction" honesty (commuting errors are undetectable).

**Citations & related work**
- [ ] Fill every `{{...}}` placeholder author in `rendeq2.bib` from arXiv. (Verified
      already: Khan & Fu 2024, Srinivasan et al. 2024, Snell et al. 2024, Jiang & Luo
      2025 / Chart-CoCa, Shin et al. 2025 / Losing the Plot, Zhao et al. 2026, Cho et
      al. 2025.)
- [ ] Verify **every row of Table 1**, especially the ChartCF/MME-CC/MetaRA rows and
      the "catches systematic style-invariant error" column.
- [ ] Fresh arXiv scoop check: "equivariance metamorphic VLM chart", "counterfactual
      consistency reliability chart VLM", "change-relation metamorphic exact oracle",
      "systematic hallucination detection chart". Re-check ChartCF (2605.10855), MME-CC
      (2511.03146), MetaRA (2605.19307).

**Prior-work / integrity**
- [ ] Handle the anonymized prior-work citation per the venue's dual-submission policy.
- [ ] State ECS detects but does not repair; report the |G|x inference cost.
- [ ] You are the sole author and responsible for all content; AI assisted drafting.
