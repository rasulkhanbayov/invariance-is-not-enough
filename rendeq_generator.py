#!/usr/bin/env python3
"""
rendeq_generator.py
====================
REND-EQUIV data + chart generator for "Invariance Is Not Enough" (3-ACL / EACL).

Rewritten from scratch to satisfy the exact contract expected by
`rendeq_edits.py` (Phase 1 edit-suite builder) and `rendequiv_infer.py`
(Phase 2 inference harness), whose original sibling module
(`/home/ubuntu/render-equivalence/rendeq_generator.py`) no longer exists.

Design priorities, in order:
  1. CORRECTNESS of the deterministic ground-truth answer programs a*(D, q).
     A chart may be visually plain; its answer must never be wrong.
  2. A stable, exact Data/Question/Answer/Instance schema matching every
     usage site in rendeq_edits.py and rendequiv_infer.py (see docstrings
     inline for the specific call site each shape choice was reverse-engineered
     from).
  3. Deterministic rendering: render_instance(inst, ...) run twice on the same
     Instance must produce byte-stable-enough PNGs (same pixel content); we
     achieve this by never touching global RNG state during rendering and by
     using Agg with a fixed dpi/figsize per style dict.

Chart families (paper's Table/appendix, N=300 = 50/family x 6 families):
    bar, grouped_bar, stacked_bar, line, pie, log_axis

("scatter" is referenced defensively in rendeq_edits.py's branches but is
never a member of PLOT_FAMILIES/FAMILY_QUESTIONS here, so those branches are
inert dead code paths, as instructed.)

AI-assisted draft. Human author must verify every answer program (QUESTION_PROGRAMS)
against a hand-computed case before trusting the dataset -- see the verification
steps run at the bottom of rendeq_edits.py's smoke test.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import os
import random
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ======================================================================
# Core dataclasses
# ======================================================================

@dataclass
class Data:
    """Plotted data for one instance.

    Shape conventions (load-bearing -- read before touching):
      - family in {"bar", "pie", "log_axis"}: `values` is 1D, shape (n,),
        one value per label. `x` is unused (None).
      - family in {"grouped_bar", "stacked_bar"}: `values` is 2D, shape
        (n_groups, n_sub) -- n_groups rows (one per group label in `labels`),
        n_sub columns (one per sub-series within a group). This is the shape
        `edit_offset`'s `n_sub = vals_arr.shape[1]` and `_flat_series_values`'s
        "sum n_sub subseries per group" logic depend on.
      - family == "line": `values` is 2D, shape (n_series, n_points) -- one
        row per named series (`labels`, length n_series), n_points along `x`.
      - family == "scatter" (never generated here, kept only so defensive
        code elsewhere that special-cases it stays inert): `values` would be
        a 2-row array, row 0 = x, row 1 = y.
    """
    family: str
    labels: List[str]
    values: np.ndarray
    x: Optional[np.ndarray] = None
    meta: dict = field(default_factory=dict)


@dataclass
class Question:
    qtype: str            # "value_read" | "comparison" | "extremum" | "arithmetic" | "trend_sign"
    answer_type: str       # "numeric" | "categorical"
    text: str
    params: dict = field(default_factory=dict)


@dataclass
class Answer:
    value: Any             # float (numeric) or str (categorical)
    reads: List[float] = field(default_factory=list)
    # `reads`: the list of group-answers (per-group/per-series values) that
    # were summed/averaged/compared to produce `value`. Populated for
    # arithmetic questions so that len(a.reads) == number of terms summed
    # (rendeq_edits.py's edit_offset uses len(a.reads) as n_groups for the
    # "sum" case). For non-arithmetic qtypes this is populated with the
    # single relevant read (or all reads) for debuggability but is not
    # otherwise consumed downstream.


@dataclass
class Instance:
    """NOT frozen -- rendeq_edits.py mutates `instance_id` in place
    (`edit_inst.instance_id = base_name`), so this must be a regular mutable
    dataclass."""
    data: Data
    question: Question
    answer: Answer
    styles: List[dict] = field(default_factory=list)
    images: List[str] = field(default_factory=list)
    instance_id: str = ""


@dataclass
class Difficulty:
    n_series: int
    # n_points defaults to 6 -- rendeq_edits.py's smoke test constructs
    # Difficulty(n_series=4, precision=1) without n_points at two call sites
    # (the per-operator phi_g example and the --render demo), so this field
    # must not be strictly positional/required.
    n_points: int = 6
    precision: int = 1
    near_tie_gap: Optional[float] = None
    overlap: float = 0.0


# ======================================================================
# Families / question types
# ======================================================================

PLOT_FAMILIES: List[str] = ["bar", "grouped_bar", "stacked_bar", "line", "pie", "log_axis"]

FAMILY_QUESTIONS: Dict[str, List[str]] = {
    "bar":          ["value_read", "extremum", "comparison", "arithmetic"],
    "grouped_bar":  ["value_read", "extremum", "comparison", "arithmetic"],
    "stacked_bar":  ["value_read", "extremum", "comparison", "arithmetic"],
    "line":         ["value_read", "comparison", "trend_sign"],
    "pie":          ["value_read", "extremum", "comparison"],
    "log_axis":     ["value_read", "extremum", "comparison", "arithmetic", "trend_sign"],
}

_CATEGORY_NAMES = [
    "Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot", "Golf",
    "Hotel", "India", "Juliet", "Kilo", "Lima", "Mike", "November",
]

_SERIES_NAMES = ["North", "South", "East", "West", "Central"]


# ======================================================================
# STYLE_SPACE -- cosmetic dimensions for K re-renderings
# ======================================================================
# Keys/types chosen to match rendeq_edits.py's `_base_style` fallback dict
# exactly: library, palette, theme, gridlines, aspect_ratio, marker,
# font_scale, tick_density, legend_loc, dpi, bar_orient, stack_order,
# pie_start_angle, pie_explode, line_style, axis_zero.

STYLE_SPACE: Dict[str, List[Any]] = {
    "library": ["matplotlib"],
    "palette": ["default", "muted", "colorblind", "dark", "pastel"],
    "theme": ["white", "whitegrid", "dark_background"],
    "gridlines": ["none", "y", "both"],
    "aspect_ratio": [(6, 4), (7, 5), (5, 4), (8, 5)],
    "marker": ["o", "s", "^", "D", "none"],
    "font_scale": [0.9, 1.0, 1.1, 1.2],
    "tick_density": ["sparse", "normal", "dense"],
    "legend_loc": ["best", "upper right", "upper left", "lower right"],
    "dpi": [90, 110, 130],
    "bar_orient": ["vertical", "horizontal"],
    "stack_order": ["original", "reversed"],
    "pie_start_angle": [0, 45, 90, 180],
    "pie_explode": [-1, 0, 1],
    "line_style": ["solid", "dashed", "dashdot"],
    "axis_zero": [True, False],
}

_PALETTES: Dict[str, List[str]] = {
    "default": ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B2", "#937860"],
    "muted": ["#4878CF", "#D65F5F", "#6ACC65", "#B47CC7", "#C4AD66", "#77BEDB"],
    "colorblind": ["#0173B2", "#DE8F05", "#029E73", "#D55E00", "#CC78BC", "#CA9161"],
    "dark": ["#001C7F", "#B1400D", "#12711C", "#8C0800", "#591E71", "#592F0D"],
    "pastel": ["#A1C9F4", "#FFB482", "#8DE5A1", "#FF9F9B", "#D0BBFF", "#DEBB9B"],
}


def sample_distinct_styles(rng: np.random.Generator, K: int) -> List[dict]:
    """Return K style dicts sampled from STYLE_SPACE, pairwise distinct by at
    least one cosmetic dimension. Style 0 acts as theta_0 (the base style)."""
    styles: List[dict] = []
    seen_sigs = set()
    attempts = 0
    max_attempts = max(200, K * 40)
    while len(styles) < K and attempts < max_attempts:
        attempts += 1
        style = {k: _rng_choice(rng, v) for k, v in STYLE_SPACE.items()}
        # normalize tuple (json-friendly on serialization, still hashable)
        sig = tuple(sorted((k, str(v)) for k, v in style.items()))
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)
        styles.append(style)
    # If STYLE_SPACE combinatorics run out (shouldn't for reasonable K), pad
    # with slight font_scale jitter to guarantee K distinct dicts.
    while len(styles) < K:
        style = {k: _rng_choice(rng, v) for k, v in STYLE_SPACE.items()}
        style["font_scale"] = round(float(style["font_scale"]) + 0.01 * len(styles), 3)
        styles.append(style)
    return styles


def _rng_choice(rng: np.random.Generator, options: List[Any]) -> Any:
    idx = int(rng.integers(0, len(options)))
    return options[idx]


# ======================================================================
# Data samplers  (SAMPLERS: family -> callable(rng, difficulty) -> Data)
# ======================================================================

def _make_labels(rng: np.random.Generator, n: int, pool: List[str]) -> List[str]:
    pool = list(pool)
    rng.shuffle(pool)
    if n <= len(pool):
        return pool[:n]
    # extend deterministically if n exceeds pool size
    out = list(pool)
    i = 0
    while len(out) < n:
        out.append(f"{pool[i % len(pool)]}{i // len(pool) + 2}")
        i += 1
    return out[:n]


def _sample_values(rng: np.random.Generator, n: int, difficulty: Difficulty,
                    low: float = 10.0, high: float = 100.0) -> np.ndarray:
    """Sample n distinct positive values, honoring near_tie_gap (forces the
    top two values close together) and precision (rounding)."""
    vals = rng.uniform(low, high, size=n)
    vals = np.round(vals, difficulty.precision)

    # Enforce pairwise distinctness (categorical answer programs need a
    # unique argmax/runner-up unless a near-tie is explicitly requested).
    _dedupe_inplace(rng, vals, difficulty.precision, low, high)

    if difficulty.near_tie_gap is not None and n >= 2:
        order = np.argsort(vals)[::-1]
        top, second = order[0], order[1]
        gap = float(difficulty.near_tie_gap)
        target_second = vals[top] - gap
        if target_second <= 0:
            target_second = max(low, vals[top] - gap)
        vals[second] = round(target_second, difficulty.precision)

    return vals


def _dedupe_inplace(rng: np.random.Generator, vals: np.ndarray, precision: int,
                     low: float, high: float, min_gap: float = 0.6) -> None:
    """Nudge values apart so no two are within min_gap*10^-precision of each
    other, avoiding accidental ties that would make extremum/comparison
    answers ill-defined."""
    thresh = max(min_gap, 10 ** (-precision))
    for _ in range(50):
        order = np.argsort(vals)
        collided = False
        for a, b in zip(order[:-1], order[1:]):
            if abs(vals[a] - vals[b]) < thresh:
                vals[b] = np.round(min(high, vals[b] + thresh * 2), precision)
                collided = True
        if not collided:
            break


def sample_bar(rng: np.random.Generator, difficulty: Difficulty) -> Data:
    n = max(3, difficulty.n_series)
    labels = _make_labels(rng, n, _CATEGORY_NAMES)
    vals = _sample_values(rng, n, difficulty)
    return Data(family="bar", labels=labels, values=vals, x=None, meta={})


def sample_pie(rng: np.random.Generator, difficulty: Difficulty) -> Data:
    n = max(3, min(difficulty.n_series, 7))
    labels = _make_labels(rng, n, _CATEGORY_NAMES)
    vals = _sample_values(rng, n, difficulty, low=5.0, high=40.0)
    return Data(family="pie", labels=labels, values=vals, x=None, meta={})


def sample_log_axis(rng: np.random.Generator, difficulty: Difficulty) -> Data:
    n = max(3, difficulty.n_series)
    labels = _make_labels(rng, n, _CATEGORY_NAMES)
    # log-spread values across orders of magnitude
    exps = rng.uniform(1.0, 4.0, size=n)
    vals = np.round(10 ** exps, max(difficulty.precision, 0))
    _dedupe_inplace(rng, vals, 0, 10.0, 1e5, min_gap=5.0)
    if difficulty.near_tie_gap is not None and n >= 2:
        order = np.argsort(vals)[::-1]
        top, second = order[0], order[1]
        vals[second] = max(10.0, vals[top] - float(difficulty.near_tie_gap) * 10)
    return Data(family="log_axis", labels=labels, values=vals, x=None, meta={})


def sample_grouped_bar(rng: np.random.Generator, difficulty: Difficulty) -> Data:
    n_groups = max(3, difficulty.n_series)
    n_sub = 2 if difficulty.n_points < 6 else 3
    labels = _make_labels(rng, n_groups, _CATEGORY_NAMES)
    vals = rng.uniform(10.0, 80.0, size=(n_groups, n_sub))
    vals = np.round(vals, difficulty.precision)
    # dedupe on group TOTALS (what value_read/extremum operate on)
    totals = vals.sum(axis=1)
    _dedupe_inplace(rng, totals, difficulty.precision, 10.0, 240.0)
    scale = totals / np.maximum(vals.sum(axis=1), 1e-9)
    vals = np.round(vals * scale[:, None], difficulty.precision)
    if difficulty.near_tie_gap is not None and n_groups >= 2:
        row_totals = vals.sum(axis=1)
        order = np.argsort(row_totals)[::-1]
        top, second = order[0], order[1]
        target = row_totals[top] - float(difficulty.near_tie_gap)
        delta = row_totals[second] - target
        vals[second, 0] = round(vals[second, 0] - delta, difficulty.precision)
    return Data(family="grouped_bar", labels=labels, values=vals, x=None, meta={})


def sample_stacked_bar(rng: np.random.Generator, difficulty: Difficulty) -> Data:
    d = sample_grouped_bar(rng, difficulty)
    d.family = "stacked_bar"
    return d


def sample_line(rng: np.random.Generator, difficulty: Difficulty) -> Data:
    n_series = max(2, min(difficulty.n_series, len(_SERIES_NAMES)))
    n_points = max(4, difficulty.n_points)
    labels = _make_labels(rng, n_series, _SERIES_NAMES)
    x = np.arange(n_points, dtype=float)

    values = np.zeros((n_series, n_points))
    for i in range(n_series):
        # each series is monotone-ish with noise: intercept + slope*x + noise
        intercept = rng.uniform(20, 60)
        slope = rng.choice([-1, 1]) * rng.uniform(1.5, 6.0)
        noise = rng.normal(0, 1.5 + difficulty.overlap * 3, size=n_points)
        values[i] = intercept + slope * x + noise
    values = np.round(values, difficulty.precision)
    values = np.clip(values, 1.0, None)

    # Ensure endpoint-based trend_sign is well-defined (first != last per series)
    for i in range(n_series):
        if abs(values[i, -1] - values[i, 0]) < 1.0:
            values[i, -1] = values[i, 0] + (5.0 if values[i, -1] >= values[i, 0] else -5.0)
            values[i, -1] = max(1.0, values[i, -1])

    return Data(family="line", labels=labels, values=values, x=x, meta={})


SAMPLERS: Dict[str, Callable[[np.random.Generator, Difficulty], Data]] = {
    "bar": sample_bar,
    "grouped_bar": sample_grouped_bar,
    "stacked_bar": sample_stacked_bar,
    "line": sample_line,
    "pie": sample_pie,
    "log_axis": sample_log_axis,
}


# ======================================================================
# _flat_series_values -- family-agnostic (label, value) flattening
# ======================================================================

def _flat_series_values(data: Data) -> Tuple[List[str], np.ndarray]:
    """Flatten a Data object to parallel (labels, values) 1D arrays.

    - bar/pie/log_axis: values already 1D, one per label -- returned as-is.
    - grouped_bar/stacked_bar: values is (n_groups, n_sub) -- sum across the
      n_sub subseries axis so each GROUP label gets one total value. This is
      load-bearing: rendeq_edits.py's edit_offset computes
      `n_sub = vals_arr.shape[1]` and relies on this exact "sum of subseries"
      semantics for its additive phi_g derivation.
    - line: values is (n_series, n_points) -- for value_read/comparison/
      extremum-style flattening we return one value per SERIES label, using
      each series' LAST point (the most recently reported reading), which is
      also what our line value_read/comparison question programs read off.
    """
    labels = list(data.labels)
    vals = np.asarray(data.values, dtype=float)

    if data.family in ("bar", "pie", "log_axis"):
        return labels, vals.reshape(-1)

    if data.family in ("grouped_bar", "stacked_bar"):
        if vals.ndim == 1:
            return labels, vals.reshape(-1)
        return labels, vals.sum(axis=1)

    if data.family == "line":
        if vals.ndim == 1:
            return labels, vals.reshape(-1)
        return labels, vals[:, -1]

    if data.family == "scatter":
        # inert family; defensive shape only (row0=x, row1=y) -- never hit.
        gv = np.asarray(data.values, dtype=float)
        return labels, gv[1] if gv.ndim == 2 else gv.reshape(-1)

    return labels, vals.reshape(-1)


# ======================================================================
# Question text templates
# ======================================================================

def _fmt_num(v: float) -> str:
    if float(v).is_integer():
        return str(int(v))
    return f"{v:g}"


def _value_read_text(family: str, target: str) -> str:
    if family == "pie":
        return f"What percentage/value does the slice labeled \"{target}\" represent?"
    if family == "line":
        return f"What is the most recent (rightmost) value of the series \"{target}\"?"
    if family in ("grouped_bar", "stacked_bar"):
        return f"What is the total value for the group \"{target}\" (summed across its sub-series)?"
    return f"What is the value of \"{target}\"?"


def _extremum_text(family: str, which: str) -> str:
    word = "highest" if which == "max" else "lowest"
    noun = "slice" if family == "pie" else ("series" if family == "line" else "category")
    return f"Which {noun} has the {word} value?"


def _comparison_text(family: str, a: str, b: str) -> str:
    return f"Which is larger: \"{a}\" or \"{b}\"?"


def _arithmetic_text(family: str, op: str, targets: List[str]) -> str:
    tstr = ", ".join(f'"{t}"' for t in targets)
    if op == "mean":
        return f"What is the mean (average) value across {tstr}?"
    if op == "sum":
        return f"What is the sum of the values across {tstr}?"
    if op == "difference":
        return f"What is the difference (first minus second) between {targets[0]!r} and {targets[1]!r}?"
    return f"Compute {op} over {tstr}."


def _trend_sign_text(family: str, target: str) -> str:
    return f"Is the series \"{target}\" increasing or decreasing from left to right?"


# ======================================================================
# QUESTION_PROGRAMS -- deterministic answer computation a*(D, q)
# ======================================================================
# Each program: callable(data: Data, question: Question) -> Answer
# Programs read ONLY question.params (never external RNG), so they are
# reusable verbatim by _answer_from_params for post-edit recomputation.

def _prog_value_read(data: Data, question: Question) -> Answer:
    labels, vals = _flat_series_values(data)
    target = question.params.get("target")
    if target not in labels:
        raise ValueError(f"value_read target {target!r} not in labels {labels}")
    idx = labels.index(target)
    v = float(vals[idx])
    return Answer(value=round(v, 4), reads=[v])


def _prog_extremum(data: Data, question: Question) -> Answer:
    labels, vals = _flat_series_values(data)
    which = question.params.get("which", "max")
    idx = int(np.argmax(vals)) if which == "max" else int(np.argmin(vals))
    return Answer(value=labels[idx], reads=[float(vals[idx])])


def _prog_comparison(data: Data, question: Question) -> Answer:
    labels, vals = _flat_series_values(data)
    a_lab = question.params.get("a", labels[0])
    b_lab = question.params.get("b", labels[1] if len(labels) > 1 else labels[0])
    if a_lab not in labels or b_lab not in labels:
        raise ValueError(f"comparison labels {a_lab!r}/{b_lab!r} not in {labels}")
    va = float(vals[labels.index(a_lab)])
    vb = float(vals[labels.index(b_lab)])
    winner = a_lab if va >= vb else b_lab
    return Answer(value=winner, reads=[va, vb])


def _prog_arithmetic(data: Data, question: Question) -> Answer:
    labels, vals = _flat_series_values(data)
    op = question.params.get("op", "mean")
    targets = question.params.get("targets")
    if not targets:
        targets = list(labels)
    reads = []
    for t in targets:
        if t not in labels:
            raise ValueError(f"arithmetic target {t!r} not in labels {labels}")
        reads.append(float(vals[labels.index(t)]))

    if op == "mean":
        value = float(np.mean(reads))
    elif op == "sum":
        value = float(np.sum(reads))
    elif op == "difference":
        if len(reads) < 2:
            raise ValueError("difference requires >= 2 targets")
        value = float(reads[0] - reads[1])
    else:
        raise ValueError(f"unknown arithmetic op {op!r}")

    return Answer(value=round(value, 4), reads=reads)


def _prog_trend_sign(data: Data, question: Question) -> Answer:
    target = question.params.get("target")
    labels = list(data.labels)
    vals = np.asarray(data.values, dtype=float)
    if data.family == "line":
        if target not in labels:
            raise ValueError(f"trend_sign target {target!r} not in labels {labels}")
        row = vals[labels.index(target)]
    elif data.family == "log_axis":
        # log_axis has no "series over x" structure in our sampler; trend_sign
        # here reads the sign of (last - first) across the sorted label axis
        # as plotted (left-to-right in `labels` order). Included because the
        # paper's FAMILY_QUESTIONS assigns trend_sign to log_axis too.
        row = vals
    else:
        raise ValueError(f"trend_sign not supported for family {data.family!r}")
    sign = "increasing" if float(row[-1]) >= float(row[0]) else "decreasing"
    return Answer(value=sign, reads=[float(row[0]), float(row[-1])])


QUESTION_PROGRAMS: Dict[str, Callable[[Data, Question], Answer]] = {
    "value_read": _prog_value_read,
    "extremum": _prog_extremum,
    "comparison": _prog_comparison,
    "arithmetic": _prog_arithmetic,
    "trend_sign": _prog_trend_sign,
}


def _answer_from_params(data: Data, question: Question) -> Answer:
    """Recompute the answer directly from (Data, Question), reusing
    QUESTION_PROGRAMS verbatim. Used by rendeq_edits.py's _verify_edit to
    sanity-check swap_labels edits by direct recomputation."""
    prog = QUESTION_PROGRAMS.get(question.qtype)
    if prog is None:
        raise ValueError(f"no QUESTION_PROGRAM for qtype {question.qtype!r}")
    return prog(data, question)


# ======================================================================
# Question construction (params + text) per (family, qtype)
# ======================================================================

def _build_question(rng: np.random.Generator, data: Data, qtype: str) -> Question:
    labels, vals = _flat_series_values(data)
    fam = data.family

    if qtype == "value_read":
        target = str(_rng_choice(rng, labels))
        return Question(qtype="value_read", answer_type="numeric",
                        text=_value_read_text(fam, target), params={"target": target})

    if qtype == "extremum":
        which = "max"  # only "max" per spec
        return Question(qtype="extremum", answer_type="categorical",
                        text=_extremum_text(fam, which), params={"which": which})

    if qtype == "comparison":
        if len(labels) < 2:
            raise ValueError("comparison requires >= 2 labels")
        idx = rng.choice(len(labels), size=2, replace=False)
        a_lab, b_lab = str(labels[idx[0]]), str(labels[idx[1]])
        return Question(qtype="comparison", answer_type="categorical",
                        text=_comparison_text(fam, a_lab, b_lab),
                        params={"a": a_lab, "b": b_lab})

    if qtype == "arithmetic":
        op = str(_rng_choice(rng, ["mean", "sum", "difference"]))
        if op == "difference":
            if len(labels) < 2:
                raise ValueError("difference requires >= 2 labels")
            idx = rng.choice(len(labels), size=2, replace=False)
            targets = [str(labels[idx[0]]), str(labels[idx[1]])]
        else:
            n_terms = min(len(labels), max(2, int(rng.integers(2, min(4, len(labels)) + 1))))
            idx = rng.choice(len(labels), size=n_terms, replace=False)
            targets = [str(labels[i]) for i in idx]
        return Question(qtype="arithmetic", answer_type="numeric",
                        text=_arithmetic_text(fam, op, targets),
                        params={"op": op, "targets": targets})

    if qtype == "trend_sign":
        if fam == "line":
            target = str(_rng_choice(rng, labels))
        else:
            target = None
        return Question(qtype="trend_sign", answer_type="categorical",
                        text=_trend_sign_text(fam, target if target else fam),
                        params={"target": target} if target else {})

    raise ValueError(f"unknown qtype {qtype!r}")


# ======================================================================
# make_instance
# ======================================================================

def make_instance(rng: np.random.Generator, family: str, difficulty: Difficulty,
                  K: int = 8, qtype: Optional[str] = None) -> Instance:
    """Build ONE Instance: sample data, pick/compute a question+answer,
    sample K distinct cosmetic styles. Not yet rendered (images == []).

    Raises ValueError for unsupported (family, qtype) combinations, or if the
    sampled data cannot support the requested question (e.g. arithmetic
    'difference' with < 2 labels) -- callers (applicability_table,
    _smoke_test, build_rend_equiv_dataset) wrap this in try/except.
    """
    if family not in PLOT_FAMILIES:
        raise ValueError(f"unknown family {family!r}")

    sampler = SAMPLERS[family]
    data = sampler(rng, difficulty)

    if qtype is None:
        qtype = str(_rng_choice(rng, FAMILY_QUESTIONS[family]))
    elif qtype not in FAMILY_QUESTIONS[family]:
        raise ValueError(f"qtype {qtype!r} not applicable to family {family!r}")

    question = _build_question(rng, data, qtype)
    prog = QUESTION_PROGRAMS[qtype]
    answer = prog(data, question)

    styles = sample_distinct_styles(rng, K)

    instance_id = f"{family}_{qtype}_{int(rng.integers(0, 2**31 - 1))}"

    return Instance(data=data, question=question, answer=answer,
                    styles=styles, images=[], instance_id=instance_id)


# ======================================================================
# self_check_instance
# ======================================================================

def self_check_instance(inst: Instance) -> List[str]:
    """Sanity-check a freshly made instance. Empty list = OK. Used as a
    filter in build_rend_equiv_dataset (bad instances are skipped, not
    written)."""
    problems: List[str] = []
    d, q, a = inst.data, inst.question, inst.answer

    vals = np.asarray(d.values, dtype=float)
    if not np.all(np.isfinite(vals)):
        problems.append("NaN/inf in data.values")

    labels, flat_vals = _flat_series_values(d)
    if len(set(labels)) != len(labels):
        problems.append("duplicate labels in flattened data")
    if len(np.unique(np.round(flat_vals, 6))) < 2 and len(flat_vals) >= 2:
        problems.append("fewer than 2 distinct values -- degenerate for extremum/comparison")

    # answer well-definedness
    if q.answer_type == "numeric":
        try:
            fv = float(a.value)
            if not math.isfinite(fv):
                problems.append("answer.value is not finite")
        except (TypeError, ValueError):
            problems.append("numeric answer_type but a.value not a float")
    else:
        if not isinstance(a.value, str) or not a.value:
            problems.append("categorical answer_type but a.value not a nonempty str")
        elif q.qtype == "trend_sign":
            if a.value not in ("increasing", "decreasing"):
                problems.append(f"trend_sign answer {a.value!r} not increasing/decreasing")
        elif a.value not in labels:
            problems.append(f"categorical answer {a.value!r} does not reference a real label")

    # question params reference real labels where applicable
    if q.qtype == "value_read":
        if q.params.get("target") not in labels:
            problems.append("value_read target not in labels")
    elif q.qtype == "comparison":
        if q.params.get("a") not in labels or q.params.get("b") not in labels:
            problems.append("comparison a/b not in labels")
    elif q.qtype == "arithmetic":
        for t in q.params.get("targets", []):
            if t not in labels:
                problems.append(f"arithmetic target {t!r} not in labels")

    # near-ties: unless explicitly requested via difficulty, extremum/comparison
    # winners should not be within precision-noise of the runner-up
    if q.qtype == "extremum" and len(flat_vals) >= 2:
        order = np.argsort(flat_vals)[::-1]
        gap = float(flat_vals[order[0]] - flat_vals[order[1]])
        if gap <= 0:
            problems.append("extremum: argmax tied with runner-up")
    elif q.qtype == "comparison":
        # The specific compared pair (q.params["a"], q.params["b"]) must not be
        # tied: _prog_comparison breaks ties by always picking "a" (`va >= vb`),
        # which is a name-anchored tie-break, not a genuine "larger" answer.
        # An exact tie on the compared pair makes the comparison answer
        # undefined and, worse, makes it invariant under swap_labels (the
        # base answer and a recomputed post-swap answer both resolve back to
        # whichever label happens to be named "a"), silently breaking the
        # swap_labels phi_g contract. Reject at the source instead of papering
        # over it in the verifier.
        a_lab, b_lab = q.params.get("a"), q.params.get("b")
        if a_lab in labels and b_lab in labels:
            va = float(flat_vals[labels.index(a_lab)])
            vb = float(flat_vals[labels.index(b_lab)])
            if va == vb:
                problems.append("comparison: compared pair (a, b) is exactly tied")

    # precision must not lose information the question needs (numeric answers
    # already rounded consistently to declared precision by the samplers;
    # here we only check the stored answer is not silently -0.0 or absurd)
    if q.answer_type == "numeric":
        try:
            if abs(float(a.value)) > 1e12:
                problems.append("numeric answer implausibly large")
        except (TypeError, ValueError):
            pass

    return problems


# ======================================================================
# _answers_equal -- must match rendequiv_score.py's local answers_equal
# ======================================================================

UNPARSEABLE = "__UNPARSEABLE__"
NUMERIC_TOL = 0.05  # relative tolerance -- kept identical to rendequiv_score.py


def _answers_equal(a: Any, b: Any, answer_type: str) -> bool:
    """Same comparison semantics as rendequiv_score.py's local answers_equal:
    numeric -> relative tolerance NUMERIC_TOL; categorical -> case-insensitive
    strip compare. Kept in lockstep with that file's constant on purpose."""
    if a == UNPARSEABLE or b == UNPARSEABLE:
        return False
    if answer_type == "numeric":
        try:
            fa = float(str(a).replace(",", ""))
            fb = float(str(b).replace(",", ""))
            if abs(fb) < 1e-9:
                return abs(fa - fb) < 1e-9
            return abs(fa - fb) / abs(fb) <= NUMERIC_TOL
        except ValueError:
            return False
    else:
        return str(a).strip().lower() == str(b).strip().lower()


# ======================================================================
# Rendering
# ======================================================================

def _apply_zoom(ax, data: Data, orient: str = "vertical") -> None:
    """Widen axis limits per data.meta['zoom_factor'] without touching data.
    This is the identity/invariance-control edit -- purely cosmetic.
    Scale-aware: on a log-scaled axis, widening must happen multiplicatively
    in log space around the geometric center, or the new limits can go
    non-positive (which matplotlib then silently clamps/ignores)."""
    zoom = data.meta.get("zoom_factor")
    if not zoom or zoom == 1.0:
        return
    axis_is_x = (orient == "horizontal")
    scale = ax.get_xscale() if axis_is_x else ax.get_yscale()
    lo, hi = (ax.get_xlim() if axis_is_x else ax.get_ylim())

    if scale == "log" and lo > 0 and hi > 0:
        log_lo, log_hi = math.log10(lo), math.log10(hi)
        span = log_hi - log_lo
        center = (log_hi + log_lo) / 2.0
        new_span = span * float(zoom)
        new_lo = 10 ** (center - new_span / 2.0)
        new_hi = 10 ** (center + new_span / 2.0)
    else:
        span = hi - lo
        center = (hi + lo) / 2.0
        new_span = span * float(zoom)
        new_lo = center - new_span / 2.0
        new_hi = center + new_span / 2.0

    if axis_is_x:
        ax.set_xlim(new_lo, new_hi)
    else:
        ax.set_ylim(new_lo, new_hi)


def _apply_common_style(fig, ax, style: dict) -> None:
    theme = style.get("theme", "white")
    if theme == "dark_background":
        fig.patch.set_facecolor("#1e1e1e")
        ax.set_facecolor("#1e1e1e")
        ax.tick_params(colors="white")
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
        ax.title.set_color("white")
        for spine in ax.spines.values():
            spine.set_color("white")

    gridlines = style.get("gridlines", "none")
    if gridlines == "y":
        ax.grid(axis="y", alpha=0.4)
    elif gridlines == "both":
        ax.grid(axis="both", alpha=0.4)
    else:
        ax.grid(False)

    font_scale = float(style.get("font_scale", 1.0))
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontsize(9 * font_scale)

    # locator_params(nbins=...) only works with MaxNLocator (plain numeric,
    # linear axes). LogLocator (log_axis family) and StrCategoryLocator
    # (categorical x-axis on bar/grouped_bar/stacked_bar, or categorical
    # y-axis on horizontal bars) both reject `nbins`, so only touch an axis
    # that is linear-scaled AND already using a MaxNLocator.
    from matplotlib.ticker import MaxNLocator

    def _maybe_set_nbins(axis_obj, nbins):
        if isinstance(axis_obj.get_major_locator(), MaxNLocator):
            axis_obj.set_major_locator(MaxNLocator(nbins=nbins))

    tick_density = style.get("tick_density", "normal")
    if tick_density in ("sparse", "dense"):
        nbins = 3 if tick_density == "sparse" else 10
        if ax.get_yscale() == "linear":
            _maybe_set_nbins(ax.yaxis, nbins)
        if ax.get_xscale() == "linear":
            _maybe_set_nbins(ax.xaxis, nbins)


def _palette(style: dict, n: int) -> List[str]:
    colors = _PALETTES.get(style.get("palette", "default"), _PALETTES["default"])
    if n <= len(colors):
        return colors[:n]
    out = list(colors)
    while len(out) < n:
        out.append(colors[len(out) % len(colors)])
    return out


def _render_one(data: Data, style: dict, out_path: str) -> None:
    figsize = style.get("aspect_ratio", (6, 4))
    dpi = int(style.get("dpi", 110))
    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    fam = data.family
    orient = style.get("bar_orient", "vertical") if fam in ("bar", "grouped_bar", "stacked_bar") else "vertical"

    if fam in ("bar", "log_axis"):
        colors = _palette(style, len(data.labels))
        if orient == "horizontal":
            ax.barh(data.labels, data.values, color=colors)
        else:
            ax.bar(data.labels, data.values, color=colors)
        if fam == "log_axis":
            if orient == "horizontal":
                ax.set_xscale("log")
            else:
                ax.set_yscale("log")
        _apply_zoom(ax, data, orient="horizontal" if orient == "horizontal" else "vertical")

    elif fam == "pie":
        colors = _palette(style, len(data.labels))
        start_angle = style.get("pie_start_angle", 0)
        explode_mode = style.get("pie_explode", -1)
        n = len(data.labels)
        if explode_mode == -1:
            explode = None
        elif explode_mode == 0:
            explode = [0.0] * n
        else:
            vals = np.asarray(data.values, dtype=float)
            explode = [0.08 if i == int(np.argmax(vals)) else 0.0 for i in range(n)]
        ax.pie(data.values, labels=data.labels, colors=colors,
              startangle=start_angle, explode=explode, autopct="%1.0f%%")
        ax.axis("equal")

    elif fam in ("grouped_bar", "stacked_bar"):
        vals = np.asarray(data.values, dtype=float)
        n_groups, n_sub = vals.shape
        colors = _palette(style, n_sub)
        sub_labels = [f"S{i+1}" for i in range(n_sub)]
        if style.get("stack_order") == "reversed":
            order = list(range(n_sub))[::-1]
        else:
            order = list(range(n_sub))
        idx = np.arange(n_groups)

        if fam == "grouped_bar":
            width = 0.8 / n_sub
            for pos, si in enumerate(order):
                offs = (pos - (n_sub - 1) / 2.0) * width
                if orient == "horizontal":
                    ax.barh(idx + offs, vals[:, si], height=width, color=colors[si], label=sub_labels[si])
                else:
                    ax.bar(idx + offs, vals[:, si], width=width, color=colors[si], label=sub_labels[si])
        else:  # stacked_bar
            bottoms = np.zeros(n_groups)
            for si in order:
                if orient == "horizontal":
                    ax.barh(idx, vals[:, si], left=bottoms, color=colors[si], label=sub_labels[si])
                else:
                    ax.bar(idx, vals[:, si], bottom=bottoms, color=colors[si], label=sub_labels[si])
                bottoms = bottoms + vals[:, si]

        if orient == "horizontal":
            ax.set_yticks(idx)
            ax.set_yticklabels(data.labels)
        else:
            ax.set_xticks(idx)
            ax.set_xticklabels(data.labels)
        ax.legend(loc=style.get("legend_loc", "best"))
        _apply_zoom(ax, data, orient="horizontal" if orient == "horizontal" else "vertical")

    elif fam == "line":
        vals = np.asarray(data.values, dtype=float)
        x = data.x if data.x is not None else np.arange(vals.shape[1])
        colors = _palette(style, vals.shape[0])
        marker = style.get("marker", "o")
        marker = None if marker == "none" else marker
        line_style = style.get("line_style", "solid")
        for i, lab in enumerate(data.labels):
            ax.plot(x, vals[i], label=lab, color=colors[i], marker=marker, linestyle=line_style)
        ax.legend(loc=style.get("legend_loc", "best"))
        _apply_zoom(ax, data, orient="vertical")

    else:
        raise ValueError(f"cannot render unknown/unsupported family {fam!r}")

    if fam != "pie":
        if style.get("axis_zero") and fam not in ("log_axis",):
            if orient == "horizontal":
                lo, hi = ax.get_xlim()
                ax.set_xlim(min(0, lo), hi)
            else:
                lo, hi = ax.get_ylim()
                ax.set_ylim(min(0, lo), hi)

    _apply_common_style(fig, ax, style)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def render_instance(inst: Instance, out_dir: str, prefix: str = "") -> List[str]:
    """Render len(inst.styles) images for the instance to out_dir, one per
    style, deterministically named `{prefix}{instance_id}__s{index}.png`.
    Populates inst.images with the written (relative-to-out_dir) filenames
    and returns the list of full paths written."""
    os.makedirs(out_dir, exist_ok=True)
    paths: List[str] = []
    inst.images = []
    for i, style in enumerate(inst.styles):
        fname = f"{prefix}{inst.instance_id}__s{i}.png"
        fpath = os.path.join(out_dir, fname)
        _render_one(inst.data, style, fpath)
        paths.append(fpath)
        inst.images.append(fname)
    return paths


# ======================================================================
# Manifest serialization
# ======================================================================

def _instance_record(inst: Instance) -> Dict[str, Any]:
    """Serialize an Instance to the ground-truth manifest schema expected by
    rendequiv_score.py's load_manifest_gt and rendequiv_infer.py:
      top-level: instance_id, family, question{qtype,answer_type,text,params},
      answer{value,answer_type}, renderings[{index,image,style}].
    Does NOT include "edits" -- that's added by rendeq_edits.py afterward.
    """
    d, q, a = inst.data, inst.question, inst.answer
    renderings = []
    for i, style in enumerate(inst.styles):
        img = inst.images[i] if i < len(inst.images) else None
        renderings.append({"index": i, "image": img, "style": dict(style)})

    return {
        "instance_id": inst.instance_id,
        "family": d.family,
        "question": {
            "qtype": q.qtype,
            "answer_type": q.answer_type,
            "text": q.text,
            "params": dict(q.params),
        },
        "answer": {
            "value": a.value,
            "answer_type": q.answer_type,
        },
        "renderings": renderings,
    }


# ======================================================================
# Module smoke test (independent of rendeq_edits.py)
# ======================================================================

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n_ok = 0
    n_fail = 0
    for fam in PLOT_FAMILIES:
        for qt in FAMILY_QUESTIONS[fam]:
            for _ in range(10):
                diff = Difficulty(n_series=int(rng.integers(3, 6)),
                                  n_points=int(rng.integers(5, 9)),
                                  precision=int(rng.integers(0, 2)))
                try:
                    inst = make_instance(rng, fam, diff, K=2, qtype=qt)
                    probs = self_check_instance(inst)
                    if probs:
                        n_fail += 1
                        print(f"SELF-CHECK FAIL {fam}/{qt}: {probs}")
                    else:
                        n_ok += 1
                except Exception as ex:
                    n_fail += 1
                    print(f"ERROR {fam}/{qt}: {ex}")
    print(f"\nrendeq_generator.py standalone check: {n_ok} ok, {n_fail} fail")
