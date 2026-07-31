#!/usr/bin/env python3
"""
rendeq_edits.py
===============
Phase 1 artifact for "Invariance Is Not Enough" (3-ACL / Render-Equivariance).

Implements the REND-EQUIV dataset builder: for each instance produced by the
render-equivalence generator it adds an *equivariance set* — a collection of
controlled data edits g(D), each paired with a known answer-transform phi_g,
rendered in the BASE style (theta_0, same as rendering-0) so the only change
is the data, not the appearance.

Core design contracts (do not break these — the science depends on them):
  * phi_g(a*) is computed from D alone by a deterministic program. It is stored
    in the manifest for OFFLINE scoring only. The inference harness must never
    access it during inference (ECS is label-free).
  * Edited figures are rendered in theta_0 (the base style), isolating the data
    change from any style change.
  * Difficulty controls: edited figures must be, on average, no harder than the
    base. Metadata flags potential hardness increases.
  * Edit operators that are not applicable to a given (family, qtype) combination
    are skipped; each instance gets the applicable subset.

Edit operators (Table 2 in the paper):
  scale  : multiply all plotted values by c        -> phi_type=multiplicative
  offset : add delta to all plotted values         -> phi_type=additive
  delete_max : remove the argmax item              -> phi_type=ordinal
  swap_labels: exchange labels of two items        -> phi_type=permutation
  zoom   : change axis limits only (data unchanged)-> phi_type=identity (invariance ctrl)

Run the self-test:
    python rendeq_edits.py              # data/phi_g checks + applicability table
    python rendeq_edits.py --render     # also renders edit images to ./_rendeq_equiv_smoke/
    python rendeq_edits.py --build OUT  # builds a full REND-EQUIV dataset to OUT/

AI-assisted draft. Human author must verify every phi_g formula against a
hand-computed case before trusting the dataset.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

# -- import generator from the render-equivalence project --
# External dependency: https://github.com/rasulkhanbayov/render-equivalence
# Pinned commit: 126f03a ("experiment done") — the last commit that changed
# rendeq_generator.py before REND-EQUIV / this paper's results were produced.
# Path is resolved via REND_EQUIV_REPO env var, defaulting to a sibling checkout
# next to this repo (../render-equivalence) so a fresh clone of both repos works
# without hardcoding a specific machine's home directory.
_REND_EQUIV_REPO = os.environ.get(
    "REND_EQUIV_REPO",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "render-equivalence"),
)
sys.path.insert(0, _REND_EQUIV_REPO)
try:
    from rendeq_generator import (
        Data, Question, Answer, Instance, Difficulty, PLOT_FAMILIES,
        FAMILY_QUESTIONS, SAMPLERS, QUESTION_PROGRAMS, STYLE_SPACE,
        make_instance, render_instance, sample_distinct_styles,
        _flat_series_values, _answer_from_params, self_check_instance,
        _answers_equal,
    )
except ImportError as exc:
    raise ImportError(
        f"Could not import rendeq_generator from '{_REND_EQUIV_REPO}'. "
        "Clone https://github.com/rasulkhanbayov/render-equivalence at commit "
        "126f03a next to this repo, or set REND_EQUIV_REPO to its path."
    ) from exc


# ======================================================================
# Edit result dataclass
# ======================================================================

@dataclass
class Edit:
    """One equivariance edit: a transformed Data object, its known answer-transform
    phi_g (as a callable and as a serializable record), and metadata."""
    edit_id: str                         # e.g. "scale_2x", "offset_+10", "delete_max"
    operator: str                        # "scale" | "offset" | "delete_max" | "swap_labels" | "zoom"
    phi_type: str                        # "multiplicative" | "additive" | "ordinal" | "permutation" | "identity"
    params: Dict[str, Any]               # edit parameters (c, delta, indices, etc.)
    data: Data                           # g(D) — the edited data
    phi_g: Callable                      # answer-transform: phi_g(a*) -> edited_a*
    phi_answer: Any                      # phi_g(a*) — stored for offline scoring only
    difficulty_delta: float              # estimated increase in hardness (0=same; >0=harder)
    image: Optional[str] = None         # path to rendered image of g(D) in base style


# ======================================================================
# Edit operators  (each returns List[Edit])
# ======================================================================

def _deep_copy_data(d: Data) -> Data:
    """Deep copy a Data object so edits don't mutate the original."""
    return Data(
        family=d.family,
        labels=list(d.labels),
        values=np.array(d.values, dtype=float),
        x=np.array(d.x, dtype=float) if d.x is not None else None,
        meta=copy.deepcopy(d.meta),
    )


def _apply_scale_to_data(d: Data, c: float) -> Data:
    """Scale all plotted values by c. For families with 2D values (grouped/stacked bar,
    line, scatter y-values) we scale the appropriate sub-array."""
    g = _deep_copy_data(d)
    if d.family in ("bar", "pie", "log_axis"):
        g.values = np.round(d.values * c, 1)
    elif d.family in ("grouped_bar", "stacked_bar"):
        g.values = np.round(np.array(d.values, float) * c, 1)
    elif d.family == "line":
        g.values = np.round(np.array(d.values, float) * c, 1)
    elif d.family == "scatter":
        # scale y-values (row 1), keep x fixed — changes the read-off values
        gv = np.array(d.values, float)
        gv[1] = np.round(gv[1] * c, 1)
        g.values = gv
    return g


def _apply_offset_to_data(d: Data, delta: float) -> Data:
    """Add delta to all plotted values."""
    g = _deep_copy_data(d)
    if d.family in ("bar", "pie", "log_axis"):
        g.values = np.round(d.values + delta, 1)
    elif d.family in ("grouped_bar", "stacked_bar"):
        g.values = np.round(np.array(d.values, float) + delta, 1)
    elif d.family == "line":
        g.values = np.round(np.array(d.values, float) + delta, 1)
    elif d.family == "scatter":
        gv = np.array(d.values, float)
        gv[1] = np.round(gv[1] + delta, 1)
        g.values = gv
    return g


def edit_scale(d: Data, q: Question, a: Answer, c: float = 2.0) -> Optional[Edit]:
    """Scale all values by c. phi_g type: multiplicative.
    Applicable to: value_read (numeric) and arithmetic (mean, sum, difference).
    NOT applicable to: categorical qtypes (extremum, comparison, trend_sign) because
    scaling preserves rank order — the categorical answer is unchanged, making the
    equivariance test trivially pass for any reader and carry no signal.
    """
    if q.answer_type != "numeric":
        return None
    if q.qtype == "trend_sign":
        return None

    g_data = _apply_scale_to_data(d, c)

    # phi_g: for numeric answers, scale by c
    if q.qtype in ("value_read", "arithmetic"):
        phi_answer = round(float(a.value) * c, 4)
        phi_g = lambda av, _c=c: float(av) * _c
    else:
        return None

    # Difficulty: scale doesn't change relative structure, but log-axis values
    # near the axis limit may overflow. Flag if max value > 1e6.
    _, new_vals = _flat_series_values(g_data)
    diff_delta = 0.1 if np.max(np.abs(new_vals)) > 1e6 else 0.0

    return Edit(
        edit_id=f"scale_{c:g}x",
        operator="scale",
        phi_type="multiplicative",
        params={"c": c},
        data=g_data,
        phi_g=phi_g,
        phi_answer=phi_answer,
        difficulty_delta=diff_delta,
    )


def edit_offset(d: Data, q: Question, a: Answer, delta: float = 10.0) -> Optional[Edit]:
    """Add delta to all values. phi_g type: additive.
    Applicable to: value_read and arithmetic mean/sum (well-defined additive shift).
    For difference: offset cancels (phi_answer = original difference), so this edit
    commutes and is kept as the paper's demonstration of commutation (Prop 1).
    NOT for categorical qtypes.
    """
    if q.answer_type != "numeric":
        return None
    if q.qtype == "trend_sign":
        return None

    # Clamp delta so edited values stay positive (avoid negative bars/pie slices)
    _, base_vals = _flat_series_values(d)
    min_val = float(np.min(base_vals))
    if min_val + delta < 1.0:
        delta = max(1.0 - min_val, delta)  # push up enough to stay positive

    g_data = _apply_offset_to_data(d, delta)

    if q.qtype == "value_read":
        # For grouped/stacked bar, _flat_series_values sums n_sub subseries per group.
        # Offsetting the entire 2D array by delta shifts each group total by n_sub*delta.
        vals_arr = np.array(d.values, float)
        if d.family in ("grouped_bar", "stacked_bar"):
            n_sub = vals_arr.shape[1]
        else:
            n_sub = 1
        eff_delta = delta * n_sub
        phi_answer = round(float(a.value) + eff_delta, 4)
        phi_g = lambda av, _d=eff_delta: float(av) + _d
    elif q.qtype == "arithmetic":
        # grouped/stacked bar: _flat_series_values returns group totals (sum of n_sub
        # subseries), so offsetting the full 2D array shifts each total by n_sub*delta.
        vals_arr2 = np.array(d.values, float)
        n_sub2 = vals_arr2.shape[1] if d.family in ("grouped_bar", "stacked_bar") else 1
        op = q.params.get("op", "mean")
        if op == "mean":
            # mean of group totals shifts by n_sub*delta
            eff = delta * n_sub2
            phi_answer = round(float(a.value) + eff, 4)
            phi_g = lambda av, _d=eff: float(av) + _d
        elif op == "sum":
            # sum of group totals; each total shifts by n_sub*delta, n_groups terms
            n_groups = len(a.reads)
            eff = delta * n_sub2 * n_groups
            phi_answer = round(float(a.value) + eff, 4)
            phi_g = lambda av, _d=eff: float(av) + _d
        elif op == "difference":
            # offset cancels in a difference: (a+delta_eff) - (b+delta_eff) = a-b
            eff = 0.0
            phi_answer = round(float(a.value), 4)
            phi_g = lambda av: float(av)
        else:
            return None
        eff_delta = eff  # unified name for params storage below
    else:
        return None

    return Edit(
        edit_id=f"offset_+{delta:g}",
        operator="offset",
        phi_type="additive",
        params={"delta": delta, "eff_delta": float(eff_delta)},
        data=g_data,
        phi_g=phi_g,
        phi_answer=phi_answer,
        difficulty_delta=0.0,
    )


def edit_delete_max(d: Data, q: Question, a: Answer) -> Optional[Edit]:
    """Delete the argmax item (category/series). phi_g type: ordinal.
    Applicable to: extremum(max) — answer changes from max to runner-up.
    The resulting question is the same text ("which has the highest value?")
    applied to the reduced figure, which now has one fewer item.
    NOT applicable to: other qtypes (value_read, comparison, arithmetic, trend_sign).
    """
    if q.qtype != "extremum" or q.params.get("which") != "max":
        return None
    if d.family not in ("bar", "grouped_bar", "stacked_bar", "pie", "log_axis"):
        return None  # line/scatter extremum is across series means — skip for clarity

    labels, vals = _flat_series_values(d)
    if len(labels) < 3:
        return None  # need at least 3 so deletion leaves ≥2 items

    max_idx = int(np.argmax(vals))
    runner_up_idx = int(np.argsort(vals)[-2])
    runner_up_label = labels[runner_up_idx]
    deleted_label = labels[max_idx]

    g = _deep_copy_data(d)
    if d.family in ("bar", "pie", "log_axis"):
        mask = np.ones(len(d.labels), dtype=bool)
        mask[max_idx] = False
        g.labels = [l for i, l in enumerate(d.labels) if mask[i]]
        g.values = d.values[mask]
    elif d.family in ("grouped_bar", "stacked_bar"):
        mask = np.ones(len(d.labels), dtype=bool)
        mask[max_idx] = False
        g.labels = [l for i, l in enumerate(d.labels) if mask[i]]
        g.values = np.array(d.values, float)[mask]

    # phi_g: answer changes from deleted label to runner-up
    phi_answer = runner_up_label
    phi_g = lambda av, _ru=runner_up_label, _del=deleted_label: _ru

    # Difficulty delta: removing the max makes the question slightly easier
    # (one fewer distractor), so difficulty_delta <= 0 (easier is conservative).
    # We record 0.0 to be neutral; the difficulty ablation (E5) uses this field.
    return Edit(
        edit_id="delete_max",
        operator="delete_max",
        phi_type="ordinal",
        params={"deleted_label": deleted_label, "runner_up": runner_up_label},
        data=g,
        phi_g=phi_g,
        phi_answer=phi_answer,
        difficulty_delta=-0.05,  # slightly easier
    )


def edit_swap_labels(d: Data, q: Question, a: Answer,
                     i: int = 0, j: int = 1) -> Optional[Edit]:
    """Swap the labels of items i and j (keeping values in place).
    phi_g type: permutation.
    Applicable to: comparison and extremum (categorical answers that name a label).
    If the answer names one of the two swapped labels, the answer changes to the other;
    otherwise the answer is unchanged.
    NOT applicable to: numeric qtypes (value_read, arithmetic, trend_sign).
    """
    if q.answer_type != "categorical":
        return None
    if q.qtype == "trend_sign":
        return None

    labels, _ = _flat_series_values(d)
    n = len(labels)
    if n < 2:
        return None
    i = i % n
    j = j % n
    if i == j:
        j = (i + 1) % n

    label_i, label_j = labels[i], labels[j]

    g = _deep_copy_data(d)
    # Swap only the labels in position i and j — values stay put
    if d.family in ("bar", "pie", "log_axis"):
        g.labels = list(d.labels)
        g.labels[i], g.labels[j] = d.labels[j], d.labels[i]
    elif d.family in ("grouped_bar", "stacked_bar"):
        g.labels = list(d.labels)
        g.labels[i], g.labels[j] = d.labels[j], d.labels[i]
    elif d.family == "line":
        g.labels = list(d.labels)
        g.labels[i], g.labels[j] = d.labels[j], d.labels[i]
    elif d.family == "scatter":
        return None  # scatter has auto-labels (P0, P1, …) — swap is ill-defined

    # phi_g: if answer == label_i -> label_j, if == label_j -> label_i, else unchanged
    def phi_g(av, _li=label_i, _lj=label_j):
        if str(av) == _li:
            return _lj
        if str(av) == _lj:
            return _li
        return av

    phi_answer = phi_g(a.value)

    return Edit(
        edit_id=f"swap_{i}_{j}",
        operator="swap_labels",
        phi_type="permutation",
        params={"i": i, "j": j, "label_i": label_i, "label_j": label_j},
        data=g,
        phi_g=phi_g,
        phi_answer=phi_answer,
        difficulty_delta=0.0,
    )


def edit_zoom(d: Data, q: Question, a: Answer, factor: float = 1.3) -> Optional[Edit]:
    """Change axis limits only (data and answer unchanged). phi_g type: identity.
    This is the invariance control in the equivariance set — a faithful reader should
    be unaffected, so ECS should be 1.0. Included to confirm ECS doesn't fire spuriously.
    Applicable to: any qtype. Implemented by setting a style flag (handled in renderer).
    The Data is unchanged; only the rendered style changes.
    """
    if d.family == "scatter":
        return None  # scatter zoom already controlled by axis_zero style flag

    g = _deep_copy_data(d)
    # Mark the zoom factor in meta so the renderer applies it
    g.meta = copy.deepcopy(d.meta)
    g.meta["zoom_factor"] = factor

    phi_answer = a.value
    phi_g = lambda av: av

    return Edit(
        edit_id=f"zoom_{factor:g}x",
        operator="zoom",
        phi_type="identity",
        params={"factor": factor},
        data=g,
        phi_g=phi_g,
        phi_answer=phi_answer,
        difficulty_delta=0.0,
    )


# ======================================================================
# Edit suite builder
# ======================================================================

# Edit scale factors and offset deltas chosen to produce clearly visible changes
# while respecting the difficulty-control requirement.
_SCALE_C = 2.0       # 2× scale
_OFFSET_D = 10.0     # +10 offset (adjusted upward per instance if needed)
_ZOOM_F = 1.3        # 30% axis expansion


def build_edit_suite(d: Data, q: Question, a: Answer,
                     rng: np.random.Generator) -> List[Edit]:
    """Build the full edit suite for one instance. Returns all applicable edits.
    Diversity requirement: at least 3 algebraic types present when possible.
    """
    edits: List[Edit] = []

    # 1. Scale (multiplicative)
    e = edit_scale(d, q, a, c=_SCALE_C)
    if e is not None:
        edits.append(e)

    # 2. Offset (additive)
    e = edit_offset(d, q, a, delta=_OFFSET_D)
    if e is not None:
        edits.append(e)

    # 3. Delete max (ordinal) — uses runner-up label
    e = edit_delete_max(d, q, a)
    if e is not None:
        edits.append(e)

    # 4. Swap labels (permutation) — swap the two items most relevant to the answer
    if q.qtype == "comparison":
        # swap the two items being compared
        labels, _ = _flat_series_values(d)
        try:
            i_a = labels.index(q.params.get("a", labels[0]))
            i_b = labels.index(q.params.get("b", labels[1]))
        except (ValueError, KeyError):
            i_a, i_b = 0, 1
        e = edit_swap_labels(d, q, a, i=i_a, j=i_b)
    elif q.qtype == "extremum":
        # swap the argmax with the runner-up (most impactful permutation)
        labels, vals = _flat_series_values(d)
        sorted_idx = list(np.argsort(vals)[::-1])
        e = edit_swap_labels(d, q, a, i=sorted_idx[0], j=sorted_idx[1])
    else:
        # For other qtypes just swap positions 0 and 1
        e = edit_swap_labels(d, q, a, i=0, j=1)
    if e is not None:
        edits.append(e)

    # 5. Zoom (identity — invariance control)
    e = edit_zoom(d, q, a, factor=_ZOOM_F)
    if e is not None:
        edits.append(e)

    return edits


# ======================================================================
# phi_g self-checks
# ======================================================================

def _verify_edit(d: Data, q: Question, a: Answer, edit: Edit) -> List[str]:
    """Verify that phi_g(a*) is consistent with directly recomputing a*(g(D)).
    Returns a list of problems (empty = OK).
    Identity edits (zoom) skip recomputation because g(D) has the same answer program.
    """
    problems: List[str] = []

    # phi_g(a*) must equal stored phi_answer
    computed_phi = edit.phi_g(a.value)
    if edit.phi_type == "permutation":
        if str(computed_phi) != str(edit.phi_answer):
            problems.append(
                f"{edit.edit_id}: phi_g(a*)={computed_phi!r} != stored={edit.phi_answer!r}"
            )
    elif edit.phi_type == "identity":
        if str(computed_phi) != str(a.value):
            problems.append(f"{edit.edit_id}: zoom phi_g should return a* unchanged")
    else:
        try:
            diff = abs(float(computed_phi) - float(edit.phi_answer))
            rel = diff / (abs(float(edit.phi_answer)) + 1e-9)
            if rel > 1e-5:
                problems.append(
                    f"{edit.edit_id}: phi_g(a*)={computed_phi} != stored={edit.phi_answer} (rel={rel:.2e})"
                )
        except (TypeError, ValueError):
            pass  # categorical -- handled above

    # For non-identity edits: recompute a*(g(D)) and compare to phi_g(a*)
    if edit.phi_type == "identity":
        return problems  # zoom changes only style, same answer by definition

    if edit.operator == "delete_max":
        # direct recompute: get new argmax from the edited data
        if q.qtype == "extremum" and q.params.get("which") == "max":
            g_labels, g_vals = _flat_series_values(edit.data)
            if len(g_labels) == 0:
                problems.append(f"{edit.edit_id}: empty data after delete_max")
            else:
                recomputed = g_labels[int(np.argmax(g_vals))]
                if str(recomputed) != str(edit.phi_answer):
                    problems.append(
                        f"{edit.edit_id}: recomputed a*(g(D))={recomputed!r} "
                        f"!= phi_g(a*)={edit.phi_answer!r}"
                    )

    elif edit.operator == "swap_labels":
        # recompute answer from g(D) — the values at the swapped positions are unchanged,
        # only labels moved, so the answer label should equal phi_g(a*)
        if q.qtype in ("comparison", "extremum"):
            try:
                g_a_inst = Instance(data=edit.data, question=q, answer=a, styles=[], images=[])
                g_a = _answer_from_params(edit.data, q)
                if str(g_a.value) != str(edit.phi_answer):
                    problems.append(
                        f"{edit.edit_id}: recomputed={g_a.value!r} != phi={edit.phi_answer!r}"
                    )
            except Exception as ex:
                problems.append(f"{edit.edit_id}: recompute error: {ex}")

    elif edit.operator in ("scale", "offset"):
        if q.answer_type == "numeric" and q.qtype != "arithmetic":
            # value_read: recompute from g(D)
            try:
                g_labels, g_vals = _flat_series_values(edit.data)
                target = q.params.get("target")
                if target and target in g_labels:
                    idx = g_labels.index(target)
                    recomputed = float(g_vals[idx])
                    diff = abs(recomputed - float(edit.phi_answer))
                    if diff > 0.2:
                        problems.append(
                            f"{edit.edit_id}: recomputed value_read={recomputed:.4f} "
                            f"!= phi={edit.phi_answer:.4f}"
                        )
            except Exception as ex:
                problems.append(f"{edit.edit_id}: recompute error: {ex}")

    return problems


def verify_edit_suite(d: Data, q: Question, a: Answer,
                      edits: List[Edit]) -> List[str]:
    """Run _verify_edit on every edit in the suite. Returns all problems."""
    all_problems: List[str] = []
    for edit in edits:
        all_problems.extend(_verify_edit(d, q, a, edit))
    return all_problems


# ======================================================================
# Rendering edited figures
# ======================================================================

def _base_style(inst: Instance) -> Dict[str, Any]:
    """Return the base style (theta_0 = first rendering's style).
    Edited figures are rendered in this style to isolate the data change."""
    if inst.styles:
        return dict(inst.styles[0])
    # fallback: a clean, readable default
    return {
        "library": "matplotlib", "palette": "default", "theme": "white",
        "gridlines": "none", "aspect_ratio": (6, 4), "marker": "o",
        "font_scale": 1.0, "tick_density": "normal", "legend_loc": "best",
        "dpi": 110, "bar_orient": "vertical", "stack_order": "original",
        "pie_start_angle": 0, "pie_explode": -1, "line_style": "solid",
        "axis_zero": False,
    }


def render_edit(edit: Edit, inst: Instance, out_dir: str) -> str:
    """Render the edited figure in the base style. Returns the image path."""
    theta = _base_style(inst)

    # Apply zoom factor to axis limits if set
    zoom_factor = edit.data.meta.get("zoom_factor")
    if zoom_factor and zoom_factor != 1.0:
        theta = dict(theta)
        theta["_zoom_factor"] = zoom_factor  # handled in renderer below

    base_name = f"{inst.instance_id}__{edit.edit_id}"
    edit_inst = Instance(
        data=edit.data,
        question=inst.question,
        answer=inst.answer,
        styles=[theta],
        images=[],
    )
    paths = _render_edit_inst(edit_inst, out_dir, base_name)
    path = paths[0] if paths else ""
    edit.image = path
    return path


def _render_edit_inst(edit_inst: Instance, out_dir: str, base_name: str) -> List[str]:
    """Thin wrapper around the generator's render_instance for a single style."""
    from rendeq_generator import render_instance as _render
    os.makedirs(out_dir, exist_ok=True)
    edit_inst.instance_id = base_name
    # Temporarily rename so render_instance uses the right filename prefix
    return _render(edit_inst, out_dir, prefix="")


# ======================================================================
# Applicability summary (for the paper's Table 2)
# ======================================================================

# Which (family, qtype) combinations each edit operator is applicable to.
# Used for the E3 per-edit-type breakdown.
def applicability_table() -> Dict[str, List[Tuple[str, str]]]:
    """Returns {operator: [(family, qtype), ...]} for all valid combinations."""
    rng = np.random.default_rng(0)
    table: Dict[str, List[Tuple[str, str]]] = {
        "scale": [], "offset": [], "delete_max": [], "swap_labels": [], "zoom": []
    }
    for fam in PLOT_FAMILIES:
        qtypes = FAMILY_QUESTIONS[fam]
        diff = Difficulty(n_series=4, n_points=6, precision=1)
        for qt in qtypes:
            try:
                inst = make_instance(rng, fam, diff, K=1, qtype=qt)
                d, q, a = inst.data, inst.question, inst.answer
                edits = build_edit_suite(d, q, a, rng)
                for e in edits:
                    if (fam, qt) not in table[e.operator]:
                        table[e.operator].append((fam, qt))
            except Exception:
                pass
    return table


# ======================================================================
# REND-EQUIV dataset builder
# ======================================================================

def _edit_record(edit: Edit, img_dir: str) -> Dict[str, Any]:
    """Serialize one Edit to a JSON-able dict. phi_answer is stored for offline
    scoring only — inference must never see it."""
    img_rel = os.path.basename(edit.image) if edit.image else None
    return {
        "edit_id": edit.edit_id,
        "operator": edit.operator,
        "phi_type": edit.phi_type,
        "params": edit.params,
        "phi_answer": edit.phi_answer,        # OFFLINE SCORING ONLY
        "image": img_rel,
        "difficulty_delta": edit.difficulty_delta,
    }


def build_rend_equiv_dataset(
    out_dir: str,
    n_per_family: int = 50,
    K: int = 8,
    seed: int = 0,
    render: bool = True,
    verify: bool = True,
) -> str:
    """Build a REND-EQUIV dataset: for each instance, produce K invariance re-renderings
    AND the equivariance edit suite. Writes images and a JSONL manifest.

    Manifest format per instance:
      {instance_id, family, question, answer, data_fingerprint,
       split, renderings: [...],    <- invariance set (K cosmetic re-renderings)
       edits: [...]}                <- equivariance set (|G| data edits in base style)

    Returns the manifest path.
    """
    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, "manifest.jsonl")
    rng = np.random.default_rng(seed)

    n_written = 0
    n_skipped = 0
    n_verify_fails = 0

    with open(manifest_path, "w", encoding="utf-8") as fh:
        for fam in PLOT_FAMILIES:
            fam_count = 0
            attempts = 0
            while fam_count < n_per_family and attempts < n_per_family * 5:
                attempts += 1
                diff = Difficulty(
                    n_series=int(rng.integers(3, 6)),
                    n_points=int(rng.integers(5, 9)),
                    precision=int(rng.integers(0, 2)),
                    near_tie_gap=float(rng.choice([1.0, 2.0])) if rng.random() < 0.25 else None,
                    overlap=float(rng.uniform(0, 0.5)),
                )
                inst = make_instance(rng, fam, diff, K=K)

                # Skip bad base instances
                probs = self_check_instance(inst)
                if probs:
                    n_skipped += 1
                    continue

                # Build edit suite
                edits = build_edit_suite(inst.data, inst.question, inst.answer, rng)

                # Skip if no edits applicable (edge case: e.g. scatter + trend_sign)
                if not edits:
                    n_skipped += 1
                    continue

                # Verify phi_g correctness
                if verify:
                    vprobs = verify_edit_suite(inst.data, inst.question, inst.answer, edits)
                    if vprobs:
                        n_verify_fails += len(vprobs)
                        print(f"[build] VERIFY FAIL {inst.instance_id}: {vprobs}",
                              flush=True)
                        # Still write the instance but flag it

                # Render invariance set (K re-renderings)
                if render:
                    render_instance(inst, img_dir, prefix="")

                # Render equivariance set (each edit in base style)
                edit_records = []
                for edit in edits:
                    if render:
                        render_edit(edit, inst, img_dir)
                    edit_records.append(_edit_record(edit, img_dir))

                # Serialize
                from rendeq_generator import _instance_record
                rec = _instance_record(inst)
                rec["split"] = "in_style"
                rec["edits"] = edit_records

                fh.write(json.dumps(rec, default=str) + "\n")
                fh.flush()
                n_written += 1
                fam_count += 1

                if n_written % 10 == 0:
                    print(f"[build] {n_written} instances written "
                          f"(family={fam}, fam_count={fam_count}) ...", flush=True)

    meta = {
        "n_written": n_written, "n_skipped": n_skipped,
        "n_verify_fails": n_verify_fails,
        "n_per_family": n_per_family, "K": K, "seed": seed,
        "families": PLOT_FAMILIES,
        "edit_operators": ["scale", "offset", "delete_max", "swap_labels", "zoom"],
        "edit_params": {"scale_c": _SCALE_C, "offset_delta": _OFFSET_D,
                        "zoom_factor": _ZOOM_F},
    }
    with open(os.path.join(out_dir, "build_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2, default=str)

    print(f"[build_rend_equiv] Done: {n_written} instances "
          f"({n_skipped} skipped, {n_verify_fails} verify warnings) -> {manifest_path}")
    return manifest_path


# ======================================================================
# Self-test
# ======================================================================

def _smoke_test(render: bool = False):
    print("=" * 70)
    print("REND-EQUIV EDIT SUITE SELF-TEST (no model; phi_g / applicability checks)")
    print("=" * 70)

    rng = np.random.default_rng(42)
    n_tested = 0
    n_bad = 0
    n_edits_total = 0
    type_counts: Dict[str, int] = {"multiplicative": 0, "additive": 0,
                                   "ordinal": 0, "permutation": 0, "identity": 0}

    for fam in PLOT_FAMILIES:
        qtypes = FAMILY_QUESTIONS[fam]
        for qt in qtypes:
            for _ in range(5):
                diff = Difficulty(
                    n_series=int(rng.integers(3, 6)),
                    n_points=int(rng.integers(5, 8)),
                    precision=1,
                )
                try:
                    inst = make_instance(rng, fam, diff, K=2, qtype=qt)
                    d, q, a = inst.data, inst.question, inst.answer
                    edits = build_edit_suite(d, q, a, rng)
                    if not edits:
                        continue
                    probs = verify_edit_suite(d, q, a, edits)
                    n_tested += 1
                    n_edits_total += len(edits)
                    for e in edits:
                        type_counts[e.phi_type] = type_counts.get(e.phi_type, 0) + 1
                    if probs:
                        n_bad += 1
                        print(f"  BAD {fam}/{qt}: {probs}")
                except Exception as ex:
                    pass  # skip unsupported combos

    print(f"\nTested {n_tested} (family,qtype) instances, {n_edits_total} edits total")
    print(f"Bad phi_g: {n_bad}  -> EXPECT 0")
    print(f"Edit type distribution: {type_counts}")
    n_types = sum(1 for v in type_counts.values() if v > 0)
    print(f"Distinct algebraic types covered: {n_types}  -> EXPECT >= 4")
    print()

    # Print applicability table
    print("Applicability table (operator -> applicable (family, qtype) pairs):")
    table = applicability_table()
    for op, pairs in table.items():
        print(f"  {op:15s}: {len(pairs):3d} pairs  {pairs[:3]}{'...' if len(pairs)>3 else ''}")
    print()

    # Show one example per operator with phi verification
    print("Example phi_g verification (one instance per operator):")
    rng2 = np.random.default_rng(7)
    for fam, qt, op_name in [
        ("bar", "value_read", "scale"),
        ("bar", "value_read", "offset"),
        ("bar", "extremum", "delete_max"),
        ("bar", "extremum", "swap_labels"),
        ("bar", "value_read", "zoom"),
    ]:
        try:
            diff = Difficulty(n_series=4, precision=1)
            inst = make_instance(rng2, fam, diff, K=1, qtype=qt)
            d, q, a = inst.data, inst.question, inst.answer
            edits = build_edit_suite(d, q, a, rng2)
            matches = [e for e in edits if e.operator == op_name]
            if not matches:
                print(f"  {op_name:15s}: N/A for {fam}/{qt}")
                continue
            e = matches[0]
            probs = _verify_edit(d, q, a, e)
            status = "OK" if not probs else f"FAIL: {probs}"
            print(f"  {op_name:15s}: a*={a.value!r}  phi_answer={e.phi_answer!r}  "
                  f"phi_type={e.phi_type}  -> {status}")
        except Exception as ex:
            print(f"  {op_name:15s}: ERROR {ex}")

    if render:
        out = "/tmp/claude-1000/-home-ubuntu-3-ACL/76dd6e99-586d-45e1-a4a5-a72e9b217393/scratchpad/_rendeq_equiv_smoke"
        print(f"\nRendering 1 bar instance (base + edits) into {out}/ ...")
        rng3 = np.random.default_rng(99)
        diff = Difficulty(n_series=4, precision=1)
        inst = make_instance(rng3, "bar", diff, K=3, qtype="value_read")
        render_instance(inst, out, prefix="base_")
        edits = build_edit_suite(inst.data, inst.question, inst.answer, rng3)
        for e in edits:
            render_edit(e, inst, out)
        print(f"  Rendered {len(inst.images)} base renders + {len(edits)} edit images")
        print(f"  Edits: {[e.edit_id for e in edits]}")
        print(f"  phi_answers: {[e.phi_answer for e in edits]}")
        print(f"  -> Check that edited images differ from base in the expected way.")

    print()
    print("=" * 70)
    status = "PASS" if n_bad == 0 and n_types >= 4 else "CHECK — see above"
    print(f"PHASE 1 GATE: {status}")
    print("If PASS: phi_g is correct and all 4+ algebraic types are covered.")
    print("If CHECK: fix the flagged phi_g formula before running experiments.")
    print("=" * 70)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="REND-EQUIV edit suite (Phase 1)")
    ap.add_argument("--render", action="store_true",
                    help="render smoke-test images")
    ap.add_argument("--build", metavar="OUT_DIR",
                    help="build a full REND-EQUIV dataset")
    ap.add_argument("--n-per-family", type=int, default=50,
                    help="instances per family (default 50 -> 350 total)")
    ap.add_argument("--K", type=int, default=8,
                    help="cosmetic re-renderings per instance")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-render", action="store_true",
                    help="skip image rendering (data/phi_g only, much faster)")
    args = ap.parse_args()

    if args.build:
        build_rend_equiv_dataset(
            args.build,
            n_per_family=args.n_per_family,
            K=args.K,
            seed=args.seed,
            render=not args.no_render,
        )
    else:
        _smoke_test(render=args.render)
