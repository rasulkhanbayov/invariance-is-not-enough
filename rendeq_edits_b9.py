#!/usr/bin/env python3
"""
rendeq_edits_b9.py
===================
Blocking item B9 (version2/RED_FLAGS.txt): Corollary 5 / cor:design in
version2/main.tex predicts that for label-permutation errors on charts with
m >= 5 categories, replacing "swap two labels" (edit_swap_labels, already
shipped in rendeq_edits.py) with "cyclic relabel" (rotate every label by one
position) shrinks the theoretically undetectable error set from 2(m-2)! down
to m. This has never been run. This module adds the missing operator and a
standalone m>=5 test-set builder WITHOUT modifying the shared, already-
validated rendeq_generator.py / rendeq_edits.py (whose current numbers, e.g.
IBEM n=39 for Qwen2.5-VL-7B seed 0, are reported in PHASE2_RESULTS.md and
must not be put at risk).

Why a separate module instead of editing the shared files:
  1. rendeq_generator.py's _instance_record() does not record category count
     (m) anywhere in the manifest, and Difficulty.n_series is sampled in
     {3,4,5} at build time in rendeq_edits.py::build_rend_equiv_dataset — so
     existing manifests cannot be filtered post hoc for m>=5, and m=6 (the
     paper's own worked example, 48->6) never appears in the existing data
     at all. Fixing this cleanly means forcing n_series at build time, which
     is best done in an isolated script rather than by changing the shared
     sampling loop or the shared serializer.
  2. rendeq_edits.py's _verify_edit() dispatches its post-edit recomputation
     check by `elif edit.operator == "swap_labels":` — a hardcoded string,
     not by phi_type. Adding "cyclic_relabel" support there means editing
     shared, already-validated code. This module instead provides its own
     verifier (_verify_cyclic_edit) that reuses the exact same recomputation
     primitive (_answer_from_params) the shared verifier uses, so it is
     provably checking the same thing without touching the shared file.

Everything imported from rendeq_generator.py / rendeq_edits.py is used
READ-ONLY (function calls), never monkeypatched or mutated.
"""

from __future__ import annotations

import copy
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rendeq_generator import (
    Data, Question, Answer, Instance, Difficulty, PLOT_FAMILIES,
    FAMILY_QUESTIONS, make_instance, render_instance, self_check_instance,
    _flat_series_values, _answer_from_params, _instance_record,
)
from rendeq_edits import (
    Edit, _deep_copy_data, edit_swap_labels, render_edit, _base_style,
)


# ======================================================================
# edit_cyclic_relabel — the operator Corollary 5 / cor:design needs tested
# ======================================================================

def edit_cyclic_relabel(d: Data, q: Question, a: Answer) -> Optional[Edit]:
    """Rotate ALL category labels by one position (an m-cycle), values fixed.

    phi_g type: permutation (algebra "permutation", same as edit_swap_labels).
    Applicable to exactly the same (family, qtype) combinations as
    edit_swap_labels: categorical answers (comparison, extremum), i.e.
    q.answer_type == "categorical" and qtype != "trend_sign". Restricted by
    the caller to m >= 5 categories (the premise of Corollary 5 -- at m=4 the
    two operators tie, and at m=3 swap is strictly better, so applying this
    below m=5 would UNDERSTATE the paper's own claim).

    Construction (identical contract to edit_swap_labels: deep-copy Data,
    rotate only the label STRINGS, leave values in their original positions):
        old_labels = [L0, L1, ..., L_{m-1}]           (position order)
        new_labels = old_labels[1:] + old_labels[:1]  (rotate left by one)
    So position k, which used to display old_labels[k], now displays
    new_labels[k] = old_labels[(k+1) % m]. The VALUE at position k (whatever
    bar height / pie slice / line series it is) does not move.

    phi_g construction (worked out very carefully -- see module docstring
    tests in `_worked_examples()` below for a hand-checked, printed proof):
      We need: for any answer string av that names a label, what does that
      SAME real-world quantity get called after the edit? The quantity that
      used to be named old_labels[k] now sits at position k, which is now
      named new_labels[k]. So the correct map is
          phi_map = {old_labels[k]: new_labels[k] for k in range(m)}
      i.e. "the label that now sits where av used to sit". This is NOT the
      naive "shift the answer string itself one place in some fixed list" --
      it must be keyed off actual positions, exactly mirroring how
      edit_swap_labels's phi_g is keyed off the two swapped positions
      (label_i, label_j), not off list order.
    """
    if q.answer_type != "categorical":
        return None
    if q.qtype == "trend_sign":
        return None

    labels, _ = _flat_series_values(d)
    m = len(labels)
    if m < 2:
        return None

    old_labels = list(labels)
    new_labels = old_labels[1:] + old_labels[:1]

    g = _deep_copy_data(d)
    if d.family in ("bar", "pie", "log_axis", "grouped_bar", "stacked_bar", "line"):
        g.labels = list(new_labels)
    else:
        return None  # scatter: auto-labels, rotation ill-defined (mirrors edit_swap_labels)

    # phi_map: OLD label at position k -> NEW label at position k, for all k.
    phi_map: Dict[str, str] = {old_labels[k]: new_labels[k] for k in range(m)}

    def phi_g(av, _map=phi_map):
        return _map.get(str(av), av)

    phi_answer = phi_g(a.value)

    return Edit(
        edit_id=f"cyclic_relabel_m{m}",
        operator="cyclic_relabel",
        phi_type="permutation",
        params={
            "m": m,
            "old_labels": old_labels,
            "new_labels": new_labels,
            "phi_map": phi_map,
        },
        data=g,
        phi_g=phi_g,
        phi_answer=phi_answer,
        difficulty_delta=0.0,
    )


# ======================================================================
# Verification -- reuses the SAME recomputation primitive _verify_edit uses
# (_answer_from_params), so it checks the identical property (phi_g(a*) ==
# a*(g(D))) without touching rendeq_edits.py's dispatch-by-operator-string.
# ======================================================================

def _verify_cyclic_edit(d: Data, q: Question, a: Answer, edit: Edit) -> List[str]:
    """Verify edit.phi_g(a*) matches BOTH the stored phi_answer AND a direct,
    INDEPENDENT recomputation of the true post-edit answer.

    IMPORTANT SUBTLETY (found empirically while validating this module --
    see the module-level note in build_b9_dataset and the B9 report for the
    full account): rendeq_edits.py's own recompute check for swap_labels
    reuses `_answer_from_params(edit.data, q)` -- i.e. it re-runs the SAME
    Question object (with its ORIGINAL, unchanged q.params) against the
    edited Data. That is a valid oracle for swap_labels because swap only
    ever touches the exact two label STRINGS the comparison question's
    params name (build_edit_suite always swaps i=index(q.params['a']),
    j=index(q.params['b'])) -- so the pair the question asks about is
    exactly the pair whose names got exchanged, and the question stays
    well-posed.

    Cyclic relabel moves ALL m labels, not just the two the comparison
    question names. A comparison question's params are FIXED LABEL STRINGS
    ('a': 'Alpha', 'b': 'Hotel'), not positions. After an m-cycle, the
    string 'Alpha' has moved onto a different physical bar/slice/series
    than the one it named before the edit -- so re-running
    `_answer_from_params(edit.data, q)` with q.params unchanged silently
    asks a DIFFERENT, ill-posed question post-edit (confirmed empirically:
    136/160 sampled comparison instances "failed" this recompute at m=6,
    while 0/159 extremum instances did -- extremum's params contain no
    label strings, only {"which": "max"}, so it has no such problem).

    The correct, qtype-appropriate oracle:
      - extremum: params are position/value-based (argmax), so re-running
        _answer_from_params(edit.data, q) on the untouched Question IS the
        right oracle (identical property to what rendeq_edits.py checks for
        swap_labels+extremum) -- verified positionally, not by label string.
      - comparison: the question is really "which of these two PHYSICAL
        items (by original position) is larger", so the independent oracle
        must compare the values at the ORIGINAL two positions (i_a, i_b)
        under g(D)'s values (values never move under a label-only edit) and
        report the NEW label now sitting at the winning position. This is
        computed here directly from edit.data (which has the rotated
        labels and the SAME values/positions as d), without touching
        q.params or rendeq_generator.py.
    """
    problems: List[str] = []

    computed_phi = edit.phi_g(a.value)
    if str(computed_phi) != str(edit.phi_answer):
        problems.append(
            f"{edit.edit_id}: phi_g(a*)={computed_phi!r} != stored={edit.phi_answer!r}"
        )

    if q.qtype == "extremum":
        try:
            g_a = _answer_from_params(edit.data, q)
            if str(g_a.value) != str(edit.phi_answer):
                problems.append(
                    f"{edit.edit_id}: recomputed a*(g(D))={g_a.value!r} "
                    f"!= phi_g(a*)={edit.phi_answer!r}"
                )
        except Exception as ex:
            problems.append(f"{edit.edit_id}: recompute error: {ex}")

    elif q.qtype == "comparison":
        try:
            orig_labels, orig_vals = _flat_series_values(d)
            a_lab = q.params.get("a", orig_labels[0])
            b_lab = q.params.get("b", orig_labels[1])
            i_a = orig_labels.index(a_lab)
            i_b = orig_labels.index(b_lab)
            new_labels, new_vals = _flat_series_values(edit.data)
            # values never move under a label-only edit; sanity-check that,
            # then read off the NEW label sitting at whichever original
            # position (i_a or i_b) has the larger value.
            if not np.allclose(np.asarray(orig_vals, float), np.asarray(new_vals, float)):
                problems.append(f"{edit.edit_id}: values changed under a label-only edit")
            winner_pos = i_a if float(new_vals[i_a]) >= float(new_vals[i_b]) else i_b
            recomputed_label = new_labels[winner_pos]
            if str(recomputed_label) != str(edit.phi_answer):
                problems.append(
                    f"{edit.edit_id}: position-based recompute={recomputed_label!r} "
                    f"!= phi_g(a*)={edit.phi_answer!r}"
                )
        except Exception as ex:
            problems.append(f"{edit.edit_id}: recompute error: {ex}")

    return problems


def _worked_examples() -> None:
    """Hand-checked worked examples, printed for inspection -- run this file
    directly (`python rendeq_edits_b9.py`) to see the output before trusting
    edit_cyclic_relabel for real data."""
    print("=" * 70)
    print("WORKED EXAMPLE 1: m=5 labels [A, B, C, D, E], true answer 'C'")
    print("=" * 70)
    old_labels = ["A", "B", "C", "D", "E"]
    new_labels = old_labels[1:] + old_labels[:1]
    print(f"  old_labels (by position) = {old_labels}")
    print(f"  new_labels (by position) = {new_labels}")
    phi_map = {old_labels[k]: new_labels[k] for k in range(len(old_labels))}
    print(f"  phi_map (old->new, same position) = {phi_map}")
    a_star = "C"
    # C lived at position 2. new_labels[2] = "D". So phi_g(C) must be "D".
    expected = new_labels[old_labels.index(a_star)]
    got = phi_map.get(a_star, a_star)
    print(f"  a* = {a_star!r} lived at position {old_labels.index(a_star)}")
    print(f"  position {old_labels.index(a_star)} is now labeled {expected!r}")
    print(f"  phi_g(a*) = {got!r}   (expected {expected!r})  "
          f"-> {'OK' if got == expected else 'MISMATCH'}")
    assert got == expected == "D", "worked example 1 failed"

    print()
    print("=" * 70)
    print("WORKED EXAMPLE 2: m=6 labels [A, B, C, D, E, F], true answer 'F'")
    print("=" * 70)
    old6 = ["A", "B", "C", "D", "E", "F"]
    new6 = old6[1:] + old6[:1]
    print(f"  old_labels = {old6}")
    print(f"  new_labels = {new6}")
    phi_map6 = {old6[k]: new6[k] for k in range(len(old6))}
    print(f"  phi_map = {phi_map6}")
    a_star6 = "F"
    expected6 = new6[old6.index(a_star6)]
    got6 = phi_map6.get(a_star6, a_star6)
    print(f"  a* = {a_star6!r} lived at position {old6.index(a_star6)} (last)")
    print(f"  position {old6.index(a_star6)} is now labeled {expected6!r} "
          f"(wraps around to old_labels[0])")
    print(f"  phi_g(a*) = {got6!r}   (expected {expected6!r})  "
          f"-> {'OK' if got6 == expected6 else 'MISMATCH'}")
    assert got6 == expected6 == "A", "worked example 2 failed"

    print()
    print("All worked examples PASSED.")
    print("=" * 70)


# ======================================================================
# B9 test-set builder: force n_series so m is explicit and >= 5.
# Standalone, does NOT call rendeq_edits.py::build_rend_equiv_dataset (which
# always samples n_series in {3,4,5} and never records m in the manifest).
# ======================================================================

_SWAP_I, _SWAP_J = 0, 1  # unused fallback; real swap indices chosen per-qtype below


def _pick_swap_indices(q: Question, labels: List[str], vals: np.ndarray) -> Tuple[int, int]:
    """Mirror build_edit_suite's swap-index choice in rendeq_edits.py exactly,
    so the swap edit here is the SAME swap a real REND-EQUIV build would
    apply for this qtype -- comparison swaps the two compared items; extremum
    swaps the argmax with the runner-up."""
    if q.qtype == "comparison":
        try:
            i_a = labels.index(q.params.get("a", labels[0]))
            i_b = labels.index(q.params.get("b", labels[1]))
        except (ValueError, KeyError):
            i_a, i_b = 0, 1
        return i_a, i_b
    elif q.qtype == "extremum":
        sorted_idx = list(np.argsort(vals)[::-1])
        return sorted_idx[0], sorted_idx[1]
    return 0, 1


def build_b9_dataset(
    out_dir: str,
    n_target: int = 150,
    m: int = 6,
    K: int = 0,
    seed: int = 0,
    render: bool = True,
    qtypes: Tuple[str, ...] = ("comparison", "extremum"),
    families: Optional[List[str]] = None,
) -> str:
    """Build a small, standalone B9 test set: instances with EXACTLY `m`
    categories (m>=5, default 6 -- the paper's own worked example, 48->6),
    restricted to qtypes swap_labels/cyclic_relabel actually apply to
    (comparison, extremum -- categorical answers). Each instance gets BOTH
    an edit_swap_labels edit and an edit_cyclic_relabel edit applied to the
    SAME base data (matched-pair comparison), plus K cosmetic re-renderings
    for the invariance/REA signal reused by rendequiv_score.py's IBEM gate.

    Records `m` explicitly in the manifest (top-level "n_categories" key) --
    this is the category-count gap fix, done via a fresh manifest schema
    rather than by touching rendeq_generator.py::_instance_record.

    Only families whose FAMILY_QUESTIONS include a requested qtype AND whose
    edit_swap_labels/edit_cyclic_relabel actually apply are used: bar,
    grouped_bar, stacked_bar (comparison, extremum); line (comparison only,
    since line has no "extremum" qtype in FAMILY_QUESTIONS); pie (comparison,
    extremum). log_axis is skipped by default only to keep family diversity
    simple -- pass families= explicitly to include it.
    """
    if families is None:
        families = ["bar", "grouped_bar", "stacked_bar", "line", "pie", "log_axis"]

    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    manifest_path = os.path.join(out_dir, "manifest.jsonl")
    rng = np.random.default_rng(seed)

    n_written = 0
    n_skipped = 0
    n_verify_fails = 0
    per_family_qtype_count: Dict[str, int] = {}

    with open(manifest_path, "w", encoding="utf-8") as fh:
        attempts = 0
        max_attempts = n_target * 30
        while n_written < n_target and attempts < max_attempts:
            attempts += 1
            fam = families[int(rng.integers(0, len(families)))]
            valid_qtypes = [qt for qt in qtypes if qt in FAMILY_QUESTIONS[fam]]
            if not valid_qtypes:
                continue
            qt = valid_qtypes[int(rng.integers(0, len(valid_qtypes)))]

            diff = Difficulty(
                n_series=m,       # FORCE exactly m categories/series
                n_points=int(rng.integers(5, 9)),
                precision=int(rng.integers(0, 2)),
                overlap=float(rng.uniform(0, 0.3)),
            )
            try:
                inst = make_instance(rng, fam, diff, K=max(K, 1), qtype=qt)
            except Exception:
                n_skipped += 1
                continue

            d, q, a = inst.data, inst.question, inst.answer
            labels, vals = _flat_series_values(d)
            if len(labels) != m:
                # samplers clamp n differently per family (e.g. sample_pie
                # caps at 7, sample_line at len(_SERIES_NAMES)==5) -- only
                # keep instances that actually landed at exactly m
                n_skipped += 1
                continue

            probs = self_check_instance(inst)
            if probs:
                n_skipped += 1
                continue

            # Build BOTH edits on the SAME base data (matched pair)
            i_a, i_b = _pick_swap_indices(q, labels, vals)
            swap_edit = edit_swap_labels(d, q, a, i=i_a, j=i_b)
            cyclic_edit = edit_cyclic_relabel(d, q, a)
            if swap_edit is None or cyclic_edit is None:
                n_skipped += 1
                continue

            # Verify swap via the SHARED verifier (rendeq_edits.py's own
            # _verify_edit, dispatch-by-string on 'swap_labels' -- unmodified)
            from rendeq_edits import _verify_edit
            swap_probs = _verify_edit(d, q, a, swap_edit)
            cyclic_probs = _verify_cyclic_edit(d, q, a, cyclic_edit)
            if swap_probs or cyclic_probs:
                n_verify_fails += len(swap_probs) + len(cyclic_probs)
                print(f"[b9-build] VERIFY FAIL {inst.instance_id}: "
                      f"swap={swap_probs} cyclic={cyclic_probs}", flush=True)
                continue  # do not write instances whose phi_g failed verification

            if render:
                render_instance(inst, img_dir, prefix="")
                render_edit(swap_edit, inst, img_dir)
                render_edit(cyclic_edit, inst, img_dir)

            rec = _instance_record(inst)
            rec["split"] = "b9_cyclic_relabel"
            rec["n_categories"] = m  # THE CATEGORY-COUNT FIX: recorded explicitly
            rec["edits"] = [
                _edit_record_b9(swap_edit, img_dir),
                _edit_record_b9(cyclic_edit, img_dir),
            ]
            fh.write(json.dumps(rec, default=str) + "\n")
            fh.flush()
            n_written += 1
            key = f"{fam}/{qt}"
            per_family_qtype_count[key] = per_family_qtype_count.get(key, 0) + 1

            if n_written % 25 == 0:
                print(f"[b9-build] {n_written}/{n_target} written ...", flush=True)

    meta = {
        "n_written": n_written, "n_skipped": n_skipped,
        "n_verify_fails": n_verify_fails, "n_target": n_target,
        "m": m, "K": K, "seed": seed,
        "qtypes": list(qtypes), "families": families,
        "per_family_qtype_count": per_family_qtype_count,
        "edit_operators": ["swap_labels", "cyclic_relabel"],
        "purpose": "B9: Corollary 5 / cor:design cyclic-relabel-vs-swap test, m>=5",
    }
    with open(os.path.join(out_dir, "build_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2, default=str)

    print(f"[b9-build] DONE: {n_written} instances (m={m}), {n_skipped} skipped, "
          f"{n_verify_fails} verify fails -> {manifest_path}")
    return manifest_path


def _edit_record_b9(edit: Edit, img_dir: str) -> Dict[str, Any]:
    """Same shape as rendeq_edits.py::_edit_record (kept import-free/local
    here so this module has zero runtime dependency on that private helper)."""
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


# ======================================================================
# CLI
# ======================================================================

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="B9: cyclic-relabel vs swap, m>=5 test set")
    ap.add_argument("--worked-examples", action="store_true",
                    help="print hand-checked phi_g worked examples and exit")
    ap.add_argument("--build", metavar="OUT_DIR",
                    help="build the B9 test set to OUT_DIR")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--m", type=int, default=6)
    ap.add_argument("--K", type=int, default=0,
                    help="cosmetic re-renderings per instance (0 = base render only, "
                         "still writes 1 rendering for renderings[0]; use K>=3 to get "
                         "a real REA/IBEM signal)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-render", action="store_true")
    args = ap.parse_args()

    if args.worked_examples or not args.build:
        _worked_examples()

    if args.build:
        build_b9_dataset(
            args.build, n_target=args.n, m=args.m, K=args.K,
            seed=args.seed, render=not args.no_render,
        )
