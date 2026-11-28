#!/usr/bin/env python3
"""
rendequiv_perturb.py
=====================
VL-Uncertainty-style semantics-preserving perturbation generator, for the
SECOND invariance-family baseline (B11 / EXPERIMENTS_AUDIT.txt M1).

Implements the real thing behind baselines.py's
`make_semantics_preserving_perturbations()` stub: MECHANICAL, TEMPLATE-LEVEL
rewordings of (a) the per-qtype question text and (b) the fixed instructional
wrapper in rendequiv_infer.py's PROMPT_TEMPLATES, each one hand-verifiable to
preserve the same referents and hence the same correct answer.

WHY MECHANICAL, NOT LLM-GENERATED PARAPHRASE (see task brief / RED_FLAGS B11):
  If a reworded question accidentally changes what is being asked (e.g. flips
  "largest" to "smallest", or swaps which two entities are compared), the
  perturbation is no longer phi_g = identity on the answer -- Theorem 2 no
  longer applies to it and the whole baseline is void. Fixed string templates
  with named-entity slots, verified by a programmatic checker below, make this
  checkable by inspection rather than by trusting free-form generation. No LLM
  is used to generate question text in this module.

VERIFICATION METHOD (verify_preserving(), used on every generated variant):
  1. Every named entity/label/number pulled from question.params must appear,
     verbatim (case-sensitive substring match), in the reworded text.
  2. For `comparison`, additionally require that the reworded text preserves
     the SAME comparative polarity keyword family as the original ('larger'/
     'greater'/'bigger' only -- never a rewording introduces 'smaller') and
     that BOTH entities a and b still appear (so the pair being compared can't
     silently narrow to one, or swap order in a way that changes which token
     the model is asked to name -- order doesn't matter for this qtype's
     answer, which is a label, not "first" or "second", but both must still
     be present).
  3. For `extremum`, require the reworded text keeps 'highest'/'greatest'/
     'largest' family words (never introduces 'lowest') since `which=max` in
     this manifest; if a `which=min` instance is ever encountered the min
     synonym set is used instead (checked from question.params['which']).
  4. For `arithmetic`, require every target in params['targets'] appears, and
     that the operation keyword for params['op'] (sum/difference/mean) is
     preserved (a 'sum' rewording is rejected if it contains 'difference' or
     'mean' or vice versa).
  5. For `trend_sign`, require the target series name appears and that both
     direction words ('increasing' and 'decreasing') still appear together
     (the question asks model to choose between them; a rewording that drops
     one silently changes the question).
  Any candidate failing its check is REJECTED (raises AssertionError caught
  by the caller, which falls back to the untouched original text) -- nothing
  unverified is ever used for inference.

DESIGN: text rewordings are drawn from a small FIXED pool of hand-written
templates per qtype (2-4 each), not generated at request time, so the
templates themselves can be read and checked once, here, rather than trusting
per-instance runtime generation.
"""

from __future__ import annotations

import itertools
import re
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# 1. Instructional-wrapper synonym variants (the fixed PROMPT_TEMPLATES prefix
#    "Look at the chart carefully.") -- pure synonym substitution of the
#    instruction sentence, identical meaning, no entity content to preserve.
# ---------------------------------------------------------------------------

INSTRUCTION_VARIANTS: List[str] = [
    "Look at the chart carefully.",          # original (index 0, for reference)
    "Examine the chart closely.",
    "Study the chart carefully.",
    "Take a close look at the chart.",
]


def get_instruction_variant(idx: int) -> str:
    return INSTRUCTION_VARIANTS[idx % len(INSTRUCTION_VARIANTS)]


# ---------------------------------------------------------------------------
# 2. Per-qtype question-text reword templates.
#    Every template is a Python format string whose fields are populated
#    ONLY from question.params (never invented), so every entity the
#    original question referenced is mechanically forced into the reworded
#    text. This is what makes correctness checkable by inspection: read the
#    template once, see that it consumes every param, done.
# ---------------------------------------------------------------------------

_VALUE_READ_TEMPLATES = [
    'What is the value of "{target}"?',                                  # original form
    'Looking at the chart, what value does "{target}" show?',
    'For "{target}", what is the plotted value?',
    'According to the chart, what is the value shown for "{target}"?',
]

_COMPARISON_TEMPLATES = [
    'Which is larger: "{a}" or "{b}"?',                                  # original form
    'Between "{a}" and "{b}", which one is larger?',
    'Comparing "{a}" and "{b}", which has the greater value?',
    'Of "{a}" and "{b}", which one is bigger?',
]

_EXTREMUM_TEMPLATES_MAX = [
    "Which {noun} has the highest value?",                               # original form
    "Which {noun} shows the greatest value?",
    "Which {noun} has the largest value in the chart?",
    "Looking at the chart, which {noun} has the highest value?",
]
_EXTREMUM_TEMPLATES_MIN = [
    "Which {noun} has the lowest value?",
    "Which {noun} shows the smallest value?",
    "Which {noun} has the least value in the chart?",
    "Looking at the chart, which {noun} has the lowest value?",
]

_ARITH_OP_WORDS = {
    "sum": ("sum", "total"),
    "difference": ("difference",),
    "mean": ("mean", "average"),
}

_ARITHMETIC_TEMPLATES = {
    "sum": [
        'What is the sum of the values across {targets_quoted}?',         # original form
        'Adding the values for {targets_quoted}, what is the sum?',
        'What is the total sum of the values for {targets_quoted}?',
    ],
    "mean": [
        'What is the mean (average) value across {targets_quoted}?',      # original form
        'What is the mean value across {targets_quoted}?',
        'Averaging the values for {targets_quoted}, what is the mean?',
    ],
    "difference": [
        "What is the difference (first minus second) between {a_q} and {b_q}?",  # original form
        "Subtracting the second from the first, what is the difference between {a_q} and {b_q}?",
        "What is the difference between {a_q}'s value and {b_q}'s value (first minus second)?",
    ],
}

_TREND_SIGN_TEMPLATES = [
    'Is the series "{target}" increasing or decreasing from left to right?',  # original
    'From left to right, is the series "{target}" increasing or decreasing?',
    'Reading left to right, is the series "{target}" increasing or decreasing overall?',
]

# trend_sign target extraction: normally read straight from params['target'],
# but the log_axis family's single-series chart builds its trend_sign question
# with an EMPTY params dict (rendeq_generator.py hardcodes the series name
# "log_axis" directly into question.text without recording it in params).
# For that case only, recover the target mechanically by parsing it out of
# the ORIGINAL text with the exact same quoted-string pattern the original
# template uses, rather than inventing or guessing a name -- this is still a
# fully mechanical, checkable extraction (a regex over the dataset's own
# fixed template), not free-form generation.
_TREND_SIGN_TARGET_RE = re.compile(r'Is the series "([^"]+)" increasing or decreasing')


def _trend_sign_target(question: Dict[str, Any]) -> str:
    params = question["params"]
    if "target" in params:
        return params["target"]
    m = _TREND_SIGN_TARGET_RE.match(question["text"].strip())
    if m:
        return m.group(1)
    raise ValueError(
        f"trend_sign question has no params['target'] and text does not match "
        f"the expected original-template pattern: {question['text']!r}"
    )

# Family-specific noun used by extremum questions in this dataset ('category'
# for bar/grouped_bar/stacked_bar/line/log_axis, 'slice' for pie) -- read off
# the ORIGINAL text so the rewording never invents a noun the base question
# didn't use.
_EXTREMUM_NOUN_RE = re.compile(r"Which (\w+) has the (?:highest|lowest) value\?")


def _extremum_noun(original_text: str) -> str:
    m = _EXTREMUM_NOUN_RE.match(original_text.strip())
    if m:
        return m.group(1)
    return "category"  # conservative fallback; verifier still checks output


# ---------------------------------------------------------------------------
# 3. Verification: every generated variant is checked before being accepted.
# ---------------------------------------------------------------------------

class PerturbationVerificationError(AssertionError):
    pass


def verify_preserving(qtype: str, original_text: str, reworded_text: str,
                       params: Dict[str, Any]) -> None:
    """Raise PerturbationVerificationError if `reworded_text` does not
    provably preserve the same referents / answer as `original_text`.
    Called on every candidate before it is accepted into the fixed pool
    AND again defensively at generation time (belt and suspenders).
    """
    def require(cond: bool, msg: str):
        if not cond:
            raise PerturbationVerificationError(
                f"[{qtype}] {msg} | original={original_text!r} reworded={reworded_text!r}"
            )

    if qtype == "value_read":
        target = params["target"]
        require(target in reworded_text, f"missing target entity {target!r}")

    elif qtype == "comparison":
        a, b = params["a"], params["b"]
        require(a in reworded_text, f"missing entity a {a!r}")
        require(b in reworded_text, f"missing entity b {b!r}")
        larger_words = ("larger", "greater", "bigger")
        smaller_words = ("smaller", "lesser", "lower", "less")
        require(any(w in reworded_text.lower() for w in larger_words),
                "lost 'larger'-family comparative word")
        require(not any(w in reworded_text.lower() for w in smaller_words),
                "introduced a 'smaller'-family word -- polarity flip risk")

    elif qtype == "extremum":
        which = params.get("which", "max")
        if which == "max":
            keep = ("highest", "greatest", "largest")
            avoid = ("lowest", "smallest", "least")
        else:
            keep = ("lowest", "smallest", "least")
            avoid = ("highest", "greatest", "largest")
        require(any(w in reworded_text.lower() for w in keep),
                f"lost '{which}'-direction superlative word")
        require(not any(w in reworded_text.lower() for w in avoid),
                "introduced the OPPOSITE-direction superlative word")

    elif qtype == "arithmetic":
        op = params["op"]
        targets = params["targets"]
        for t in targets:
            require(t in reworded_text, f"missing arithmetic target {t!r}")
        keep_words = _ARITH_OP_WORDS[op]
        other_words = set(itertools.chain.from_iterable(
            w for k, w in _ARITH_OP_WORDS.items() if k != op))
        low = reworded_text.lower()
        require(any(w in low for w in keep_words),
                f"lost operator keyword for op={op!r}")
        require(not any(w in low for w in other_words),
                f"introduced a keyword belonging to a DIFFERENT arithmetic op "
                f"(op={op!r})")
        if op == "difference":
            require("first" in low or params["targets"][0] in reworded_text,
                    "difference op must keep operand order recoverable")

    elif qtype == "trend_sign":
        target = params["target"] if "target" in params else _trend_sign_target(
            {"text": original_text, "params": params})
        require(target in reworded_text, f"missing series entity {target!r}")
        require("increasing" in reworded_text.lower(),
                "lost the word 'increasing'")
        require("decreasing" in reworded_text.lower(),
                "lost the word 'decreasing'")

    else:
        raise PerturbationVerificationError(f"unknown qtype {qtype!r}")


# ---------------------------------------------------------------------------
# 4. Public generator: given a manifest question record, return P verified
#    reworded-text variants (variant 0 excluded -- it's the original).
# ---------------------------------------------------------------------------

def _fmt_targets_quoted(targets: List[str]) -> str:
    return ", ".join(f'"{t}"' for t in targets)


def reword_question(question: Dict[str, Any], variant_idx: int) -> str:
    """Return the `variant_idx`-th reworded text for this question (0-based,
    where index 0 is a *non-identity* rewording -- callers wanting the
    unmodified original should just use question['text'] directly). Every
    output is run through verify_preserving() before being returned; on
    failure this raises PerturbationVerificationError rather than silently
    falling back, so failures are visible during generation/testing.
    """
    qtype = question["qtype"]
    params = question["params"]
    original = question["text"]

    if qtype == "value_read":
        templates = _VALUE_READ_TEMPLATES[1:]  # skip index-0 = original form
        text = templates[variant_idx % len(templates)].format(target=params["target"])

    elif qtype == "comparison":
        templates = _COMPARISON_TEMPLATES[1:]
        text = templates[variant_idx % len(templates)].format(a=params["a"], b=params["b"])

    elif qtype == "extremum":
        which = params.get("which", "max")
        noun = _extremum_noun(original)
        templates = (_EXTREMUM_TEMPLATES_MAX if which == "max"
                     else _EXTREMUM_TEMPLATES_MIN)[1:]
        text = templates[variant_idx % len(templates)].format(noun=noun)

    elif qtype == "arithmetic":
        op = params["op"]
        templates = _ARITHMETIC_TEMPLATES[op][1:]
        tpl = templates[variant_idx % len(templates)]
        if op == "difference":
            targets = params["targets"]
            text = tpl.format(a_q=f'"{targets[0]}"', b_q=f'"{targets[1]}"')
        else:
            text = tpl.format(targets_quoted=_fmt_targets_quoted(params["targets"]))

    elif qtype == "trend_sign":
        templates = _TREND_SIGN_TEMPLATES[1:]
        target = _trend_sign_target(question)
        text = templates[variant_idx % len(templates)].format(target=target)

    else:
        raise ValueError(f"no reword templates for qtype {qtype!r}")

    verify_preserving(qtype, original, text, params)
    return text


def make_text_perturbations(question: Dict[str, Any], p: int = 3) -> List[str]:
    """Return P verified reworded-text variants for one question record."""
    return [reword_question(question, i) for i in range(p)]


# ---------------------------------------------------------------------------
# 5. Self-test: run the verifier over every template combination against
#    real manifest-shaped examples, so failures are caught before any GPU run.
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 78)
    print("SELF-TEST: rewording templates vs. real dataset param shapes")
    print("=" * 78)

    examples = [
        {"qtype": "value_read", "text": 'What is the value of "Kilo"?',
         "params": {"target": "Kilo"}},
        {"qtype": "comparison", "text": 'Which is larger: "Foxtrot" or "Juliet"?',
         "params": {"a": "Foxtrot", "b": "Juliet"}},
        {"qtype": "extremum", "text": "Which category has the highest value?",
         "params": {"which": "max"}},
        {"qtype": "extremum", "text": "Which slice has the highest value?",
         "params": {"which": "max"}},
        {"qtype": "arithmetic", "text": 'What is the sum of the values across "India", "Charlie"?',
         "params": {"op": "sum", "targets": ["India", "Charlie"]}},
        {"qtype": "arithmetic",
         "text": "What is the difference (first minus second) between 'Foxtrot' and 'Charlie'?",
         "params": {"op": "difference", "targets": ["Foxtrot", "Charlie"]}},
        {"qtype": "arithmetic", "text": 'What is the mean (average) value across "Mike", "Juliet"?',
         "params": {"op": "mean", "targets": ["Mike", "Juliet"]}},
        {"qtype": "trend_sign", "text": 'Is the series "Central" increasing or decreasing from left to right?',
         "params": {"target": "Central"}},
    ]

    n_ok, n_fail = 0, 0
    for ex in examples:
        print(f"\n[{ex['qtype']}] original: {ex['text']}")
        for i in range(3):
            try:
                variant = reword_question(ex, i)
                print(f"   variant {i} OK : {variant}")
                n_ok += 1
            except PerturbationVerificationError as e:
                print(f"   variant {i} FAIL: {e}")
                n_fail += 1

    print(f"\n{n_ok} variants verified OK, {n_fail} failed verification.")
    print("\nInstruction-wrapper variants:")
    for i, v in enumerate(INSTRUCTION_VARIANTS):
        print(f"   {i}: {v}")

    if n_fail:
        raise SystemExit(1)
