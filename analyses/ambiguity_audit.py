"""Red-team audit (prompt 17), objection C1: question templates whose wording does not fix what is scored.
  grouped_bar extremum/comparison: text says 'highest value' / 'Which is larger', gold uses GROUP TOTALS; a reader can
     take the tallest single bar. Alternative reading = group holding the largest single bar (extremum), or the one of
     the two compared groups with the larger single bar (comparison).
  line comparison: text 'Which is larger: A or B', gold uses each series' LAST point. Alternative = larger series mean.
  log_axis trend_sign: text names a series 'log_axis' that does not exist (scored as last minus first category).
  stacked_bar: the stack height IS the total, so not ambiguous (reported for contrast).
An instance is AMBIGUOUS when the alternative reading differs from the gold (data only, no model answers), or always for
the log-axis trend question. Reports, per model: accuracy on ambiguous vs unambiguous items, how many wrong answers equal
the alternative reading, the share of IBEM they make up, and Table-1-style rates with ambiguous items removed.
Run from the release root with the rendequiv env."""
import json, sys
import numpy as np, pandas as pd
from collections import defaultdict
sys.path.insert(0, ".")
import rendeq_edits as RE
from rendequiv_score import answers_equal
MANS = {0: "rendeq_equiv_v1"} | {s: f"rendeq_equiv_v1_seed{s}" for s in range(1, 5)}
def regenerate(seed):                       # same rng stream as verify_edit_transforms.py / x2_out_of_class_errors.py
    rng = np.random.default_rng(seed); out = {}
    for fam in RE.PLOT_FAMILIES:
        cnt = att = 0
        while cnt < 50 and att < 250:
            att += 1
            diff = RE.Difficulty(n_series=int(rng.integers(3, 6)), n_points=int(rng.integers(5, 9)),
                                 precision=int(rng.integers(0, 2)),
                                 near_tie_gap=float(rng.choice([1.0, 2.0])) if rng.random() < 0.25 else None,
                                 overlap=float(rng.uniform(0, 0.5)))
            inst = RE.make_instance(rng, fam, diff, K=8)
            if RE.self_check_instance(inst): continue
            if not RE.build_edit_suite(inst.data, inst.question, inst.answer, rng): continue
            out[inst.instance_id] = inst; cnt += 1
    return out
def alt_reading(inst):
    d, q = inst.data, inst.question; fam, qt = d.family, q.qtype; v = np.asarray(d.values, float); L = list(d.labels)
    if fam == "grouped_bar" and qt == "extremum" and v.ndim == 2: return L[int(np.argmax(v.max(axis=1)))], "gb-extremum"
    if fam == "grouped_bar" and qt == "comparison" and v.ndim == 2:
        a, b = q.params.get("a"), q.params.get("b")
        if a is None: a, b = q.params.get("targets", [None, None])[:2]
        ia, ib = L.index(a), L.index(b); return (a if v[ia].max() >= v[ib].max() else b), "gb-comparison"
    if fam == "line" and qt == "comparison" and v.ndim == 2:
        a, b = q.params.get("a"), q.params.get("b")
        if a is None: a, b = q.params.get("targets", [None, None])[:2]
        ia, ib = L.index(a), L.index(b); return (a if v[ia].mean() >= v[ib].mean() else b), "line-comparison"
    if fam == "log_axis" and qt == "trend_sign": return None, "logaxis-trend"
    return None, None
MODELS = {"e1_qwen7b": (0, 1, 2), "qwen3b": (0, 1, 2, 3, 4), "internvl2": (0, 1, 2, 3, 4)}
INST = {}
for sd in range(5): INST.update({(sd, k): v for k, v in regenerate(sd).items()})
q0 = next(v for k, v in INST.items() if v.question.qtype == "comparison"); print("comparison params example:", q0.question.params)
for m, seeds in MODELS.items():
    d = pd.read_csv(f"results/{m}_per_seed.csv"); d = d[~((d.family == "pie") & (d.question_type == "value_read"))]
    base = {}
    for sd in seeds:
        for l in open(f"results/{m}_seed{sd}.jsonl"):
            r = json.loads(l); base.setdefault((sd, r["instance_id"]), r["base_parsed"])
    amb, kind, match = [], [], []
    for r in d.itertuples():
        inst = INST[(int(r.seed), r.template_id)]; alt, k = alt_reading(inst); gold = inst.answer.value
        is_amb = (k == "logaxis-trend") or (alt is not None and alt != gold)
        amb.append(is_amb); kind.append(k if is_amb else None)
        match.append(bool(is_amb and alt is not None and answers_equal(str(base[(int(r.seed), r.template_id)]), alt, "categorical")))
    d = d.assign(amb=amb, kind=kind, alt_match=match); ib = (d.rea >= .75) & (d.correct == 0)
    print(f"\n== {m}: N={len(d)}  ambiguous items {int(d.amb.sum())}  IBEM {int(ib.sum())}")
    for k, g in d[d.kind.notna()].groupby("kind"):
        print(f"   {k:16s} ambiguous {len(g):3d}: accuracy {g.correct.mean():.2f}; wrong answers equal to the alternative reading {int(g.alt_match.sum())}/{int((g.correct == 0).sum())}")
    for fam_q in (("grouped_bar", "extremum"), ("grouped_bar", "comparison"), ("line", "comparison")):
        g = d[(d.family == fam_q[0]) & (d.question_type == fam_q[1])]
        if len(g): print(f"   {fam_q}: accuracy unambiguous {g[~g.amb].correct.mean():.2f} (n={int((~g.amb).sum())}) vs ambiguous {g[g.amb].correct.mean():.2f} (n={int(g.amb.sum())})")
    print(f"   IBEM on ambiguous items {int((ib & d.amb).sum())}/{int(ib.sum())}; of which base answer = alternative reading {int((ib & d.alt_match).sum())}")
    noresid = ib & (d.ecs == 1)
    print(f"   IBEM with no residual {int(noresid.sum())}, of which ambiguous {int((noresid & d.amb).sum())}")
    for op in ("zoom", "swap_labels", "delete_max", "offset", "scale"):
        a = ib & (d[f"applies_{op}"] == 1); u = a & ~d.amb
        print(f"   {op:12s} IBEM all {int(d[a][f'resid_{op}'].sum())}/{int(a.sum())}   unambiguous {int(d[u][f'resid_{op}'].sum())}/{int(u.sum())}")
