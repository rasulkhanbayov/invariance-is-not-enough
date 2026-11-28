"""Integrity audit (prompt 15): the ChartQA pilots applied phi(a) = 2a (scale) and phi(a) = a + delta (offset) to every
numeric question, but many ChartQA questions do not transform that way. Classification by QUESTION TEXT ONLY:
  COUNT   counts chart elements or items over a threshold (doubling the data does not double a count)
  RATIO   a ratio of plotted values (invariant under x2, not shifted by delta)
  YEAR    the answer is a year or axis position (also scored with a 5% RELATIVE tolerance, so any year within ~100 of
          the truth counts as correct)
  THRESH  a sum over items selected by a threshold (the selection changes under the edit)
  UNCLEAR the question text does not say what is computed
  SUM     a sum of k values: doubles under x2 (scale-valid) but shifts by k*delta (offset-invalid)
  DIFF    a difference: doubles under x2 (scale-valid), unchanged by an offset (offset-invalid)
Everything else is a single plotted value, a max/min, a mean or a median: valid for both edits.
Scale-valid = not COUNT/RATIO/YEAR/THRESH/UNCLEAR. Offset-valid = scale-valid minus SUM and DIFF.
Step 1 reproduces the paper's numbers on the full scored set; step 2 recomputes them on the valid sets.
Run from the release root with the rendequiv env."""
import json, sys
import numpy as np
from scipy.stats import binomtest
sys.path.insert(0, ".")
from rendequiv_metrics import auroc
COUNT = {18, 38, 306, 308, 387, 438, 521, 544, 634, 678, 1152, 1206}
RATIO = {49, 107, 135, 345, 815, 1085, 1237}
YEAR = {359, 668, 712, 752, 856, 876, 1194, 1742, 1914, 2075, 2146, 2148, 2362, 2384}
THRESH, UNCLEAR = {199}, {852}
SUM = {443, 534, 605, 939, 1033, 1077, 1153}
DIFF = {103, 111, 179, 221, 459, 551, 695, 735, 751, 785, 823, 903, 961, 1175, 1205, 1215, 2307}
BAD = COUNT | RATIO | YEAR | THRESH | UNCLEAR
def load(f): return [r for r in map(json.loads, open(f)) if r.get("status") == "ok"]
S, O = load("results/chartqa_pilot_n300.jsonl"), load("results/chartqa_pilot_offset_n300.jsonl")
def stats(rows, tag):
    out = {}
    for m in ("gpt-4o", "claude-sonnet-4"):
        R = [r for r in rows if r["model"] == m]
        acc = [r["correct_base"] for r in R if r["correct_base"] is not None]
        E = [r for r in R if r["ecs"] is not None]
        both = [r for r in E if r["correct_base"] is not None]
        inc = [r for r in both if r["ecs"] == 0]; con = [r for r in both if r["ecs"] == 1]
        c = np.array([int(r["correct_base"]) for r in both]); e = np.array([r["ecs"] for r in both], float)
        lp = [(r["base_mean_logprob"], int(r["correct_base"])) for r in both if r.get("base_mean_logprob") is not None]
        a_lp = auroc(np.array([x for x, _ in lp]), np.array([y for _, y in lp])) if len(lp) > 20 else float("nan")
        out[m] = dict(n_q=len({r["chartqa_index"] for r in R}), acc=np.mean(acc), n_acc=len(acc), inc=np.mean([r["ecs"] == 0 for r in E]),
                      n_ecs=len(E), k_inc=sum(r["ecs"] == 0 for r in E), err_inc=1 - np.mean([r["correct_base"] for r in inc]), n_inc=len(inc),
                      err_con=1 - np.mean([r["correct_base"] for r in con]), n_con=len(con), auroc=auroc(e, c), auroc_lp=a_lp)
        o = out[m]
        print(f"{tag:22s} {m:16s} questions {o['n_q']:3d} | acc {100*o['acc']:.1f}% (n={o['n_acc']}) | inconsistent {o['k_inc']}/{o['n_ecs']} = {100*o['inc']:.1f}% "
              f"| wrong among inconsistent {100*o['err_inc']:.1f}% (n={o['n_inc']}) vs consistent {100*o['err_con']:.1f}% (n={o['n_con']}) "
              f"| AUROC ECS {o['auroc']:.3f} logprob {o['auroc_lp']:.3f}")
    return out
def mcnemar(sv, ov, tag):
    for m in ("gpt-4o", "claude-sonnet-4"):
        a = {r["chartqa_index"]: r["ecs"] for r in sv if r["model"] == m and r["ecs"] is not None}
        b = {r["chartqa_index"]: r["ecs"] for r in ov if r["model"] == m and r["ecs"] is not None}
        sh = sorted(set(a) & set(b)); n01 = sum(a[i] == 1 and b[i] == 0 for i in sh); n10 = sum(a[i] == 0 and b[i] == 1 for i in sh)
        p = binomtest(n01, n01 + n10, .5).pvalue if n01 + n10 else 1.0
        print(f"{tag:22s} {m:16s} McNemar on {len(sh)} shared charts: scale-only {n10}, offset-only {n01}, exact p={p:.2f}")
print("== step 1: as in the paper (every scored question)")
stats(S, "scale, all"); stats(O, "offset, all"); mcnemar(S, O, "scale vs offset, all")
print("\n== excluded questions in the scale pilot:", {k: sorted(i for i in v if i in {r['chartqa_index'] for r in S}) for k, v in
      dict(COUNT=COUNT, RATIO=RATIO, YEAR=YEAR, THRESH=THRESH, UNCLEAR=UNCLEAR).items()})
SV = [r for r in S if r["chartqa_index"] not in BAD]; OV = [r for r in O if r["chartqa_index"] not in BAD | SUM | DIFF]
print("\n== step 2: valid questions only")
stats(SV, "scale, valid"); stats(OV, "offset, valid"); mcnemar(SV, OV, "scale vs offset, valid")
# step 3: Fisher test of 'inconsistent answers are wrong more often' on the valid scale set (paper Sec. 6)
from scipy.stats import fisher_exact
for m in ("gpt-4o", "claude-sonnet-4"):
    B = [r for r in SV if r["model"] == m and r["ecs"] is not None and r["correct_base"] is not None]
    wi = sum(1 for r in B if r["ecs"] == 0 and not r["correct_base"]); ni = sum(1 for r in B if r["ecs"] == 0)
    wc = sum(1 for r in B if r["ecs"] == 1 and not r["correct_base"]); nc = sum(1 for r in B if r["ecs"] == 1)
    print(f"step 3 Fisher (wrong | inconsistent vs consistent), scale valid, {m}: {wi}/{ni} vs {wc}/{nc}, p={fisher_exact([[wi, ni-wi],[wc, nc-wc]])[1]:.4f}")
# step 4: composition of the offset pilot's excluded questions
Oq = {r["chartqa_index"] for r in O}
print("step 4 offset pilot composition:", len(Oq), "questions; excluded BAD", sorted(Oq & BAD), "SUM", sorted(Oq & SUM),
      "DIFF (missed by keyword filter)", sorted(Oq & DIFF), "-> valid", len(Oq - BAD - SUM - DIFF))
