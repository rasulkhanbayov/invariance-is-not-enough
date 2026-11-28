"""Population filter shared by every analysis (prompt 17, red-team objection C1).
Always dropped: pie value read-offs (scored against raw values the chart never prints; App. B).
Dropped when REND_EXCLUDE_AMBIGUOUS=1: items whose question text does not fix the scored quantity, decided from the chart
data and question alone (never from model answers), listed in ambiguous_items.json by build():
  R1 grouped_bar extremum ('Which category has the highest value?', scored on group totals): ambiguous when the group
     with the largest total does not hold the tallest single bar.
  R2 grouped_bar comparison ('Which is larger: A or B?', totals): ambiguous when the larger total and the taller single
     bar belong to different groups.
  R3 grouped_bar arithmetic, mean or difference ('the mean value across A, B', totals): always ambiguous (a mean or a
     difference over bars differs from one over group totals; for sums the two readings agree, so sums are kept).
  R4 line comparison ('Which is larger: A or B?', scored on the last point): ambiguous when the series with the larger last
     point does not have the larger mean.
  R5 line trend ('increasing or decreasing from left to right', scored on last minus first): ambiguous when that sign
     differs from the sign of the least-squares slope.
  R6 log_axis trend ('Is the series "log_axis" increasing...'): always (names a series that does not exist).
  R7 pie extremum/comparison: ambiguous when the relevant slices print the same rounded percentage.
Usage in scripts:  from exclusions import drop, skip   ->  d = drop(d);  if skip(seed, iid, family, qtype, params): continue"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); CACHE = os.path.join(HERE, "ambiguous_items.json")
ON = os.environ.get("REND_EXCLUDE_AMBIGUOUS") == "1"
_AMB = json.load(open(CACHE)) if (ON and os.path.exists(CACHE)) else {}
def _key(seed, iid): return f"{int(seed)}|{iid}"
def is_ambiguous(seed, iid, family=None, qtype=None, params=None):
    if not ON: return False
    if _key(seed, iid) in _AMB: return True
    # R3 and R6 need no data, so they also cover seeds outside the cache (the pre-registered power seeds 5-28)
    fam = family or iid.split("_" + (qtype or ""))[0]
    if qtype == "trend_sign" and iid.startswith("log_axis"): return True
    if iid.startswith("grouped_bar_arithmetic") and params is not None and params.get("op") in ("mean", "difference"): return True
    return False
def drop(d):
    """Drop pie value read-offs always, and ambiguous items when switched on (needs seed and template_id columns)."""
    d = d[~((d.family == "pie") & (d.question_type == "value_read"))]
    if ON: d = d[[not is_ambiguous(s, t, f, q) for s, t, f, q in zip(d.seed, d.template_id, d.family, d.question_type)]]
    return d.reset_index(drop=True)
def skip(seed, iid, family=None, qtype=None, params=None):
    if iid.startswith("pie_value_read") or (family == "pie" and qtype == "value_read"): return True
    return is_ambiguous(seed, iid, family, qtype, params)

def _rule(inst):
    d, q = inst.data, inst.question; fam, qt = d.family, q.qtype; v = np.asarray(d.values, float); L = list(d.labels)
    a, b = q.params.get("a"), q.params.get("b")
    if fam == "grouped_bar" and qt == "extremum": return "R1" if L[int(np.argmax(v.sum(1)))] != L[int(np.argmax(v.max(1)))] else None
    if fam == "grouped_bar" and qt == "comparison":
        ia, ib = L.index(a), L.index(b); return "R2" if (v[ia].sum() > v[ib].sum()) != (v[ia].max() > v[ib].max()) else None
    if fam == "grouped_bar" and qt == "arithmetic": return "R3" if q.params.get("op") in ("mean", "difference") else None
    if fam == "line" and qt == "comparison":
        ia, ib = L.index(a), L.index(b); return "R4" if (v[ia, -1] > v[ib, -1]) != (v[ia].mean() > v[ib].mean()) else None
    if fam == "line" and qt == "trend_sign":
        i = L.index(q.params.get("target")); y = v[i]; slope = np.polyfit(np.arange(len(y)), y, 1)[0]
        return "R5" if np.sign(y[-1] - y[0]) != np.sign(slope) else None
    if fam == "log_axis" and qt == "trend_sign": return "R6"
    if fam == "pie" and qt in ("extremum", "comparison"):
        sh = np.round(100 * v / v.sum()).astype(int)
        if qt == "extremum": top = np.sort(sh)[-2:]; return "R7" if top[0] == top[1] else None
        return "R7" if sh[L.index(a)] == sh[L.index(b)] else None
    return None
def build():
    sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, ".")
    import rendeq_edits as RE
    out = {}
    for seed in range(5):
        rng = np.random.default_rng(seed)
        for fam in RE.PLOT_FAMILIES:
            cnt = att = 0
            while cnt < 50 and att < 250:
                att += 1
                diff = RE.Difficulty(n_series=int(rng.integers(3, 6)), n_points=int(rng.integers(5, 9)), precision=int(rng.integers(0, 2)),
                                     near_tie_gap=float(rng.choice([1.0, 2.0])) if rng.random() < 0.25 else None, overlap=float(rng.uniform(0, 0.5)))
                inst = RE.make_instance(rng, fam, diff, K=8)
                if RE.self_check_instance(inst): continue
                if not RE.build_edit_suite(inst.data, inst.question, inst.answer, rng): continue
                cnt += 1; r = _rule(inst)
                if r: out[_key(seed, inst.instance_id)] = r
    json.dump(out, open(CACHE, "w"), indent=0, sort_keys=True); return out
if __name__ == "__main__":
    out = build(); from collections import Counter
    print("ambiguous items over data seeds 0-4:", len(out), dict(sorted(Counter(out.values()).items())))
