"""Paper-number check: every number printed in paper/main.tex must appear in
an analysis output, allowing percent <-> proportion and rounding. Unmatched numbers are listed with context for review.
Small integers (<= 12), years and obvious constants are skipped. Run from the repository root:  python analyses/check_paper_numbers.py"""
import re, glob, sys
from collections import defaultdict
A = "analyses/"
outs = [f for f in glob.glob(A + "*_output.txt") if "noamb" in f or any(k in f for k in (
    "redteam", "chartqa_scope", "ambiguity", "cyclic_and_chartqa", "theory_checks", "theory_threshold", "verify_edit",
    "table2_rematch", "exclude_pie", "pie_valueread", "nopie_all_numbers_output", "fig_audit", "method_audit_numbers_output",
    "analyze_gpu_runs_output", "integrity", "persistence_test", "sonnet5"))]
outs += ["results/chartqa_pilot_n300_summary.json", "results/chartqa_pilot_offset_n300_summary.json"]
reg = set()
for f in outs:
    for tok in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", open(f, errors="ignore").read()):
        try: reg.add(float(tok))
        except ValueError: pass
def found(x, dec):
    cands = {x, x / 100, x * 100}
    for c in cands:
        for y in (c,):
            # match any registry value that rounds to the printed value at its precision
            tol = 0.5 * 10 ** (-dec) * (1 if c == x else (0.01 if c == x / 100 else 100)) + 1e-12
            if any(abs(r - c) <= tol for r in reg_sorted_near(c)): return True
    return False
import bisect
RS = sorted(reg)
def reg_sorted_near(c, w=None):
    i = bisect.bisect_left(RS, c - 1); j = bisect.bisect_right(RS, c + 1); return RS[i:j]
def scan(path, start_marker=None):
    s = open(path, encoding="utf-8").read()
    if start_marker: s = s[s.index(start_marker):]
    s = re.sub(r"%[^\n]*", "", s)
    bad = []
    for m in re.finditer(r"(?<![\w.\\{])(-?\d+(?:\{,\}\d{3})?(?:\.\d+)?)(?:\\times10\^\{(-?\d+)\})?", s):
        raw = m.group(1).replace("{,}", ""); x = float(raw); dec = len(raw.split(".")[1]) if "." in raw else 0
        if m.group(2): x = x * 10 ** int(m.group(2)); dec = 99
        if dec == 0 and abs(x) <= 12: continue
        if 1990 <= x <= 2031 and dec == 0: continue
        ctx = s[max(0, m.start() - 55):m.end() + 25].replace("\n", " ")
        if any(k in ctx for k in ("table-format", "tabcolsep", "cilen", "addlinespace", "includegraphics", "width=", "\\ci{", "Stealth", "scale=0", "at (", "font=", "pos=", "pages", "doi", "eprint", "Volume", "arXiv:")): continue
        if dec == 99:
            ok = any(abs(r - x) <= abs(x) * 0.06 for r in RS if r != 0 and abs(r) < 1e-3)
        else:
            ok = found(x, dec)
        if not ok: bad.append((raw, ctx))
    return bad
path = "paper/main.tex"
b = scan(path, r"\begin{abstract}")
print(f"\n== {path}: {len(b)} numbers not found in any output")
for raw, ctx in b: print(f"   {raw:>10} | ...{ctx}...")
