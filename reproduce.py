"""Checks that this repository reproduces itself. Copies the repository to a temporary folder, reruns every analysis
script, the figure scripts, the exclusion rules and the chart-data export there, and compares each result byte for byte
with the stored file. The checked-in files are never modified.

Run from the repository root after  pip install -r requirements-analysis.txt :
    python reproduce.py            # all checks, in parallel (about 10 minutes on a multi-core machine)
    python reproduce.py --list     # print the commands without running them
Exit status 0 means every check passed."""
import concurrent.futures as cf, os, shutil, subprocess, sys, tempfile, time

PY = sys.executable
A = "analyses"
ON = {"REND_EXCLUDE_AMBIGUOUS": "1"}            # the paper's population (Appendix B)
OFF = {}                                         # the population before the template exclusion

# (stored output, [(header line or None, argv)], environment). Each output is the script's full standard output.
JOBS = []
for name, args in [("nopie_all_numbers", ["."]), ("method_audit_numbers", ["."]), ("math_verification_checks", []),
                   ("claim_evidence_checks", []), ("adversarial_within_type", []), ("adversarial_checks", []),
                   ("x1_tolerance_sweep", []), ("x2_out_of_class_errors", []), ("table_audit", []),
                   ("analyze_gpu_runs", []), ("theory_threshold_gap", [])]:
    JOBS.append((f"{A}/{name}_noamb_output.txt", [(None, [f"{A}/{name}.py", *args])], ON))
    JOBS.append((f"{A}/{name}_output.txt", [(None, [f"{A}/{name}.py", *args])], OFF))
for name in ("redteam_numbers", "redteam_numbers2"):
    JOBS.append((f"{A}/{name}_output.txt", [(None, [f"{A}/{name}.py"])], ON))
for name, args in [("integrity_checks", []), ("ambiguity_audit", []), ("chartqa_scope_audit", []), ("theory_checks", []),
                   ("affine_repair", ["."]), ("persistence_test", ["."]), ("pie_valueread_check", ["."]),
                   ("exclude_pie_valueread", ["."]), ("table2_rematch", ["."]), ("cyclic_and_chartqa_checks", ["."]),
                   ("opcheck", [".", "results"])]:
    JOBS.append((f"{A}/{name}_output.txt", [(None, [f"{A}/{name}.py", *args])], OFF))
S5 = [f"{A}/sonnet5_split.py", ".", "rendeq_equiv_v1/manifest.jsonl", "results/claudesonnet5_seed0.jsonl"]
JOBS.append((f"{A}/sonnet5_split_output.txt", [(None, S5)], OFF))
JOBS.append((f"{A}/sonnet5_split_no_pie_valueread_output.txt", [(None, S5 + ["--exclude-pie-valueread"])], OFF))
JOBS.append((f"{A}/verify_edit_transforms_output.txt",
             [(f"== seed {s}", [f"{A}/verify_edit_transforms.py", ".", str(s)]) for s in range(5)], OFF))
JOBS.append((f"{A}/check_paper_numbers_output.txt", [(None, [f"{A}/check_paper_numbers.py"])], OFF))
# figure scripts: run one after the other (they share figures/); SOURCE_DATE_EPOCH makes the PDFs byte-stable
FIG = [(f"{A}/make_figures_v2_noamb_output.txt", "figure_scripts/make_figures_v2.py"),
       (f"{A}/fig_audit_noamb_output.txt", "figure_scripts/fig_audit.py")]
PAPER_FIGS = ["fig_teaser_split", "fig_teaser_pipeline", "fig_signal_bars_nopie", "fig_pr_curves_nopie", "fig_threshold_prf_nopie"]


def env_for(extra):
    e = {k: v for k, v in os.environ.items() if k != "REND_EXCLUDE_AMBIGUOUS"}
    e.update(extra); e["SOURCE_DATE_EPOCH"] = "0"; e["MPLBACKEND"] = "Agg"
    return e


def run(argv, cwd, extra):
    r = subprocess.run([PY, *argv], cwd=cwd, env=env_for(extra), capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(argv)} exited {r.returncode}: {r.stderr.strip()[-800:]}")
    return r.stdout


def first_diff(a, b):
    la, lb = a.splitlines(), b.splitlines()
    for i, (x, y) in enumerate(zip(la, lb)):
        if x != y: return f"line {i + 1}: stored {y[:110]!r} | rerun {x[:110]!r}"
    return f"length differs: stored {len(lb)} lines, rerun {len(la)} lines"


def same_file(p, q):
    with open(p, "rb") as f, open(q, "rb") as g: return f.read() == g.read()


def main():
    repo = os.path.dirname(os.path.abspath(__file__))
    if "--list" in sys.argv:
        for out, steps, extra in JOBS:
            for head, argv in steps:
                print(" ".join(f"{k}={v}" for k, v in extra.items()), "python", " ".join(argv), "  >", out)
        for out, script in FIG: print("REND_EXCLUDE_AMBIGUOUS=1 SOURCE_DATE_EPOCH=0 python", script, "  >", out)
        print("python analyses/exclusions.py  (rebuilds analyses/ambiguous_items.json)")
        print("python analyses/export_chart_data.py  (rebuilds data/chart_data/)")
        return 0
    t0 = time.time(); results = []
    with tempfile.TemporaryDirectory() as tmp:
        work = os.path.join(tmp, "repo")
        shutil.copytree(repo, work, ignore=shutil.ignore_patterns(".git", "__pycache__", "figures"))
        os.makedirs(os.path.join(work, "figures"))

        # 1. data that other scripts read: rebuild them first, from the generator alone
        os.remove(os.path.join(work, A, "ambiguous_items.json"))
        run([f"{A}/exclusions.py"], work, OFF)
        results.append((f"{A}/ambiguous_items.json", same_file(os.path.join(work, A, "ambiguous_items.json"),
                                                                os.path.join(repo, A, "ambiguous_items.json")), ""))
        shutil.rmtree(os.path.join(work, "data", "chart_data"))
        run([f"{A}/export_chart_data.py"], work, OFF)
        for f in sorted(os.listdir(os.path.join(repo, "data", "chart_data"))):
            results.append((f"data/chart_data/{f}", same_file(os.path.join(work, "data", "chart_data", f),
                                                              os.path.join(repo, "data", "chart_data", f)), ""))

        # 2. every analysis output, in parallel
        def job(item):
            out, steps, extra = item
            try:
                text = "".join(((head + "\n") if head else "") + run(argv, work, extra) for head, argv in steps)
            except RuntimeError as e:
                return out, False, str(e)
            stored = open(os.path.join(repo, out), encoding="utf-8").read()
            return out, text == stored, "" if text == stored else first_diff(text, stored)
        with cf.ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as ex:
            results += list(ex.map(job, JOBS))

        # 3. figures: script output and the five figures used by the paper
        for out, script in FIG:
            try:
                text = run([script], work, ON)
                stored = open(os.path.join(repo, out), encoding="utf-8").read()
                results.append((out, text == stored, "" if text == stored else first_diff(text, stored)))
            except RuntimeError as e:
                results.append((out, False, str(e)))
        for f in PAPER_FIGS:
            new = os.path.join(work, "figures", f + ".pdf")
            results.append((f"paper/figures/{f}.pdf", os.path.exists(new) and same_file(new, os.path.join(repo, "paper", "figures", f + ".pdf")), ""))

    bad = [r for r in results if not r[1]]
    for name, ok, why in results:
        print(f"{'ok  ' if ok else 'FAIL'}  {name}" + (f"   {why}" if why else ""))
    print(f"\n{len(results) - len(bad)} of {len(results)} checks reproduce exactly ({time.time() - t0:.0f} s).")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
