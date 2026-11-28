"""Publication figures for the TrustNLP 2027 version of the paper.

Style follows figures4papers (github.com/ChenLiu-1996/figures4papers): Helvetica-like sans
(Nimbus Sans), top/right spines off, frameless legends, blue = proposed method (ECS),
red = baseline, green = variant, grey = reference. Colours were checked with the dataviz
palette validator; the two borderline colour-blind pairs also differ by marker and dash.

Every plotted number is recomputed from the released data, and the script ASSERTS that the
recomputed values equal the numbers printed in the paper, so a figure cannot drift from the text.

Run from anywhere:
    python make_figures.py
Outputs: ../figures/fig_*.pdf (for LaTeX) and fig_*.png (preview).
"""
import json, re, sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GB = HERE.parent
RES = GB / "results"
AN = GB / "analyses"
OUT = HERE.parent / "figures"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(GB))
from rendequiv_metrics import clopper_pearson                       # noqa: E402
from rendequiv_score import load_manifest_gt, answers_equal         # noqa: E402

# ---------------------------------------------------------------- style
# One palette for the whole paper; each hue has one meaning (mirrored by \definecolor in main_styled.tex):
#   blue = ECS / ours, gray = REA / invariance / prior work, green = REA^ECS, violet = logprob,
#   red = error / inconsistency / flagged. Models are told apart by shades of the method color + markers.
PAL = {
    "ecs": "#3775BA", "logprob": "#9A4D8E", "comb": "#4E9A4E", "rea": "#767676", "bad": "#B64342",
    "qwen7b": "#0F4D92", "qwen3b": "#3775BA", "internvl2": "#7FA8D8",
    "rea_qwen7b": "#4D4D4D", "rea_qwen3b": "#767676", "rea_internvl2": "#A9A9A9",
    "ink": "#272727", "muted": "#4D4D4D", "rule": "#CFCECE", "band": "#F2F2F2",
}
MODELS = [("qwen7b", "e1_qwen7b", "Qwen2.5-VL-7B", "o"),
          ("qwen3b", "qwen3b", "Qwen2.5-VL-3B", "s"),
          ("internvl2", "internvl2", "InternVL2-8B", "D")]
plt.rcParams.update({
    "font.family": ["Nimbus Sans", "DejaVu Sans", "sans-serif"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.right": False, "axes.spines.top": False,
    "axes.linewidth": 0.9, "xtick.major.width": 0.9, "ytick.major.width": 0.9,
    "xtick.major.size": 3, "ytick.major.size": 3,
    "axes.edgecolor": PAL["ink"], "axes.labelcolor": PAL["ink"],
    "xtick.color": PAL["ink"], "ytick.color": PAL["ink"], "text.color": PAL["ink"],
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "lines.linewidth": 1.5, "lines.markersize": 4.5,
})
COL_W, TEXT_W = 3.25, 6.6   # inches; ACL column ~3.03in, text ~6.3in (included at \columnwidth / \textwidth)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", name)


def pct(ax, axis="x"):
    f = matplotlib.ticker.PercentFormatter(1.0, decimals=0)
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(f)


def load(csv):
    d = pd.read_csv(RES / f"{csv}_per_seed.csv")
    c = d.correct.values.astype(int)
    ibem = (d.rea.values >= 0.75) & (c == 0)
    return d, c, ibem


# ------------------------------------------------ Fig 1: detection by edit type (3 models)
EDITS = [("zoom", "Identity (zoom)", "none"), ("swap_labels", "Permutation (swap)", "~none"),
         ("delete_max", "Ordinal (delete max)", "partial"), ("offset", "Additive (offset)", "high"),
         ("scale", "Multiplicative (scale)", "high")]
PAPER_TABLE1 = {"zoom": (13, 97), "swap_labels": (2, 31), "delete_max": (4, 24),
                "offset": (48, 64), "scale": (57, 64)}


def fig_edit_types():
    fig, ax = plt.subplots(figsize=(COL_W, 2.35))
    ys = np.arange(len(EDITS))[::-1]
    ax.axhspan(ys[2] + 0.5, ys[0] + 0.55, color=PAL["band"], zorder=0, lw=0)
    for k, (key, csv, label, marker) in enumerate(MODELS):
        d, c, ibem = load(csv)
        for (op, _, _), y in zip(EDITS, ys):
            app = d[f"applies_{op}"].fillna(0).values == 1
            sel = ibem & app & ~d[f"resid_{op}"].isna().values
            n = int(sel.sum()); f = int((d[f"resid_{op}"].values[sel] == 1).sum())
            if key == "qwen7b":
                assert (f, n) == PAPER_TABLE1[op], (op, f, n)      # = Table 1 of the paper
            lo, hi = clopper_pearson(f, n)
            yy = y + (1 - k) * 0.24
            ax.plot([lo, hi], [yy, yy], color=PAL[key], lw=1.1, solid_capstyle="round", zorder=2)
            ax.plot(f / n, yy, marker=marker, color=PAL[key], mec="white", mew=0.6, ms=4.6,
                    ls="none", zorder=3, label=label if op == "zoom" else None)
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{lab}\n" + r"$\it{predicted:\ " + p.replace("~", r"\sim ") + "}$"
                        for _, lab, p in EDITS], linespacing=1.05)
    ax.set_xlim(0, 1); pct(ax); ax.set_ylim(-0.6, len(EDITS) - 0.4)
    ax.set_xlabel("Invariance-blind errors flagged by the edit (95% CI)")
    ax.tick_params(axis="y", length=0)
    ax.text(0.99, ys[0] + 0.42, "large centralizer", ha="right", va="top", fontsize=6.5,
            color=PAL["muted"], style="italic")
    ax.text(0.01, ys[3] - 0.42, "small centralizer", ha="left", va="bottom", fontsize=6.5,
            color=PAL["muted"], style="italic")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, handletextpad=0.3,
              columnspacing=1.0, borderaxespad=0.2)
    save(fig, "fig_edit_types")


# ------------------------------------------------ Fig 2: detection vs false-positive rate
def det_fpr_curve(s, c, ibem):
    pts = []
    for t in np.unique(s):
        fl = s <= t
        pts.append((fl[c == 1].mean(), fl[ibem].mean()))
    pts = sorted(set(pts))
    return np.array([(0.0, 0.0)] + pts)


def at_budget(s, c, ibem, b):
    best = None
    for t in np.unique(s):
        fl = s <= t; fpr = fl[c == 1].mean()
        if fpr <= b + 1e-12 and (best is None or fpr > best[0]):
            best = (fpr, fl[ibem].mean())
    return best


PAPER_BUDGETS = {  # (model, signal, budget) -> (detection, realized FPR), from Table 2 / its notes
    ("qwen7b", "ECS", .05): (.536, .043), ("qwen7b", "ECS", .15): (.711, .140),
    ("qwen7b", "logprob", .05): (.186, .049), ("qwen7b", "logprob", .15): (.258, .150),
    ("qwen3b", "ECS", .05): (.040, .014), ("qwen3b", "ECS", .15): (.582, .074),
    ("qwen3b", "logprob", .05): (.141, .049), ("qwen3b", "logprob", .15): (.288, .149),
    ("internvl2", "ECS", .05): (.062, .021), ("internvl2", "ECS", .15): (.637, .147),
    ("internvl2", "logprob", .05): (.094, .049), ("internvl2", "logprob", .15): (.219, .150),
}


def fig_det_fpr():
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_W, 2.05), sharey=True)
    for ax, (key, csv, label, _) in zip(axes, MODELS):
        d, c, ibem = load(csv)
        sig = {"ECS": d.ecs.values, "logprob": d.logprob.values,
               "REA$\\wedge$ECS": np.minimum(d.rea.values, d.ecs.values), "REA": d.rea.values}
        for b in (.05, .15):
            ax.axvline(b, color=PAL["rule"], lw=0.8, zorder=0)
            for name in ("ECS", "logprob"):
                fpr, det = at_budget(sig[name], c, ibem, b)
                exp = PAPER_BUDGETS[(key, name, b)]
                assert abs(det - exp[0]) < 6e-4 and abs(fpr - exp[1]) < 6e-4, (key, name, b, det, fpr)
        style = {"ECS": dict(color=PAL["ecs"], marker="o", ls="-", ms=3.6, zorder=4),
                 "logprob": dict(color=PAL["logprob"], ls="--", lw=1.3, zorder=3),
                 "REA$\\wedge$ECS": dict(color=PAL["comb"], ls="-.", lw=1.2, marker="^", ms=2.8, zorder=2),
                 "REA": dict(color=PAL["rea"], ls=":", lw=1.4, zorder=1)}
        for name, st in style.items():
            cur = det_fpr_curve(sig[name], c, ibem)
            ax.step(cur[:, 0], cur[:, 1], where="post", label=name, **st)
        ax.set_title(label, pad=3)
        ax.set_xlim(0, 0.30); ax.set_ylim(-0.02, 1.0); pct(ax, "x"); pct(ax, "y")
        ax.set_xlabel("False-positive rate on correct answers")
        ax.text(0.05, 0.985, " 5%", color=PAL["muted"], fontsize=6, va="top", ha="left")
        ax.text(0.15, 0.985, " 15%", color=PAL["muted"], fontsize=6, va="top", ha="left")
    axes[0].set_ylabel("Invariance-blind errors flagged")
    axes[0].text(0.29, 0.035, "REA: 0 by construction", ha="right", fontsize=6, color=PAL["rea"])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=4, columnspacing=1.6)
    fig.tight_layout(pad=0.4, w_pad=0.8)
    save(fig, "fig_det_fpr")


# ------------------------------------------------ Fig 3: how much of the error population one affine map explains
PAPER_PERSIST = {"qwen7b": (230, 93, 148), "qwen3b": (410, 163, 236), "internvl2": (480, 155, 226)}


def persistence_discrepancies(csv):
    seeds = {"e1_qwen7b": [0, 1, 2]}.get(csv, [0, 1, 2, 3, 4])
    disc = []
    for s in seeds:
        man = GB / ("rendeq_equiv_v1" + ("" if s == 0 else f"_seed{s}")) / "manifest.jsonl"
        gt = load_manifest_gt(str(man)); raw = {json.loads(l)["instance_id"]: json.loads(l) for l in open(man)}
        P, B = defaultdict(dict), {}
        for l in open(RES / f"{csv}_seed{s}.jsonl"):
            r = json.loads(l)
            if r.get("edit_operator"):
                P[r["instance_id"]][r["edit_operator"]] = r; B[r["instance_id"]] = r["base_parsed"]
        num = lambda x: (lambda v: v)(float(str(x).replace(",", ""))) if _isnum(x) else None
        for iid, by in P.items():
            g = gt.get(iid)
            if not g or g["answer_type"] != "numeric" or "scale" not in by or "offset" not in by:
                continue
            eds = {e["operator"]: e for e in raw[iid]["edits"]}
            if eds["scale"]["phi_type"] != "multiplicative" or eds["offset"]["phi_type"] != "additive":
                continue
            a = float(g["answer"]); y0, y1, y2 = num(B[iid]), num(by["scale"]["edit_parsed"]), num(by["offset"]["edit_parsed"])
            if None in (y0, y1, y2) or answers_equal(str(y0), str(a), "numeric"):
                continue
            cc = float(eds["scale"]["params"]["c"]); dd = float(eds["offset"]["params"].get("eff_delta", eds["offset"]["params"]["delta"]))
            if abs(a) < 1e-9:
                disc.append(np.inf); continue          # counted in the denominator, never fits (as in persistence_test.py)
            al = (y1 - y0) / ((cc - 1) * a); be = y0 - al * a; p2 = al * (a + dd) + be
            disc.append(0.0 if (abs(p2) < 1e-9 and abs(y2) < 1e-9) else abs(y2 - p2) / max(abs(p2), 1e-9))
    return np.array(disc)


def _isnum(x):
    try:
        float(str(x).replace(",", "")); return True
    except (TypeError, ValueError):
        return False


def fig_persistence():
    fig, ax = plt.subplots(figsize=(COL_W, 2.05))
    tol = np.linspace(0, 0.25, 251)
    for key, csv, label, marker in MODELS[::-1]:
        dsc = persistence_discrepancies(csv)
        n, f5, f10 = PAPER_PERSIST[key]
        assert len(dsc) == n and (dsc <= .05).sum() == f5 and (dsc <= .10).sum() == f10, (key, len(dsc))
        frac = np.array([(dsc <= t).mean() for t in tol])
        ax.plot(tol, frac, color=PAL[key], lw=1.6 if key == "qwen7b" else 1.2, label=label,
                zorder=3 if key == "qwen7b" else 2)
        ax.plot([.05, .10], [f5 / n, f10 / n], ls="none", marker=marker, color=PAL[key], mec="white",
                mew=0.6, ms=4.6, zorder=4)
    for t in (.05, .10):
        ax.axvline(t, color=PAL["rule"], lw=0.8, zorder=0)
    ax.annotate("40%", (.05, 93 / 230), xytext=(-4, 5), textcoords="offset points", ha="right",
                fontsize=6.5, color=PAL["qwen7b"])
    ax.annotate("64%", (.10, 148 / 230), xytext=(-4, 5), textcoords="offset points", ha="right",
                fontsize=6.5, color=PAL["qwen7b"])
    ax.set_xlim(0, .25); ax.set_ylim(0, 1); pct(ax, "x"); pct(ax, "y")
    ax.set_xlabel("Tolerance on the predicted offset-edit answer")
    ax.set_ylabel("Wrong numeric answers fit by\none persistent affine map")
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], loc="upper left", handlelength=1.6)
    save(fig, "fig_persistence")


# ------------------------------------------------ Fig 4: leave-one-edit-out (threshold 0.5)
def fig_ablation():
    rows = {}
    for line in open(AN.parent.parent / "rebuttal_experiments" / "aggregation_rule_ablation_output.txt"):
        m = re.match(r"^(\(none, full\)|delete_max|offset|scale|swap_labels|zoom)\s+([\d.]+)\s+([\d.]+)\s+\S+\s+([\d.]+)\s+([\d.]+)", line)
        if m:
            rows[m.group(1)] = (float(m.group(4)), float(m.group(5)))   # fixed-threshold view: detection, FPR
    order = [("(none, full)", "Full suite"), ("delete_max", "without delete-max"), ("swap_labels", "without swap"),
             ("zoom", "without zoom (identity)"), ("offset", "without offset"), ("scale", "without scale")]
    assert rows["(none, full)"] == (0.526, 0.038) and rows["offset"][0] == 0.103 and rows["scale"][0] == 0.072
    fig, ax = plt.subplots(figsize=(COL_W, 1.85))
    ys = np.arange(len(order))[::-1]
    for (k, lab), y in zip(order, ys):
        det, fpr = rows[k]
        numeric = k in ("offset", "scale")
        ax.barh(y, det, height=0.62, color=PAL["ecs"], alpha=1.0 if k == "(none, full)" else (0.35 if numeric else 0.7),
                edgecolor=PAL["ink"], linewidth=0.6, hatch="////" if numeric else None)
        ax.text(det + 0.012, y, f"{det:.1%}".replace(".0%", "%"), va="center", fontsize=6.8)
        ax.text(0.99, y, f"FPR {fpr:.1%}", va="center", ha="right", fontsize=6.2, color=PAL["muted"])
    ax.set_yticks(ys); ax.set_yticklabels([lab for _, lab in order]); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1); pct(ax)
    ax.set_xlabel("Invariance-blind errors flagged (ECS < 0.5)")
    save(fig, "fig_ablation")


# ------------------------------------------------ Fig 5: Claude Sonnet 5, flags on wrong vs correct answers
def fig_sonnet5():
    vals = {}
    for line in open(AN / "sonnet5_split_output.txt"):
        m = re.match(r"^(\w+)\s+flag\|WRONG base (\d+)/(\d+)\s+flag\|CORRECT base (\d+)/(\d+)", line)
        if m:
            vals[m.group(1)] = tuple(int(x) for x in m.group(2, 3, 4, 5))
        m = re.match(r"^ANY edit flags: on wrong (\d+)/(\d+)\s+on correct (\d+)/(\d+)", line)
        if m:
            vals["any"] = tuple(int(x) for x in m.groups())
    assert vals["any"] == (46, 56, 21, 242) and vals["scale"] == (35, 42, 7, 93)
    order = [("zoom", "Identity (zoom)"), ("swap_labels", "Permutation (swap)"), ("delete_max", "Ordinal (delete max)"),
             ("offset", "Additive (offset)"), ("scale", "Multiplicative (scale)"), ("any", "Any edit")]
    fig, ax = plt.subplots(figsize=(COL_W, 2.1))
    ys = np.arange(len(order))[::-1] * 1.0
    h = 0.36
    for (k, lab), y in zip(order, ys):
        fw, nw, fc, nc = vals[k]
        ax.barh(y + h / 2, fw / nw, height=h, color=PAL["ecs"], edgecolor=PAL["ink"], lw=0.5,
                label="wrong answers" if k == "zoom" else None)
        ax.barh(y - h / 2, fc / nc, height=h, color=PAL["rule"], edgecolor=PAL["ink"], lw=0.5,
                label="correct answers" if k == "zoom" else None)
        ax.text(fw / nw + 0.012, y + h / 2, f"{fw}/{nw}", va="center", fontsize=6.2)
        ax.text(fc / nc + 0.012, y - h / 2, f"{fc}/{nc}", va="center", fontsize=6.2, color=PAL["muted"])
    ax.axhline(ys[-1] + 0.5, color=PAL["rule"], lw=0.8)
    ax.set_yticks(ys); ax.set_yticklabels([lab for _, lab in order]); ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1); pct(ax)
    ax.set_xlabel("Share of answers flagged by the edit")
    ax.legend(loc="lower right", handlelength=1.2)
    save(fig, "fig_sonnet5")


# ------------------------------------------------ Fig 6: worked example
def fig_example():
    imgs = ["pie_value_read_605951789__s0.png", "pie_value_read_605951789__scale_2x__s0.png",
            "pie_value_read_605951789__offset_p10__s0.png"]
    titles = ["Base figure", r"Scale $\times 2$", r"Offset $+10$"]
    notes = [("model: 36   (correct: 31.7)", PAL["ink"]),
             ("expected 2$\\times$36 = 72,  model: 36", PAL["bad"]),
             ("expected 36+10 = 46,  model: 35", PAL["bad"])]
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_W, 2.35))
    for ax, f, t, (n, col) in zip(axes, imgs, titles, notes):
        ax.imshow(mpimg.imread(OUT / f)); ax.set_axis_off()
        ax.set_title(t, fontsize=8.5, pad=3, fontweight="bold")
        ax.text(0.5, -0.04, n, transform=ax.transAxes, ha="center", va="top", fontsize=7.5, color=col)
    fig.text(0.5, -0.06, "Same answer under all 8 restylings (REA = 1.0, looks reliable).   "
             "ECS = 1/3 (only the zoom edit is consistent): flagged.", ha="center", fontsize=7.5,
             color=PAL["muted"])
    fig.tight_layout(pad=0.3, w_pad=1.0)
    save(fig, "fig_example")


if __name__ == "__main__":
    fig_edit_types(); fig_det_fpr(); fig_persistence(); fig_ablation(); fig_sonnet5(); fig_example()
