"""Second figure set, modeled on reference figures picked from the style study
(style_study/figure_gallery.pdf):
  Chartographer Fig 1 + DeCC Fig 1 -> fig_teaser_pipeline   (4-stage pipeline with one running example)
  Khan & Fu Fig 1                  -> fig_teaser_split      (problem half / idea half)
  DeCC Fig 2                       -> fig_method_checks     (check logic with = / != symbols)
  SelfCheckGPT Fig 5               -> fig_pr_curves         (precision-recall, one panel per model)
  MetaQA Fig 10                    -> fig_threshold_prf     (precision / recall / F1 vs threshold)
  Xiong et al. Fig 3               -> fig_signal_bars       (grouped bars, signals x models)
Results figures are also written without the ill-posed pie value_read instances (suffix _nopie).

The running example is log_axis_value_read_728291704 (Qwen2.5-VL-7B, data seed 1), NOT a pie
chart. Every value shown is read from the logs and asserted below.
Run from the release root:  python figure_scripts/make_figures_v2.py
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures as MF                                   # sets rcParams, palette, paths
from make_figures import PAL, MODELS, GB, RES, save, pct, COL_W, TEXT_W
from rendequiv_metrics import auroc, detection_at_matched_fpr  # noqa: E402  (GB is on sys.path)
import pandas as pd

SYM = dict(fontfamily="DejaVu Sans")       # has the check, cross and not-equal glyphs
LIGHT = {"rea": "#F2F2F2", "ecs": "#EEF4FB", "bad": "#FBEFEE", "good": "#EEF6EE"}
BAD, GOOD = PAL["bad"], PAL["ecs"]   # red = inconsistent / flagged, blue = consistent (ECS check passes)
EX, EXSEED = "log_axis_value_read_728291704", 1
EXDIR = GB / "rendeq_equiv_v1_seed1" / "images"


# --------------------------------------------------------------------------- running example
def example():
    man = GB / "rendeq_equiv_v1_seed1" / "manifest.jsonl"
    rec = next(json.loads(l) for l in open(man) if json.loads(l)["instance_id"] == EX)
    rows = [json.loads(l) for l in open(RES / "e1_qwen7b_seed1.jsonl") if json.loads(l)["instance_id"] == EX]
    restyle = [r["base_parsed"] for r in rows if r.get("record_type") == "invariance"]
    edits = {r["edit_operator"]: r["edit_parsed"] for r in rows if r.get("record_type") == "ecs"}
    ex = dict(q=rec["question"]["text"], gold=rec["answer"]["value"], base=rows[0]["base_parsed"],
              restyle=restyle, edits=edits)
    assert ex["gold"] == 12.0 and ex["base"] == "10" and restyle == ["10"] * 8, ex
    assert edits == {"scale": "50", "offset": "50", "zoom": "10"}, edits
    return ex


# --------------------------------------------------------------------------- drawing helpers
def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, fc, ec, lw=1.0, r=0.07, z=1, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z, ls=ls))


def chart(ax, name, x, y, w, z=3, ec="#9A9A9A"):
    im = mpimg.imread(EXDIR / name)
    h = w * im.shape[0] / im.shape[1]
    ax.imshow(im, extent=[x, x + w, y, y + h], zorder=z, interpolation="lanczos")
    ax.add_patch(Rectangle((x, y), w, h, fill=False, ec=ec, lw=0.6, zorder=z + 1))
    return h


def arrow(ax, x0, y0, x1, y1, color=PAL["muted"], lw=1.1, z=5):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8,
                                 color=color, lw=lw, zorder=z, shrinkA=0, shrinkB=0))


def badge(ax, x, y, sym, color, r=0.075, fs=7.5):
    ax.add_patch(Circle((x, y), r, fc=color, ec="none", zorder=7))
    ax.text(x, y - 0.004, sym, ha="center", va="center", color="white", fontsize=fs, fontweight="bold", zorder=8, **SYM)


# --------------------------------------------------------------------------- Fig A: pipeline teaser
def fig_teaser_pipeline(ex):
    W, H = TEXT_W, 2.3
    fig, ax = canvas(W, H)
    panels = [(0.04, 1.42, "1  Ask the model", PAL["ink"], "#FFFFFF"),
              (1.66, 1.50, "2  Invariance (prior work)", PAL["rea"], LIGHT["rea"]),
              (3.40, 2.08, "3  Equivariance check (ours)", PAL["ecs"], LIGHT["ecs"]),
              (5.72, 0.84, "4  Verdict", BAD, LIGHT["bad"])]
    for x, w, title, ec, fc in panels:
        box(ax, x, 0.06, w, 2.12, fc, ec, lw=1.1)
        ax.text(x + 0.08, 2.06, title, fontsize=7.2, fontweight="bold", color=ec, va="top")
    for (xa, wa, *_), (xb, *_r) in zip(panels[:-1], panels[1:]):
        arrow(ax, xa + wa + 0.02, 1.1, xb - 0.02, 1.1)
    # 1. base chart and question
    chart(ax, f"{EX}__s0.png", 0.13, 0.92, 1.24)
    ax.text(0.10, 0.74, 'Q: What is the value of "Delta"?', fontsize=6.4, va="center")
    ax.text(0.10, 0.52, f"Model answer: {ex['base']}", fontsize=7, fontweight="bold", va="center")
    ax.text(0.10, 0.32, f"Correct answer: {ex['gold']:g}", fontsize=6.4, color=PAL["muted"], va="center")
    ax.text(0.10, 0.17, "(unknown at test time)", fontsize=5.8, color=PAL["muted"], va="center", style="italic")
    # 2. restylings
    for k, (s, dx, dy) in enumerate([("s6", 0.00, 0.10), ("s3", 0.30, 0.05), ("s2", 0.60, 0.00)]):
        chart(ax, f"{EX}__{s}.png", 1.76 + dx, 1.02 + dy, 0.66, z=3 + 2 * k)
    ax.text(1.74, 0.82, "8 renderings of the same data", fontsize=6.2, va="center")
    ax.text(1.74, 0.63, "Answers: " + ", ".join(ex["restyle"][:3]) + ", ... , " + ex["restyle"][-1],
            fontsize=6.4, va="center")
    badge(ax, 1.83, 0.40, "✓", PAL["rea"])
    ax.text(1.95, 0.40, "All agree: REA = 1.0", fontsize=6.6, fontweight="bold", va="center")
    ax.text(1.74, 0.18, "Certified as reliable, but wrong", fontsize=6.2, color=BAD, va="center", style="italic")
    # 3. data edits
    rows = [("scale_2x", "Scale data ×2", "expect 2×10 = 20", ex["edits"]["scale"], False),
            ("offset_+10", "Offset data +10", "expect 10+10 = 20", ex["edits"]["offset"], False),
            ("zoom_1.3x", "Zoom (control)", "expect 10", ex["edits"]["zoom"], True)]
    for i, (eid, name, expect, got, ok) in enumerate(rows):
        y = 1.42 - i * 0.56
        chart(ax, f"{EX}__{eid}__s0.png", 3.48, y, 0.58)
        ax.text(4.14, y + 0.37, name, fontsize=6.6, fontweight="bold", va="center")
        ax.text(4.14, y + 0.21, expect, fontsize=6.4, va="center")
        ax.text(4.14, y + 0.06, f"model: {got}", fontsize=6.4, va="center", fontweight="bold",
                color=PAL["ink"] if ok else BAD)
        badge(ax, 5.30, y + 0.21, "=" if ok else "≠", GOOD if ok else BAD)
    # 4. verdict
    ax.text(6.14, 1.62, "ECS = 1/3", fontsize=10, fontweight="bold", color=PAL["ecs"], ha="center", va="center")
    ax.text(6.14, 1.36, "one of three edits\nconsistent", fontsize=6.0, ha="center", va="center", color=PAL["muted"])
    badge(ax, 6.14, 0.93, "✗", BAD, r=0.14, fs=11)
    ax.text(6.14, 0.62, "Flagged as\nunreliable", fontsize=6.8, fontweight="bold", color=BAD, ha="center", va="center")
    ax.text(6.14, 0.26, "no label needed", fontsize=5.8, ha="center", va="center", color=PAL["muted"], style="italic")
    save(fig, "fig_teaser_pipeline")


# --------------------------------------------------------------------------- Fig B: problem / idea split teaser
def fig_teaser_split(ex):
    W, H = COL_W, 2.2
    fig, ax = canvas(W, H)
    # top half: invariance certifies the wrong answer
    box(ax, 0.04, 1.13, W - 0.08, 1.02, LIGHT["rea"], PAL["rea"], lw=1.0)
    ax.text(0.12, 2.08, "Invariance: restyle, expect the same answer", fontsize=7.2, fontweight="bold",
            color=PAL["muted"], va="top")
    chart(ax, f"{EX}__s0.png", 0.12, 1.22, 0.92)
    arrow(ax, 1.08, 1.54, 1.28, 1.54)
    ax.text(1.18, 1.61, "restyle", fontsize=5.8, ha="center", color=PAL["muted"])
    chart(ax, f"{EX}__s3.png", 1.38, 1.34, 0.64, z=3); chart(ax, f"{EX}__s6.png", 1.50, 1.22, 0.64, z=5)
    ax.text(2.22, 1.84, "Answers", fontsize=6.2, va="center", color=PAL["muted"])
    ax.text(2.22, 1.68, "10 = 10 = 10", fontsize=7, fontweight="bold", va="center")
    badge(ax, 2.30, 1.47, "✓", PAL["rea"])
    ax.text(2.41, 1.47, "reliable?", fontsize=6.6, va="center")
    ax.text(2.22, 1.27, "wrong (correct: 12)", fontsize=6.0, va="center", color=BAD, style="italic")
    # bottom half: equivariance flags it
    box(ax, 0.04, 0.06, W - 0.08, 1.02, LIGHT["ecs"], PAL["ecs"], lw=1.0)
    ax.text(0.12, 1.01, "Equivariance (ours): edit data, expect a change", fontsize=7.2,
            fontweight="bold", color=PAL["ecs"], va="top")
    chart(ax, f"{EX}__s0.png", 0.12, 0.13, 0.92)
    arrow(ax, 1.08, 0.45, 1.28, 0.45)
    ax.text(1.18, 0.52, "data ×2", fontsize=5.8, ha="center", color=PAL["muted"])
    chart(ax, f"{EX}__scale_2x__s0.png", 1.38, 0.13, 0.78)
    ax.text(2.22, 0.74, "expect 2×10 = 20", fontsize=6.4, va="center")
    ax.text(2.22, 0.58, f"model: {ex['edits']['scale']}", fontsize=7, fontweight="bold", va="center")
    badge(ax, 2.30, 0.38, "✗", BAD)
    ax.text(2.41, 0.38, "flagged", fontsize=6.6, va="center", color=BAD, fontweight="bold")
    ax.text(2.22, 0.19, "no label needed", fontsize=6.0, va="center", color=PAL["muted"], style="italic")
    save(fig, "fig_teaser_split")


# --------------------------------------------------------------------------- Fig C: method checks (DeCC Fig 2 style)
def fig_method_checks():
    W, H = TEXT_W, 2.15
    fig, ax = canvas(W, H)
    # top: invariance
    ax.text(0.06, 2.06, "Invariance (prior work): the answer must stay the same", fontsize=7.2,
            fontweight="bold", color=PAL["muted"], va="top")
    box(ax, 0.10, 1.38, 0.82, 0.42, "#FFFFFF", PAL["rea"]); ax.text(0.51, 1.59, r"base answer $\hat y$", fontsize=6.6, ha="center", va="center")
    arrow(ax, 0.96, 1.59, 1.52, 1.59); ax.text(1.24, 1.67, "restyle / zoom", fontsize=5.8, ha="center", color=PAL["muted"])
    box(ax, 1.56, 1.38, 0.86, 0.42, "#FFFFFF", PAL["rea"]); ax.text(1.99, 1.59, r"new answer $\hat y'$", fontsize=6.6, ha="center", va="center")
    arrow(ax, 2.46, 1.59, 2.80, 1.59)
    badge(ax, 2.92, 1.59, "=", PAL["rea"], r=0.1)
    ax.text(3.10, 1.68, r"check $\hat y' = \hat y$", fontsize=6.6, va="center")
    ax.text(3.10, 1.48, "A style-independent misread repeats itself, so it passes.", fontsize=6.2, va="center", color=PAL["muted"])
    badge(ax, 6.12, 1.59, "✓", PAL["rea"], r=0.1)
    ax.text(6.12, 1.36, "certified\n(blind spot)", fontsize=5.8, ha="center", va="top", color=PAL["muted"])
    ax.plot([0.06, W - 0.06], [1.12, 1.12], ls=(0, (4, 3)), color=PAL["muted"], lw=0.8)
    # bottom: equivariance checks
    ax.text(0.06, 1.02, "Equivariance (ours): the answer must move by a known amount", fontsize=7.2,
            fontweight="bold", color=PAL["ecs"], va="top")
    checks = [(r"Scale $\times c$", r"$\hat y_g = c\,\hat y$ ?"), (r"Offset $+\delta$", r"$\hat y_g = \hat y + \delta$ ?"),
              ("Delete max", r"$\hat y_g$ = runner-up ?"), (r"Swap $A \leftrightarrow B$", r"$\hat y_g$ = swapped label ?")]
    for i, (name, test) in enumerate(checks):
        x = 0.10 + i * 0.98
        box(ax, x, 0.12, 0.90, 0.64, LIGHT["ecs"], PAL["ecs"])
        ax.text(x + 0.45, 0.62, name, fontsize=6.6, fontweight="bold", ha="center", va="center")
        ax.text(x + 0.45, 0.42, test, fontsize=6.4, ha="center", va="center")
        badge(ax, x + 0.30, 0.22, "=", GOOD, r=0.065, fs=6.5); badge(ax, x + 0.60, 0.22, "≠", BAD, r=0.065, fs=6.5)
    box(ax, 0.05, 0.07, 3.94, 0.74, "none", PAL["ecs"], lw=0.7, ls=(0, (3, 2)), r=0.05)
    arrow(ax, 4.00, 0.44, 4.14, 0.44, color=PAL["ecs"])
    box(ax, 4.16, 0.20, 0.98, 0.50, "#FFFFFF", PAL["ecs"], lw=1.1)
    ax.text(4.65, 0.52, "ECS", fontsize=7.4, fontweight="bold", color=PAL["ecs"], ha="center", va="center")
    ax.text(4.65, 0.33, "share of = checks", fontsize=5.8, ha="center", va="center")
    arrow(ax, 5.18, 0.52, 5.48, 0.62); arrow(ax, 5.18, 0.38, 5.48, 0.26)
    badge(ax, 5.58, 0.64, "✓", GOOD, r=0.07); ax.text(5.70, 0.64, r"ECS $\geq t$: reliable", fontsize=6.2, va="center")
    badge(ax, 5.58, 0.24, "✗", BAD, r=0.07); ax.text(5.70, 0.24, r"ECS $< t$: flagged", fontsize=6.2, va="center")
    save(fig, "fig_method_checks")


# --------------------------------------------------------------------------- data for results figures
def frame(csv, nopie):
    d = pd.read_csv(RES / f"{csv}_per_seed.csv")
    if nopie:   # pie value read-offs, and with REND_EXCLUDE_AMBIGUOUS=1 the ambiguous templates (analyses/exclusions.py)
        import sys as _s; _s.path.insert(0, str(Path(__file__).resolve().parents[1] / "analyses"))
        from exclusions import drop
        d = drop(d)
    c = d.correct.values.astype(int)
    sig = {"ECS": d.ecs.values, "REA": d.rea.values, "logprob": d.logprob.values,
           "REA∧ECS": np.minimum(d.rea.values, d.ecs.values)}
    return d, c, sig, (d.rea.values >= 0.75) & (c == 0)


STY = {"ECS": dict(color=PAL["ecs"], ls="-", marker="o", ms=3.4, lw=1.6, zorder=4),
       "REA": dict(color=PAL["rea"], ls=":", marker="s", ms=2.8, lw=1.4, zorder=2),
       "logprob": dict(color=PAL["logprob"], ls="--", lw=1.3, zorder=3),
       "REA∧ECS": dict(color=PAL["comb"], ls="-.", marker="^", ms=2.8, lw=1.2, zorder=3)}


def pr_curve(score, wrong):
    """Precision/recall for flagging wrong answers; lower score = more suspicious. Returns points, AP."""
    keep = ~np.isnan(score)                    # unparseable answers have no score for that signal
    score, wrong = score[keep], wrong[keep]
    P, R = [], []
    for t in np.unique(score):
        fl = score <= t
        P.append(wrong[fl].mean()); R.append(fl[wrong == 1].mean())
    R, P = np.array(R), np.array(P)
    o = np.argsort(R, kind="stable"); R, P = R[o], P[o]   # stable: a tied recall keeps the precision first reached
    ap = float(np.sum(np.diff(np.concatenate([[0], R])) * P))
    return R, P, ap


# --------------------------------------------------------------------------- Fig D: PR curves (SelfCheckGPT Fig 5 style)
def fig_pr_curves(nopie=False):
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_W, 2.15), sharey=True)
    for ax, (key, csv, label, _) in zip(axes, MODELS):
        d, c, sig, _ = frame(csv, nopie)
        wrong = 1 - c
        aps = {}
        for name, s in sig.items():
            R, P, aps[name] = pr_curve(s, wrong)
            # 'pre' steps from recall 0: each recall interval is drawn at the precision of the point that reaches it, so
            # the area under the curve equals the AP printed in the panel. ('post' drew the lower-recall precision across
            # the gap, an operating point that does not exist, which flattered coarse scores such as ECS and REA.)
            st = {k: v for k, v in STY[name].items() if k != "marker" or name in ("ECS",)}
            ax.step(np.r_[0.0, R], np.r_[P[0], P], where="pre", label=name, markevery=slice(1, None), **st)
        ax.axhline(wrong.mean(), color=PAL["rule"], lw=0.9, zorder=0)
        ax.text(0.50, wrong.mean() + 0.015, "random", fontsize=5.8, color=PAL["muted"], ha="center", va="bottom")
        txt = "\n".join(f"{n}: AP {aps[n]:.2f}" for n in ("ECS", "REA∧ECS", "REA", "logprob"))
        ax.text(0.02, 0.03, txt, fontsize=5.6, va="bottom", ha="left", color=PAL["ink"], linespacing=1.25,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.0))
        ax.set_title(label, pad=3); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); pct(ax, "x"); pct(ax, "y")
        ax.set_xlabel("Recall (wrong answers caught)")
        print(f"  PR {key} nopie={nopie}: " + ", ".join(f"{k} AP={v:.3f}" for k, v in aps.items()))
    axes[0].set_ylabel("Precision (flags that are wrong)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=4, columnspacing=1.6)
    fig.tight_layout(pad=0.4, w_pad=0.8)
    save(fig, "fig_pr_curves" + ("_nopie" if nopie else ""))


# --------------------------------------------------------------------------- Fig E: P / R / F1 vs threshold (MetaQA Fig 10 style)
def fig_threshold_prf(nopie=False):
    T = np.round(np.arange(0.2, 1.0001, 0.005), 3)      # fine grid: jumps sit at the scores' real levels
    mk = [i for i, t in enumerate(T) if abs(t * 10 - round(t * 10)) < 1e-9]   # markers at t = 0.2, 0.3, ..., 1.0
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_W, 2.1))
    for key, csv, label, marker in MODELS:
        d, c, sig, _ = frame(csv, nopie)
        wrong = 1 - c
        for name, ls in (("ECS", "-"), ("REA", "--")):
            P, R, F = [], [], []
            for t in T:
                fl = sig[name] < t
                p = wrong[fl].mean() if fl.any() else np.nan; r = fl[wrong == 1].mean()
                P.append(p); R.append(r); F.append(2 * p * r / (p + r) if p + r > 0 else 0)
            col = PAL[key] if name == "ECS" else PAL["rea_" + key]     # method color, model shade
            for ax, vals in zip(axes, (P, R, F)):
                ax.plot(T, vals, color=col, ls=ls, marker=marker, markevery=mk, ms=3.2, lw=1.4 if name == "ECS" else 1.0,
                        mfc=col if name == "ECS" else "white", mew=0.9)
    for ax, ttl in zip(axes, ("Precision", "Recall", "F1")):
        ax.set_title(ttl, pad=3); ax.set_xlabel(r"Threshold $t$ (flag if score $< t$)")
        ax.set_ylim(0, 1); pct(ax, "y"); ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    handles = [Line2D([], [], color=PAL["ecs"], ls="-", lw=1.6, label="ECS"),
               Line2D([], [], color=PAL["rea"], ls="--", lw=1.1, label="REA")]
    handles += [Line2D([], [], color=PAL["ink"], marker=m, ls="none", ms=3.6, label=lab) for k, _, lab, m in MODELS]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=5, columnspacing=1.4)
    fig.tight_layout(pad=0.4, w_pad=1.0)
    save(fig, "fig_threshold_prf" + ("_nopie" if nopie else ""))


# --------------------------------------------------------------------------- Fig F: grouped bars (Xiong Fig 3 style)
PAPER = {("qwen7b", "AUROC"): {"REA": .788, "logprob": .719, "ECS": .881, "REA∧ECS": .906},
         ("qwen3b", "AUROC"): {"REA": .789, "logprob": .849, "ECS": .872, "REA∧ECS": .889},
         ("internvl2", "AUROC"): {"REA": .817, "logprob": .790, "ECS": .853, "REA∧ECS": .893},
         ("qwen7b", "IB15"): {"ECS": .711, "logprob": .258}, ("qwen3b", "IB15"): {"ECS": .582, "logprob": .288},
         ("internvl2", "IB15"): {"ECS": .637, "logprob": .219}}


def fig_signal_bars(nopie=False):
    order = ["REA", "logprob", "ECS", "REA∧ECS"]
    hatch = {"REA": "", "logprob": "///", "ECS": "", "REA∧ECS": "..."}
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 2.05))
    for pi, (ax, metric) in enumerate(zip(axes, ("AUROC", "IB15"))):
        for gi, (key, csv, label, _) in enumerate(MODELS):
            d, c, sig, ib = frame(csv, nopie)
            if metric == "AUROC":
                vals = {n: auroc(sig[n], c) for n in order}
            else:
                o = detection_at_matched_fpr(sig, c, ib, 0.15); vals = {n: o[n]["detection"] for n in order}
            if not nopie:
                for n, v in PAPER[(key, metric)].items():
                    assert abs(vals[n] - v) < 6e-4, (key, metric, n, vals[n], v)
            for bi, n in enumerate(order):
                x = gi + (bi - 1.5) * 0.2
                ax.bar(x, vals[n], width=0.19, color=STY[n]["color"], edgecolor=PAL["ink"], lw=0.6, hatch=hatch[n],
                       label=n if gi == 0 else None, alpha=0.9 if n != "REA" else 0.75)
                if not (metric == "IB15" and n == "REA"):
                    ax.text(x, vals[n] + 0.012, f"{vals[n]:.2f}", ha="center", va="bottom", fontsize=5.4, rotation=90)
        ax.set_xticks(range(3)); ax.set_xticklabels([m[2] for m in MODELS])
        ax.tick_params(axis="x", length=0)
        if metric == "AUROC":
            ax.set_ylim(0.5, 1.0); ax.set_title("Correctness AUROC", pad=3); ax.set_ylabel("AUROC (0.5 = chance)")
        else:
            ax.set_ylim(0, 1.0); pct(ax, "y"); ax.set_title("Invariance-blind errors caught at 15% FPR", pad=3)
            ax.text(-0.42, 0.95, "REA flags none by construction", fontsize=5.8, color=PAL["muted"], ha="left", va="top")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=4, columnspacing=1.6)
    fig.tight_layout(pad=0.4, w_pad=1.2)
    save(fig, "fig_signal_bars" + ("_nopie" if nopie else ""))


if __name__ == "__main__":
    ex = example()
    fig_teaser_pipeline(ex); fig_teaser_split(ex); fig_method_checks()
    for np_ in (False, True):
        fig_pr_curves(np_); fig_threshold_prf(np_)
    fig_signal_bars(False)
    # fig_signal_bars_nopie (Figure 4 of the paper) is made by fig_audit.py, which adds 95% intervals and realized FPRs.
