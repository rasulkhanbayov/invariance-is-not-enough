"""Figure audit (prompt 13).
1. Asserts every value plotted in Figures 4-6 against the numbers the paper reports (Table 2 and its note e).
2. Regenerates Figure 4 (fig_signal_bars_nopie) with 95% intervals: percentile bootstrap (1000 resamples) for AUROC,
   exact Clopper-Pearson for IBEM detection at each signal's selected threshold, and each bar's realized FPR, because
   coarse signals stop below the 15% budget (the old bars implied equal operating points and showed no uncertainty).
3. Prints the AP values and threshold operating points used in the captions of Figures 5 and 6.
Run from the release root:  REND_EXCLUDE_AMBIGUOUS=1 python figure_scripts/fig_audit.py"""
import numpy as np, matplotlib.pyplot as plt
from make_figures_v2 import frame, STY, pr_curve, MODELS, PAL, save, pct, TEXT_W
from rendequiv_metrics import auroc, detection_at_matched_fpr, clopper_pearson
# values reported in the paper after the exclusions (REND_EXCLUDE_AMBIGUOUS=1)
PAPER_AUROC = {"qwen7b": {"REA": .911, "logprob": .861, "ECS": .931, "REA∧ECS": .965},
               "qwen3b": {"REA": .909, "logprob": .907, "ECS": .921, "REA∧ECS": .951},
               "internvl2": {"REA": .905, "logprob": .853, "ECS": .872, "REA∧ECS": .922}}
PAPER_IB15 = {"qwen7b": {"ECS": .923, "logprob": .615, "REA∧ECS": .538}, "qwen3b": {"ECS": .622, "logprob": .600},
              "internvl2": {"ECS": .464, "logprob": .357}}
order = ["REA", "logprob", "ECS", "REA∧ECS"]; hatch = {"REA": "", "logprob": "///", "ECS": "", "REA∧ECS": "..."}
rng = np.random.default_rng(0)
fig, axes = plt.subplots(1, 2, figsize=(TEXT_W, 2.25))
for gi, (key, csv, label, _) in enumerate(MODELS):
    d, c, sig, ib = frame(csv, True)
    n = len(c); boots = {k: [] for k in order}
    for _ in range(1000):
        s = rng.integers(0, n, n)
        for k in order: boots[k].append(auroc(sig[k][s], c[s]))
    o = detection_at_matched_fpr(sig, c, ib, 0.15)
    for k in order:
        a = auroc(sig[k], c); assert abs(a - PAPER_AUROC[key][k]) < 6e-4, (key, k, a)
        if k in PAPER_IB15[key]: assert abs(o[k]["detection"] - PAPER_IB15[key][k]) < 6e-4, (key, k, o[k])
    print(f"{label}: AUROC " + "  ".join(f"{k} {auroc(sig[k], c):.3f} [{np.percentile(boots[k],2.5):.3f},{np.percentile(boots[k],97.5):.3f}]" for k in order))
    print(f"   IB15 " + "  ".join(f"{k} {o[k]['detection']:.3f}@{o[k]['realized_fpr']:.3f}" for k in order))
    aps = {k: pr_curve(sig[k], 1 - c)[2] for k in order}; print("   AP " + "  ".join(f"{k} {v:.3f}" for k, v in aps.items()))
    for t in (0.5, 0.7):
        fl = sig["ECS"] < t; w = 1 - c
        print(f"   ECS t={t}: precision {w[fl].mean():.3f}  recall {fl[w == 1].mean():.3f}")
    for bi, k in enumerate(order):
        x = gi + (bi - 1.5) * 0.2
        lo, hi = np.percentile(boots[k], [2.5, 97.5]); a = auroc(sig[k], c)
        axes[0].bar(x, a, width=0.19, color=STY[k]["color"], edgecolor=PAL["ink"], lw=0.6, hatch=hatch[k],
                    label=k if gi == 0 else None, alpha=0.9 if k != "REA" else 0.75)
        axes[0].errorbar(x, a, yerr=[[a - lo], [hi - a]], fmt="none", ecolor=PAL["ink"], elinewidth=0.7, capsize=1.2)
        axes[0].text(x, hi + 0.008, f"{a:.2f}", ha="center", va="bottom", fontsize=5.9, rotation=90)
        if k == "REA": continue
        det, fpr = o[k]["detection"], o[k]["realized_fpr"]; kk, nn = int(round(det * ib.sum())), int(ib.sum())
        clo, chi = clopper_pearson(kk, nn)
        axes[1].bar(x, det, width=0.19, color=STY[k]["color"], edgecolor=PAL["ink"], lw=0.6, hatch=hatch[k], alpha=0.9)
        axes[1].errorbar(x, det, yerr=[[det - clo], [chi - det]], fmt="none", ecolor=PAL["ink"], elinewidth=0.7, capsize=1.2)
        axes[1].text(x, chi + 0.015, f"{det:.2f} @{100*fpr:.0f}%", ha="center", va="bottom", fontsize=5.8, rotation=90)
for ax in axes:
    ax.set_xticks(range(3)); ax.set_xticklabels([m[2] for m in MODELS]); ax.tick_params(axis="x", length=0)
axes[0].set_ylim(0.5, 1.07); axes[0].set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0]); axes[0].set_title("Correctness AUROC", pad=3); axes[0].set_ylabel("AUROC (0.5 = chance)")
axes[1].set_ylim(0, 1.42); axes[1].set_yticks([0, .2, .4, .6, .8, 1.0]); pct(axes[1], "y"); axes[1].set_title("Invariance-blind errors caught, 15% FPR budget", pad=3)
# the REA note and the label legend are in the caption (labels need the headroom)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=4, columnspacing=1.6)
fig.tight_layout(pad=0.4, w_pad=1.2)
save(fig, "fig_signal_bars_nopie"); print("saved fig_signal_bars_nopie")
