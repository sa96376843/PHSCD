# -*- coding: utf-8 -*-
"""Fig 17: fair-comparison heatmap (estimated-k baselines vs PHSCD), real networks + LFR."""
import sys, os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.colors import LinearSegmentedColormap

RES = os.path.join(os.path.dirname(__file__), "..", "results")
FIG = os.path.join(os.path.dirname(__file__), "..", "figures")
rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5,
                 "axes.grid": False, "figure.facecolor": "white"})
PH_RED = "#d62728"

rr = pd.read_csv(os.path.join(RES, "real_results.csv"))
phreal = rr[rr.method == "PHSCD"].set_index("dataset")
fr = pd.read_csv(os.path.join(RES, "fairk_real.csv"))
frg = fr.groupby(["dataset", "method"])["NMI"].mean().unstack()
frg["PHSCD (semi)"] = phreal["NMI"]

lfr = pd.read_csv(os.path.join(RES, "lfr_results.csv"))
ph = lfr[lfr.method == "PHSCD"].groupby("mu")["NMI"].mean()
fk = pd.read_csv(os.path.join(RES, "fairk_lfr.csv"))
fair = fk.groupby(["mu", "method"])["NMI"].mean().unstack()
fair["PHSCD (semi)"] = ph

cols = ["Spectral+GapK", "Spectral+PHk", "N2V+KM+GapK", "N2V+KM+PHk", "PHSCD (semi)"]
col_lab = ["Spectral+GapK", "Spectral+PH$k$", "N2V+KM+GapK", "N2V+KM+PH$k$", "\\textbf{PHSCD}"]

fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.3), gridspec_kw={"width_ratios": [5, 7]})
cmap = LinearSegmentedColormap.from_list("w2r", ["#fff5f0", "#fcae91", "#cb181d"])

for ax, df, ridx, ttl in [
        (axes[0], frg, ["Karate", "Dolphins", "Polbooks", "Football", "Polblogs"], "(a) real networks"),
        (axes[1], fair, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7], "(b) LFR benchmark")]:
    M = df.loc[ridx, cols].values
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c.replace("GapK", "+Gap$k$").replace("PHk", "+PH$k$")
                        .replace(" (semi)", "") for c in cols],
                       rotation=20, ha="right", fontsize=9)
    ylabels = ridx if df is frg else [f"$\\mu$={m}" for m in ridx]
    ax.set_yticks(range(len(ridx))); ax.set_yticklabels(ylabels, fontsize=9.5)
    for i in range(M.shape[0]):
        rowmax = M[i].max()
        for j in range(M.shape[1]):
            v = M[i, j]
            star = "$\\blacktriangle$" if abs(v - rowmax) < 1e-9 else ""
            ax.text(j, i, f"{v:.3f}{star}", ha="center", va="center", fontsize=8.4,
                    color="white" if v > 0.62 else "#222222",
                    fontweight="bold" if j == 4 else "normal")
    ax.set_title(ttl, fontsize=11)
    for spine in ax.spines.values():
        spine.set_visible(False)
fig.colorbar(im, ax=axes, shrink=0.8, label="NMI")
fig.suptitle("Fair comparison: all baselines estimate $k$ from data; $\\blacktriangle$ = best per row", fontsize=11, y=1.02)
fig.savefig(os.path.join(FIG, "fig17_fair_heatmap.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(FIG, "fig17_fair_heatmap.pdf"), bbox_inches="tight")
print("saved fig17_fair_heatmap")
