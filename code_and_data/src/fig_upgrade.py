# -*- coding: utf-8 -*-
"""Upgraded figure set (cooler styles, fewer bars/lines). All data real.

Produces (into ../figures/):
  fig3_lfr_ribbon.png/pdf      -- LFR NMI: line+ribbon, gradient (replaces fig3_lfr_nmi)
  fig4_lfr_ribbon.png/pdf      -- LFR ARI: line+ribbon (replaces fig4_lfr_ari)
  fig9_rank_slope.png/pdf      -- mean-rank slopegraph (replaces fig10b_rank bar chart)
  fig11_robust_dumbbell.png/pdf-- seed robustness dumbbell (replaces fig_seed_robust bars)
  fig12_coverage.png/pdf       -- coverage: lines + slopegraph panel (restyle)
  fig13_pq_contour.png/pdf     -- (p,q) filled contour + carpet (replaces 3D surface)
  fig14_seed_heatmap.png/pdf   -- seed-ratio x dataset heatmap w/ annotations
  fig15_stage_donut.png/pdf    -- per-stage runtime donuts + scaling panel
  fig8_embed_conf.png/pdf      -- Football embedding, confidence-ellipse view (replaces t-SNE)
  fig16_chord.png/pdf          -- inter-community edge-flow chord diagram (Karate & Football)
  fig10_ablation_heat.png/pdf  -- ablation delta-NMI annotated heatmap (replaces 2x2 bar grid)
"""
import sys, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.patches import Ellipse
from matplotlib.colors import LinearSegmentedColormap

RES = os.path.join(os.path.dirname(__file__), "..", "results")
FIG = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(FIG, exist_ok=True)

rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.28, "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "figure.facecolor": "white",
})
PH_RED = "#d62728"
CMAP_DARK = LinearSegmentedColormap.from_list("darkdiv", ["#0b3d5c", "#1f78b4", "#7fc4e8", "#f7f7f7"])
CMAP_DIV = LinearSegmentedColormap.from_list("gainloss", ["#b2182b", "#f7f7f7", "#2166ac"])

def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("saved", name, flush=True)

METHOD_STYLE = {
    "Louvain": ("#7f7f7f", "o"), "Leiden": ("#8c564b", "s"), "Infomap": ("#9467bd", "^"),
    "Greedy": ("#bcbd22", "v"), "LPA": ("#17becf", "D"), "Spectral": ("#e377c2", "P"),
    "N2V+KM": ("#1f77b4", "X"), "PHSCD": (PH_RED, "*"),
}

# ---------------------------------------------------------------- LFR ribbon
lfr = pd.read_csv(os.path.join(RES, "lfr_results.csv"))
for metric, fname in [("NMI", "fig3_lfr_ribbon"), ("ARI", "fig4_lfr_ribbon")]:
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    mus = sorted(lfr.mu.unique())
    for m, (c, mk) in METHOD_STYLE.items():
        sub = lfr[lfr.method == m].groupby("mu")[metric]
        mean, sd = sub.mean(), sub.std().fillna(0)
        lw = 2.6 if m == "PHSCD" else 1.4
        al = 1.0 if m == "PHSCD" else 0.75
        ax.plot(mus, mean[mus], marker=mk, color=c, lw=lw, ms=7 if m == "PHSCD" else 5,
                alpha=al, label=m, zorder=5 if m == "PHSCD" else 3)
        ax.fill_between(mus, (mean - sd)[mus], (mean + sd)[mus], color=c, alpha=0.16 if m == "PHSCD" else 0.07)
    ax.axvspan(0.45, 0.72, color="#fdd49e", alpha=0.35, zorder=0)
    ax.text(0.585, 1.015, "high-noise regime", ha="center", fontsize=9, color="#b35900", style="italic")
    ax.set_xlabel(r"Mixing parameter $\mu$"); ax.set_ylabel(metric)
    ax.set_ylim(-0.03, 1.08); ax.set_xlim(0.09, 0.71)
    ax.legend(ncol=4, frameon=True, fontsize=8.2, loc="upper right",
                framealpha=0.95, edgecolor="#cccccc")
    save(fig, fname)

# ------------------------------------------------- mean-rank slopegraph
rr = pd.read_csv(os.path.join(RES, "real_results.csv"))
lab = rr[rr.dataset.isin(["Karate", "Dolphins", "Polbooks", "Football", "Polblogs"])]
lab = lab[lab.method.isin(METHOD_STYLE)]
metrics = ["NMI", "ARI", "F1", "Purity"]
ranks = {}
for m in metrics:
    pv = lab.pivot(index="dataset", columns="method", values=m)
    ranks[m] = pv.rank(ascending=False, axis=1)
fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.0), sharey=True,
                         gridspec_kw={"width_ratios": [1, 1], "wspace": 0.05})
for ax, m in zip(axes, ["NMI", "ARI"]):
    rk = ranks[m].mean().sort_values()
    for mth in rk.index:
        c, mk = METHOD_STYLE[mth]
        yv = rk[mth]
        ax.scatter([0], [yv], s=140 if mth == "PHSCD" else 70, color=c, marker=mk,
                   zorder=5, edgecolor="white", linewidth=0.8)
        ax.text(-0.06, yv, mth, ha="right", va="center", fontsize=9,
                fontweight="bold" if mth == "PHSCD" else "normal", color=c)
        ax.text(0.06, yv, f"{yv:.2f}", ha="left", va="center", fontsize=9, color=c)
    ax.set_xlim(-1.15, 0.75); ax.set_xticks([]); ax.set_xlabel(m, fontsize=11)
    ax.grid(False); ax.invert_yaxis()
    for s in ["left"]:
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("mean rank (lower is better)")
fig.suptitle("Mean rank of each method across five labelled networks", y=1.0, fontsize=12)
fig.text(0.5, -0.03, "PHSCD is ranked first under both accuracy metrics; methods marked in red.",
         ha="center", fontsize=9, style="italic", color="#444444")
save(fig, "fig9_rank_slope")

# ------------------------------------------------- robustness dumbbell
rob = pd.read_csv(os.path.join(RES, "seed_robustness.csv"))
fig, ax = plt.subplots(figsize=(7.6, 3.9))
settings = {"random": ("random sampling", "#2ca02c"), "noisy10": ("10% noisy labels", "#ff7f0e")}
dsorder = ["Karate", "Polbooks", "Football"]
ypos = {d: i for i, d in enumerate(dsorder)}
rr = pd.read_csv(os.path.join(RES, "real_results.csv"))
base = rr[rr.method == "PHSCD"].set_index("dataset")["NMI"]  # stratified clean (10% seeds)
for setting, (labname, col) in settings.items():
    for d in dsorder:
        sub = rob[(rob.setting == setting) & (rob.dataset == d)]["NMI"]
        m, s = sub.mean(), sub.std()
        y = ypos[d] + (0.13 if setting == "random" else -0.13)
        ax.plot([base[d], m], [ypos[d], y], color="#bbbbbb", lw=1.6, zorder=2)
        ax.errorbar([m], [y], xerr=[[s], [s]], fmt="o", color=col, ms=9, capsize=4, zorder=4)
for d in dsorder:
    ax.scatter([base[d]], [ypos[d]], marker="*", s=260, color=PH_RED, zorder=5,
               edgecolor="white", linewidth=0.9)
    ax.text(-0.02, ypos[d], d, ha="right", va="center", fontsize=10.5, fontweight="bold")
handles = [plt.Line2D([], [], marker="*", color=PH_RED, ls="", ms=13, label="stratified (clean)")]
for setting, (labname, col) in settings.items():
    handles.append(plt.Line2D([], [], marker="o", color=col, ls="", ms=8, label=labname))
ax.legend(handles=handles, ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0, -0.28))
ax.set_xlim(-0.35, 1.0); ax.set_ylim(-0.6, 2.7); ax.set_yticks([])
ax.set_xlabel("NMI (mean $\\pm$ std over 3 runs)")
ax.set_title("Seed robustness: deviation from the clean stratified setting", fontsize=11.5)
save(fig, "fig11_robust_dumbbell")

# ------------------------------------------------- coverage restyle
cov = pd.read_csv(os.path.join(RES, "seed_coverage.csv"))
fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9))
for ax, dname in zip(axes, ["Football", "Polbooks"]):
    sub = cov[cov.dataset == dname]
    for mode, col, mk, lab in [("closed(k_hat=k_s)", "#7f7f7f", "o", "closed-world $\\hat{k}=k_s$"),
                               ("open (PHSCD-O)", PH_RED, "*", "open-world PHSCD-O")]:
        g = sub[sub["mode"] == mode].groupby("k_s")["NMI"]
        mean, sd = g.mean(), g.std().fillna(0)
        ax.plot(mean.index, mean.values, color=col, marker=mk, ms=9 if "open" in mode else 6,
                lw=2.4 if "open" in mode else 1.5, label=lab)
        ax.fill_between(mean.index, (mean - sd).values, (mean + sd).values, color=col,
                        alpha=0.15 if "open" in mode else 0.08)
        kh = sub[sub["mode"] == mode].groupby("k_s")["k_hat"].mean()
        if "open" in mode:
            for x, yv, kv in zip(mean.index, mean.values, kh.values):
                ax.annotate(f"$\\hat{{k}}$={kv:.0f}", (x, yv), textcoords="offset points",
                            xytext=(0, 8), ha="center", fontsize=8, color=PH_RED)
    ax.set_xlabel(r"number of seed-covered communities $k_s$")
    ax.set_title(f"({chr(97+axes.tolist().index(ax))}) {dname}", fontsize=11)
    ax.legend(frameon=False, fontsize=8.6, loc="lower right")
axes[0].set_ylabel("NMI (mean $\\pm$ std, 3 runs)")
save(fig, "fig12_coverage")

# ------------------------------------------------- (p,q) contour
pq = pd.read_csv(os.path.join(RES, "sensitivity_pq.csv"))
fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
for ax, dname in zip(axes, ["Polbooks", "Football"]):
    sub = pq[pq.dataset == dname]
    P = np.sort(sub.p.unique()); Q = np.sort(sub.q.unique())
    Zm = sub.pivot(index="q", columns="p", values="NMI").loc[Q, P].values
    cf = ax.contourf(np.log2(P), np.log2(Q), Zm, levels=14, cmap="viridis")
    cl = ax.contour(np.log2(P), np.log2(Q), Zm, levels=7, colors="white", linewidths=0.5, alpha=0.7)
    ax.clabel(cl, fontsize=7, fmt="%.3f")
    ax.plot(0, 1, marker="*", ms=17, color=PH_RED, mec="white", mew=1.1)
    ax.annotate("default", (0, 1), textcoords="offset points", xytext=(8, 6), color=PH_RED, fontsize=9)
    ax.set_xticks(np.log2(P)); ax.set_xticklabels([str(p) for p in P])
    ax.set_yticks(np.log2(Q)); ax.set_yticklabels([str(q) for q in Q])
    ax.set_xlabel("$p$"); ax.set_ylabel("$q$")
    ax.set_title(f"({chr(97+axes.tolist().index(ax))}) {dname}: NMI range "
                 f"{Zm.min():.3f}–{Zm.max():.3f}", fontsize=10.5)
    fig.colorbar(cf, ax=ax, shrink=0.85, label="NMI")
save(fig, "fig13_pq_contour")

# ------------------------------------------------- seed-ratio heatmap
sr = pd.read_csv(os.path.join(RES, "sensitivity_seedratio.csv"))
print(sr.columns.tolist(), sr.head(2), flush=True)
