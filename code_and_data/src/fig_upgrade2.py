# -*- coding: utf-8 -*-
"""Upgraded figure set part 2: embedding ellipse, chord diagrams, ablation heatmap,
seed-ratio heatmap, stage donuts + scalability panel, slopegraph runtime."""
import sys, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.patches import Ellipse, Arc, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap, Normalize
import networkx as nx
import datasets
from phscd import node2vec_embed

RES = os.path.join(os.path.dirname(__file__), "..", "results")
FIG = os.path.join(os.path.dirname(__file__), "..", "figures")

rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.28, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "figure.facecolor": "white",
})
PH_RED = "#d62728"

def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)
    print("saved", name, flush=True)

# ================= fig8: Football embedding with confidence ellipses =========
ds = datasets.real_datasets()
G, y = ds["Football"]
nodes, Z = node2vec_embed(G, dim=64, num_walks=10, walk_length=40, p=1.0, q=2.0,
                          window=5, epochs=5, seed=0)
from sklearn.decomposition import PCA
X2 = PCA(n_components=2, random_state=0).fit_transform(Z)

fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4))
cmap = plt.cm.tab20
ks = np.unique(y)
for ax, labels, ttl in [(axes[0], y, "(a) ground-truth conferences"),
                        (axes[1], None, "(b) PHSCD partition ($\\hat{k}=12$)")]:
    if labels is None:
        from phscd import seeded_kmeans
        rng = np.random.default_rng(0)
        seeds, labs = [], []
        for c in ks:
            idx = np.where(y == c)[0]
            ch = rng.choice(idx, size=max(1, int(0.10 * len(idx))), replace=False)
            seeds += list(ch); labs += [c] * len(ch)
        labels = seeded_kmeans(Z, seeds, labs, 12, seed=0)
        ax.scatter(X2[np.array(seeds), 0], X2[np.array(seeds), 1], marker="s", s=55,
                   facecolor="none", edgecolor="black", linewidth=1.4, zorder=6,
                   label="seeds")
    for i, c in enumerate(sorted(np.unique(labels))):
        P = X2[labels == c]
        ax.scatter(P[:, 0], P[:, 1], s=26, color=cmap(i % 20), alpha=0.85,
                   edgecolor="white", linewidth=0.5, zorder=4)
        if len(P) >= 3:
            cov = np.cov(P.T)
            vals, vecs = np.linalg.eigh(cov)
            ang = np.degrees(np.arctan2(*vecs[:, 1][::-1]))
            w, h = 2 * 1.5 * np.sqrt(np.maximum(vals, 1e-12))
            e = Ellipse(P.mean(0), w, h, angle=ang, facecolor=cmap(i % 20),
                        alpha=0.16, zorder=2)
            ax.add_patch(e)
    ax.set_title(ttl, fontsize=10.5)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
axes[1].legend(frameon=False, loc="lower left", fontsize=9)
save(fig, "fig8_embed_conf")

# ================= fig16: inter-community edge-flow chord ====================
def chord(ax, G, labels, title, max_comms=12):
    k = len(np.unique(labels))
    M = np.zeros((k, k))
    edges = list(G.edges())
    for u, v in edges:
        i, j = labels[u], labels[v]
        M[i, j] += 1
        if i != j:
            M[j, i] += 1
    ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.25, 1.25)
    ax.set_aspect("equal"); ax.axis("off")
    gap = 0.06
    sizes = M.sum(1) / 2  # per-community edge volume (incl. internal once)
    total = sizes.sum()
    ang0 = 90
    arcs = []
    for i in range(k):
        span = 360 * (sizes[i] / total) - np.degrees(gap)
        th1, th2 = ang0 - span, ang0
        arcs.append((np.radians(th1), np.radians(th2)))
        arc = Arc((0, 0), 2, 2, theta1=th1, theta2=th2, lw=13, color=plt.cm.tab20(i % 20))
        ax.add_patch(arc)
        mid = np.radians((th1 + th2) / 2)
        ax.text(1.13 * np.cos(mid), 1.13 * np.sin(mid), f"C{i+1}", ha="center",
                va="center", fontsize=8.5, fontweight="bold",
                color=plt.cm.tab20(i % 20))
        ang0 = th1
    norm = Normalize(vmin=0, vmax=M[np.triu_indices(k, 1)].max() + 1e-9)
    for i in range(k):
        for j in range(i + 1, k):
            w = M[i, j]
            if w <= 0:
                continue
            a1 = np.mean(arcs[i]); a2 = np.mean(arcs[j])
            p1 = np.array([np.cos(a1), np.sin(a1)])
            p2 = np.array([np.cos(a2), np.sin(a2)])
            arr = FancyArrowPatch(p1, p2, connectionstyle="arc3,rad=0.35",
                                  arrowstyle="-", lw=0.8 + 3.5 * norm(w),
                                  color="#555555", alpha=min(0.75, 0.25 + norm(w)))
            ax.add_patch(arr)
    ax.set_title(title, fontsize=10.5)

Gk, yk = ds["Karate"]
Gk = nx.convert_node_labels_to_integers(Gk)
fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.7))
chord(axes[0], Gk, yk, "(a) Karate: ground-truth 2 communities")
Gf, yf = ds["Football"]
Gf = nx.convert_node_labels_to_integers(Gf)
chord(axes[1], Gf, yf, "(b) Football: ground-truth 12 conferences")
fig.suptitle("Inter-community edge flow: arc length = edge volume, links = cross-community edges",
             fontsize=11, y=0.02)
save(fig, "fig16_chord")

# ================= fig10: ablation delta heatmap =============================
ab = pd.read_csv(os.path.join(RES, "ablation_results.csv"))
pv = ab.pivot_table(index=["dataset", "variant"], values="NMI", aggfunc="mean").reset_index()
full = pv[pv.variant == "PHSCD (full)"].set_index("dataset")["NMI"]
variants = ["w/o persistence", "w/o seeds", "w/o refinement", "w/o bias (p=q=1)"]
dsorder = ["Karate", "Dolphins", "Polbooks", "Football", "Polblogs", "LFR($\\mu$=0.4)"]
ab["dataset_disp"] = ab.dataset.replace({"LFR(mu=0.4)": "LFR($\\mu$=0.4)"})
M = np.zeros((len(dsorder), len(variants)))
for i, d in enumerate(dsorder):
    for j, v in enumerate(variants):
        val = pv[(pv.dataset == d.replace("$\\mu$", "mu")) & (pv.variant == v)]["NMI"]
        base = full[d.replace("$\\mu$", "mu")]
        M[i, j] = (val.iloc[0] - base) if len(val) else np.nan
fig, ax = plt.subplots(figsize=(7.8, 4.2))
vmax = max(abs(np.nanmin(M)), abs(np.nanmax(M)))
cmap = LinearSegmentedColormap.from_list("dl", ["#b2182b", "#f7f7f7", "#2166ac"])
im = ax.imshow(M, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
ax.set_xticks(range(len(variants))); ax.set_xticklabels(variants, rotation=18, ha="right")
ax.set_yticks(range(len(dsorder))); ax.set_yticklabels(dsorder)
for i in range(len(dsorder)):
    for j in range(len(variants)):
        ax.text(j, i, f"{M[i,j]:+.3f}", ha="center", va="center", fontsize=9,
                color="white" if abs(M[i, j]) > 0.55 * vmax else "#333333")
ax.grid(False)
fig.colorbar(im, ax=ax, shrink=0.85, label="$\\Delta$NMI vs. full model")
ax.set_title("Ablation: NMI change relative to the full PHSCD model", fontsize=11.5)
save(fig, "fig10_ablation_heat")

# ================= fig14: seed-ratio heatmap =================================
sr = pd.read_csv(os.path.join(RES, "sensitivity_seedratio.csv"))
dsr = ["Polbooks", "Football", "Polblogs"]
ratios = sorted(sr.ratio.unique())
M = np.zeros((len(dsr), len(ratios)))
Sd = np.zeros_like(M)
for i, d in enumerate(dsr):
    for j, r in enumerate(ratios):
        sub = sr[(sr.dataset == d) & (sr.ratio == r)]
        M[i, j] = sub.NMI.iloc[0]; Sd[i, j] = sub.NMI_std.iloc[0]
fig, ax = plt.subplots(figsize=(7.6, 3.4))
im = ax.imshow(M, cmap="viridis", aspect="auto", vmin=0.5, vmax=0.95)
ax.set_xticks(range(len(ratios)))
ax.set_xticklabels([f"{int(r*100)}%" for r in ratios])
ax.set_yticks(range(len(dsr))); ax.set_yticklabels(dsr)
for i in range(len(dsr)):
    for j in range(len(ratios)):
        ax.text(j, i, f"{M[i,j]:.3f}\n±{Sd[i,j]:.3f}", ha="center", va="center",
                fontsize=8.2, color="white" if M[i, j] < 0.72 else "#222222")
ax.grid(False)
ax.set_xlabel("seed ratio $\\rho$")
fig.colorbar(im, ax=ax, shrink=0.9, label="NMI")
ax.set_title("Effect of the labelled-seed ratio on detection accuracy (3-run mean ± std)", fontsize=11)
save(fig, "fig14_seed_heatmap")

# ================= fig15: stage donuts + scaling =============================
st = pd.read_csv(os.path.join(RES, "stage_breakdown.csv"))
rt = pd.read_csv(os.path.join(RES, "runtime_results.csv"))
fig = plt.figure(figsize=(9.6, 4.2))
gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.35], wspace=0.32)
stages = [("t_embed", "embedding", "#1f78b4"), ("t_sim", "similarity+kNN", "#a6cee3"),
          ("t_mst", "MST (persistence)", "#33a02c"), ("t_cand", "candidate eval.", "#b2df8a"),
          ("t_refine", "boundary refinement", "#fb9a99")]
for idx, axn in enumerate([0, 1, 2]):
    ax = fig.add_subplot(gs[0, axn])
    row = st[st.n == [1000, 2000, 4000][idx]].iloc[0]
    vals = [row[c] for c, _, _ in stages]
    cols = [c for _, _, c in stages]
    wedges, _ = ax.pie(vals, colors=cols, startangle=90,
                       wedgeprops=dict(width=0.42, edgecolor="white"))
    ax.text(0, 0.06, f"n={int(row.n)}", ha="center", fontsize=11, fontweight="bold")
    ax.text(0, -0.16, f"{row.total:.0f}s", ha="center", fontsize=9, color="#555555")
ax = fig.add_subplot(gs[0, 3])
for m, c, mk in [("Louvain", "#7f7f7f", "o"), ("Leiden", "#8c564b", "s"),
                 ("Infomap", "#9467bd", "^"), ("Spectral", "#e377c2", "P"),
                 ("N2V+KM", "#1f77b4", "X"), ("PHSCD", PH_RED, "*")]:
    sub = rt[rt.method == m].sort_values("n")
    ax.plot(sub.n, sub.runtime, marker=mk, ms=8 if m == "PHSCD" else 5.5,
            lw=2.2 if m == "PHSCD" else 1.3, color=c, label=m)
ax.set_yscale("log"); ax.set_xscale("log")
ax.set_xticks([500, 1000, 2000, 4000]); ax.set_xticklabels(["500", "1k", "2k", "4k"])
ax.set_xlabel("network size $n$"); ax.set_ylabel("runtime (s)")
ax.legend(frameon=False, fontsize=8, loc="upper left")
ax.set_title("runtime scaling (LFR, $\\mu$=0.4)", fontsize=10)
handles = [plt.Line2D([], [], marker="s", color=c, ls="", ms=8, label=l)
           for _, l, c in stages]
fig.legend(handles=handles, ncol=5, frameon=False, loc="lower center",
           bbox_to_anchor=(0.5, -0.04), fontsize=8.6)
fig.suptitle("Per-stage runtime breakdown (donuts) and overall scalability (right)", fontsize=12)
save(fig, "fig15_stage_donut")
print("ALL DONE")
