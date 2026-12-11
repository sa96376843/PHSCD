# -*- coding: utf-8 -*-
"""Fig.9(new): margin distribution + boundary-node map on Karate (PHSCD)."""
import sys, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, networkx as nx
import datasets, baselines as BL
from phscd import phscd, node2vec_embed, seeded_kmeans, boundary_refine

FIG = os.path.join(os.path.dirname(__file__), "..", "figures")
G, y = datasets.load_karate()
n = G.number_of_nodes()
rng = np.random.default_rng(0)
seeds, labs = [], []
for c in np.unique(y):
    idx = np.where(y == c)[0]
    ch = rng.choice(idx, size=max(1, int(0.1 * len(idx))), replace=False)
    seeds += list(ch); labs += [c] * len(ch)
seeds = np.array(seeds); labs = np.array(labs)

nodes, Z = node2vec_embed(G, dim=64, num_walks=10, walk_length=40, p=1.0, q=2.0,
                          window=10, epochs=5, seed=0)
k = len(np.unique(labs))
a0 = seeded_kmeans(Z, seeds, labs, k, seed=0)
# margins
Zn = Z / np.linalg.norm(Z, axis=1, keepdims=True)
cent = np.vstack([Zn[a0 == j].mean(0) for j in range(k)])
Dmu = 1.0 - Zn @ cent.T                       # distance to centroids
d_sort = np.sort(Dmu, axis=1)
marg = d_sort[:, 1] - d_sort[:, 0] if k >= 2 else d_sort[:, 0]
thr = np.quantile(marg, 0.3)
B = np.array([u for u in range(n) if marg[u] <= thr and u not in set(seeds)])
a1, _iters = boundary_refine(G, Z, a0.copy(), seeds, labs)
mis = [u for u in range(n) if a0[u] != y[u]]

pos = nx.spring_layout(G, seed=42)
fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0))

# (a) margin distribution
ax = axes[0]
order = np.argsort(marg)
ax.fill_between(range(n), 0, marg[order], color="#1f77b4", alpha=0.35, step="mid")
ax.plot(marg[order], color="#1f77b4", lw=1.6, label=r"sorted margin $\gamma_u$")
ax.axhline(thr, color="#d62728", ls="--", lw=1.5,
           label=f"$\\gamma_\\beta$ = Quantile$_{{0.30}}$ = {thr:.3f}")
ax.fill_between(range(n), 0, thr, color="#d62728", alpha=0.12)
ax.text(n*0.42, thr + 0.012, "boundary candidates $\\mathcal{B}$ ($|\\mathcal{B}|\\approx\\beta n$)",
        fontsize=10, color="#d62728")
ax.set_xlabel("Node rank (sorted by margin)", fontsize=11)
ax.set_ylabel("Classification margin $\\gamma_u$", fontsize=11)
ax.set_title("(a) Margin distribution and boundary threshold", fontsize=12)
ax.legend(fontsize=9.5)

# (b) boundary map
ax = axes[1]
nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.30, width=0.9)
core = [u for u in range(n) if u not in set(B) and u not in set(seeds)]
cols = ["#2ca02c" if y[u] == 0 else "#1f77b4" for u in core]
ax.scatter([pos[u][0] for u in core], [pos[u][1] for u in core],
           c=cols, s=120, alpha=0.85, label="core nodes", zorder=3)
bcols = ["#2ca02c" if y[u] == 0 else "#1f77b4" for u in B]
ax.scatter([pos[u][0] for u in B], [pos[u][1] for u in B], facecolors="none",
           edgecolors=bcols, s=300, linewidths=2.2, label="boundary nodes (low margin)", zorder=4)
ax.scatter([pos[u][0] for u in seeds], [pos[u][1] for u in seeds], marker="s",
           c="black", s=90, label="seeds (hard constraints)", zorder=5)
if mis:
    ax.scatter([pos[u][0] for u in mis], [pos[u][1] for u in mis], marker="x",
               c="#d62728", s=260, linewidths=3.5, label="misclassified (before refinement)", zorder=6)
nmi0 = BL.normalized_mutual_info_score(y, a0); nmi1 = BL.normalized_mutual_info_score(y, a1)
ax.set_title("(b) Boundary-node map on Karate\n"
             f"(before refinement: NMI={nmi0:.3f} → after: NMI={nmi1:.3f})", fontsize=11.5)
ax.legend(fontsize=9, loc="upper left")
ax.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig9b_margin.png"), dpi=300, bbox_inches="tight")
plt.savefig(os.path.join(FIG, "fig9b_margin.pdf"), bbox_inches="tight")
print("saved fig9b; |B| =", len(B), "misclassified before refine:", len(mis),
      "NMI", round(nmi0, 4), "->", round(nmi1, 4))
