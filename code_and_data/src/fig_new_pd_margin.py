# -*- coding: utf-8 -*-
"""Fig.2-new (a): persistence diagram of Football embedding (H0)."""
import sys, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import squareform
import datasets
from phscd import node2vec_embed

FIG = os.path.join(os.path.dirname(__file__), "..", "figures")
G, y = datasets.load_gml("football")
nodes, Z = node2vec_embed(G, dim=64, num_walks=10, walk_length=40, p=1.0, q=2.0,
                          window=10, epochs=5, seed=0)
# cosine distance matrix with kNN sparsification (same as PHSCD)
Zn = Z / np.linalg.norm(Z, axis=1, keepdims=True)
S = Zn @ Zn.T
D = 1.0 - S
np.fill_diagonal(D, 0.0)
knn = 10
n = len(nodes)
knn_mask = np.zeros_like(D, dtype=bool)
idx = np.argsort(D, axis=1)[:, :knn + 1]
for i in range(n):
    knn_mask[i, idx[i]] = True
knn_mask |= knn_mask.T
Ds = np.where(knn_mask, D, 1e6)
np.fill_diagonal(Ds, 0.0)
mst = minimum_spanning_tree(Ds).tocoo()
w = np.sort(mst.data)[::-1]          # death times descending
# H0 diagram: birth=0, death=w (ascending for plot)
deaths = np.sort(mst.data)
fig, ax = plt.subplots(figsize=(5.2, 4.8))
ax.scatter(np.zeros_like(deaths), deaths, s=26, c="#d62728", alpha=0.75, edgecolors="white",
           linewidths=0.4, zorder=3, label="$H_0$ classes")
lims = [0, deaths.max() * 1.08]
ax.plot(lims, lims, "--", c="0.4", lw=1.2, zorder=2, label="diagonal $b=d$")
ax.fill_between(lims, lims, lims[1], color="0.92", zorder=1)
ax.set_xlim(lims); ax.set_ylim(lims)
ax.set_xlabel("Birth $\\varepsilon$", fontsize=12)
ax.set_ylabel("Death $\\varepsilon$", fontsize=12)
ax.set_title("Persistence diagram of $H_0$ classes (Football embedding)", fontsize=12)
ax.legend(loc="lower right", fontsize=10, framealpha=0.9)
# annotate long bars
dsc = np.sort(deaths)[::-1]
th = 0.5 * (dsc[10] + dsc[11])          # midpoint between 11th and 12th largest deaths
ax.axhline(th, color="#1f77b4", ls=":", lw=1.2)
ax.text(lims[1]*0.02, th*1.03, "gap after the 11 long-lived classes\n(11 late deaths + 1 immortal class = 12 components)",
        color="#1f77b4", fontsize=9)
ax.text(lims[1]*0.55, lims[1]*0.30, "short-lived (noise)", fontsize=10, color="0.35")
ax.text(lims[1]*0.02, lims[1]*0.88, "long-lived (structure)", fontsize=10, color="#d62728")
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig2b_persistence_diagram.png"), dpi=300)
plt.savefig(os.path.join(FIG, "fig2b_persistence_diagram.pdf"))
print("saved fig2b; n_deaths:", len(deaths), "11th/12th deaths:", round(dsc[10],4), round(dsc[11],4))
