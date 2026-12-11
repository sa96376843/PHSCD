# -*- coding: utf-8 -*-
"""Fig.7-new: (p,q) sensitivity as 3D surfaces (Polbooks, Football)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa
import pandas as pd
import numpy as np

FIG = os.path.join(os.path.dirname(__file__), "..", "figures")
RES = os.path.join(os.path.dirname(__file__), "..", "results")
df = pd.read_csv(os.path.join(RES, "sensitivity_pq.csv"))
PQ = [0.25, 0.5, 1.0, 2.0, 4.0]
X, Y = np.meshgrid(np.log2(PQ), np.log2(PQ))   # log-spaced axes

fig = plt.figure(figsize=(12.5, 5.0))
for k, (name, ttl, zlim) in enumerate([("Polbooks", "(a) Polbooks", (0.54, 0.60)),
                                        ("Football", "(b) Football", (0.90, 0.915))]):
    M = np.zeros((5, 5))
    for i, p in enumerate(PQ):
        for j, q in enumerate(PQ):
            M[i, j] = df[(df.dataset == name) & (df.p == p) & (df.q == q)]["NMI"].mean()
    ax = fig.add_subplot(1, 2, k + 1, projection="3d")
    surf = ax.plot_surface(X, Y, M.T, cmap="viridis", edgecolor="k", lw=0.4,
                           antialiased=True, alpha=0.95)
    ax.contour(X, Y, M.T, zdir="z", offset=zlim[0], cmap="viridis", linewidths=1.0)
    ax.set_xticks(np.log2(PQ)); ax.set_xticklabels([str(v) for v in PQ], fontsize=9)
    ax.set_yticks(np.log2(PQ)); ax.set_yticklabels([str(v) for v in PQ], fontsize=9)
    ax.set_zlim(*zlim)
    ax.set_xlabel("$p$", fontsize=11, labelpad=6)
    ax.set_ylabel("$q$", fontsize=11, labelpad=6)
    ax.set_zlabel("NMI", fontsize=11, labelpad=6)
    ax.set_title(ttl, fontsize=12, pad=8)
    ax.view_init(elev=22, azim=-128)
    fig.colorbar(surf, ax=ax, shrink=0.55, pad=0.08, label="NMI")

plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig7_pq_3d.png"), dpi=300, bbox_inches="tight")
plt.savefig(os.path.join(FIG, "fig7_pq_3d.pdf"), bbox_inches="tight")
print("saved fig7 3D")
