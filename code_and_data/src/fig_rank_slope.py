# -*- coding: utf-8 -*-
"""Fig.10(new): mean rank of each method across the 5 labeled real datasets (rank chart)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

FIG = os.path.join(os.path.dirname(__file__), "..", "figures")
RES = os.path.join(os.path.dirname(__file__), "..", "results")
df = pd.read_csv(os.path.join(RES, "real_results.csv"))
ORDER = ["Louvain", "Leiden", "Infomap", "Greedy", "LPA", "Spectral", "N2V+KM", "PHSCD"]
labeled = ["Karate", "Dolphins", "Polbooks", "Football", "Polblogs"]
METRICS = ["NMI", "ARI", "F1", "Purity"]

ranks = {m: [] for m in ORDER}
for d in labeled:
    for met in METRICS:
        sub = df[df.dataset == d].set_index("method")[met]
        r = sub.rank(ascending=False)          # 1 = best
        for m in ORDER:
            ranks[m].append(r[m])
mean_rank = {m: float(np.mean(v)) for m, v in ranks.items()}
std_rank = {m: float(np.std(v)) for m, v in ranks.items()}

ms = sorted(ORDER, key=lambda m: mean_rank[m])
fig, ax = plt.subplots(figsize=(7.4, 4.6))
ypos = np.arange(len(ms))
colors = ["#d62728" if m == "PHSCD" else "#7f7f7f" for m in ms]
ax.barh(ypos, [mean_rank[m] for m in ms], xerr=[std_rank[m] for m in ms],
        color=colors, alpha=0.88, capsize=3, edgecolor="white")
for i, m in enumerate(ms):
    ax.text(mean_rank[m] + std_rank[m] + 0.12, i, f"{mean_rank[m]:.2f}", va="center", fontsize=10,
            fontweight="bold" if m == "PHSCD" else "normal")
ax.set_yticks(ypos); ax.set_yticklabels(ms, fontsize=11)
ax.invert_yaxis()
ax.set_xlabel("Mean rank over 5 labeled networks $\\times$ 4 metrics (lower is better)", fontsize=10.5)
ax.set_xlim(0, 9)
ax.axvline(np.mean(list(mean_rank.values())), color="0.3", ls="--", lw=1,
           label="chance-level mean rank (4.5)")
ax.legend(fontsize=9, loc="lower right")
ax.set_title("Mean rank of each method across the five labeled real networks", fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig10b_rank.png"), dpi=300)
plt.savefig(os.path.join(FIG, "fig10b_rank.pdf"))
print("saved fig10b rank chart")
for m in ms:
    print(f"{m:9s} mean rank {mean_rank[m]:.2f} +- {std_rank[m]:.2f}")
