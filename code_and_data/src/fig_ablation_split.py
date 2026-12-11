# -*- coding: utf-8 -*-
"""Per-ablation figures: Fig.6(a)-(d) = one 2x2 grid (each subplot one ablated module)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

FIG = os.path.join(os.path.dirname(__file__), "..", "figures")
RES = os.path.join(os.path.dirname(__file__), "..", "results")
df = pd.read_csv(os.path.join(RES, "ablation_results.csv"))
DS = ["Karate", "Dolphins", "Polbooks", "Football", "Polblogs", "LFR(mu=0.4)"]
DSX = ["Karate", "Dolphins", "Polbooks", "Football", "Polblogs", "LFR ($\\mu$=0.4)"]
VARIANTS = [("w/o persistence", "PHSCD vs. w/o persistence"),
            ("w/o seeds", "PHSCD vs. w/o seeds"),
            ("w/o refinement", "PHSCD vs. w/o refinement"),
            ("w/o bias (p=q=1)", "PHSCD vs. w/o bias ($p{=}q{=}1$)")]

fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6))
x = np.arange(len(DS)); wdt = 0.38
for ax, (v, ttl) in zip(axes.flat, VARIANTS):
    full = [df[(df.dataset == d) & (df.variant == "PHSCD (full)")]["NMI"].mean() for d in DS]
    abl = [df[(df.dataset == d) & (df.variant == v)]["NMI"].mean() for d in DS]
    b1 = ax.bar(x - wdt/2, full, wdt, color="#d62728", alpha=0.9, label="PHSCD (full)")
    b2 = ax.bar(x + wdt/2, abl, wdt, color="#7f7f7f", alpha=0.85, label=v)
    for r, val in zip(b2, abl):
        diff = val - np.array(full)[list(x).index(r.get_x() + wdt/2 - wdt/2)] if False else None
    for xi, (f_, a_) in enumerate(zip(full, abl)):
        d_ = a_ - f_
        ax.annotate(f"{d_:+.3f}", (x[xi] + wdt/2, a_ + 0.012), ha="center", fontsize=8.5,
                    color="#d62728" if d_ < -0.001 else ("#2ca02c" if d_ > 0.001 else "0.4"))
    ax.set_xticks(x); ax.set_xticklabels(DSX, fontsize=9, rotation=18)
    ax.set_ylim(0, 1.08); ax.set_ylabel("NMI", fontsize=11)
    ax.set_title(ttl, fontsize=11.5)
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(os.path.join(FIG, "fig6_ablation_grid.png"), dpi=300)
plt.savefig(os.path.join(FIG, "fig6_ablation_grid.pdf"))
print("saved fig6 grid")
