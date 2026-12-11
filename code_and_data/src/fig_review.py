# -*- coding: utf-8 -*-
"""New figures: seed robustness (Fig. 11) and partial-coverage curves (Fig. 12)."""
import sys, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd

FIG = os.path.join(os.path.dirname(__file__), "..", "figures")
RES = os.path.join(os.path.dirname(__file__), "..", "results")
rob = pd.read_csv(os.path.join(RES, "seed_robustness.csv"))
cov = pd.read_csv(os.path.join(RES, "seed_coverage.csv"))
real = pd.read_csv(os.path.join(RES, "real_results.csv"))

# ---------------- Fig. 11: seed robustness ----------------
clean = real[real.method == "PHSCD"].set_index("dataset")["NMI"].to_dict()
clean_std = real[real.method == "PHSCD"].set_index("dataset")["NMI_std"].to_dict()
ds = ["Karate", "Polbooks", "Football"]
settings = ["stratified (clean)", "random (non-stratified)", "noisy labels (10%)"]
COL = ["#1f77b4", "#2ca02c", "#d62728"]
g = rob.groupby(["dataset", "setting"])["NMI"].agg(["mean", "std"])
fig, ax = plt.subplots(figsize=(8.8, 4.6))
x = np.arange(len(ds)); w = 0.26
for i, (st, col) in enumerate(zip(settings, COL)):
    means, stds = [], []
    for d in ds:
        if i == 0:
            means.append(clean[d]); stds.append(clean_std[d])
        else:
            key = "random" if "random" in st else "noisy10"
            means.append(g.loc[(d, key), "mean"]); stds.append(g.loc[(d, key), "std"])
    ax.bar(x + (i - 1) * w, means, w, yerr=stds, capsize=3.5, color=col, alpha=0.88,
           label=st, error_kw=dict(elinewidth=1.1))
    for j, m_ in enumerate(means):
        ax.text(x[j] + (i - 1) * w, m_ + 0.02, f"{m_:.2f}", ha="center", fontsize=7.8)
ax.set_xticks(x); ax.set_xticklabels(ds, fontsize=11)
ax.set_ylabel("NMI (mean ± std, 3 runs)"); ax.set_ylim(0, 1.08)
ax.legend(fontsize=9, loc="lower right"); ax.grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig_seed_robust.png"), dpi=300, bbox_inches="tight")
plt.savefig(os.path.join(FIG, "fig_seed_robust.pdf"), bbox_inches="tight"); plt.close()

# ---------------- Fig. 12: partial coverage ----------------
fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
for ax, dname, ktrue in [(axes[0], "Football", 12), (axes[1], "Polbooks", 3)]:
    sub = cov[cov.dataset == dname]
    for mode, col, lab in [("closed(k_hat=k_s)", "#7f7f7f", r"closed-world $\hat{k}=k_s$"),
                           ("open (PHSCD-O)", "#d62728", "open-world PHSCD-O")]:
        gg = sub[sub["mode"] == mode].groupby("k_s")["NMI"].agg(["mean", "std"])
        ax.plot(gg.index, gg["mean"], "o-", color=col, lw=2, ms=5.5, label=lab)
        ax.fill_between(gg.index, gg["mean"] - gg["std"], gg["mean"] + gg["std"], color=col, alpha=0.15)
    # estimated k by PHSCD-O (secondary markers)
    ggk = sub[sub["mode"] == "open (PHSCD-O)"].groupby("k_s")["k_hat"].mean()
    for ks_, kh_ in ggk.items():
        ax.annotate(f"$\\hat{{k}}$={kh_:.0f}", (ks_, sub[(sub["mode"] == "open (PHSCD-O)") & (sub.k_s == ks_)]["NMI"].mean()),
                    textcoords="offset points", xytext=(2, 8), fontsize=7.5, color="#d62728")
    ax.axvline(ktrue, color="#2c3e50", ls=":", lw=1.2)
    ax.text(ktrue - 0.15, 0.03, f"$k_{{true}}$={ktrue}", rotation=90, fontsize=8.5, va="bottom", ha="right")
    ax.set_xlabel("Number of seed-covered communities $k_s$")
    ax.set_ylabel("NMI (mean ± std, 3 runs)")
    ax.set_title(f"({chr(97 + axes.tolist().index(ax))}) {dname}", fontsize=12)
    ax.grid(alpha=0.3); ax.legend(fontsize=9, loc="lower right")
    ax.set_ylim(-0.03, 1.02)
axes[0].set_xticks([2, 3, 4, 6, 8, 10, 12])
axes[1].set_xticks([1, 2, 3])
plt.tight_layout(); plt.savefig(os.path.join(FIG, "fig_coverage.png"), dpi=300, bbox_inches="tight")
plt.savefig(os.path.join(FIG, "fig_coverage.pdf"), bbox_inches="tight"); plt.close()
print("saved fig_seed_robust, fig_coverage")
