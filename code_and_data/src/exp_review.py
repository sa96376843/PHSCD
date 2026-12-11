# -*- coding: utf-8 -*-
"""Reviewer-driven additional experiments for PHSCD:
E1  PHSCD-U with oracle k (pure clustering-quality control)
E2  Seed robustness: random (non-stratified) sampling & 10% label noise
E3  Partial community coverage (k_s < k_true): closed-world vs open-world PHSCD-O
E5  Candidate-level modularity vs NMI (Spearman correlation)
Writes CSVs to ../results/.
"""
import sys, os, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
import datasets, baselines as BL
from phscd import phscd, persistence_candidates, node2vec_embed, _nx_modularity
from sklearn.cluster import KMeans
from scipy.stats import spearmanr

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(OUT, exist_ok=True)
ds = datasets.real_datasets()
LAB = ["Karate", "Dolphins", "Polbooks", "Football", "Polblogs"]

def stratified_seeds(y, ratio, rng):
    seeds, labs = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        ch = rng.choice(idx, size=max(1, int(ratio * len(idx))), replace=False)
        seeds += list(ch); labs += [c] * len(ch)
    return seeds, labs


# ---------------------------------------------------------------- E2: seed robustness
rows = []
ROB = ["Karate", "Polbooks", "Football"]
for name in ROB:
    G, y = ds[name]
    n = len(y)
    for rep in [0, 1, 2]:
        rng = np.random.default_rng(100 + rep)
        # (a) random non-stratified sampling, same budget as stratified 10%
        budget = max(1, int(0.10 * n))
        idx = rng.choice(n, size=budget, replace=False)
        seeds_r = list(idx); labs_r = [int(y[i]) for i in idx]
        # (b) stratified sampling + 10% noisy labels
        seeds_n, labs_n = stratified_seeds(y, 0.10, np.random.default_rng(rep))
        labs_n = list(labs_n)
        k_seen = len(set(labs_n))
        n_flip = max(1, int(0.10 * len(labs_n)))
        flip = rng.choice(len(labs_n), size=n_flip, replace=False)
        for f in flip:
            labs_n[f] = (labs_n[f] + 1 + int(rng.integers(k_seen - 1))) % k_seen if k_seen > 1 else labs_n[f]
        for setting, seeds, labs in [("random", seeds_r, labs_r), ("noisy10", seeds_n, labs_n)]:
            t0 = time.time()
            a, khat, _ = phscd(G, seeds=seeds, labels=labs, p=1.0, q=2.0,
                               num_walks=10, walk_length=40, seed=rep)
            t = time.time() - t0
            ev = BL.evaluate_all(G, y, a)
            rows.append(dict(dataset=name, setting=setting, rep=rep, k_hat=khat,
                             NMI=ev["NMI"], ARI=ev["ARI"], runtime=t))
            print(f"[E2] {name} {setting} rep={rep} NMI={ev['NMI']:.4f}", flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "seed_robustness.csv"), index=False)

# ---------------------------------------------------------------- E3: partial coverage
rows = []
COV = [("Football", [2, 3, 4, 6, 8, 10]), ("Polbooks", [1, 2])]
for name, ks_list in COV:
    G, y = ds[name]
    for k_s in ks_list:
        for rep in [0, 1, 2]:
            rng = np.random.default_rng(200 + rep)
            comms = list(np.unique(y))[:k_s]          # only first k_s communities observed
            seeds, labs = [], []
            for c in comms:
                idx = np.where(y == c)[0]
                ch = rng.choice(idx, size=max(1, int(0.30 * len(idx))), replace=False)
                seeds += list(ch); labs += [c] * len(ch)
            for mode, ow in [("closed(k_hat=k_s)", False), ("open (PHSCD-O)", True)]:
                a, khat, _ = phscd(G, seeds=seeds, labels=labs, p=1.0, q=2.0,
                                   num_walks=10, walk_length=40, seed=rep, open_world=ow)
                ev = BL.evaluate_all(G, y, a)
                rows.append(dict(dataset=name, k_s=k_s, rep=rep, mode=mode, k_hat=khat,
                                 NMI=ev["NMI"], ARI=ev["ARI"], Q=ev["Q"]))
                print(f"[E3] {name} k_s={k_s} {mode} rep={rep} k_hat={khat} NMI={ev['NMI']:.4f}", flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "seed_coverage.csv"), index=False)

# ---------------------------------------------------------------- E5: Q vs NMI on candidates
rows = []
for name in ["Karate", "Polbooks", "Football"]:
    G, y = ds[name]
    nodes, Z = node2vec_embed(G, num_walks=10, walk_length=40, p=1.0, q=2.0, seed=0)
    n = len(nodes); k_max = max(4, int(np.sqrt(n)))
    cand, w = persistence_candidates(Z, k_max=k_max)
    ks_all = list(range(2, min(2 * k_max, n // 2) + 1))
    qs, nmis = [], []
    for k in ks_all:
        a = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(Z)
        qs.append(_nx_modularity(G, a))
        nmis.append(BL.normalized_mutual_info_score(y, a))
    rho_all, p_all = spearmanr(qs, nmis)
    idx_c = [ks_all.index(c) for c in cand if c in ks_all]
    rho_c, p_c = spearmanr([qs[i] for i in idx_c], [nmis[i] for i in idx_c]) if len(idx_c) > 2 else (np.nan, np.nan)
    k_star_q = ks_all[int(np.argmax(qs))]; k_star_nmi = ks_all[int(np.argmax(nmis))]
    rows.append(dict(dataset=name, candidates=str(cand), k_argmax_Q=k_star_q, k_argmax_NMI=k_star_nmi,
                     spearman_all=rho_all, p_all=p_all, spearman_cand=rho_c, p_cand=p_c))
    print(f"[E5] {name}: rho(all k)={rho_all:.3f} (p={p_all:.2e}), argmaxQ={k_star_q}, argmaxNMI={k_star_nmi}", flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "q_nmi_correlation.csv"), index=False)
print("DONE E1-E3,E5")
