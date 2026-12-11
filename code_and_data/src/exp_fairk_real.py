# -*- coding: utf-8 -*-
"""Fair-comparison experiment: equip Spectral and N2V+KM with ESTIMATED k.

Two k-estimators are used, both blind to ground truth:
  (1) PHSCD-U persistence estimate  (k_hat from the PH persistent-homology
      module, unsupervised path; the embedding is shared with the N2V+KM run);
  (2) Gap statistic (Tibshirani et al. 2001) on the same embedding for
      N2V+KM, and on the normalized-Laplacian spectral embedding for Spectral.

Outputs: results/fairk_real.csv  (one row per dataset/method/rep)
"""
import sys, os, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
import datasets, baselines as BL
from phscd import node2vec_embed, persistence_candidates, _nx_modularity
from sklearn.cluster import KMeans, SpectralClustering

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
REPS = [0, 1, 2]
KMAX_CAP = 25
B_REFS = 10          # gap-statistic reference datasets
rng0 = np.random.default_rng(12345)


def gap_statistic(X, k_list, seed=0, B=B_REFS):
    """Classic gap statistic with uniform reference over the bounding box.
    Returns k maximizing Gap(k)."""
    rng = np.random.default_rng(seed)
    mins, maxs = X.min(0), X.max(0)
    gaps = []
    for k in k_list:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        Wk = km.inertia_ / len(X)
        refW = []
        for b in range(B):
            R = rng.uniform(mins, maxs, size=X.shape)
            kmr = KMeans(n_clusters=k, n_init=3, random_state=seed + b).fit(R)
            refW.append(kmr.inertia_ / len(X))
        gaps.append(np.log(np.mean(refW)) - np.log(Wk + 1e-12))
    return k_list[int(np.argmax(gaps))], [round(g, 4) for g in gaps]


def spectral_embed(G, k):
    A = np.asarray(__import__("networkx").to_numpy_array(G))
    deg = A.sum(1)
    Dm12 = np.diag(1.0 / np.sqrt(np.maximum(deg, 1)))
    Lsym = Dm12 @ A @ Dm12
    vals, vecs = np.linalg.eigh(Lsym)
    idx = np.argsort(vals)[::-1]  # largest eigenvectors of normalized adjacency
    return vecs[:, idx[:k]]


def run_spectral_with_k(G, k, seed=0):
    A = np.asarray(__import__("networkx").to_numpy_array(G))
    A_aff = A / (A.max() + 1e-12)
    sc = SpectralClustering(n_clusters=k, affinity="precomputed",
                            assign_labels="kmeans", random_state=seed)
    return sc.fit_predict(A_aff)


ds = datasets.real_datasets()
rows = []
for name in ["Karate", "Dolphins", "Polbooks", "Football", "Polblogs"]:
    G, y = ds[name]
    n = G.number_of_nodes()
    k_max = min(KMAX_CAP, max(4, int(np.sqrt(n)) + 4))
    k_list = list(range(2, k_max + 1))
    print("=" * 16, name, "k_max", k_max, flush=True)
    for rep in REPS:
        nodes, Z = node2vec_embed(G, dim=64, num_walks=10, walk_length=40,
                                  p=1.0, q=2.0, window=5, epochs=5, seed=rep)
        # (1) PHSCD-U persistence estimate on this embedding
        cand, _ = persistence_candidates(Z, k_max=max(4, int(np.sqrt(n))))
        best = (-np.inf, None)
        for k in cand:
            a = KMeans(n_clusters=k, n_init=10, random_state=rep).fit_predict(Z)
            q = _nx_modularity(G, a)
            if q > best[0]:
                best = (q, k)
        k_ph = best[1]
        # (2) gap statistic on the SAME embedding
        k_gap_n2v, _ = gap_statistic(Z, k_list, seed=rep)
        # (3) gap statistic on spectral embedding (dimension scan 2..k_max)
        Xs = spectral_embed(G, min(8, k_max))
        k_gap_sp, _ = gap_statistic(Xs, k_list, seed=rep)
        print(f"rep{rep}: k_ph={k_ph} k_gap_n2v={k_gap_n2v} k_gap_sp={k_gap_sp}", flush=True)
        # N2V+KM with estimated k (both variants)
        for tag, kk in [("N2V+KM+PHk", k_ph), ("N2V+KM+GapK", k_gap_n2v)]:
            a = KMeans(n_clusters=kk, n_init=10, random_state=rep).fit_predict(Z)
            ev = BL.evaluate_all(G, y, a)
            rows.append(dict(dataset=name, rep=rep, method=tag, k_used=kk, **ev))
        # Spectral with estimated k (both variants)
        for tag, kk in [("Spectral+PHk", k_ph), ("Spectral+GapK", k_gap_sp)]:
            a = run_spectral_with_k(G, kk, seed=rep)
            ev = BL.evaluate_all(G, y, a)
            rows.append(dict(dataset=name, rep=rep, method=tag, k_used=kk, **ev))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "fairk_real.csv"), index=False)

pd.DataFrame(rows).to_csv(os.path.join(OUT, "fairk_real.csv"), index=False)
print("DONE")
