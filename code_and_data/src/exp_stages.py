# -*- coding: utf-8 -*-
"""E4: fine-grained per-stage runtime breakdown of PHSCD on LFR networks."""
import sys, os, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
import datasets, baselines as BL
from phscd import (node2vec_embed, persistence_candidates, seeded_kmeans,
                   boundary_refine, _cosine_sim, _nx_modularity)
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.sparse import csr_matrix
from sklearn.cluster import KMeans

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
rows = []
for n in [1000, 2000, 4000]:
    G, y = datasets.lfr_benchmark(0.4, n=n, seed=0)
    k_true = len(np.unique(y))
    # stage 1: walks + embedding training
    t0 = time.time(); nodes, Z = node2vec_embed(G, num_walks=10, walk_length=40, p=1.0, q=2.0, seed=0)
    t_embed = time.time() - t0
    # stage 2: similarity + kNN sparsification
    t0 = time.time()
    S = _cosine_sim(Z); D = 1.0 - S
    k_nn = 10
    knn = np.full_like(D, np.inf)
    idx = np.argsort(D, axis=1)[:, :k_nn + 1]
    r_ = np.repeat(np.arange(n), k_nn + 1)
    knn[r_, idx.ravel()] = D[r_, idx.ravel()]
    knn = np.minimum(knn, knn.T)
    t_sim = time.time() - t0
    # stage 3: MST (persistent homology)
    t0 = time.time()
    mst = minimum_spanning_tree(csr_matrix(knn)).tocoo()
    t_mst = time.time() - t0
    # stage 4: candidate evaluation (persistence candidates x k-means + modularity)
    t0 = time.time()
    cand, _ = persistence_candidates(Z, k_max=max(4, int(np.sqrt(n))))
    best = (None, -np.inf)
    for k in cand:
        a = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(Z)
        q_mod = _nx_modularity(G, a)
        if q_mod > best[1]:
            best = (a, q_mod)
    t_cand = time.time() - t0
    # stage 5: boundary refinement
    t0 = time.time()
    a2, _ = boundary_refine(G, Z, best[0].copy(), [], [])
    t_ref = time.time() - t0
    rows.append(dict(n=n, t_embed=t_embed, t_sim=t_sim, t_mst=t_mst,
                     t_cand=t_cand, t_refine=t_ref, total=t_embed + t_sim + t_mst + t_cand + t_ref))
    print(f"[E4] n={n}: embed={t_embed:.1f}s sim+knn={t_sim:.1f}s mst={t_mst:.2f}s cand={t_cand:.1f}s refine={t_ref:.1f}s", flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, "stage_breakdown.csv"), index=False)
print("DONE E4")
