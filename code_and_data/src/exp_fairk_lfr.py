# -*- coding: utf-8 -*-
"""Fair-comparison experiment on LFR: Spectral/N2V+KM with ESTIMATED k.

Estimators (blind to ground truth):
  (1) PHSCD-U persistence estimate on the node2vec embedding;
  (2) Gap statistic on the same embedding (N2V+KM) or on the spectral
      embedding (Spectral).

Outputs: results/fairk_lfr.csv
"""
import sys, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd
import datasets, baselines as BL
from phscd import node2vec_embed, persistence_candidates, _nx_modularity
from sklearn.cluster import KMeans, SpectralClustering
from exp_fairk_real import gap_statistic, spectral_embed, run_spectral_with_k

OUT = os.path.join(os.path.dirname(__file__), "..", "results")
MUS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
REPS = [0, 1, 2]

rows = []
for mu in MUS:
    for rep in REPS:
        G, y = datasets.lfr_benchmark(mu, n=1000, seed=rep)
        n = G.number_of_nodes()
        k_list = list(range(2, 26))
        nodes, Z = node2vec_embed(G, dim=64, num_walks=10, walk_length=40,
                                  p=1.0, q=2.0, window=5, epochs=5, seed=rep)
        cand, _ = persistence_candidates(Z, k_max=max(4, int(np.sqrt(n))))
        best = (-np.inf, None)
        for k in cand:
            a = KMeans(n_clusters=k, n_init=10, random_state=rep).fit_predict(Z)
            q = _nx_modularity(G, a)
            if q > best[0]:
                best = (q, k)
        k_ph = best[1]
        k_gap_n2v, _ = gap_statistic(Z, k_list, seed=rep)
        Xs = spectral_embed(G, 8)
        k_gap_sp, _ = gap_statistic(Xs, k_list, seed=rep)
        print(f"mu={mu} rep={rep}: k_ph={k_ph} k_gap_n2v={k_gap_n2v} k_gap_sp={k_gap_sp}", flush=True)
        for tag, kk in [("N2V+KM+PHk", k_ph), ("N2V+KM+GapK", k_gap_n2v)]:
            a = KMeans(n_clusters=kk, n_init=10, random_state=rep).fit_predict(Z)
            ev = BL.evaluate_all(G, y, a)
            rows.append(dict(mu=mu, rep=rep, method=tag, k_used=kk, **ev))
        for tag, kk in [("Spectral+PHk", k_ph), ("Spectral+GapK", k_gap_sp)]:
            a = run_spectral_with_k(G, kk, seed=rep)
            ev = BL.evaluate_all(G, y, a)
            rows.append(dict(mu=mu, rep=rep, method=tag, k_used=kk, **ev))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "fairk_lfr.csv"), index=False)

pd.DataFrame(rows).to_csv(os.path.join(OUT, "fairk_lfr.csv"), index=False)
print("DONE")
