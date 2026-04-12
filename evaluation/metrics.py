from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

logger = logging.getLogger(__name__)


def cluster_size_distribution(labels: np.ndarray) -> dict[str, Any]:
    unique, counts = np.unique(labels, return_counts=True)
    total = len(labels)
    dist = {
        int(c): {"count": int(n), "pct": float(n / total)}
        for c, n in zip(unique, counts)
    }
    return {"total_customers": int(total), "by_cluster": dist}


def stability_across_seeds(
    X: np.ndarray,
    n_clusters: int,
    base_seed: int,
    n_runs: int,
    n_init: int,
    max_iter: int,
) -> dict[str, float]:
    """
    Mean / std Adjusted Rand Index vs baseline labels (base_seed).
    Higher mean ARI => partitions more stable to seed changes.
    """
    base = KMeans(
        n_clusters=n_clusters,
        random_state=base_seed,
        n_init=n_init,
        max_iter=max_iter,
        algorithm="lloyd",
    )
    ref = base.fit_predict(X)
    aris = []
    for i in range(1, n_runs + 1):
        km = KMeans(
            n_clusters=n_clusters,
            random_state=base_seed + i,
            n_init=n_init,
            max_iter=max_iter,
            algorithm="lloyd",
        )
        lab = km.fit_predict(X)
        aris.append(adjusted_rand_score(ref, lab))
    mean_ari = float(np.mean(aris))
    std_ari = float(np.std(aris))
    logger.info("Stability vs seed %s: mean ARI=%.4f std=%.4f (%s runs)", base_seed, mean_ari, std_ari, n_runs)
    return {"mean_adjusted_rand_index": mean_ari, "std_adjusted_rand_index": std_ari, "n_runs": float(n_runs)}


def cluster_profiles(
    df: pd.DataFrame,
    labels: np.ndarray,
    feature_columns: list[str],
    id_column: str,
) -> pd.DataFrame:
    """Per-cluster mean / median of raw features (interpretable scale)."""
    work = df[feature_columns].copy()
    work["cluster_id"] = labels
    rows = []
    for cid in sorted(work["cluster_id"].unique()):
        sub = work.loc[work["cluster_id"] == cid, feature_columns]
        profile: dict[str, Any] = {"cluster_id": int(cid), "n_customers": int(len(sub))}
        for col in feature_columns:
            profile[f"{col}_mean"] = float(sub[col].mean())
            profile[f"{col}_median"] = float(sub[col].median())
        rows.append(profile)
    return pd.DataFrame(rows)


def evaluate_clustering(
    X: np.ndarray,
    labels: np.ndarray,
    name: str,
) -> dict[str, float]:
    sil = float(silhouette_score(X, labels))
    logger.info("%s silhouette_score=%.4f", name, sil)
    return {"model": name, "silhouette_score": sil}
