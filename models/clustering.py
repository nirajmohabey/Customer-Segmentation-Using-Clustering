from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

logger = logging.getLogger(__name__)


@dataclass
class ClusteringConfig:
    n_clusters: int
    random_state: int
    n_init: int = 25
    max_iter: int = 500


def select_k_silhouette(
    X: np.ndarray,
    k_min: int,
    k_max: int,
    random_state: int,
    n_init: int,
    max_iter: int,
) -> Tuple[int, dict[int, float]]:
    """Pick k in [k_min, k_max] with highest silhouette (Euclidean on scaled space)."""
    scores: dict[int, float] = {}
    for k in range(k_min, k_max + 1):
        km = KMeans(
            n_clusters=k,
            random_state=random_state,
            n_init=n_init,
            max_iter=max_iter,
            algorithm="lloyd",
        )
        labels = km.fit_predict(X)
        s = float(silhouette_score(X, labels))
        scores[k] = s
        logger.info("KMeans k=%s silhouette=%.4f", k, s)
    best_k = max(scores, key=scores.get)
    logger.info("Selected k=%s (best silhouette)", best_k)
    return best_k, scores


def fit_kmeans(X: np.ndarray, cfg: ClusteringConfig) -> KMeans:
    model = KMeans(
        n_clusters=cfg.n_clusters,
        random_state=cfg.random_state,
        n_init=cfg.n_init,
        max_iter=cfg.max_iter,
        algorithm="lloyd",
    )
    model.fit(X)
    return model


def fit_gmm(X: np.ndarray, cfg: ClusteringConfig) -> GaussianMixture:
    model = GaussianMixture(
        n_components=cfg.n_clusters,
        random_state=cfg.random_state,
        n_init=cfg.n_init,
        max_iter=cfg.max_iter,
        covariance_type="full",
    )
    model.fit(X)
    return model
