#!/usr/bin/env python3
"""
End-to-end customer segmentation decision system.
Run from repository root: python run.py
"""
from __future__ import annotations

import json
import logging
import os
import sys
import warnings
from pathlib import Path

# Quiets joblib/loky physical-core probe issues on some Windows images (before sklearn).
os.environ["LOKY_MAX_CPU_COUNT"] = str(max(1, (os.cpu_count() or 4)))
warnings.filterwarnings(
    "ignore",
    message="Could not find the number of physical cores",
    category=UserWarning,
)

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from decision_engine.segments import build_action_mapping, label_clusters, save_action_mapping_json
from evaluation.metrics import (
    cluster_profiles,
    cluster_size_distribution,
    evaluate_clustering,
    stability_across_seeds,
)
from models.clustering import ClusteringConfig, fit_gmm, fit_kmeans, select_k_silhouette
from pipeline.preprocess import PreprocessConfig, load_raw, preprocess

LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def _load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> int:
    cfg_path = ROOT / "configs" / "config.yaml"
    cfg = _load_config(cfg_path)

    log_level = cfg.get("logging", {}).get("level", "INFO")
    logging.basicConfig(level=getattr(logging, log_level, logging.INFO), format=LOG_FORMAT)

    seed = int(cfg["random_seed"])
    paths = cfg["paths"]
    raw_path = ROOT / paths["raw_data"]
    out_dir = ROOT / paths["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    pre = cfg["preprocess"]
    cl = cfg["clustering"]
    ev = cfg["evaluation"]

    df_raw = load_raw(raw_path)
    pcfg = PreprocessConfig(
        id_column=pre["id_column"],
        impute_median_columns=list(pre.get("impute_median_columns", [])),
    )
    df_clean, X_scaled, _, feature_names = preprocess(df_raw, pcfg)

    n_clusters = cl.get("n_clusters")
    if n_clusters is None:
        n_clusters, sil_grid = select_k_silhouette(
            X_scaled,
            k_min=int(cl["k_min"]),
            k_max=int(cl["k_max"]),
            random_state=seed,
            n_init=int(cl["n_init"]),
            max_iter=int(cl["max_iter"]),
        )
    else:
        n_clusters = int(n_clusters)
        sil_grid = {}

    cc = ClusteringConfig(
        n_clusters=n_clusters,
        random_state=seed,
        n_init=int(cl["n_init"]),
        max_iter=int(cl["max_iter"]),
    )

    km = fit_kmeans(X_scaled, cc)
    labels_km = km.predict(X_scaled)

    gmm = fit_gmm(X_scaled, cc)
    labels_gmm = gmm.predict(X_scaled)

    eval_primary = evaluate_clustering(X_scaled, labels_km, "kmeans")
    eval_compare = evaluate_clustering(X_scaled, labels_gmm, "gmm")

    sizes = cluster_size_distribution(labels_km)
    stability = stability_across_seeds(
        X_scaled,
        n_clusters=n_clusters,
        base_seed=seed,
        n_runs=int(ev["stability_runs"]),
        n_init=int(cl["n_init"]),
        max_iter=int(cl["max_iter"]),
    )

    profiles = cluster_profiles(df_clean, labels_km, feature_names, pre["id_column"])
    labeled = label_clusters(profiles, feature_names)

    assignments = pd.DataFrame(
        {
            pre["id_column"]: df_clean[pre["id_column"]].values,
            "cluster_id": labels_km,
        }
    )
    labeled_map = labeled.set_index("cluster_id")
    assignments["business_segment"] = assignments["cluster_id"].map(
        labeled_map["business_segment"]
    )

    summary = profiles.merge(labeled, on="cluster_id", how="left")

    report = {
        "n_clusters": n_clusters,
        "random_seed": seed,
        "silhouette_by_k": sil_grid,
        "kmeans": eval_primary,
        "gmm_comparison": eval_compare,
        "cluster_size_distribution": sizes,
        "stability_kmeans": stability,
        "features_used": feature_names,
    }

    assignments_path = out_dir / "customer_segment_assignments.csv"
    summary_path = out_dir / "cluster_summary.csv"
    report_path = out_dir / "evaluation_report.json"
    actions_path = out_dir / "cluster_action_mapping.json"

    assignments.to_csv(assignments_path, index=False)
    summary.to_csv(summary_path, index=False)
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    save_action_mapping_json(build_action_mapping(labeled), actions_path)

    logging.getLogger(__name__).info("Pipeline complete. Outputs in %s", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
