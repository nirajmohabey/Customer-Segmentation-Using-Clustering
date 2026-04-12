#!/usr/bin/env python3
"""
Post-run checks: stability floor, assignment coverage, config consistency.
Invoke: python scripts/validate_pipeline.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"


def main() -> int:
    errors = []
    assign_path = OUT / "customer_segment_assignments.csv"
    report_path = OUT / "evaluation_report.json"

    if not assign_path.is_file():
        errors.append(f"Missing {assign_path}; run python run.py first.")
        print("\n".join(errors))
        return 1

    df = pd.read_csv(assign_path)
    if df["cluster_id"].isna().any() or df["business_segment"].isna().any():
        errors.append("Assignments contain null cluster_id or business_segment.")

    with report_path.open(encoding="utf-8") as f:
        report = json.load(f)

    mean_ari = report["stability_kmeans"]["mean_adjusted_rand_index"]
    # KMeans on standardized data; expect reasonably stable partitions for this use case
    if mean_ari < 0.75:
        errors.append(f"Low stability mean ARI={mean_ari:.3f} (threshold 0.75).")

    n_k = report["n_clusters"]
    if df["cluster_id"].nunique() != n_k:
        errors.append(f"Cluster count mismatch: assignments have {df['cluster_id'].nunique()} vs report n_clusters={n_k}.")

    if errors:
        print("VALIDATION FAILED:")
        for e in errors:
            print(" -", e)
        return 1

    print("VALIDATION OK: assignments complete, cluster count consistent, stability >= threshold.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
