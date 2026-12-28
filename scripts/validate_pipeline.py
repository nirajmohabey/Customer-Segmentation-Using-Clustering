#!/usr/bin/env python3
"""
Post-run checks: every modeled customer is exported once, cluster totals agree
across the outputs, and the partition is stable.
Invoke: python scripts/validate_pipeline.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.preprocess import PreprocessConfig, check_ids, load_raw, preprocess


def modeled_ids(cfg: dict, root: Path) -> pd.Series:
    """The customers the pipeline models, worked out again from the source data."""
    pre = cfg["preprocess"]
    config = PreprocessConfig(pre["id_column"], list(pre.get("impute_median_columns", [])))
    clean, *_ = preprocess(load_raw(root / cfg["paths"]["raw_data"]), config)
    return check_ids(clean[pre["id_column"]])


def find_errors(
    expected: pd.Series, assignments: pd.DataFrame, summary: pd.DataFrame, report: dict, id_column: str
) -> list[str]:
    errors = []
    if assignments["cluster_id"].isna().any() or assignments["business_segment"].isna().any():
        errors.append("Assignments contain null cluster_id or business_segment.")

    ids = assignments[id_column].str.strip()
    try:
        check_ids(assignments[id_column])
    except ValueError as error:
        errors.append(f"Assignments: {error}.")
    missing = set(expected) - set(ids.dropna())
    extra = set(ids.dropna()) - set(expected)
    if missing:
        errors.append(f"{len(missing)} modeled customers are missing, e.g. {min(missing)}.")
    if extra:
        errors.append(f"{len(extra)} assigned IDs were not modeled, e.g. {min(extra)!r}.")

    assigned = assignments["cluster_id"].dropna().astype(int).value_counts().to_dict()
    sizes = report["cluster_size_distribution"]
    reported = {int(k): v["count"] for k, v in sizes["by_cluster"].items()}
    summarized = dict(zip(summary["cluster_id"].astype(int), summary["n_customers"].astype(int)))
    for name, totals in (("report", reported), ("summary", summarized)):
        if totals != assigned:
            errors.append(f"Cluster totals differ: assignments {assigned} vs {name} {totals}.")

    if sizes["total_customers"] != len(expected):
        errors.append(f"Report covers {sizes['total_customers']} customers, but {len(expected)} were modeled.")

    # KMeans on standardized data; expect reasonably stable partitions for this use case
    mean_ari = report["stability_kmeans"]["mean_adjusted_rand_index"]
    if not mean_ari >= 0.75:
        errors.append(f"Low stability mean ARI={mean_ari:.3f} (threshold 0.75).")
    if len(assigned) != report["n_clusters"]:
        errors.append(
            f"Cluster count mismatch: assignments have {len(assigned)} vs report n_clusters={report['n_clusters']}."
        )
    return errors


def main(root: Path = ROOT) -> int:
    cfg = yaml.safe_load((root / "configs" / "config.yaml").read_text(encoding="utf-8"))
    out = root / cfg["paths"]["output_dir"]
    id_column = cfg["preprocess"]["id_column"]
    paths = [
        out / name
        for name in ("customer_segment_assignments.csv", "cluster_summary.csv", "evaluation_report.json")
    ]
    absent = [str(p) for p in paths if not p.is_file()]
    if absent:
        print(f"Missing {', '.join(absent)}; run python run.py first.")
        return 1

    assignments = pd.read_csv(paths[0], dtype={id_column: str})
    summary = pd.read_csv(paths[1])
    report = json.loads(paths[2].read_text(encoding="utf-8"))
    errors = find_errors(modeled_ids(cfg, root), assignments, summary, report, id_column)
    if errors:
        print("VALIDATION FAILED:")
        for e in errors:
            print(" -", e)
        return 1

    print(f"VALIDATION OK: {len(assignments)} customers assigned once, cluster totals agree, stability >= threshold.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
