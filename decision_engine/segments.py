from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Priority-ordered: first matching rule assigns the segment (last rule = fallback).


def _cond_ok(ratios: dict[str, float], metric: str, op: str, thr: float) -> bool:
    r = ratios.get(metric)
    if r is None:
        return False
    if op == "gte":
        return r >= thr
    if op == "lte":
        return r <= thr
    raise ValueError(f"Unknown op {op!r}")


_RULE_SPECS: list[dict[str, Any]] = [
    {
        "segment": "Cash-Advance Reliant",
        "summary": "Heavy cash-advance volume and/or frequency vs portfolio average.",
        "conditions": [
            {"metric": "CASH_ADVANCE_mean", "op": "gte", "value": 1.35},
            {"metric": "CASH_ADVANCE_FREQUENCY_mean", "op": "gte", "value": 1.25},
        ],
        "match": "any",
        "actions": [
            "Tighten cash-advance limits and pricing; monitor for collections risk.",
            "Route to hardship or assistance programs where policy allows.",
            "Educational messaging on lower-cost alternatives to rolling cash advances.",
        ],
    },
    {
        "segment": "High-Balance Revolvers",
        "summary": "Elevated balances with below-average full-payment behavior.",
        "conditions": [
            {"metric": "BALANCE_mean", "op": "gte", "value": 1.25},
            {"metric": "PRC_FULL_PAYMENT_mean", "op": "lte", "value": 0.85},
        ],
        "match": "all",
        "actions": [
            "Reduce discretionary credit-line increases; prioritize pay-down nudges.",
            "Test lower APR or balance-transfer offers tied to autopay enrollment.",
            "Flag for loss-given-default monitoring in risk models.",
        ],
    },
    {
        "segment": "Affluent Active Spenders",
        "summary": "High purchase volume and stronger full-payment behavior vs portfolio baseline (book skews revolver-heavy; interpret relatively).",
        "conditions": [
            {"metric": "PURCHASES_mean", "op": "gte", "value": 1.15},
            {"metric": "PRC_FULL_PAYMENT_mean", "op": "gte", "value": 1.1},
        ],
        "match": "all",
        "actions": [
            "Eligible for premium rewards, higher limits, and concierge servicing tests.",
            "Cross-sell wealth or travel products aligned with spend pattern.",
            "Protect experience: minimize friction on disputes and servicing.",
        ],
    },
    {
        "segment": "Installment-Focused Spenders",
        "summary": "Disproportionate installment purchases and installment frequency.",
        "conditions": [
            {"metric": "INSTALLMENTS_PURCHASES_mean", "op": "gte", "value": 1.2},
            {"metric": "PURCHASES_INSTALLMENTS_FREQUENCY_mean", "op": "gte", "value": 1.15},
        ],
        "match": "all",
        "actions": [
            "Promote structured payment plans and BNPL-style offers with clear APR disclosure.",
            "Bundle merchant partnerships for categories driving installment use.",
            "Watch combined installment + balance stress; cap exposure if needed.",
        ],
    },
    {
        "segment": "Low-Engagement / Dormant",
        "summary": "Low purchase amounts and transaction counts relative to the portfolio.",
        "conditions": [
            {"metric": "PURCHASES_mean", "op": "lte", "value": 0.55},
            {"metric": "PURCHASES_TRX_mean", "op": "lte", "value": 0.6},
        ],
        "match": "all",
        "actions": [
            "Re-engagement campaigns (category bonuses, spend challenges).",
            "Review dormant-account policies; avoid costly servicing for zero-activity cohorts.",
            "Win-back offers with strict fraud and profitability gates.",
        ],
    },
    {
        "segment": "Core Active Mix",
        "summary": "Moderate utilization across spend and payment behaviors.",
        "conditions": [],
        "match": "all",
        "actions": [
            "Lifecycle messaging: autopay enrollment, spend insights, limit increases for qualified accounts.",
            "A/B test cashback vs points based on purchase category mix.",
            "Maintain standard risk monitoring; no aggressive intervention by default.",
        ],
    },
]


def _rule_matches(ratios: dict[str, float], rule: dict[str, Any]) -> bool:
    conds = rule["conditions"]
    if not conds:
        return True
    results = [
        _cond_ok(ratios, c["metric"], c["op"], float(c["value"])) for c in conds
    ]
    if rule["match"] == "all":
        return all(results)
    return any(results)


def _ratio_columns(profile_row: pd.Series, pop_means: pd.Series) -> dict[str, float]:
    ratios: dict[str, float] = {}
    for col in pop_means.index:
        key = f"{col}_mean"
        if key not in profile_row.index:
            continue
        m = float(profile_row[key])
        p = float(pop_means[col])
        ratios[key] = m / p if p > 1e-9 else m / 1e-9
    return ratios


def label_clusters(profiles: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    weights = profiles["n_customers"].values
    pop_means: dict[str, float] = {}
    for col in feature_columns:
        mc = f"{col}_mean"
        pop_means[col] = float(np.average(profiles[mc].values, weights=weights))
    pop_series = pd.Series(pop_means)

    out_rows = []
    for _, row in profiles.iterrows():
        ratios = _ratio_columns(row, pop_series)
        segment = "Core Active Mix"
        summary = _RULE_SPECS[-1]["summary"]
        actions = list(_RULE_SPECS[-1]["actions"])
        for rule in _RULE_SPECS[:-1]:
            if _rule_matches(ratios, rule):
                segment = rule["segment"]
                summary = rule["summary"]
                actions = list(rule["actions"])
                break
        out_rows.append(
            {
                "cluster_id": int(row["cluster_id"]),
                "business_segment": segment,
                "segment_rationale": summary,
                "recommended_actions": json.dumps(actions),
            }
        )
    return pd.DataFrame(out_rows)


def build_action_mapping(labeled: pd.DataFrame) -> list[dict[str, Any]]:
    mapping = []
    for _, row in labeled.iterrows():
        mapping.append(
            {
                "cluster_id": row["cluster_id"],
                "business_segment": row["business_segment"],
                "actions": json.loads(row["recommended_actions"]),
            }
        )
    return mapping


def save_action_mapping_json(mapping: list[dict[str, Any]], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2)
    logger.info("Wrote %s", path)
