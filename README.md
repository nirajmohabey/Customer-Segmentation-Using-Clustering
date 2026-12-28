# Credit card customer segmentation

## 1. Executive summary

Group credit card accounts by spending and payment behavior. The report describes each cluster and suggests actions for risk, growth, or customer service.

**Primary model:** K-Means (with deterministic seeding and multi-restart `n_init`).  
**Comparison model:** Gaussian Mixture (same `k`, reported for silhouette contrast only).  
**Outputs:** per-customer assignments, cluster fact tables, and JSON action maps suitable for CRM, policy engines, or downstream analytics.

---

## 2. Problem

Issuers and card programs need to **partition the customer base** into coherent groups that differ in **revolving behavior, spend intensity, cash-advance reliance, and engagement**—then **operationalize** those groups (limits, messaging, collections posture, rewards).

Pure “clustering demos” stop at scatter plots. This project is framed as a **decision pipeline**: metrics → stable partitions → business labels → actions.

---

## 3. Solution

**Flow:** Raw CSV → preprocessing (imputation + scaling) → K-Means (+ GMM benchmark) → evaluation (silhouette, sizes, stability) → **decision engine** (rule-based segment naming from cluster profiles) → CSV/JSON artifacts.

- **`k`** is chosen on a **silhouette grid** over `k_min`–`k_max` (configurable), with fixed `random_seed` for repeatability.
- **Stability** is quantified with **mean Adjusted Rand Index** across alternative K-Means seeds vs a baseline run.
- **Segments** are assigned by **priority rules** comparing each cluster’s **raw-scale** feature means to **portfolio-weighted** means (see `decision_engine/segments.py`).

---

## 4. Data

- **File:** `data/raw/Customer_Data.csv`
- **Domain:** **Credit card customer behavior** (balances, purchases, frequencies, limits, payments, tenure). This is **not** shopping-mall footfall or retail POS traffic; the README and dictionary were aligned to the actual schema.
- **Dictionary:** `configs/data_dictionary.md`

**Preprocessing notes:** `MINIMUM_PAYMENTS` is median-imputed (313 missing in the source). Rows with remaining NaNs in modeling features are dropped (a single row in the bundled data). Every row needs its own `CUST_ID`. The run stops if an ID is empty or repeated.

---

## 5. Architecture

```
data/raw/           # Immutable-style input
configs/            # YAML + data dictionary
pipeline/           # Load + preprocess
models/             # K-Means + GMM
evaluation/         # Silhouette, sizes, stability, profiles
decision_engine/    # Segment labels + recommended actions
scripts/            # Validation helper
outputs/            # Generated assignments, summaries, reports (gitignored)
run.py              # Single entrypoint
```

---

## 6. Clustering approach

| Step | Detail |
|------|--------|
| Features | 17 numeric behavior fields (excluding `CUST_ID`) |
| Scaling | `StandardScaler` fit on the modeling frame |
| Primary | `KMeans` (`algorithm="lloyd"`, `n_init`/`max_iter` from config) |
| **k** | Max silhouette on `k ∈ [k_min, k_max]` unless `n_clusters` is set explicitly in `configs/config.yaml` |
| Compare | `GaussianMixture` with full covariance, same `k` |

All stochastic steps use **`random_seed`** from config (`42` by default).

---

## 7. Evaluation metrics

| Metric | Role |
|--------|------|
| **Silhouette** | Internal separation/cohesion; used for **k selection** and primary vs GMM comparison |
| **Cluster size distribution** | Detect degenerate or dominant blobs; exported in `evaluation_report.json` |
| **Stability (mean ARI)** | K-Means labels vs baseline across **15** alternate seeds; high ARI ⇒ partition robust to initialization |
| **Cluster profiles** | Per-cluster **mean/median** of **raw** features for interpretation and rule mapping |

---

## 8. Cluster interpretation (illustrative)

On the bundled data, **k = 3** maximizes silhouette on the configured grid. Profiles are **data-driven**; labels come from **rules** in `decision_engine/segments.py`. A typical run resolves approximately to:

| Cluster (id) | Business segment (rule output) | Meaning |
|--------------|----------------------------------|---------|
| 0 | **Low-Engagement / Dormant** | Lower purchase amounts and transaction counts vs portfolio-weighted averages. |
| 1 | **Affluent Active Spenders** | High purchase volume and **relatively** stronger full-payment behavior vs a revolver-heavy book. |
| 2 | **Cash-Advance Reliant** | Elevated cash-advance amounts and/or frequency vs peers. |

*If you change `k` or the data, segment names will re-map according to the same rule priority.*

---

## 9. Business actions

Actions are **structured strings** per segment (policy-ready starting points, not legal advice). They are written to `outputs/cluster_action_mapping.json` and duplicated in `outputs/cluster_summary.csv` as JSON text.

Examples from a default run:

- **Low-Engagement / Dormant:** re-engagement offers, dormant-policy review, gated win-back.
- **Affluent Active Spenders:** premium rewards tests, limit strategy, high-touch servicing experiments.
- **Cash-Advance Reliant:** limit/pricing on cash advances, hardship routing, education on cheaper liquidity options.

---

## 10. Results

After `python run.py`, see:

| Artifact | Contents |
|----------|-----------|
| `outputs/customer_segment_assignments.csv` | `CUST_ID`, `cluster_id`, `business_segment` |
| `outputs/cluster_summary.csv` | Per-cluster **n**, raw **mean/median** features, segment + rationale + actions |
| `outputs/cluster_action_mapping.json` | `cluster_id` → segment → **list of actions** |
| `outputs/evaluation_report.json` | Silhouette-by-k, final metrics, stability, feature list |

**Snapshot (default seed, bundled data):** K-Means silhouette ≈ **0.251**; GMM silhouette ≈ **0.111**; mean ARI stability ≈ **0.997**; cluster sizes roughly **68% / 14% / 18%** of modeled customers.

---

## 11. Limitations

- **Unsupervised** labels are **not** causal; actions require compliance, fairness review, and A/B measurement before rollout.
- **k** chosen by silhouette is a **cohesion** objective, not revenue or risk optimality.
- **Single static snapshot**; no drift monitoring or scheduled retraining in-repo.
- **Rule-based** naming is transparent but **not** learned from outcomes—swap for uplift models when business metrics exist.

---

## Quick start

```bash
python -m pip install -r requirements.txt
python run.py
python scripts/validate_pipeline.py
```

The validator works out the modeled customers again from the source file. It checks that each one is exported exactly once and that cluster totals agree across the assignments, summary and report. Run its tests with `pip install pytest` and `python -m pytest -q`.

- **Config:** `configs/config.yaml` (paths, seeds, k grid, stability run count).
- **Reproducibility:** fixed seed, pinned dependency ranges in `requirements.txt`.

---

## Repository hygiene

- **No Jupyter notebooks** in the delivery path; logic lives in **importable modules**.
- Large notebook outputs and duplicate root CSVs were **removed**; raw data lives under **`data/raw/`** only.
