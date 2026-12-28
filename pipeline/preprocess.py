from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


@dataclass
class PreprocessConfig:
    id_column: str
    impute_median_columns: list[str]
    feature_columns: list[str] | None = None


def _feature_columns(df: pd.DataFrame, id_column: str) -> list[str]:
    cols = [c for c in df.columns if c != id_column]
    return cols


def load_raw(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Raw data not found: {path}")
    df = pd.read_csv(path)
    logger.info("Loaded %s rows, %s columns from %s", len(df), len(df.columns), path)
    return df


def check_ids(ids: pd.Series) -> pd.Series:
    """Every row needs its own non-empty ID, so exports can be matched back to customers."""
    text = ids.astype("string").str.strip()
    empty = int((text.isna() | text.eq("")).sum())
    if empty:
        raise ValueError(f"{ids.name}: {empty} rows have no ID")
    repeated = int(text.duplicated(keep=False).sum())
    if repeated:
        raise ValueError(f"{ids.name}: {repeated} rows share an ID with another row")
    return text


def preprocess(
    df: pd.DataFrame,
    config: PreprocessConfig,
) -> Tuple[pd.DataFrame, np.ndarray, StandardScaler, list[str]]:
    """
    Returns:
        df_clean: rows used for modeling (with imputations), includes id + features
        X_scaled: scaled feature matrix aligned to df_clean index order
        scaler: fitted StandardScaler
        feature_names: columns that were scaled
    """
    df = df.copy()
    id_col = config.id_column
    if id_col not in df.columns:
        raise ValueError(f"ID column {id_col!r} not in dataframe")
    check_ids(df[id_col])

    features = config.feature_columns or _feature_columns(df, id_col)

    for col in config.impute_median_columns:
        if col in df.columns:
            med = df[col].median()
            n_missing = df[col].isna().sum()
            df[col] = df[col].fillna(med)
            if n_missing:
                logger.info("Imputed %s missing values in %r with median=%.4f", n_missing, col, med)

    before = len(df)
    df = df.dropna(subset=features)
    dropped = before - len(df)
    if dropped:
        logger.warning("Dropped %s rows with NaN in feature columns", dropped)

    X = df[features].astype(np.float64)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    logger.info("Fitted scaler on %s observations, %s features", X_scaled.shape[0], X_scaled.shape[1])

    return df.reset_index(drop=True), X_scaled, scaler, features
