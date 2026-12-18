"""Zero-leakage data preprocessing, deduplication, feature engineering, and splitting."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)

from .config import FEATURE_COLUMNS, RANDOM_SEED, SAMPLE_TRANSACTIONS_PATH, TARGET_COLUMN

TRANSFORMED_FEATURE_NAMES = [
    "Time_sin",
    "Time_cos",
    *[f"V{i}" for i in range(1, 29)],
    "LogAmount",
]


def engineer_features(df: pd.DataFrame) -> np.ndarray:
    """Transform raw [Time, V1..V28, Amount] into [Time_sin, Time_cos, V1..V28, LogAmount].

    Row-wise deterministic transform with zero cross-row state (zero data leakage).
    """
    time_vals = df["Time"].to_numpy(dtype=np.float64)
    seconds_in_day = np.mod(time_vals, 86400.0)
    angle = 2.0 * np.pi * (seconds_in_day / 86400.0)
    time_sin = np.sin(angle).reshape(-1, 1)
    time_cos = np.cos(angle).reshape(-1, 1)

    v_cols = [f"V{i}" for i in range(1, 29)]
    v_vals = df[v_cols].to_numpy(dtype=np.float64)

    amount_vals = np.clip(df["Amount"].to_numpy(dtype=np.float64), a_min=0.0, a_max=None)
    log_amount = np.log1p(amount_vals).reshape(-1, 1)

    return np.hstack([time_sin, time_cos, v_vals, log_amount]).astype(np.float32)


def make_scaler(scaler_name: str):
    """Return an unfitted scikit-learn scaler by name."""
    if scaler_name == "standard":
        return StandardScaler()
    if scaler_name == "robust":
        return RobustScaler()
    if scaler_name == "power":
        return PowerTransformer(method="yeo-johnson", standardize=True)
    if scaler_name == "quantile":
        return QuantileTransformer(
            n_quantiles=5000, output_distribution="normal", random_state=RANDOM_SEED
        )
    raise ValueError(f"Unknown scaler: {scaler_name}")


@dataclass
class DatasetSplits:
    """Container for raw & engineered splits without leakage."""

    raw_train_normal: pd.DataFrame
    raw_val: pd.DataFrame
    raw_test: pd.DataFrame
    X_train_normal_eng: np.ndarray
    X_val_eng: np.ndarray
    y_val: np.ndarray
    X_test_eng: np.ndarray
    y_test: np.ndarray
    split_stats: dict[str, Any]


def prepare_zero_leakage_splits(df: pd.DataFrame) -> DatasetSplits:
    """Clean, deduplicate, and split dataset into Train (normal-only), Val, and unseen Test."""
    cleaned = df[FEATURE_COLUMNS + [TARGET_COLUMN]].dropna().copy()
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(int)

    rows_before_dedup = int(len(cleaned))
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    rows_after_dedup = int(len(cleaned))
    duplicates_removed = rows_before_dedup - rows_after_dedup

    y_all = cleaned[TARGET_COLUMN].to_numpy(dtype=np.int64)

    # 70% Train pool, 15% Validation, 15% Unseen Test (stratified by Class)
    train_pool_df, temp_df = train_test_split(
        cleaned,
        test_size=0.30,
        stratify=y_all,
        random_state=RANDOM_SEED,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df[TARGET_COLUMN].to_numpy(dtype=np.int64),
        random_state=RANDOM_SEED,
    )

    train_pool_df = train_pool_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Train Autoencoder EXCLUSIVELY on legitimate (Class == 0) transactions
    train_normal_df = train_pool_df[train_pool_df[TARGET_COLUMN] == 0].reset_index(
        drop=True
    )
    excluded_train_frauds = int((train_pool_df[TARGET_COLUMN] == 1).sum())

    X_train_normal_eng = engineer_features(train_normal_df)
    X_val_eng = engineer_features(val_df)
    y_val = val_df[TARGET_COLUMN].to_numpy(dtype=np.int64)
    X_test_eng = engineer_features(test_df)
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=np.int64)

    split_stats = {
        "rows_before_dedup": rows_before_dedup,
        "rows_after_dedup": rows_after_dedup,
        "duplicates_removed": duplicates_removed,
        "train_pool_total": int(len(train_pool_df)),
        "train_normal_only_used": int(len(train_normal_df)),
        "train_frauds_excluded_from_training": excluded_train_frauds,
        "val_total": int(len(val_df)),
        "val_normal": int((y_val == 0).sum()),
        "val_fraud": int((y_val == 1).sum()),
        "test_total": int(len(test_df)),
        "test_normal": int((y_test == 0).sum()),
        "test_fraud": int((y_test == 1).sum()),
        "engineered_feature_count": len(TRANSFORMED_FEATURE_NAMES),
        "engineered_feature_names": TRANSFORMED_FEATURE_NAMES,
    }

    # Export a few real unseen test samples (without revealing labels during inference)
    # so the UI can demonstrate real transactions via one-click presets
    sample_normal = test_df[test_df[TARGET_COLUMN] == 0].head(5)
    sample_fraud = test_df[test_df[TARGET_COLUMN] == 1].head(5)
    samples_payload = []
    for idx, row in enumerate(sample_normal.to_dict(orient="records"), start=1):
        label = int(row.pop(TARGET_COLUMN))
        samples_payload.append(
            {
                "id": f"normal_test_{idx}",
                "label_name": "Legitimate Test Sample",
                "ground_truth_class": label,
                "features": {k: round(float(v), 6) for k, v in row.items()},
            }
        )
    for idx, row in enumerate(sample_fraud.to_dict(orient="records"), start=1):
        label = int(row.pop(TARGET_COLUMN))
        samples_payload.append(
            {
                "id": f"fraud_test_{idx}",
                "label_name": "Suspicious Test Sample",
                "ground_truth_class": label,
                "features": {k: round(float(v), 6) for k, v in row.items()},
            }
        )
    SAMPLE_TRANSACTIONS_PATH.write_text(
        json.dumps(samples_payload, indent=2), encoding="utf-8"
    )

    return DatasetSplits(
        raw_train_normal=train_normal_df,
        raw_val=val_df,
        raw_test=test_df,
        X_train_normal_eng=X_train_normal_eng,
        X_val_eng=X_val_eng,
        y_val=y_val,
        X_test_eng=X_test_eng,
        y_test=y_test,
        split_stats=split_stats,
    )
