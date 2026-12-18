"""Automatic dataset acquisition and exploratory summary for ULB Credit Card Fraud Detection."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from .config import (
    DATASET_SUMMARY_PATH,
    FEATURE_COLUMNS,
    RAW_CSV_PATH,
    RAW_DATA_DIR,
    TARGET_COLUMN,
)

TENSORFLOW_ULB_MIRROR = (
    "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
)


def _validate_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate required columns and standardize dtypes."""
    expected = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    df = df[FEATURE_COLUMNS + [TARGET_COLUMN]].copy()
    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="coerce").astype("Int64")
    return df


def _try_kaggle_download(dest_path: Path) -> str | None:
    """Attempt download via Kaggle CLI/API only if credentials exist."""
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    has_env = bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    if not (kaggle_json.exists() or has_env):
        return None
    try:
        import kaggle  # type: ignore

        kaggle.api.authenticate()
        kaggle.api.dataset_download_files(
            "mlg-ulb/creditcardfraud",
            path=str(dest_path.parent),
            unzip=True,
            quiet=False,
        )
        if dest_path.exists():
            return "Kaggle API (mlg-ulb/creditcardfraud)"
    except Exception:
        return None
    return None


def _download_from_tf_mirror(dest_path: Path) -> str:
    """Download the exact ULB creditcard.csv from Google TensorFlow's public mirror."""
    tmp_path = dest_path.with_suffix(".csv.part")
    with requests.get(TENSORFLOW_ULB_MIRROR, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(tmp_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    tmp_path.replace(dest_path)
    return (
        "Public ULB Mirror (Google TensorFlow Official Dataset Mirror: "
        "storage.googleapis.com/download.tensorflow.org/data/creditcard.csv)"
    )


def _download_from_openml(dest_path: Path) -> str:
    """Fallback download of ULB creditcard dataset via OpenML (data_id=1597)."""
    from sklearn.datasets import fetch_openml

    bunch = fetch_openml(data_id=1597, as_frame=True, parser="auto")
    df = bunch.frame.copy()
    if "Class" in df.columns:
        df["Class"] = df["Class"].astype(str).str.replace("'", "").astype(int)
    df.to_csv(dest_path, index=False)
    return "Public ULB Mirror (OpenML Dataset ID 1597: creditcard)"


def ensure_dataset_downloaded() -> tuple[Path, str]:
    """Ensure creditcard.csv exists locally, downloading automatically if needed."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    source_meta_path = RAW_DATA_DIR / "dataset_source.json"

    if RAW_CSV_PATH.exists() and RAW_CSV_PATH.stat().st_size > 50_000_000:
        source = "Local cached ULB creditcard.csv"
        if source_meta_path.exists():
            try:
                source = json.loads(source_meta_path.read_text(encoding="utf-8")).get(
                    "source", source
                )
            except Exception:
                pass
        return RAW_CSV_PATH, source

    source = _try_kaggle_download(RAW_CSV_PATH)
    if source is None:
        try:
            source = _download_from_tf_mirror(RAW_CSV_PATH)
        except Exception as mirror_err:
            try:
                source = _download_from_openml(RAW_CSV_PATH)
            except Exception as openml_err:
                raise RuntimeError(
                    "Failed to download the ULB Credit Card Fraud dataset from both "
                    f"TensorFlow mirror ({mirror_err}) and OpenML ({openml_err})."
                ) from openml_err

    source_meta_path.write_text(
        json.dumps(
            {
                "source": source,
                "kaggle_credentials_found": bool(
                    (Path.home() / ".kaggle" / "kaggle.json").exists()
                    or (
                        os.environ.get("KAGGLE_USERNAME")
                        and os.environ.get("KAGGLE_KEY")
                    )
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return RAW_CSV_PATH, source


def load_raw_dataset() -> tuple[pd.DataFrame, str]:
    """Download (if needed) and load the raw dataset into memory."""
    csv_path, source = ensure_dataset_downloaded()
    df = pd.read_csv(csv_path)
    df = _validate_dataframe(df)
    return df, source


def compute_dataset_summary(df: pd.DataFrame, source: str) -> dict[str, Any]:
    """Compute comprehensive, genuine dataset statistics and distribution histograms."""
    total_rows = int(len(df))
    missing_total = int(df.isna().sum().sum())
    missing_per_col = {col: int(df[col].isna().sum()) for col in df.columns}
    duplicate_rows = int(df.duplicated().sum())

    clean_df = df.dropna().copy()
    clean_df[TARGET_COLUMN] = clean_df[TARGET_COLUMN].astype(int)

    normal_df = clean_df[clean_df[TARGET_COLUMN] == 0]
    fraud_df = clean_df[clean_df[TARGET_COLUMN] == 1]

    normal_count = int(len(normal_df))
    fraud_count = int(len(fraud_df))
    fraud_pct = float((fraud_count / total_rows) * 100.0) if total_rows else 0.0

    # Amount statistics by class
    amount_stats = {
        "overall": {
            "min": float(clean_df["Amount"].min()),
            "median": float(clean_df["Amount"].median()),
            "mean": float(clean_df["Amount"].mean()),
            "max": float(clean_df["Amount"].max()),
            "std": float(clean_df["Amount"].std()),
        },
        "normal": {
            "min": float(normal_df["Amount"].min()),
            "median": float(normal_df["Amount"].median()),
            "mean": float(normal_df["Amount"].mean()),
            "max": float(normal_df["Amount"].max()),
            "std": float(normal_df["Amount"].std()),
        },
        "fraud": {
            "min": float(fraud_df["Amount"].min()),
            "median": float(fraud_df["Amount"].median()),
            "mean": float(fraud_df["Amount"].mean()),
            "max": float(fraud_df["Amount"].max()),
            "std": float(fraud_df["Amount"].std()),
        },
    }

    # Log1p amount distribution histogram comparing normal vs fraud density (%)
    log_norm = np.log1p(normal_df["Amount"].to_numpy())
    log_fraud = np.log1p(fraud_df["Amount"].to_numpy())
    bins = np.linspace(0.0, float(np.ceil(max(log_norm.max(), log_fraud.max()))), 16)
    norm_hist, _ = np.histogram(log_norm, bins=bins)
    fraud_hist, _ = np.histogram(log_fraud, bins=bins)
    norm_pct_hist = (norm_hist / max(len(log_norm), 1)) * 100.0
    fraud_pct_hist = (fraud_hist / max(len(log_fraud), 1)) * 100.0

    amount_distribution = []
    for i in range(len(bins) - 1):
        low_amt = float(np.expm1(bins[i]))
        high_amt = float(np.expm1(bins[i + 1]))
        amount_distribution.append(
            {
                "bin_label": f"${low_amt:,.0f}-${high_amt:,.0f}",
                "normal_pct": round(float(norm_pct_hist[i]), 3),
                "fraud_pct": round(float(fraud_pct_hist[i]), 3),
                "normal_count": int(norm_hist[i]),
                "fraud_count": int(fraud_hist[i]),
            }
        )

    # Hourly transaction profile over 48 hours (Time in seconds -> hour 0..47)
    hours_norm = np.floor(normal_df["Time"].to_numpy() / 3600.0).astype(int)
    hours_fraud = np.floor(fraud_df["Time"].to_numpy() / 3600.0).astype(int)
    hourly_distribution = []
    for h in range(48):
        n_c = int((hours_norm == h).sum())
        f_c = int((hours_fraud == h).sum())
        hourly_distribution.append(
            {
                "hour": h,
                "normal_count": n_c,
                "fraud_count": f_c,
                "fraud_rate_pct": round((f_c / max(n_c + f_c, 1)) * 100.0, 3),
            }
        )

    # Top separating PCA features (absolute standardized mean shift between fraud and normal)
    feature_shifts = []
    for col in FEATURE_COLUMNS:
        n_mean = float(normal_df[col].mean())
        n_std = float(normal_df[col].std()) or 1.0
        f_mean = float(fraud_df[col].mean())
        z_shift = abs(f_mean - n_mean) / n_std
        feature_shifts.append(
            {
                "feature": col,
                "normal_mean": round(n_mean, 4),
                "normal_std": round(n_std, 4),
                "fraud_mean": round(f_mean, 4),
                "abs_z_shift": round(float(z_shift), 4),
            }
        )
    feature_shifts.sort(key=lambda x: x["abs_z_shift"], reverse=True)

    summary = {
        "dataset_name": "Credit Card Fraud Detection (ULB Machine Learning Group)",
        "kaggle_reference": "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud",
        "source_used": source,
        "total_transactions": total_rows,
        "num_features": len(FEATURE_COLUMNS),
        "feature_names": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "normal_transactions": normal_count,
        "fraudulent_transactions": fraud_count,
        "fraud_percentage": round(fraud_pct, 4),
        "normal_percentage": round(100.0 - fraud_pct, 4),
        "imbalance_ratio": f"1 : {int(round(normal_count / max(fraud_count, 1)))}",
        "missing_values_total": missing_total,
        "missing_per_column": missing_per_col,
        "duplicate_rows_raw": duplicate_rows,
        "time_span_hours": round(float(clean_df["Time"].max() / 3600.0), 2),
        "amount_stats": amount_stats,
        "amount_distribution": amount_distribution,
        "hourly_distribution": hourly_distribution,
        "top_discriminative_features": feature_shifts[:12],
        "all_feature_stats": feature_shifts,
    }
    DATASET_SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
