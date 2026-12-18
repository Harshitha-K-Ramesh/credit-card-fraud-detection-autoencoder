"""FastAPI backend for SentinelAE — Credit Card Fraud Detection Using Deep Learning."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .config import (
    DATASET_SUMMARY_PATH,
    EVALUATION_RESULTS_PATH,
    EXPERIMENTS_PATH,
    FEATURE_COLUMNS,
    FRONTEND_DIST_DIR,
    PIPELINE_META_PATH,
    PROJECT_INFO,
    SAMPLE_TRANSACTIONS_PATH,
    TRAINING_HISTORY_PATH,
)
from .inference import get_detector_service

app = FastAPI(
    title="SentinelAE — Credit Card Fraud Detection API",
    description="Unsupervised Autoencoder anomaly detection API backed by PyTorch and ULB dataset.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _read_json(path: Path) -> Any:
    if not path.exists():
        raise HTTPException(
            status_code=503,
            detail=f"Artifact not generated yet: {path.name}. Run training pipeline first.",
        )
    return json.loads(path.read_text(encoding="utf-8"))


class TransactionInput(BaseModel):
    Time: float = Field(..., description="Seconds elapsed since first transaction")
    V1: float = 0.0
    V2: float = 0.0
    V3: float = 0.0
    V4: float = 0.0
    V5: float = 0.0
    V6: float = 0.0
    V7: float = 0.0
    V8: float = 0.0
    V9: float = 0.0
    V10: float = 0.0
    V11: float = 0.0
    V12: float = 0.0
    V13: float = 0.0
    V14: float = 0.0
    V15: float = 0.0
    V16: float = 0.0
    V17: float = 0.0
    V18: float = 0.0
    V19: float = 0.0
    V20: float = 0.0
    V21: float = 0.0
    V22: float = 0.0
    V23: float = 0.0
    V24: float = 0.0
    V25: float = 0.0
    V26: float = 0.0
    V27: float = 0.0
    V28: float = 0.0
    Amount: float = Field(..., ge=0.0, description="Transaction amount")


class PredictRequest(BaseModel):
    transactions: list[TransactionInput]
    include_trace: bool = True
    custom_threshold: float | None = None


METRIC_EXPLANATIONS = [
    {
        "metric": "Accuracy",
        "formula": "(TP + TN) / (TP + TN + FP + FN)",
        "meaning": (
            "Percentage of all transactions correctly classified as legitimate or fraudulent. "
            "Because fraud is rare (0.17%), accuracy alone can be misleading, so it must be read alongside Precision, Recall, and PR-AUC."
        ),
    },
    {
        "metric": "Precision",
        "formula": "TP / (TP + FP)",
        "meaning": (
            "Out of all transactions flagged as suspicious by the Autoencoder, how many are genuinely fraudulent. "
            "High precision minimizes false alarms that inconvenience legitimate cardholders."
        ),
    },
    {
        "metric": "Recall (Sensitivity)",
        "formula": "TP / (TP + FN)",
        "meaning": (
            "Out of all actual fraudulent transactions, how many the Autoencoder successfully catches. "
            "High recall reduces missed fraud losses for the bank."
        ),
    },
    {
        "metric": "F1-Score",
        "formula": "2 × (Precision × Recall) / (Precision + Recall)",
        "meaning": (
            "Harmonic mean of Precision and Recall. It is high only when both false alarms and missed frauds are kept low simultaneously."
        ),
    },
    {
        "metric": "ROC-AUC",
        "formula": "Area under TPR vs. FPR curve",
        "meaning": (
            "Probability that the Autoencoder assigns a higher reconstruction error to a randomly chosen fraudulent transaction than to a randomly chosen legitimate one."
        ),
    },
    {
        "metric": "PR-AUC",
        "formula": "Area under Precision-Recall curve",
        "meaning": (
            "Summarizes Precision and Recall across all thresholds. For heavily imbalanced fraud datasets (1:578), PR-AUC is the strictest measure of real-world detection quality."
        ),
    },
    {
        "metric": "Specificity (TNR)",
        "formula": "TN / (TN + FP)",
        "meaning": (
            "Percentage of legitimate transactions correctly allowed through without triggering a false fraud alert."
        ),
    },
    {
        "metric": "False Positive Rate (FPR)",
        "formula": "FP / (FP + TN)",
        "meaning": (
            "Share of legitimate transactions mistakenly flagged as suspicious (false alarms)."
        ),
    },
    {
        "metric": "False Negative Rate (FNR)",
        "formula": "FN / (FN + TP)",
        "meaning": (
            "Share of actual fraudulent transactions missed by the model and mistakenly labeled normal."
        ),
    },
]


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    artifacts_ready = all(
        p.exists()
        for p in (
            DATASET_SUMMARY_PATH,
            EXPERIMENTS_PATH,
            TRAINING_HISTORY_PATH,
            EVALUATION_RESULTS_PATH,
            PIPELINE_META_PATH,
        )
    )
    return {"status": "ok", "artifacts_ready": artifacts_ready}


@app.get("/api/overview")
def get_overview() -> dict[str, Any]:
    dataset = _read_json(DATASET_SUMMARY_PATH)
    evaluation = _read_json(EVALUATION_RESULTS_PATH)
    meta = _read_json(PIPELINE_META_PATH)
    training = _read_json(TRAINING_HISTORY_PATH)
    experiments = _read_json(EXPERIMENTS_PATH)

    test_metrics = evaluation["test"]["metrics"]
    val_metrics = evaluation["validation"]["metrics"]

    return {
        "project_info": PROJECT_INFO,
        "dataset_overview": {
            "total_transactions": dataset["total_transactions"],
            "normal_transactions": dataset["normal_transactions"],
            "fraudulent_transactions": dataset["fraudulent_transactions"],
            "fraud_percentage": dataset["fraud_percentage"],
            "num_features": dataset["num_features"],
            "source_used": dataset["source_used"],
            "imbalance_ratio": dataset["imbalance_ratio"],
        },
        "dashboard_kpis": {
            "total_analyzed_test": test_metrics["total_samples"],
            "normal_detected_test": test_metrics["predicted_normal"],
            "suspicious_detected_test": test_metrics["predicted_suspicious"],
            "actual_fraud_test": test_metrics["actual_fraud"],
            "detected_fraud_rate_pct": round(
                (test_metrics["predicted_suspicious"] / max(test_metrics["total_samples"], 1))
                * 100.0,
                4,
            ),
            "test_metrics": test_metrics,
            "val_metrics": val_metrics,
            "target_status": evaluation["test"]["target_status"],
        },
        "model_summary": {
            "best_experiment_id": meta["best_experiment_id"],
            "best_experiment_name": meta["best_experiment_name"],
            "architecture": meta["architecture"],
            "threshold": meta["threshold"],
            "score_metric": meta["config"]["score_metric"],
            "scaler_name": meta["config"]["scaler_name"],
            "experiments_count": len(experiments),
            "epochs_completed": training["epochs_completed"],
            "device_trained": meta["device_trained"],
        },
        "charts": {
            "training_history": training["history"],
            "error_distribution": evaluation["test"]["error_distribution"],
            "amount_distribution": dataset["amount_distribution"],
            "top_features": dataset["top_discriminative_features"][:8],
        },
    }


@app.get("/api/dataset")
def get_dataset_info() -> dict[str, Any]:
    dataset = _read_json(DATASET_SUMMARY_PATH)
    meta = _read_json(PIPELINE_META_PATH)
    return {
        "summary": dataset,
        "split_stats": meta["split_stats"],
        "preprocessing_steps": [
            "Automatic download & schema verification of ULB creditcard.csv (30 features + Class).",
            "Missing value check (0 missing values verified) and exact duplicate removal (1,081 duplicates removed prior to splitting to prevent cross-split leakage).",
            "Stratified 70% / 15% / 15% split into Train pool, Validation, and completely unseen Test set.",
            "Exclusion of all fraudulent transactions from the Training set (Autoencoder trains strictly on 198,277 legitimate transactions).",
            "Deterministic row-wise feature engineering: cyclical 24h Time (Time_sin, Time_cos) + log1p(Amount) + PCA V1..V28 (31 features).",
            f"Unsupervised scaling ({meta['config']['scaler_name']}) fitted exclusively on legitimate training data and applied unchanged to Validation and Test.",
        ],
    }


@app.get("/api/experiments")
def get_experiments() -> dict[str, Any]:
    experiments = _read_json(EXPERIMENTS_PATH)
    meta = _read_json(PIPELINE_META_PATH)
    return {
        "selected_experiment_id": meta["best_experiment_id"],
        "selection_criterion": (
            "Experiments are ranked strictly on the held-out Validation set using the mean of "
            "Validation F1-Score and PR-AUC. The Test set remained completely unseen during all tuning."
        ),
        "experiments": experiments,
    }


@app.get("/api/training")
def get_training_info() -> dict[str, Any]:
    training = _read_json(TRAINING_HISTORY_PATH)
    meta = _read_json(PIPELINE_META_PATH)
    experiments = _read_json(EXPERIMENTS_PATH)
    return {
        "training": training,
        "model_meta": meta,
        "experiments_summary": [
            {
                "exp_id": e["config"]["exp_id"],
                "name": e["config"]["name"],
                "latent_dim": e["config"]["latent_dim"],
                "activation": e["config"]["activation"],
                "score_metric": e["config"]["score_metric"],
                "scaler_name": e["config"]["scaler_name"],
                "epochs_completed": e["epochs_completed"],
                "val_f1": e["val_metrics"]["f1_score"],
                "val_pr_auc": e["val_metrics"]["pr_auc"],
                "val_roc_auc": e["val_metrics"]["roc_auc"],
                "is_selected": e["is_selected"],
            }
            for e in experiments
        ],
    }


@app.get("/api/evaluation")
def get_evaluation() -> dict[str, Any]:
    evaluation = _read_json(EVALUATION_RESULTS_PATH)
    meta = _read_json(PIPELINE_META_PATH)
    return {
        "evaluation": evaluation,
        "model_meta": meta,
        "metric_explanations": METRIC_EXPLANATIONS,
    }


@app.get("/api/samples")
def get_sample_transactions() -> dict[str, Any]:
    samples = _read_json(SAMPLE_TRANSACTIONS_PATH)
    return {"samples": samples, "feature_columns": FEATURE_COLUMNS}


@app.post("/api/predict")
def predict_transactions(payload: PredictRequest) -> dict[str, Any]:
    if not payload.transactions:
        raise HTTPException(status_code=400, detail="No transactions provided.")
    try:
        service = get_detector_service()
        records = [t.model_dump() for t in payload.transactions]
        df = pd.DataFrame(records)
        return service.predict_dataframe(
            df,
            include_trace=payload.include_trace,
            custom_threshold=payload.custom_threshold,
        )
    except FileNotFoundError as err:
        raise HTTPException(status_code=503, detail=str(err)) from err
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err


@app.post("/api/predict-csv")
async def predict_csv(
    file: UploadFile = File(...),
    max_rows: int = Query(default=2000, ge=1, le=50000),
    custom_threshold: float | None = Query(default=None),
) -> dict[str, Any]:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    raw_bytes = await file.read()
    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as err:
        raise HTTPException(status_code=400, detail=f"Unable to parse CSV: {err}") from err

    if len(df) == 0:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

    total_rows_in_file = len(df)
    if len(df) > max_rows:
        df = df.head(max_rows).copy()

    try:
        service = get_detector_service()
        result = service.predict_dataframe(
            df, include_trace=True, custom_threshold=custom_threshold
        )
        result["summary"]["filename"] = file.filename
        result["summary"]["total_rows_in_file"] = total_rows_in_file
        result["summary"]["rows_evaluated"] = len(df)
        return result
    except FileNotFoundError as err:
        raise HTTPException(status_code=503, detail=str(err)) from err
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err


# Serve built React frontend if dist exists
if FRONTEND_DIST_DIR.exists():
    assets_dir = FRONTEND_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        candidate = FRONTEND_DIST_DIR / full_path
        if full_path and candidate.exists() and candidate.is_file():
            return FileResponse(str(candidate))
        index_file = FRONTEND_DIST_DIR / "index.html"
        if index_file.exists():
            return FileResponse(str(index_file))
        raise HTTPException(status_code=404, detail="Frontend build not found")
