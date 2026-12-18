"""Inference service for trained FraudAutoencoder: single, batch CSV, and live pipeline trace."""

from __future__ import annotations

import json
import time
from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch

from .autoencoder import FraudAutoencoder, compute_reconstruction_errors
from .config import BEST_MODEL_PATH, FEATURE_COLUMNS, PIPELINE_META_PATH, SCALER_PATH
from .preprocessing import TRANSFORMED_FEATURE_NAMES, engineer_features


class FraudDetectorService:
    """Loads best trained Autoencoder, scaler, and threshold for real-time inference."""

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model: FraudAutoencoder | None = None
        self.scaler: Any = None
        self.threshold: float = 0.0
        self.score_metric: str = "mse"
        self.residual_scale: np.ndarray | None = None
        self.meta: dict[str, Any] = {}
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        if not (BEST_MODEL_PATH.exists() and SCALER_PATH.exists()):
            raise FileNotFoundError(
                "Trained model artifacts not found. Run `python -m backend.train_and_optimize` first."
            )
        ckpt = torch.load(BEST_MODEL_PATH, map_location=self.device, weights_only=False)
        self.model = FraudAutoencoder(**ckpt["model_kwargs"]).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()

        self.scaler = joblib.load(SCALER_PATH)
        self.threshold = float(ckpt["threshold"])
        self.score_metric = ckpt["config"].get("score_metric", "mse")
        res_scale = ckpt.get("residual_scale")
        self.residual_scale = (
            np.array(res_scale, dtype=np.float32) if res_scale is not None else None
        )
        if PIPELINE_META_PATH.exists():
            self.meta = json.loads(PIPELINE_META_PATH.read_text(encoding="utf-8"))

    def reload(self) -> None:
        """Reload model weights and metadata from disk (e.g. after retraining)."""
        self._load_artifacts()

    @torch.no_grad()
    def predict_dataframe(
        self,
        df: pd.DataFrame,
        include_trace: bool = False,
        custom_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Run end-to-end Autoencoder anomaly detection on a DataFrame of transactions."""
        if self.model is None or self.scaler is None:
            raise RuntimeError("Model is not loaded.")

        missing = set(FEATURE_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(
                f"Input is missing required feature columns: {sorted(missing)}"
            )

        t_start = time.perf_counter()

        clean_df = df[FEATURE_COLUMNS].copy()
        for col in FEATURE_COLUMNS:
            clean_df[col] = pd.to_numeric(clean_df[col], errors="coerce")
        if clean_df.isna().any().any():
            raise ValueError("Input contains non-numeric or missing feature values.")

        has_ground_truth = "Class" in df.columns
        ground_truth = None
        if has_ground_truth:
            gt_series = pd.to_numeric(df["Class"], errors="coerce")
            if not gt_series.isna().any():
                ground_truth = gt_series.astype(int).to_numpy()

        # Step 1: Feature engineering & scaling
        t_prep0 = time.perf_counter()
        X_eng = engineer_features(clean_df)
        X_scaled = self.scaler.transform(X_eng).astype(np.float32)
        prep_ms = (time.perf_counter() - t_prep0) * 1000.0

        # Step 2: Encode -> Decode -> Reconstruction Error
        t_inf0 = time.perf_counter()
        x_tensor = torch.tensor(X_scaled, dtype=torch.float32, device=self.device)
        z_tensor = self.model.encode(x_tensor)
        recon_tensor = self.model.decode(z_tensor)

        if self.score_metric == "std_mse" and self.residual_scale is not None:
            scale_t = torch.tensor(
                self.residual_scale, dtype=torch.float32, device=self.device
            )
            diff_norm = (x_tensor - recon_tensor) / scale_t
            per_feature_err = diff_norm.pow(2).cpu().numpy()
            errors = per_feature_err.mean(axis=1)
        elif self.score_metric == "top5_std_mse" and self.residual_scale is not None:
            scale_t = torch.tensor(
                self.residual_scale, dtype=torch.float32, device=self.device
            )
            diff_norm = (x_tensor - recon_tensor) / scale_t
            per_feature_err = diff_norm.pow(2).cpu().numpy()
            errors = np.sort(per_feature_err, axis=1)[:, -5:].mean(axis=1)
        elif self.score_metric == "mae":
            per_feature_err = (x_tensor - recon_tensor).abs().cpu().numpy()
            errors = compute_reconstruction_errors(
                x_tensor, recon_tensor, metric="mae"
            ).cpu().numpy()
        else:
            per_feature_err = (x_tensor - recon_tensor).pow(2).cpu().numpy()
            errors = compute_reconstruction_errors(
                x_tensor, recon_tensor, metric="mse"
            ).cpu().numpy()
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0

        active_threshold = (
            float(custom_threshold) if custom_threshold is not None else self.threshold
        )

        results = []
        z_np = z_tensor.cpu().numpy()
        recon_np = recon_tensor.cpu().numpy()

        for i in range(len(clean_df)):
            err_val = float(errors[i])
            is_suspicious = bool(err_val >= active_threshold)
            ratio = err_val / max(active_threshold, 1e-9)
            # Smooth risk score in [0, 100] anchored around threshold=50%
            risk_pct = float(100.0 * (1.0 / (1.0 + np.exp(-2.2 * (np.log10(max(ratio, 1e-6)))))))

            feat_errs = per_feature_err[i]
            top_idx = np.argsort(feat_errs)[::-1][:5]
            top_anomalies = [
                {
                    "feature": TRANSFORMED_FEATURE_NAMES[int(j)],
                    "error": round(float(feat_errs[int(j)]), 5),
                }
                for j in top_idx
            ]

            row_payload: dict[str, Any] = {
                "row_index": i + 1,
                "time": float(clean_df.iloc[i]["Time"]),
                "amount": float(clean_df.iloc[i]["Amount"]),
                "reconstruction_error": round(err_val, 6),
                "threshold": round(active_threshold, 6),
                "ratio_to_threshold": round(ratio, 4),
                "risk_score_pct": round(risk_pct, 2),
                "prediction": "Suspicious" if is_suspicious else "Normal",
                "is_suspicious": is_suspicious,
                "top_anomalous_features": top_anomalies,
            }
            if ground_truth is not None:
                row_payload["actual_class"] = int(ground_truth[i])
                row_payload["actual_label"] = (
                    "Fraud" if int(ground_truth[i]) == 1 else "Normal"
                )
            results.append(row_payload)

        suspicious_count = sum(1 for r in results if r["is_suspicious"])
        normal_count = len(results) - suspicious_count
        total_ms = (time.perf_counter() - t_start) * 1000.0

        response: dict[str, Any] = {
            "summary": {
                "total_analyzed": len(results),
                "normal_count": normal_count,
                "suspicious_count": suspicious_count,
                "suspicious_pct": round(
                    (suspicious_count / max(len(results), 1)) * 100.0, 2
                ),
                "threshold": round(active_threshold, 6),
                "score_metric": self.score_metric,
                "latency_ms": round(total_ms, 2),
            },
            "results": results,
        }

        if include_trace and len(results) > 0:
            # Detailed step-by-step trace for the first transaction (used by animated pipeline)
            first_raw = {
                k: round(float(clean_df.iloc[0][k]), 5) for k in FEATURE_COLUMNS
            }
            response["pipeline_trace"] = {
                "raw_input_preview": {
                    "Time": first_raw["Time"],
                    "Amount": first_raw["Amount"],
                    "V1": first_raw["V1"],
                    "V14": first_raw["V14"],
                    "V17": first_raw["V17"],
                },
                "engineered_count": len(TRANSFORMED_FEATURE_NAMES),
                "scaled_input_vector": [
                    round(float(v), 4) for v in X_scaled[0].tolist()
                ],
                "latent_vector": [round(float(v), 4) for v in z_np[0].tolist()],
                "reconstructed_vector": [
                    round(float(v), 4) for v in recon_np[0].tolist()
                ],
                "per_feature_errors": [
                    {
                        "feature": TRANSFORMED_FEATURE_NAMES[idx],
                        "scaled_input": round(float(X_scaled[0, idx]), 4),
                        "reconstructed": round(float(recon_np[0, idx]), 4),
                        "error": round(float(per_feature_err[0, idx]), 5),
                    }
                    for idx in range(len(TRANSFORMED_FEATURE_NAMES))
                ],
                "reconstruction_error": results[0]["reconstruction_error"],
                "threshold": results[0]["threshold"],
                "prediction": results[0]["prediction"],
                "is_suspicious": results[0]["is_suspicious"],
                "timings_ms": {
                    "preprocessing": round(prep_ms, 3),
                    "autoencoder_forward": round(inf_ms, 3),
                    "total": round(total_ms, 3),
                },
            }

        return response


@lru_cache(maxsize=1)
def get_detector_service() -> FraudDetectorService:
    """Return cached FraudDetectorService instance."""
    return FraudDetectorService()
