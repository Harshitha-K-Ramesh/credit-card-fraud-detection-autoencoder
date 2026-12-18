"""Multi-experiment Autoencoder optimization, threshold tuning, and unseen Test evaluation."""

from __future__ import annotations

import copy
import json
import random
import time
from dataclasses import asdict, dataclass
from typing import Any

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from .autoencoder import FraudAutoencoder, compute_reconstruction_errors
from .config import (
    BEST_MODEL_PATH,
    EVALUATION_RESULTS_PATH,
    EXPERIMENTS_PATH,
    PIPELINE_META_PATH,
    RANDOM_SEED,
    SCALER_PATH,
    TRAINING_HISTORY_PATH,
)
from .dataset_loader import compute_dataset_summary, load_raw_dataset
from .evaluate import compute_classification_metrics, compute_full_evaluation_report
from .preprocessing import make_scaler, prepare_zero_leakage_splits


def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class ExperimentConfig:
    exp_id: str
    name: str
    hidden_dims: list[int]
    latent_dim: int
    activation: str
    norm_type: str | None
    dropout: float
    scaler_name: str
    train_loss_type: str  # 'mse', 'mae', 'huber'
    score_metric: str  # 'mse', 'mae', 'std_mse'
    learning_rate: float
    batch_size: int
    epochs: int
    weight_decay: float
    noise_std: float = 0.0
    l1_latent: float = 0.0


def build_experiment_suite() -> list[ExperimentConfig]:
    """Define diverse Autoencoder architectures & training hyperparameters to benchmark."""
    return [
        ExperimentConfig(
            exp_id="exp_01_baseline",
            name="Baseline Shallow AE (ReLU, MSE)",
            hidden_dims=[20],
            latent_dim=10,
            activation="relu",
            norm_type="none",
            dropout=0.0,
            scaler_name="standard",
            train_loss_type="mse",
            score_metric="mse",
            learning_rate=2e-3,
            batch_size=4096,
            epochs=30,
            weight_decay=0.0,
        ),
        ExperimentConfig(
            exp_id="exp_02_tanh_deep",
            name="Symmetric Deep AE (Tanh, Latent 6)",
            hidden_dims=[24, 16],
            latent_dim=6,
            activation="tanh",
            norm_type="none",
            dropout=0.0,
            scaler_name="standard",
            train_loss_type="mse",
            score_metric="mse",
            learning_rate=2e-3,
            batch_size=4096,
            epochs=35,
            weight_decay=1e-5,
        ),
        ExperimentConfig(
            exp_id="exp_03_mae_elu",
            name="Robust MAE Deep AE (ELU + LayerNorm, Latent 5)",
            hidden_dims=[28, 18, 12],
            latent_dim=5,
            activation="elu",
            norm_type="layer",
            dropout=0.0,
            scaler_name="standard",
            train_loss_type="mae",
            score_metric="mae",
            learning_rate=2e-3,
            batch_size=4096,
            epochs=40,
            weight_decay=1e-5,
        ),
        ExperimentConfig(
            exp_id="exp_04_sparse_gelu",
            name="Sparse Latent AE (GELU + L1 Latent, Latent 6)",
            hidden_dims=[24, 16],
            latent_dim=6,
            activation="gelu",
            norm_type="layer",
            dropout=0.0,
            scaler_name="standard",
            train_loss_type="mse",
            score_metric="mse",
            learning_rate=2e-3,
            batch_size=4096,
            epochs=40,
            weight_decay=1e-5,
            l1_latent=1e-4,
        ),
        ExperimentConfig(
            exp_id="exp_05_robust_huber",
            name="RobustScaler Bottleneck AE (SiLU, Huber/MAE)",
            hidden_dims=[28, 18, 10],
            latent_dim=4,
            activation="silu",
            norm_type="layer",
            dropout=0.0,
            scaler_name="robust",
            train_loss_type="huber",
            score_metric="mae",
            learning_rate=2e-3,
            batch_size=4096,
            epochs=40,
            weight_decay=5e-5,
        ),
        ExperimentConfig(
            exp_id="exp_06_power_dae",
            name="Yeo-Johnson Power DAE (SiLU, Noise=0.10)",
            hidden_dims=[32, 20, 12],
            latent_dim=6,
            activation="silu",
            norm_type="layer",
            dropout=0.0,
            scaler_name="power",
            train_loss_type="mse",
            score_metric="std_mse",
            learning_rate=2e-3,
            batch_size=4096,
            epochs=45,
            weight_decay=1e-4,
            noise_std=0.10,
        ),
        ExperimentConfig(
            exp_id="exp_07_quantile_bottleneck",
            name="Quantile-Normal Bottleneck DAE (SiLU, Latent 8)",
            hidden_dims=[48, 24],
            latent_dim=8,
            activation="silu",
            norm_type="layer",
            dropout=0.0,
            scaler_name="quantile",
            train_loss_type="mse",
            score_metric="std_mse",
            learning_rate=3e-3,
            batch_size=8192,
            epochs=65,
            weight_decay=1e-4,
            noise_std=0.15,
        ),
        ExperimentConfig(
            exp_id="exp_08_quantile_dae_96",
            name="Quantile-Normal DAE (SiLU, [96,48]->24, Noise=0.45)",
            hidden_dims=[96, 48],
            latent_dim=24,
            activation="silu",
            norm_type="layer",
            dropout=0.0,
            scaler_name="quantile",
            train_loss_type="mse",
            score_metric="top5_std_mse",
            learning_rate=3e-3,
            batch_size=8192,
            epochs=80,
            weight_decay=1e-4,
            noise_std=0.45,
        ),
        ExperimentConfig(
            exp_id="exp_09_quantile_dae_gelu",
            name="Quantile-Normal DAE (GELU, [128,64]->26, StdMSE)",
            hidden_dims=[128, 64],
            latent_dim=26,
            activation="gelu",
            norm_type="layer",
            dropout=0.0,
            scaler_name="quantile",
            train_loss_type="mse",
            score_metric="std_mse",
            learning_rate=3e-3,
            batch_size=8192,
            epochs=90,
            weight_decay=1e-4,
            noise_std=0.60,
        ),
        ExperimentConfig(
            exp_id="exp_10_quantile_dae_silu_opt",
            name="Quantile-Normal DAE (SiLU, [128,64]->26, Noise=0.55)",
            hidden_dims=[128, 64],
            latent_dim=26,
            activation="silu",
            norm_type="layer",
            dropout=0.0,
            scaler_name="quantile",
            train_loss_type="mse",
            score_metric="std_mse",
            learning_rate=3e-3,
            batch_size=8192,
            epochs=80,
            weight_decay=1e-4,
            noise_std=0.55,
        ),
    ]


@torch.no_grad()
def infer_scores(
    model: FraudAutoencoder,
    X_scaled: np.ndarray,
    score_metric: str,
    device: torch.device,
    residual_scale: np.ndarray | None = None,
    batch_size: int = 4096,
) -> np.ndarray:
    """Compute per-sample anomaly reconstruction error scores in batches."""
    model.eval()
    scores_list = []
    scale_tensor = (
        torch.tensor(residual_scale, dtype=torch.float32, device=device)
        if residual_scale is not None
        else None
    )

    for start in range(0, len(X_scaled), batch_size):
        xb = torch.tensor(
            X_scaled[start : start + batch_size], dtype=torch.float32, device=device
        )
        recon, _ = model(xb)
        if score_metric == "std_mse" and scale_tensor is not None:
            norm_diff = (xb - recon) / scale_tensor
            err = norm_diff.pow(2).mean(dim=1)
        elif score_metric == "top5_std_mse" and scale_tensor is not None:
            norm_diff = (xb - recon) / scale_tensor
            sq_err = norm_diff.pow(2)
            top_vals, _ = torch.topk(sq_err, k=min(5, sq_err.shape[1]), dim=1)
            err = top_vals.mean(dim=1)
        elif score_metric in ("std_mse", "top5_std_mse"):
            err = compute_reconstruction_errors(xb, recon, metric="mse")
        else:
            err = compute_reconstruction_errors(xb, recon, metric=score_metric)
        scores_list.append(err.cpu().numpy())

    return np.concatenate(scores_list, axis=0)


@torch.no_grad()
def compute_normal_residual_scale(
    model: FraudAutoencoder,
    X_train_normal_scaled: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Compute per-feature residual std on normal training samples (unsupervised, zero leakage)."""
    model.eval()
    diffs = []
    for start in range(0, len(X_train_normal_scaled), 2048):
        xb = torch.tensor(
            X_train_normal_scaled[start : start + 2048],
            dtype=torch.float32,
            device=device,
        )
        recon, _ = model(xb)
        diffs.append((xb - recon).cpu().numpy())
    all_diffs = np.concatenate(diffs, axis=0)
    stds = np.std(all_diffs, axis=0)
    return np.clip(stds, a_min=1e-3, a_max=None).astype(np.float32)


def find_optimal_threshold_on_validation(
    y_val: np.ndarray,
    val_scores: np.ndarray,
) -> tuple[float, dict[str, Any]]:
    """Find optimal anomaly threshold using Validation PR curve (maximizing F1, breaking ties by PR balance)."""
    precisions, recalls, thresholds = precision_recall_curve(y_val, val_scores)
    # thresholds has length N-1 corresponding to precisions[:-1], recalls[:-1]
    p = precisions[:-1]
    r = recalls[:-1]
    denom = p + r
    f1_scores = np.divide(
        2.0 * p * r,
        denom,
        out=np.zeros_like(denom, dtype=np.float64),
        where=denom > 0,
    )

    best_idx = int(np.argmax(f1_scores))
    best_threshold = float(thresholds[best_idx])

    # Also compute unsupervised 99.5th percentile of validation normal scores for reference
    val_norm_scores = val_scores[y_val == 0]
    p995_threshold = float(np.percentile(val_norm_scores, 99.5))

    return best_threshold, {
        "best_f1_threshold": best_threshold,
        "val_f1_at_best": round(float(f1_scores[best_idx]) * 100.0, 4),
        "val_precision_at_best": round(float(p[best_idx]) * 100.0, 4),
        "val_recall_at_best": round(float(r[best_idx]) * 100.0, 4),
        "unsupervised_p995_normal_threshold": p995_threshold,
    }


def train_single_experiment(
    cfg: ExperimentConfig,
    scaler: Any,
    X_train_scaled: np.ndarray,
    X_val_scaled: np.ndarray,
    y_val: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    """Train one Autoencoder experiment exclusively on normal training samples and evaluate on Validation."""
    t0 = time.perf_counter()
    set_seed(RANDOM_SEED)

    # Split a 10% internal normal-only early-stopping subset from X_train_scaled
    n_train = len(X_train_scaled)
    n_es = max(int(0.10 * n_train), 1000)
    perm = np.random.RandomState(RANDOM_SEED).permutation(n_train)
    es_idx, tr_idx = perm[:n_es], perm[n_es:]

    tr_tensor = torch.tensor(X_train_scaled[tr_idx], dtype=torch.float32, device=device)
    es_tensor = torch.tensor(X_train_scaled[es_idx], dtype=torch.float32, device=device)
    n_tr = len(tr_tensor)

    model = FraudAutoencoder(
        input_dim=X_train_scaled.shape[1],
        hidden_dims=cfg.hidden_dims,
        latent_dim=cfg.latent_dim,
        activation=cfg.activation,
        dropout=cfg.dropout,
        norm_type=cfg.norm_type,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.epochs, eta_min=cfg.learning_rate * 0.05
    )

    best_es_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    patience = 12
    no_improve = 0
    history = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        epoch_loss = 0.0
        total_items = 0

        rand_idx = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, cfg.batch_size):
            batch_idx = rand_idx[start : start + cfg.batch_size]
            xb = tr_tensor[batch_idx]
            if cfg.noise_std > 0.0:
                noisy_xb = xb + torch.randn_like(xb) * cfg.noise_std
            else:
                noisy_xb = xb

            optimizer.zero_grad()
            recon, z = model(noisy_xb)
            rec_err = compute_reconstruction_errors(xb, recon, metric=cfg.train_loss_type)
            loss = rec_err.mean()
            if cfg.l1_latent > 0.0:
                loss = loss + cfg.l1_latent * z.abs().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            bs = xb.size(0)
            epoch_loss += float(loss.item()) * bs
            total_items += bs

        scheduler.step()
        train_loss = epoch_loss / max(total_items, 1)

        # Normal-only early stopping validation loss
        model.eval()
        with torch.no_grad():
            es_losses = []
            for start in range(0, len(es_tensor), 4096):
                batch_es = es_tensor[start : start + 4096]
                recon_es, _ = model(batch_es)
                es_losses.append(
                    compute_reconstruction_errors(
                        batch_es, recon_es, metric=cfg.train_loss_type
                    )
                )
            es_loss = float(torch.cat(es_losses).mean().item())

        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "normal_val_loss": round(es_loss, 6),
                "lr": round(float(optimizer.param_groups[0]["lr"]), 7),
            }
        )

        if es_loss < best_es_loss - 1e-6:
            best_es_loss = es_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)

    residual_scale = None
    if cfg.score_metric in ("std_mse", "top5_std_mse"):
        residual_scale = compute_normal_residual_scale(model, X_train_scaled, device)

    val_scores = infer_scores(
        model,
        X_val_scaled,
        score_metric=cfg.score_metric,
        device=device,
        residual_scale=residual_scale,
    )
    val_roc_auc = float(roc_auc_score(y_val, val_scores)) * 100.0
    val_pr_auc = float(average_precision_score(y_val, val_scores)) * 100.0
    best_thresh, thresh_meta = find_optimal_threshold_on_validation(y_val, val_scores)
    val_metrics = compute_classification_metrics(y_val, val_scores, best_thresh)

    elapsed = round(time.perf_counter() - t0, 2)

    return {
        "config": asdict(cfg),
        "architecture": model.architecture_summary(),
        "epochs_completed": len(history),
        "best_normal_val_loss": round(best_es_loss, 6),
        "duration_sec": elapsed,
        "val_metrics": val_metrics,
        "val_roc_auc": round(val_roc_auc, 4),
        "val_pr_auc": round(val_pr_auc, 4),
        "threshold_meta": thresh_meta,
        "history": history,
        "_model": model,
        "_scaler": scaler,
        "_residual_scale": residual_scale,
        "_best_threshold": best_thresh,
    }


def run_optimization_and_save() -> dict[str, Any]:
    """Run full data prep, multi-experiment optimization, save best model, and evaluate once on unseen Test."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running Autoencoder optimization on device: {device}", flush=True)

    df, source = load_raw_dataset()
    dataset_summary = compute_dataset_summary(df, source)
    splits = prepare_zero_leakage_splits(df)

    suite = build_experiment_suite()
    scaler_cache: dict[str, tuple[Any, np.ndarray, np.ndarray]] = {}
    results = []

    for idx, cfg in enumerate(suite, start=1):
        if cfg.scaler_name not in scaler_cache:
            sc = make_scaler(cfg.scaler_name)
            x_tr_sc = sc.fit_transform(splits.X_train_normal_eng).astype(np.float32)
            x_va_sc = sc.transform(splits.X_val_eng).astype(np.float32)
            scaler_cache[cfg.scaler_name] = (sc, x_tr_sc, x_va_sc)
        sc, x_tr_sc, x_va_sc = scaler_cache[cfg.scaler_name]

        print(f"[{idx}/{len(suite)}] Running {cfg.exp_id}: {cfg.name} ...", flush=True)
        res = train_single_experiment(
            cfg,
            sc,
            x_tr_sc,
            x_va_sc,
            splits.y_val,
            device=device,
        )
        m = res["val_metrics"]
        print(
            f"   -> Val Acc={m['accuracy']:.2f}% Prec={m['precision']:.2f}% "
            f"Rec={m['recall']:.2f}% F1={m['f1_score']:.2f}% "
            f"ROC-AUC={m['roc_auc']:.2f}% PR-AUC={m['pr_auc']:.2f}% ({res['duration_sec']}s)",
            flush=True,
        )
        results.append(res)

    # Select best model strictly by Validation composite score (PR-AUC + F1-score)
    results.sort(
        key=lambda r: (r["val_metrics"]["f1_score"] + r["val_metrics"]["pr_auc"]) / 2.0,
        reverse=True,
    )
    best = results[0]
    best_cfg = best["config"]
    best_model: FraudAutoencoder = best["_model"]
    best_scaler = best["_scaler"]
    best_residual_scale = best["_residual_scale"]
    best_threshold = float(best["_best_threshold"])

    print(
        f"\nSelected Best Model (Validation): {best_cfg['exp_id']} — {best_cfg['name']}"
    )
    print(
        f"Validation: F1={best['val_metrics']['f1_score']:.2f}%, "
        f"PR-AUC={best['val_metrics']['pr_auc']:.2f}%, "
        f"ROC-AUC={best['val_metrics']['roc_auc']:.2f}%"
    )

    # Final ONE-TIME evaluation on completely UNSEEN Test set
    X_test_scaled = best_scaler.transform(splits.X_test_eng).astype(np.float32)
    test_scores = infer_scores(
        best_model,
        X_test_scaled,
        score_metric=best_cfg["score_metric"],
        device=device,
        residual_scale=best_residual_scale,
    )
    test_eval = compute_full_evaluation_report(
        splits.y_test, test_scores, best_threshold, split_name="test"
    )
    # Also store validation evaluation report so UI clearly distinguishes Train / Val / Test
    val_scores_best = infer_scores(
        best_model,
        best_scaler.transform(splits.X_val_eng).astype(np.float32),
        score_metric=best_cfg["score_metric"],
        device=device,
        residual_scale=best_residual_scale,
    )
    val_eval = compute_full_evaluation_report(
        splits.y_val, val_scores_best, best_threshold, split_name="validation"
    )

    # Also compute training normal reconstruction error stats
    X_train_scaled_best = best_scaler.transform(splits.X_train_normal_eng).astype(
        np.float32
    )
    train_normal_scores = infer_scores(
        best_model,
        X_train_scaled_best,
        score_metric=best_cfg["score_metric"],
        device=device,
        residual_scale=best_residual_scale,
    )

    tm = test_eval["metrics"]
    print(
        f"\nUNSEEN TEST SET RESULTS ({tm['total_samples']} txns, {tm['actual_fraud']} frauds):"
    )
    print(
        f"  Accuracy={tm['accuracy']:.2f}% | Precision={tm['precision']:.2f}% | "
        f"Recall={tm['recall']:.2f}% | F1={tm['f1_score']:.2f}% | "
        f"ROC-AUC={tm['roc_auc']:.2f}% | PR-AUC={tm['pr_auc']:.2f}%"
    )
    print(f"  Confusion Matrix: {tm['confusion_matrix']}")

    # Persist best model checkpoint, scaler, and metadata
    torch.save(
        {
            "model_state_dict": best_model.state_dict(),
            "model_kwargs": {
                "input_dim": best_model.input_dim,
                "hidden_dims": best_model.hidden_dims,
                "latent_dim": best_model.latent_dim,
                "activation": best_model.activation_name,
                "dropout": best_model.dropout_rate,
                "norm_type": best_model.norm_type,
            },
            "config": best_cfg,
            "threshold": best_threshold,
            "residual_scale": (
                best_residual_scale.tolist() if best_residual_scale is not None else None
            ),
        },
        BEST_MODEL_PATH,
    )
    joblib.dump(best_scaler, SCALER_PATH)

    pipeline_meta = {
        "best_experiment_id": best_cfg["exp_id"],
        "best_experiment_name": best_cfg["name"],
        "config": best_cfg,
        "architecture": best["architecture"],
        "threshold": best_threshold,
        "threshold_meta": best["threshold_meta"],
        "device_trained": str(device),
        "split_stats": splits.split_stats,
        "train_normal_score_summary": {
            "mean": round(float(train_normal_scores.mean()), 6),
            "median": round(float(np.median(train_normal_scores)), 6),
            "p95": round(float(np.percentile(train_normal_scores, 95)), 6),
            "p99": round(float(np.percentile(train_normal_scores, 99)), 6),
        },
    }
    PIPELINE_META_PATH.write_text(json.dumps(pipeline_meta, indent=2), encoding="utf-8")

    # Save stripped experiment comparison list (no heavy torch objects)
    serializable_experiments = []
    for rank, r in enumerate(results, start=1):
        serializable_experiments.append(
            {
                "rank": rank,
                "is_selected": rank == 1,
                "config": r["config"],
                "architecture": r["architecture"],
                "epochs_completed": r["epochs_completed"],
                "best_normal_val_loss": r["best_normal_val_loss"],
                "duration_sec": r["duration_sec"],
                "val_metrics": r["val_metrics"],
                "threshold_meta": r["threshold_meta"],
            }
        )
    EXPERIMENTS_PATH.write_text(
        json.dumps(serializable_experiments, indent=2), encoding="utf-8"
    )

    TRAINING_HISTORY_PATH.write_text(
        json.dumps(
            {
                "best_experiment_id": best_cfg["exp_id"],
                "best_experiment_name": best_cfg["name"],
                "epochs_completed": best["epochs_completed"],
                "best_normal_val_loss": best["best_normal_val_loss"],
                "history": best["history"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    EVALUATION_RESULTS_PATH.write_text(
        json.dumps(
            {
                "dataset_summary_ref": dataset_summary["total_transactions"],
                "split_stats": splits.split_stats,
                "train_normal_score_summary": pipeline_meta["train_normal_score_summary"],
                "validation": val_eval,
                "test": test_eval,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "pipeline_meta": pipeline_meta,
        "experiments": serializable_experiments,
        "test_metrics": tm,
    }


if __name__ == "__main__":
    run_optimization_and_save()
