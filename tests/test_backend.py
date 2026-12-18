"""Automated verification tests for SentinelAE FastAPI backend and Autoencoder pipeline."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import BEST_MODEL_PATH, EVALUATION_RESULTS_PATH, SAMPLE_TRANSACTIONS_PATH
from backend.main import app

client = TestClient(app)


def test_artifacts_exist():
    assert BEST_MODEL_PATH.exists(), "Best Autoencoder checkpoint missing"
    assert EVALUATION_RESULTS_PATH.exists(), "Evaluation JSON missing"
    assert SAMPLE_TRANSACTIONS_PATH.exists(), "Sample transactions JSON missing"


def test_health_and_overview_endpoints():
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["artifacts_ready"] is True

    for endpoint in ("/api/overview", "/api/dataset", "/api/experiments", "/api/training", "/api/evaluation", "/api/samples"):
        resp = client.get(endpoint)
        assert resp.status_code == 200, f"{endpoint} failed with {resp.status_code}"


def test_evaluation_integrity():
    data = json.loads(EVALUATION_RESULTS_PATH.read_text(encoding="utf-8"))
    test_m = data["test"]["metrics"]
    assert test_m["total_samples"] > 40000
    assert test_m["actual_fraud"] > 50
    for key in ("accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc"):
        assert 0.0 <= test_m[key] <= 100.0


def test_single_prediction_and_trace():
    samples = client.get("/api/samples").json()["samples"]
    assert len(samples) >= 2
    payload = {"transactions": [samples[0]["features"]], "include_trace": True}
    resp = client.post("/api/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["summary"]["total_analyzed"] == 1
    assert "pipeline_trace" in body
    assert len(body["pipeline_trace"]["latent_vector"]) > 0
    assert body["results"][0]["prediction"] in ("Normal", "Suspicious")


def test_csv_batch_prediction():
    samples = client.get("/api/samples").json()["samples"]
    cols = ["Time", *[f"V{i}" for i in range(1, 29)], "Amount", "Class"]
    lines = [",".join(cols)]
    for s in samples:
        vals = [str(s["features"][c]) for c in cols[:-1]] + [str(s["ground_truth_class"])]
        lines.append(",".join(vals))
    csv_bytes = "\n".join(lines).encode("utf-8")

    resp = client.post(
        "/api/predict-csv",
        files={"file": ("test_batch.csv", csv_bytes, "text/csv")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["summary"]["total_analyzed"] == len(samples)
    assert len(body["results"]) == len(samples)
