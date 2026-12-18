"""One-command launcher for SentinelAE (auto-prepares model if missing and starts FastAPI + React UI)."""

from __future__ import annotations

import os
import sys
import webbrowser
from pathlib import Path
from threading import Timer

import uvicorn

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.config import BEST_MODEL_PATH, EVALUATION_RESULTS_PATH


def main() -> None:
    if not (BEST_MODEL_PATH.exists() and EVALUATION_RESULTS_PATH.exists()):
        print("Trained model artifacts not found. Running dataset setup & Autoencoder optimization...")
        from backend.train_and_optimize import run_optimization_and_save

        run_optimization_and_save()

    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    url = f"http://{host}:{port}"
    print(f"Starting SentinelAE server at {url}")
    if os.environ.get("OPEN_BROWSER", "1") == "1":
        Timer(1.5, lambda: webbrowser.open(f"http://127.0.0.1:{port}")).start()

    uvicorn.run("backend.main:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
