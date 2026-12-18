# SentinelAE — Credit Card Fraud Detection Using Deep Learning (Autoencoder)

An end-to-end, animated full-stack Deep Learning web application for **unsupervised credit card fraud detection** using an optimized **PyTorch Deep Autoencoder** trained exclusively on legitimate transactions from the ULB Credit Card Fraud Detection dataset.

> **Academic Demonstration Notice:** This application is developed strictly for academic Deep Learning research and demonstration. It is **not** a production banking security or payment authorization system.

---

## Architecture & Tech Stack
- **Deep Learning:** PyTorch Denoising Autoencoder (`backend/autoencoder.py`, `backend/train_and_optimize.py`)
- **Backend API:** FastAPI + Uvicorn + Pandas + NumPy + Scikit-learn (`backend/main.py`, `backend/inference.py`)
- **Frontend UI:** React 18 + Vite + Tailwind CSS + Framer Motion + Recharts (`frontend/`)
- **Dataset:** ULB Machine Learning Group Credit Card Fraud Detection (`284,807` transactions, `492` frauds, `30` raw features) — acquired automatically with zero manual setup (`data/raw/` is git-ignored due to GitHub's 100 MB limit and re-downloads automatically on first run).

---

## Unseen Held-Out Test Performance
Evaluated once on `42,559` unseen transactions (`42,488` normal, `71` fraud) using the Validation-selected model (`exp_09_quantile_dae_gelu`, `τ = 36.558784`):

| Metric | Validation | Unseen Test |
|---|---:|---:|
| Accuracy | 99.94% | **99.94%** |
| ROC-AUC | 94.04% | **95.61%** |
| Precision | 84.38% | **83.33%** |
| Recall | 76.06% | **77.46%** |
| F1-Score | 80.00% | **80.29%** |
| PR-AUC | 63.85% | **64.55%** |

---

## Opening & Modifying in VS Code

1. Open the project folder in VS Code:
   ```powershell
   code ""C:\Users\harsh\OneDrive\Desktop\credit_fraud_detection_project.zip""
   ```
2. **Run / Debug with F5:** `.vscode/launch.json` includes ready-to-use configurations:
   - `SentinelAE: Launch Full App (Port 8000)` — runs the full FastAPI + built React app.
   - `SentinelAE: FastAPI Backend Dev (--reload)` — auto-reloads Python changes.
   - `SentinelAE: Train & Optimize Autoencoder` — re-runs all 10 optimization experiments.
3. **Live React Frontend Editing (Hot Reload):**
   - Terminal 1 (Backend): `..\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --port 8000`
   - Terminal 2 (Frontend): `cd frontend` then `& "$env:LOCALAPPDATA\Programs\nodejs\npm.cmd" run dev` → open `http://127.0.0.1:5173`.
   - When ready to bundle changes into the unified server, run `& "$env:LOCALAPPDATA\Programs\nodejs\npm.cmd" run build` inside `frontend/`.

---

## Quick Launch (Production Mode)

```powershell
..\.venv\Scripts\python.exe run_app.py
```

`run_app.py` automatically verifies dataset/model artifacts (running download + optimization if missing) and launches the unified FastAPI + React web application at `http://127.0.0.1:8000`.

---

## Pushing to GitHub

`.gitignore` automatically excludes `data/raw/` (`150 MB` CSV) and `frontend/node_modules/` while keeping `models/` (`~1.4 MB`) and `artifacts/` (`~115 KB`) so anyone cloning the repository can run it immediately.

```powershell
git init
git add .
git commit -m "Initial commit: SentinelAE Credit Card Fraud Detection (Autoencoder)"
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
git push -u origin main
```
