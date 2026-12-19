# ProcessGuard

**Industrial process fault detection and root-cause diagnosis** — an end-to-end machine
learning platform with a FastAPI backend and a React + TypeScript frontend.

> Status: under active development. See [PRD.md](PRD.md) for requirements and
> [NOTES.md](NOTES.md) for the engineering log.

## What it does

- Learns normal behaviour of a multivariate industrial process.
- Detects anomalies with **PCA (T² / SPE)** and **Isolation Forest**.
- Classifies known **fault categories** with **Random Forest** and **XGBoost**, abstaining
  when uncertain.
- Explains predictions with ranked sensor contributions (**SHAP**) and compares them to
  **ground-truth** injected causes.
- Compares models on task-appropriate metrics plus **latency, throughput, memory, and size**.
- Runs fully locally, with no Docker and no paid services.

## Data

ProcessGuard uses a **built-in, seeded process simulator** so it runs with zero manual
setup. See [docs/dataset.md](docs/dataset.md).

## Quickstart

**Prerequisites:** Python 3.12+, Node 20+ (only if you want the UI), Windows PowerShell.

### Backend only

```powershell
python -m venv backend\.venv
backend\.venv\Scripts\python -m pip install -r backend\requirements.txt -r backend\requirements-dev.txt
backend\.venv\Scripts\python -m scripts.bootstrap
backend\.venv\Scripts\python -m uvicorn app.main:app --port 8000 --app-dir backend
```

`scripts.bootstrap` is idempotent: it generates the seeded dataset (if missing), trains
all four models and stores artifacts (if missing), seeds SQLite, and records a few demo
experiments. Use `--force` to regenerate data and retrain.

### Full stack (one command)

```powershell
.\run.ps1
```

This runs the bootstrap, starts the API on `http://127.0.0.1:8000`, and starts the Vite
dev server on `http://localhost:5173`. Use `.\run.ps1 -SkipFrontend` for API only.

Useful endpoints once running: `GET /health`, `GET /api/overview`, `GET /docs`.

### Other backend scripts

```powershell
backend\.venv\Scripts\python -m scripts.eda        # dataset profile
backend\.venv\Scripts\python -m scripts.evaluate   # evaluation report from artifacts/metrics.json
backend\.venv\Scripts\python -m scripts.benchmark  # latency/throughput/memory benchmarks
backend\.venv\Scripts\python -m pytest             # tests
```

## Architecture

See [docs/architecture.md](docs/architecture.md).

## Evaluation

See [docs/evaluation.md](docs/evaluation.md) and [docs/benchmarks.md](docs/benchmarks.md).

## Limitations

This is a research and demonstration platform, not a certified industrial safety system.
See the limitations section in [PRD.md](PRD.md#15-limitations-must-appear-in-readme-and-ui).

## License

MIT — see [LICENSE](LICENSE).
