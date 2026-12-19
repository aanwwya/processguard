# ProcessGuard — Engineering Log

This is the living lab notebook for the project. Every meaningful change, decision, and
measurement is recorded here. Newest entries go at the top of their section.

---

## How to use this log

- **Decision log:** dated, ADR-style. Records *what* was decided, *why*, and what was
  rejected. Full ADRs live in `docs/adr/`.
- **Progress log:** one entry per issue/task. Summary, files touched, commands run, and
  results (tests/benchmarks).
- **Benchmark results:** filled in by `scripts/benchmark.py`.
- **Known issues / TODO:** open problems and follow-ups.
- **Changelog:** human-readable release notes.

---

## Decision log

### 2026-12-19 — Data source: built-in simulator
- **Decision:** Ship a seeded process simulator as the primary data source.
- **Why:** zero manual setup, no 1.3 GB downloads, fully reproducible, and we know the
  ground-truth cause sensors — which lets us *quantitatively* evaluate root-cause
  attribution.
- **Rejected:** requiring a manual TEP download; committing large datasets to git.
- **Follow-up:** optional auto-download TEP adapter as a stretch goal.
- **ADR:** `docs/adr/0001-data-source.md`.

### 2026-12-19 — Evaluation framing
- **Decision:** Run-aware splits; window-level (30 samples, stride 10) plus point-level
  detection metrics; thresholds calibrated on normal validation runs at ~1% FPR.
- **Why:** prevents leakage and gives honest, comparable numbers.

### 2026-12-19 — Stack
- **Decision:** FastAPI + Pydantic v2 + SQLAlchemy 2.0/SQLite; React + TS + Vite +
  react-plotly.js; ruff + mypy + pytest; ESLint + Prettier + tsc; GitHub Actions CI.
- **Why:** standard, local-first, no Docker, easy for reviewers to run.

---

## Progress log

### 2026-12-19 — M7 API, DB, scripts, benchmarks
- SQLAlchemy metadata models: `DatasetRecord`, `ModelRecord`, `Experiment`, `BenchmarkRecord`
  (`app/db/models.py`); engine/session + FastAPI dependency (`app/db/database.py`);
  auto-seed of models/dataset from artifacts (`app/db/seed.py`).
- Services: `model_service` (cached artifact loaders), `dataset_service` (CRUD,
  summaries, sensors, runs, time series, records, validated CSV upload), `anomaly_service`
  (PCA/IF scoring, summary + point metrics, threshold sweep, detection runs),
  `diagnosis_service` (window → classifier probs → SHAP contributors → deviations →
  correlated changes, persisted diagnosis runs).
- API routers (`/api`): datasets (+ `/runs`, `/timeseries`, `/records`, `/upload`),
  detection (+ `/scores`, `/observations`, `/threshold-sweep`), diagnosis (+
  `/explanation`), models (+ `/metrics`), experiments (list/get/create), benchmarks
  (+ `/latest`), overview; health at `/health`.
- Scripts: `scripts.bootstrap` (idempotent data → artifacts → DB seed → demo runs),
  `scripts.eda`, `scripts.evaluate`, `scripts.benchmark`; added `run.ps1` launcher and
  `.env.example`.
- Benchmark results (see `docs/benchmarks.md`): single-input p95 — PCA 1.94 ms,
  Isolation Forest 41.5 ms, RF 58.1 ms (n_jobs pinned to 1 after fit: 103 → 58 ms),
  XGBoost 7.8 ms; batch throughput — PCA ~644k rows/s, IF ~28k rows/s, RF ~6k rows/s,
  XGB ~48k rows/s; RF SHAP is ~0.8 s/window vs XGB ~18 ms (documented tradeoff; diagnosis
  defaults to XGBoost).
- Fixed: JSON columns cannot hold datetimes (strip `created_at` from experiment summary);
  IF scoring now computes `score()` once instead of twice (~2× faster).
- `pytest`: 28 passing (unit + API integration with in-memory SQLite); `ruff` and `mypy`
  clean.

### 2026-12-19 — M3–M6 ML models, evaluation, explainability
- Implemented PCA monitor (T²/SPE thresholds calibrated on normal validation),
  Isolation Forest (on PCA-whitened subspace), Random Forest + XGBoost classifiers.
- Detection evaluation at point and window level; window thresholds are calibrated
  separately so "any sample in window" does not inflate false alarms.
- Classification metrics: macro/per-class F1, confusion matrix, confused pairs, OVR
  ROC-AUC/PR-AUC, unknown-rate, threshold sweep.
- RCA: deviation ranking, SHAP (TreeExplainer), model importance vs ground-truth causes.
- Test results: PCA window F1 0.883 / FPR 0.017; IF window F1 0.516 / FPR 0.009;
  RF macro-F1 0.908; XGB macro-F1 0.938; SHAP top-1 ≈0.92–0.95, top-5 0.99.
- Fixed an RCA hit-rate double-counting bug found while reviewing the first metrics run.

### 2026-12-19 — M1 Simulator + M2 Preprocessing
- Implemented the process simulator: 24 latent drivers, 28 sensors, 3 operating modes,
  12 fault families, seeded per run, ground-truth cause sensors recorded.
- Implemented the preprocessing pipeline: schema validation, constant-feature detection,
  scaler fit on train-normal only, run-aware sliding windows, JSON config persistence.
- Generated `data/processed/processguard.parquet` (234,000 rows, 390 runs, ~24 s).
- `pytest`: 10 passing (simulator determinism/splits/faults, preprocessing leakage/windows).

### 2026-12-19 — Project kickoff
- Wrote `PRD.md`, `NOTES.md`, `README.md`, and `docs/` skeleton.
- Added repo config (`.gitignore`, `.editorconfig`, `LICENSE`).
- Set up git, connected `origin`, pushed initial commit.
- Created milestones, labels, and ordered issues.

---

## Benchmark results

_Filled in by `scripts/benchmark.py` once models exist. See `docs/benchmarks.md`._

---

## Known issues / TODO

- [x] Implement simulator (M1).
- [x] Implement preprocessing pipeline (M2).
- [x] PCA monitoring (M3).
- [x] Isolation Forest (M4).
- [x] RF + XGBoost (M5).
- [x] Explainability + RCA evaluation (M6).
- [x] API + DB (M7).
- [ ] Frontend (M8).
- [ ] Benchmarks + polish (M9).
- [ ] GitHub Actions CI workflow.
- [ ] README polish (diagram, screenshots, results, quickstart verified).

---

## Changelog

### Unreleased
- Initial repository scaffolding and documentation.
