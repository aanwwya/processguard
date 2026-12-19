# Architecture

ProcessGuard is a local-first, two-process application: a FastAPI backend and a React +
Vite frontend. There is no Docker and no database server; SQLite stores metadata and the
filesystem stores datasets and model artifacts.

## High-level layout

```
┌──────────────────────────────┐        HTTP/JSON        ┌──────────────────────────────┐
│  Frontend (React + TS + Vite) │  ───────────────────▶  │  Backend (FastAPI)            │
│  pages, charts, API client    │  ◀───────────────────  │  api → services → ml / db     │
└──────────────────────────────┘                         └───────────────┬──────────────┘
                                                                          │
                                          ┌───────────────────────────────┼───────────────────────────────┐
                                          ▼                               ▼                               ▼
                                  ┌───────────────┐              ┌─────────────────┐              ┌───────────────┐
                                  │ Simulator     │              │ ML models       │              │ SQLite (meta) │
                                  │ (seeded)      │──parquet──▶  │ PCA/IF/RF/XGB   │──artifacts──▶ │ datasets,     │
                                  └───────────────┘              │ + SHAP          │              │ models, runs  │
                                                                 └─────────────────┘              └───────────────┘
```

## Backend layers

- **api/** — FastAPI routers. Validate requests, call services, return Pydantic schemas.
- **services/** — orchestration: loading, preprocessing, running detection/diagnosis,
  persisting experiment runs.
- **ml/** — pure model logic: PCA monitor, Isolation Forest, classifiers, evaluation,
  explainability. Deterministic and unit-testable.
- **simulator/** — seeded synthetic process generator with fault injection.
- **db/** — SQLAlchemy models, session management, auto-seed.
- **schemas/** — Pydantic request/response models.

Dependencies point inward: `api → services → ml/db`. ML code does not import FastAPI.

## Frontend layers

- **pages/** — Overview, Dataset Explorer, Anomaly Detection, Diagnosis, Process Monitor,
  Model Laboratory, Experiment History.
- **components/** — shared layout, tables, cards, status badges.
- **charts/** — Plotly wrappers (time series, PCA scatter, T²/SPE, confusion matrix,
  feature importance, heatmap).
- **services/** — typed API client.
- **hooks/**, **types/** — data fetching and shared types.

## Data flow

1. `scripts/bootstrap.py` generates parquet data (if missing), preprocesses, trains all
   models, saves artifacts, and seeds SQLite.
2. The API loads artifacts lazily and serves predictions.
3. The frontend calls the API; every chart is backed by a real endpoint.

## Key decisions

- Simulator over external dataset download (see `docs/adr/0001-data-source.md`).
- Metadata in SQLite; large files on disk.
- Run-aware splits to avoid time-series leakage.
