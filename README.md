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

_Coming as the scaffold lands._ One command will bootstrap data, train models, seed the
database, and start both servers.

## Architecture

See [docs/architecture.md](docs/architecture.md).

## Evaluation

See [docs/evaluation.md](docs/evaluation.md) and [docs/benchmarks.md](docs/benchmarks.md).

## Limitations

This is a research and demonstration platform, not a certified industrial safety system.
See the limitations section in [PRD.md](PRD.md#15-limitations-must-appear-in-readme-and-ui).

## License

MIT — see [LICENSE](LICENSE).
