# ProcessGuard — Product Requirements Document (PRD)

> Industrial process fault detection and root-cause diagnosis.
> Machine learning engineering + full-stack application.

- **Status:** Living document (v1.0)
- **Owner:** aanwwya
- **Last updated:** 2026-12-19
- **Related docs:** [Architecture](docs/architecture.md) · [Dataset](docs/dataset.md) · [Evaluation](docs/evaluation.md) · [Benchmarks](docs/benchmarks.md) · [Engineering log](NOTES.md)

---

## 1. Overview

ProcessGuard is an industrial machine-monitoring and fault-diagnosis platform. It learns
the normal behaviour of a multivariate process, flags abnormal operating conditions,
classifies known fault categories, and surfaces the sensor variables that most likely
contributed to a detected fault.

Industrial processes have many interconnected sensors (temperature, pressure, flow, level,
composition, valve position). When something fails, symptoms appear across multiple
sensors, so single-threshold alarms miss complex multivariate faults. ProcessGuard
addresses this with a combination of statistical process monitoring (PCA T²/SPE),
unsupervised anomaly detection (Isolation Forest), and supervised fault classification
(Random Forest, XGBoost), backed by explainability (SHAP) and a web application for
exploration.

The project is a demonstration and research platform. It is **not** a certified safety
system.

## 2. Goals

1. Provide an end-to-end, reproducible ML system: data → preprocessing → models →
   evaluation → API → UI.
2. Detect abnormal process behaviour using multiple complementary methods and compare them
   fairly.
3. Classify known fault categories and honestly abstain when uncertain.
4. Explain predictions with ranked sensor contributions, and **quantify** how well
   root-cause attribution recovers the true cause.
5. Expose everything through a clean REST API and a professional industrial UI backed by
   real results only.
6. Demonstrate SDE-3 engineering: clean architecture, tests, CI, benchmarks, documentation.

## 3. Non-goals

- Real-time connection to a physical plant or PLC/SCADA.
- Certified industrial safety compliance.
- Deep-learning sequence models (LSTM/Transformer) in the MVP.
- Multi-tenant auth, cloud deployment, or Docker (explicitly out of scope).
- Generalizing across arbitrary factories/processes.

## 4. Personas

- **Process engineer / operator:** wants to see what is abnormal and why.
- **ML engineer / reviewer:** wants to inspect methodology, evaluation rigor, and code.
- **Hiring manager / interviewer:** wants to run the project, read the docs, and judge
  engineering quality quickly.

## 5. User stories

- As an operator, I can view a dashboard summarizing data, anomalies, and latest analysis.
- As an operator, I can explore a dataset's sensors, statistics, and time series.
- As an operator, I can run anomaly detection and tune the threshold, seeing how
  false-positive/false-negative rates change.
- As an operator, I can diagnose a detected fault and see predicted category, confidence,
  and contributing sensors.
- As a reviewer, I can compare models on task-appropriate metrics and latency/size.
- As a reviewer, I can revisit previous experiment runs.
- As a reviewer, I can trust that all displayed numbers come from the backend.

## 6. Data source

**Decision:** Use a **built-in, seeded process simulator** as the primary data source, so
the project runs with zero manual setup and no external downloads. An optional adapter to
auto-download the Tennessee Eastman Process (TEP) benchmark is a non-blocking stretch goal.

See [docs/dataset.md](docs/dataset.md) and [ADR-0001](docs/adr/0001-data-source.md).

### 6.1 Simulator requirements

- Model a simplified five-section process: Feed → Reactor → Condenser → Separator → Product.
- ~28 sensors: flows, temperatures, pressures, levels, valve positions, compositions,
  power, vibration.
- Latent state-space dynamics with nonlinear sensor mappings, correlated noise, and lag so
  faults propagate across variables.
- 3 operating modes (low / nominal / high throughput) with distinct setpoints.
- 12 fault types across families: step, drift, leak, blockage, valve stiction, stuck
  sensor, sensor bias, spike, rising noise, fouling, overheating.
- Fault injection after a warm-up period, at randomized times, over a labelled subset of
  runs, with severity levels.
- Deterministic given a seed. Configurable number of runs per scenario.
- Output schema: `run_id, sample, fault_id, fault_type, fault_family, operating_mode,
  split, <sensor columns>` plus ground-truth cause sensors.
- Ground-truth cause sensors recorded per run to enable quantitative RCA evaluation.

### 6.2 Data quality

- No missing values in the generated MVP data (generator guarantees complete series).
- Document sensor units, ranges, and physical meaning.
- Preserve chronological ordering; split strictly by `run_id`.

## 7. Core ML requirements

### 7.1 Preprocessing

- Validate expected schema and sensor columns.
- Detect missing/invalid values and constant/unusable features.
- Fit `StandardScaler` (and any transforms) on **training data only**.
- Build sliding windows for time-series analysis.
- Run-aware train/validation/test split; no overlapping windows across splits.
- Persist preprocessing configuration (JSON) for reproducibility.

### 7.2 PCA statistical monitoring

- Fit PCA on normal training data.
- Compute Hotelling's T² and SPE/Q statistics.
- Calibrate thresholds on normal validation data (target ~1% false-alarm rate).
- Produce monitoring charts and PCA projection.
- Evaluate detection (per-fault detection rate, false-alarm rate) at point and window level.

### 7.3 Isolation Forest

- Train on normal data only; produce anomaly scores.
- Configurable threshold; batch prediction.
- Compare against PCA monitoring; report FPR/FNR.

### 7.4 Supervised fault classification

- Random Forest and XGBoost.
- Multi-class over fault categories (plus normal; abstain to `unknown` when max
  probability < threshold).
- Handle class imbalance.
- Return class probabilities where supported.
- Confusion matrix, per-class and macro metrics, most-confused pairs.
- No leakage: train/eval split by `run_id`.

### 7.5 Root-cause investigation

- Sensor deviation vs normal baseline.
- Feature-contribution ranking (model-agnostic) and SHAP (`TreeExplainer`) for tree models.
- Correlated-sensor change analysis.
- **Ground-truth RCA evaluation:** top-k hit rate and mean reciprocal rank against the
  simulator's known cause sensors.
- Framing: results are *diagnostic leads*, not proven physical causation.

## 8. Application features

1. **Overview dashboard** — records processed, anomalies, normal vs abnormal, dataset info,
   active model, latest results, anomaly distribution over time.
2. **Dataset explorer** — upload CSV, inspect columns, counts, missing values, stats,
   select sensors, plot time series, filter by mode/fault.
3. **Anomaly detection lab** — select model, run detection, tune threshold, view scores,
   compare PCA vs Isolation Forest, inspect abnormal records, threshold sweep FPR/FNR.
4. **Fault diagnosis** — predicted category, confidence/probabilities, top contributing
   sensors, deviation vs normal, affected measurements, explanation; abstain when
   uncertain.
5. **Process monitor** — simplified five-section flow diagram with sensor status and fault
   details.
6. **Model comparison** — PCA, Isolation Forest, Random Forest, XGBoost with
   task-appropriate metrics, confusion matrices, ROC-AUC/PR-AUC where appropriate,
   latency, and model size.
7. **Experiment history** — persisted runs with dataset/model/version, preprocessing
   config, threshold, summary, execution time, metrics; revisit and compare.

All visualizations use real backend results. No hardcoded or fake outputs.

## 9. API requirements (FastAPI)

- `POST /api/datasets/upload`, `GET /api/datasets`, `GET /api/datasets/{id}`,
  `GET /api/datasets/{id}/summary`, `GET /api/datasets/{id}/sensors`
- `POST /api/detection/run`, `GET /api/detection/{run_id}`,
  `GET /api/detection/{run_id}/scores`, `GET /api/detection/{run_id}/observations`
- `POST /api/diagnosis/run`, `GET /api/diagnosis/{run_id}`,
  `GET /api/diagnosis/{run_id}/explanation`
- `GET /api/models`, `GET /api/models/{model_id}`, `GET /api/models/{model_id}/metrics`
- `POST /api/experiments`, `GET /api/experiments`, `GET /api/experiments/{id}`
- Request validation, correct HTTP status codes, useful error messages.

## 10. Database requirements (SQLite)

Store metadata only: datasets, models, experiments, analysis runs, prediction summaries,
evaluation metrics, benchmark results. Large datasets and model artifacts live on the
filesystem, not as DB blobs. SQLAlchemy 2.0 ORM. Auto-seed on first run.

## 11. Evaluation & testing

### 11.1 Anomaly detection

Precision, recall, F1, ROC-AUC, PR-AUC, false-positive rate; per-fault detection rate.

### 11.2 Fault classification

Accuracy, macro precision/recall/F1, per-class F1, confusion matrix, confusion pairs.

### 11.3 Engineering / performance

Preprocessing time, training time, **inference latency (p50/p95/p99, single + batch)**,
throughput, model artifact size, peak memory. Reported in `docs/benchmarks.md` and the UI.

### 11.4 Validation rules

- Chronological / run-aware splits; no overlapping-window leakage.
- Fit transforms on train only.
- Document class imbalance.
- Evaluate across operating modes.

## 12. Non-functional requirements

- **Reproducibility:** seeded generation/training; pinned dependencies; one-command setup.
- **Performance targets:** single-row inference p95 < 100 ms; batch inference throughput
  documented; app startup < 10 s after artifacts exist.
- **Reliability:** idempotent bootstrap; graceful handling of missing artifacts.
- **Usability:** clear validation messages; empty/error states; responsive layout.
- **Maintainability:** typed code, docstrings, tests, CI, ADRs.
- **Security:** validate uploads (type/size/columns), no secrets in repo, `.env.example`.

## 13. Technical constraints

- No Docker, no paid APIs/datasets/services, no external LLM dependency, no pretrained model
  dependency for the core MVP.
- No hardcoded predictions or fake metrics.
- No unnecessary microservices. SQLite unless justified otherwise.
- Runs locally on Windows; backend and frontend as separate dev processes.

## 14. Risks & mitigations

| Risk | Mitigation |
|---|---|
| Simulated data seen as "too easy" | Non-trivial dynamics, overlapping fault signatures, optional TEP adapter, honest docs |
| Time-series leakage | Run-level splits + tests asserting no overlap |
| Scope creep in UI | Build ML core first; Layer A pages before Layer B |
| SHAP slowness | TreeExplainer + row sampling; benchmarked |
| Overstated explanations | Explicit "diagnostic lead" framing; ground-truth RCA metrics |

## 15. Limitations (must appear in README and UI)

1. Data is simulated; not every real environment.
2. Models may not generalize to another plant.
3. Unseen fault types may be misclassified.
4. Anomaly detection produces false alarms.
5. Sensor drift affects predictions.
6. SHAP/feature importance do not prove physical causation.
7. Confidence is not a guarantee.
8. Research/demonstration platform, not a certified safety system.

## 16. Milestones

M0 Foundation → M1 Simulator/Data → M2 Preprocessing → M3 PCA → M4 Isolation Forest →
M5 Classification → M6 Explainability/RCA → M7 API/DB → M8 Frontend → M9 Hardening.
Tracked as GitHub milestones/issues.

## 17. Definition of done

- User can upload a supported dataset; system validates and processes it.
- PCA, Isolation Forest, Random Forest, XGBoost all work and are evaluated reproducibly.
- Anomalies and sensor contributions can be investigated with ground-truth RCA metrics.
- Frontend shows real backend predictions across all pages.
- Experiments persist and can be revisited/compared.
- Benchmarks reported; automated tests pass; CI green.
- Complete setup instructions; runs locally without Docker or paid services.

## 18. Future work

- Optional TEP benchmark adapter and cross-dataset validation.
- Sequence models (LSTM/autoencoder) as additional baselines.
- Streaming inference and drift detection.
- Authentication and multi-user experiment sharing.
