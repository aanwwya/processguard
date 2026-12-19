# Evaluation Methodology

Evaluation is a first-class part of ProcessGuard. A model "working" means returning
predictions; it does **not** mean it is good. This document defines how we measure.

## Splitting rules (leakage control)

- Split **by `run_id`**, never by row or window.
- Windows are built **within a run** only; a window never spans two runs.
- Fit scalers and any transforms on **training data only**; apply to validation/test.
- Fault onset is after a warm-up period, so leading samples of faulty runs are normal.
  Detection metrics only count samples after onset for faulty runs.
- Report results per operating mode as well as overall.

These rules are enforced by tests (no-overlap split, scaler-fit provenance).

## Anomaly detection

Two tasks are measured separately and never conflated:

- **Detection rate (recall)** on faulty runs, per fault and overall.
- **False-alarm rate** on normal runs.

Reported at two granularities:

- **Point-level:** each sample classified normal/abnormal.
- **Window-level:** a 30-sample window (stride 10) is "detected" if any sample inside it is
  flagged; this reduces single-point noise and matches how operators react.

Metrics: precision, recall, F1, ROC-AUC, PR-AUC, false-positive rate.

PCA monitoring uses T² and SPE statistics with thresholds calibrated on normal validation
data (empirical ~99th percentile → ~1% false-alarm target). A sample is abnormal if either
statistic exceeds its threshold (configurable).

## Fault classification

Metrics: accuracy, macro precision/recall/F1, per-class F1, confusion matrix, and the most
confused class pairs. Class imbalance is documented and addressed with class weights.

Uncertainty: if the maximum predicted probability is below a threshold, the prediction is
reported as `unknown` rather than forcing a category.

## Root-cause attribution

Because the simulator records ground-truth cause sensors, we evaluate attribution directly:

- **Top-k hit rate:** fraction of cases where a true cause sensor appears in the top-k
  ranked contributions (k = 1, 3, 5).
- **Mean reciprocal rank (MRR):** average of 1/rank of the first true cause sensor.

Attribution methods compared: deviation-from-baseline ranking, model-agnostic importance,
and SHAP (TreeExplainer). Results are reported as *diagnostic leads*; correlation and
importance do not prove physical causation.

## Engineering / performance

- Preprocessing time, training time per model.
- **Inference latency:** p50/p95/p99 for single-row and batch prediction.
- Throughput (rows/second) for batch prediction.
- Model artifact size on disk.
- Peak memory during training and inference.

Produced by `scripts/benchmark.py`; results go to `docs/benchmarks.md` and the database, and
are surfaced in the Model Laboratory UI.
