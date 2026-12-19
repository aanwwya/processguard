# Benchmarks

This document is generated/updated by `scripts/benchmark.py`. Until models exist it is a
placeholder.

## How to run

```
python -m scripts.benchmark --all
```

## What is measured

- Preprocessing time
- Training time (per model)
- Inference latency: p50 / p95 / p99 (single-row and batch)
- Throughput (rows/second)
- Model artifact size (bytes / MB)
- Peak memory (training and inference)

## Environment

Record the machine and versions alongside results so numbers are interpretable:

- OS:
- CPU:
- RAM:
- Python:
- scikit-learn / xgboost / shap versions:

## Results

_To be filled in M9._
