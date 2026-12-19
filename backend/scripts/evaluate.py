"""Print the stored evaluation metrics as readable tables.

Usage::

    python -m scripts.evaluate
"""

from __future__ import annotations

from typing import Any

from app.ml.registry import METRICS_JSON, load_json
from app.simulator.spec import fault_name


def _pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{100.0 * value:.2f}%"


def _detection_row(name: str, level: str, metrics: dict[str, Any]) -> str:
    return (
        f"{name:18s} {level:12s} {metrics['precision']:.3f}  {metrics['recall']:.3f}  "
        f"{metrics['f1']:.3f}  {_pct(metrics['false_positive_rate']):>7s}  "
        f"{metrics.get('roc_auc', 0.0):.3f}  {metrics.get('pr_auc', 0.0):.3f}"
    )


def main() -> None:
    metrics = load_json(METRICS_JSON)
    print("ProcessGuard evaluation report")
    print("=" * 92)

    print("\nAnomaly detection (test split)")
    print("-" * 92)
    print(
        f"{'model':18s} {'level':12s} {'prec':>5s}  {'rec':>5s}  {'f1':>5s}  "
        f"{'fpr':>7s}  {'roc':>5s}  {'pr':>5s}"
    )
    for model_id in ("pca", "isolation_forest"):
        for level in ("point", "window"):
            block = metrics[model_id][level]
            print(_detection_row(model_id, level, block["metrics"]))
            rates = block.get("per_fault_detection_rate", {})
            if rates:
                formatted = ", ".join(f"{name}={_pct(rate)}" for name, rate in rates.items())
                print(f"    per-fault detection: {formatted}")

    print("\nWindow threshold calibration")
    print("-" * 92)
    for model_id in ("pca", "isolation_forest"):
        print(f"{model_id:18s} {metrics[model_id]['window']['threshold']:.6f}")

    print("\nFault classification (test split)")
    print("-" * 92)
    print(
        f"{'model':18s} {'acc':>6s}  {'macro-P':>7s}  {'macro-R':>7s}  {'macro-F1':>8s}  "
        f"{'unknown':>7s}  {'ROC-AUC':>7s}  {'PR-AUC':>7s}"
    )
    for model_id in ("random_forest", "xgboost"):
        block = metrics[model_id]
        ranking = block.get("ranking", {})
        print(
            f"{model_id:18s} {_pct(block['accuracy']):>6s}  {_pct(block['macro_precision']):>7s}  "
            f"{_pct(block['macro_recall']):>7s}  {_pct(block['macro_f1']):>8s}  "
            f"{_pct(block['unknown_rate']):>7s}  {_pct(ranking.get('roc_auc_macro_ovr')):>7s}  "
            f"{_pct(ranking.get('pr_auc_macro_ovr')):>7s}"
        )
        pairs = block.get("confused_pairs", [])[:5]
        if pairs:
            print("    most confused pairs:")
            for pair in pairs:
                print(
                    f"      {fault_name(pair['true'])} -> {fault_name(pair['predicted'])}: "
                    f"{pair['count']}"
                )

    print("\nPer-class F1 (test split)")
    print("-" * 92)
    header = f"{'fault':4s} {'name':32s} {'random_forest':>14s} {'xgboost':>10s}"
    print(header)
    rf_classes = metrics["random_forest"]["per_class"]
    xgb_classes = metrics["xgboost"]["per_class"]
    for label in sorted(rf_classes, key=int):
        entry = rf_classes[label]
        xgb_entry = xgb_classes.get(label, {})
        print(
            f"{label:<4s} {fault_name(int(label)):32s} {entry['f1']:>14.3f} "
            f"{xgb_entry.get('f1', 0.0):>10.3f}"
        )

    print("\nRoot-cause attribution (ground-truth cause sensors)")
    print("-" * 92)
    rca = metrics["rca"]
    print(f"{'method':26s} {'cases':>6s} {'top-1':>8s} {'top-3':>8s} {'top-5':>8s} {'MRR':>8s}")
    for method, block in rca.items():
        if method == "cases":
            continue
        rates = block["top_k_hit_rate"]
        print(
            f"{method:26s} {block['cases']:>6d} {_pct(rates.get('1')):>8s} "
            f"{_pct(rates.get('3')):>8s} {_pct(rates.get('5')):>8s} {block['mrr']:>8.3f}"
        )

    print("\nTimings")
    print("-" * 92)
    for key, value in metrics.get("timings", {}).items():
        print(f"{key:32s} {value:8.2f} s")


if __name__ == "__main__":
    main()
