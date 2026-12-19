"""Exploratory data analysis report for the generated dataset.

Usage::

    python -m scripts.eda
"""

from __future__ import annotations

import pandas as pd

from app.services.data_loader import dataset_summary, load_dataset, sensor_columns


def main() -> None:
    df = load_dataset()
    summary = dataset_summary(df)
    sensors = sensor_columns(df)

    print("ProcessGuard dataset overview")
    print("=" * 60)
    print(f"Rows: {summary['rows']:,}   Runs: {summary['runs']}   Sensors: {summary['sensors']}")
    print(
        f"Missing values: {summary['missing_values']}   "
        f"Constant features: {summary['constant_features']}"
    )
    print(f"Fault types (excluding normal): {summary['faults']}")
    print(f"Split runs: {summary['split_runs']}")
    print()

    print("Operating modes")
    print("-" * 60)
    print(df["operating_mode"].value_counts().to_string())
    print()

    print("Fault distribution (rows)")
    print("-" * 60)
    fault_rows = df["fault_type"].value_counts().rename_axis("fault_type").to_frame("rows")
    print(fault_rows.to_string())
    print()

    print("Runs per fault scenario and split")
    print("-" * 60)
    per_scenario = (
        df.groupby(["fault_type", "split"])["run_id"].nunique().unstack(fill_value=0)
    )
    print(per_scenario.to_string())
    print()

    print("Sensor statistics (scaled range check)")
    print("-" * 60)
    stats = pd.DataFrame(
        {
            "mean": df[sensors].mean(),
            "std": df[sensors].std(),
            "min": df[sensors].min(),
            "max": df[sensors].max(),
            "cv": df[sensors].std() / df[sensors].mean().abs().replace(0, float("nan")),
        }
    ).round(3)
    print(stats.to_string())


if __name__ == "__main__":
    main()
