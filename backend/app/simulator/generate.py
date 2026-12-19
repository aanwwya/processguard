"""Generate the ProcessGuard simulated dataset.

Run with::

    python -m app.simulator.generate --seed 42 --runs 30 --out data/processed
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .engine import simulate_run
from .spec import (
    FAULTS,
    NORMAL_FAULT_ID,
    NORMAL_FAULT_NAME,
    OPERATING_MODES,
    SENSOR_NAMES,
    SENSORS,
    fault_family,
    fault_name,
)

DATASET_FILENAME = "processguard.parquet"
METADATA_FILENAME = "simulator_metadata.json"
TRAIN_FRACTION = 0.6
VAL_FRACTION = 0.2


def _split_map(rng: np.random.Generator, runs: int) -> dict[int, str]:
    """Assign each run index (0..runs-1) to train/validation/test by run."""
    indices = np.arange(runs)
    rng.shuffle(indices)
    n_train = round(runs * TRAIN_FRACTION)
    n_val = round(runs * VAL_FRACTION)
    mapping: dict[int, str] = {}
    for position, run_index in enumerate(indices):
        if position < n_train:
            mapping[int(run_index)] = "train"
        elif position < n_train + n_val:
            mapping[int(run_index)] = "val"
        else:
            mapping[int(run_index)] = "test"
    return mapping


def generate_dataset(
    *,
    seed: int = 42,
    runs_per_scenario: int = 30,
    samples_per_run: int = 600,
    onset: int = 120,
) -> pd.DataFrame:
    """Simulate all scenarios and return a tidy dataframe."""
    if runs_per_scenario < 5:
        raise ValueError("runs_per_scenario must be at least 5")
    if onset <= 0 or onset >= samples_per_run:
        raise ValueError("fault onset must be inside the run")

    scenario_ids = [NORMAL_FAULT_ID] + [fault.id for fault in FAULTS]
    fault_lookup = {fault.id: fault for fault in FAULTS}
    frames: list[pd.DataFrame] = []
    next_run_id = 0

    for scenario_index, fault_id in enumerate(scenario_ids):
        fault = fault_lookup.get(fault_id)
        scenario_rng = np.random.default_rng(seed * 1000 + scenario_index)
        splits = _split_map(scenario_rng, runs_per_scenario)

        for run_index in range(runs_per_scenario):
            mode = OPERATING_MODES[run_index % len(OPERATING_MODES)]
            run_seed = seed * 1_000_000 + scenario_index * 10_000 + run_index
            run_rng = np.random.default_rng(run_seed)
            readings = simulate_run(fault, mode, samples_per_run, onset, run_rng)

            seconds_after_onset = np.arange(samples_per_run) - onset
            frame = pd.DataFrame(readings, columns=SENSOR_NAMES)
            frame.insert(0, "sample", np.arange(samples_per_run))
            frame.insert(0, "run_id", next_run_id)
            frame["fault_id"] = fault_id
            frame["fault_type"] = fault_name(fault_id)
            frame["fault_family"] = fault_family(fault_id)
            frame["operating_mode"] = mode
            frame["split"] = splits[run_index]
            frame["time_offset"] = seconds_after_onset
            causes = ";".join(fault.cause_sensors) if fault else ""
            frame["cause_sensors"] = causes
            frames.append(frame)
            next_run_id += 1

    column_order = [
        "run_id",
        "sample",
        "fault_id",
        "fault_type",
        "fault_family",
        "operating_mode",
        "split",
        "time_offset",
        "cause_sensors",
        *SENSOR_NAMES,
    ]
    return pd.concat(frames, ignore_index=True)[column_order]


def write_dataset(dataset: pd.DataFrame, output_dir: Path) -> tuple[Path, Path]:
    """Write the dataset parquet and simulator metadata into ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = output_dir / DATASET_FILENAME
    metadata_path = output_dir / METADATA_FILENAME
    dataset.to_parquet(dataset_path, index=False)

    metadata = {
        "sensors": [{"name": s.name, "unit": s.unit} for s in SENSORS],
        "faults": [
            {
                "id": NORMAL_FAULT_ID,
                "name": NORMAL_FAULT_NAME,
                "family": NORMAL_FAULT_NAME,
                "description": "Normal operation",
                "cause_sensors": [],
            }
        ]
        + [
            {
                "id": f.id,
                "name": f.name,
                "family": f.family,
                "description": f.description,
                "cause_sensors": list(f.cause_sensors),
            }
            for f in FAULTS
        ],
        "operating_modes": list(OPERATING_MODES),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return dataset_path, metadata_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the ProcessGuard dataset.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=30, help="Runs per scenario")
    parser.add_argument("--samples", type=int, default=600, help="Samples per run")
    parser.add_argument("--onset", type=int, default=120, help="Fault onset sample")
    parser.add_argument("--out", type=Path, default=Path("data/processed"))
    args = parser.parse_args()

    dataset = generate_dataset(
        seed=args.seed,
        runs_per_scenario=args.runs,
        samples_per_run=args.samples,
        onset=args.onset,
    )
    dataset_path, metadata_path = write_dataset(dataset, args.out)
    print(f"Wrote {len(dataset):,} rows to {dataset_path}")
    print(f"Wrote metadata to {metadata_path}")


if __name__ == "__main__":
    main()
