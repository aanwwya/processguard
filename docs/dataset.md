# Dataset — ProcessGuard Process Simulator

ProcessGuard generates its own industrial process data with a deterministic, seeded
simulator. This keeps the project self-contained (no downloads, no manual steps) while
still exercising every ML component: multivariate time series, correlated sensors,
multiple operating modes, and labelled faults.

## Why synthetic data

- **Reproducible:** same seed → same data.
- **Zero setup:** nothing to download; the repo stays small.
- **Ground truth:** we know exactly which sensors a fault originates from, so we can
  *measure* root-cause attribution quality — something real benchmarks rarely provide.

The data is simulated (like the Tennessee Eastman benchmark itself) and is not a substitute
for plant data. This limitation is stated in the README and UI.

## Process model

Five sections in series, echoing a real chemical process:

```
Feed ─▶ Reactor ─▶ Condenser ─▶ Separator ─▶ Product
```

Each section has a latent state (flow, temperature, pressure, level, etc.). Sensors are
nonlinear, lagged functions of the latent state plus correlated noise. Faults perturb the
latent dynamics, so their effects propagate to downstream sensors.

## Sensors (~28)

Grouped by section: feed flows and composition; reactor temperature/pressure/level and
cooling flow; condenser temperature and cooling flow; separator temperature/pressure/level
and underflow; product flow and composition; compressor power; plus valve positions and
vibration. Exact names, units, and ranges are defined in the simulator module and surfaced
through the API.

## Operating modes

Three modes with distinct setpoints: **low**, **nominal**, **high** throughput. Models must
generalize across modes; evaluation reports results per mode.

## Faults (12)

| Family | Example |
|---|---|
| Step | Feed composition step change |
| Drift | Slow heat-transfer fouling |
| Leak | Pressure leak in separator |
| Blockage | Flow restriction |
| Valve stiction | Sticking control valve |
| Stuck sensor | Sensor frozen at last value |
| Sensor bias | Constant offset |
| Spike | Transient spikes |
| Rising noise | Increasing measurement variance |
| Overheating | Reactor temperature runaway |

Each fault has severity levels and a randomized onset time after a warm-up period. Only a
labelled subset of runs is faulty; the rest are normal.

## Output schema

Tidy parquet with one row per (run, sample):

| Column | Meaning |
|---|---|
| `run_id` | Unique simulation run identifier |
| `sample` | Time index within the run |
| `fault_id` | Integer fault id (0 = normal) |
| `fault_type` | Human-readable fault name |
| `fault_family` | Fault family |
| `operating_mode` | low / nominal / high |
| `split` | train / val / test (assigned by run) |
| `cause_sensors` | Ground-truth originating sensors (list) |
| `<sensor_*>` | One column per sensor |

## Splits

Assigned **by run**, never by row, to prevent overlapping-window leakage:
train/validation/test ≈ 60/20/20 per scenario.

## Reproducing

```
python -m app.simulator.generate --seed 42 --runs-per-scenario 50 --out data/processed
```

Exact CLI flags are finalized with the generator implementation (M1).
