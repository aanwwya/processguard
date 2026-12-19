"""Simulation engine for the ProcessGuard process.

The engine advances a normalized latent state with a stable, coupled AR(1)
process, then projects the state to sensor readings with correlated noise. Faults
perturb either the latent setpoints (step/drift) or the observations (freeze,
bias, spike, oscillation, rising noise).
"""

from __future__ import annotations

import math

import numpy as np

from .spec import (
    LATENT_INDEX,
    MODE_DELTA,
    N_LATENT,
    SENSOR_INDEX,
    SENSORS,
    THROUGHPUT_LATENTS,
    FaultSpec,
)

PHI = 0.9
PROCESS_NOISE = 0.01
COMMON_NOISE_WEIGHT = 0.5
INDEPENDENT_NOISE_WEIGHT = math.sqrt(1.0 - COMMON_NOISE_WEIGHT**2)
INITIAL_JITTER = 0.02

N_SENSORS = len(SENSORS)
REACTOR_TEMP_INDEX = LATENT_INDEX["reactor_temp"]

# Precompute the sensor projection so each timestep is a couple of matrix ops.
_BASE = np.array([s.base for s in SENSORS], dtype=np.float64)
_AMP = np.array([s.amp for s in SENSORS], dtype=np.float64)
_NOISE = np.array([s.noise_std for s in SENSORS], dtype=np.float64)
_DERIVATIVE = np.array([1.0 if s.uses_derivative else 0.0 for s in SENSORS], dtype=np.float64)
_WEIGHTS = np.zeros((N_SENSORS, N_LATENT), dtype=np.float64)
for _i, _sensor in enumerate(SENSORS):
    for _name, _weight in _sensor.weights.items():
        _WEIGHTS[_i, LATENT_INDEX[_name]] = _weight


def mode_mean(mode: str) -> np.ndarray:
    """Return the latent setpoint vector for an operating mode."""
    mu = np.full(N_LATENT, 0.5)
    delta = MODE_DELTA[mode]
    for name in THROUGHPUT_LATENTS:
        mu[LATENT_INDEX[name]] += delta
    return mu


def coupling_matrix() -> np.ndarray:
    """Return the (sparse) linear coupling between latent drivers."""
    coupling = np.zeros((N_LATENT, N_LATENT))

    def link(source: str, target: str, weight: float) -> None:
        coupling[LATENT_INDEX[target], LATENT_INDEX[source]] += weight

    link("feed_a", "reactor_temp", 0.05)
    link("feed_c", "reactor_temp", 0.05)
    link("cw_reactor", "reactor_temp", -0.05)
    link("reactor_temp", "condenser_temp", 0.05)
    link("condenser_temp", "separator_temp", 0.05)
    link("separator_level", "product_flow", 0.05)
    link("reactor_temp", "reactor_pressure", 0.03)
    link("separator_temp", "separator_pressure", 0.03)
    link("recycle_flow", "compressor", 0.05)
    return coupling


_COUPLING = coupling_matrix()


def simulate_run(
    fault: FaultSpec | None,
    mode: str,
    n_samples: int,
    onset: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate one run and return a ``(n_samples, n_sensors)`` array."""
    mu = mode_mean(mode)
    z = mu + rng.normal(0.0, INITIAL_JITTER, N_LATENT)
    readings = np.zeros((n_samples, N_SENSORS), dtype=np.float64)

    previous_reactor_temp = float(z[REACTOR_TEMP_INDEX])
    frozen_index = SENSOR_INDEX[fault.sensor_freeze] if fault and fault.sensor_freeze else -1
    frozen_value: float | None = None
    has_fault = fault is not None

    for t in range(n_samples):
        offset = np.zeros(N_LATENT)
        if has_fault and t >= onset:
            for name, delta in fault.latent_step.items():  # type: ignore[union-attr]
                offset[LATENT_INDEX[name]] += delta
            for name, rate in fault.latent_drift.items():  # type: ignore[union-attr]
                offset[LATENT_INDEX[name]] += rate * (t - onset)

        target = mu + offset
        z = (
            target
            + PHI * (z - target)
            + _COUPLING @ (z - target)
            + rng.normal(0.0, PROCESS_NOISE, N_LATENT)
        )
        np.clip(z, 0.0, 1.0, out=z)

        delta_temp = float(z[REACTOR_TEMP_INDEX]) - previous_reactor_temp
        previous_reactor_temp = float(z[REACTOR_TEMP_INDEX])

        common = rng.normal(0.0, 1.0)
        independent = rng.normal(0.0, 1.0, N_SENSORS)
        row = _BASE + _AMP * (_WEIGHTS @ z)
        row += _AMP * 0.5 * _DERIVATIVE * delta_temp
        row += _NOISE * (
            COMMON_NOISE_WEIGHT * common + INDEPENDENT_NOISE_WEIGHT * independent
        )

        if has_fault and t >= onset:
            if frozen_index >= 0:
                if frozen_value is None:
                    frozen_value = float(row[frozen_index])
                row[frozen_index] = frozen_value
            _apply_observation_faults(fault, row, t, onset, n_samples, rng)  # type: ignore[arg-type]

        readings[t] = row

    return readings


def _apply_observation_faults(
    fault: FaultSpec,
    row: np.ndarray,
    t: int,
    onset: int,
    n_samples: int,
    rng: np.random.Generator,
) -> None:
    """Apply observation-level fault effects (except freeze) in place."""
    for name, delta in fault.sensor_bias.items():
        row[SENSOR_INDEX[name]] += delta

    if fault.sensor_spike is not None:
        name, probability, magnitude = fault.sensor_spike
        if rng.random() < probability:
            row[SENSOR_INDEX[name]] += rng.normal(0.0, magnitude)

    if fault.sensor_oscillation is not None:
        name, amplitude, period = fault.sensor_oscillation
        row[SENSOR_INDEX[name]] += amplitude * math.sin(2.0 * math.pi * (t - onset) / period)

    for name, multiplier in fault.sensor_noise_ramp.items():
        index = SENSOR_INDEX[name]
        ramp = (t - onset) / max(1, n_samples - onset)
        row[index] += SENSORS[index].noise_std * multiplier * ramp * rng.normal(0.0, 1.0)
