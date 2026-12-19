"""Static specification for the ProcessGuard process simulator.

This module defines the latent drivers, sensors, operating modes, and the fault
catalog. It contains no simulation logic; see :mod:`app.simulator.engine`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# --------------------------------------------------------------------------- #
# Latent drivers
# --------------------------------------------------------------------------- #
# The plant is modelled as a set of normalized latent drivers (roughly 0..1).
# Sensors are linear/nonlinear projections of these drivers plus correlated
# noise. Faults perturb either the drivers or the sensor observations.

LATENT_NAMES: list[str] = [
    "feed_a",
    "feed_c",
    "feed_d",
    "feed_e",
    "reactor_temp",
    "reactor_pressure",
    "reactor_level",
    "condenser_temp",
    "separator_temp",
    "separator_pressure",
    "separator_level",
    "product_flow",
    "recycle_flow",
    "cw_reactor",
    "cw_condenser",
    "compressor",
    "comp_a",
    "comp_b",
    "comp_c",
    "comp_d",
    "comp_e",
    "comp_f",
    "comp_g",
    "comp_h",
]
LATENT_INDEX: dict[str, int] = {name: i for i, name in enumerate(LATENT_NAMES)}
N_LATENT: int = len(LATENT_NAMES)

# Drivers whose setpoint scales with the operating mode (throughput).
THROUGHPUT_LATENTS: tuple[str, ...] = (
    "feed_a",
    "feed_c",
    "feed_d",
    "feed_e",
    "product_flow",
    "recycle_flow",
    "cw_reactor",
    "cw_condenser",
    "compressor",
)

# --------------------------------------------------------------------------- #
# Operating modes
# --------------------------------------------------------------------------- #
OPERATING_MODES: tuple[str, ...] = ("low", "nominal", "high")
MODE_DELTA: dict[str, float] = {"low": -0.10, "nominal": 0.0, "high": 0.10}


# --------------------------------------------------------------------------- #
# Sensors
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SensorSpec:
    """A single measured variable.

    ``value = base + amp * (w . z) + noise`` where ``w . z`` is a weighted sum of
    normalized latent drivers. ``uses_derivative`` adds a term proportional to the
    change in reactor temperature (used for a vibration-like signal).
    """

    name: str
    unit: str
    weights: dict[str, float]
    base: float
    amp: float
    noise_std: float
    uses_derivative: bool = False


SENSORS: list[SensorSpec] = [
    SensorSpec("feed_a_flow", "kscmh", {"feed_a": 1.0}, 0.25, 0.50, 0.010),
    SensorSpec("feed_c_flow", "kscmh", {"feed_c": 1.0}, 0.25, 0.50, 0.010),
    SensorSpec("feed_d_flow", "kg/h", {"feed_d": 1.0}, 0.50, 1.00, 0.020),
    SensorSpec("feed_e_flow", "kg/h", {"feed_e": 1.0}, 0.50, 1.00, 0.020),
    SensorSpec(
        "reactor_feed_rate", "kscmh", {"feed_a": 0.5, "feed_c": 0.5}, 0.50, 1.00, 0.020
    ),
    SensorSpec("recycle_flow", "kscmh", {"recycle_flow": 1.0}, 25.0, 10.0, 0.20),
    SensorSpec("reactor_pressure", "kPa", {"reactor_pressure": 1.0}, 2700.0, 200.0, 4.0),
    SensorSpec("reactor_level", "%", {"reactor_level": 1.0}, 65.0, 10.0, 0.20),
    SensorSpec(
        "reactor_temp",
        "degC",
        {"reactor_temp": 0.8, "cw_reactor": -0.2},
        120.0,
        10.0,
        0.20,
    ),
    SensorSpec("reactor_cw_flow", "m3/h", {"cw_reactor": 1.0}, 40.0, 10.0, 0.20),
    SensorSpec(
        "condenser_temp",
        "degC",
        {"condenser_temp": 0.8, "cw_condenser": -0.2},
        95.0,
        8.0,
        0.16,
    ),
    SensorSpec("condenser_cw_flow", "m3/h", {"cw_condenser": 1.0}, 40.0, 10.0, 0.20),
    SensorSpec("separator_temp", "degC", {"separator_temp": 1.0}, 90.0, 8.0, 0.16),
    SensorSpec("separator_pressure", "kPa", {"separator_pressure": 1.0}, 2700.0, 150.0, 3.0),
    SensorSpec("separator_level", "%", {"separator_level": 1.0}, 50.0, 10.0, 0.20),
    SensorSpec(
        "separator_underflow",
        "m3/h",
        {"separator_level": 0.5, "product_flow": 0.5},
        10.0,
        3.0,
        0.06,
    ),
    SensorSpec("stripper_level", "%", {"separator_level": 1.0}, 50.0, 10.0, 0.20),
    SensorSpec("stripper_temp", "degC", {"separator_temp": 1.0}, 100.0, 8.0, 0.16),
    SensorSpec("product_flow", "m3/h", {"product_flow": 1.0}, 10.0, 3.0, 0.06),
    SensorSpec("compressor_power", "kW", {"compressor": 1.0}, 200.0, 40.0, 0.80),
    SensorSpec("purge_rate", "kscmh", {"comp_a": 1.0}, 1.0, 0.30, 0.010),
    SensorSpec("comp_a", "mol%", {"comp_a": 1.0}, 32.0, 5.0, 0.10),
    SensorSpec("comp_c", "mol%", {"comp_c": 1.0}, 30.0, 5.0, 0.10),
    SensorSpec("comp_d", "mol%", {"comp_d": 1.0}, 5.0, 2.0, 0.05),
    SensorSpec("comp_e", "mol%", {"comp_e": 1.0}, 3.0, 1.5, 0.04),
    SensorSpec("valve_reactor_cw", "%", {"cw_reactor": 1.0}, 40.0, 15.0, 0.30),
    SensorSpec("valve_cond_cw", "%", {"cw_condenser": 1.0}, 40.0, 15.0, 0.30),
    SensorSpec(
        "vibration",
        "mm/s",
        {"reactor_temp": 1.0},
        1.0,
        0.50,
        0.020,
        uses_derivative=True,
    ),
]
SENSOR_NAMES: list[str] = [s.name for s in SENSORS]
SENSOR_INDEX: dict[str, int] = {s.name: i for i, s in enumerate(SENSORS)}


# --------------------------------------------------------------------------- #
# Faults
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class FaultSpec:
    """A labelled fault scenario and how it perturbs the process."""

    id: int
    name: str
    family: str
    description: str
    cause_sensors: tuple[str, ...]
    latent_step: dict[str, float] = field(default_factory=dict)
    latent_drift: dict[str, float] = field(default_factory=dict)
    sensor_freeze: str | None = None
    sensor_bias: dict[str, float] = field(default_factory=dict)
    sensor_spike: tuple[str, float, float] | None = None
    sensor_noise_ramp: dict[str, float] = field(default_factory=dict)
    sensor_oscillation: tuple[str, float, float] | None = None


NORMAL_FAULT_ID = 0
NORMAL_FAULT_NAME = "normal"

FAULTS: list[FaultSpec] = [
    FaultSpec(
        id=1,
        name="feed_composition_step",
        family="step",
        description="A/C feed composition shifts abruptly.",
        cause_sensors=("feed_a_flow", "feed_c_flow", "reactor_feed_rate"),
        latent_step={"feed_a": 0.25, "feed_c": -0.15},
    ),
    FaultSpec(
        id=2,
        name="d_feed_temperature_drift",
        family="drift",
        description="D feed temperature slowly drifts.",
        cause_sensors=("feed_d_flow",),
        latent_drift={"feed_d": 0.0008},
    ),
    FaultSpec(
        id=3,
        name="reactor_cooling_loss",
        family="step",
        description="Reactor cooling water flow drops, reactor heats up.",
        cause_sensors=("reactor_cw_flow", "reactor_temp", "valve_reactor_cw"),
        latent_step={"cw_reactor": -0.30, "reactor_temp": 0.25},
    ),
    FaultSpec(
        id=4,
        name="condenser_cooling_loss",
        family="step",
        description="Condenser cooling water flow drops.",
        cause_sensors=("condenser_cw_flow", "condenser_temp", "valve_cond_cw"),
        latent_step={"cw_condenser": -0.30, "condenser_temp": 0.25},
    ),
    FaultSpec(
        id=5,
        name="separator_leak",
        family="leak",
        description="Separator pressure leak reduces pressure and product flow.",
        cause_sensors=("separator_pressure", "product_flow", "separator_underflow"),
        latent_step={"separator_pressure": -0.30, "product_flow": -0.20},
    ),
    FaultSpec(
        id=6,
        name="feed_blockage",
        family="blockage",
        description="Feed lines become restricted.",
        cause_sensors=("feed_a_flow", "feed_c_flow", "reactor_feed_rate"),
        latent_step={"feed_a": -0.30, "feed_c": -0.30},
    ),
    FaultSpec(
        id=7,
        name="reactor_valve_stiction",
        family="valve_stiction",
        description="Reactor cooling valve sticks and oscillates.",
        cause_sensors=("valve_reactor_cw", "reactor_temp"),
        sensor_oscillation=("valve_reactor_cw", 6.0, 40.0),
    ),
    FaultSpec(
        id=8,
        name="stuck_reactor_temp_sensor",
        family="stuck_sensor",
        description="Reactor temperature sensor freezes at its last value.",
        cause_sensors=("reactor_temp",),
        sensor_freeze="reactor_temp",
    ),
    FaultSpec(
        id=9,
        name="separator_pressure_sensor_bias",
        family="sensor_bias",
        description="Separator pressure sensor develops a constant offset.",
        cause_sensors=("separator_pressure",),
        sensor_bias={"separator_pressure": 120.0},
    ),
    FaultSpec(
        id=10,
        name="product_flow_spikes",
        family="spike",
        description="Product flow shows transient spikes.",
        cause_sensors=("product_flow", "separator_underflow"),
        sensor_spike=("product_flow", 0.10, 0.30),
    ),
    FaultSpec(
        id=11,
        name="rising_vibration_noise",
        family="rising_noise",
        description="Vibration measurement noise grows over time.",
        cause_sensors=("vibration",),
        sensor_noise_ramp={"vibration": 5.0},
    ),
    FaultSpec(
        id=12,
        name="condenser_fouling",
        family="drift",
        description="Condenser fouling slowly degrades heat transfer.",
        cause_sensors=("condenser_temp", "reactor_temp"),
        latent_drift={"condenser_temp": 0.0008, "reactor_temp": 0.0004},
    ),
]

FAULT_BY_ID: dict[int, FaultSpec] = {f.id: f for f in FAULTS}


def fault_name(fault_id: int) -> str:
    """Return the human-readable name for a fault id (0 = normal)."""
    if fault_id == NORMAL_FAULT_ID:
        return NORMAL_FAULT_NAME
    return FAULT_BY_ID[fault_id].name


def fault_family(fault_id: int) -> str:
    """Return the fault family for a fault id (``normal`` for id 0)."""
    if fault_id == NORMAL_FAULT_ID:
        return NORMAL_FAULT_NAME
    return FAULT_BY_ID[fault_id].family
