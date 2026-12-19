"""Application configuration.

All paths are resolved relative to the ``backend`` directory so the project can be
run from anywhere. Values can be overridden with ``PG_``-prefixed environment
variables (see ``.env.example``).
"""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    """Runtime settings for the ProcessGuard backend."""

    model_config = SettingsConfigDict(env_prefix="PG_", env_file=".env", extra="ignore")

    app_name: str = "ProcessGuard"
    api_prefix: str = "/api"
    cors_origins: tuple[str, ...] = ("http://localhost:5173", "http://127.0.0.1:5173")

    data_dir: Path = BACKEND_DIR / "data"
    processed_dir: Path = BACKEND_DIR / "data" / "processed"
    artifacts_dir: Path = BACKEND_DIR / "artifacts"
    db_path: Path = BACKEND_DIR / "processguard.db"

    dataset_filename: str = "processguard.parquet"
    simulator_seed: int = 42
    runs_per_scenario: int = 30
    samples_per_run: int = 600
    fault_onset: int = 120

    window_size: int = 30
    window_stride: int = 10
    anomaly_threshold_quantile: float = 0.99
    unknown_probability_threshold: float = 0.50

    @property
    def dataset_path(self) -> Path:
        return self.processed_dir / self.dataset_filename

    def ensure_directories(self) -> None:
        """Create the directories the application writes to."""
        for path in (self.data_dir, self.processed_dir, self.artifacts_dir):
            path.mkdir(parents=True, exist_ok=True)


settings = Settings()
