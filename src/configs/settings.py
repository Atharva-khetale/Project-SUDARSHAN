"""
Central configuration — loads from environment variables.
Import: from src.configs.settings import settings
"""
from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


@dataclass(frozen=True)
class Settings:
    # Database
    database_url: str = os.getenv("DATABASE_URL", "sqlite:///./uav_platform.db")

    # ML
    models_dir: Path = Path(os.getenv("MODELS_DIR", "./models"))
    mlflow_tracking_uri: str = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///./mlflow.db")

    # API
    api_host: str = os.getenv("API_HOST", "0.0.0.0")
    api_port: int = int(os.getenv("API_PORT", "8000"))
    api_workers: int = int(os.getenv("API_WORKERS", "2"))

    # Dashboard
    api_base_url: str = os.getenv("API_BASE_URL", "http://localhost:8000")
    dashboard_port: int = int(os.getenv("DASHBOARD_PORT", "8050"))

    # Simulation
    default_safety_buffer: float = float(os.getenv("DEFAULT_SAFETY_BUFFER", "15.0"))
    trajectory_points: int = int(os.getenv("DEFAULT_TRAJECTORY_POINTS", "300"))

    def __post_init__(self):
        self.models_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()
