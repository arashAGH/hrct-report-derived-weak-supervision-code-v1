"""Environment-driven path helpers used by portable release scripts."""

from __future__ import annotations

import os
from pathlib import Path


def require_env_path(name: str) -> Path:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(
            f"Required environment variable {name} is not set. "
            "See configs/paths.example.yaml and README.md."
        )
    return Path(value).expanduser().resolve()


def project_root() -> Path:
    return require_env_path("HRCT_PROJECT_ROOT")


def phase2_root() -> Path:
    value = os.environ.get("HRCT_PHASE2_ROOT", "").strip()
    return Path(value).expanduser().resolve() if value else project_root() / "phaze2"


def phase3_root() -> Path:
    value = os.environ.get("HRCT_PHASE3_ROOT", "").strip()
    return Path(value).expanduser().resolve() if value else project_root() / "phaze3"


def phase4_root() -> Path:
    value = os.environ.get("HRCT_PHASE4_ROOT", "").strip()
    return Path(value).expanduser().resolve() if value else project_root() / "phaze4"
