"""Paths, YAML configs and the thread cap shared by every script."""

from __future__ import annotations

import os
from functools import cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs"
RESULTS_DIR = ROOT / "results"
DATA_DIR = ROOT / "data"
INTERIM_DIR = DATA_DIR / "interim"

_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT",
)


@cache
def load_yaml(name: str) -> dict[str, Any]:
    """Load configs/<name>.yaml (cached; treat the result as read-only)."""
    with open(CONFIG_DIR / f"{name}.yaml") as f:
        return yaml.safe_load(f)


def load_config() -> dict[str, Any]:
    return load_yaml("default")


def threads() -> int:
    return int(load_config()["threads"])


def cap_threads(n: int | None = None) -> int:
    """Cap native thread pools (call before heavy imports where possible)."""
    n = threads() if n is None else n
    for var in _THREAD_ENV_VARS:
        os.environ[var] = str(n)
    try:
        import pyarrow as pa

        pa.set_cpu_count(n)
        pa.set_io_thread_count(max(n, 4))
    except ImportError:  # pragma: no cover
        pass
    return n
