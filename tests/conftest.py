"""Shared fixtures. Tests marked `slow` read data/interim (created by `make data`)."""

from __future__ import annotations

import pandas as pd
import pytest

from avmcp.config import load_config
from avmcp.data import interim_path


def _load(year: int, kind: str) -> pd.DataFrame:
    path = interim_path(year, kind)
    if not path.exists():
        pytest.skip(f"{path.name} not found; run `make data` first")
    return pd.read_parquet(path)


@pytest.fixture(scope="session")
def cfg() -> dict:
    return load_config()


@pytest.fixture(scope="session")
def raw2026() -> pd.DataFrame:
    return _load(2026, "all")


@pytest.fixture(scope="session")
def sample2026() -> pd.DataFrame:
    return _load(2026, "sample")


@pytest.fixture(scope="session")
def raw2025() -> pd.DataFrame:
    return _load(2025, "all")


@pytest.fixture(scope="session")
def sample2025() -> pd.DataFrame:
    return _load(2025, "sample")
