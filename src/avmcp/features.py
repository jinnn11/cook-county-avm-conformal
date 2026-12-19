"""The column whitelist (configs/features.yaml) and the upstream schemas it classifies."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field

from avmcp.config import CONFIG_DIR, load_yaml

ACS_PREFIX = "acs5_"


def spec() -> dict:
    return load_yaml("features")


def feature_columns() -> list[str]:
    """The model inputs, in config order (113 for the 2026 file)."""
    cols: list[str] = []
    for group in spec()["features"].values():
        cols.extend(group)
    return cols


def excluded_columns() -> dict[str, list[str]]:
    return {name: grp["columns"] for name, grp in spec()["excluded"].items()}


def excluded_flat() -> list[str]:
    return [c for cols in excluded_columns().values() for c in cols]


def never_read() -> list[str]:
    return list(spec()["never_read"])


def acs_columns() -> list[str]:
    return list(excluded_columns()["acs"])


def load_upstream_schema(year: int) -> list[tuple[str, str]]:
    """(name, Arrow type) pairs from configs/upstream_schema_<year>.json."""
    with open(CONFIG_DIR / f"upstream_schema_{year}.json") as f:
        meta = json.load(f)
    return [(c["name"], c["type"]) for c in meta["columns"]]


def is_categorical_type(arrow_type: str) -> bool:
    return arrow_type == "string" or arrow_type.startswith("dictionary<")


def categorical_features(schema: list[tuple[str, str]]) -> list[str]:
    """Whitelisted columns typed string/dictionary upstream (LightGBM native categoricals)."""
    types = dict(schema)
    return [c for c in feature_columns() if is_categorical_type(types[c])]


def numeric_features(schema: list[tuple[str, str]]) -> list[str]:
    types = dict(schema)
    return [c for c in feature_columns() if not is_categorical_type(types[c])]


@dataclass
class Classification:
    unclassified: list[str] = field(default_factory=list)  # upstream, in no list
    duplicated: list[str] = field(default_factory=list)  # in more than one list
    absent: list[str] = field(default_factory=list)  # classified but not upstream
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not (self.unclassified or self.duplicated)


def classify(upstream: list[str]) -> Classification:
    """Check that every upstream column is a feature, the target/sale date or excluded, once."""
    s = spec()
    listed = feature_columns() + [s["target"], s["sale_date"]] + excluded_flat()
    tally = Counter(listed)
    up = set(upstream)
    res = Classification()
    res.unclassified = [c for c in upstream if c not in tally]
    res.duplicated = sorted(c for c, n in tally.items() if n > 1)
    res.absent = sorted(c for c in tally if c not in up)
    res.counts = {
        "upstream": len(upstream),
        "features": sum(c in up for c in feature_columns()),
        "target_and_date": sum(c in up for c in (s["target"], s["sale_date"])),
        "excluded": sum(c in up for c in excluded_flat()),
    }
    return res


def columns_to_read(upstream: list[str]) -> list[str]:
    """Every column 01_fetch.py requests: features, target, date and the read_for roles.

    Never includes a column from `never_read`; raises if the config would request one.
    """
    s = spec()
    wanted = feature_columns() + [s["target"], s["sale_date"]]
    for role_cols in s["read_for"].values():
        wanted.extend(role_cols)
    wanted.extend(acs_columns())
    up = set(upstream)
    out: list[str] = []
    for c in wanted:
        if c in up and c not in out:
            out.append(c)
    bad = sorted(set(out) & set(never_read()))
    if bad:
        raise ValueError(f"config would read never-read columns: {bad}")
    return out


def check_model_features(names: list[str], extra_allowed: tuple[str, ...] = ()) -> None:
    """Raise unless every model input is whitelisted (PREREGISTRATION.md section 2.5: no excluded column, no
    `acs5_*` column outside R11).

    Call at fit time on the model's feature names. `extra_allowed` admits the inputs of a
    robustness check: acs5_* columns (R11) or derived columns that are not upstream columns (R9's
    lagged index). It cannot admit any other excluded upstream column.
    """
    excluded = set(excluded_flat())
    bad_extra = sorted(c for c in extra_allowed if c in excluded and not c.startswith(ACS_PREFIX))
    if bad_extra:
        raise ValueError(f"excluded columns cannot be allowed as model inputs: {bad_extra}")
    outside = sorted(set(names) - set(feature_columns()) - set(extra_allowed))
    if outside:
        raise ValueError(f"model inputs outside the whitelist: {outside}")
