"""Privacy rules (spec 3.4, 11.3), as far as a test can check them.

What these tests assert:
- no interim table holds a name, address or raw-ID column, and the IDs are 64-bit hashes
  (tests/test_features.py checks that the fetch never requests those columns at all);
- no git-tracked text file (except uv.lock) and no file under results/, figures/ or docs/ holds a
  PIN-shaped number: 10 or 14 digits, also written as a float (`...0` or e-notation) or with
  dashes, or a JSON number with such a value. A legitimate 10-digit total (for example a sum of
  sale prices) must be stored in other units, such as millions;
- no JSON file there uses a personal, raw-ID or row-key column (pin_id, doc_id, pin_bucket,
  doc_bucket) as a key;
- no row-level file type (Parquet, CSV, TSV, pickle, NumPy, Arrow, Feather) sits outside data/,
  and no JSON list in results/ or docs/ is longer than MAX_LIST_LEN, which a per-sale dump would be;
- data/ and .salt are git-ignored.

- the demo's data (docs/data) holds aggregates and synthetic profiles only: every coverage group
  shown has at least 300 test sales, the profiles are exactly the 38 x 3 x 3 township, size and
  age combinations with no sale-level field, and (slow) no sale in the 2026 file, filtered or
  not, has every non-calendar feature of a profile.

What they cannot assert: that a figure or an aggregate table does not single out one sale.
"""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from avmcp import data as D
from avmcp import features as F
from avmcp import point as P
from avmcp.config import INTERIM_DIR, ROOT

RAW_ID_COLUMNS = {"meta_pin", "meta_pin10", "meta_tieback_key_pin", "meta_sale_document_num"}
INTERIM_FORBIDDEN = set(F.never_read()) | RAW_ID_COLUMNS
ROW_KEYS = {"pin_id", "doc_id", "pin_bucket", "doc_bucket"}
OUTPUT_FORBIDDEN_KEYS = INTERIM_FORBIDDEN | ROW_KEYS
PIN_LIKE = re.compile(
    r"(?<![\w.])(?:\d{10}|\d{14})(?:\.0+)?(?![\w.])"  # 10 or 14 digits, also as a float "...0"
    r"|(?<![\w.])\d{2}-\d{2}-\d{3}-\d{3}-\d{4}(?![\w.])"  # dashed PIN
    r"|(?<![\w.])\d\.\d+[eE]\+?(?:0?9|13)(?![\w.])"  # e-notation of a 10- or 14-digit number
)
SKIP_SCAN = {"uv.lock"}  # package hashes and sizes
OUTPUT_DIRS = ("results", "figures", "docs")
CODE_DIRS = ("configs", "scripts", "src", "tests")
ROW_LEVEL_SUFFIXES = {
    ".parquet",
    ".feather",
    ".arrow",
    ".pkl",
    ".pickle",
    ".npy",
    ".npz",
    ".csv",
    ".tsv",
}
MAX_LIST_LEN = 1_000  # results hold aggregates: deciles, townships, years, neighbourhoods (848)
WALK_SKIP = {".git", ".venv", "data", ".pytest_cache", ".ruff_cache", "__pycache__"}


def _tracked_files() -> list[Path]:
    """Every git-tracked file; outside a git checkout, every file except data/ and tool caches."""
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True, timeout=60
        ).stdout
        return [ROOT / name for name in out.decode().split("\0") if name]
    except (OSError, subprocess.SubprocessError):
        return [
            p
            for p in ROOT.rglob("*")
            if p.is_file() and not WALK_SKIP & set(p.relative_to(ROOT).parts)
        ]


def _files_under(dirs: tuple[str, ...]) -> set[Path]:
    """Files under these directories, tracked or not (an untracked output is checked too)."""
    found: set[Path] = set()
    for d in dirs:
        base = ROOT / d
        if base.exists():
            found |= {p for p in base.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    return found


def _scanned_files() -> list[Path]:
    files = set(_tracked_files()) | _files_under(OUTPUT_DIRS)
    return sorted(p for p in files if p.is_file() and p.name not in SKIP_SCAN)


def _text(path: Path) -> str | None:
    raw = path.read_bytes()
    return None if b"\0" in raw else raw.decode("utf-8", errors="replace")


def _json_keys(obj) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k))
            keys |= _json_keys(v)
    elif isinstance(obj, list):
        for v in obj:
            keys |= _json_keys(v)
    return keys


def _pin_valued_numbers(obj) -> list[float]:
    """JSON numbers whose value is a whole 10- or 14-digit number, however they are written."""
    if isinstance(obj, bool):
        return []
    if isinstance(obj, int | float):
        x = abs(float(obj))
        whole = x == x and x != float("inf") and x.is_integer()
        return [obj] if whole and (1e9 <= x < 1e10 or 1e13 <= x < 1e14) else []
    if isinstance(obj, dict):
        return [n for v in obj.values() for n in _pin_valued_numbers(v)]
    if isinstance(obj, list):
        return [n for v in obj for n in _pin_valued_numbers(v)]
    return []


def _longest_list(obj) -> int:
    if isinstance(obj, dict):
        return max((_longest_list(v) for v in obj.values()), default=0)
    if isinstance(obj, list):
        return max([len(obj)] + [_longest_list(v) for v in obj])
    return 0


def test_interim_schemas_hold_no_personal_or_raw_id_columns() -> None:
    files = sorted(INTERIM_DIR.glob("*.parquet")) if INTERIM_DIR.exists() else []
    if not files:
        pytest.skip("no interim files yet; run `make data`")
    for path in files:
        schema = pq.read_schema(path)
        names = set(schema.names)
        assert not names & INTERIM_FORBIDDEN, (path.name, sorted(names & INTERIM_FORBIDDEN))
        assert str(schema.field("pin_id").type) == "int64"
        assert str(schema.field("doc_id").type) == "int64"


def test_tracked_files_and_outputs_hold_no_pin_like_numbers_or_row_keys() -> None:
    scanned = _scanned_files()
    assert any(p.name == "DATA.md" for p in scanned)  # the scan really covers the repo
    for path in scanned:
        text = _text(path)
        if text is None:
            continue
        rel = path.relative_to(ROOT)
        m = PIN_LIKE.search(text)
        assert m is None, f"PIN-like number {m.group(0)!r} in {rel}"
        if path.suffix == ".json":
            obj = json.loads(text)
            assert not _pin_valued_numbers(obj), (str(rel), _pin_valued_numbers(obj)[:3])
            bad = _json_keys(obj) & OUTPUT_FORBIDDEN_KEYS
            assert not bad, (str(rel), sorted(bad))


def test_no_row_level_files_outside_data() -> None:
    files = set(_tracked_files()) | _files_under(OUTPUT_DIRS + CODE_DIRS)
    bad = sorted(str(p.relative_to(ROOT)) for p in files if p.suffix.lower() in ROW_LEVEL_SUFFIXES)
    assert not bad, bad


def test_output_json_holds_no_per_sale_lists() -> None:
    for path in sorted(_files_under(("results", "docs"))):
        if path.suffix != ".json":
            continue
        n = _longest_list(json.loads(path.read_text()))
        assert n <= MAX_LIST_LEN, f"{path.relative_to(ROOT)} has a list of {n:,} entries"


def test_data_and_salt_are_git_ignored() -> None:
    lines = {ln.strip() for ln in (ROOT / ".gitignore").read_text().splitlines()}
    assert "data/" in lines
    assert ".salt" in lines


def test_pin_checks_catch_pins_in_any_spelling() -> None:
    # Built at run time, so no PIN-shaped literal sits in this file.
    pin14 = "17031" + "01010" + "0123"
    pin10 = pin14[:10]
    dashed = "-".join(["12", "34", "567", "890", "1234"])
    for text in (
        f'{{"x": "{pin14}"}}',
        f'{{"pin": {pin14}}}',
        f'{{"pin": {pin14}.0}}',  # pandas writes this after a NaN upcast
        repr(float(pin14)),
        f"{float(pin14):e}",
        f"{float(pin14):.13e}",
        f"{float(pin10):e}",
        pin10,
        f"pin {dashed} here",
    ):
        assert PIN_LIKE.search(text), text
    for text in (
        "count 405195, share 0.0612345678901",
        '"etag": "50cba9805fac8f76290ce401a610c43f-12"',
        f"{pin14}.5",
        "1.5e-13",
        "2026-12-09",
    ):
        assert not PIN_LIKE.search(text), text
    assert _pin_valued_numbers({"a": [1, float(pin14)], "b": {"c": int(pin10)}}) == [
        float(pin14),
        int(pin10),
    ]
    assert _pin_valued_numbers({"rows": 405_195, "share": 0.25, "flag": True}) == []


def test_per_sale_list_guard() -> None:
    assert _longest_list({"a": {"b": list(range(MAX_LIST_LEN + 1))}}) == MAX_LIST_LEN + 1
    assert _longest_list({"deciles": list(range(10))}) == 10


DEMO_DATA = ROOT / "docs" / "data"
DEMO_MIN_N = 300  # spec 10: groups with fewer test sales are hidden
COVERAGE_ROW_KEYS = {"group", "n", "coverage", "ci", "below", "above", "width"}
PROFILE_KEYS = {"township", "size", "age", "bldg_sf", "year_built", "pred", "decile"}


def _demo(name: str) -> dict:
    path = DEMO_DATA / name
    if not path.exists():
        pytest.skip(f"docs/data/{name} not written yet; run `make demo`")
    return json.loads(path.read_text())


def test_demo_data_holds_only_aggregates_and_synthetic_profiles() -> None:
    assert {p.name for p in DEMO_DATA.iterdir()} <= {"coverage.json", "profiles.json"}
    cov = _demo("coverage.json")
    assert cov["min_n"] == DEMO_MIN_N
    n_rows = 0
    for by_period in cov["cells"].values():
        for by_grouping in by_period.values():
            for cell in by_grouping.values():
                for row in cell["rows"]:
                    assert set(row) == COVERAGE_ROW_KEYS
                    assert row["n"] >= DEMO_MIN_N, row
                    n_rows += 1
    assert n_rows > 0
    prof = _demo("profiles.json")
    combos = {(p["township"], p["size"], p["age"]) for p in prof["profiles"]}
    sizes, ages = prof["size_bands"], prof["age_bands"]
    assert len(prof["profiles"]) == len(combos) == len(prof["townships"]) * len(sizes) * len(ages)
    assert len(prof["profiles"]) == 342
    assert all(set(p) == PROFILE_KEYS for p in prof["profiles"])
    assert prof["pool_min_per_township"] >= DEMO_MIN_N


@pytest.mark.slow
def test_demo_profiles_are_synthetic() -> None:
    """Rebuild the profiles from data/interim with the export's own code, check that the
    published sizes and ages are the rebuilt ones, and that no sale in the 2026 file (every row,
    filtered or not) has all of a profile's non-calendar features."""
    published = _demo("profiles.json")["profiles"]
    spec = importlib.util.spec_from_file_location(
        "export_demo", ROOT / "scripts" / "07_export_demo.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cols = P.model_columns("full")
    cats = set(F.categorical_features(F.load_upstream_schema(2026)))
    prof, _ = mod.build_profiles(D.load_sales(2026, columns=cols + P.BASE_COLUMNS), cats)
    rebuilt = {
        (r["_township"], r["_size"], r["_age"]): (r["char_bldg_sf"], r["char_yrblt"])
        for _, r in prof.iterrows()
    }
    for p in published:
        assert rebuilt[(p["township"], p["size"], p["age"])] == (p["bldg_sf"], p["year_built"])

    feats = [c for c in cols if not c.startswith("time_")]
    every = D.load_sales(2026, kind="all", columns=feats)
    arrays = {
        c: (
            every[c].astype("string").to_numpy(dtype=object, na_value=None)
            if c in cats
            else P._as_float(every[c])
        )
        for c in feats
    }
    order = ["char_bldg_sf", "char_yrblt", "loc_latitude", "loc_longitude"]
    order += [c for c in feats if c not in order]
    for _, r in prof.iterrows():
        cand = np.arange(len(every))
        for c in order:
            vals, v = arrays[c][cand], r[c]
            if c in cats:
                v = None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)
                keep = np.array([x == v for x in vals], dtype=bool)
            else:
                v = float(v)
                keep = (vals == v) | (np.isnan(vals) & np.isnan(v))
            cand = cand[keep]
            if len(cand) == 0:
                break
        assert len(cand) == 0, (r["_township"], r["_size"], r["_age"], len(cand))
