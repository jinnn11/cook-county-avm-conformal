"""Privacy rules (spec 3.4, 11.3): no names, addresses or raw IDs anywhere outside S3."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from avmcp import features as F
from avmcp.config import INTERIM_DIR, ROOT

RAW_ID_COLUMNS = {"meta_pin", "meta_pin10", "meta_tieback_key_pin", "meta_sale_document_num"}
FORBIDDEN_COLUMNS = set(F.never_read()) | RAW_ID_COLUMNS
PIN_LIKE = re.compile(r"(?<![\w.])(\d{10}|\d{14}|\d{2}-\d{2}-\d{3}-\d{3}-\d{4})(?![\w.])")
OUTPUT_DIRS = ("results", "docs/data")
ROW_LEVEL_SUFFIXES = {".parquet", ".feather", ".pkl", ".pickle", ".npy", ".npz", ".arrow"}


def _output_files() -> list[Path]:
    files: list[Path] = []
    for d in OUTPUT_DIRS:
        base = ROOT / d
        if base.exists():
            files.extend(p for p in base.rglob("*") if p.is_file())
    return files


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


def test_interim_schemas_hold_no_personal_or_raw_id_columns() -> None:
    files = sorted(INTERIM_DIR.glob("*.parquet")) if INTERIM_DIR.exists() else []
    if not files:
        pytest.skip("no interim files yet; run `make data`")
    for path in files:
        schema = pq.read_schema(path)
        names = set(schema.names)
        assert not names & FORBIDDEN_COLUMNS, (path.name, sorted(names & FORBIDDEN_COLUMNS))
        assert str(schema.field("pin_id").type) == "int64"
        assert str(schema.field("doc_id").type) == "int64"


def test_outputs_have_no_pin_like_strings_or_forbidden_keys() -> None:
    for path in _output_files():
        if path.suffix.lower() in {".png", ".pdf", ".jpg", ".jpeg", ".woff", ".woff2"}:
            continue
        text = path.read_text(errors="ignore")
        m = PIN_LIKE.search(text)
        assert m is None, f"PIN-like string {m.group(0)!r} in {path.relative_to(ROOT)}"
        if path.suffix == ".json":
            keys = _json_keys(json.loads(text))
            assert not keys & FORBIDDEN_COLUMNS, (path.name, sorted(keys & FORBIDDEN_COLUMNS))


def test_no_row_level_files_outside_data() -> None:
    for d in ("results", "figures", "docs", "configs", "scripts", "src", "tests"):
        base = ROOT / d
        if not base.exists():
            continue
        bad = [p for p in base.rglob("*") if p.suffix.lower() in ROW_LEVEL_SUFFIXES]
        assert not bad, bad


def test_data_and_salt_are_git_ignored() -> None:
    lines = {ln.strip() for ln in (ROOT / ".gitignore").read_text().splitlines()}
    assert "data/" in lines
    assert ".salt" in lines


def test_pin_regex_catches_pins() -> None:
    assert PIN_LIKE.search('{"x": "17031010100123"}')
    assert PIN_LIKE.search("pin 12-34-567-890-1234 here")
    assert PIN_LIKE.search("1234567890")
    assert not PIN_LIKE.search("count 405195, share 0.0612345678901")
    assert not PIN_LIKE.search('"etag": "50cba9805fac8f76290ce401a610c43f-12"')


def test_demo_profiles_are_synthetic() -> None:
    profiles = ROOT / "docs" / "data" / "profiles.json"
    if not profiles.exists():
        pytest.skip("demo profiles are built on Day 5")
    raise AssertionError("write the exact-match check against data/interim when the demo exists")
