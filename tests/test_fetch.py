"""Version pins, ID hashing and the filter cascade, on mocked or synthetic inputs (no network)."""

from __future__ import annotations

import io
from email.message import Message

import numpy as np
import pandas as pd
import pytest

from avmcp import data as D
from avmcp import fetch as FE


class _FakeResponse(io.BytesIO):
    def __init__(self, headers: dict[str, str], status: int = 200) -> None:
        super().__init__(b"")
        self.status = status
        self.headers = Message()
        for k, v in headers.items():
            self.headers[k] = v


def _opener(headers: dict[str, str], status: int = 200):
    def open_(req, timeout=None):
        assert req.get_method() == "HEAD"
        return _FakeResponse(headers, status)

    return open_


def _pinned_headers(cfg: dict, year: int = 2026) -> dict[str, str]:
    f = cfg["data"]["files"][year]
    return {
        "ETag": f["etag"],
        "Content-Length": str(f["content_length"]),
        "x-amz-version-id": f["version_id"],
        "Last-Modified": f["last_modified"],
    }


def test_matching_pins_pass(cfg: dict) -> None:
    out = FE.check_version(cfg, 2026, opener=_opener(_pinned_headers(cfg)))
    assert out["mismatches"] == []
    assert out["observed"]["content_length"] == 200_667_891


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("ETag", '"0000000000000000000000000000000-12"'),
        ("x-amz-version-id", "someOtherVersionId"),
        ("Content-Length", "200667892"),
    ],
)
def test_mismatched_pin_aborts(cfg: dict, field: str, value: str) -> None:
    headers = _pinned_headers(cfg) | {field: value}
    with pytest.raises(FE.VersionMismatch, match="not the pinned version"):
        FE.check_version(cfg, 2026, opener=_opener(headers))


def test_missing_version_header_aborts(cfg: dict) -> None:
    headers = _pinned_headers(cfg)
    del headers["x-amz-version-id"]
    with pytest.raises(FE.VersionMismatch):
        FE.check_version(cfg, 2026, opener=_opener(headers))


def test_allow_new_version_reports_instead_of_raising(cfg: dict) -> None:
    headers = _pinned_headers(cfg) | {"ETag": '"new-etag-1"'}
    out = FE.check_version(cfg, 2026, opener=_opener(headers), allow_new_version=True)
    assert len(out["mismatches"]) == 1 and out["mismatches"][0].startswith("etag")


def test_http_error_status_aborts(cfg: dict) -> None:
    with pytest.raises(FE.VersionMismatch, match="HTTP 403"):
        FE.check_version(cfg, 2026, opener=_opener(_pinned_headers(cfg), status=403))


def test_salted_ids_are_stable_salted_and_domain_separated() -> None:
    vals = ["17031010100000", "17031010100000 ", None, "99999999999999"]
    a = D.salted_ids(vals, b"x" * 32, "pin")
    assert a.dtype == "Int64"
    assert a.iloc[0] == a.iloc[1]  # whitespace is stripped
    assert pd.isna(a.iloc[2])
    assert a.iloc[0] != a.iloc[3]
    assert (D.salted_ids(vals, b"x" * 32, "pin").fillna(0) == a.fillna(0)).all()
    assert D.salted_ids(vals[:1], b"y" * 32, "pin").iloc[0] != a.iloc[0]
    assert D.salted_ids(vals[:1], b"x" * 32, "doc").iloc[0] != a.iloc[0]


def test_salt_file_created_once(tmp_path) -> None:
    p = tmp_path / ".salt"
    s1 = D.load_or_create_salt(p)
    s2 = D.load_or_create_salt(p)
    assert s1 == s2 and len(s1) == 64
    assert (p.stat().st_mode & 0o777) == 0o600


def test_filter_cascade_counts() -> None:
    n_big = 1_000
    df = pd.DataFrame(
        {
            "meta_class": ["203"] * n_big + ["218", "219"] + ["203"] * 4,
            "ind_pin_is_multicard": pd.array(
                [False] * n_big + [False, False, None, True, False, False], dtype="boolean"
            ),
            "ind_pin_is_prorated": pd.array(
                [False] * n_big + [False, False, False, False, True, None], dtype="boolean"
            ),
        }
    )
    keep, cascade = D.filter_cascade(df, min_class_rows=1_000)
    assert [s["dropped"] for s in cascade] == [0, 2, 1, 1, 1, 1]
    assert cascade[-1]["remaining"] == n_big
    assert keep["in_sample"].sum() == n_big
    assert np.flatnonzero(~keep["in_sample"].to_numpy()).tolist() == list(range(n_big, n_big + 6))
