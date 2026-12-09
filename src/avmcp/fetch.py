"""Version-pinned, column-selective reads of the CCAO training data from public S3.

pyarrow's S3 reader cannot request a specific object version, so the pinned ETag, size and
S3 versionId are checked with an HTTPS HEAD request before the read and again after it.
"""

from __future__ import annotations

import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

PIN_FIELDS = ("etag", "content_length", "version_id")


class VersionMismatch(RuntimeError):
    """The object on S3 is not the pinned version."""


def object_url(cfg: dict[str, Any], year: int) -> str:
    return f"{cfg['data']['https_base']}/{cfg['data']['files'][year]['key']}"


def s3_path(cfg: dict[str, Any], year: int) -> str:
    return f"{cfg['data']['bucket']}/{cfg['data']['files'][year]['key']}"


def expected_pins(cfg: dict[str, Any], year: int) -> dict[str, Any]:
    f = cfg["data"]["files"][year]
    return {
        "etag": f["etag"],
        "content_length": int(f["content_length"]),
        "version_id": f["version_id"],
    }


def head(
    url: str, opener: Callable[..., Any] = urllib.request.urlopen, timeout: float = 30
) -> dict[str, Any]:
    """HEAD the object and return the pin fields plus Last-Modified.

    urllib raises HTTPError for 4xx/5xx answers (a removed object or a wrong path gives 403 on this
    bucket); that becomes a VersionMismatch. The status check below covers openers that return a
    non-200 response without raising.
    """
    req = urllib.request.Request(url, method="HEAD")
    try:
        with opener(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            headers = {k.lower(): v for k, v in resp.headers.items()}
    except urllib.error.HTTPError as err:
        raise VersionMismatch(
            f"HEAD {url} returned HTTP {err.code}; the pinned object is not available"
        ) from err
    if status != 200:
        raise VersionMismatch(f"HEAD {url} returned HTTP {status}")
    length = headers.get("content-length")
    return {
        "etag": headers.get("etag"),
        "content_length": int(length) if length is not None else None,
        "version_id": headers.get("x-amz-version-id"),
        "last_modified": headers.get("last-modified"),
    }


def pin_mismatches(observed: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    return [
        f"{k}: expected {expected[k]!r}, got {observed.get(k)!r}"
        for k in PIN_FIELDS
        if observed.get(k) != expected[k]
    ]


def check_version(
    cfg: dict[str, Any],
    year: int,
    opener: Callable[..., Any] = urllib.request.urlopen,
    allow_new_version: bool = False,
) -> dict[str, Any]:
    """HEAD the pinned file; raise VersionMismatch unless every pin matches.

    With allow_new_version the mismatch is returned (in `mismatches`) instead of raised.
    """
    observed = head(object_url(cfg, year), opener=opener)
    problems = pin_mismatches(observed, expected_pins(cfg, year))
    if problems and not allow_new_version:
        raise VersionMismatch(
            f"The {year} training file on S3 is not the pinned version:\n  "
            + "\n  ".join(problems)
            + "\nRe-run with --allow-new-version to fetch it anyway, re-run the contract test"
            " and record the new pins."
        )
    return {"observed": observed, "expected": expected_pins(cfg, year), "mismatches": problems}


def read_columns(cfg: dict[str, Any], year: int, columns: list[str]):
    """Read only `columns` (one Parquet row group) with anonymous S3 access; returns a pyarrow Table."""
    import pyarrow.fs as pafs
    import pyarrow.parquet as pq

    s3 = pafs.S3FileSystem(anonymous=True, region=cfg["data"]["region"])
    return pq.read_table(s3_path(cfg, year), columns=columns, filesystem=s3)
