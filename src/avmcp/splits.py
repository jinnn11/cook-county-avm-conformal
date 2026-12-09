"""Salt-independent random splits.

The salted `pin_id` and `doc_id` change with every new `.salt`, so a split drawn from their values
or their sort order would differ on a fresh clone. Every random split therefore starts from the
salt-free `pin_bucket` (PIN-grouped splits) or `doc_bucket` (row-level splits, R5), which
01_fetch.py computes from the raw IDs with a fixed public key (`avmcp.data.id_buckets`). Each
bucket gets a uniform number from SHA-256 of the config seed, a purpose string and the bucket, so
the same config gives the same split on any machine.

Every sale of a home shares its `pin_bucket`, so a split on it never separates two sales of the
same home. Homes in the same bucket move together, which keeps the split random (buckets are
arbitrary sets of homes; results/data_<year>.json, raw.split_buckets, gives their sizes) at a
granularity of 2**-14.
"""

from __future__ import annotations

import hashlib
from functools import cache

import numpy as np
import pandas as pd


@cache
def bucket_uniform(seed: int, purpose: str, bits: int) -> np.ndarray:
    """u[b] in [0, 1) for every bucket b in [0, 2**bits); deterministic in (seed, purpose)."""
    u = np.empty(2**bits)
    for b in range(2**bits):
        digest = hashlib.sha256(f"{seed}\x00{purpose}\x00{b}".encode()).digest()
        u[b] = (int.from_bytes(digest[:8], "big") >> 11) / 2**53
    u.setflags(write=False)
    return u


def bucket_values(
    buckets: pd.Series | np.ndarray, seed: int, purpose: str, bits: int
) -> np.ndarray:
    """The uniform number of each row's bucket. Raises on a missing or out-of-range bucket."""
    b = pd.array(buckets, dtype="Int64")
    if b.isna().any():
        raise ValueError("missing split bucket")
    idx = b.to_numpy(dtype=np.int64)
    if idx.min(initial=0) < 0 or idx.max(initial=0) >= 2**bits:
        raise ValueError(f"split bucket outside [0, 2**{bits})")
    return bucket_uniform(int(seed), str(purpose), int(bits))[idx]


def in_split(
    buckets: pd.Series | np.ndarray, share: float, seed: int, purpose: str, bits: int
) -> np.ndarray:
    """True for rows whose bucket falls in the `share` side of the split named by `purpose`.

    Different purposes (for example "arm_a_calibration" and "arm_a_early_stopping") give
    independent splits; the same purpose and seed always give the same one.
    """
    if not 0.0 < share < 1.0:
        raise ValueError("share must be in (0, 1)")
    return bucket_values(buckets, seed, purpose, bits) < share
