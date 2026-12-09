"""The registered selection rule of scripts/03_intervals.py (PREREGISTRATION.md 2.2), which chose
ACI's gamma and TCP's rho on the 2020 origin and which H2 reuses."""

from __future__ import annotations

import importlib.util

from avmcp.config import ROOT

_spec = importlib.util.spec_from_file_location("intervals_script", ROOT / "scripts/03_intervals.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)


def cand(v: float, worst: float, width: float) -> dict:
    return {"v": v, "worst_decile_coverage": worst, "median_rel_width": width}


def test_narrowest_qualifying_value_wins() -> None:
    cands = [cand(1, 0.89, 0.70), cand(2, 0.95, 0.90), cand(3, 0.87, 0.50)]
    assert S.choose(cands, 0.88)["v"] == 1  # 3 is narrower but below 88%


def test_ties_in_width_go_to_the_higher_worst_decile() -> None:
    assert S.choose([cand(1, 0.89, 0.7), cand(2, 0.91, 0.7)], 0.88)["v"] == 2


def test_without_a_qualifying_value_the_highest_worst_decile_wins_ties_to_narrower() -> None:
    assert S.choose([cand(1, 0.56, 1.12), cand(2, 0.57, 1.13)], 0.88)["v"] == 2
    assert S.choose([cand(1, 0.57, 1.13), cand(2, 0.57, 1.12)], 0.88)["v"] == 2
