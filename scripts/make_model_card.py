"""Fill the generated blocks of MODEL_CARD.md from results/point_metrics.json, results/tuning.json
and (the interval blocks, once scripts/04_evaluate.py has written it) results/headline.json.

    uv run python scripts/make_model_card.py      # by `make point` and `make report`

Every number between `<!-- BEGIN GENERATED: name -->` and `<!-- END GENERATED: name -->` comes from
those files; the prose around the blocks holds no numbers.
"""

from __future__ import annotations

import json
import re
import sys
from typing import Any

from avmcp.config import RESULTS_DIR, ROOT

CARD = ROOT / "MODEL_CARD.md"
YEARS = ["2021", "2022", "2023", "2024", "2025"]
ARM_LABEL = {
    "full_a": "Arm A",
    "full_b": "Arm B",
    "basic_a": "Basic, arm A",
    "basic_b": "Basic, arm B",
}


def table(header: list[str], rows: list[list[Any]], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(header) - 1)
    sep = ["---:" if a == "r" else "---" for a in align]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def f(x: float | None, digits: int) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def pct(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}%"


def yes(b: bool) -> str:
    return "yes" if b else "**no**"


def block_settings(tun: dict, pm: dict) -> str:
    s = tun["selected"]
    rows = [[k, s[k]] for k in sorted(s)]
    best = tun["grid"][0]
    worst = tun["grid"][-1]
    note = (
        f"\n\nSelected from {tun['configs_run']} of {tun['configs_in_grid']} grid configurations on "
        f"the 2020 tuning origin ({tun['rows']['fit']:,} fitting sales, {tun['rows']['scored']:,} "
        f"validated July-December 2019 sales scored): RMSE of log price {best['rmse_log']:.4f} for "
        f"the selected configuration and {worst['rmse_log']:.4f} for the worst. Early stopping "
        "picks the rounds of every later fit; the table under Evaluation lists them."
    )
    if tun["fallback_learning_rate_fixed"]:
        note += " The grid ran past two hours, so the learning rate was fixed at 0.05 as pre-registered."
    return table(["LightGBM setting", "Value"], rows, align="lr") + note


def block_point(pm: dict) -> str:
    rows = []
    for t in YEARS:
        for m in ("full_a", "full_b"):
            v = pm["by_year"][t][m]["validated"]
            rows.append(
                [
                    t,
                    ARM_LABEL[m],
                    f"{v['n']:,}",
                    f(v["rmse_log"], 3),
                    f(v["mae_log"], 3),
                    f(v["r2_log"], 3),
                    pct(v["mdape_pct"]),
                    f(v["median_log_residual"], 3),
                ]
            )
    for m in ("full_a", "full_b"):
        v = pm["pooled_2021_2025"][m]["validated"]
        rows.append(
            [
                "2021-2025",
                ARM_LABEL[m],
                f"{v['n']:,}",
                f(v["rmse_log"], 3),
                f(v["mae_log"], 3),
                f(v["r2_log"], 3),
                pct(v["mdape_pct"]),
                f(v["median_log_residual"], 3),
            ]
        )
    head = [
        "Test year",
        "Model",
        "N",
        "RMSE (log)",
        "MAE (log)",
        "R² (log)",
        "MdAPE",
        "Median log residual",
    ]
    return (
        "Validated test sales (algorithmic flag 0). A positive median log residual means the model "
        "valued homes below their sale prices.\n\n" + table(head, rows, align="llrrrrrr")
    )


def ratio_row(label: str, model: str, v: dict) -> list[str]:
    m = v["meets"]
    return [
        label,
        ARM_LABEL[model],
        f"{v['n']:,}",
        f(v["median_ratio"], 3),
        f"{f(v['cod'], 1)} ({yes(m['cod'])})",
        f"{f(v['prd'], 3)} ({yes(m['prd'])})",
        f"{f(v['prb'], 3)} ({yes(m['prb'])})",
        f"{f(v['vei'], 1)}% ({yes(m['vei'])})",
    ]


def block_ratio(pm: dict) -> str:
    rng = pm["iaao"]
    rows = []
    for t in YEARS:
        for m in ("full_a", "full_b"):
            rows.append(ratio_row(t, m, pm["by_year"][t][m]["validated"]))
    for m in ("full_a", "full_b"):
        rows.append(ratio_row("2021-2025", m, pm["pooled_2021_2025"][m]["validated"]))
    head = ["Test year", "Model", "N", "Median ratio", "COD", "PRD", "PRB", "VEI"]
    guide = table(
        ["Statistic", "IAAO 2026 guidance (improved residential)"],
        [
            ["COD", f"at most {rng['cod_max']:.1f} (general range 5.0-15.0)"],
            ["PRD", f"{rng['prd_range'][0]:.2f} to {rng['prd_range'][1]:.2f}"],
            ["PRB", f"{rng['prb_range'][0]:.2f} to {rng['prb_range'][1]:.2f}"],
            [
                "VEI",
                f"{rng['vei_range_percent'][0]:.0f}% to {rng['vei_range_percent'][1]:.0f}%, or an interval overlapping that range",
            ],
        ],
        align="ll",
    )
    return (
        guide
        + "\n\nValidated test sales; ratio = predicted value / sale price. In brackets: whether the "
        "statistic meets the guidance.\n\n" + table(head, rows, align="llrrrrrr")
    )


def block_ratio_summary(pm: dict) -> str:
    lines = []
    for m in ("full_a", "full_b"):
        vals = [pm["by_year"][t][m]["validated"] for t in YEARS]
        cods = [v["cod"] for v in vals]
        over = [t for t, c in zip(YEARS, cods, strict=True) if c > pm["iaao"]["cod_max"]]
        meets = {s: sum(v["meets"][s] for v in vals) for s in ("cod", "prd", "prb", "vei")}
        lines.append(
            f"- **{ARM_LABEL[m]}:** COD {min(cods):.1f} to {max(cods):.1f} across the five test years, "
            + (
                f"above the IAAO ceiling of {pm['iaao']['cod_max']:.0f} in {len(over)} of 5 ({', '.join(over)}). "
                if over
                else f"within the IAAO ceiling of {pm['iaao']['cod_max']:.0f} in every year. "
            )
            + f"Years meeting the guidance: COD {meets['cod']}, PRD {meets['prd']}, PRB {meets['prb']}, "
            f"VEI {meets['vei']} of 5."
        )
    return "\n".join(lines)


def block_decile(pm: dict) -> str:
    rows = []
    for m in ("full_b", "full_a"):
        for d in pm["pooled_by_decile"][m]["validated"]:
            rows.append(
                [
                    ARM_LABEL[m],
                    d["decile"],
                    f"{d['n']:,}",
                    f(d["median_ratio"], 3),
                    f(d["cod"], 1),
                    pct(d["mdape_pct"]),
                    f(d["median_log_residual"], 3),
                ]
            )
    head = ["Model", "Decile", "N", "Median ratio", "COD", "MdAPE", "Median log residual"]
    lines = []
    for m in ("full_a", "full_b"):
        dec = pm["pooled_by_decile"][m]["validated"]
        pool = pm["pooled_2021_2025"][m]["validated"]
        lines.append(
            f"- **{ARM_LABEL[m]}:** by predicted price, the cheapest decile's median ratio is "
            f"{dec[0]['median_ratio']:.3f} and the dearest decile's {dec[-1]['median_ratio']:.3f}; "
            f"by the IAAO value proxy (the VEI's groups), the lowest group's median ratio is "
            f"{pool['vei_median_ratio_first_group']:.3f} and the highest group's "
            f"{pool['vei_median_ratio_last_group']:.3f}."
        )
    return (
        "Validated test sales of 2021-2025 by predicted-price decile (1 = cheapest; each year's "
        "deciles come from arm B's calibration predictions, so test-year deciles are unequal in "
        "size).\n\n"
        + table(head, rows, align="lrrrrrr")
        + "\n\nThe same sales grouped two ways:\n\n"
        + "\n".join(lines)
    )


def block_r2_r3(pm: dict) -> str:
    rows = []
    for label, key in (
        ("Arm A", "full_a"),
        ("Arm A, no trend correction (R2)", "full_a_no_trend"),
        ("Arm B", "full_b"),
        ("Arm B, no trend correction (R2)", "full_b_no_trend"),
        ("Basic 25-feature model, arm A (R3)", "basic_a"),
        ("Basic 25-feature model, arm B (R3)", "basic_b"),
    ):
        v = pm["pooled_2021_2025"][key]["validated"]
        rows.append(
            [
                label,
                f(v["rmse_log"], 3),
                pct(v["mdape_pct"]),
                f(v["median_log_residual"], 3),
                f(v["cod"], 1),
                f(v["prd"], 3),
                f(v["prb"], 3),
            ]
        )
    head = ["Model", "RMSE (log)", "MdAPE", "Median log residual", "COD", "PRD", "PRB"]
    return "Validated test sales, 2021-2025 pooled.\n\n" + table(head, rows, align="lrrrrrr")


def rel_words(v: float) -> str:
    """A relative RMSE difference (positive = the full model lower) in words."""
    return f"{v:.1f}% lower" if v >= 0 else f"{-v:.1f}% higher"


def rel_range(values: list[float]) -> str:
    """A range of relative RMSE differences (positive = the full model lower) in words."""
    lo, hi = min(values), max(values)
    if lo >= 0:
        return f"{lo:.1f}% to {hi:.1f}% lower"
    if hi <= 0:
        return f"{-hi:.1f}% to {-lo:.1f}% higher"
    return f"between {-lo:.1f}% higher and {hi:.1f}% lower"


def mdape_words(pooled: dict) -> str:
    """'higher on both arms', 'lower on both arms' or the direction for each arm."""
    side = {
        arm: "lower"
        if pooled[f"full_{arm}"]["validated"]["mdape_pct"]
        < pooled[f"basic_{arm}"]["validated"]["mdape_pct"]
        else "higher"
        for arm in ("a", "b")
    }
    if side["a"] == side["b"]:
        return f"{side['a']} on both arms"
    return f"{side['a']} for arm A and {side['b']} for arm B"


def block_full_vs_basic(pm: dict) -> str:
    """How much the 113-feature model gains over the basic 25-feature model (decisions.md, 66):
    next-year accuracy, accuracy on each arm's own calibration rows, and where its split gain goes."""
    pooled, cal = pm["pooled_2021_2025"], pm["calibration_rows"]
    rows, rel = [], {}
    for arm in ("a", "b"):
        full, basic = pooled[f"full_{arm}"]["validated"], pooled[f"basic_{arm}"]["validated"]
        wins = sum(
            pm["by_year"][t][f"full_{arm}"]["validated"]["rmse_log"]
            < pm["by_year"][t][f"basic_{arm}"]["validated"]["rmse_log"]
            for t in YEARS
        )
        rel[arm] = 100 * (1 - full["rmse_log"] / basic["rmse_log"])
        rows.append(
            [
                f"Arm {arm.upper()}",
                f(full["rmse_log"], 4),
                f(basic["rmse_log"], 4),
                pct(rel[arm]),
                f"{wins} of 5",
                pct(full["mdape_pct"], 2),
                pct(basic["mdape_pct"], 2),
                f(cal["pooled"][f"full_{arm}"]["rmse_log"], 4),
                f(cal["pooled"][f"basic_{arm}"]["rmse_log"], 4),
            ]
        )
    head = [
        "Arm",
        "Next-year RMSE, full",
        "basic",
        "Full lower by",
        "Years full is lower",
        "MdAPE, full",
        "basic",
        "Calibration-row RMSE, full",
        "basic",
    ]
    cal_rel = {
        arm: [
            100
            * (
                1
                - cal["by_origin"][t][f"full_{arm}"]["rmse_log"]
                / cal["by_origin"][t][f"basic_{arm}"]["rmse_log"]
            )
            for t in YEARS
        ]
        for arm in ("a", "b")
    }
    gains = [pm["gain_importance"][t][m] for t in YEARS for m in ("full_a", "full_b")]
    cat = [g["categorical_share"] * 100 for g in gains]
    tops = [g["top"][0][0] for g in gains]
    lead = min(set(tops), key=lambda c: (-tops.count(c), c))  # most common; ties by name
    lead_share = [100 * g["top"][0][1] for g in gains if g["top"][0][0] == lead]
    lines = [
        f"- The full model's next-year RMSE is within {max(abs(v) for v in rel.values()):.1f}% "
        "of the basic model's on both arms.",
        f"- Pooled over 2021-2025, the full model's next-year RMSE of log price is "
        f"{rel_words(rel['a'])} than the basic model's for arm A and {rel_words(rel['b'])} for "
        f"arm B, while its MdAPE is {mdape_words(pooled)}.",
        f"- On arm A's calibration homes, which lie inside the fitting window (no forecast), the "
        f"full model's RMSE is {rel_range(cal_rel['a'])} than the basic model's across the five "
        f"origins; on arm B's calibration half-year it is {rel_range(cal_rel['b'])}.",
        f"- In the ten full models of 2021-2025 (both arms), categorical inputs carry "
        f"{min(cat):.0f}% to {max(cat):.0f}% of the split gain; the input with the most gain is "
        f"`{lead}` in {tops.count(lead)} of 10 models ({min(lead_share):.0f}% to "
        f"{max(lead_share):.0f}% of the gain).",
    ]
    return (
        "Validated sales. Next-year: test sales of 2021-2025, pooled. Calibration rows: each arm's "
        "own calibration sales, pooled over the five origins (arm A: held-out homes inside the "
        "fitting window; arm B: July-December of t-1, forecast up to six months ahead).\n\n"
        + table(head, rows, align="lrrrrrrrr")
        + "\n\n"
        + "\n".join(lines)
    )


def block_trend(pm: dict) -> str:
    rows = []
    for t in YEARS:
        for m in ("full_a", "full_b", "basic_a", "basic_b"):
            tr = pm["trend"][t].get(m)
            if tr is None:
                continue
            rows.append(
                [
                    t,
                    ARM_LABEL[m],
                    tr["window_end"],
                    f(100 * 12 * tr["slope_quality_adjusted"], 1),
                    f(100 * 12 * tr["slope_raw_median_log_price"], 1),
                ]
            )
    head = [
        "Test year",
        "Model",
        "Fitting window ends",
        "Quality-adjusted trend",
        "Raw median trend",
    ]
    return (
        "Trends in log points per year (x 100; about % per year): 12 x the Theil-Sen slope of the "
        "monthly medians over the last 24 months of each fitting window.\n\n"
        + table(head, rows, align="llrrr")
    )


def block_rounds(pm: dict) -> str:
    rows = []
    for t in YEARS:
        fits = pm["fits"][t]
        rows.append(
            [t]
            + [
                fits[m].get("best_iteration", "n/a") if m in fits else "n/a"
                for m in ("full_a", "full_b", "q05_b", "q95_b", "sigma_b", "basic_a", "basic_b")
            ]
        )
    head = [
        "Test year",
        "Arm A",
        "Arm B",
        "q05 (B)",
        "q95 (B)",
        "sigma-hat (B)",
        "Basic A",
        "Basic B",
    ]
    return "Boosting rounds chosen by early stopping.\n\n" + table(head, rows)


def ci(rec: dict) -> str:
    """A share with the 95% interval RESULTS.md reports for it (the coarse one where marked)."""
    lo, hi = rec["ci"]
    mark = "†" if rec.get("ci_source") == "nbhd_year" else ""
    return f"{100 * rec['estimate']:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]{mark}"


def points(rec: dict) -> str:
    lo, hi = rec["ci"]
    mark = "†" if rec.get("ci_source") == "nbhd_year" else ""
    return f"{100 * rec['estimate']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]{mark}"


def block_intervals(h: dict) -> str:
    h1, h2, h3, h4 = h["H1"], h["H2"], h["H3"], h["H4"]
    rows = [
        [
            c["label"],
            ci(c["pooled_overall_coverage"]),
            ci(c["pooled_bottom_decile_coverage"]),
            f"{ci(c['worst_decile_year'])} (decile {c['worst_decile_year']['group']}, "
            f"{c['worst_decile_year']['period']})",
            f"{100 * c['median_rel_width']:.1f}%",
        ]
        for c in h2["candidates"]
    ]
    years = h["test_years"]
    labels = {c["method"]: c["label"] for c in h2["candidates"]}
    mem = h4["memorization_check"]
    share = mem["bottom_decile"]["post_hoc"]["unseen_share_of_fitting_excess"]
    anchor = (
        "partly anchors to a home's earlier sale price: most of the repeat-sale effect remains "
        "where the model never saw that price"
        if mem["decision"] == "anchoring supported" and share["ci"][0] > 0.5
        else f"reads {mem['decision']}"
    )
    lines = [
        f"Nominal {100 * (1 - h['alpha']):.0f}% conformal intervals around this model's "
        f"predictions (arm A or arm B, by method). Validated test sales pooled {years[0]}-"
        f"{years[-1]} (N = {h['n_validated']['pooled']:,}); brackets hold the 95% block-bootstrap "
        "intervals of RESULTS.md († where the neighbourhood x test-year interval is reported). "
        "Median width is (exp(upper) - exp(lower)) / exp(prediction).",
        "",
        table(
            [
                "Method",
                "Coverage",
                "Cheapest decile",
                "Worst decile-year",
                "Median width",
            ],
            rows,
            "lllll",
        ),
        "",
        f"- **H1 {'supported' if h1['decision']['supported'] else 'not supported'}:** SCP-A covers "
        f"{ci(h1['scp_a']['bottom_decile'])} of the cheapest predicted-price decile and "
        f"{ci(h1['scp_a']['top_decile'])} of the most expensive, a gap of "
        f"{points(h1['scp_a']['gap_top_minus_bottom'])} points.",
        f"- **H2, {h2['decision']}:** no method keeps every decile at "
        f"{100 * h2['threshold']:.1f}% or more in every test year."
        if h2["winner"] is None
        else f"- **H2:** {labels[h2['winner']]} keeps every decile at "
        f"{100 * h2['threshold']:.1f}% or more in every test year.",
        f"- **H3 {h3['methods']['scp_a']['bottom_decile']['framing']}:** adding the flagged sales "
        "changes SCP-A's cheapest-decile coverage by "
        f"{points(h3['methods']['scp_a']['bottom_decile']['change'])} points.",
        f"- **H4 {'replicates' if h4['scp_a']['replicates'] else 'does not replicate'}:** in the "
        "cheapest decile, repeat sales land above SCP-A's interval "
        f"{points(h4['scp_a']['primary_contrast'])} points more often than other sales; the "
        f"model {anchor}.",
    ]
    return "\n".join(lines)


def block_ethics(h: dict) -> str:
    a = h["H1"]["scp_a"]["bottom_decile"]
    nominal = 1 - h["alpha"]
    text = (
        "- Valuation errors in property tax fall hardest on owners of cheaper homes when those "
        "homes are over-valued. The decile table and the PRB and VEI above show this model's "
        "direction. Whether its intervals are honest for cheap homes is the project's main "
        f"question: its standard split-conformal intervals cover {ci(a)} of the cheapest "
        f"predicted-price decile against a nominal {100 * nominal:.0f}%"
    )
    if a["ci"][1] < nominal:
        text += ", so read at face value they overstate certainty most for cheap homes"
    return text + ' (section "Interval results").'


def main() -> int:
    pm = json.loads((RESULTS_DIR / "point_metrics.json").read_text())
    tun = json.loads((RESULTS_DIR / "tuning.json").read_text())
    head = RESULTS_DIR / "headline.json"
    h = json.loads(head.read_text()) if head.exists() else None
    blocks = {
        "settings": block_settings(tun, pm),
        "point_by_year": block_point(pm),
        "ratio_study": block_ratio(pm),
        "ratio_summary": block_ratio_summary(pm),
        "by_decile": block_decile(pm),
        "r2_r3": block_r2_r3(pm),
        "full_vs_basic": block_full_vs_basic(pm),
        "trend": block_trend(pm),
        "rounds": block_rounds(pm),
    }
    if h is not None:
        blocks |= {"intervals": block_intervals(h), "ethics": block_ethics(h)}
    text = CARD.read_text()
    for name, body in blocks.items():
        pat = re.compile(
            rf"(<!-- BEGIN GENERATED: {name} -->\n)(?:.*?\n)?(<!-- END GENERATED: {name} -->)",
            re.DOTALL,
        )
        if not pat.search(text):
            print(f"MODEL_CARD.md has no block named {name}", file=sys.stderr)
            return 1
        text = pat.sub(lambda m, b=body: m.group(1) + b + "\n" + m.group(2), text)
    CARD.write_text(text)
    print(f"MODEL_CARD.md: filled {len(blocks)} generated blocks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
