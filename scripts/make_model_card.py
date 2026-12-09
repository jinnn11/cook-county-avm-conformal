"""Fill the generated blocks of MODEL_CARD.md from results/point_metrics.json and results/tuning.json.

    uv run python scripts/make_model_card.py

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


def main() -> int:
    pm = json.loads((RESULTS_DIR / "point_metrics.json").read_text())
    tun = json.loads((RESULTS_DIR / "tuning.json").read_text())
    blocks = {
        "settings": block_settings(tun, pm),
        "point_by_year": block_point(pm),
        "ratio_study": block_ratio(pm),
        "ratio_summary": block_ratio_summary(pm),
        "by_decile": block_decile(pm),
        "r2_r3": block_r2_r3(pm),
        "trend": block_trend(pm),
        "rounds": block_rounds(pm),
    }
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
