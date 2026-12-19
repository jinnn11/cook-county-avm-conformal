"""Figure 1 and the result plots, drawn from results/*.json only.

    uv run python scripts/06_figures.py      # `make figures`; needs pdflatex and pdftoppm

Figure 1 (figures/overview.tex, a standalone TikZ figure):
- panel (a), the rolling-origin design and the pipeline, is TikZ; the numbers it prints come from
  figures/overview_numbers.tex, which this script writes from results/;
- panels (b) and (c) are matplotlib PDFs (figures/overview_panel_b.pdf, overview_panel_c.pdf)
  drawn at their final size in the same font, placed with \\includegraphics;
- pdflatex builds figures/overview.pdf, pdftoppm a 300-dpi figures/overview.png, and Pillow a
  1200 x 630 thumbnail (figures/overview_thumbnail.png).

Result plots (PDF plus 300-dpi PNG, one shared style in avmcp.plotting): coverage_by_year,
validated_vs_all, township_coverage, miss_direction and income_quintile.

Every interval drawn or quoted in the figures is the paired block bootstrap's 95% interval with
neighbourhood x month blocks: from results/bootstrap_ci.json, coverage_grid.json and
secondary.json, and for the H1-H4 numbers taken from headline.json (panel (b)'s note, panel (c),
the flagged shares in validated_vs_all) their `ci_nbhd_month`. The wider neighbourhood x year
intervals that RESULTS.md and the README report for some H1-H4 numbers (marked †) are not drawn;
the README's caption of Figure 1 says so.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

from avmcp import plotting as PL
from avmcp.config import RESULTS_DIR, ROOT, load_config

FIG = ROOT / "figures"
CM = PL.CM
YEARS = ("2021", "2022", "2023", "2024", "2025")
# pdflatex and matplotlib's PGF backend stamp these dates; fixed so a rerun rewrites the same files
STAMP = datetime(2026, 12, 10, tzinfo=UTC)
os.environ.setdefault("SOURCE_DATE_EPOCH", str(int(STAMP.timestamp())))
os.environ.setdefault("FORCE_SOURCE_DATE", "1")


def load(name: str) -> dict[str, Any]:
    return json.loads((RESULTS_DIR / name).read_text())


def labels(h: dict[str, Any]) -> dict[str, str]:
    return {c["method"]: c["label"] for c in h["H2"]["candidates"]}


def pct1(x: float) -> str:
    return f"{100 * x:.1f}\\%"


def pts(x: float) -> str:
    return f"{100 * x:+.1f}"


def num(n: int) -> str:
    return f"{int(n):,}"


# ----------------------------------------------------------------------------- Figure 1


def panel_b(h: dict[str, Any], b: dict[str, Any]) -> Path:
    """Coverage by predicted-price decile, pooled 2021-2025, validated sales: SCP-A, SCP-B,
    CQR-B and MCP-dec with 95% bands, the 90% target and the H1 gap as the panel's finding."""
    lab = labels(h)
    fig, ax = plt.subplots(figsize=(8.15 * CM, 5.3 * CM))
    x = np.arange(1, 11)
    for m in ("scp_a", "scp_b", "cqr_b", "mcp_dec"):
        cells = b["methods"][m]["validated"]["pooled"]["by_decile"]
        y = np.array([c["coverage"] for c in cells])
        lo = np.array([c["coverage_ci"][0] for c in cells])
        hi = np.array([c["coverage_ci"][1] for c in cells])
        kw = PL.method_line_kw(m)
        ax.fill_between(x, lo, hi, color=kw["color"], alpha=0.16, lw=0, zorder=2)
        ax.plot(x, y, label=lab[m], zorder=3, **kw)
    ax.set_xlim(0.6, 10.4)
    ax.set_ylim(0.5, 1.0)
    ax.set_xticks(x)
    ax.yaxis.set_major_formatter(PL.pct_formatter())
    ax.set_xlabel("Predicted-price decile (1 = cheapest)")
    ax.set_ylabel("Coverage of next-year sales")
    PL.nominal_line(ax, 1 - h["alpha"], f"{100 * (1 - h['alpha']):.0f}\\% target", x=10.35)
    a = h["H1"]["scp_a"]
    gap = a["gap_top_minus_bottom"]
    note = (
        f"SCP-A covers {pct1(a['bottom_decile']['estimate'])} of the cheapest\n"
        f"decile vs {pct1(a['top_decile']['estimate'])} of the priciest: a gap of\n"
        f"{pts(gap['estimate'])} points"
    )
    ax.annotate(
        note,
        xy=(1.12, a["bottom_decile"]["estimate"]),
        xytext=(4.55, 0.565),
        ha="left",
        va="center",
        fontsize=PL.TINY,
        color=PL.FINDING,
        style="italic",
        arrowprops={"arrowstyle": "-|>", "color": PL.FINDING, "lw": 0.7, "shrinkB": 2},
    )
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0.0, 1.0),
        ncol=4,
        columnspacing=0.9,
        handlelength=1.7,
        borderaxespad=0.1,
    )
    path = FIG / "overview_panel_b"
    PL.save(fig, path, png=False)
    return path.with_suffix(".pdf")


# panel (c): label positions (x, y of the text) for the methods outside the zoomed cluster, and
# for the cluster, label offsets in points from the marker with the text's alignment
PANEL_C_LABELS = {
    "tcp": (0.955, 0.578),
    "scp_a": (1.030, 0.578),
    "scp_b": (0.955, 0.512),
}
PANEL_C_ZOOM_LABELS = {
    "aci_dec": (0, 7.5, "center"),
    "mcp_dec": (-5, 1.5, "right"),
    "ncp_b": (-5, -5, "right"),
    "mcqr_dec": (5, 3, "left"),
    "cqr_b": (5, -3, "left"),
}
# where the zoomed view sits, in axes fractions of panel (c): [x0, y0, width, height]
PANEL_C_INSET = [0.425, 0.37, 0.545, 0.44]


def panel_c(h: dict[str, Any]) -> Path:
    """Each method by pooled median relative width (x) and worst decile-year coverage (y), the
    88% threshold, and the H2 reading: the winner if one qualifies, else the best worst
    decile-year (the registered fallback). The tier-aware methods sit close together, so a zoomed
    view shows them apart. Whiskers are 95% neighbourhood x month block intervals, as in panel (b)
    (RESULTS.md also gives the wider neighbourhood x year ones)."""
    lab = labels(h)
    h2 = h["H2"]
    cands = {c["method"]: c for c in h2["candidates"]}
    best = h2["winner"] or max(cands, key=lambda m: cands[m]["worst_decile_year"]["estimate"])
    fig, ax = plt.subplots(figsize=(8.15 * CM, 5.3 * CM))
    thr = h2["threshold"]
    ax.axhspan(thr, 0.95, color="#F3F4F6", lw=0, zorder=0.5)
    PL.nominal_line(ax, thr, None)
    zoom = [m for m in cands if m in PANEL_C_ZOOM_LABELS]
    axz = ax.inset_axes(PANEL_C_INSET, zorder=6)

    def xy(c: dict[str, Any]) -> tuple[float, float, list[float], list[float]]:
        return (
            c["median_rel_width"],
            c["worst_decile_year"]["estimate"],
            c["median_rel_width_interval"]["ci_nbhd_month"],
            c["worst_decile_year"]["ci_nbhd_month"],
        )

    def point(a, m: str, c: dict[str, Any], lw: float, ms: float) -> None:
        x, y, (xl, xh), (yl, yh) = xy(c)
        st = PL.METHOD_STYLE[m]
        col = st["color"]
        a.errorbar(
            x,
            y,
            xerr=[[x - xl], [xh - x]],
            yerr=[[y - yl], [yh - y]],
            fmt="none",
            ecolor=col,
            elinewidth=lw,
            alpha=0.75,
            capsize=0,
            zorder=3,
        )
        a.plot(
            x,
            y,
            marker=st["marker"],
            ms=ms + (0.8 if m == best else 0.0),
            color=col,
            markerfacecolor=col if st["filled"] else "white",
            markeredgecolor=PL.INK if m == best else col,
            markeredgewidth=1.1 if m == best else 0.9,
            ls="none",
            zorder=4,
        )

    def text_of(m: str) -> str:
        if m == best:
            word = "qualifies" if h2["winner"] else "closest"
            est = pct1(cands[m]["worst_decile_year"]["estimate"])
            return f"\\textbf{{{lab[m]}}}: {word}, {est}"
        return lab[m]

    for m, c in cands.items():
        point(ax, m, c, 0.6, 3.0 if m in zoom else 3.8)
        if m in zoom:
            continue
        x, y = c["median_rel_width"], c["worst_decile_year"]["estimate"]
        tx, ty = PANEL_C_LABELS[m]
        ax.annotate(
            text_of(m),
            xy=(x, y),
            xytext=(tx, ty),
            ha="left" if tx > x else "right",
            va="center",
            fontsize=PL.TINY,
            color=PL.INK,
            arrowprops={"arrowstyle": "-", "color": PL.GREY_LIGHT, "lw": 0.6, "shrinkB": 2.5},
            zorder=5,
        )
    # the zoomed view: every cluster method with its whiskers, labelled next to its marker
    for m in zoom:
        point(axz, m, cands[m], 0.8, 3.8)
        x, y = cands[m]["median_rel_width"], cands[m]["worst_decile_year"]["estimate"]
        dx, dy, ha = PANEL_C_ZOOM_LABELS[m]
        axz.annotate(
            text_of(m),
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=PL.TINY,
            color=PL.INK,
            zorder=5,
        )
    xs = [v for m in zoom for v in xy(cands[m])[2]]
    ys = [v for m in zoom for v in xy(cands[m])[3]]
    axz.set_xlim(min(xs) - 0.041, max(xs) + 0.041)
    axz.set_ylim(min(ys) - 0.008, max(ys) + 0.024)
    axz.set_facecolor("white")
    axz.grid(False)
    for side in ("top", "right", "bottom", "left"):
        axz.spines[side].set_visible(True)
        axz.spines[side].set_color(PL.GREY)
        axz.spines[side].set_linewidth(0.6)
    axz.xaxis.set_major_locator(MultipleLocator(0.04))
    axz.yaxis.set_major_locator(MultipleLocator(0.04))
    axz.xaxis.set_major_formatter(PL.pct_formatter())
    axz.yaxis.set_major_formatter(PL.pct_formatter())
    axz.tick_params(labelsize=PL.TINY, length=2, pad=1.5)
    ax.indicate_inset_zoom(axz, edgecolor=PL.GREY, alpha=0.9, lw=0.6)
    ax.set_xlim(0.60, 1.10)
    ax.set_ylim(0.48, 0.95)
    ax.xaxis.set_major_locator(MultipleLocator(0.1))
    ax.xaxis.set_major_formatter(PL.pct_formatter())
    ax.yaxis.set_major_formatter(PL.pct_formatter())
    ax.set_xlabel("Median interval width (\\% of predicted price)")
    ax.set_ylabel("Worst decile-year coverage")
    ax.text(
        1.09,
        thr + 0.006,
        f"{100 * thr:.0f}\\% in every decile and year (H2)",
        ha="right",
        va="bottom",
        fontsize=PL.TINY,
        color=PL.INK_SOFT,
    )
    if not h2["winner"]:
        ax.text(
            0.612,
            0.915,
            "No method qualifies",
            ha="left",
            va="center",
            fontsize=PL.TINY,
            color=PL.FINDING,
            style="italic",
        )
    path = FIG / "overview_panel_c"
    PL.save(fig, path, png=False)
    return path.with_suffix(".pdf")


def overview_numbers_tex(h: dict[str, Any], d: dict[str, Any], pm: dict[str, Any]) -> str:
    """The numbers panel (a) prints, as LaTeX macros (the text of figures/overview_numbers.tex)."""
    nv = h["n_validated"]
    proto = load_config()["protocol"]
    macros = {
        "nFiltered": num(d["sample"]["rows"]),
        "nFeatures": str(pm["feature_counts"]["full"]),
        "nMethods": str(len(h["H2"]["candidates"])),
        "nTestValidated": num(nv["pooled"]),
        "targetPct": f"{100 * (1 - h['alpha']):.0f}\\%",
        "calPct": f"{100 * proto['arm_a']['calibration_pin_share']:.0f}\\%",
        "calMonths": str(13 - int(proto["arm_b"]["calibration_start_month"])),
        **{f"nTest{'ABCDE'[i]}": num(nv[t]) for i, t in enumerate(YEARS)},
    }
    lines = [
        "% Written by scripts/06_figures.py from results/headline.json, data_2026.json,",
        "% point_metrics.json and configs/default.yaml; do not edit by hand.",
        *(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()),
    ]
    return "\n".join(lines) + "\n"


def build_overview() -> None:
    """pdflatex figures/overview.tex -> overview.pdf, 300-dpi PNG and a 1200 x 630 thumbnail."""
    exe = shutil.which("pdflatex")
    if exe is None:
        raise SystemExit("pdflatex is needed to build figures/overview.pdf")
    subprocess.run(
        [exe, "-interaction=nonstopmode", "-halt-on-error", "overview.tex"],
        cwd=FIG,
        check=True,
        capture_output=True,
    )
    for ext in (".aux", ".log"):
        (FIG / f"overview{ext}").unlink(missing_ok=True)
    png = PL.rasterise(FIG / "overview.pdf")
    thumbnail(png, FIG / "overview_thumbnail.png")


def thumbnail(src: Path, dst: Path, size: tuple[int, int] = (1200, 630), pad: int = 24) -> None:
    """The overview, scaled to fit inside `size` with a margin, centred on white."""
    from PIL import Image

    im = Image.open(src).convert("RGB")
    w, h = size
    scale = min((w - 2 * pad) / im.width, (h - 2 * pad) / im.height)
    small = im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)
    canvas = Image.new("RGB", size, "white")
    canvas.paste(small, ((w - small.width) // 2, (h - small.height) // 2))
    canvas.save(dst, optimize=True)


# --------------------------------------------------------------------------- result plots


def coverage_by_year(h: dict[str, Any], b: dict[str, Any]) -> None:
    """Small multiples, one per method: overall and cheapest-decile coverage by test year."""
    lab = labels(h)
    methods = [c["method"] for c in h["H2"]["candidates"]]
    fig, axes = plt.subplots(2, 4, figsize=(16.5 * CM, 8.6 * CM), sharex=True, sharey=True)
    x = np.array([int(t) for t in YEARS])
    for ax, m in zip(axes.flat, methods, strict=True):
        ax.axvspan(2021.5, 2023.5, color="#F3F4F6", lw=0, zorder=0.5)
        for key, color, mk, name in (
            ("overall", PL.INK_SOFT, "o", "All validated sales"),
            ("bottom_decile", PL.BLUE, "s", "Cheapest decile"),
        ):
            recs = [b["methods"][m]["validated"][t][key] for t in YEARS]
            y = np.array([r["estimate"] for r in recs])
            err = np.array([[r["estimate"] - r["ci"][0], r["ci"][1] - r["estimate"]] for r in recs])
            ax.errorbar(
                x,
                y,
                yerr=err.T,
                color=color,
                marker=mk,
                ms=3.2,
                lw=1.0,
                elinewidth=0.7,
                capsize=1.2,
                label=name,
                zorder=3,
            )
        ax.axhline(1 - h["alpha"], color=PL.INK_SOFT, lw=0.8, ls=(0, (4, 3)), zorder=1.5)
        ax.set_title(lab[m], fontsize=PL.SMALL, pad=3)
        ax.set_ylim(0.5, 1.0)
        ax.set_xticks(x)
        ax.set_xticklabels([f"'{t[2:]}" for t in YEARS])
        ax.yaxis.set_major_formatter(PL.pct_formatter())
    for ax in axes[:, 0]:
        ax.set_ylabel("Coverage")
    handles, names = axes[0, 0].get_legend_handles_labels()
    handles.append(Line2D([], [], color=PL.INK_SOFT, lw=0.8, ls=(0, (4, 3))))
    names.append(f"{100 * (1 - h['alpha']):.0f}\\% target")
    handles.append(Patch(facecolor="#F3F4F6", edgecolor="none"))
    names.append("2022--23 mortgage-rate shock")
    fig.legend(handles, names, loc="outside upper center", ncol=4)
    fig.supxlabel("Test year (validated sales; 95\\% block-bootstrap intervals)", fontsize=PL.TINY)
    PL.save(fig, FIG / "coverage_by_year")


def validated_vs_all(h: dict[str, Any], b: dict[str, Any]) -> None:
    """Coverage by decile on validated vs all sales (SCP-A and MCP-dec), and below it, on its own
    axis, the share of test sales the algorithmic flag marks in each decile."""
    lab = labels(h)
    fig, (ax, axf) = plt.subplots(
        2,
        1,
        figsize=(12.0 * CM, 10.0 * CM),
        sharex=True,
        gridspec_kw={"height_ratios": [2.3, 1.0]},
    )
    x = np.arange(1, 11)
    for m in ("scp_a", "mcp_dec"):
        kw = PL.method_line_kw(m)
        for sample, ls, mfc in (("validated", "-", None), ("all", (0, (4, 2)), "white")):
            cells = b["methods"][m][sample]["pooled"]["by_decile"]
            y = np.array([c["coverage"] for c in cells])
            lo = np.array([c["coverage_ci"][0] for c in cells])
            hi = np.array([c["coverage_ci"][1] for c in cells])
            ax.fill_between(x, lo, hi, color=kw["color"], alpha=0.14, lw=0, zorder=2)
            ax.plot(
                x,
                y,
                **{**kw, "ls": ls, "markerfacecolor": mfc or kw["markerfacecolor"]},
                label=f"{lab[m]}, {'validated sales' if sample == 'validated' else 'all sales'}",
                zorder=3,
            )
    ax.set_ylim(0.5, 1.0)
    ax.yaxis.set_major_formatter(PL.pct_formatter())
    ax.set_ylabel("Coverage")
    PL.nominal_line(ax, 1 - h["alpha"], f"{100 * (1 - h['alpha']):.0f}\\% target", x=10.3)
    ax.set_xlim(0.5, 10.5)
    ax.legend(loc="lower right", ncol=1)
    fs = h["H3"]["flagged_share_by_predicted_decile"]["pooled"]
    share = np.array([c["flagged"]["estimate"] for c in fs])
    lo = np.array([c["flagged"]["ci_nbhd_month"][0] for c in fs])
    hi = np.array([c["flagged"]["ci_nbhd_month"][1] for c in fs])
    axf.bar(x, share, width=0.62, color=PL.GREY_LIGHT, edgecolor="white", lw=1.0, zorder=2)
    axf.errorbar(
        x,
        share,
        yerr=[share - lo, hi - share],
        fmt="none",
        ecolor=PL.INK_SOFT,
        elinewidth=0.7,
        capsize=1.2,
        zorder=3,
    )
    axf.set_ylim(0, max(0.1, float(hi.max()) * 1.15))
    axf.yaxis.set_major_formatter(PL.pct_formatter())
    axf.set_ylabel("Share flagged")
    axf.set_xticks(x)
    axf.set_xlabel("Predicted-price decile (1 = cheapest); test sales pooled 2021--2025")
    PL.save(fig, FIG / "validated_vs_all")


def township_coverage(h: dict[str, Any], s: dict[str, Any]) -> None:
    """Sorted dot plot of township coverage (pooled, validated) for SCP-A and the best
    tier-aware method, with 95% intervals."""
    lab = labels(h)
    best = s["best_tier_aware_method"]
    names = s["township_names"]
    cells = {m: {c["group"]: c for c in s["township"][m]["pooled"]} for m in ("scp_a", best)}
    order = sorted(cells["scp_a"], key=lambda g: cells["scp_a"][g]["coverage"])
    fig, ax = plt.subplots(figsize=(12.0 * CM, 15.5 * CM))
    ypos = np.arange(len(order))
    for m, off in (("scp_a", 0.17), (best, -0.17)):
        kw = PL.method_line_kw(m)
        c = [cells[m][g] for g in order]
        v = np.array([x["coverage"] for x in c])
        lo = np.array([x["coverage_ci"][0] for x in c])
        hi = np.array([x["coverage_ci"][1] for x in c])
        ax.errorbar(
            v,
            ypos + off,
            xerr=[v - lo, hi - v],
            fmt="none",
            ecolor=kw["color"],
            elinewidth=0.8,
            capsize=0,
            zorder=3,
        )
        ax.plot(
            v,
            ypos + off,
            ls="none",
            marker=kw["marker"],
            ms=3.6,
            color=kw["color"],
            markerfacecolor=kw["markerfacecolor"],
            markeredgecolor=kw["color"],
            label=lab[m],
            zorder=4,
        )
    ax.axvline(1 - h["alpha"], color=PL.INK_SOFT, lw=0.8, ls=(0, (4, 3)), zorder=1.5)
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"{names[g]} (N = {num(cells['scp_a'][g]['n'])})" for g in order])
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_xlim(0.6, 1.012)
    ax.xaxis.set_major_formatter(PL.pct_formatter())
    ax.set_xlabel("Coverage of validated test sales, pooled 2021--2025 (95\\% intervals)")
    ax.grid(axis="y", visible=False)
    handles, names_ = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], color=PL.INK_SOFT, lw=0.8, ls=(0, (4, 3))))
    names_.append(f"{100 * (1 - h['alpha']):.0f}\\% target")
    ax.legend(handles, names_, loc="upper left", frameon=True, framealpha=1.0, edgecolor="white")
    PL.save(fig, FIG / "township_coverage")


def miss_direction(h: dict[str, Any], s: dict[str, Any]) -> None:
    """For each decile, stacked shares below, inside and above the interval, for repeat sales
    (a validated sale of the home in the training window) and the other sales; SCP-A and the
    best tier-aware method."""
    lab = labels(h)
    rep = s["miss_direction_by_decile_and_repeat_pooled"]
    methods = list(rep["methods"])
    fig, axes = plt.subplots(1, len(methods), figsize=(16.5 * CM, 7.2 * CM), sharey=True)
    w = 0.38
    for ax, m in zip(np.atleast_1d(axes), methods, strict=True):
        rows = rep["methods"][m]
        x = np.array([r["decile"] for r in rows], dtype=float)
        for key, off, hatch in (("other", -w / 2 - 0.02, None), ("repeat", w / 2 + 0.02, "////")):
            below = np.array([r[key]["below"]["estimate"] for r in rows])
            inside = np.array([r[key]["inside"]["estimate"] for r in rows])
            above = np.array([r[key]["above"]["estimate"] for r in rows])
            common = {"width": w, "edgecolor": "white", "lw": 0.6, "zorder": 2}
            ax.bar(x + off, below, color=PL.BELOW, **common)
            ax.bar(x + off, inside, bottom=below, color=PL.INSIDE, **common)
            ax.bar(x + off, above, bottom=below + inside, color=PL.ABOVE, **common)
            if hatch:
                ax.bar(
                    x + off,
                    np.ones_like(x),
                    color="none",
                    hatch=hatch,
                    edgecolor="white",
                    lw=0,
                    zorder=2.5,
                    width=w,
                )
        ax.set_title(lab[m], fontsize=PL.SMALL, pad=3)
        ax.set_xticks(x)
        ax.set_ylim(0, 1)
        ax.grid(axis="x", visible=False)
        ax.yaxis.set_major_formatter(PL.pct_formatter())
        ax.set_xlabel("Predicted-price decile (1 = cheapest)")
    np.atleast_1d(axes)[0].set_ylabel("Share of validated test sales")
    handles = [
        Patch(color=PL.ABOVE, label="Above the interval (under-valued)"),
        Patch(color=PL.INSIDE, label="Inside"),
        Patch(color=PL.BELOW, label="Below the interval (over-valued)"),
        Patch(
            facecolor="white",
            edgecolor=PL.GREY,
            lw=0.6,
            label="Left bar: the home has no validated sale in the training window",
        ),
        Patch(
            facecolor=PL.GREY_LIGHT,
            hatch="////",
            edgecolor=PL.GREY,
            lw=0.6,
            label="Right bar, hatched: it has one (a repeat sale)",
        ),
    ]
    fig.legend(
        handles=handles, loc="outside upper center", ncol=2, handlelength=1.4, columnspacing=2.0
    )
    PL.save(fig, FIG / "miss_direction")


def income_quintile(h: dict[str, Any], g: dict[str, Any]) -> None:
    """Coverage and median relative width by tract income quintile (ACS 2019 vintage), pooled,
    validated sales, for SCP-A and the best tier-aware method."""
    lab = labels(h)
    best = h["H2"]["best_tier_aware_method"]
    fig, (ax, axw) = plt.subplots(1, 2, figsize=(14.0 * CM, 6.4 * CM))
    for m, off in (("scp_a", -0.12), (best, 0.12)):
        kw = PL.method_line_kw(m)
        cells = [
            c
            for c in g["methods"][m]["validated"]["income"]["pooled"]
            if c["group"].startswith("quintile")
        ]
        x = np.arange(1, len(cells) + 1) + off
        v = np.array([c["coverage"] for c in cells])
        lo = np.array([c["coverage_ci"][0] for c in cells])
        hi = np.array([c["coverage_ci"][1] for c in cells])
        ax.errorbar(
            x, v, yerr=[v - lo, hi - v], fmt="none", ecolor=kw["color"], elinewidth=0.8, zorder=3
        )
        ax.plot(
            x,
            v,
            ls="none",
            marker=kw["marker"],
            color=kw["color"],
            markerfacecolor=kw["markerfacecolor"],
            markeredgecolor=kw["color"],
            label=lab[m],
            zorder=4,
        )
        axw.bar(
            x,
            [c["median_rel_width"] for c in cells],
            width=0.22,
            color=kw["color"],
            alpha=0.9,
            label=lab[m],
            zorder=2,
        )
    for a in (ax, axw):
        a.set_xticks(range(1, 6))
        a.set_xlabel("Tract income quintile (1 = lowest)")
        a.yaxis.set_major_formatter(PL.pct_formatter())
    ax.set_xlim(0.5, 5.5)
    PL.nominal_line(ax, 1 - h["alpha"], None)
    ax.text(
        0.58,
        1 - h["alpha"] + 0.004,
        f"{100 * (1 - h['alpha']):.0f}\\% target",
        ha="left",
        va="bottom",
        fontsize=PL.TINY,
        color=PL.INK_SOFT,
    )
    ax.set_ylim(0.6, 1.0)
    ax.set_ylabel("Coverage")
    ax.text(
        3.0,
        0.63,
        "95\\% intervals are smaller than the markers",
        ha="center",
        va="center",
        fontsize=PL.TINY,
        color=PL.GREY,
    )
    handles, names_ = ax.get_legend_handles_labels()
    fig.legend(handles, names_, loc="outside upper center", ncol=2)
    axw.set_ylabel("Median interval width\n(\\% of predicted price)")
    axw.grid(axis="x", visible=False)
    PL.save(fig, FIG / "income_quintile")


def main() -> int:
    PL.use_style()
    FIG.mkdir(exist_ok=True)
    h = load("headline.json")
    b = load("bootstrap_ci.json")
    s = load("secondary.json")
    g = load("coverage_grid.json")
    d = load("data_2026.json")
    pm = load("point_metrics.json")
    panel_b(h, b)
    panel_c(h)
    (FIG / "overview_numbers.tex").write_text(overview_numbers_tex(h, d, pm))
    build_overview()
    coverage_by_year(h, b)
    validated_vs_all(h, b)
    township_coverage(h, s)
    miss_direction(h, s)
    income_quintile(h, g)
    for p in sorted(FIG.glob("*")):
        print(f"wrote {p.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
