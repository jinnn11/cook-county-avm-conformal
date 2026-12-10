/*
 * Demo for cook-county-avm-conformal: two tabs over aggregates and synthetic profiles.
 *
 * Tab 1 (coverage explorer) reads data/coverage.json, tab 2 (typical-home intervals) reads
 * data/profiles.json; both are written by scripts/07_export_demo.py from results/*.json and
 * hold no sale records. The view functions below are pure, so tests/demo_views.js can run
 * them in Node and compare what the page would show with a Python recomputation.
 */
(function (root, factory) {
  "use strict";
  const api = factory();
  if (typeof module === "object" && module.exports) {
    module.exports = api;
  } else {
    root.AvmDemo = api;
  }
  if (typeof document !== "undefined") {
    document.addEventListener("DOMContentLoaded", function () {
      api.start();
    });
  }
})(typeof self !== "undefined" ? self : this, function () {
  "use strict";

  const DATA_FILES = {
    coverage: "data/coverage.json",
    profiles: "data/profiles.json",
  };

  const PERIOD_LABELS = { pooled: "Pooled 2021–2025" };
  const SIZE_LABELS = {
    smaller: "Smaller (25th percentile of building area)",
    typical: "Typical (median building area)",
    larger: "Larger (75th percentile of building area)",
  };
  const AGE_LABELS = {
    older: "Older (25th percentile of year built)",
    typical: "Typical (median year built)",
    newer: "Newer (75th percentile of year built)",
  };
  // Method colours match the repository's figures: SCP blue, MCP-dec orange, CQR-B aqua.
  const METHOD_COLOURS = {
    scp_a: "--blue",
    scp_b: "--blue-light",
    cqr_b: "--aqua",
    mcp_dec: "--orange",
    aci_dec: "--grey",
    tcp: "--grey",
    ncp_b: "--grey",
    mcqr_dec: "--grey",
  };

  // ------------------------------------------------------------------ formatting

  function fmtPct(x, digits) {
    const d = digits === undefined ? 1 : digits;
    return (100 * x).toFixed(d) + "%";
  }

  function fmtInt(n) {
    return String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  }

  // dollars to the nearest thousand
  function fmtDollars(x) {
    return "$" + fmtInt(Math.round(x / 1000) * 1000);
  }

  function periodLabel(p) {
    return PERIOD_LABELS[p] || p;
  }

  // ------------------------------------------------------------- tab 1: coverage

  function coverageView(cov, method, period, grouping) {
    const cell = cov.cells[method][period][grouping];
    const target = 1 - cov.alpha;
    const rows = cell.rows
      .filter(function (r) {
        return r.n >= cov.min_n;
      })
      .map(function (r) {
        return {
          group: r.group,
          n: r.n,
          coverage: r.coverage,
          lo: r.ci[0],
          hi: r.ci[1],
          below: r.below,
          above: r.above,
          width: r.width,
          text: {
            n: fmtInt(r.n),
            coverage: fmtPct(r.coverage),
            ci: "[" + fmtPct(r.ci[0]) + ", " + fmtPct(r.ci[1]) + "]",
            below: fmtPct(r.below),
            above: fmtPct(r.above),
            width: fmtPct(r.width, 0),
          },
        };
      });
    const short = rows.filter(function (r) {
      return r.hi < target;
    });
    return {
      rows: rows,
      hidden: cell.hidden,
      target: target,
      belowTarget: short.length,
      summary:
        rows.length +
        " groups shown" +
        (cell.hidden ? ", " + cell.hidden + " hidden (fewer than " + fmtInt(cov.min_n) + " test sales)" : "") +
        ". " +
        short.length +
        " of " +
        rows.length +
        " are below the " +
        fmtPct(target, 0) +
        " target even at the upper end of their 95% interval.",
    };
  }

  // ------------------------------------------------------------- tab 2: profiles

  // A method's interval in log price, by the rule recorded in profiles.json
  function intervalLog(method, pred, cal, decile) {
    const centre = method.centre === "a" ? pred.a : pred.b;
    const qlo = Math.min(pred.q05, pred.q95);
    const qhi = Math.max(pred.q05, pred.q95);
    switch (method.rule) {
      case "symmetric":
        return [centre - cal.q, centre + cal.q];
      case "normalized":
        return [centre - cal.q * pred.sigma, centre + cal.q * pred.sigma];
      case "cqr":
        return [qlo - cal.q, qhi + cal.q];
      case "by_decile":
        return [centre - cal.q_by_decile[decile - 1], centre + cal.q_by_decile[decile - 1]];
      case "cqr_by_decile":
        return [qlo - cal.q_by_decile[decile - 1], qhi + cal.q_by_decile[decile - 1]];
      default:
        throw new Error("unknown interval rule " + method.rule);
    }
  }

  function profileView(prof, township, size, age) {
    const p = prof.profiles.find(function (r) {
      return r.township === township && r.size === size && r.age === age;
    });
    if (!p) {
      throw new Error("no profile for " + township + "/" + size + "/" + age);
    }
    const rows = prof.methods.map(function (m) {
      const b = intervalLog(m, p.pred, prof.calibration[m.key], p.decile);
      const lower = Math.exp(b[0]);
      const upper = Math.exp(b[1]);
      const centre = Math.exp(m.centre === "a" ? p.pred.a : p.pred.b);
      const width = (upper - lower) / centre;
      return {
        key: m.key,
        label: m.label,
        lower: lower,
        upper: upper,
        centre: centre,
        width: width,
        text: {
          lower: fmtDollars(lower),
          upper: fmtDollars(upper),
          width: fmtPct(width, 0),
        },
      };
    });
    return {
      bldgSf: p.bldg_sf,
      yearBuilt: p.year_built,
      decile: p.decile,
      pointA: Math.exp(p.pred.a),
      pointB: Math.exp(p.pred.b),
      rows: rows,
      text: {
        bldgSf: fmtInt(p.bldg_sf) + " sq ft",
        yearBuilt: String(p.year_built),
        pointA: fmtDollars(Math.exp(p.pred.a)),
        pointB: fmtDollars(Math.exp(p.pred.b)),
      },
    };
  }

  // ------------------------------------------------------------------- browser

  function cssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  // CI whiskers, the target line and interval centres, drawn after the bars
  const marksPlugin = {
    id: "avmMarks",
    afterDatasetsDraw: function (chart, _args, opts) {
      if (!opts || !opts.enabled) {
        return;
      }
      const ctx = chart.ctx;
      const area = chart.chartArea;
      const horizontal = chart.options.indexAxis === "y";
      const scale = horizontal ? chart.scales.x : chart.scales.y;
      const meta = chart.getDatasetMeta(0);
      ctx.save();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = opts.color;
      (opts.ranges || []).forEach(function (r, i) {
        const el = meta.data[i];
        if (!el || !r) {
          return;
        }
        const a = scale.getPixelForValue(r[0]);
        const b = scale.getPixelForValue(r[1]);
        const c = horizontal ? el.y : el.x;
        const cap = 4;
        ctx.beginPath();
        if (horizontal) {
          ctx.moveTo(a, c);
          ctx.lineTo(b, c);
          ctx.moveTo(a, c - cap);
          ctx.lineTo(a, c + cap);
          ctx.moveTo(b, c - cap);
          ctx.lineTo(b, c + cap);
        } else {
          ctx.moveTo(c, a);
          ctx.lineTo(c, b);
          ctx.moveTo(c - cap, a);
          ctx.lineTo(c + cap, a);
          ctx.moveTo(c - cap, b);
          ctx.lineTo(c + cap, b);
        }
        ctx.stroke();
      });
      (opts.centres || []).forEach(function (v, i) {
        const el = meta.data[i];
        if (!el || v === null) {
          return;
        }
        const x = scale.getPixelForValue(v);
        const h = (el.height || 12) / 2 + 3;
        ctx.beginPath();
        ctx.moveTo(x, el.y - h);
        ctx.lineTo(x, el.y + h);
        ctx.stroke();
      });
      if (opts.target !== undefined && opts.target !== null) {
        const t = scale.getPixelForValue(opts.target);
        ctx.strokeStyle = opts.targetColor;
        ctx.fillStyle = opts.targetColor;
        ctx.lineWidth = 1;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        if (horizontal) {
          ctx.moveTo(t, area.top);
          ctx.lineTo(t, area.bottom);
        } else {
          ctx.moveTo(area.left, t);
          ctx.lineTo(area.right, t);
        }
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.font = "12px " + cssVar("--font");
        if (horizontal) {
          ctx.textAlign = "right";
          ctx.fillText(opts.targetLabel, t - 4, area.top + 12);
        } else {
          ctx.textAlign = "right";
          ctx.fillText(opts.targetLabel, area.right - 4, t - 5);
        }
      }
      ctx.restore();
    },
  };

  const charts = {};

  function draw(id, config) {
    if (charts[id]) {
      charts[id].destroy();
    }
    charts[id] = new window.Chart(document.getElementById(id), config);
  }

  function axisStyle() {
    return {
      grid: { color: cssVar("--grid") },
      border: { color: cssVar("--axis") },
      ticks: { color: cssVar("--ink-soft"), font: { family: cssVar("--font"), size: 12 } },
    };
  }

  function pctAxis(min, max, title) {
    const s = axisStyle();
    s.min = min;
    s.max = max;
    s.ticks.callback = function (v) {
      return fmtPct(v, 0);
    };
    s.title = { display: true, text: title, color: cssVar("--ink"), font: { family: cssVar("--font"), size: 13 } };
    return s;
  }

  function fillTable(tbody, rows, cells) {
    tbody.replaceChildren();
    rows.forEach(function (r) {
      const tr = document.createElement("tr");
      cells(r).forEach(function (value, i) {
        const td = document.createElement(i === 0 ? "th" : "td");
        if (i === 0) {
          td.scope = "row";
        }
        td.textContent = value;
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
  }

  function option(select, value, label) {
    const o = document.createElement("option");
    o.value = value;
    o.textContent = label;
    select.appendChild(o);
  }

  function renderCoverage(cov) {
    const method = document.getElementById("cov-method").value;
    const period = document.getElementById("cov-period").value;
    const grouping = document.getElementById("cov-grouping").value;
    const v = coverageView(cov, method, period, grouping);
    const label = cov.methods.find(function (m) {
      return m.key === method;
    }).label;
    const groupingLabel = cov.groupings.find(function (g) {
      return g.key === grouping;
    }).label;
    document.getElementById("cov-summary").textContent =
      label + ", " + periodLabel(period).toLowerCase() + ", by " + groupingLabel.toLowerCase() + ": " + v.summary;

    const horizontal = v.rows.length > 12;
    const height = horizontal ? Math.max(320, 22 * v.rows.length + 80) : 340;
    document.getElementById("cov-chart-box").style.height = height + "px";
    document.getElementById("miss-chart-box").style.height = height + "px";
    const labels = v.rows.map(function (r) {
      return r.group;
    });
    const colour = cssVar(METHOD_COLOURS[method]);
    const lowest = Math.min.apply(
      null,
      v.rows.map(function (r) {
        return r.lo;
      }).concat([v.target])
    );
    const tooltip = {
      callbacks: {
        label: function (ctx) {
          const r = v.rows[ctx.dataIndex];
          return "Coverage " + r.text.coverage + " " + r.text.ci + ", N = " + r.text.n;
        },
      },
    };
    draw("cov-chart", {
      type: "bar",
      data: {
        labels: labels,
        datasets: [
          {
            label: "Coverage",
            data: v.rows.map(function (r) {
              return r.coverage;
            }),
            backgroundColor: colour,
            borderRadius: 3,
            maxBarThickness: 36,
          },
        ],
      },
      options: {
        indexAxis: horizontal ? "y" : "x",
        maintainAspectRatio: false,
        animation: false,
        scales: horizontal
          ? { x: pctAxis(Math.min(0.5, Math.floor(lowest * 10) / 10), 1, "Coverage of validated test sales"), y: axisStyle() }
          : { y: pctAxis(Math.min(0.5, Math.floor(lowest * 10) / 10), 1, "Coverage of validated test sales"), x: axisStyle() },
        plugins: {
          legend: { display: false },
          tooltip: tooltip,
          avmMarks: {
            enabled: true,
            ranges: v.rows.map(function (r) {
              return [r.lo, r.hi];
            }),
            color: cssVar("--ink"),
            target: v.target,
            targetColor: cssVar("--ink-soft"),
            targetLabel: fmtPct(v.target, 0) + " target",
          },
        },
      },
    });
    const missMax = Math.max.apply(
      null,
      v.rows.map(function (r) {
        return r.below + r.above;
      }).concat([0.2])
    );
    const missAxis = pctAxis(0, Math.ceil(missMax * 10) / 10, "Share of sales outside the interval");
    draw("miss-chart", {
      type: "bar",
      data: {
        labels: labels,
        datasets: [
          {
            label: "Below the interval (over-valued)",
            data: v.rows.map(function (r) {
              return r.below;
            }),
            backgroundColor: cssVar("--orange"),
            borderColor: cssVar("--surface"),
            borderWidth: 1,
            maxBarThickness: 36,
          },
          {
            label: "Above the interval (under-valued)",
            data: v.rows.map(function (r) {
              return r.above;
            }),
            backgroundColor: cssVar("--blue"),
            borderColor: cssVar("--surface"),
            borderWidth: 1,
            maxBarThickness: 36,
          },
        ],
      },
      options: {
        indexAxis: horizontal ? "y" : "x",
        maintainAspectRatio: false,
        animation: false,
        scales: horizontal
          ? { x: Object.assign(missAxis, { stacked: true }), y: Object.assign(axisStyle(), { stacked: true }) }
          : { y: Object.assign(missAxis, { stacked: true }), x: Object.assign(axisStyle(), { stacked: true }) },
        plugins: {
          legend: { labels: { color: cssVar("--ink"), font: { family: cssVar("--font"), size: 12 } } },
          tooltip: {
            callbacks: {
              label: function (ctx) {
                return ctx.dataset.label + ": " + fmtPct(ctx.parsed[horizontal ? "x" : "y"]);
              },
            },
          },
        },
      },
    });
    fillTable(document.getElementById("cov-table-body"), v.rows, function (r) {
      return [r.group, r.text.n, r.text.coverage, r.text.ci, r.text.below, r.text.above, r.text.width];
    });
  }

  function renderProfile(prof) {
    const twp = document.getElementById("prof-township").value;
    const size = document.getElementById("prof-size").value;
    const age = document.getElementById("prof-age").value;
    const v = profileView(prof, twp, size, age);
    const name = prof.townships.find(function (t) {
      return t.code === twp;
    }).name;
    document.getElementById("prof-summary").textContent =
      "Synthetic profile in " +
      name +
      ": " +
      v.text.bldgSf +
      ", built " +
      v.text.yearBuilt +
      ", valued as a sale on " +
      prof.valuation_date +
      ". Point estimate " +
      v.text.pointB +
      " (arm B model; arm A model " +
      v.text.pointA +
      "), predicted-price decile " +
      v.decile +
      " of 10.";
    const rows = v.rows;
    const lo = Math.min.apply(
      null,
      rows.map(function (r) {
        return r.lower;
      })
    );
    const hi = Math.max.apply(
      null,
      rows.map(function (r) {
        return r.upper;
      })
    );
    const dollars = axisStyle();
    dollars.min = Math.max(0, Math.floor(lo / 50000) * 50000);
    dollars.max = Math.ceil(hi / 50000) * 50000;
    dollars.ticks.callback = function (x) {
      return fmtDollars(x);
    };
    dollars.title = {
      display: true,
      text: "90% interval for the sale price (dollars)",
      color: cssVar("--ink"),
      font: { family: cssVar("--font"), size: 13 },
    };
    draw("prof-chart", {
      type: "bar",
      data: {
        labels: rows.map(function (r) {
          return r.label;
        }),
        datasets: [
          {
            label: "90% interval",
            data: rows.map(function (r) {
              return [r.lower, r.upper];
            }),
            backgroundColor: rows.map(function (r) {
              return cssVar(METHOD_COLOURS[r.key]);
            }),
            borderRadius: 3,
            borderSkipped: false,
            maxBarThickness: 22,
          },
        ],
      },
      options: {
        indexAxis: "y",
        maintainAspectRatio: false,
        animation: false,
        scales: { x: dollars, y: axisStyle() },
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: function (ctx) {
                const r = rows[ctx.dataIndex];
                return r.text.lower + " to " + r.text.upper + " (width " + r.text.width + " of its estimate)";
              },
            },
          },
          avmMarks: {
            enabled: true,
            centres: rows.map(function (r) {
              return r.centre;
            }),
            color: cssVar("--ink"),
          },
        },
      },
    });
    fillTable(document.getElementById("prof-table-body"), rows, function (r) {
      return [r.label, r.text.lower, r.text.upper, r.text.width];
    });
  }

  function showTab(name) {
    ["coverage", "typical"].forEach(function (t) {
      const on = t === name;
      document.getElementById("tab-" + t).setAttribute("aria-selected", on ? "true" : "false");
      document.getElementById("panel-" + t).hidden = !on;
    });
  }

  function start() {
    window.Chart.register(marksPlugin);
    Promise.all(
      [DATA_FILES.coverage, DATA_FILES.profiles].map(function (f) {
        return fetch(f).then(function (r) {
          if (!r.ok) {
            throw new Error(f + ": HTTP " + r.status);
          }
          return r.json();
        });
      })
    )
      .then(function (data) {
        const cov = data[0];
        const prof = data[1];
        const m = document.getElementById("cov-method");
        cov.methods.forEach(function (x) {
          option(m, x.key, x.label);
        });
        const p = document.getElementById("cov-period");
        cov.periods.forEach(function (x) {
          option(p, x, periodLabel(x));
        });
        const g = document.getElementById("cov-grouping");
        cov.groupings.forEach(function (x) {
          option(g, x.key, x.label);
        });
        [m, p, g].forEach(function (el) {
          el.addEventListener("change", function () {
            renderCoverage(cov);
          });
        });
        const t = document.getElementById("prof-township");
        prof.townships.forEach(function (x) {
          option(t, x.code, x.name);
        });
        const s = document.getElementById("prof-size");
        prof.size_bands.forEach(function (x) {
          option(s, x.key, SIZE_LABELS[x.key]);
        });
        const a = document.getElementById("prof-age");
        prof.age_bands.forEach(function (x) {
          option(a, x.key, AGE_LABELS[x.key]);
        });
        s.value = "typical";
        a.value = "typical";
        [t, s, a].forEach(function (el) {
          el.addEventListener("change", function () {
            renderProfile(prof);
          });
        });
        document.getElementById("tab-coverage").addEventListener("click", function () {
          showTab("coverage");
          history.replaceState(null, "", "#coverage");
        });
        document.getElementById("tab-typical").addEventListener("click", function () {
          showTab("typical");
          history.replaceState(null, "", "#typical");
          renderProfile(prof);
        });
        showTab(location.hash === "#typical" ? "typical" : "coverage");
        renderCoverage(cov);
        renderProfile(prof);
      })
      .catch(function (err) {
        document.getElementById("load-error").hidden = false;
        document.getElementById("load-error").textContent = "Could not load the demo data: " + err.message;
      });
  }

  return {
    DATA_FILES: DATA_FILES,
    fmtPct: fmtPct,
    fmtInt: fmtInt,
    fmtDollars: fmtDollars,
    coverageView: coverageView,
    intervalLog: intervalLog,
    profileView: profileView,
    start: start,
  };
});
