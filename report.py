"""Step 6: tables for the paper and figures for the presentation.

Reads data/final/panel.parquet and output/did_results.csv and writes

  output/tables/table1_summary.{tex,csv,md}   baseline descriptive statistics
  output/tables/table2_results.{tex,csv,md}   main DiD results
  output/figures/fig1_data_summary.png        N, mean, SD, min, max + sample construction
  output/figures/fig2_distributions.png       distribution of the two outcomes
  output/figures/fig3_regression_table.png    equations, coefficients, every symbol labeled
  output/figures/fig4_parallel_trends.png     raw pre-trends + formal pre-entry test
  output/figures/fig5_effect.png              event study with the average effect

Run:  python run.py --steps report
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

import config as C
import did_np

TAB = C.OUTPUT / "tables"
FIG = C.OUTPUT / "figures"

# palette (categorical slots 1 and 2, chart chrome)
S1, S2 = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

LABELS = {"log_credit": "Log bank credit", "log_savings": "Log savings deposits"}


# ================================================================ helpers
def stars(p: float) -> str:
    return "***" if p < 0.01 else "**" if p < 0.05 else "*" if p < 0.10 else ""


def pct(b: float) -> float:
    return 100 * (np.exp(b) - 1)


def tex_escape(s: str) -> str:
    return (str(s).replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("%", r"\%")
            .replace("$", r"\$").replace("#", r"\#").replace("_", r"\_"))


def write_table(df: pd.DataFrame, name: str, caption: str, notes: str, label: str):
    TAB.mkdir(parents=True, exist_ok=True)
    df.rename(index=lambda i: "" if str(i).startswith("---") else i).to_csv(TAB / f"{name}.csv")
    # markdown
    cols = [df.index.name or ""] + list(df.columns)
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        if str(idx).startswith("---"):
            continue
        md.append("| " + " | ".join([str(idx)] + [str(v) for v in row]) + " |")
    md += ["", notes]
    (TAB / f"{name}.md").write_text("\n".join(md), encoding="utf-8")
    # latex (booktabs)
    align = "l" + "c" * len(df.columns)
    lines = [r"\begin{table}[htbp]", r"\centering", rf"\caption{{{tex_escape(caption)}}}",
             rf"\label{{{label}}}", rf"\begin{{tabular}}{{{align}}}", r"\toprule",
             " & ".join([""] + [tex_escape(c) for c in df.columns]) + r" \\", r"\midrule"]
    for idx, row in df.iterrows():
        if str(idx).startswith("---"):
            lines.append(r"\midrule")
            continue
        cells = [tex_escape(idx)] + [re.sub(r"(\*+)$", r"$^{\1}$", tex_escape(v)) for v in row]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              rf"\par\vspace{{4pt}}\begin{{minipage}}{{0.95\linewidth}}\footnotesize {tex_escape(notes)}\end{{minipage}}",
              r"\end{table}"]
    (TAB / f"{name}.tex").write_text("\n".join(lines), encoding="utf-8")


# ================================================================ table 1
def table1(panel: pd.DataFrame) -> pd.DataFrame:
    s = panel[panel["did_sample"] & (panel["t"] == 1)].copy()
    s["group"] = np.where(s["g"] > 0, "Treated", "Never treated")
    for v in ("credit", "savings", "rural_credit"):
        s[f"{v}_m"] = s[v] / 1e6
    rows = [("Bank credit (R$ million)", "credit_m", 1), ("Savings deposits (R$ million)", "savings_m", 1),
            ("Rural credit (R$ million)", "rural_credit_m", 1), ("Number of banks", "n_banks", 2),
            ("Number of bank branches", "n_branches", 2), ("Log bank credit", "log_credit", 2),
            ("Log savings deposits", "log_savings", 2)]
    tr, nv = s[s["group"] == "Treated"], s[s["group"] == "Never treated"]
    out = {}
    for lab, col, dp in rows:
        a, b = tr[col].dropna(), nv[col].dropna()
        diff = a.mean() - b.mean()
        se = np.sqrt(a.var() / len(a) + b.var() / len(b))
        dfree = max(min(len(a), len(b)) - 1, 1)
        p = 2 * did_np._t_sf(abs(diff / se), dfree) if se > 0 else 1.0
        out[lab] = [f"{a.mean():,.{dp}f}", f"({a.std():,.{dp}f})", f"{b.mean():,.{dp}f}",
                    f"({b.std():,.{dp}f})", f"{diff:,.{dp}f}{stars(p)}"]
    t1 = pd.DataFrame.from_dict(out, orient="index",
                                columns=["Treated mean", "Treated SD", "Never treated mean",
                                         "Never treated SD", "Difference"])
    t1.loc["Municipalities"] = [f"{len(tr):,}", "", f"{len(nv):,}", "", ""]
    t1.index.name = "January 2017"
    return t1


# ================================================================ table 2
def table2(panel: pd.DataFrame, res: pd.DataFrame) -> pd.DataFrame:
    d = panel[panel["did_sample"]]
    cols, data = [], {}
    order = [("log_credit", "TWFE"), ("log_credit", "did2s"), ("log_savings", "TWFE"), ("log_savings", "did2s")]
    for i, (y, est) in enumerate(order, start=1):
        r = res[(res["model"] == f"{y} | {est} static") & (res["Coefficient"].astype(str) == "post")].iloc[0]
        b, se, p = r["Estimate"], r["Std. Error"], r["Pr(>|t|)"]
        dd = d.dropna(subset=[y])
        col = f"({i}) {LABELS[y].replace('Log ', '')}"
        cols.append(col)
        data[col] = {
            "Cooperative entry": f"{b:.4f}{stars(p)}",
            " ": f"({se:.4f})",
            "Implied % change": f"{pct(b):.1f}%",
            "--- 1": "",
            "Estimator": est,
            "Municipality FE": "Yes",
            "Month FE": "Yes",
            "Observations": f"{len(dd):,}",
            "Municipalities": f"{dd['muni'].nunique():,}",
            "Treated municipalities": f"{dd.loc[dd['g'] > 0, 'muni'].nunique():,}",
        }
    t2 = pd.DataFrame(data)[cols]
    t2.index.name = "Dependent variable"
    return t2


# ================================================================ figures
def _setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"] = next((f for f in ("Segoe UI", "Helvetica", "Arial", "DejaVu Sans") if f in have),
                                       "sans-serif")
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    FIG.mkdir(parents=True, exist_ok=True)
    return plt


def _style(ax, ylabel=None, xlabel=None):
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    for s_ in ("left", "bottom"):
        ax.spines[s_].set_color(AXIS)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=11)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=11)
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=11)


def _title(fig, title, subtitle, y=0.965):
    fig.text(0.02, y, title, fontsize=16, color=INK, weight="bold", va="top")
    fig.text(0.02, y - 0.06, subtitle, fontsize=11.5, color=INK2, va="top")


def _table(ax, header, rows, widths, aligns, row_h=1.0, size=12, bold_first=True, top=0.97):
    """Draw a clean table inside an axes (axis off). rows: list of lists of str.
    A row whose first cell starts with '#' is drawn as a section label."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    xs = np.cumsum([0] + widths[:-1])
    n_lines = 1 + sum(row_h * (max(str(c).count("\n") for c in r) + 1) if not r[0].startswith("#") else 0.9
                      for r in rows)
    unit = (top - 0.02) / max(n_lines, 1)
    y = top

    def put(x, w, txt, al, yy, **kw):
        xx = x + 0.008 if al == "left" else x + w - 0.008 if al == "right" else x + w / 2
        ax.text(xx, yy, txt, ha=al, va="center", fontsize=size, **kw)

    ax.plot([0, 1], [y, y], color=INK, lw=1.2)
    for x, w, h, al in zip(xs, widths, header, aligns):
        put(x, w, h, al, y - unit / 2, color=INK2, weight="bold")
    y -= unit
    ax.plot([0, 1], [y, y], color=INK, lw=0.8)
    for r in rows:
        if r[0].startswith("#"):
            hh = unit * 0.9
            ax.text(0.008, y - hh / 2, r[0][1:], ha="left", va="center", fontsize=size - 0.5,
                    color=INK2, style="italic")
            y -= hh
            continue
        hh = unit * row_h * (max(str(c).count("\n") for c in r) + 1)
        for k, (x, w, c, al) in enumerate(zip(xs, widths, r, aligns)):
            put(x, w, c, al, y - hh / 2, color=INK, weight="bold" if (k == 0 and bold_first) else "normal",
                linespacing=1.5)
        y -= hh
        ax.plot([0, 1], [y, y], color=GRID, lw=0.8)
    ax.plot([0, 1], [y, y], color=INK, lw=1.2)
    return y


def _fmt(v, dp):
    if pd.isna(v):
        return ""
    return f"{v:,.{dp}f}"


def fig_data_summary(plt, panel):
    """Figure 1: descriptive statistics + sample construction."""
    d = panel[panel["did_sample"]].copy()
    for v in ("credit", "savings", "rural_credit"):
        d[f"{v}_m"] = d[v] / 1e6
    spec = [("Bank credit (R$ million)", "credit_m", 1), ("Savings deposits (R$ million)", "savings_m", 1),
            ("Rural credit (R$ million)", "rural_credit_m", 1), ("Log bank credit", "log_credit", 2),
            ("Log savings deposits", "log_savings", 2), ("Number of banks", "n_banks", 1),
            ("Number of bank branches", "n_branches", 1), ("Cooperative service points", "coop_pa", 1),
            ("Cooperative entry (0/1)", "post", 2)]
    rows = []
    for lab, col, dp in spec:
        x = d[col].dropna()
        rows.append([lab, f"{len(x):,}", _fmt(x.mean(), dp), _fmt(x.std(), dp), _fmt(x.min(), dp), _fmt(x.max(), dp)])

    mt = panel.drop_duplicates("muni")
    n_all = len(mt)
    n_always = int(mt["always_treated"].sum())
    n_unbal = int((~mt["always_treated"] & ~mt["balanced"]).sum())
    s = mt[mt["did_sample"]]
    n_tr, n_nv = int((s["g"] > 0).sum()), int((s["g"] == 0).sum())

    fig = plt.figure(figsize=(13.33, 7.5))
    _title(fig, "The data",
           f"Estimation sample: {len(s):,} municipalities x {panel['t'].nunique()} months "
           f"(Jan 2017 to Dec 2023), one observation per municipality and month")
    ax = fig.add_axes([0.03, 0.30, 0.94, 0.56])
    _table(ax, ["Variable", "N", "Mean", "SD", "Min", "Max"], rows,
           [0.36, 0.13, 0.13, 0.13, 0.12, 0.13], ["left", "right", "right", "right", "right", "right"], size=12.5)
    ax2 = fig.add_axes([0.03, 0.03, 0.94, 0.24])
    steps = [["Municipalities with bank data (ESTBAN)", f"{n_all:,}", ""],
             ["minus: already had a cooperative in Jan 2017", f"-{n_always:,}", "no untreated months to compare"],
             ["minus: bank credit missing or zero in some month", f"-{n_unbal:,}" if n_unbal else "0", "log outcome undefined"],
             ["Estimation sample", f"{len(s):,}", f"{n_tr:,} treated (cooperative arrives 2017-2023), "
                                                    f"{n_nv:,} never treated"]]
    _table(ax2, ["Sample construction", "Municipalities", "Note"], steps, [0.42, 0.16, 0.42],
           ["left", "right", "left"], size=12, bold_first=False)
    fig.savefig(FIG / "fig1_data_summary.png", dpi=200)
    plt.close(fig)


def fig_distributions(plt, panel):
    """Figure 2: distribution of the two outcomes (range, mean, SD)."""
    d = panel[panel["did_sample"]]
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 6.2))
    for ax, (y, lab) in zip(axes, (("log_credit", "Log bank credit"), ("log_savings", "Log savings deposits"))):
        x = d[y].dropna()
        m, sd = x.mean(), x.std()
        ax.axvspan(m - sd, m + sd, color=S1, alpha=0.08, lw=0)
        ax.hist(x, bins=60, color=S1, edgecolor="white", linewidth=0.6)
        ax.axvline(m, color=INK, lw=1.5)
        top = ax.get_ylim()[1]
        ax.text(m, top * 1.02, f"mean {m:.2f}", ha="center", va="bottom", color=INK, fontsize=11)
        ax.text(m + sd, top * 0.93, f"  +1 SD ({sd:.2f})", ha="left", color=INK2, fontsize=10)
        ax.text(x.min(), top * 0.5, f"min\n{x.min():.1f}", ha="left", color=INK2, fontsize=10)
        ax.text(x.max(), top * 0.5, f"max\n{x.max():.1f}", ha="right", color=INK2, fontsize=10)
        ax.set_ylim(0, top * 1.12)
        _style(ax, ylabel="Municipality-months" if y == "log_credit" else None, xlabel=lab)
        ax.set_title(f"{lab}   (N = {len(x):,})", loc="left", color=INK, fontsize=12.5)
    fig.subplots_adjust(top=0.78, bottom=0.12, left=0.07, right=0.98, wspace=0.15)
    _title(fig, "Outcome distributions",
           "Estimation sample, all municipality-months; shaded band = mean +/- 1 SD. "
           "In logs, a difference of 0.1 is about 10%")
    fig.savefig(FIG / "fig2_distributions.png", dpi=200)
    plt.close(fig)


def fig_regression_table(plt, panel, res):
    """Figure 3: regression equations with coefficients, every symbol labeled."""
    d = panel[panel["did_sample"]]
    eq_twfe = r"$y_{mt} = \alpha_m + \lambda_t + \beta\, Coop_{mt} + \varepsilon_{mt}$"
    eq_s1 = r"Stage 1:  $y_{mt} = \alpha_m + \lambda_t + u_{mt}$   (rows with $Coop_{mt}=0$)"
    eq_s2 = r"Stage 2:  $\tilde{y}_{mt} = \beta\, Coop_{mt} + e_{mt}$   (all rows)"
    rows = []
    for y, ylab in (("log_credit", "ln(bank credit)"), ("log_savings", "ln(savings deposits)")):
        rows.append([f"#Dependent variable  $y_{{mt}}$ = {ylab}", "", "", "", "", ""])
        for est in ("TWFE", "did2s"):
            r = res[(res["model"] == f"{y} | {est} static") & (res["Coefficient"].astype(str) == "post")].iloc[0]
            b, se, p = r["Estimate"], r["Std. Error"], r["Pr(>|t|)"]
            eq = eq_twfe if est == "TWFE" else eq_s1 + "\n" + eq_s2
            name = "TWFE" if est == "TWFE" else "did2s (main)"
            rows.append([name, eq, f"{b:.4f}{stars(p)}\n({se:.4f})",
                         f"[{r['2.5%']:.3f}, {r['97.5%']:.3f}]", f"{pct(b):+.1f}%",
                         f"{len(d.dropna(subset=[y])):,}"])
    fig = plt.figure(figsize=(13.33, 8.2))
    _title(fig, "Regression results",
           r"$\beta$ = effect of cooperative entry; standard errors (in parentheses) clustered by municipality")
    ax = fig.add_axes([0.02, 0.30, 0.96, 0.58])
    _table(ax, ["Model", "Equation", r"$\beta$ (SE)", "95% CI", "% effect", "Obs."], rows,
           [0.13, 0.46, 0.12, 0.13, 0.08, 0.08], ["left", "left", "right", "right", "right", "right"],
           size=12, row_h=0.95)
    key = [
        r"$y_{mt}$: log of incumbent bank credit or savings, town $m$, month $t$",
        r"$\alpha_m$: town fixed effect (each town compared with itself)",
        r"$\lambda_t$: month fixed effect (shock shared by all towns)",
        r"$Coop_{mt}$: 1 from the month the first cooperative arrives, else 0",
        r"$\tilde{y}_{mt} = y_{mt} - \hat{\alpha}_m - \hat{\lambda}_t$: actual minus predicted 'no cooperative'",
        r"% effect $= 100\,(e^{\beta} - 1)$;   * p<0.10, ** p<0.05, *** p<0.01",
    ]
    fig.text(0.025, 0.26, "Variables", fontsize=12, color=INK2, weight="bold", va="top")
    for k, line in enumerate(key):
        fig.text(0.025 + (k // 3) * 0.5, 0.215 - (k % 3) * 0.06, line, fontsize=11.5, color=INK, va="top")
    fig.savefig(FIG / "fig3_regression_table.png", dpi=200)
    plt.close(fig)


def _event_fit(panel, y):
    d = panel[panel["did_sample"]].copy()
    lo, hi = C.EVENT_WINDOW
    d["rel_bin"] = d["rel_time"].clip(lo, hi).fillna(-1).astype(int)
    return did_np.did2s(d, y, ("event", "rel_bin", -1))


def fig_parallel_trends(plt, panel, fits):
    """Figure 4: parallel trends. Top: raw data, later-treated vs never treated
    before 2022. Bottom: did2s pre-entry coefficients with a joint test."""
    d = panel[panel["did_sample"]].copy()
    late = d["entry_ref"].fillna(0) >= 202201
    d["grp"] = np.where(d["g"] == 0, "never", np.where(late, "late", "other"))
    d = d[(d["grp"] != "other") & (d["ref"] <= 202112)]
    fig, axes = plt.subplots(2, 2, figsize=(13.33, 8.6))
    lo = C.EVENT_WINDOW[0]
    for c, (y, lab) in enumerate((("log_credit", "Bank credit"), ("log_savings", "Savings deposits"))):
        # --- raw trends, normalized to each town's 2017 average
        base = d[d["year"] == 2017].groupby("muni")[y].mean()
        z = d.assign(v=d[y] - d["muni"].map(base))
        ax = axes[0, c]
        n = {}
        for grp, col, name in (("never", S1, "Never treated"), ("late", S2, "Treated 2022-23, before entry")):
            g = z[z["grp"] == grp].groupby("ref")["v"].agg(["mean", "std", "count"])
            n[grp] = z.loc[z["grp"] == grp, "muni"].nunique()
            x = pd.to_datetime(g.index.astype(str), format="%Y%m")
            se = g["std"] / np.sqrt(g["count"])
            ax.fill_between(x, 100 * (g["mean"] - 1.96 * se), 100 * (g["mean"] + 1.96 * se), color=col, alpha=0.15, lw=0)
            ax.plot(x, 100 * g["mean"], color=col, lw=2.2, label=f"{name} (n={n[grp]:,})")
        ax.axhline(0, color=AXIS, lw=1)
        _style(ax, ylabel="Change vs own 2017 average (%)" if c == 0 else None)
        ax.set_title(f"{lab}: raw data, 2017-2021", loc="left", color=INK, fontsize=12.5)
        ax.legend(frameon=False, fontsize=10.5, loc="upper left", labelcolor=INK2)
        # --- did2s pre-entry coefficients
        t = fits[y]
        pre = [k for k in t.index if int(k.split("::")[1]) < -1]
        kpre = np.array([int(k.split("::")[1]) for k in pre], dtype=float)
        avg, _, p_avg = did_np.lincom_test(t, pre, np.ones(len(pre)) / len(pre))
        cw = (kpre - kpre.mean()) / ((kpre - kpre.mean()) @ (kpre - kpre.mean()))
        slope, _, p_slope = did_np.lincom_test(t, pre, cw)
        ks = np.r_[kpre, -1].astype(int)
        b = np.r_[t.loc[pre, "Estimate"].to_numpy(), 0.0] * 100
        l_ = np.r_[t.loc[pre, "2.5%"].to_numpy(), 0.0] * 100
        h_ = np.r_[t.loc[pre, "97.5%"].to_numpy(), 0.0] * 100
        o = np.argsort(ks)
        ax = axes[1, c]
        ax.axhline(0, color=AXIS, lw=1.2)
        ax.fill_between(ks[o], l_[o], h_[o], color=S1, alpha=0.16, lw=0)
        ax.plot(ks[o], b[o], color=S1, lw=2, marker="o", ms=4)
        _style(ax, ylabel="Gap from predicted (%)" if c == 0 else None,
               xlabel=f"Months before entry ({lo} includes all earlier months)")
        ax.set_title(f"{lab}: pre-entry estimates", loc="left", color=INK, fontsize=12.5, pad=30)
        ok = p_avg >= 0.05 and p_slope >= 0.05
        verdict = "no evidence of a pre-trend" if ok else "pre-trend detected: interpret with care"
        ax.text(0.99, 1.02, f"Average gap {100 * avg:+.2f}% (p = {p_avg:.2f});  "
                            f"slope {100 * 12 * slope:+.2f}% per year (p = {p_slope:.2f})\n{verdict}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=10, color=INK)
    fig.subplots_adjust(top=0.84, bottom=0.08, left=0.07, right=0.98, hspace=0.5, wspace=0.12)
    _title(fig, "Parallel trends check",
           "Before a cooperative arrives, treated towns should move like untreated towns. "
           "Top: raw data. Bottom: formal pre-entry estimates (95% CI)")
    fig.savefig(FIG / "fig4_parallel_trends.png", dpi=200)
    plt.close(fig)


def fig_effect(plt, res, fits):
    """Figure 5: the effect, month by month, with the average effect stated."""
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 6.4), sharey=True)
    lo, hi = C.EVENT_WINDOW
    for ax, (y, lab) in zip(axes, (("log_credit", "Bank credit"), ("log_savings", "Savings deposits"))):
        t = fits[y]
        ks = np.array([int(k.split("::")[1]) for k in t.index] + [-1])
        b = np.r_[t["Estimate"].to_numpy(), 0.0] * 100
        l_ = np.r_[t["2.5%"].to_numpy(), 0.0] * 100
        h_ = np.r_[t["97.5%"].to_numpy(), 0.0] * 100
        o = np.argsort(ks)
        ax.axhline(0, color=AXIS, lw=1.2)
        ax.axvline(-0.5, color=INK2, lw=1, ls=(0, (3, 3)))
        ax.fill_between(ks[o], l_[o], h_[o], color=S1, alpha=0.16, lw=0)
        ax.plot(ks[o], b[o], color=S1, lw=2, marker="o", ms=3.5)
        r = res[(res["model"] == f"{y} | did2s static") & (res["Coefficient"].astype(str) == "post")].iloc[0]
        ax.set_title(lab, loc="left", color=INK, fontsize=13, weight="bold", pad=34)
        ax.text(0.0, 1.02, f"Average effect after entry: {pct(r['Estimate']):+.1f}%  "
                           f"(95% CI {pct(r['2.5%']):+.1f}% to {pct(r['97.5%']):+.1f}%)",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=11.5, color=INK)
        _style(ax, ylabel="Effect on incumbent banks (%)" if y == "log_credit" else None,
               xlabel=f"Months since the cooperative arrived ({lo} / {hi} include earlier / later months)")
    fig.subplots_adjust(top=0.76, bottom=0.13, left=0.07, right=0.98, wspace=0.08)
    _title(fig, "Effect of cooperative entry on incumbent banks",
           "did2s event study, 95% confidence band; month -1 (just before entry) = 0; left of the dashed line = before entry")
    fig.savefig(FIG / "fig5_effect.png", dpi=200)
    plt.close(fig)


def figures(panel: pd.DataFrame, res: pd.DataFrame):
    plt = _setup_mpl()
    for old in FIG.glob("fig*.png"):
        old.unlink()
    fits = {y: _event_fit(panel, y) for y in ("log_credit", "log_savings")}
    fig_data_summary(plt, panel)
    fig_distributions(plt, panel)
    fig_regression_table(plt, panel, res)
    fig_parallel_trends(plt, panel, fits)
    fig_effect(plt, res, fits)


# ================================================================ run
def run():
    panel = pd.read_parquet(C.FINAL / "panel.parquet")
    res = pd.read_csv(C.OUTPUT / "did_results.csv")

    t1 = table1(panel)
    write_table(t1, "table1_summary", "Baseline characteristics, January 2017",
                "Municipalities in the DiD sample, measured in January 2017, before any of them has a "
                "cooperative. Treated: first cooperative service point between 2017 and 2023. Never treated: "
                "no cooperative service point by December 2023. Bank variables from ESTBAN, summed across "
                "incumbent banks (cooperative banks excluded). Difference = treated minus never treated, "
                "Welch t test: * p<0.10, ** p<0.05, *** p<0.01.", "tab:summary")
    t2 = table2(panel, res)
    write_table(t2, "table2_results", "Effect of credit cooperative entry on incumbent banks",
                "Dependent variables in logs. Cooperative entry = 1 from the municipality's first month with a "
                "cooperative service point lasting at least 3 months. TWFE: two way fixed effects. did2s: "
                "Gardner (2022) two stage estimator, fixed effects estimated on untreated observations only. "
                "Implied % change = 100 x (exp(b) - 1). Standard errors clustered by municipality in "
                "parentheses: * p<0.10, ** p<0.05, *** p<0.01. Sample: January 2017 to December 2023.",
                "tab:results")
    print("  Table 1 (baseline):")
    print(t1.to_string())
    print("\n  Table 2 (results):")
    print(t2.rename(index=lambda i: "" if str(i).startswith("---") else i).to_string())
    try:
        figures(panel, res)
        print(f"\n  figures written to {FIG}")
    except ImportError as e:
        print(f"  matplotlib unavailable ({e}); tables written, figures skipped")
    print(f"  tables written to {TAB} (.tex for the paper, .md/.csv to paste elsewhere)")


if __name__ == "__main__":
    run()