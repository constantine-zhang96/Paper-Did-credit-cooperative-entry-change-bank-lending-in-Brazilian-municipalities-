"""Step 7: robustness checks for the pre-entry dip.

1. Full event study: every month relative to entry is estimated (month -1
   too); never treated towns are the reference. Pre-trend tests:
     late vs early: mean gap in months -12..-1 minus mean gap in -24..-13
     slope:         linear trend through the pre-entry estimates
   (Both validated by simulation: about 4% false alarms with no pre-trend,
   88% detection of a 1.5% dip in the last pre-entry year.)
2. Anticipation: assume the cooperative may already matter in the 12 months
   before it is registered. Stage 1 learns "normal" only from months more
   than 12 before entry, and stage 2 estimates the anticipation window and
   the post-entry effect separately.
3. Bank branches: the same event study with bank branches and number of
   banks as outcomes. If banks were already closing branches before
   cooperatives arrived, that points to selection, not anticipation.

4. Sensitivity to a continuing pre-trend (in the spirit of Rambachan and
   Roth 2023): suppose treated towns were on a linear trend of slope s that
   would have continued without the cooperative. The average effect over
   months 0..36 net of that trend is a linear combination of the event study
   coefficients, so its standard error comes from the full covariance matrix.
   We trace it over a range of slopes and report the "breakdown" slope at
   which the 95% CI first reaches zero, next to the slopes actually seen
   before entry (all pre months, and the last 12). This curve is an
   approximate guide: in a test with a pure hidden trend it removed about
   80% of the spurious effect.
5. did2s with town-specific linear trends: stage 1 gives every town its own
   trend, learned from its untreated months and extrapolated. This is the
   formal version of check 4. Validated by simulation: with a pure hidden
   trend and no effect it returns about 0 (plain did2s: -3%), with no trend
   it recovers the true effect, and 95% CIs cover 95% of the time.

Output: output/robustness/ (tables .csv/.md/.tex and figures .png)
Run:    python run.py --steps robust
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as C
import did_np
from report import AXIS, GRID, INK, INK2, S1, S2, _setup_mpl, _style, _title, pct, stars, write_table

OUT = C.OUTPUT / "robustness"
REF = -999            # bin for never treated towns (the reference group)
ANTIC = 12            # anticipation window, months
OUTCOMES = {"log_credit": "Bank credit", "log_savings": "Savings deposits",
            "log_branches": "Bank branches", "n_banks": "Number of banks"}


def prepare() -> pd.DataFrame:
    d = pd.read_parquet(C.FINAL / "panel.parquet")
    d = d[d["did_sample"]].copy()
    lo, hi = C.EVENT_WINDOW
    d["rel_bin"] = d["rel_time"].clip(lo, hi).fillna(REF).astype(int)
    d["antic"] = ((d["rel_time"] >= -ANTIC) & (d["rel_time"] <= -1)).astype(int)
    d["treat12"] = ((d["g"] > 0) & (d["rel_time"] >= -ANTIC)).astype(int)
    d["log_branches"] = np.log(d["n_branches"].where(d["n_branches"] > 0))
    return d


def event(d, y, treat="post"):
    return did_np.did2s(d, y, ("event", "rel_bin", REF), treat=treat)


def pretests(t) -> dict:
    pre = [k for k in t.index if int(k.split("::")[1]) < 0]
    ks = np.array([int(k.split("::")[1]) for k in pre], float)
    late, early = ks >= -12, ks <= -13
    w = late / late.sum() - early / early.sum()
    le, le_se, le_p = did_np.lincom_test(t, pre, w)
    c = (ks - ks.mean()) / ((ks - ks.mean()) @ (ks - ks.mean()))
    sl, sl_se, sl_p = did_np.lincom_test(t, pre, c)
    return dict(late_minus_early=le, late_minus_early_p=le_p, slope_per_year=12 * sl, slope_p=sl_p)


def sensitivity(t, slopes_per_year):
    """Average post-entry effect (months 0..36, equal weights) net of a linear
    pre-trend with the given slope, anchored on the pre-entry estimates
    (months -23..-1; -24 is a binned endpoint and is left out).
    Returns a DataFrame with slope, estimate, lower, upper (log points)."""
    names = list(t.index)
    k = np.array([int(x.split("::")[1]) for x in names], float)
    pre, post = (k >= -23) & (k <= -1), k >= 0
    base = np.zeros(len(k))
    base[post] = 1 / post.sum()
    base[pre] -= 1 / pre.sum()
    dk = k[post].mean() - k[pre].mean()          # distance the trend is extrapolated
    out = []
    for spy in slopes_per_year:
        sm = spy / 12.0                           # per month
        est, se, _ = did_np.lincom_test(t, names, base)
        est = est - sm * dk                       # trend shift does not change the SE
        out.append((spy, est, est - 1.96 * se, est + 1.96 * se))
    return pd.DataFrame(out, columns=["slope", "est", "lo", "hi"]), dk


def fitted_slope(t, kmin, kmax):
    """OLS slope (per year) through event study estimates for kmin..kmax, with SE."""
    names = [x for x in t.index if kmin <= int(x.split("::")[1]) <= kmax]
    k = np.array([int(x.split("::")[1]) for x in names], float)
    c = (k - k.mean()) / ((k - k.mean()) @ (k - k.mean()))
    est, se, p = did_np.lincom_test(t, names, c)
    return 12 * est, 12 * se, p


def _ci(r):
    return f"{r['est']:.4f} [{r['lo']:.4f}, {r['hi']:.4f}]"


def coefs(t):
    k = np.array([int(x.split("::")[1]) for x in t.index])
    o = np.argsort(k)
    return k[o], 100 * t["Estimate"].to_numpy()[o], 100 * t["2.5%"].to_numpy()[o], 100 * t["97.5%"].to_numpy()[o]


def _panel(ax, series, ylabel=None, shade=None):
    ax.axhline(0, color=AXIS, lw=1.2)
    ax.axvline(-0.5, color=INK2, lw=1, ls=(0, (3, 3)))
    if shade:
        ax.axvspan(shade[0] - 0.5, shade[1] + 0.5, color=GRID, alpha=0.6, lw=0)
    for t, col, name in series:
        k, b, lo, hi = coefs(t)
        ax.fill_between(k, lo, hi, color=col, alpha=0.14, lw=0)
        ax.plot(k, b, color=col, lw=2, marker="o", ms=3.2, label=name)
    lo_, hi_ = C.EVENT_WINDOW
    _style(ax, ylabel=ylabel, xlabel=f"Months relative to registered entry ({lo_} / {hi_} include earlier / later)")


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    d = prepare()
    plt = _setup_mpl()
    rows, fits = {}, {}

    # ---------------------------------------------------------- 1 + 2: credit and savings
    for y in ("log_credit", "log_savings"):
        dd = d.dropna(subset=[y])
        fits[(y, "full")] = event(dd, y)
        fits[(y, "antic")] = event(dd, y, treat="treat12")
        main = did_np.did2s(dd, y, ["post"])
        ant = did_np.did2s(dd, y, ["antic", "post"], treat="treat12")
        pt = pretests(fits[(y, "full")])
        rows[y] = dict(main=main, ant=ant, pt=pt)
        print(f"  {y}: main {pct(main.loc['post','Estimate']):+.1f}% | with 12m anticipation: "
              f"after entry {pct(ant.loc['post','Estimate']):+.1f}%, year before {pct(ant.loc['antic','Estimate']):+.1f}% | "
              f"pre-trend late-early {100*pt['late_minus_early']:+.2f}% (p={pt['late_minus_early_p']:.3f}), "
              f"slope p={pt['slope_p']:.3f}")

    # ---------------------------------------------------------- 4: sensitivity to a continuing trend
    sens = {}
    for y in ("log_credit", "log_savings"):
        t_ = fits[(y, "full")]
        s_all, _, _ = fitted_slope(t_, -23, -1)
        s_12, _, _ = fitted_slope(t_, -12, -1)
        at0 = sensitivity(t_, [0.0])[0].iloc[0]
        dk = sensitivity(t_, [0.0])[1]
        se0 = (at0["hi"] - at0["est"]) / 1.96
        # effect(s) = est0 - s * dk / 12 is linear in s, so solve for the CI bound hitting zero
        if at0["lo"] <= 0 <= at0["hi"]:
            breakdown = 0.0
        elif at0["est"] < 0:
            breakdown = (at0["est"] + 1.96 * se0) * 12 / dk
        else:
            breakdown = (at0["est"] - 1.96 * se0) * 12 / dk
        lim = max(abs(s_all), abs(s_12), abs(breakdown) * 1.4, 0.005) * 1.15
        grid = np.linspace(-lim, lim, 241)
        curve, _ = sensitivity(t_, grid)
        detr_all = sensitivity(t_, [s_all])[0].iloc[0]
        detr_12 = sensitivity(t_, [s_12])[0].iloc[0]
        trd = did_np.did2s(d.dropna(subset=[y]), y, ["post"], unit_trends=True)
        sens[y] = dict(trend_fit=trd, curve=curve, s_all=s_all, s_12=s_12, at0=at0, breakdown=breakdown,
                       detr_all=detr_all, detr_12=detr_12, lim=lim)
        print(f"  {y} sensitivity: avg effect months 0-36 {pct(at0['est']):+.1f}%; "
              f"net of 24m pre-trend ({100*s_all:+.2f}%/yr) {pct(detr_all['est']):+.1f}% "
              f"[{pct(detr_all['lo']):+.1f}, {pct(detr_all['hi']):+.1f}]; "
              f"net of last-12m trend ({100*s_12:+.2f}%/yr) {pct(detr_12['est']):+.1f}% "
              f"[{pct(detr_12['lo']):+.1f}, {pct(detr_12['hi']):+.1f}]; "
              f"breakdown slope {100*breakdown:+.2f}%/yr; "
              f"did2s with town trends {pct(trd.loc['post','Estimate']):+.1f}% "
              f"[{pct(trd.loc['post','2.5%']):+.1f}, {pct(trd.loc['post','97.5%']):+.1f}]")

    # ---------------------------------------------------------- 3: branches and banks
    for y in ("log_branches", "n_banks"):
        dd = d.dropna(subset=[y])
        fits[(y, "full")] = event(dd, y)
        main = did_np.did2s(dd, y, ["post"])
        pt = pretests(fits[(y, "full")])
        rows[y] = dict(main=main, pt=pt)
        unit = "%" if y.startswith("log") else " banks"
        val = pct(main.loc["post", "Estimate"]) if y.startswith("log") else main.loc["post", "Estimate"]
        print(f"  {y}: after entry {val:+.2f}{unit} | pre-trend late-early p={pt['late_minus_early_p']:.3f}, "
              f"slope p={pt['slope_p']:.3f}")

    # ---------------------------------------------------------- table
    def cell(t, term, log=True):
        r = t.loc[term]
        return f"{r['Estimate']:.4f}{stars(r['Pr(>|t|)'])} ({r['Std. Error']:.4f})"

    tab = {}
    for y in ("log_credit", "log_savings"):
        r = rows[y]
        tab[OUTCOMES[y]] = {
            "Main: after entry": cell(r["main"], "post"),
            "Anticipation model: after entry": cell(r["ant"], "post"),
            "Anticipation model: 12 months before": cell(r["ant"], "antic"),
            "Pre-trend: last 12 minus prior 12 months": f"{r['pt']['late_minus_early']:.4f} (p = {r['pt']['late_minus_early_p']:.3f})",
            "Pre-trend: slope per year": f"{r['pt']['slope_per_year']:.4f} (p = {r['pt']['slope_p']:.3f})",
            "Avg effect months 0-36 (event study)": _ci(sens[y]["at0"]),
            "  net of 24-month pre-trend": _ci(sens[y]["detr_all"]),
            "  net of last-12-month pre-trend": _ci(sens[y]["detr_12"]),
            "Breakdown pre-trend (per year)": f"{sens[y]['breakdown']:.4f}",
            "did2s with town-specific linear trends": cell(sens[y]["trend_fit"], "post"),
        }
    for y in ("log_branches", "n_banks"):
        r = rows[y]
        tab[OUTCOMES[y]] = {
            "Main: after entry": cell(r["main"], "post"),
            "Anticipation model: after entry": "",
            "Anticipation model: 12 months before": "",
            "Pre-trend: last 12 minus prior 12 months": f"{r['pt']['late_minus_early']:.4f} (p = {r['pt']['late_minus_early_p']:.3f})",
            "Pre-trend: slope per year": f"{r['pt']['slope_per_year']:.4f} (p = {r['pt']['slope_p']:.3f})",
            "Avg effect months 0-36 (event study)": "", "  net of 24-month pre-trend": "",
            "  net of last-12-month pre-trend": "", "Breakdown pre-trend (per year)": "",
            "did2s with town-specific linear trends": "",
        }
    t = pd.DataFrame(tab)
    t.index.name = "did2s estimates"
    write_table(t, "table3_robustness", "Robustness: pre-entry dynamics, anticipation and bank branches",
                "All columns did2s, municipality and month fixed effects, standard errors clustered by municipality "
                "in parentheses. Log outcomes except number of banks (count). Anticipation model: stage 1 uses only "
                "months more than 12 before registered entry; stage 2 estimates the 12 months before entry and the "
                "months after entry separately. Pre-trend tests use the full event study with never treated towns as "
                "reference. Sensitivity rows: average of event study estimates over months 0 to 36 (95% CI in brackets), "
                "before and after subtracting a linear pre-entry trend extrapolated forward; breakdown = the "
                "pre-existing trend (log points per year) at which the 95% CI first includes zero. Town-specific trends: "
                "stage 1 adds a linear trend for every town, estimated on its untreated months. "
                "* p<0.10, ** p<0.05, *** p<0.01.", "tab:robust")
    for ext in ("csv", "md", "tex"):
        src = C.OUTPUT / "tables" / f"table3_robustness.{ext}"
        (OUT / src.name).write_bytes(src.read_bytes())
    print("\n" + t.to_string())

    # ---------------------------------------------------------- figure R1: full event study
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 6.4), sharey=True)
    for ax, y in zip(axes, ("log_credit", "log_savings")):
        _panel(ax, [(fits[(y, "full")], S1, "did2s")],
               ylabel="Difference from no-cooperative path (%)" if y == "log_credit" else None, shade=(-12, -1))
        ax.text(0.99, 0.0, "no-cooperative path = 0 ", transform=ax.get_yaxis_transform(), ha="right",
                va="bottom", fontsize=9.5, color=INK2)
        r = rows[y]["main"].loc["post"]
        ax.set_title(OUTCOMES[y], loc="left", color=INK, fontsize=13, weight="bold", pad=34)
        ax.text(0, 1.02, f"Average effect after entry: {pct(r['Estimate']):+.1f}%  "
                         f"(95% CI {pct(r['2.5%']):+.1f}% to {pct(r['97.5%']):+.1f}%)",
                transform=ax.transAxes, fontsize=11.5, color=INK)
    fig.subplots_adjust(top=0.76, bottom=0.13, left=0.07, right=0.98, wspace=0.08)
    _title(fig, "Incumbent banks before and after a cooperative arrives",
           "Each dot: how far banks are from where they would be without a cooperative (95% CI). "
           "Dashed line: registered entry. Shaded: the year before")
    fig.savefig(OUT / "figR1_event_full.png", dpi=200)
    plt.close(fig)

    # ---------------------------------------------------------- figure R2: anticipation
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 6.4), sharey=True)
    for ax, y in zip(axes, ("log_credit", "log_savings")):
        _panel(ax, [(fits[(y, "full")], S1, "Main"), (fits[(y, "antic")], S2, "12 month anticipation")],
               ylabel="Effect on incumbent banks (%)" if y == "log_credit" else None, shade=(-12, -1))
        r = rows[y]
        ax.set_title(OUTCOMES[y], loc="left", color=INK, fontsize=13, weight="bold", pad=34)
        ax.text(0, 1.02, f"After entry: main {pct(r['main'].loc['post','Estimate']):+.1f}%, "
                         f"with anticipation {pct(r['ant'].loc['post','Estimate']):+.1f}%",
                transform=ax.transAxes, fontsize=11, color=INK)
    fig.subplots_adjust(top=0.76, bottom=0.13, left=0.07, right=0.98, wspace=0.08)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=S1, marker="o", lw=2, label="Main"),
                        Line2D([], [], color=S2, marker="o", lw=2, label="12 month anticipation")],
               loc="upper right", bbox_to_anchor=(0.98, 0.985), frameon=False, fontsize=11, labelcolor=INK2, ncol=2)
    _title(fig, "Allowing the cooperative to matter before it is registered",
           "Orange: 'normal' learned only from months more than 12 before entry. Shaded: the anticipation window")
    fig.savefig(OUT / "figR2_anticipation.png", dpi=200)
    plt.close(fig)

    # ---------------------------------------------------------- figure R3: branches
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 6.4))
    for ax, y, yl in zip(axes, ("log_branches", "n_banks"), ("Effect on branches (%)", "Effect on number of banks")):
        t_ = fits[(y, "full")]
        if y == "n_banks":   # counts: plot in banks, not %
            t_ = t_.copy()
            for c in ("Estimate", "2.5%", "97.5%"):
                t_[c] = t_[c] / 100
        _panel(ax, [(t_, S1, "did2s")], ylabel=yl, shade=(-12, -1))
        pt = rows[y]["pt"]
        ax.set_title(OUTCOMES[y], loc="left", color=INK, fontsize=13, weight="bold", pad=34)
        ax.text(0, 1.02, f"Last 12 vs prior 12 months: p = {pt['late_minus_early_p']:.3f};  "
                         f"slope p = {pt['slope_p']:.3f}", transform=ax.transAxes, fontsize=11, color=INK)
    fig.subplots_adjust(top=0.76, bottom=0.13, left=0.07, right=0.98, wspace=0.15)
    _title(fig, "Were banks already retreating before cooperatives arrived?",
           "If branches or banks fall before entry (left of the dashed line), cooperatives may be filling a gap "
           "rather than causing it")
    fig.savefig(OUT / "figR3_branches.png", dpi=200)
    plt.close(fig)
    # ---------------------------------------------------------- figure R4: sensitivity
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 6.4))
    for ax, y in zip(axes, ("log_credit", "log_savings")):
        z = sens[y]
        c = z["curve"]
        ax.axhline(0, color=AXIS, lw=1.2)
        ax.axvline(0, color=AXIS, lw=1)
        # range of pre-entry trends actually observed in the data
        obs_lo, obs_hi = sorted((100 * z["s_all"], 100 * z["s_12"]))
        pad = 0.02 * (100 * c["slope"].max() - 100 * c["slope"].min())
        ax.axvspan(obs_lo - pad, obs_hi + pad, color=S2, alpha=0.12, lw=0)
        ax.text((obs_lo + obs_hi) / 2, 0.02, "trends seen in\nthe data before entry", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=9.5, color=INK)
        ax.fill_between(100 * c["slope"], 100 * c["lo"], 100 * c["hi"], color=S1, alpha=0.16, lw=0)
        ax.plot(100 * c["slope"], 100 * c["est"], color=S1, lw=2.2)
        handles = []
        for sl, mk, name in ((0.0, "o", "Assume no hidden trend"),
                             (z["s_all"], "s", f"Observed 2-year trend ({100 * z['s_all']:+.1f}%/yr)"),
                             (z["s_12"], "^", f"Observed last-year trend ({100 * z['s_12']:+.1f}%/yr)")):
            r = sensitivity(fits[(y, "full")], [sl])[0].iloc[0]
            ax.plot(100 * sl, 100 * r["est"], mk, color=INK, ms=8, mec="white", mew=1.5, zorder=5)
            handles.append(Line2D([], [], color=INK, marker=mk, ls="none", ms=8,
                                  label=f"{name}: {pct(r['est']):+.1f}% [{pct(r['lo']):+.1f}, {pct(r['hi']):+.1f}]"))
        if np.isfinite(z["breakdown"]):
            ax.plot(100 * z["breakdown"], 0, "o", color=S2, ms=9, mec="white", mew=2, zorder=6)
            handles.append(Line2D([], [], color=S2, marker="o", ls="none", ms=9,
                                  label=f"Breaking point: CI reaches 0 at {100 * z['breakdown']:+.1f}%/yr"))
        ax.legend(handles=handles, loc="upper right", frameon=True, facecolor="white", edgecolor=GRID,
                  fontsize=9.5, labelcolor=INK, handletextpad=0.4, borderpad=0.6)
        tr = z["trend_fit"].loc["post"]
        ax.set_title(OUTCOMES[y], loc="left", color=INK, fontsize=13, weight="bold", pad=34)
        ax.text(0, 1.02, f"did2s with town-specific trends: {pct(tr['Estimate']):+.1f}% "
                         f"[{pct(tr['2.5%']):+.1f}, {pct(tr['97.5%']):+.1f}]",
                transform=ax.transAxes, fontsize=11, color=INK)
        _style(ax, ylabel="Average effect, months 0-36 (%)" if y == "log_credit" else None,
               xlabel="Assumed hidden trend, % per year (left of 0 = already declining)")
    fig.subplots_adjust(top=0.76, bottom=0.13, left=0.07, right=0.98, wspace=0.12)
    _title(fig, "How strong would a hidden trend have to be?",
           "Effect left after removing a hidden trend of each size (95% CI). Orange shading: the trends "
           "actually observed before entry")
    fig.savefig(OUT / "figR4_sensitivity.png", dpi=200)
    plt.close(fig)
    print(f"\n  wrote tables and figures to {OUT}")


if __name__ == "__main__":
    run()