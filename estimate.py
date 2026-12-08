"""Step 5: difference in differences estimates.

For each main outcome (log credit, log savings):
  1. static TWFE:   y ~ post | muni + month, SEs clustered by municipality
  2. static did2s:  Gardner (2022) two stage DiD. Uses only not yet treated
     and never treated observations to estimate the fixed effects, so it is
     robust to the staggered timing problem that biases plain TWFE.
  3. event study, both estimators, relative months binned at the window ends.

Backend: pyfixest if it imports, otherwise the pure numpy version in
did_np.py (same estimators). Force one with config.ESTIMATION_BACKEND.

Output goes to output/: did_results.csv, event_study_coefs.csv, and event
study plots (png) when matplotlib is available.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as C
import did_np

BLUE = "#257de0"
GRAY = "#8c8c8c"
GRID = "#e7e7e7"
INK = "#333333"


def backend() -> str:
    want = getattr(C, "ESTIMATION_BACKEND", "auto")
    if want == "numpy":
        return "numpy"
    try:
        import pyfixest  # noqa: F401
        pyfixest.feols  # lazy import: touching it loads the compiled core
        return "pyfixest"
    except Exception as e:  # ImportError, or a DLL blocked by Windows policy
        if want == "pyfixest":
            raise
        print(f"  pyfixest unavailable ({type(e).__name__}: {str(e)[:90]}); using the numpy backend")
        return "numpy"


def fit(df, y, kind, which, be):
    """kind: 'twfe' or 'did2s'; which: 'static' or 'event'. Returns tidy frame."""
    if be == "numpy":
        x = ["post"] if which == "static" else ("event", "rel_bin", -1)
        f = did_np.twfe if kind == "twfe" else did_np.did2s
        return f(df, y, x)
    import pyfixest as pf
    rhs = "post" if which == "static" else "i(rel_bin, ref=-1)"
    if kind == "twfe":
        m = pf.feols(f"{y} ~ {rhs} | muni + t", data=df, vcov={"CRV1": "muni"})
    else:
        m = pf.did2s(df, yname=y, first_stage="~ 0 | muni + t", second_stage=f"~ {rhs}",
                     treatment="post", cluster="muni")
    t = m.tidy()
    t.index.name = "Coefficient"
    return t


def load() -> pd.DataFrame:
    df = pd.read_parquet(C.FINAL / "panel.parquet")
    df = df[df["did_sample"]].copy()
    lo, hi = C.EVENT_WINDOW
    df["rel_bin"] = df["rel_time"].clip(lo, hi).fillna(-1).astype(int)  # never treated sit in the reference bin
    return df


def event_coefs(t: pd.DataFrame) -> pd.DataFrame:
    t = t.reset_index()
    term = t.columns[0]
    t = t[t[term].astype(str).str.contains("rel_bin")].copy()
    t["k"] = t[term].astype(str).str.extract(r"(?:::|\[(?:T\.)?)(-?\d+)")[0].astype(int)
    ref = pd.DataFrame({"k": [-1], "Estimate": [0.0], "2.5%": [0.0], "97.5%": [0.0]})
    return pd.concat([t[["k", "Estimate", "2.5%", "97.5%"]], ref]).sort_values("k")


def plot_event(es: dict[str, pd.DataFrame], yname: str, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"  matplotlib unavailable ({type(e).__name__}); skipping plot, coefficients are in event_study_coefs.csv")
        return
    fig, axes = plt.subplots(1, len(es), figsize=(6.2 * len(es), 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    lo, hi = C.EVENT_WINDOW
    for ax, (label, d) in zip(axes, es.items()):
        ax.axhline(0, color=GRAY, lw=1)
        ax.axvline(-0.5, color=GRAY, lw=1, ls=(0, (3, 3)))
        ax.fill_between(d["k"], d["2.5%"], d["97.5%"], color=BLUE, alpha=0.18, lw=0)
        ax.plot(d["k"], d["Estimate"], color=BLUE, lw=2, marker="o", ms=3.2)
        ax.set_title(label, loc="left", color=INK, fontsize=11)
        ax.set_xlabel(f"Months relative to cooperative entry (ends binned at {lo} and {hi})", color=INK, fontsize=9)
        ax.grid(axis="y", color=GRID, lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRAY)
        ax.tick_params(colors=INK, labelsize=9)
    axes[0].set_ylabel(f"Effect on {yname} (95% CI)", color=INK, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run():
    be = backend()
    df = load()
    C.OUTPUT.mkdir(parents=True, exist_ok=True)
    n_t = df.loc[df["g"] > 0, "muni"].nunique()
    n_c = df.loc[df["g"] == 0, "muni"].nunique()
    print(f"  backend: {be}")
    print(f"  DiD sample: {df['muni'].nunique():,} municipalities ({n_t:,} treated, {n_c:,} never treated), {len(df):,} rows")

    tables, events = [], []
    for v in C.MAIN_OUTCOMES:
        y = f"log_{v}"
        d = df.dropna(subset=[y])
        print(f"\n  outcome {y}: {len(d):,} rows")
        es = {}
        for kind, label in (("twfe", "TWFE"), ("did2s", "did2s")):
            st = fit(d, y, kind, "static", be)
            r = st.iloc[0]
            print(f"    {label:6s} ATT = {r['Estimate']:+.4f}  (se {r['Std. Error']:.4f})")
            ev = fit(d, y, kind, "event", be)
            tables += [st.reset_index().assign(model=f"{y} | {label} static"),
                       ev.reset_index().assign(model=f"{y} | {label} event")]
            ec = event_coefs(ev)
            events.append(ec.assign(outcome=y, estimator=label))
            es[f"{label} event study" + (" (Gardner)" if kind == "did2s" else "")] = ec
        plot_event(es, y, C.OUTPUT / f"event_study_{v}.png")

    out = pd.concat(tables, ignore_index=True)
    out = out[["model"] + [c for c in out.columns if c != "model"]]
    out.to_csv(C.OUTPUT / "did_results.csv", index=False)
    pd.concat(events, ignore_index=True).to_csv(C.OUTPUT / "event_study_coefs.csv", index=False)
    print(f"\n  wrote {C.OUTPUT / 'did_results.csv'} and event study output")


if __name__ == "__main__":
    run()
