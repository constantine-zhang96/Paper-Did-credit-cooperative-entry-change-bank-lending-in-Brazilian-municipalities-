"""Step 4: merge outcomes and cooperative presence into the analysis panel
and define treatment timing.

Output:
  data/final/panel.parquet (and panel.csv)  municipality x month
  data/final/cohorts.csv                    entry month counts
  data/final/municipality_treatment.csv     one row per municipality

Key variables
  muni, t (1 = START), ref (AAAAMM), year, month
  credit, savings, ... (R$, summed across incumbent banks)
  log_credit, log_savings, ...  (missing when the level is <= 0)
  coop_pa          number of cooperative service points in the month
  coop_present     coop_pa > 0
  g                first treated month (t index); 0 = never treated
  always_treated   had a coop PA in the first observed month (drop from DiD)
  post             1 from g onward (absorbing)
  rel_time         t - g (missing for never treated)
  balanced         positive bank credit in every month of the window
  did_sample       balanced and not always treated
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config as C
from utils import ref_seq, ref_to_index


def entry_month(present: np.ndarray, observed: np.ndarray, k: int) -> tuple[int, bool, bool, bool]:
    """For one municipality's monthly series return
    (g, always_treated, entry_after_gap, ever_exit). g is the 1 based index
    of the first observed month with presence lasting k observed months."""
    obs_idx = np.where(observed)[0]
    if len(obs_idx) == 0:
        return 0, False, False, False
    p = present[obs_idx]
    if p[0]:
        return 0, True, False, False
    for j in range(len(obs_idx)):
        if p[j] and p[j:j + k].all() and (j + k <= len(obs_idx) or p[j:].all()):
            t0 = obs_idx[j]
            gap = t0 > 0 and not observed[t0 - 1]
            exit_ = (~p[j:]).any()
            return int(t0 + 1), False, bool(gap), bool(exit_)
    return 0, False, False, False


def build(start=C.START, end=C.END) -> pd.DataFrame:
    refs = ref_seq(start, end)
    T = len(refs)
    est = pd.read_parquet(C.INTERIM / "estban_muni_month.parquet")
    coop = pd.read_parquet(C.INTERIM / "coop_muni_month.parquet")
    avail = set(pd.read_csv(C.INTERIM / "coop_months_available.csv")["ref"])

    est = est.rename(columns={"codmun_ibge": "muni"})
    coop = coop.rename(columns={"codmun_ibge": "muni"})
    est["muni"] = est["muni"].astype("int64")

    # Universe: every municipality that ever shows up in ESTBAN
    munis = np.sort(est["muni"].unique())
    panel = pd.DataFrame({"muni": np.repeat(munis, T), "ref": np.tile(refs, len(munis))})
    panel = panel.merge(est, on=["muni", "ref"], how="left")
    panel = panel.merge(coop, on=["muni", "ref"], how="left")

    panel["coop_file_missing"] = ~panel["ref"].isin(avail)
    for c in ("coop_pa", "coop_n_inst"):
        panel[c] = panel[c].fillna(0).where(~panel["coop_file_missing"])
    panel["coop_present"] = (panel["coop_pa"] > 0).where(~panel["coop_file_missing"])

    # A municipality missing from an available ESTBAN month had no bank
    # branch that month: zero, not missing.
    outcomes = list(C.VERBETES)
    no_row = panel["estban_file_missing"].isna()
    panel.loc[no_row, outcomes + ["n_banks", "n_branches", "n_imputed"]] = 0.0
    panel["estban_file_missing"] = panel["estban_file_missing"].fillna(False).astype(bool)
    for c in ("uf", "municipio"):
        panel[c] = panel.groupby("muni")[c].transform(lambda s: s.ffill().bfill())

    panel["t"] = ref_to_index(panel["ref"], start)
    panel["year"] = panel["ref"] // 100
    panel["month"] = panel["ref"] % 100
    panel = panel.sort_values(["muni", "t"]).reset_index(drop=True)

    # ---------------------------------------------------------- treatment
    pres = panel["coop_present"].fillna(False).to_numpy(bool).reshape(len(munis), T)
    obs = (~panel["coop_file_missing"]).to_numpy(bool).reshape(len(munis), T)
    res = [entry_month(pres[i], obs[i], C.ENTRY_PERSIST_MONTHS) for i in range(len(munis))]
    tr = pd.DataFrame(res, columns=["g", "always_treated", "entry_after_gap", "ever_exit"])
    tr.insert(0, "muni", munis)
    panel = panel.merge(tr, on="muni", how="left")

    panel["treated_ever"] = panel["g"] > 0
    panel["post"] = (panel["treated_ever"] & (panel["t"] >= panel["g"])).astype(int)
    panel["rel_time"] = (panel["t"] - panel["g"]).where(panel["treated_ever"])
    panel["entry_ref"] = panel["g"].map(dict(zip(range(1, T + 1), refs))).astype("Int64")

    # ---------------------------------------------------------- outcomes
    for v in outcomes:
        x = panel[v]
        panel[f"log_{v}"] = np.log(x.where(x > 0))
        panel[f"asinh_{v}"] = np.arcsinh(x.clip(lower=0) / 1000.0)   # in R$ thousands

    ok = (panel["credit"] > 0) | panel["estban_file_missing"]
    panel["balanced"] = ok.groupby(panel["muni"]).transform("all").astype(bool)
    panel["has_bank"] = panel["n_banks"] > 0
    panel["did_sample"] = panel["balanced"] & ~panel["always_treated"]

    # ---------------------------------------------------------- write
    C.FINAL.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(C.FINAL / "panel.parquet", index=False)
    panel.to_csv(C.FINAL / "panel.csv", index=False)

    mt = panel.drop_duplicates("muni")[["muni", "uf", "municipio", "g", "entry_ref", "always_treated",
                                        "entry_after_gap", "ever_exit", "balanced", "did_sample"]]
    mt.to_csv(C.FINAL / "municipality_treatment.csv", index=False)
    s = mt[mt["did_sample"]]
    coh = (s[s["g"] > 0].assign(entry_year=lambda d: d["entry_ref"] // 100)
           .groupby("entry_year").size().rename("n_municipalities"))
    coh.to_csv(C.FINAL / "cohorts.csv")

    print(f"  panel: {len(munis):,} municipalities x {T} months = {len(panel):,} rows")
    print(f"  always treated (coop at start, excluded): {int(mt['always_treated'].sum()):,}")
    print(f"  balanced bank presence: {int(mt['balanced'].sum()):,}")
    print(f"  DiD sample: {len(s):,} municipalities; "
          f"treated {int((s['g'] > 0).sum()):,}, never treated {int((s['g'] == 0).sum()):,}")
    print("  entries by year (DiD sample):")
    for y, n in coh.items():
        print(f"    {y}: {n}")
    flags = int(s["entry_after_gap"].sum()), int(s["ever_exit"].sum())
    print(f"  entries right after a missing month: {flags[0]}; treated that later lose all coop PAs: {flags[1]}")
    return panel


if __name__ == "__main__":
    build()
