"""Step 2: ESTBAN files -> bank outcomes by municipality and month.

Output: data/interim/estban_muni_month.parquet with one row per
(codmun_ibge, ref): summed outcomes across banks, bank and branch counts,
and how many bank cells were imputed.
"""
from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd

import config as C
from utils import find_month_file, iter_members, norm_col, parse_br_number, ref_seq, ref_to_index

ID_COLS = {
    "DATA_BASE": "data_base",
    "UF": "uf",
    "CODMUN": "codmun_bcb",
    "MUNICIPIO": "municipio",
    "CNPJ": "cnpj",
    "NOME_INSTITUICAO": "bank_name",
    "AGEN_PROCESSADAS": "n_branches",
    "CODMUN_IBGE": "codmun_ibge",
}


def read_estban_file(path, ref: int) -> pd.DataFrame:
    """One ESTBAN municipality file -> tidy frame (one row per bank x muni)."""
    name, raw = next((n, b) for n, b in iter_members(path) if not n.lower().endswith((".txt", ".pdf")))
    text = raw.decode("latin-1")
    lines = text.splitlines()
    try:
        h = next(i for i, ln in enumerate(lines[:20]) if norm_col(ln).startswith("DATA_BASE"))
    except StopIteration:
        raise ValueError(f"{path.name}: no DATA_BASE header line in the first 20 lines")
    df = pd.read_csv(io.StringIO("\n".join(lines[h:])), sep=";", dtype=str,
                     keep_default_na=False, engine="python", index_col=False)
    df.columns = [norm_col(c) for c in df.columns]
    df = df.loc[:, [c for c in df.columns if c and not c.startswith("UNNAMED")]]

    # verbete columns: key on the first account code in the header
    verb_cols = [c for c in df.columns if c.startswith("VERBETE_")]
    nums = {c: parse_br_number(df[c]) for c in verb_cols}
    out = pd.DataFrame({ID_COLS[c]: df[c] for c in ID_COLS if c in df.columns})
    out["row_abs_total"] = np.nansum(np.abs(np.column_stack(list(nums.values()))), axis=1) if nums else 0.0

    for var, code in C.VERBETES.items():
        cands = [c for c in verb_cols if re.match(rf"VERBETE_{code}(_|$)", c)]
        single = [c for c in cands if "+" not in c]
        col = (single or cands or [None])[0]
        out[var] = nums[col] if col else np.nan

    out["ref"] = ref
    for c in ("codmun_ibge", "codmun_bcb"):
        if c in out:
            out[c] = pd.to_numeric(out[c], errors="coerce").astype("Int64")
        else:
            out[c] = pd.array([pd.NA] * len(out), dtype="Int64")
    out["n_branches"] = pd.to_numeric(out.get("n_branches"), errors="coerce")
    out["cnpj"] = out["cnpj"].astype(str).str.strip().str.zfill(8)
    return out


def _interp_wide(w: np.ndarray, max_gap: int) -> np.ndarray:
    """Interpolate interior NaN runs of length <= max_gap along axis 1.
    Longer interior runs and anything outside first..last observation are
    left as NaN."""
    out = w.copy()
    T = w.shape[1]
    t = np.arange(T)
    for i in np.where(np.isnan(w).any(axis=1))[0]:
        y = w[i]
        ok = ~np.isnan(y)
        if ok.sum() < 2:
            continue
        first, last = t[ok][0], t[ok][-1]
        yi = np.interp(t, t[ok], y[ok])
        gap = ~ok & (t > first) & (t < last)
        # run lengths of the gaps
        run_id = np.cumsum(np.r_[True, gap[1:] != gap[:-1]])
        lens = pd.Series(gap).groupby(run_id).transform("sum").to_numpy()
        fill = gap & (lens <= max_gap)
        out[i, fill] = yi[fill]
    return out


def build(start=C.START, end=C.END) -> pd.DataFrame:
    refs = ref_seq(start, end)
    parts, missing = [], []
    for ref in refs:
        p = find_month_file(C.RAW_ESTBAN, ref, "ESTBAN")
        if p is None:
            missing.append(ref)
            continue
        parts.append(read_estban_file(p, ref))
    if not parts:
        raise SystemExit("No ESTBAN files found. Run fetch.py first or put the files in " + str(C.RAW_ESTBAN))
    if missing:
        print(f"  ESTBAN months missing (left as gaps): {missing}")
    df = pd.concat(parts, ignore_index=True)
    print(f"  read {len(parts)} ESTBAN months, {len(df):,} bank x municipality rows")

    # Fill the IBGE code from the BCB municipality code where a file lacks it
    xw = df.dropna(subset=["codmun_ibge", "codmun_bcb"]).drop_duplicates("codmun_bcb")
    xw = xw.set_index("codmun_bcb")["codmun_ibge"]
    need = df["codmun_ibge"].isna()
    if need.any():
        df.loc[need, "codmun_ibge"] = df.loc[need, "codmun_bcb"].map(xw)
        print(f"  filled {need.sum() - df['codmun_ibge'].isna().sum():,} IBGE codes from BCB codes")
    lost = df["codmun_ibge"].isna().sum()
    if lost == len(df):
        raise SystemExit("ESTBAN: no IBGE municipality codes parsed; check the file layout (columns shifted?)")
    if lost:
        print(f"  WARNING: {lost:,} rows without an IBGE code dropped")
        df = df.dropna(subset=["codmun_ibge"])

    if C.EXCLUDE_COOP_BANKS:
        cb = df["bank_name"].str.upper().str.contains(C.COOP_BANK_PATTERN, regex=True, na=False)
        if cb.any():
            print(f"  dropping cooperative banks: {sorted(df.loc[cb, 'bank_name'].unique())}")
        df = df.loc[~cb]

    # Non report: institution with every account zero across all its
    # municipalities in a month
    tot = df.groupby(["cnpj", "ref"])["row_abs_total"].transform("sum")
    df["nonreport"] = tot.eq(0)
    nr = df.loc[df["nonreport"], ["cnpj", "ref"]].drop_duplicates()
    print(f"  {len(nr):,} institution months flagged as non report")

    outcomes = list(C.VERBETES)
    df.loc[df["nonreport"], outcomes] = np.nan
    df = (df.groupby(["cnpj", "codmun_ibge", "ref"], as_index=False)
            .agg({**{v: lambda s: s.sum(min_count=1) for v in outcomes},
                  "n_branches": "sum", "uf": "first", "municipio": "first"}))

    # Wide per outcome: rows = bank x muni, cols = month. A bank that is
    # absent from a muni for a short stretch (or did not report) gets its
    # interior gap interpolated; outside its first..last month it is zero.
    T = len(refs)
    df["t"] = ref_to_index(df["ref"], start) - 1
    keys = df[["cnpj", "codmun_ibge"]].drop_duplicates().reset_index(drop=True)
    keys["k"] = np.arange(len(keys))
    df = df.merge(keys, on=["cnpj", "codmun_ibge"])
    imputed = np.zeros((len(keys), T), dtype=bool)
    present = np.zeros((len(keys), T), dtype=bool)
    present[df["k"], df["t"]] = True
    filled = {}
    for v in outcomes:
        w = np.full((len(keys), T), np.nan)
        w[df["k"], df["t"]] = df[v].to_numpy(dtype=float)
        wi = _interp_wide(w, C.MAX_INTERP_GAP)
        imputed |= np.isnan(w) & ~np.isnan(wi)
        filled[v] = np.nan_to_num(wi, nan=0.0)

    # Municipality totals by month
    muni_codes = keys["codmun_ibge"].to_numpy()
    um, inv = np.unique(muni_codes, return_inverse=True)
    res = {"codmun_ibge": np.repeat(um, T), "ref": np.tile(refs, len(um))}
    for v in outcomes:
        agg = np.zeros((len(um), T))
        np.add.at(agg, inv, filled[v])
        res[v] = agg.ravel()
    active = (filled["total_assets"] != 0) | (filled["credit"] != 0) | present
    for name, arr in (("n_banks", active), ("n_imputed", imputed)):
        agg = np.zeros((len(um), T))
        np.add.at(agg, inv, arr.astype(float))
        res[name] = agg.ravel()
    out = pd.DataFrame(res)

    br = df.groupby(["codmun_ibge", "ref"], as_index=False)["n_branches"].sum()
    out = out.merge(br, on=["codmun_ibge", "ref"], how="left")
    out["n_branches"] = out["n_branches"].fillna(0)
    names = df.sort_values("ref").groupby("codmun_ibge")[["uf", "municipio"]].last()
    out = out.merge(names, left_on="codmun_ibge", right_index=True, how="left")
    out.loc[out["ref"].isin(missing), outcomes + ["n_banks", "n_branches"]] = np.nan
    out["estban_file_missing"] = out["ref"].isin(missing)

    C.INTERIM.mkdir(parents=True, exist_ok=True)
    out.to_parquet(C.INTERIM / "estban_muni_month.parquet", index=False)
    # municipality names from ESTBAN feed the name crosswalk for old PA files
    names.reset_index().to_csv(C.INTERIM / "estban_municipality_names.csv", index=False)
    print(f"  wrote estban_muni_month.parquet: {out['codmun_ibge'].nunique():,} municipalities x {T} months")
    return out


if __name__ == "__main__":
    build()
