"""Step 3: service point files -> credit cooperative presence by
municipality and month.

Output:
  data/interim/coop_muni_month.parquet   (codmun_ibge, ref, coop_pa, coop_n_inst)
  data/interim/postos_layout_report.csv  (what was detected in each file)
  data/interim/name_match_report.csv     (fuzzy and failed name matches; CHECK THIS)

Older service point files have no IBGE code column, only municipality name
and UF, so names are matched to IBGE codes using, in order: IBGE codes
seen in newer files, your manual fixes, the IBGE list, ESTBAN names, and
finally a fuzzy match within the same UF.
"""
from __future__ import annotations

import difflib
import io
import json

import numpy as np
import pandas as pd

import config as C
from utils import find_month_file, iter_members, name_key, norm_col, ref_seq


# ---------------------------------------------------------------- reading
def _tables(name: str, raw: bytes):
    """Yield raw cell tables (DataFrame, header=None) from one file."""
    low = name.lower()
    if low.endswith(".xlsx") or raw[:4] == b"PK\x03\x04":
        sheets = pd.read_excel(io.BytesIO(raw), sheet_name=None, header=None, dtype=str, engine="openpyxl")
        yield from sheets.values()
    elif low.endswith(".xls") or raw[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        sheets = pd.read_excel(io.BytesIO(raw), sheet_name=None, header=None, dtype=str, engine="xlrd")
        yield from sheets.values()
    elif low.endswith((".csv", ".txt")):
        text = raw.decode("latin-1")
        sep = ";" if text.count(";") > text.count(",") else ","
        yield pd.read_csv(io.StringIO(text), sep=sep, header=None, dtype=str,
                          keep_default_na=False, engine="python", on_bad_lines="skip")


def _pick(cols: list[str], *tests) -> int | None:
    for test in tests:
        for i, c in enumerate(cols):
            if test(c):
                return i
    return None


def read_postos_file(path, ref: int) -> tuple[pd.DataFrame, dict]:
    rows, info = [], dict(ref=ref, file=path.name, sheets=0, header_found=False,
                          has_ibge_col=False, has_segment_col=False, columns="")
    for name, raw in iter_members(path):
        for tab in _tables(name, raw):
            info["sheets"] += 1
            tab = tab.fillna("")
            hdr = None
            for i in range(min(len(tab), 40)):
                if any(norm_col(v) == "CNPJ" for v in tab.iloc[i]):
                    hdr = i
                    break
            if hdr is None:
                continue
            cols = [norm_col(v) for v in tab.iloc[hdr]]
            info["header_found"] = True
            info["columns"] = " | ".join(c for c in cols if c)
            j = dict(
                cnpj=_pick(cols, lambda c: c == "CNPJ"),
                inst=_pick(cols, lambda c: "NOME INSTITUICAO" in c, lambda c: "INSTITUICAO" in c and "NOME" in c),
                seg=_pick(cols, lambda c: "SEGMENTO" in c),
                tipo=_pick(cols, lambda c: c.startswith("TIPO")),
                mun=_pick(cols, lambda c: c == "MUNICIPIO",
                          lambda c: c.startswith("MUNICIPIO") and "IBGE" not in c and "COD" not in c),
                uf=_pick(cols, lambda c: c == "UF"),
                ibge=_pick(cols, lambda c: "IBGE" in c),
            )
            if j["mun"] is None or j["uf"] is None:
                continue
            info["has_ibge_col"] |= j["ibge"] is not None
            info["has_segment_col"] |= j["seg"] is not None
            body = tab.iloc[hdr + 1:]
            d = pd.DataFrame({k: (body.iloc[:, i].astype(str).str.strip() if i is not None else "")
                              for k, i in j.items()})
            d = d[(d["mun"] != "") & (d["uf"].str.len() == 2)]
            for k in ("ibge", "cnpj"):   # Excel numbers can come back as "3550308.0"
                d[k] = d[k].astype(str).str.replace(r"\.0$", "", regex=True)
            rows.append(d)
    df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(
        columns=["cnpj", "inst", "seg", "tipo", "mun", "uf", "ibge"])
    df["ref"] = ref
    info["rows"] = len(df)
    return df, info


def is_coop(df: pd.DataFrame) -> pd.Series:
    """Credit cooperatives. 'Banco ... Cooperativo' segments are banks."""
    seg = df["seg"].map(norm_col)
    if (seg != "").any():
        return seg.str.contains("COOPERATIVA", regex=False) & ~seg.str.contains("BANCO", regex=False)
    inst = df["inst"].map(norm_col)
    return inst.str.contains(r"COOP|SICOOB|SICREDI|CRESOL|UNICRED|AILOS", regex=True) & \
        ~inst.str.contains("BANCO", regex=False)


# ---------------------------------------------------------------- names
def name_lookup(postos: pd.DataFrame) -> tuple[dict, dict]:
    """(UF, name_key) -> IBGE code, built from every source available.
    Returns the lookup and, per UF, the candidate names for fuzzy matching."""
    look: dict[tuple[str, str], int] = {}
    src: list[pd.DataFrame] = []

    ibge_file = C.RAW_IBGE / "municipios.json"
    if ibge_file.exists():
        js = json.loads(ibge_file.read_text(encoding="utf-8"))
        src.append(pd.DataFrame({"uf": [r["UF-sigla"] for r in js],
                                 "mun": [r["municipio-nome"] for r in js],
                                 "code": [int(r["municipio-id"]) for r in js]}))
    en = C.INTERIM / "estban_municipality_names.csv"
    if en.exists():
        e = pd.read_csv(en)
        src.append(pd.DataFrame({"uf": e["uf"], "mun": e["municipio"], "code": e["codmun_ibge"]}))
    with_code = postos[postos["ibge"].str.fullmatch(r"\d{7}", na=False)]
    if len(with_code):
        src.append(pd.DataFrame({"uf": with_code["uf"], "mun": with_code["mun"],
                                 "code": with_code["ibge"].astype(int)}))
    for s in src:
        for uf, mun, code in zip(s["uf"], s["mun"], s["code"]):
            look.setdefault((str(uf).upper(), name_key(mun)), int(code))

    fixes = C.MANUAL / "muni_name_fixes.csv"
    if fixes.exists():
        f = pd.read_csv(fixes, dtype=str).dropna(subset=["codmun_ibge"])
        for uf, mun, code in zip(f["uf"], f["name_in_file"], f["codmun_ibge"]):
            look[(uf.upper(), name_key(mun))] = int(code)   # manual wins

    by_uf: dict[str, dict[str, int]] = {}
    for (uf, k), code in look.items():
        by_uf.setdefault(uf, {})[k] = code
    return look, by_uf


def attach_ibge(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    look, by_uf = name_lookup(df)
    df = df.copy()
    df["uf"] = df["uf"].str.upper()
    df["key"] = df["mun"].map(name_key)
    code = pd.to_numeric(df["ibge"].where(df["ibge"].str.fullmatch(r"\d{7}", na=False)), errors="coerce")
    df["how"] = np.where(code.notna(), "ibge_col", "")
    pairs = df.loc[code.isna(), ["uf", "key", "mun"]].drop_duplicates(["uf", "key"])
    report = []
    found = {}
    for uf, key, mun in pairs.itertuples(index=False):
        if (uf, key) in look:
            found[(uf, key)] = (look[(uf, key)], "name")
            continue
        cands = by_uf.get(uf, {})
        best = difflib.get_close_matches(key, list(cands), n=1, cutoff=C.FUZZY_CUTOFF)
        if best:
            found[(uf, key)] = (cands[best[0]], "fuzzy")
            report.append(dict(uf=uf, name_in_file=mun, status="fuzzy", matched_key=best[0],
                               codmun_ibge=cands[best[0]]))
        else:
            report.append(dict(uf=uf, name_in_file=mun, status="UNMATCHED", matched_key="", codmun_ibge=""))
    idx = list(zip(df["uf"], df["key"]))
    fill = pd.Series([found.get(i, (np.nan, ""))[0] for i in idx], index=df.index)
    how = pd.Series([found.get(i, (np.nan, ""))[1] for i in idx], index=df.index)
    df["codmun_ibge"] = code.fillna(fill)
    df["how"] = df["how"].where(code.notna(), how)
    rep = pd.DataFrame(report, columns=["uf", "name_in_file", "status", "matched_key", "codmun_ibge"])
    if len(rep):
        n_rows = df.groupby(["uf", "mun"]).size().rename("n_rows").reset_index()
        rep = rep.merge(n_rows, left_on=["uf", "name_in_file"], right_on=["uf", "mun"], how="left").drop(columns="mun")
    return df, rep


# ---------------------------------------------------------------- build
def build(start=C.START, end=C.END) -> pd.DataFrame:
    refs = ref_seq(start, end)
    parts, infos, missing = [], [], []
    for ref in refs:
        p = find_month_file(C.RAW_POSTOS, ref, "POSTOS")
        if p is None:
            missing.append(ref)
            continue
        d, info = read_postos_file(p, ref)
        infos.append(info)
        if not info["header_found"]:
            print(f"  WARNING {p.name}: no header row with CNPJ found; see postos_layout_report.csv")
        parts.append(d)
    if not parts:
        raise SystemExit("No service point files found. Run fetch.py first or put them in " + str(C.RAW_POSTOS))
    if missing:
        print(f"  service point months missing: {missing}")
    allp = pd.concat(parts, ignore_index=True)
    allp["is_coop"] = is_coop(allp)
    coop = allp[allp["is_coop"]].copy()
    print(f"  {len(allp):,} service point rows, {len(coop):,} of them credit cooperatives")

    coop, rep = attach_ibge(coop)
    unmatched = coop["codmun_ibge"].isna()
    print(f"  IBGE code by: {coop['how'].replace('', 'unmatched').value_counts().to_dict()}")
    if unmatched.any():
        print(f"  WARNING: {unmatched.sum():,} coop PA rows unmatched; add them to data/manual/muni_name_fixes.csv")
    coop = coop[~unmatched]
    coop["codmun_ibge"] = coop["codmun_ibge"].astype("int64")

    out = (coop.groupby(["codmun_ibge", "ref"])
               .agg(coop_pa=("mun", "size"), coop_n_inst=("cnpj", "nunique"))
               .reset_index())
    lay = pd.DataFrame(infos)
    lay = lay.merge(allp.groupby("ref")["is_coop"].sum().rename("coop_rows"), left_on="ref", right_index=True, how="left")
    zero = lay.loc[lay["coop_rows"].fillna(0) == 0, "ref"].tolist()
    if zero:
        print(f"  WARNING: no cooperative rows in months {zero}; treated as missing months")

    C.INTERIM.mkdir(parents=True, exist_ok=True)
    out.to_parquet(C.INTERIM / "coop_muni_month.parquet", index=False)
    avail = sorted(set(lay["ref"]) - set(zero))
    pd.Series(avail, name="ref").to_csv(C.INTERIM / "coop_months_available.csv", index=False)
    lay.to_csv(C.INTERIM / "postos_layout_report.csv", index=False)
    rep.to_csv(C.INTERIM / "name_match_report.csv", index=False)
    if not (C.MANUAL / "muni_name_fixes.csv").exists():
        C.MANUAL.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(columns=["uf", "name_in_file", "codmun_ibge"]).to_csv(C.MANUAL / "muni_name_fixes.csv", index=False)
    print(f"  wrote coop_muni_month.parquet: {out['codmun_ibge'].nunique():,} municipalities ever with a coop PA")
    return out


if __name__ == "__main__":
    build()
