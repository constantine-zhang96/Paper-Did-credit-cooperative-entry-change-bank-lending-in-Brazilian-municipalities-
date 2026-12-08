"""Offline self test: fabricates raw files in the Central Bank layouts,
runs every build step and the estimation, and checks the results.

    python tests/selftest.py

Fake data features (each one exercises a real quirk):
  * ESTBAN zipped CSV, two title lines, ';' separated, Latin-1
  * one bank that does not report for a month (all accounts zero)
  * a cooperative bank in ESTBAN that must be dropped
  * service point files before 2020 as .xls with NO IBGE code column,
    later ones as .xlsx with "MUNICIPIO IBGE"
  * municipality names with and without accents / apostrophes
  * a "Banco Cooperativo" segment PA that must not count as a coop
  * municipalities with a coop at the start (always treated)
  * a true treatment effect of +0.05 log points on credit
"""
import io
import json
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TMP = Path(tempfile.mkdtemp(prefix="coop_did_selftest_"))
os.environ["COOP_DID_DATA"] = str(TMP / "data")
os.environ["COOP_DID_OUTPUT"] = str(TMP / "output")
sys.path.insert(0, str(HERE.parent))

import config as C  # noqa: E402
from utils import ref_seq, strip_accents  # noqa: E402

rng = np.random.default_rng(7)
REFS = ref_seq(C.START, C.END)
TRUE_EFFECT = 0.05
N_MUNI = 120
UFS = ["MG", "PR", "SP", "RS"]

# Municipalities: IBGE code, name (accented), UF, BCB code
munis = pd.DataFrame({
    "ibge": 3100000 + np.arange(N_MUNI) * 7,
    "name": [f"São José d'Água {i}" if i % 5 == 0 else f"Vila Nova {i}" for i in range(N_MUNI)],
    "uf": [UFS[i % 4] for i in range(N_MUNI)],
    "bcb": 9000 + np.arange(N_MUNI),
})
# treatment timing: 15 always treated, 50 enter between 2019 and 2023, rest never
order = rng.permutation(N_MUNI)
always = set(order[:15])
entry = {m: int(rng.integers(25, 80)) for m in order[15:65]}   # t index 25..79


def coop_pa(m, t):
    if m in always:
        return 2
    return 1 + (t > entry[m] + 6) if m in entry and t >= entry[m] else 0


# ---------------------------------------------------------------- ESTBAN
header = (HERE / "estban_header.txt").read_text(encoding="latin-1").strip()
cols = header.split(";")
banks = [("00000000", "BCO DO BRASIL S.A."), ("00360305", "CAIXA ECONOMICA FEDERAL"),
         ("60746948", "BCO BRADESCO S.A."), ("01181521", "BCO COOPERATIVO SICREDI S.A.")]
mu_fe = rng.normal(16, 1, N_MUNI)
C.RAW_ESTBAN.mkdir(parents=True, exist_ok=True)
for t, ref in enumerate(REFS, start=1):
    lines = ["ESTBAN (Documento 4500) por municipio ", "Data de geracao dos dados: 2024-09-02", header]
    for m in range(N_MUNI):
        r = munis.iloc[m]
        for b, (cnpj, bname) in enumerate(banks):
            if b == 2 and m % 3:      # Bradesco only in a third of munis
                continue
            post = m in entry and t >= entry[m]
            lc = mu_fe[m] + 0.004 * t + TRUE_EFFECT * post + rng.normal(0, 0.02) - b * 0.5
            vals = {c: "0" for c in cols if c.startswith("VERBETE")}
            vals["VERBETE_160_OPERACOES_DE_CREDITO"] = str(int(np.exp(lc)))
            vals["VERBETE_420_DEPOSITOS_DE_POUPANCA"] = str(int(np.exp(lc - 0.3)))
            vals["VERBETE_399_TOTAL_DO_ATIVO"] = str(int(np.exp(lc + 0.4)))
            if b == 2 and ref == 202003:  # non report month for one bank
                vals = {k: "0" for k in vals}
            row = {"#DATA_BASE": str(ref), "UF": r.uf, "CODMUN": str(r.bcb),
                   "MUNICIPIO": strip_accents(r["name"]).upper(), "CNPJ": cnpj,
                   "NOME_INSTITUICAO": bname, "AGEN_ESPERADAS": "1", "AGEN_PROCESSADAS": "1",
                   "CODMUN_IBGE": str(r.ibge), **vals}
            lines.append(";".join(row.get(c, "0") for c in cols) + ";")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{ref}_ESTBAN.CSV", "\r\n".join(lines).encode("latin-1"))
    (C.RAW_ESTBAN / f"{ref}_ESTBAN.csv.zip").write_bytes(buf.getvalue())

# ---------------------------------------------------------------- POSTOS
import xlwt  # noqa: E402

C.RAW_POSTOS.mkdir(parents=True, exist_ok=True)
for t, ref in enumerate(REFS, start=1):
    old = ref < 202001
    hdr = ["CNPJ", "NOME INSTITUIÇÃO", "SEGMENTO", "NOME POSTO", "TIPO", "MUNICÍPIO", "UF"] + \
          ([] if old else ["MUNICIPIO IBGE"])
    rows = []
    for m in range(N_MUNI):
        r = munis.iloc[m]
        # old files: names written differently (no apostrophe, accents kept)
        nm = r["name"].replace("'", " ") if old else r["name"].upper()
        for k in range(coop_pa(m, t)):
            rows.append(["12345678", "COOPERATIVA DE CREDITO SICOOB X", "Cooperativa de Crédito",
                         f"PA {k}", "PA", nm, r.uf] + ([] if old else [r.ibge]))
        rows.append(["00000000", "BANCO DO BRASIL", "Banco Múltiplo", "PAB", "PAB", nm, r.uf] + ([] if old else [r.ibge]))
        if m == 3:   # banco cooperativo PA, must NOT trigger treatment
            rows.append(["01181521", "BCO COOPERATIVO SICREDI", "Banco Comercial Cooperativo", "PA", "PA",
                         nm, r.uf] + ([] if old else [r.ibge]))
    title = [[f"Posição: {ref}"], []]
    buf = io.BytesIO()
    if old:
        wb = xlwt.Workbook()
        ws = wb.add_sheet("Postos")
        for i, row in enumerate(title + [hdr] + rows):
            for j, v in enumerate(row):
                ws.write(i, j, v)
        wb.save(buf)
        inner = f"{ref}POSTOS.xls"
    else:
        pd.DataFrame(title + [hdr] + rows).to_excel(buf, header=False, index=False)
        inner = f"{ref}POSTOS.xlsx"
    zb = io.BytesIO()
    with zipfile.ZipFile(zb, "w") as z:
        z.writestr(inner, buf.getvalue())
    (C.RAW_POSTOS / f"{ref}POSTOS.zip").write_bytes(zb.getvalue())

C.RAW_IBGE.mkdir(parents=True, exist_ok=True)
(C.RAW_IBGE / "municipios.json").write_text(json.dumps([
    {"municipio-id": int(r.ibge), "municipio-nome": r.name, "UF-sigla": r.uf} for r in munis.itertuples(index=False)
]), encoding="utf-8")

# ---------------------------------------------------------------- run
import build_coops  # noqa: E402
import build_estban  # noqa: E402
import build_panel  # noqa: E402
import estimate  # noqa: E402

print("== estban =="); build_estban.build()
print("== coops ==");  build_coops.build()
print("== panel ==");  panel = build_panel.build()
print("== estimate =="); estimate.run()

# ---------------------------------------------------------------- checks
mt = pd.read_csv(C.FINAL / "municipality_treatment.csv").set_index("muni")
code = dict(zip(range(N_MUNI), munis["ibge"]))
assert all(mt.loc[code[m], "always_treated"] for m in always), "always treated wrong"
bad = [m for m, g in entry.items() if mt.loc[code[m], "g"] != g]
assert not bad, f"entry month wrong for {bad[:5]}"
never = set(range(N_MUNI)) - always - set(entry)
assert all(mt.loc[code[m], "g"] == 0 for m in never), "never treated wrong (banco cooperativo counted?)"
res = pd.read_csv(C.OUTPUT / "did_results.csv")
att = res[(res["model"] == "log_credit | did2s static")]["Estimate"].iloc[0]
assert abs(att - TRUE_EFFECT) < 0.01, f"did2s ATT {att:.4f} far from {TRUE_EFFECT}"
est = pd.read_parquet(C.INTERIM / "estban_muni_month.parquet")
assert est["n_imputed"].sum() > 0, "non report month was not imputed"
print(f"\nSELF TEST PASSED  (did2s ATT on log credit = {att:.4f}, true = {TRUE_EFFECT})")
print(f"outputs in {TMP}")
if "--keep" not in sys.argv:
    shutil.rmtree(TMP)
