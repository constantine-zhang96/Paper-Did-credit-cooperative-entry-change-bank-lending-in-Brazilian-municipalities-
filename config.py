"""Settings for the credit cooperative entry DiD pipeline.

Edit the values here rather than inside the step scripts.
Set the environment variable COOP_DID_DATA to point the whole pipeline at a
different data folder (the self test does this).
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("COOP_DID_DATA", ROOT / "data"))

RAW_ESTBAN = DATA / "raw" / "estban"      # monthly ESTBAN municipality files
RAW_POSTOS = DATA / "raw" / "postos"      # monthly service point (PA) files
RAW_IBGE = DATA / "raw" / "ibge"          # IBGE municipality list
MANUAL = DATA / "manual"                  # your hand fixes (name crosswalk)
INTERIM = DATA / "interim"
FINAL = DATA / "final"
OUTPUT = Path(os.environ.get("COOP_DID_OUTPUT", ROOT / "output"))

# Sample window, as AAAAMM
START = 201701
END = 202312

# ---------------------------------------------------------------- sources
# ESTBAN: the Central Bank has used several file names over the years, so
# each month tries these in order (same logic as the estbanr R package).
ESTBAN_BASE = "https://www.bcb.gov.br/content/estatisticas/estatistica_bancaria_estban/municipio/"
ESTBAN_NAMES = ["{ref}_ESTBAN.csv.zip", "{ref}_ESTBAN.ZIP", "{ref}_ESTBAN.csv"]

# Service points (Postos de Atendimento). Credit cooperatives only have PAs
# and electronic PAs, never "agencias", so this file is where entry shows up.
POSTOS_URLS = [
    "https://www.bcb.gov.br/content/estabilidadefinanceira/agenciasconsorcio/postos/{ref}POSTOS.zip",
]

IBGE_URL = "https://servicodados.ibge.gov.br/api/v1/localidades/municipios?view=nivelado"

HTTP_TIMEOUT = 300
HTTP_TRIES = 3
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)

# ---------------------------------------------------------------- outcomes
# ESTBAN account codes (COSIF verbetes) kept as outcomes.
# 160 and 420 are the two main outcomes in the proposal; the rest are cheap
# to carry and useful for heterogeneity (rural credit matters a lot for coops).
VERBETES = {
    "credit": "160",          # Operacoes de credito (total)
    "loans": "161",           # Emprestimos e titulos descontados
    "financing": "162",       # Financiamentos
    "rural_credit": "163",    # Financiamentos rurais
    "housing_credit": "169",  # Financiamentos imobiliarios
    "savings": "420",         # Depositos de poupanca
    "time_deposits": "432",   # Depositos a prazo
    "total_assets": "399",    # Total do ativo
}
MAIN_OUTCOMES = ["credit", "savings"]

# Drop cooperative banks (Banco Cooperativo Sicredi, Banco Sicoob/Bancoob)
# from the bank side, so the outcome is incumbent commercial bank activity.
EXCLUDE_COOP_BANKS = True
COOP_BANK_PATTERN = r"COOPERATIV|SICOOB|SICREDI|BANCOOB|CRESOL|UNICRED"

# Non reporting: an institution with every account at zero in a month did
# not report. Those cells are set to missing and interior gaps of at most
# this many months are linearly interpolated (estbanr does the same).
MAX_INTERP_GAP = 3

# ---------------------------------------------------------------- treatment
# A municipality is "treated" in the first month it has at least one
# credit cooperative service point, provided the presence lasts this many
# consecutive observed months (guards against one month registry glitches).
ENTRY_PERSIST_MONTHS = 3

# Fuzzy name matching cutoff when an old service point file has no IBGE
# code and the exact name lookup fails. Every fuzzy match is written to a
# report so you can check it.
FUZZY_CUTOFF = 0.90

# ---------------------------------------------------------------- estimation
EVENT_WINDOW = (-24, 36)  # months; endpoints are binned

# "auto": pyfixest if it loads, else the pure numpy estimators in did_np.py
# "numpy": always numpy (no compiled extensions beyond numpy/pandas)
# "pyfixest": always pyfixest (error if it cannot load)
ESTIMATION_BACKEND = os.environ.get("COOP_DID_BACKEND", "auto")
