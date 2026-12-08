# Credit cooperative entry and bank lending in Brazilian municipalities, 2017 to 2023

Data pipeline for a staggered difference in differences: municipality by month
panel of incumbent bank credit and savings (ESTBAN) merged with the month a
credit cooperative first opens a service point (BCB service point registry).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python tests/selftest.py      # offline check, about 20 seconds, should print SELF TEST PASSED
```

## Run

```bash
python run.py                    # fetch, build, estimate
python run.py --steps fetch      # only download
python run.py --steps build      # rebuild everything from raw files on disk
python run.py --steps estimate
python run.py --start 201801 --end 202212   # different window
```

Already downloaded some files by hand? Put them in `data/raw/estban/` and
`data/raw/postos/`. Any file whose name contains the month (`AAAAMM`) and
`ESTBAN` or `POSTOS` is used as is and never downloaded again. Zipped or not,
csv/xls/xlsx all work.

## Sources

| What | URL pattern |
|---|---|
| ESTBAN by municipality | `https://www.bcb.gov.br/content/estatisticas/estatistica_bancaria_estban/municipio/{AAAAMM}_ESTBAN.csv.zip` (older names `.ZIP`, `.csv` are tried too, as in estbanr) |
| Service points (PAs) | `https://www.bcb.gov.br/content/estabilidadefinanceira/agenciasconsorcio/postos/{AAAAMM}POSTOS.zip` |
| IBGE municipality list | `https://servicodados.ibge.gov.br/api/v1/localidades/municipios?view=nivelado` |

Credit cooperatives only register service points (PAs and electronic PAs),
never "agências", so the PA file is where entry appears.

## Steps and outputs

| Step | Script | Output |
|---|---|---|
| fetch | `fetch.py` | `data/raw/...`, `data/raw/fetch_log.csv` |
| estban | `build_estban.py` | `data/interim/estban_muni_month.parquet` |
| coops | `build_coops.py` | `data/interim/coop_muni_month.parquet`, `postos_layout_report.csv`, `name_match_report.csv` |
| panel | `build_panel.py` | `data/final/panel.parquet` + `.csv`, `municipality_treatment.csv`, `cohorts.csv` |
| estimate | `estimate.py` (+ `did_np.py`) | `output/did_results.csv`, `output/event_study_coefs.csv`, `output/event_study_credit.png`, `output/event_study_savings.png` |

All settings (window, outcomes, persistence rule, event window) live in `config.py`.

## Decisions built in (change in config.py)

* **Outcomes**: COSIF 160 (credit operations) and 420 (savings deposits),
  summed across banks in the municipality. Also carried: 161, 162, 163 (rural),
  169 (housing), 432 (time deposits), 399 (total assets). Logs are missing
  when the level is zero; `asinh_*` versions are there too.
* **Cooperative banks dropped from the bank side** (Banco Cooperativo Sicredi,
  Banco Sicoob). On the PA side, a segment containing "Cooperativa" but also
  "Banco" counts as a bank, not a cooperative.
* **Non reporting**: a bank with every account at zero in a month did not
  report. Those cells, and short absences of a bank from a municipality, are
  interpolated if the gap is 3 months or less (`MAX_INTERP_GAP`).
  `n_imputed` counts imputed bank cells per municipality month.
* **Entry month `g`**: first month with at least one cooperative PA that
  persists 3 consecutive observed months (`ENTRY_PERSIST_MONTHS`). Treatment
  is absorbing. `ever_exit` flags municipalities that later lose all PAs.
* **Always treated** municipalities (coop PA already there in January 2017)
  are excluded from the DiD sample.
* **Balanced bank presence**: the DiD sample keeps municipalities with
  positive bank credit in every month, so a bank closing its only branch
  does not show up as a fall of minus infinity in log credit.

## Check these after the first real run

1. `data/interim/postos_layout_report.csv`: every month should have
   `header_found = True` and a plausible number of `coop_rows`. A month with
   zero cooperative rows is treated as missing.
2. `data/interim/name_match_report.csv`: older PA files have no IBGE code,
   so names are matched. Review every `fuzzy` row; for `UNMATCHED` rows add
   a line to `data/manual/muni_name_fixes.csv` (`uf,name_in_file,codmun_ibge`)
   and rerun `python run.py --steps build`.
3. `data/final/cohorts.csv`: entries by year. Your proposal says more than
   500 municipalities gain a cooperative in 2019 to 2023; this is the number
   to compare.

## Estimators

`estimate.py` runs, for log credit and log savings:

* static TWFE `y ~ post | muni + month`, SEs clustered by municipality
* static and event study **did2s** (Gardner 2022, via pyfixest), which
  estimates the fixed effects only on not yet treated and never treated
  observations. With staggered entry and effects that change over time, plain
  TWFE uses already treated municipalities as controls and can be biased;
  did2s matches the "not yet treated" comparison in the proposal.

Report did2s as the main estimate and TWFE as the textbook benchmark.

### Backend (pyfixest or numpy)

`estimate.py` uses pyfixest when it loads, and otherwise the pure numpy
estimators in `did_np.py`. The log line `backend: ...` tells you which one
ran. Both give the same results: on a test panel with staggered, growing
effects and missing rows, point estimates agree to 1e-7 and standard errors
to within 0.02%. The numpy backend needs nothing compiled beyond numpy and
pandas, which matters on Windows with Smart App Control, which blocks
pyfixest's compiled `_core_impl` module ("An Application Control policy has
blocked this file"). To force one backend, set `ESTIMATION_BACKEND` in
`config.py` (or the `COOP_DID_BACKEND` environment variable) to `numpy` or
`pyfixest`.

If matplotlib cannot load, the plots are skipped and the event study
coefficients are still written to `output/event_study_coefs.csv`.
