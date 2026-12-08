"""Step 1: download the raw files.

* ESTBAN by municipality, one file per month
* Service points (Postos de Atendimento), one file per month
* IBGE municipality list (used to attach IBGE codes to old files)

Files you already downloaded by hand can be dropped into data/raw/estban and
data/raw/postos; any file whose name contains the month (AAAAMM) and
"ESTBAN" or "POSTOS" is picked up and never downloaded again.
"""
from __future__ import annotations

import csv
import time
from datetime import datetime
from pathlib import Path

import requests

import config as C
from utils import find_month_file, is_zip, ref_seq


def _get(url: str) -> bytes | None:
    """GET with retries. None when the file is not published (403/404 or
    an HTML page instead of a file)."""
    last = None
    for i in range(C.HTTP_TRIES):
        try:
            r = requests.get(url, timeout=C.HTTP_TIMEOUT, headers={"User-Agent": C.USER_AGENT})
            if r.status_code in (403, 404):
                return None
            if r.status_code >= 500 or r.status_code == 429:
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            if "text/html" in r.headers.get("content-type", "") and not url.endswith("nivelado"):
                return None
            return r.content
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as e:
            last = e
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"Could not download {url}: {last}")


def _save(dest: Path, body: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(body)
    tmp.replace(dest)


def fetch_estban(refs, force=False, log=None):
    for ref in refs:
        local = find_month_file(C.RAW_ESTBAN, ref, "ESTBAN")
        if local and not force:
            _log(log, "estban", ref, "cached", local.name)
            continue
        got = False
        for name in C.ESTBAN_NAMES:
            url = C.ESTBAN_BASE + name.format(ref=ref)
            body = _get(url)
            if body is None:
                continue
            # keep the bytes as served; readers sniff zip vs csv
            fname = name.format(ref=ref)
            if fname.lower().endswith(".zip") and not is_zip(body):
                fname = f"{ref}_ESTBAN.csv"
            _save(C.RAW_ESTBAN / fname, body)
            _log(log, "estban", ref, "downloaded", fname, len(body))
            got = True
            break
        if not got:
            _log(log, "estban", ref, "MISSING", "")


def fetch_postos(refs, force=False, log=None):
    for ref in refs:
        local = find_month_file(C.RAW_POSTOS, ref, "POSTOS")
        if local and not force:
            _log(log, "postos", ref, "cached", local.name)
            continue
        got = False
        for pat in C.POSTOS_URLS:
            body = _get(pat.format(ref=ref))
            if body is None:
                continue
            fname = f"{ref}POSTOS.zip" if is_zip(body) else f"{ref}POSTOS.xlsx"
            _save(C.RAW_POSTOS / fname, body)
            _log(log, "postos", ref, "downloaded", fname, len(body))
            got = True
            break
        if not got:
            _log(log, "postos", ref, "MISSING", "")


def fetch_ibge(force=False, log=None):
    dest = C.RAW_IBGE / "municipios.json"
    if dest.exists() and not force:
        _log(log, "ibge", 0, "cached", dest.name)
        return
    try:
        body = _get(C.IBGE_URL)
    except RuntimeError as e:
        body = None
        print(f"  IBGE list not downloaded ({e}). Name matching will rely on ESTBAN names.")
    if body:
        _save(dest, body)
        _log(log, "ibge", 0, "downloaded", dest.name, len(body))
    else:
        _log(log, "ibge", 0, "MISSING", "")


def _log(log, source, ref, status, fname, size=None):
    if status != "cached":
        extra = f" ({size / 1e6:.1f} MB)" if size else ""
        print(f"  {source:6s} {ref or '':>6} {status:10s} {fname}{extra}")
    if log is not None:
        log.append(dict(source=source, ref=ref, status=status, file=fname,
                        at=datetime.now().isoformat(timespec="seconds")))


def run(force=False, start=C.START, end=C.END):
    refs = ref_seq(start, end)
    log: list[dict] = []
    print(f"Fetching {len(refs)} months, {start} to {end}")
    fetch_ibge(force, log)
    fetch_estban(refs, force, log)
    fetch_postos(refs, force, log)

    out = C.DATA / "raw" / "fetch_log.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["source", "ref", "status", "file", "at"])
        w.writeheader()
        w.writerows(log)
    for src in ("estban", "postos"):
        miss = [r["ref"] for r in log if r["source"] == src and r["status"] == "MISSING"]
        have = sum(1 for r in log if r["source"] == src and r["status"] != "MISSING")
        print(f"{src}: {have} months available" + (f", missing {miss}" if miss else ""))
    print(f"Log written to {out}")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true", help="re-download even if cached")
    a = p.parse_args()
    run(force=a.force)
