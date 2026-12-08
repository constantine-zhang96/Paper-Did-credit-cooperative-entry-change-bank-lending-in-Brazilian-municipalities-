"""Small shared helpers."""
from __future__ import annotations

import io
import re
import unicodedata
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------- months
def ref_seq(start: int, end: int) -> list[int]:
    """All AAAAMM months from start to end, inclusive."""
    out, y, m = [], start // 100, start % 100
    while y * 100 + m <= end:
        out.append(y * 100 + m)
        m += 1
        if m > 12:
            y, m = y + 1, 1
    return out


def ref_to_index(ref, start: int) -> np.ndarray:
    """Month counter with START = 1."""
    ref = np.asarray(ref, dtype="int64")
    return (ref // 100 - start // 100) * 12 + (ref % 100 - start % 100) + 1


def ref_from_name(name: str) -> int | None:
    m = re.search(r"(20\d{2})(0[1-9]|1[0-2])", name)
    return int(m.group(0)) if m else None


# ---------------------------------------------------------------- text
def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def norm_col(s) -> str:
    """Header normalizer: no accents, upper case, single spaces."""
    s = strip_accents(str(s)).upper().replace("#", "")
    return re.sub(r"\s+", " ", s).strip()


def name_key(s) -> str:
    """Municipality name key: no accents, letters and digits only.

    "Olho-d'Agua do Borges", "OLHO D AGUA DO BORGES" and "OLHO DAGUA DO
    BORGES" all map to the same key.
    """
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    return re.sub(r"[^A-Z0-9]", "", strip_accents(str(s)).upper())


# ---------------------------------------------------------------- numbers
_GROUPED = re.compile(r"^-?\d{1,3}(\.\d{3})+$")


def parse_br_number(s: pd.Series) -> pd.Series:
    """Parse numbers written either as 1234567, 1.234.567 or 1.234,56."""
    s = s.astype("string").str.strip().replace({"": pd.NA, "-": pd.NA})
    has_comma = s.str.contains(",", regex=False, na=False)
    grouped = s.str.match(_GROUPED, na=False)
    s = s.mask(has_comma, s.str.replace(".", "", regex=False).str.replace(",", ".", regex=False))
    s = s.mask(~has_comma & grouped, s.str.replace(".", "", regex=False))
    return pd.to_numeric(s, errors="coerce")


# ---------------------------------------------------------------- files
def is_zip(b: bytes) -> bool:
    return b[:4] == b"PK\x03\x04"


def iter_members(path: Path):
    """Yield (member_name, bytes). A zip yields its files; anything else
    yields itself. Trusts the bytes, not the extension (the Central Bank has
    served plain CSV under a .zip name)."""
    raw = path.read_bytes()
    if is_zip(raw):
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            for name in z.namelist():
                if not name.endswith("/"):
                    yield name, z.read(name)
    else:
        yield path.name, raw


def find_month_file(folder: Path, ref: int, token: str) -> Path | None:
    """Find a local file for month `ref` whose name contains `token`
    (case insensitive), e.g. 201703_ESTBAN.csv.zip or 201703POSTOS.zip."""
    if not folder.exists():
        return None
    hits = [
        p for p in folder.iterdir()
        if p.is_file() and str(ref) in p.name and token.upper() in p.name.upper()
        and not p.name.startswith(".")
    ]
    return sorted(hits, key=lambda p: (len(p.name), p.name))[0] if hits else None
