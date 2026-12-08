"""Pure numpy versions of the estimators in estimate.py.

Used automatically when pyfixest cannot be imported (for example when
Windows Application Control / Smart App Control blocks its compiled
extension). Needs nothing beyond numpy and pandas.

  twfe(df, y, xcols)   y ~ x | muni + t, CRV1 SEs clustered by muni
  did2s(df, y, xcols)  Gardner (2022) two stage DiD, GMM cluster SEs

Both return a DataFrame with Estimate, Std. Error, t value, Pr(>|t|),
2.5%, 97.5% indexed by term, the same columns pyfixest's tidy() gives.
Checked against pyfixest: identical point estimates; standard errors
identical for did2s and equal up to the small sample factor for TWFE.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _codes(s: pd.Series) -> tuple[np.ndarray, int]:
    c, u = pd.factorize(s, sort=True)
    return c.astype(np.int64), len(u)


def _gmean(v: np.ndarray, g: np.ndarray, n: int, cnt: np.ndarray) -> np.ndarray:
    return np.bincount(g, weights=v, minlength=n) / cnt


def demean(M: np.ndarray, ids: list[tuple[np.ndarray, int]], tol=1e-10, maxit=5000) -> np.ndarray:
    """Sweep out several sets of fixed effects (alternating projections)."""
    X = np.array(M, dtype=float, copy=True)
    if X.ndim == 1:
        X = X[:, None]
    cnts = [np.maximum(np.bincount(g, minlength=n), 1) for g, n in ids]
    for _ in range(maxit):
        for (g, n), c in zip(ids, cnts):
            for j in range(X.shape[1]):
                X[:, j] -= _gmean(X[:, j], g, n, c)[g]
        g0, n0 = ids[0]
        worst = max(np.abs(_gmean(X[:, j], g0, n0, cnts[0])).max() for j in range(X.shape[1]))
        if worst < tol:
            break
    return X


def _tidy(terms, b, V, dof) -> pd.DataFrame:
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        tv = b / se
    # t distribution with dof = G - 1, as pyfixest does for clustered SEs
    p = np.array([_t_sf(abs(x), dof) * 2 for x in tv])
    q = _t_ppf(0.975, dof)
    out = pd.DataFrame({"Estimate": b, "Std. Error": se, "t value": tv, "Pr(>|t|)": p,
                        "2.5%": b - q * se, "97.5%": b + q * se}, index=pd.Index(terms, name="Coefficient"))
    out.attrs["vcov"] = V   # full covariance matrix, for joint tests
    out.attrs["n_clusters"] = dof + 1
    return out


def lincom_test(t: pd.DataFrame, terms, weights) -> tuple[float, float, float]:
    """Estimate and test one linear combination sum(w_k * b_k) = 0.
    Returns (estimate, standard error, two sided p value; t with G - 1 df).
    Used for the pre-trend checks (average pre-entry gap, pre-entry slope):
    in simulations at this sample size these reject about 5% of the time
    under true parallel trends, unlike a joint test of all 23 leads."""
    idx = [list(t.index).index(x) for x in terms]
    w = np.asarray(weights, dtype=float)
    b = t["Estimate"].to_numpy()[idx]
    V = t.attrs["vcov"][np.ix_(idx, idx)]
    est, se = float(w @ b), float(np.sqrt(w @ V @ w))
    G = t.attrs.get("n_clusters", 1000)
    if not np.isfinite(se) or se <= 1e-10 * max(1.0, abs(est)) or se < 1e-14:
        return est, se, float("nan")      # outcome does not vary: no test possible
    return est, se, 2 * _t_sf(abs(est / se), G - 1)


def wald_test(t: pd.DataFrame, terms) -> tuple[float, int, float]:
    """Joint test that the listed coefficients are all zero.
    Returns (chi2 statistic, df, p value). Over-rejects in finite samples when
    there are many restrictions; prefer lincom_test for pre-trend checks."""
    idx = [list(t.index).index(x) for x in terms]
    b = t["Estimate"].to_numpy()[idx]
    V = t.attrs["vcov"][np.ix_(idx, idx)]
    w = float(b @ np.linalg.pinv(V) @ b)
    return w, len(idx), chi2_sf(w, len(idx))


def chi2_sf(x: float, k: int) -> float:
    """Upper tail of the chi-squared distribution (regularized gamma Q)."""
    a, z = k / 2.0, x / 2.0
    if z <= 0:
        return 1.0
    lg = a * math.log(z) - z - math.lgamma(a)
    if z < a + 1:                      # series for P, return 1 - P
        term = s = 1.0 / a
        n = a
        for _ in range(1000):
            n += 1
            term *= z / n
            s += term
            if abs(term) < abs(s) * 1e-15:
                break
        return max(0.0, 1.0 - s * math.exp(lg))
    b = z + 1 - a                      # continued fraction for Q
    c, d = 1e300, 1 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = b + an / c
        c = c if abs(c) > 1e-300 else 1e-300
        de = d * c
        h *= de
        if abs(de - 1) < 1e-15:
            break
    return math.exp(lg) * h


def _t_sf(x, df):
    """Survival function of Student t (regularized incomplete beta)."""
    return 0.5 * _betainc(df / 2.0, 0.5, df / (df + x * x))


def _betainc(a, b, x):
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
    front = math.exp(lbeta + a * math.log(x) + b * math.log(1 - x))
    if x < (a + 1) / (a + b + 2):
        return front * _cf(a, b, x) / a
    return 1 - front * _cf(b, a, 1 - x) / b


def _cf(a, b, x, maxit=300, eps=3e-14, tiny=1e-300):
    """Continued fraction for the incomplete beta (Numerical Recipes betacf)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, maxit + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def _t_ppf(p, df):
    lo, hi = 0.0, 50.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if 1 - _t_sf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _design(df: pd.DataFrame, xcols) -> tuple[np.ndarray, list[str]]:
    """xcols: list of numeric columns, or ("event", col, ref) for event dummies."""
    if isinstance(xcols, tuple) and xcols[0] == "event":
        _, col, ref = xcols
        levels = sorted(v for v in df[col].unique() if v != ref)
        X = np.column_stack([(df[col].to_numpy() == v).astype(float) for v in levels])
        return X, [f"{col}::{v}" for v in levels]
    return df[list(xcols)].to_numpy(float), list(xcols)


def twfe(df: pd.DataFrame, y: str, xcols, unit="muni", time="t", cluster="muni") -> pd.DataFrame:
    df = df.dropna(subset=[y]).reset_index(drop=True)
    X, terms = _design(df, xcols)
    ids = [_codes(df[unit]), _codes(df[time])]
    Z = demean(np.column_stack([df[y].to_numpy(float), X]), ids)
    yd, Xd = Z[:, 0], Z[:, 1:]
    keep = np.abs(Xd).sum(axis=0) > 1e-8           # drop fully absorbed columns
    Xd, terms = Xd[:, keep], [t for t, k in zip(terms, keep) if k]
    XtX = Xd.T @ Xd
    bread = np.linalg.pinv(XtX)
    b = bread @ (Xd.T @ yd)
    e = yd - Xd @ b
    cl, G = _codes(df[cluster])
    S = np.column_stack([np.bincount(cl, weights=Xd[:, j] * e, minlength=G) for j in range(Xd.shape[1])])
    N, K = len(df), Xd.shape[1]
    k_fe = ids[1][1] - 1 if cluster == unit else ids[0][1] + ids[1][1] - 1   # unit FE nested in clusters
    adj = G / (G - 1) * (N - 1) / (N - K - k_fe)
    V = adj * bread @ (S.T @ S) @ bread
    return _tidy(terms, b, V, G - 1)


def did2s(df: pd.DataFrame, y: str, xcols, treat="post", unit="muni", time="t", cluster="muni",
          unit_trends: bool = False) -> pd.DataFrame:
    if unit_trends:
        return _did2s_trends(df, y, xcols, treat, unit, time, cluster)
    df = df.dropna(subset=[y]).reset_index(drop=True)
    U = df[treat].to_numpy() == 0
    # every unit and period needs untreated observations to identify its FE
    ok_u = df.loc[U, unit].unique()
    ok_t = df.loc[U, time].unique()
    df = df[df[unit].isin(ok_u) & df[time].isin(ok_t)].reset_index(drop=True)
    U = df[treat].to_numpy() == 0

    gi, Ni = _codes(df[unit])
    gt, Nt = _codes(df[time])
    yv = df[y].to_numpy(float)

    # Stage 1: unit + time FE on untreated observations
    a, lam = np.zeros(Ni), np.zeros(Nt)
    ci = np.maximum(np.bincount(gi[U], minlength=Ni), 1)
    ct = np.maximum(np.bincount(gt[U], minlength=Nt), 1)
    for _ in range(10000):
        a_new = np.bincount(gi[U], weights=(yv - lam[gt])[U], minlength=Ni) / ci
        lam_new = np.bincount(gt[U], weights=(yv - a_new[gi])[U], minlength=Nt) / ct
        done = max(np.abs(a_new - a).max(), np.abs(lam_new - lam).max()) < 1e-12
        a, lam = a_new, lam_new
        if done:
            break
    ytil = yv - a[gi] - lam[gt]

    # Stage 2: residualized outcome on treatment terms, no FE
    X2, terms = _design(df, xcols)
    keep = np.abs(X2).sum(axis=0) > 0
    X2, terms = X2[:, keep], [t for t, k in zip(terms, keep) if k]
    X2X2 = X2.T @ X2
    inv = np.linalg.pinv(X2X2)
    b = inv @ (X2.T @ ytil)
    e2 = ytil - X2 @ b

    # GMM variance (Gardner 2022; same formula as pyfixest / R did2s):
    #   W_g = X2_g' e2_g - (X2'X1)(X10'X10)^- X10_g' u1_g
    # X1 = [unit dummies, time dummies]; X10 = X1 on untreated rows only.
    # Solve (X10'X10) Z = X1'X2 through the T x T Schur complement.
    k = X2.shape[1]
    A_i = np.column_stack([np.bincount(gi, weights=X2[:, j], minlength=Ni) for j in range(k)])
    A_t = np.column_stack([np.bincount(gt, weights=X2[:, j], minlength=Nt) for j in range(k)])
    Di = np.bincount(gi[U], minlength=Ni).astype(float)
    Dt = np.bincount(gt[U], minlength=Nt).astype(float)
    B = np.bincount(gi[U] * Nt + gt[U], minlength=Ni * Nt).reshape(Ni, Nt).astype(float)
    BtDi = B.T / Di
    schur = np.diag(Dt) - BtDi @ B
    Zt = np.linalg.pinv(schur) @ (A_t - BtDi @ A_i)
    Zi = (A_i - B @ Zt) / Di[:, None]
    proj = Zi[gi] + Zt[gt]                       # x1_i' Z for every row

    cl, G = _codes(df[cluster])
    u1 = np.where(U, ytil, 0.0)
    W = np.column_stack([
        np.bincount(cl, weights=X2[:, j] * e2 - proj[:, j] * u1, minlength=G) for j in range(k)
    ])
    V = inv @ (W.T @ W) @ inv
    return _tidy(terms, b, V, G - 1)


def _did2s_trends(df, y, xcols, treat, unit, time, cluster, min_untreated=6):
    """did2s where stage 1 also gives every unit its own linear time trend:
        y = a_m + b_m * t + lambda_t + u   on untreated rows
    The trend is learned from each unit's untreated months and extrapolated.
    Units need at least `min_untreated` untreated months."""
    df = df.dropna(subset=[y]).reset_index(drop=True)
    U = df[treat].to_numpy() == 0
    nU = df.loc[U].groupby(unit).size()
    df = df[df[unit].isin(nU[nU >= min_untreated].index)]
    df = df[df[time].isin(df.loc[df[treat] == 0, time].unique())].reset_index(drop=True)
    U = df[treat].to_numpy() == 0
    gi, Ni = _codes(df[unit])
    gt, Nt = _codes(df[time])
    tv = df[time].to_numpy(float)
    tc_t = np.bincount(gt, weights=tv, minlength=Nt) / np.bincount(gt, minlength=Nt)
    tc_t = tc_t - tc_t.mean()                     # centered time, by period
    tc = tc_t[gt]
    yv = df[y].to_numpy(float)

    # per-unit 2x2 normal matrices on untreated rows
    S0 = np.bincount(gi[U], minlength=Ni).astype(float)
    S1 = np.bincount(gi[U], weights=tc[U], minlength=Ni)
    S2 = np.bincount(gi[U], weights=tc[U] ** 2, minlength=Ni)
    det = S0 * S2 - S1 ** 2
    i00, i01, i11 = S2 / det, -S1 / det, S0 / det
    ct = np.maximum(np.bincount(gt[U], minlength=Nt), 1)

    lam = np.zeros(Nt)
    a = b = np.zeros(Ni)
    for _ in range(20000):
        r = yv - lam[gt]
        Ry = np.bincount(gi[U], weights=r[U], minlength=Ni)
        Rty = np.bincount(gi[U], weights=(tc * r)[U], minlength=Ni)
        a_new, b_new = i00 * Ry + i01 * Rty, i01 * Ry + i11 * Rty
        lam_new = np.bincount(gt[U], weights=(yv - a_new[gi] - b_new[gi] * tc)[U], minlength=Nt) / ct
        lam_new -= lam_new[0]                      # normalization (level is in a_m)
        done = max(np.abs(lam_new - lam).max(), np.abs(a_new - a).max(), np.abs(b_new - b).max()) < 1e-12
        a, b, lam = a_new, b_new, lam_new
        if done:
            break
    ytil = yv - a[gi] - b[gi] * tc - lam[gt]

    X2, terms = _design(df, xcols)
    keep = np.abs(X2).sum(axis=0) > 0
    X2, terms = X2[:, keep], [t for t, kk in zip(terms, keep) if kk]
    inv = np.linalg.pinv(X2.T @ X2)
    bb = inv @ (X2.T @ ytil)
    e2 = ytil - X2 @ bb

    # GMM variance with X1 = [unit dummies, unit x t, time dummies]
    k = X2.shape[1]
    R0 = np.column_stack([np.bincount(gi, weights=X2[:, j], minlength=Ni) for j in range(k)])
    R1 = np.column_stack([np.bincount(gi, weights=X2[:, j] * tc, minlength=Ni) for j in range(k)])
    Rt = np.column_stack([np.bincount(gt, weights=X2[:, j], minlength=Nt) for j in range(k)])
    B0 = np.bincount(gi[U] * Nt + gt[U], minlength=Ni * Nt).reshape(Ni, Nt).astype(float)
    B1 = B0 * tc_t[None, :]
    Dt = np.bincount(gt[U], minlength=Nt).astype(float)
    W00, W01, W11 = B0 * i00[:, None], B0 * i01[:, None], B1 * i11[:, None]
    schur = np.diag(Dt) - (B0.T @ W00 + B0.T @ (B1 * i01[:, None]) + B1.T @ W01 + B1.T @ (B1 * i11[:, None]))
    rhs = Rt - (W00.T @ R0 + B0.T @ (i01[:, None] * R1)
                + B1.T @ (i01[:, None] * R0) + B1.T @ (i11[:, None] * R1))
    Zt = np.linalg.pinv(schur) @ rhs
    m0 = R0 - B0 @ Zt
    m1 = R1 - B1 @ Zt
    Z0 = i00[:, None] * m0 + i01[:, None] * m1
    Z1 = i01[:, None] * m0 + i11[:, None] * m1
    proj = Z0[gi] + Z1[gi] * tc[:, None] + Zt[gt]

    cl, G = _codes(df[cluster])
    u1 = np.where(U, ytil, 0.0)
    W = np.column_stack([np.bincount(cl, weights=X2[:, j] * e2 - proj[:, j] * u1, minlength=G) for j in range(k)])
    V = inv @ (W.T @ W) @ inv
    return _tidy(terms, bb, V, G - 1)