"""Statistics shared by the analysis scripts (unit of every test = instance)."""
import numpy as np
from scipy.stats import wilcoxon, t as tdist

RNG = np.random.default_rng(12345)


def inst_means(df, method, variant=None):
    d = df[df.method == method]
    if variant is not None:
        d = d[d.variant == variant]
    g = d.groupby("instance")
    return g.NV.mean(), g.TD.mean()


def boot_ci(x, stat=np.sum, B=10000, level=0.95):
    x = np.asarray(x, float)
    if len(x) == 0:
        return (np.nan, np.nan)
    idx = RNG.integers(0, len(x), (B, len(x)))
    s = stat(x[idx], axis=1)
    a = (1 - level) / 2
    return float(np.quantile(s, a)), float(np.quantile(s, 1 - a))


def wil(x):
    x = np.asarray(x, float)
    if np.allclose(x, 0):
        return 1.0
    try:
        return float(wilcoxon(x, zero_method="wilcox").pvalue)
    except ValueError:
        return 1.0


def tost(x, margin, alpha=0.05):
    """Paired TOST on per-instance differences x: equivalent if the (1 - 2 alpha) CI lies within +-margin.
    Returns (equivalent, lo, hi, p)."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return False, np.nan, np.nan, 1.0
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(n)
    if se == 0:
        return abs(m) < margin, m, m, 0.0 if abs(m) < margin else 1.0
    q = tdist.ppf(1 - alpha, n - 1)
    lo, hi = m - q * se, m + q * se
    p = max(1 - tdist.cdf((m + margin) / se, n - 1), tdist.cdf((m - margin) / se, n - 1))
    return bool(lo > -margin and hi < margin), float(lo), float(hi), float(p)


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    out = np.empty_like(ps)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (len(ps) - i) * ps[j])
        out[j] = min(1.0, run)
    return out


def mode_nv_td(runs):
    """Per instance: most frequent NV of the runs (the smaller one on ties) and the mean TD of the runs at that NV.
    runs: DataFrame with columns instance, NV, TD."""
    out = {}
    for ins, d in runs.groupby("instance"):
        vc = d.NV.value_counts()
        m = min(vc.index[vc == vc.max()])
        out[ins] = (m, d.TD[d.NV == m].mean())
    nv = {k: v[0] for k, v in out.items()}
    td = {k: v[1] for k, v in out.items()}
    import pandas as pd
    return pd.Series(nv), pd.Series(td)


def hier_compare(nvA, tdA, nvB, tdB, nv_margin=0.1, td_margin=0.5, runsA=None, runsB=None):
    """A vs B (pandas Series of per-instance means indexed by instance). Negative differences = A better.
    Vehicles: per-instance mean NV. Distance: with run-level data (runsA, runsB) on the instances where the modal NV
    of A and B is the same, comparing the mean TD of the runs at that NV (n_same reports how many instances);
    without run-level data, on the instances with equal mean NV."""
    idx = nvA.index.intersection(nvB.index)
    dnv = (nvA[idx] - nvB[idx]).values
    if runsA is not None and runsB is not None:
        mA, tA = mode_nv_td(runsA)
        mB, tB = mode_nv_td(runsB)
        ii = idx.intersection(mA.index).intersection(mB.index)
        same_i = ii[(mA[ii] == mB[ii]).values]
        rel = (100 * (tA[same_i] - tB[same_i]) / tB[same_i]).values
        n_same = len(same_i)
    else:
        same = np.abs(dnv) < 1e-9
        rel = (100 * (tdA[idx] - tdB[idx]) / tdB[idx]).values[same]
        n_same = int(same.sum())
    f = lambda nv, td: 1e4 * nv + td
    fa, fb = f(nvA[idx], tdA[idx]).values, f(nvB[idx], tdB[idx]).values
    w = int((fa < fb - 1e-6).sum()); l = int((fa > fb + 1e-6).sum()); t = len(idx) - w - l
    eqv_nv = tost(dnv, nv_margin)
    eqv_td = tost(rel, td_margin)
    ci_nv = boot_ci(dnv)
    ci_td = boot_ci(rel, np.mean)
    return dict(n=len(idx), dCNV=float(dnv.sum()), dCNV_lo=ci_nv[0], dCNV_hi=ci_nv[1], p_nv=wil(dnv),
                n_same=int(n_same), dTD=float(rel.mean()) if len(rel) else np.nan,
                dTD_lo=ci_td[0], dTD_hi=ci_td[1], p_td=wil(rel), W=w, T=t, L=l,
                tost_nv=eqv_nv[0], tost_nv_ci=(eqv_nv[1], eqv_nv[2]), tost_td=eqv_td[0], tost_td_ci=(eqv_td[1], eqv_td[2]))
