"""Estimators used in the study. All take plain numpy arrays so they can be checked by hand."""
import math

import numpy as np

# ---------------------------------------------------------------- fixed-effects regression


def fe_group_coefs(ret: np.ndarray, labels: np.ndarray, n_groups: int,
                   weights: np.ndarray | None = None) -> np.ndarray:
    """Regression of returns on period dummies with one intercept per signal.

    Model, for signal i in month t (group 0 is in-sample and has no dummy):
        r_it = a_i + sum_{c>=1} b_c * D_c,it + e_it

    a_i is removed by subtracting each signal's own mean (Frisch-Waugh). Because each dummy is 0/1
    and each month falls in one group, the normal equations X'X b = X'y only need, per signal,
    the month count n_ic and return sum S_ic in each group (n_i, S_i are totals):
        X'X[c,d] = sum_i ( n_ic * 1{c=d} - n_ic * n_id / n_i )
        X'y[c]   = sum_i ( S_ic - n_ic * S_i / n_i )

    `weights` (draws x months) counts how often each month appears in a bootstrap sample.
    Returns draws x (n_groups - 1); one row when weights is None. labels == -1 is missing.
    """
    w = np.ones((1, ret.shape[0])) if weights is None else np.asarray(weights, float)
    n = np.stack([w @ (labels == c).astype(float) for c in range(n_groups)], axis=2)
    s = np.stack([w @ np.where(labels == c, ret, 0.0) for c in range(n_groups)], axis=2)
    n_i, s_i = n.sum(axis=2), s.sum(axis=2)
    inv = np.divide(1.0, n_i, out=np.zeros_like(n_i), where=n_i > 0)
    nd, sd = n[:, :, 1:], s[:, :, 1:]
    xx = -np.einsum("bic,bid,bi->bcd", nd, nd, inv)
    idx = np.arange(n_groups - 1)
    xx[:, idx, idx] += nd.sum(axis=1)
    xy = (sd - nd * (s_i * inv)[:, :, None]).sum(axis=1)
    # A bootstrap draw can miss a short period completely. Its coefficient does not exist, so the
    # draw is returned as NaN rather than guessed; ci() refuses if this is more than 1% of draws.
    empty = (nd.sum(axis=1) == 0).any(axis=1)
    if weights is None and empty.any():
        raise ValueError("a period has no observations")
    xx[empty] = np.eye(idx.size)
    out = np.linalg.solve(xx, xy[:, :, None])[:, :, 0]
    out[empty] = np.nan
    return out


def mean_in_sample(ret: np.ndarray, labels: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    """Average over signals of each signal's in-sample mean, one value per bootstrap draw."""
    w = np.ones((1, ret.shape[0])) if weights is None else np.asarray(weights, float)
    n = w @ (labels == 0).astype(float)
    s = w @ np.where(labels == 0, ret, 0.0)
    return np.nanmean(np.divide(s, n, out=np.full_like(s, np.nan), where=n > 0), axis=1)


def block_weights(n_months: int, block: int, draws: int, seed: int) -> np.ndarray:
    """Circular block bootstrap: how often each month is drawn, draws x months.

    Each draw joins random blocks of `block` consecutive months (wrapping round the end) until it
    has n_months. Whole months move together, so correlation between signals is kept, and blocks
    keep short-run correlation over time.
    """
    rng = np.random.default_rng(seed)
    k = math.ceil(n_months / block)
    starts = rng.integers(0, n_months, size=(draws, k))
    months = ((starts[:, :, None] + np.arange(block)) % n_months).reshape(draws, -1)[:, :n_months]
    out = np.zeros((draws, n_months))
    np.add.at(out, (np.arange(draws)[:, None], months), 1.0)
    return out


def ci(draws: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval."""
    a = (1 - level) / 2
    bad = np.isnan(draws)
    if bad.mean() > 0.01:
        raise ValueError(f"{bad.mean():.1%} of bootstrap draws are undefined")
    draws = draws[~bad]
    lo, hi = np.quantile(draws, [a, 1 - a])
    return float(lo), float(hi)


# ---------------------------------------------------------------- month fixed effects


def two_way_ols(ret: np.ndarray, xs: list[np.ndarray], mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS with signal AND month intercepts; covariance clustered by month.

        r_it = a_i + m_t + sum_c b_c x_c,it + e_it

    m_t soaks up anything that hits every signal in month t, so b compares signals within the
    same month. Intercepts are removed by subtracting row and column means in turn until nothing
    changes. Clustered covariance: (X'X)^-1 [sum_t g_t g_t'] (X'X)^-1 with g_t = sum_i x_it e_it,
    which allows any correlation between signals inside a month.
    """
    m = mask.astype(float)
    nr, nc = np.maximum(m.sum(1, keepdims=True), 1), np.maximum(m.sum(0, keepdims=True), 1)

    def demean(z: np.ndarray) -> np.ndarray:
        z = np.where(mask, z, 0.0)
        for _ in range(10_000):
            old = z
            z = z - m * (z.sum(1, keepdims=True) / nr)
            z = z - m * (z.sum(0, keepdims=True) / nc)
            if np.abs(z - old).max() < 1e-10:
                return z
        raise RuntimeError("two-way demeaning did not converge")

    y = demean(ret)
    x = np.stack([demean(v.astype(float)) for v in xs], axis=2)
    bread = np.linalg.inv(np.einsum("tic,tid->cd", x, x))
    b = bread @ np.einsum("tic,ti->c", x, y)
    e = y - x @ b
    g = np.einsum("tic,ti->tc", x, e)
    t = int((mask.sum(1) > 0).sum())
    return b, bread @ (g.T @ g) @ bread * t / (t - 1)


# ---------------------------------------------------------------- time series and cross-section


def newey_west_se(x: np.ndarray, lags: int = 6) -> float:
    """Standard error of the mean of x, allowing correlation up to `lags` months apart.

    Var(mean) = (1/T) [ g_0 + 2 sum_{l=1..L} (1 - l/(L+1)) g_l ],  g_l = lag-l autocovariance.
    """
    x = np.asarray(x, float)
    d = x - x.mean()
    n = len(d)
    v = d @ d / n
    for lag in range(1, min(lags, n - 1) + 1):
        v += 2 * (1 - lag / (lags + 1)) * (d[lag:] @ d[:-lag]) / n
    return math.sqrt(v / n)


def fama_macbeth(ret: np.ndarray, z: np.ndarray, mask: np.ndarray, min_signals: int) -> tuple[np.ndarray, np.ndarray]:
    """One cross-sectional regression per month: r_it = c_0t + z_i' c_t + u_it.

    Returns (months used, coefficients per month incl. intercept). The estimate is the average of
    c_t over months, and its standard error comes from how c_t varies over time, so signals being
    correlated with each other in a month does no harm.
    """
    used, out = [], []
    for t in range(ret.shape[0]):
        k = mask[t]
        if k.sum() < min_signals:
            continue
        x = np.column_stack([np.ones(k.sum()), z[k]])
        coef, _, rank, _ = np.linalg.lstsq(x, ret[t, k], rcond=None)
        if rank < x.shape[1]:
            raise ValueError(f"collinear traits in month {t}")
        used.append(t)
        out.append(coef)
    return np.array(used), np.array(out)


def p_normal(t: np.ndarray | float) -> np.ndarray:
    """Two-sided p-value of a t-statistic under the normal distribution."""
    return np.vectorize(lambda v: math.erfc(abs(v) / math.sqrt(2)))(t)


def holm(p: np.ndarray) -> np.ndarray:
    """Holm-adjusted p-values: sort, multiply by (m, m-1, ..., 1), keep them non-decreasing."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    out = np.empty_like(adj)
    out[order] = adj
    return out


def benjamini_hochberg(p: np.ndarray, q: float) -> np.ndarray:
    """True where a test is a discovery at false discovery rate q: p_(k) <= k q / m."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    ok = np.nonzero(p[order] <= q * np.arange(1, len(p) + 1) / len(p))[0]
    out = np.zeros(len(p), bool)
    if len(ok):
        out[order[: ok[-1] + 1]] = True
    return out
