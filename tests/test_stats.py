import numpy as np
import pytest

from fdecay import stats


def dummies(ret, lab, n_groups):
    """Brute-force version: explicit dummy matrix and least squares."""
    t, i = np.nonzero(lab >= 0)
    a = (i[:, None] == np.arange(ret.shape[1])).astype(float)
    d = np.column_stack([lab[t, i] == c for c in range(1, n_groups)]).astype(float)
    return t, i, d, a


@pytest.fixture
def toy():
    rng = np.random.default_rng(1)
    ret = rng.normal(0.5, 3, (60, 7))
    lab = np.zeros((60, 7), int)
    for i in range(7):
        s, p = sorted(rng.choice(np.arange(5, 55), 2, replace=False))
        lab[s:, i], lab[p:, i] = 1, 2
    lab[:3, 2] = -1
    ret[:3, 2] = np.nan
    return ret, lab


def test_fe_by_hand():
    # Signal A: in-sample 2, 4 (mean 3), post 1. Signal B: in-sample 1, 1, post 0.
    # A differs by -2 and B by -1, with equal month counts, so the coefficient is -1.5.
    ret = np.array([[2.0, 1.0], [4.0, 1.0], [1.0, 0.0]])
    lab = np.array([[0, 0], [0, 0], [1, 1]])
    assert stats.fe_group_coefs(ret, lab, 2)[0, 0] == pytest.approx(-1.5)
    assert stats.mean_in_sample(ret, lab)[0] == pytest.approx(2.0)


def test_fe_matches_dummy_regression(toy):
    ret, lab = toy
    t, i, d, a = dummies(ret, lab, 3)
    beta = np.linalg.lstsq(np.column_stack([d, a]), ret[t, i], rcond=None)[0][:2]
    assert stats.fe_group_coefs(ret, lab, 3)[0] == pytest.approx(beta)


def test_fe_weights_equal_repeated_months(toy):
    ret, lab = toy
    w = np.random.default_rng(2).integers(0, 4, 60)
    rep = np.repeat(np.arange(60), w)
    got = stats.fe_group_coefs(ret, lab, 3, w[None, :])[0]
    assert got == pytest.approx(stats.fe_group_coefs(ret[rep], lab[rep], 3)[0])


def test_two_way_matches_dummies_and_cluster_formula(toy):
    ret, lab = toy
    t, i, d, a = dummies(ret, lab, 3)
    m = (t[:, None] == np.arange(1, 60)).astype(float)
    x, y = np.column_stack([d, a, m]), ret[t, i]
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    e = y - x @ beta
    inv = np.linalg.inv(x.T @ x)
    g = np.stack([x[t == k].T @ e[t == k] for k in range(60)])
    v = inv @ g.T @ g @ inv * 60 / 59
    b, cov = stats.two_way_ols(ret, [lab == 1, lab == 2], lab >= 0)
    assert b == pytest.approx(beta[:2], abs=1e-7)
    assert cov == pytest.approx(v[:2, :2], abs=1e-7)


def test_block_weights():
    w = stats.block_weights(120, 12, 500, 0)
    assert (w.sum(1) == 120).all()
    assert w.mean() == pytest.approx(1)
    assert (stats.block_weights(120, 12, 500, 0) == w).all()
    # Blocks of the full length just rotate the data, so every month appears once.
    assert (stats.block_weights(10, 10, 20, 0) == 1).all()


def test_block_bootstrap_covers_truth():
    # 95% intervals for the mean of AR(1) data should cover zero roughly 95% of the time.
    rng = np.random.default_rng(3)
    w = stats.block_weights(400, 12, 400, 4)
    hits = 0
    for _ in range(300):
        e = rng.normal(size=400)
        x = np.zeros(400)
        for s in range(1, 400):
            x[s] = 0.3 * x[s - 1] + e[s]
        lo, hi = stats.ci(w @ x / 400)
        hits += lo <= 0 <= hi
    assert 0.88 <= hits / 300 <= 0.98


def test_newey_west():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    # deviations -1.5 -.5 .5 1.5: g0 = 5/4, g1 = (.75-.25+.75)/4 = 1.25/4, Bartlett weight 1/2.
    assert stats.newey_west_se(x, 0) == pytest.approx(np.sqrt(1.25 / 4))
    assert stats.newey_west_se(x, 1) == pytest.approx(np.sqrt((1.25 + 1.25 / 4) / 4))


def test_fama_macbeth_recovers_exact_coefficients():
    z = np.random.default_rng(5).normal(size=(12, 2))
    c = np.array([[1, 2, 3], [0, -1, 4.0]])
    ret = np.stack([k[0] + z @ k[1:] for k in c])
    mask = np.ones((2, 12), bool)
    used, out = stats.fama_macbeth(ret, z, mask, 5)
    assert list(used) == [0, 1] and out == pytest.approx(c)
    assert len(stats.fama_macbeth(ret, z, mask, 13)[0]) == 0


def test_multiple_testing():
    p = np.array([0.04, 0.01, 0.03])
    # Holm: .01*3 = .03, .03*2 = .06, .04*1 -> raised to .06
    assert stats.holm(p) == pytest.approx([0.06, 0.03, 0.06])
    # BH at 5%: thresholds .0167, .0333, .05 -> all pass; at 3%: .01, .02, .03 -> only .01 passes
    assert stats.benjamini_hochberg(p, 0.05).all()
    assert list(stats.benjamini_hochberg(p, 0.03)) == [False, True, False]
    assert stats.p_normal(1.959964) == pytest.approx(0.05, abs=1e-6)


def test_undefined_draws_are_nan_and_refused():
    ret = np.array([[2.0, 1.0], [4.0, 1.0], [1.0, 0.0]])
    lab = np.array([[0, 0], [0, 0], [1, 1]])
    out = stats.fe_group_coefs(ret, lab, 2, np.array([[1, 1, 1], [2, 1, 0]]))
    assert out[0, 0] == pytest.approx(-1.5) and np.isnan(out[1, 0])
    with pytest.raises(ValueError):
        stats.ci(out[:, 0])
