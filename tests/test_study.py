"""Simulated panels with a known answer: does each test find the effect that was put in?"""
import numpy as np
import pandas as pd
import pytest

from fdecay import data, study
from fdecay.stats import block_weights


def simulate(kind: str, noise: float = 0.3, seed: int = 0) -> data.Panel:
    """90 signals, 1970-2025, true in-sample mean 1. `kind` sets what halves the mean."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("1970-01-31", "2025-12-31", freq="ME")
    pub = rng.integers(1990, 2016, 90)
    yr = dates.year.to_numpy()[:, None]
    mean = np.ones((len(dates), 90))
    if kind == "publication":
        mean[yr > pub] = 0.5
    if kind == "calendar":
        mean[np.broadcast_to(yr > 2003, mean.shape)] = 0.5
    cols = [f"s{i}" for i in range(90)]
    ret = pd.DataFrame(mean + rng.normal(0, noise, mean.shape), index=dates, columns=cols)
    doc = pd.DataFrame({"Year": pub, "SampleStartYear": 1970, "SampleEndYear": pub - 4}, index=cols)
    return data.Panel(ret, doc, ret * 0 + 50)


def est(tab, name):
    return tab.set_index("quantity").at[name, "estimate"]


def test_publication_effect_found_and_survives_month_effects():
    p = simulate("publication")
    w = block_weights(len(p.ret), 12, 200, 0)
    assert est(study.headline(p, w), "post-publication change, % of in-sample") == pytest.approx(-50, abs=2)
    assert est(study.headline(p, w), "post-sample change, % of in-sample") == pytest.approx(0, abs=2)
    assert est(study.publication_vs_calendar(p), "post-publication minus post-sample") == pytest.approx(-0.5, abs=0.02)
    assert est(study.era_gap(p, w), "gap (after minus to), points") == pytest.approx(0, abs=2)
    assert est(study.step_by_status(p, w), "step for published") == pytest.approx(0, abs=3)


def test_calendar_step_is_not_mistaken_for_publication():
    p = simulate("calendar")
    w = block_weights(len(p.ret), 12, 200, 0)
    # A plain before/after comparison is fooled, month effects are not.
    assert est(study.headline(p, w), "post-publication change, % of in-sample") < -30
    assert est(study.publication_vs_calendar(p), "post-publication minus post-sample") == pytest.approx(0, abs=0.02)
    s = study.step_by_status(p, w)
    assert est(s, "step for unpublished") < -30 and est(s, "step for published") < -30


def test_spread_ranks_only_published_signals():
    p = simulate("none", noise=0.01)
    p.ret.iloc[:, :30] = 2.0
    score = np.r_[np.full(30, 1.0), np.linspace(0, 0.5, 60)]
    out = study.spread(p, score + np.linspace(0, 0.01, 90), first_year=2020)
    assert out["bottom"] == pytest.approx(1, abs=0.01) and out["top"] == pytest.approx(2, abs=0.01) and out["months"] == 72


def test_without_years():
    p = study.without_years(simulate("none"), 1998, 2002)
    gone = p.ret.isna().all(axis=1)
    assert gone.sum() == 60 and set(p.ret.index[gone].year) == set(range(1998, 2003))
