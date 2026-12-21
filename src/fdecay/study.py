"""The tests set out in docs/plan.md. Each function returns a tidy table or a dict of numbers."""
import numpy as np
import pandas as pd

from . import stats
from .data import Panel, periods

COHORTS = {"published to 2003": (0, 2003), "published 2004-2008": (2004, 2008), "published 2009 on": (2009, 9999)}
TRAITS = ["volatility", "small_stock_gap", "monthly_rebalance", "price_based", "breadth", "publication_year"]


def _row(name: str, est: float, draws: np.ndarray, **extra) -> dict:
    lo, hi = stats.ci(draws)
    return {"quantity": name, "estimate": est, "ci_low": lo, "ci_high": hi, **extra}


def headline(p: Panel, w: np.ndarray) -> pd.DataFrame:
    """Post-sample and post-publication change, in % per month and as % of the in-sample mean."""
    r, lab = p.ret.to_numpy(), periods(p)
    b, bw = stats.fe_group_coefs(r, lab, 3)[0], stats.fe_group_coefs(r, lab, 3, w)
    m, mw = stats.mean_in_sample(r, lab)[0], stats.mean_in_sample(r, lab, w)
    rows = [_row("in-sample mean, %/month", m, mw)]
    for c, name in enumerate(["post-sample", "post-publication"]):
        rows.append(_row(f"{name} change, %/month", b[c], bw[:, c]))
        rows.append(_row(f"{name} change, % of in-sample", 100 * b[c] / m, 100 * bw[:, c] / mw))
    rows.append(_row("post-publication minus post-sample, % of in-sample", 100 * (b[1] - b[0]) / m, 100 * (bw[:, 1] - bw[:, 0]) / mw))
    return pd.DataFrame(rows).assign(signals=r.shape[1])


def era_gap(p: Panel, w: np.ndarray, last_old_year: int = 2013, min_months: int = 0) -> pd.DataFrame:
    """H1: post-publication change up to `last_old_year` vs after it."""
    lab = periods(p)
    new = p.year[:, None] > last_old_year
    lab4 = np.where((lab == 2) & new, 3, lab)
    keep = np.ones(lab.shape[1], bool)
    if min_months:
        keep = ((lab4 == 2).sum(0) >= min_months) & ((lab4 == 3).sum(0) >= min_months)
    r, lab4 = p.ret.to_numpy()[:, keep], lab4[:, keep]
    b, bw = stats.fe_group_coefs(r, lab4, 4)[0], stats.fe_group_coefs(r, lab4, 4, w)
    m, mw = stats.mean_in_sample(r, lab4)[0], stats.mean_in_sample(r, lab4, w)
    pct, pctw = 100 * b / m, 100 * bw / mw[:, None]
    return pd.DataFrame([
        _row(f"decay to {last_old_year}, %", pct[1], pctw[:, 1]),
        _row(f"decay after {last_old_year}, %", pct[2], pctw[:, 2]),
        _row("gap (after minus to), points", pct[2] - pct[1], pctw[:, 2] - pctw[:, 1], se=np.nanstd(pctw[:, 2] - pctw[:, 1])),
        _row("gap, %/month", b[2] - b[1], bw[:, 2] - bw[:, 1], se=np.nanstd(bw[:, 2] - bw[:, 1])),
    ]).assign(signals=int(keep.sum()), split=last_old_year, min_months=min_months)


def cohort_speed(p: Panel, w: np.ndarray, early: int = 5) -> pd.DataFrame:
    """H2: decay in the first `early` years after publication, by publication cohort."""
    r, lab, age = p.ret.to_numpy(), periods(p), p.age
    pub = p.doc["Year"].to_numpy()
    rows, est, drw = [], {}, {}
    for name, (lo, hi) in COHORTS.items():
        k = (pub >= lo) & (pub <= hi)
        lb = np.where((lab == 2) & (age > early), 3, lab)[:, k]
        b, bw = stats.fe_group_coefs(r[:, k], lb, 4)[0], stats.fe_group_coefs(r[:, k], lb, 4, w)
        m, mw = stats.mean_in_sample(r[:, k], lb)[0], stats.mean_in_sample(r[:, k], lb, w)
        for c, what in [(0, "post-sample"), (1, f"years 1-{early}"), (2, f"after year {early}")]:
            est[name, what], drw[name, what] = 100 * b[c] / m, 100 * bw[:, c] / mw
            rows.append(_row(what, est[name, what], drw[name, what], cohort=name, signals=int(k.sum()),
                             in_sample_mean=m, change_pct_month=b[c]))
    first, last = list(COHORTS)[0], list(COHORTS)[-1]
    for what in ["post-sample", f"years 1-{early}"]:
        d = drw[last, what] - drw[first, what]
        rows.append(_row(what, est[last, what] - est[first, what], d, cohort="last minus first", se=np.nanstd(d)))
    return pd.DataFrame(rows)


def age_profile(p: Panel, w: np.ndarray) -> pd.DataFrame:
    """Mean return kept (in-sample = 100) by age since publication, all cohorts together."""
    r, lab, age = p.ret.to_numpy(), periods(p), p.age
    bins = [(1, 2), (3, 5), (6, 10), (11, 15), (16, 99)]
    lb = lab.copy()
    for j, (lo, hi) in enumerate(bins):
        lb = np.where((lab == 2) & (age >= lo) & (age <= hi), 2 + j, lb)
    g = 2 + len(bins)
    b, bw = stats.fe_group_coefs(r, lb, g)[0], stats.fe_group_coefs(r, lb, g, w)
    m, mw = stats.mean_in_sample(r, lb)[0], stats.mean_in_sample(r, lb, w)
    names = ["after sample, before publication"] + [f"years {lo}-{hi}" if hi < 99 else f"years {lo}+" for lo, hi in bins]
    return pd.DataFrame([_row(n, 100 + 100 * b[c] / m, 100 + 100 * bw[:, c] / mw,
                              signals=int((lb == c + 1).any(0).sum())) for c, n in enumerate(names)])


def publication_vs_calendar(p: Panel, min_unpublished: float = 0.0) -> pd.DataFrame:
    """H3: the same period dummies with and without month fixed effects.

    post-publication minus post-sample is the effect of publication net of selection bias, since
    both periods are out of sample. `min_unpublished` keeps only months in which at least that
    share of live signals is still unpublished, so there is a real comparison group.
    """
    r, lab = p.ret.to_numpy(), periods(p)
    live = lab >= 0
    share = np.divide((live & (lab < 2)).sum(1), np.maximum(live.sum(1), 1))
    mask = live & (share >= min_unpublished)[:, None]
    m = np.nanmean(np.where(mask & (lab == 0), r, np.nan), axis=0)
    m = np.nanmean(m)
    b, cov = stats.two_way_ols(r, [lab == 1, lab == 2], mask)
    c = np.array([-1.0, 1.0])
    out = []
    for name, v in [("post-sample", np.array([1.0, 0])), ("post-publication", np.array([0, 1.0])),
                    ("post-publication minus post-sample", c)]:
        e, se = v @ b, np.sqrt(v @ cov @ v)
        out.append({"quantity": name, "estimate": e, "se": se, "t": e / se, "ci_low": e - 1.96 * se,
                    "ci_high": e + 1.96 * se, "pct_of_in_sample": 100 * e / m})
    return pd.DataFrame(out).assign(months=int(mask.any(1).sum()), min_unpublished=min_unpublished)


def in_sample_traits(p: Panel, liquid: Panel) -> pd.DataFrame:
    """Traits known at publication: everything is measured on in-sample months only."""
    ins = periods(p) == 0
    r = p.ret.where(ins)
    liq = liquid.ret.reindex(index=p.ret.index, columns=p.ret.columns).where(ins)
    both = r.where(liq.notna())
    return pd.DataFrame({
        "in_sample_mean": r.mean(),
        "volatility": r.std(),
        "small_stock_gap": both.mean() - liq.mean(),   # extra return that comes from the smallest stocks
        "monthly_rebalance": (p.doc["Portfolio Period"] == 1).astype(float),
        "price_based": p.doc["Cat.Data"].isin(["Price", "Trading", "Options"]).astype(float),
        "breadth": np.log(p.n_stocks.where(ins).median()),
        "publication_year": p.doc["Year"].astype(float),
    })


def trait_regression(p: Panel, traits: pd.DataFrame, min_signals: int = 30) -> tuple[pd.DataFrame, dict]:
    """H4: Fama-MacBeth on post-publication months, plus fit-to-2013, test-from-2014 ranking."""
    z = traits.drop(columns="in_sample_mean")
    z = (z - z.mean()) / z.std()                       # effects are per one standard deviation
    x = np.column_stack([traits["in_sample_mean"], z])
    r, post = p.ret.to_numpy(), periods(p) == 2
    ok = np.isfinite(x).all(1)
    t, c = stats.fama_macbeth(r[:, ok], x[ok], post[:, ok], min_signals)
    est, se = c.mean(0), np.array([stats.newey_west_se(k) for k in c.T])
    tab = pd.DataFrame({"trait": ["intercept", "in_sample_mean", *z.columns], "estimate": est, "se": se, "t": est / se})
    tab["p"] = stats.p_normal(tab["t"])
    tab["p_holm"] = np.nan
    tab.loc[2:, "p_holm"] = stats.holm(tab.loc[2:, "p"].to_numpy())
    train = p.year[t] <= 2013
    score = np.column_stack([np.ones(len(x)), x]) @ c[train].mean(0)
    score[~ok] = np.nan
    info = {"months": len(t), "first_month": str(p.ret.index[t[0]].date()), "train_months": int(train.sum()),
            "signals": int(ok.sum()), "dropped": list(p.ret.columns[~ok]),
            "model": spread(p, score), "in_sample_mean_only": spread(p, traits["in_sample_mean"].to_numpy())}
    return tab, info


def spread(p: Panel, score: np.ndarray, first_year: int = 2014) -> dict:
    """Monthly return of the top minus bottom third of published signals ranked by `score`.

    Thirds are re-cut each month among signals already published. `score` must be known before
    `first_year` or at publication.
    """
    r, post = p.ret.to_numpy(), (periods(p) == 2) & np.isfinite(score)[None, :]
    top, bottom = [], []
    for t in np.nonzero(p.year >= first_year)[0]:
        lo, hi = np.quantile(score[post[t]], [1 / 3, 2 / 3])
        top.append(r[t, post[t] & (score >= hi)].mean())
        bottom.append(r[t, post[t] & (score <= lo)].mean())
    top, bottom = np.array(top), np.array(bottom)
    d = top - bottom
    se = stats.newey_west_se(d)
    return {"top": top.mean(), "bottom": bottom.mean(), "spread": d.mean(), "se": se, "t": d.mean() / se,
            "top_t": top.mean() / stats.newey_west_se(top), "months": len(d)}


def persistence(p: Panel, min_months: int = 36) -> dict:
    """H5: rank by post-publication mean return up to 2013, then hold from 2014."""
    r, post = p.ret, periods(p) == 2
    old = r.where(post & (p.year <= 2013)[:, None])
    score = old.mean().where(old.notna().sum() >= min_months)
    new = r.where(post & (p.year >= 2014)[:, None])
    k = score.notna() & (new.notna().sum() >= min_months)
    rank = score[k].rank().corr(new.mean()[k].rank())
    return {"signals": int(score.notna().sum()), "rank_correlation": rank, **spread(p, score.to_numpy())}


def survivors(p: Panel, q: float = 0.10) -> pd.DataFrame:
    """Each signal's own post-publication mean, t-statistic and false-discovery-rate verdict."""
    r = p.ret.where(periods(p) == 2)
    rows = []
    for s in r:
        x = r[s].dropna().to_numpy()
        if len(x) < 60:
            continue
        rows.append({"signal": s, "authors": p.doc.at[s, "Authors"], "published": p.doc.at[s, "Year"],
                     "data": p.doc.at[s, "Cat.Data"], "months": len(x), "last_month": str(r[s].last_valid_index().date()),
                     "in_sample_mean": p.ret[s].where(periods(p)[:, p.ret.columns.get_loc(s)] == 0).mean(),
                     "post_mean": x.mean(), "t": x.mean() / stats.newey_west_se(x)})
    out = pd.DataFrame(rows)
    one_sided = np.where(out["t"] > 0, stats.p_normal(out["t"]) / 2, 1 - stats.p_normal(out["t"]) / 2)
    out["survives_fdr"] = stats.benjamini_hochberg(one_sided, q)
    return out.sort_values("t", ascending=False)


# ------------------------------------------------ follow-ups, added after seeing H1 to H3


def _decay_by_label(p: Panel, lab: np.ndarray, names: list[str], w: np.ndarray, contrasts: dict) -> pd.DataFrame:
    """Decay (% of in-sample mean) for each label 1..n, plus named differences between labels."""
    r = p.ret.to_numpy()
    b, bw = stats.fe_group_coefs(r, lab, len(names) + 1)[0], stats.fe_group_coefs(r, lab, len(names) + 1, w)
    m, mw = stats.mean_in_sample(r, lab)[0], stats.mean_in_sample(r, lab, w)
    pct, pctw = 100 * b / m, 100 * bw / mw[:, None]
    rows = [_row(n, pct[i], pctw[:, i], signals=int((lab == i + 1).any(0).sum())) for i, n in enumerate(names)]
    for n, c in contrasts.items():
        d = pctw @ np.array(c, float)
        rows.append(_row(n, pct @ np.array(c, float), d, se=np.nanstd(d)))
    return pd.DataFrame(rows)


def without_years(p: Panel, first: int, last: int) -> Panel:
    """Blank a range of calendar years, e.g. the dot-com boom and bust."""
    ret = p.ret.copy()
    ret.loc[(p.year >= first) & (p.year <= last)] = np.nan
    return Panel(ret, p.doc, p.n_stocks)


def by_calendar_period(p: Panel, w: np.ndarray) -> pd.DataFrame:
    """Post-publication decay in successive calendar periods."""
    lab = periods(p)
    starts = [0, 2004, 2009, 2014, 2020]
    era = np.searchsorted(starts, p.year, side="right") - 1
    lb = np.where(lab == 2, 2 + era[:, None], lab)
    names = ["post-sample", "to 2003", "2004-2008", "2009-2013", "2014-2019", "2020-2025"]
    return _decay_by_label(p, lb, names, w, {"2014-2025 half-half minus 2004-2013 half-half": [0, 0, -.5, -.5, .5, .5]})


def step_by_status(p: Panel, w: np.ndarray, last_old_year: int = 2003) -> pd.DataFrame:
    """Did returns step down after 2003 only for published signals, or for unpublished ones too?

    Both groups are out of sample, so selection bias is not what separates them.
    """
    lab, new = periods(p), p.year[:, None] > last_old_year
    lb = np.select([lab <= 0, (lab == 1) & ~new, (lab == 1) & new, (lab == 2) & ~new], [lab, 1, 2, 3], 4)
    names = [f"unpublished, to {last_old_year}", f"unpublished, after {last_old_year}",
             f"published, to {last_old_year}", f"published, after {last_old_year}"]
    return _decay_by_label(p, lb, names, w, {"step for unpublished": [-1, 1, 0, 0], "step for published": [0, 0, -1, 1],
                                             "extra step for published": [1, -1, -1, 1]})
