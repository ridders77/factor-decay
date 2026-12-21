import numpy as np
import pandas as pd
import pytest

from fdecay import data


def make(sample_end, pub, vals=None):
    dates = pd.date_range("2000-01-31", periods=60, freq="ME")
    cols = [f"s{i}" for i in range(len(pub))]
    ret = pd.DataFrame(1.0 if vals is None else vals, index=dates, columns=cols)
    doc = pd.DataFrame({"Year": pub, "SampleStartYear": 2000, "SampleEndYear": sample_end}, index=cols)
    return data.Panel(ret, doc, ret * 0 + 50)


def test_tagging_boundaries():
    p = make([2001], [2003])
    p.ret.iloc[0, 0] = np.nan
    lab = data.periods(p)[:, 0]
    assert lab[0] == -1                                  # missing return
    assert (lab[1:24] == 0).all()                        # to December 2001: in-sample
    assert (lab[24:48] == 1).all()                       # 2002 and publication year 2003
    assert (lab[48:] == 2).all()                         # January 2004 on
    assert p.age[48, 0] == 1


def test_rejects_publication_before_sample_end():
    with pytest.raises(ValueError):
        data.periods(make([2003], [2002]))


def test_keep_positive_uses_in_sample_only():
    v = np.ones((60, 2))
    v[:24, 1] = -1                                       # negative in-sample, positive after
    kept, dropped = data.keep_positive(make([2001, 2001], [2002, 2002], v))
    assert dropped == ["s1"] and list(kept.ret.columns) == ["s0"]


def test_load_panel(tmp_path):
    pd.DataFrame({"Acronym": ["A", "B", "P"], "Cat.Signal": ["Predictor", "Predictor", "Placebo"],
                  "Predictability in OP": ["1_clear", "2_likely", "4_not"], "Year": 2003,
                  "SampleStartYear": 2001, "SampleEndYear": 2002}).to_csv(tmp_path / "SignalDoc.csv")
    rows = [(s, q, d, 1.5, 40, 30) for s in "AB" for q in ("01", "LS")
            for d in ("2000-12-29", "2001-01-31", "2001-02-28")]
    pd.DataFrame(rows, columns=["signalname", "port", "date", "ret", "Nlong", "Nshort"]).to_parquet(tmp_path / "f.parquet")
    p = data.load_panel(tmp_path, "f.parquet")
    assert list(p.ret.columns) == ["A"]
    assert np.isnan(p.ret.iloc[0, 0])                    # before the sample start
    assert p.ret.iloc[1, 0] == 1.5 and p.n_stocks.iloc[1, 0] == 30
    assert p.ret.index[0] == pd.Timestamp("2000-12-31")  # trading day -> month end
    assert list(data.load_panel(tmp_path, "f.parquet", clear_only=False).ret.columns) == ["A", "B"]
