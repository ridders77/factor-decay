"""Load the Chen-Zimmermann files and tag every signal-month with its period."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ORIGINAL = "PredictorPortsFull.parquet"
LIQUID = "PredictorAltPorts_LiqScreen_ME_gt_NYSE20pct.parquet"
VALUE_WEIGHTED = "PredictorAltPorts_LiqScreen_VWforce.parquet"


@dataclass
class Panel:
    """Months x signals. `ret` is the long-short return in % per month, NaN where missing."""
    ret: pd.DataFrame       # index: month-end dates, columns: signals
    doc: pd.DataFrame       # one row per signal, same order as ret.columns
    n_stocks: pd.DataFrame  # stocks in the smaller leg, same shape as ret

    @property
    def year(self) -> np.ndarray:
        return self.ret.index.year.to_numpy()

    @property
    def age(self) -> np.ndarray:
        """Calendar year minus publication year, months x signals."""
        return self.year[:, None] - self.doc["Year"].to_numpy()[None, :]


def load_doc(data: Path) -> pd.DataFrame:
    doc = pd.read_csv(data / "SignalDoc.csv")
    return doc[doc["Cat.Signal"] == "Predictor"].set_index("Acronym")


def load_panel(data: Path, file: str = ORIGINAL, clear_only: bool = True) -> Panel:
    """Load one portfolio file. Months before the paper's sample start are dropped."""
    doc = load_doc(data)
    if clear_only:
        doc = doc[doc["Predictability in OP"] == "1_clear"]
    raw = pd.read_parquet(data / file, columns=["signalname", "port", "date", "ret", "Nlong", "Nshort"])
    raw = raw[(raw["port"] == "LS") & raw["signalname"].isin(doc.index)].copy()
    raw["date"] = pd.to_datetime(raw["date"]) + pd.offsets.MonthEnd(0)
    if raw.duplicated(["signalname", "date"]).any():
        raise ValueError("duplicate signal-months in " + file)
    raw["n"] = raw[["Nlong", "Nshort"]].min(axis=1)
    ret = raw.pivot(index="date", columns="signalname", values="ret")
    n = raw.pivot(index="date", columns="signalname", values="n")
    doc = doc.loc[ret.columns]
    before = ret.index.year.to_numpy()[:, None] < doc["SampleStartYear"].to_numpy()[None, :]
    return Panel(ret.mask(before), doc, n.mask(before))


def periods(panel: Panel) -> np.ndarray:
    """Label each cell: 0 in-sample, 1 post-sample, 2 post-publication, -1 no return.

    Dates are only known to the year, so the publication year itself counts as post-sample.
    """
    year = panel.year[:, None]
    end = panel.doc["SampleEndYear"].to_numpy()[None, :]
    pub = panel.doc["Year"].to_numpy()[None, :]
    if (pub < end).any():
        raise ValueError("a signal is published before its sample ends")
    lab = np.where(year <= end, 0, np.where(year <= pub, 1, 2))
    return np.where(panel.ret.notna().to_numpy(), lab, -1)


def keep_positive(panel: Panel) -> tuple[Panel, list[str]]:
    """Drop signals whose replicated in-sample mean is not positive: there is nothing to decay."""
    ism = panel.ret.where(periods(panel) == 0).mean()
    good = ism.index[ism > 0]
    dropped = sorted(set(ism.index) - set(good))
    return Panel(panel.ret[good], panel.doc.loc[good], panel.n_stocks[good]), dropped
