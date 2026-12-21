"""Draw results/decay.png from the committed result tables."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "results"
BLUE, GREY = "#1F5FA8", "#6B6B6B"

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), layout="constrained", width_ratios=[1, 1.1])

f = pd.read_csv(OUT / "followups_added_later.csv")
f = f[(f["sample"] == "main") & (f["test"] == "by calendar period")].set_index("quantity")
eras = ["to 2003", "2004-2008", "2009-2013", "2014-2019", "2020-2025"]
e = 100 + f.loc[eras, ["estimate", "ci_low", "ci_high"]]
a.errorbar(range(5), e.estimate, [e.estimate - e.ci_low, e.ci_high - e.estimate], fmt="o", color=BLUE, capsize=3)
a.axhline(100, color=GREY, ls="--", lw=1)
a.text(2.5, 103, "in-sample level", color=GREY, ha="center", fontsize=8)
a.axhline(0, color="black", lw=0.8)
a.set_xticks(range(5), [x.replace("-", "–\n") for x in eras])
a.set_xlim(-0.5, 4.5)
a.set_ylabel("Return of published signals\n(% of in-sample mean)")
a.set_title("a  Returns fell after 2003, with no clear trend since")

h = pd.read_csv(OUT / "headline.csv").set_index(["sample", "quantity"])
m = pd.read_csv(OUT / "h3_publication_vs_calendar.csv")
key = "post-publication minus post-sample"
names = {"main": "Main sample", "clear + likely": "Clear + likely", "large stocks": "Large stocks", "value-weighted": "Value-weighted"}
for i, s in enumerate(names):
    raw = h.loc[(s, key + ", % of in-sample")]
    fe = m[(m["sample"] == s) & (m.quantity == key) & (m.min_unpublished == 0)].iloc[0]
    k = fe.pct_of_in_sample / fe.estimate
    for y, est, lo, hi, c, mk, lab in [
            (i - 0.13, raw.estimate, raw.ci_low, raw.ci_high, GREY, "s", "simple before/after"),
            (i + 0.13, fe.pct_of_in_sample, fe.ci_low * k, fe.ci_high * k, BLUE, "o", "same-month comparison")]:
        b.errorbar(est, y, xerr=[[est - lo], [hi - est]], fmt=mk, color=c, capsize=3, label=lab if i == 0 else None)
b.plot([0, 0], [-0.4, 3.6], color="black", lw=0.8)
b.set_yticks(range(4), names.values())
b.set_ylim(3.6, -1.1)
b.legend(loc="upper left", ncols=2, columnspacing=1, handletextpad=0.4)
b.set_xlabel("Extra change after publication\n(% of in-sample mean)")
b.set_title("b  No clear extra drop from publication itself")
fig.savefig(OUT / "decay.png", dpi=300)
