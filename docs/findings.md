# Findings: do published return signals decay, and has it sped up?

Data: Chen & Zimmermann release 2026.10, 165 US predictors rated "clear" in the original paper,
monthly long-short returns to December 2025, before trading costs. Brackets are 95% intervals.
Decay is the change in mean return as a share of the in-sample mean (0.74% a month).
Every number comes from `scripts/run_study.py`; tables are in `results/`.

**Bottom line.** Published signals keep about 43% of their in-sample return. The decay did not
measurably speed up after 2013: returns stepped down after 2003 and show no clear trend since.
When signals are compared within the same month, publication itself adds no detectable extra drop.

![Decay by period and the publication effect](../results/decay.png)

## 1. The headline replicates

| | this study | McLean & Pontiff (2016) |
|---|---|---|
| after the sample ends, before publication | −34% (−53 to −12) | −26% |
| after publication | −57% (−72 to −38) | −58% |

Large stocks (−62%) and value-weighted portfolios (−74%) give the same picture.

## 2. H1: no evidence that decay got bigger after 2013

Decay is −50% up to 2013 and −62% after. The gap is −12 points (−44 to +21), so the pilot's
"−47% vs −60%" is within noise. Using only the 129 signals seen in both eras gives −13 (−46 to +22).
The test is weak: it would reliably catch only a gap of about 46 points, so a modest speed-up
cannot be ruled out.

The split that matters is earlier. Published signals had lost 5% (−41 to +32) up to 2003 and 62%
(−78 to −42) after, a gap of −57 points (−98 to −17). 2003 was one of three alternative splits listed
in the plan. Period by period: −50% in 2004-08, −70% in 2009-13, −77% in 2014-19, −47% in 2020-25.
The 2003 break is known: Green, Hand & Zhang (2017) report that predictability "sharply fell in
2003", and Chordia, Subrahmanyam & Tong (2014) tie weaker anomalies to cheaper trading.

## 3. H2: newer signals decay faster, but only in the main sample

Loss in the first five years after publication:

| published | all stocks | large stocks | value-weighted |
|---|---|---|---|
| to 2003 (47 signals) | −22% | −34% | −33% |
| 2004-2008 (76) | −65% | −74% | −91% |
| 2009 on (42) | −65% | −44% | −68% |
| last minus first | −43 points (−82 to −12) | −10 (−71 to +45) | −35 (−104 to +28) |

The jump is between the first two groups, which is the same 2003 break seen from another angle.
It is not significant in large stocks or value-weighted, so it is not a robust speed-up.
(Signal counts are for all stocks.)

## 4. H3: publication or just the calendar?

A before/after comparison mixes two things: a signal was published, and time passed. Month fixed
effects compare published and unpublished signals in the same month. The extra change after
publication, beyond the out-of-sample drop, is then:

| sample | simple before/after | same-month comparison |
|---|---|---|
| main | −23% (−48 to +2) | −3% (−19 to +13) |
| large stocks | −22% (−53 to +13) | 0% (−18 to +18) |
| value-weighted | −32% (−66 to +5) | −14% (−42 to +13) |

The main estimate is smaller than McLean & Pontiff's implied 32 points (58 − 26), which lies
outside its interval. Value-weighted portfolios are too noisy to rule that out.

**Caveats.** Papers circulate before publication, so some of the publication effect may fall in the
"unpublished" period. A second check is mixed: unpublished signals also stepped down after 2003
(−48 points, −87 to −3), but without the dot-com years 1998-2002 that step is −12 (−41 to +18),
while the step for published signals stays at −53 (−100 to −13). The month-effects result itself
does not change without those years (+2%).

## 5. H4 and H5: which signals survive?

- 44 of 162 signals have a post-publication t-statistic above 1.96, against about 4 expected by
  luck. In large stocks it is 24 of 159. These t-statistics cover each signal's whole life after
  publication, so older signals include the good years before 2004.
- None of six traits known at publication predicts the post-publication return: volatility, reliance on small
  stocks, monthly rebalancing, price-based data, breadth, publication year (all Holm p = 1.0).
- The in-sample mean does: an extra 1% a month in-sample goes with 0.38% after publication (t = 2.9).
- Out of sample, the trait model fitted to 2013 fails: top minus bottom third earns 0.10% a month
  from 2014 (t = 1.0). Ranking on in-sample mean alone earns 0.34% (t = 2.6), but that comparison
  was not in the plan, so treat it as a lead.
- Past survivors do slightly better later: 0.27% a month (t = 1.9), and 0.11% (t = 0.6) in large stocks.

## What this does not show

- Nothing here is after costs. Chen & Velikov (2023) find about 8 bps a month left after costs.
- Publication is dated by year. The signals overlap, so 165 signals are far fewer independent bets.
- Cause: a common step around 2003 fits cheaper arbitrage, but this data cannot prove it.

## Sources

McLean & Pontiff (2016, JF); Chen & Zimmermann (Open Source Cross-Sectional Asset Pricing);
[Green, Hand & Zhang (2017, RFS)](https://pure.psu.edu/en/publications/the-characteristics-that-provide-independent-information-about-av/);
[Chordia, Subrahmanyam & Tong (2014, JAE)](https://econpapers.repec.org/RePEc:eee:jaecon:v:58:y:2014:i:1:p:41-58);
[Falck, Rej & Thesmar (2021)](https://arxiv.org/pdf/2105.01380);
[Chen & Welch (2026)](https://arxiv.org/pdf/2607.06502); Chen & Velikov (2023, JFQA).
