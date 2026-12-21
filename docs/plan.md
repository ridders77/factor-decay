# Study plan, written before running the tests (21 December 2026)

Data: Chen & Zimmermann Open Source Asset Pricing, release 2026.10 (monthly long-short returns
signed so the original paper's direction is positive; returns to December 2025).

## Already known when this plan was written
The 19 December pilot had shown: returns −34% after the sample ends, −57% after publication, and
scaled decay −47% up to 2013 vs −60% from 2014 (difference not tested). So H1 is a formal test of
a gap already seen, not a blind prediction. H2 to H5 had not been looked at.

## Closest existing work
- McLean & Pontiff (2016): −26% out of sample, −58% after publication, 97 signals.
- Falck, Rej & Thesmar (2021, arXiv 2105.01380): later-published signals lose more of their Sharpe
  ratio (about 5 points more per publication year). So "newer signals decay more" is not new.
- Chen & Welch (2026, arXiv 2607.06502): published signals are close to worthless in large stocks
  after 2005. They split at 2005 for every signal and do not estimate decay speed.
- Our contribution: separate *publication* from *calendar time*, test the acceleration claim at
  matched age, and test whether ex-ante traits pick survivors out of sample.

## Definitions
Main sample: predictors rated "1_clear", original-method portfolios.
Periods by calendar year: in-sample; post-sample (after sample end, up to and including the
publication year); post-publication (from the year after publication). Age = year − publication year.
% decay = change in mean return / average in-sample mean.

## Hypotheses and tests (5% level, 95% intervals)
- **H1 Bigger?** Post-publication decay is larger in 2014-2025 than up to 2013.
  Also on signals with at least 36 post-publication months in both eras (same signals, both eras).
- **H2 Faster?** Decay in the first five years after publication is larger for later cohorts
  (published ≤2003, 2004-2008, 2009+). Test: last cohort minus first.
- **H3 Publication or calendar?** Add month fixed effects, so that published signals are compared
  with not-yet-published ones in the same month. Key number: post-publication minus post-sample.
- **H4 Traits.** Fama-MacBeth regressions of post-publication monthly returns on in-sample traits:
  mean return (control), volatility, small-stock gap, monthly rebalancing, price-based data,
  breadth, publication year. Holm correction over the six non-control traits.
  Validation: fit on months up to 2013, rank signals, test top minus bottom third from 2014.
- **H5 Persistence.** Do signals that did well after publication up to 2013 do well from 2014?

Inference: circular block bootstrap over months (12-month blocks, 5,000 draws), whole months
together so correlation between signals is kept. Regressions with month effects: standard errors
clustered by month. Time-series means: Newey-West, 6 lags.

Robustness: clear + likely signals; stocks above the NYSE 20th size percentile; value-weighted;
other era splits (2003/04, 2008/09, 2010/11); 24-month blocks.
Any analysis added after seeing results is labelled "added later" in DECISIONS.md.
