# Decisions (all 21 December 2026)

Made before seeing the H2 to H5 results:
- Main sample is predictors rated "1_clear", as in the pilot; "clear + likely" is a robustness check.
- The publication year counts as post-sample, because the data gives only the year.
- Decay is the pooled change over the average in-sample mean, not an average of per-signal ratios:
  signals with tiny in-sample means would dominate ratios.
- Signals whose replicated in-sample mean is not positive are dropped and listed in
  `results/summary.json` (0 main, 3 clear + likely, 3 large stocks, 10 value-weighted).
- Bootstrap whole months in 12-month blocks, 5,000 draws, seed 20261221. Draws that miss a period
  completely are undefined and excluded; the code stops if they exceed 1%.
- H3 is also run on months where at least 20% of live signals are unpublished, so there is a real
  comparison group. This check was not in the plan.
- H4 uses months with at least 30 published signals (from January 2000). ChNAnalyst and RDcap are
  left out because they lack the data for the small-stock trait.

Added later, after seeing H1 to H3:
- Decay by calendar period, and the step after 2003 for published and unpublished signals.
- H2 and H3 without 1998-2002, to check the dot-com years do not drive the results. They do matter
  for the step among unpublished signals, which is reported in the findings.
- Ranking on the in-sample mean alone was run as a benchmark for the trait model, not planned as a test.
