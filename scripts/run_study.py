"""Run every test in docs/plan.md and write the tables to results/. Takes well under a minute."""
import json
from pathlib import Path

import pandas as pd

from fdecay import data, study
from fdecay.stats import block_weights

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "results"
DRAWS, SEED = 5000, 20261221


def main() -> None:
    OUT.mkdir(exist_ok=True)
    panels, dropped = {}, {}
    for name, file, clear in [("main", data.ORIGINAL, True), ("clear + likely", data.ORIGINAL, False),
                              ("large stocks", data.LIQUID, True), ("value-weighted", data.VALUE_WEIGHTED, True)]:
        panels[name], dropped[name] = data.keep_positive(data.load_panel(DATA, file, clear))
    main_p = panels["main"]
    w = {n: block_weights(len(p.ret), 12, DRAWS, SEED) for n, p in panels.items()}

    def save(df: pd.DataFrame, name: str) -> None:
        df.round(5).to_csv(OUT / f"{name}.csv", index=False)
        print(f"\n== {name}\n{df.round(3).to_string(index=False)}")

    save(pd.concat([study.headline(p, w[n]).assign(sample=n) for n, p in panels.items()]), "headline")
    h1 = [study.era_gap(p, w[n], min_months=m).assign(sample=n) for n, p in panels.items() for m in (0, 36)]
    h1 += [study.era_gap(main_p, w["main"], y).assign(sample=f"main, split {y}") for y in (2003, 2008, 2010)]
    h1.append(study.era_gap(main_p, block_weights(len(main_p.ret), 24, DRAWS, SEED)).assign(sample="main, 24-month blocks"))
    save(pd.concat(h1), "h1_era_gap")
    save(pd.concat([study.cohort_speed(p, w[n]).assign(sample=n) for n, p in panels.items()]), "h2_cohort_speed")
    save(study.age_profile(main_p, w["main"]), "age_profile")
    save(pd.concat([study.publication_vs_calendar(p, s).assign(sample=n)
                    for n, p in panels.items() for s in (0.0, 0.2)]), "h3_publication_vs_calendar")
    fu = []
    for n, p in panels.items():
        fu.append(study.by_calendar_period(p, w[n]).assign(test="by calendar period", sample=n))
        fu.append(study.step_by_status(p, w[n]).assign(test="step after 2003", sample=n))
    fu.append(study.by_calendar_period(study.without_years(main_p, 1998, 2002), w["main"]).assign(test="by calendar period", sample="main without 1998-2002"))
    fu.append(study.step_by_status(study.without_years(main_p, 1998, 2002), w["main"]).assign(test="step after 2003", sample="main without 1998-2002"))
    save(pd.concat(fu), "followups_added_later")
    nodot = {n: study.without_years(p, 1998, 2002) for n, p in panels.items()}
    save(pd.concat([study.publication_vs_calendar(p, s).assign(sample=n) for n, p in nodot.items() for s in (0.0, 0.2)]),
         "h3_without_1998_2002_added_later")
    save(pd.concat([study.cohort_speed(p, w[n]).assign(sample=n) for n, p in nodot.items()]),
         "h2_without_1998_2002_added_later")
    traits = study.in_sample_traits(main_p, data.load_panel(DATA, data.LIQUID))
    tab, info = study.trait_regression(main_p, traits)
    save(tab, "h4_traits")
    surv = pd.concat([study.survivors(panels[n]).assign(sample=n) for n in ("main", "large stocks", "value-weighted")])
    surv.round(4).to_csv(OUT / "survivors.csv", index=False)
    summary = {"dropped_no_in_sample_return": dropped, "h4_validation": info,
               "h5_persistence": {n: study.persistence(p) for n, p in panels.items()},
               "survivor_counts": {n: {"signals": len(g), "t_above_1.96": int((g.t > 1.96).sum()),
                                       "expected_by_luck": 0.025 * len(g), "fdr_10pct": int(g.survives_fdr.sum()),
                                       "mean_t": g.t.mean(), "sd_t": g.t.std(), "median_post_mean": g.post_mean.median(),
                                       "share_positive": (g.post_mean > 0).mean()}
                                   for n, g in surv.groupby("sample")}}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    print(json.dumps(summary, indent=1, default=lambda v: round(float(v), 4)))


if __name__ == "__main__":
    main()
