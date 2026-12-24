# Factor decay

Write-up on my website: <https://ridders77.github.io/factor-decay/>

Do published stock-return signals stop working, and has the decay sped up? A test on 165 US
predictors with returns to December 2025, extending McLean & Pontiff (2016).

**Result:** published signals earn 57% less than in-sample (95% interval 38% to 72%). There is no evidence of a
speed-up after 2013. Returns stepped down after 2003, and once signals are compared within the
same month, publication itself adds no detectable extra drop.

![Decay by period and the publication effect](results/decay.png)

Read [the findings](docs/findings.md), the [plan written before the tests](docs/plan.md) and the
[decision log](DECISIONS.md).

## Run it

```
python -m venv .venv
.venv\Scripts\activate          (Windows; on Mac or Linux: source .venv/bin/activate)
pip install -r requirements.txt
pip install -e .
python scripts/download_data.py
pytest
python scripts/run_study.py
python scripts/make_figure.py
```

`src/fdecay/data.py` loads and tags the data, `stats.py` holds the estimators with derivations,
and `study.py` holds one function per hypothesis. Raw data is never committed.

Built with Claude Code.
