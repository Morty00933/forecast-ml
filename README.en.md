# Forecast ML

[Русский](README.md) · [Interactive comparison](https://morty00933.github.io/forecaster/#lab)

Six weekly forecasts from the same history. Ridge, LightGBM and CatBoost use rolling origins and horizon features. The blend combines LightGBM with last year's values, with its weight selected on the final 13 training weeks. A separate model allocates category totals across eligible items. The activity router adjusts for sparse, recent and declining demand.

Use Python 3.11 in a virtual environment. Install with `python -m pip install -r requirements.txt .`, run `python example.py` and test with `python -m unittest discover -s tests`. The input is a nonnegative item-by-week matrix with at least 104 columns. The horizon is 52 weeks.

## Optional batch benchmarks

Install `requirements-extended.txt` in a separate environment. Run `python benchmark.py NHITS`, `python benchmark.py AutoGluon` or `python benchmark.py Chronos`. The last command downloads amazon/chronos-bolt-tiny on first use. These are batch runs, separate from the web application. Eight synthetic series, 156 training weeks and 52 evaluation weeks give MAE of 4.01, 3.86 and 3.88 units respectively in one CPU run. These figures do not predict performance on real data.
