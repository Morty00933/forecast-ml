# Forecast ML

[Русский](README.md) · [Interactive comparison](https://morty00933.github.io/forecaster/#lab)

Six weekly forecasts from the same history. Ridge, LightGBM and CatBoost use rolling origins and horizon features. The blend combines LightGBM with last year's values, with its weight selected on the final 13 training weeks. A separate model allocates category totals across eligible items. The activity router adjusts for sparse, recent and declining demand.

Use Python 3.11 in a virtual environment. Install with `python -m pip install -r requirements.txt .`, run `python example.py` and test with `python -m unittest discover -s tests`. The input is a nonnegative item-by-week matrix with at least 104 columns. The horizon is 52 weeks.

## Optional batch benchmarks

Install `requirements-extended.txt` in a separate environment. Run `python benchmark.py NHITS`, `python benchmark.py AutoGluon` or `python benchmark.py Chronos`. The last command downloads amazon/chronos-bolt-tiny on first use. These are batch runs, separate from the web application. Eight synthetic series, 156 training weeks and 52 evaluation weeks give MAE of 4.01, 3.86 and 3.88 units respectively in one CPU run. These figures do not predict performance on real data.

## Routing checks

Run `python routing.py` for a separate experiment on 60 artificial series with 104 training weeks and 52 evaluation weeks. Twelve items per branch cover regular, intermittent, newly active, declining and all-zero demand. The rules changed predictions for 48 items. Overall MAE fell from 7.92 to 4.63 units per item-week, but BIAS rose from −0.24% to +10.73%. Intermittent MAE increased from 7.84 to 9.23. All-zero rows have no relative score. Their excess volume fell from 63.2 units to zero. See [the complete table](README.md).

The original 762-item demonstration remains separate. These are exploratory results. Before switching, test the fixed rules prospectively for another 52 weeks with full coverage, lower overall MAE, no branch with higher MAE and absolute BIAS at most 5%. An independent period is not yet available.

Calendar features use the week modulo 52. Sine, cosine and log-scale features are rounded to ten decimal places to remove platform-level differences before tree splits. Training volumes and predictions retain their precision. Run `python -m unittest discover -s tests` for identical calendar phases and the five routing paths.
