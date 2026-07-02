# backtest-overfitting-check

Documentation in Japanese: [README.ja.md](./README.ja.md)

Why great backtests fail. This repository reproduces four related results
from Bailey, Borwein, Lopez de Prado and Zhu on backtest overfitting:
CSCV with the Probability of Backtest Overfitting (PBO), the Probabilistic
and Deflated Sharpe Ratio (PSR/DSR), Minimum Backtest Length (MinBTL) and
the False Strategy theorem. Each method is implemented from the original
formulas, verified against published numbers and simulation, and then
applied to a 100-strategy grid search on daily index data. The point the
notebooks make is narrow and practical: the best-looking result of a
parameter search carries almost no evidence by itself, and these tests
quantify how much of it is selection bias.

![Histogram of CSCV logits for a noise-only strategy set (PBO about 0.5) and a strategy set with genuine, heterogeneous skill (PBO below 0.1)](assets/readme_pbo_logits.png)

## Notebooks

| # | Notebook | What it shows |
|---|---|---|
| 01 | [Why the best backtest is usually noise](notebooks/01_why_backtests_fail.ipynb) | 1,000 zero-skill strategies produce a Sharpe 2.7 "winner"; the observed maxima match the False Strategy theorem across N = 2 to 10,000 |
| 02 | [CSCV and the PBO](notebooks/02_cscv_pbo.ipynb) | The CSCV algorithm step by step, then PBO near 0.5 for noise and below 0.1 for genuine, heterogeneous skill |
| 03 | [Deflated Sharpe Ratio and MinBTL](notebooks/03_dsr_minbtl.ipynb) | PSR/DSR from the formulas to a false-positive-rate check; MinBTL reproduces the published N = 45 to 5 years example |
| 04 | [Case study: a 100-strategy grid search](notebooks/04_real_data_case_study.ipynb) | Moving-average and momentum grids on daily index data, judged with PBO and DSR, including why the two verdicts can diverge |

## Methods

| Method | Question it answers | Source |
|---|---|---|
| False Strategy theorem | How high does the best Sharpe of N noise trials climb? | Bailey et al. (2014), *Notices of the AMS* |
| CSCV / PBO | How often is the in-sample winner below the out-of-sample median? | Bailey et al. (2017), *Journal of Computational Finance* |
| PSR | Is one Sharpe estimate significant given T, skewness and kurtosis? | Bailey and Lopez de Prado (2012), *Journal of Risk* |
| DSR | Is the best-of-N Sharpe still significant after deflation? | Bailey and Lopez de Prado (2014), *Journal of Portfolio Management* |
| MinBTL | How many years of data does a search over N trials require? | Bailey et al. (2014), *Notices of the AMS* |

## Quickstart

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# optional: fetch the real S&P 500 series (notebook 04 runs on a
# synthetic path without it)
python scripts/download_data.py

jupyter lab
```

Tests and lint:

```bash
pytest
ruff check .
```

## Repository layout

```
notebooks/           executed notebooks (committed with output)
notebooks_src/       the same notebooks as jupytext py:percent sources
src/btoverfit/       metrics, CSCV, simulation, strategies, plotting
tests/               pytest suite incl. checks against published numbers
scripts/download_data.py
requirements.txt     pinned dependencies (Python 3.11)
.env.example         DATA_DIR key (defaults to ./data)
.github/workflows/   lint + tests + headless notebook execution
```

## Data

Notebook 04 can use the S&P 500 daily close from [Stooq](https://stooq.com/)
(symbol `^SPX`, 2000-2024), fetched by `scripts/download_data.py` into
`data/raw/` (gitignored). Stooq offers the data free of charge, but its
terms do not state redistribution rights in a form we could verify, so
neither the raw prices nor any series derived from them (returns included)
are committed; every user fetches their own copy. Stooq also serves a
browser verification page to some non-browser clients; if the script
reports this, download the CSV once in a browser and save it as
`data/raw/spx_daily.csv`. Without the file, notebook 04 falls back to a
synthetic geometric Brownian motion path and says so in its output; the
committed run uses this fallback. Notebooks 01 to 03 use simulated data
only.

## Disclaimer

**Disclaimer.** This repository is for educational purposes only. Nothing
in it is investment advice or a recommendation to buy or sell any
financial instrument. The example strategies are deliberately naive and
ignore transaction costs, slippage and taxes.

## Limitations

- Trials are treated as independent. The grid strategies of notebook 04
  are strongly correlated, and estimating the effective number of
  independent trials is out of scope.
- Strategies are single-asset, long-or-flat, with no transaction costs.
- CSCV is implemented with the Sharpe ratio as the only built-in metric
  (the `metric` argument accepts other callables, untested).

## License

MIT for all code in this repository (see [LICENSE](./LICENSE)). Market
data fetched from Stooq is not covered by this license and stays subject
to Stooq's terms.

## References

- Bailey, D. H., Borwein, J. M., Lopez de Prado, M., & Zhu, Q. J. (2014).
  Pseudo-Mathematics and Financial Charlatanism: The Effects of Backtest
  Overfitting on Out-of-Sample Performance. *Notices of the American
  Mathematical Society*, 61(5), 458-471.
- Bailey, D. H., Borwein, J. M., Lopez de Prado, M., & Zhu, Q. J. (2017).
  The Probability of Backtest Overfitting. *Journal of Computational
  Finance*, 20(4), 39-69.
- Bailey, D. H., & Lopez de Prado, M. (2014). The Deflated Sharpe Ratio:
  Correcting for Selection Bias, Backtest Overfitting, and Non-Normality.
  *Journal of Portfolio Management*, 40(5), 94-107.
- Bailey, D. H., & Lopez de Prado, M. (2012). The Sharpe Ratio Efficient
  Frontier. *Journal of Risk*, 15(2), 3-44.
- Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*.
  Wiley.
