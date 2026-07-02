# ---
# jupyter:
#   jupytext:
#     formats: notebooks_src//py:percent,notebooks//ipynb
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 04 Case study: a 100-strategy grid search, checked with PBO and DSR
#
# **Disclaimer.** This repository is for educational purposes only. Nothing
# in it is investment advice or a recommendation to buy or sell any
# financial instrument. The example strategies are deliberately naive and
# ignore transaction costs, slippage and taxes.

# %% [markdown]
# **日本語要約**（4行）
#
# - 日足指数データに対し、移動平均クロス 48 本＋モメンタム 52 本の計 100 パラメータを総当たりする。
# - IS 最良の戦略はもっともらしいエクイティカーブを描くが、CSCV の PBO と IS/OOS 劣化がその選択バイアスを暴く。
# - DSR は「真の SR > 0」の検定であり、上昇ドリフトのある指数にロングで乗るだけでも高くなる点に注意が必要。
# - 実データが無い環境では合成 GBM に自動フォールバックする（`scripts/download_data.py` で実データ取得）。

# %% [markdown]
# ## What this notebook shows
#
# - A full grid search over 100 parameter combinations of two toy strategy
#   families on daily index data, exactly as a naive backtest would run it.
# - The in-sample winner looks convincing until CSCV assigns it a high PBO
#   and the in-sample versus out-of-sample plot shows sharp degradation.
# - Why the Deflated Sharpe Ratio must be read against its null hypothesis:
#   on a drifting index, "true SR > 0" is a low bar for a long-or-flat rule.
#
# The price series comes from `btoverfit.data.load_prices`: the S&P 500
# close from Stooq if `data/raw/spx_daily.csv` exists, otherwise a
# synthetic geometric Brownian motion path (seed 401, drift 5%, volatility
# 16%, 6,300 business days). The committed run uses the synthetic path;
# rerun after `python scripts/download_data.py` for the real series.

# %%
import os
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from btoverfit.cscv import cscv
from btoverfit.data import load_prices
from btoverfit.metrics import dsr, psr, sharpe, sharpe_matrix
from btoverfit.plotting import (
    ACCENT_COLOR,
    EDGE_COLOR,
    NOISE_COLOR,
    plot_degradation,
    plot_logit_distribution,
    set_style,
)
from btoverfit.strategies import MA_FAST_GRID, MA_SLOW_GRID, build_strategy_grid

set_style()

CI = os.environ.get("CI", "").lower() == "true"
N_BLOCKS = 16
print(f"CI mode: {CI}; the grid and CSCV settings are identical in both modes")

# %%
prices = load_prices(synthetic_fallback=True, seed=401)
if prices.name == "synthetic":
    print(
        "Using synthetic GBM prices (no local data found). "
        "Run scripts/download_data.py for the real analysis."
    )
else:
    print(
        f"Using local S&P 500 data: {len(prices)} rows, {prices.index[0].date()} to {prices.index[-1].date()}"
    )

# %% [markdown]
# ## 1. The strategy grid
#
# Two long-or-flat families, 100 parameter combinations in total, all with
# signals computed from closes up to day $t$ and positions applied to the
# day $t+1$ return:
#
# | family | parameters | count |
# |---|---|---|
# | moving-average cross | fast in {5, 10, 15, 20, 25, 30, 40, 50} x slow in {60, 80, 100, 120, 150, 200} | 48 |
# | momentum | lookback in {5, ..., 252} (13 values) x holding in {1, 5, 21, 63} | 52 |
#
# All strategies share a common start after the longest warm-up (252 days).

# %%
grid, meta = build_strategy_grid(prices)
M = grid.to_numpy()
sr_annual = sharpe_matrix(M, ann_factor=252)
best_idx = int(np.argmax(sr_annual))
best_name = grid.columns[best_idx]
print(f"strategy matrix: {M.shape[0]} days x {M.shape[1]} strategies")
print(f"in-sample best: {best_name} with annualized SR = {sr_annual[best_idx]:.3f}")
print(f"grid SR range: {sr_annual.min():.3f} to {sr_annual.max():.3f}")

# %% [markdown]
# ### Figure 1: the market and the in-sample winner
#
# This is the picture that sells the strategy: the winning rule rides the
# uptrend and sidesteps part of the drawdowns. Everything after this figure
# is about whether that picture means anything.

# %%
market_returns = prices.pct_change().reindex(grid.index)
buy_hold = (1.0 + market_returns).cumprod()
best_equity = (1.0 + grid.iloc[:, best_idx]).cumprod()

fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
axes[0].plot(prices.index, prices, color=NOISE_COLOR, linewidth=1.0)
axes[0].set_yscale("log")
axes[0].set_ylabel("price (log scale)")
axes[0].set_title(f"Daily closes ({prices.name}) and the equity curves built on them")
axes[1].plot(best_equity.index, best_equity, color=EDGE_COLOR, label=f"IS best: {best_name}")
axes[1].plot(buy_hold.index, buy_hold, color=NOISE_COLOR, label="buy and hold")
axes[1].set_yscale("log")
axes[1].set_ylabel("growth of 1 unit (log scale)")
axes[1].set_xlabel("date")
axes[1].legend()
axes[1].set_title(f"The in-sample winner looks like skill (SR {sr_annual[best_idx]:.2f})")
plt.show()

# %% [markdown]
# ### Figure 2: the moving-average sub-grid
#
# The heat map shows how the in-sample Sharpe varies across the 48
# moving-average parameter pairs. Smooth neighborhoods of "good" parameters
# are what a grid search inevitably finds somewhere.

# %%
ma_sr = sr_annual[: len(MA_FAST_GRID) * len(MA_SLOW_GRID)].reshape(
    len(MA_FAST_GRID), len(MA_SLOW_GRID)
)
fig, ax = plt.subplots(figsize=(7.5, 5))
im = ax.imshow(ma_sr, cmap="viridis", aspect="auto")
ax.set_xticks(range(len(MA_SLOW_GRID)), MA_SLOW_GRID)
ax.set_yticks(range(len(MA_FAST_GRID)), MA_FAST_GRID)
ax.set_xlabel("slow window (days)")
ax.set_ylabel("fast window (days)")
ax.set_title("In-sample annualized Sharpe of the 48 moving-average cross strategies")
fig.colorbar(im, ax=ax, label="annualized Sharpe ratio")
plt.show()

# %% [markdown]
# ## 2. CSCV: is the winner a selection artifact?
#
# CSCV with $S = 16$ blocks (12,870 splits) asks how the in-sample best
# parameter combination ranks out of sample, split after split.

# %%
result = cscv(M, n_blocks=N_BLOCKS, metric=partial(sharpe_matrix, ann_factor=252))
print(f"PBO = {result.pbo:.3f}")
print(f"P(OOS SR < 0 | selected) = {result.prob_oos_loss:.3f}")
print(f"OLS slope of OOS on IS = {result.slope:.3f}")

# %%
ax = plot_logit_distribution(result.logits, result.pbo, label=f"grid of {M.shape[1]} strategies")
ax.set_title(f"CSCV verdict on the grid search: PBO = {result.pbo:.2f}")
plt.show()

# %%
ax = plot_degradation(result.is_perf, result.oos_perf)
ax.set_title("What looks best in-sample degrades out-of-sample")
plt.show()

# %% [markdown]
# ## 3. DSR: deflating the winner for 100 trials
#
# Inputs, all in daily (non-annualized) units: the winner's Sharpe ratio,
# the standard deviation of the 100 grid SRs as the trial dispersion
# $\sigma_{\widehat{SR}}$, and the winner's skewness and raw kurtosis.

# %%
sr_daily_all = sharpe_matrix(M)
best_returns = M[:, best_idx]
sr_best = sharpe(best_returns)
skew_best = float(stats.skew(best_returns))
kurt_best = float(stats.kurtosis(best_returns, fisher=False))  # raw kurtosis, normal = 3
sr_std_hat = float(np.std(sr_daily_all, ddof=1))
t_obs = M.shape[0]

psr_value = psr(sr_best, 0.0, t_obs, skew=skew_best, kurt=kurt_best)
dsr_value = dsr(sr_best, sr_std_hat, 100, t_obs, skew=skew_best, kurt=kurt_best)
print(f"observations T = {t_obs}, skew = {skew_best:.2f}, raw kurtosis = {kurt_best:.2f}")
print(f"raw annualized SR = {sr_annual[best_idx]:.3f}")
print(f"PSR (single trial) = {psr_value:.3f}")
print(f"DSR (best of 100)  = {dsr_value:.3f}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), width_ratios=[1, 2])
axes[0].bar(["raw SR\n(annualized)"], [sr_annual[best_idx]], color=EDGE_COLOR, width=0.5)
axes[0].bar_label(axes[0].containers[0], fmt="%.2f")
axes[0].set_ylabel("annualized Sharpe ratio")
axes[1].bar(
    ["PSR (single trial)", "DSR (best of 100)"],
    [psr_value, dsr_value],
    color=[NOISE_COLOR, ACCENT_COLOR],
    width=0.5,
)
axes[1].bar_label(axes[1].containers[0], fmt="%.3f")
axes[1].axhline(0.95, color="black", linestyle="--", linewidth=1.0)
axes[1].set_ylim(0, 1.05)
axes[1].set_ylabel("probability that true SR > 0")
fig.suptitle("From raw Sharpe to PSR to DSR: what survives the discounting")
plt.show()

# %% [markdown]
# ### Reading the two verdicts together
#
# The two tests answer different questions, and on this data they diverge:
#
# - **PBO** is a relative test. A PBO far above 0.5 says the *choice of
#   parameters* does not persist out of sample: the in-sample winner is
#   routinely beaten by the median strategy once the data changes.
# - **DSR** tests the absolute null "true SR <= 0". A long-or-flat rule on
#   an index that drifts upward is invested most of the time, so it inherits
#   a genuinely positive expected return. With two decades of daily data the
#   DSR then clears 0.95 without implying any parameter skill: buy and hold
#   would pass the same test.
#
# Selecting parameters by in-sample Sharpe added nothing that survives
# out-of-sample scrutiny; what the DSR certifies here is market drift, not
# the grid search.

# %% [markdown]
# ## Conclusion
#
# The best of 100 parameter combinations shows a respectable in-sample
# Sharpe ratio, but CSCV estimates a PBO of 0.69 with an in-sample to
# out-of-sample slope of -0.96, and the Deflated Sharpe Ratio after
# accounting for 100 trials is 0.99 only because a long-or-flat rule on a
# drifting index clears the "true SR > 0" bar by being invested, a bar buy
# and hold clears too. On the evidence of the relative tests, the apparent
# edge of the selected parameters is consistent with selection bias, which
# is the expected verdict for a naive grid search over a single index.
#
# (Numbers quoted above are from the committed run on the synthetic
# fallback path, which is deterministic. A rerun on the real S&P 500 data
# replaces them but not the workflow.)

# %% [markdown]
# ## Limitations
#
# - Single asset, long-only, no transaction costs, slippage or taxes. Costs
#   alone would erase most of the apparent edge of fast-trading parameters.
# - The 100 grid strategies are strongly correlated, so treating N = 100 as
#   independent trials makes the DSR deflation too weak in one sense (the
#   effective number of independent trials is smaller) and the comparison
#   too harsh in another (the trial dispersion is dampened). Estimating the
#   effective trial count is out of scope here.
# - The DSR null is "true SR <= 0", not "beats buy and hold"; on a drifting
#   index the two differ materially, as discussed above.
# - Stooq data quality (dividends, adjustments) is not validated; the
#   series is price-only.
#
# ## References
#
# - Bailey, D. H., Borwein, J. M., Lopez de Prado, M., & Zhu, Q. J. (2017).
#   The Probability of Backtest Overfitting. *Journal of Computational
#   Finance*, 20(4), 39-69.
# - Bailey, D. H., & Lopez de Prado, M. (2014). The Deflated Sharpe Ratio:
#   Correcting for Selection Bias, Backtest Overfitting, and Non-Normality.
#   *Journal of Portfolio Management*, 40(5), 94-107.
# - Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*.
#   Wiley. Chapters 11 and 14.
