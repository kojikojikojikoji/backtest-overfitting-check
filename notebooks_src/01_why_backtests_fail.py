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
# # 01 Why the best backtest in the room is usually noise
#
# How far does the apparent Sharpe ratio of the best strategy climb when the
# only thing you increase is the number of strategies you try? This notebook
# generates strategies with no skill at all and measures exactly that.

# %% [markdown]
# **日本語要約**（3行）
#
# - 真のシャープレシオが 0 のランダム戦略を 1,000 本生成すると、最良の 1 本は年率シャープ約 2.7 の「立派な戦略」に見える。
# - 試行数 N を 2〜10,000 まで振ると、観測される最大シャープの平均は False Strategy 定理の理論曲線に乗る。
# - 「たくさん試した中のベスト」は、それだけではスキルの証拠にならない。以降の 3 冊で PBO・DSR・MinBTL による検証手順を扱う。

# %% [markdown]
# ## What this notebook shows
#
# - 1,000 skill-less strategies over two years of daily data produce a best
#   annualized Sharpe ratio near 2.7, with an equity curve that looks like a
#   textbook winner.
# - The expected maximum Sharpe ratio grows with the number of trials N even
#   though every strategy is pure noise.
# - Simulated maxima match the False Strategy theorem approximation across
#   four orders of magnitude of N.

# %%
import os

import matplotlib.pyplot as plt
import numpy as np

from btoverfit.metrics import expected_max_sharpe, sharpe_matrix
from btoverfit.plotting import (
    ACCENT_COLOR,
    EDGE_COLOR,
    NOISE_COLOR,
    plot_expected_max_curve,
    set_style,
)
from btoverfit.simulation import simulate_strategy_returns

set_style()

CI = os.environ.get("CI", "").lower() == "true"
N_STRATEGIES = 200 if CI else 1_000
N_REPS = 200 if CI else 2_000
T_OBS = 504  # two years of daily data
SEED = 101
N_LIST = [2, 5, 10, 50, 100, 500, 1000, 5000, 10000]
print(f"CI mode: {CI} -> {N_STRATEGIES} strategies, {N_REPS} repetitions per N")

# %% [markdown]
# ## 1. A best-of-1,000 backtest with zero skill
#
# Every strategy is iid normal daily noise with daily volatility 1% and a
# true Sharpe ratio of exactly zero. Any spread in the estimated Sharpe
# ratios is estimation error, nothing else. Over $T$ daily observations the
# annualized Sharpe estimate of a zero-skill strategy is approximately
# normal with standard deviation
#
# $$\sigma_{\widehat{SR}} \approx \sqrt{\tfrac{252}{T}}$$
#
# which for $T = 504$ gives $\sigma_{\widehat{SR}} \approx 0.707$.

# %%
returns = simulate_strategy_returns(
    n_strategies=N_STRATEGIES, n_obs=T_OBS, true_sharpe_annual=0.0, seed=SEED
)
sr_annual = sharpe_matrix(returns, ann_factor=252)
best_idx = int(np.argmax(sr_annual))
best_sr = float(sr_annual[best_idx])
sd_annual = np.sqrt(252.0 / T_OBS)
print("true Sharpe of every strategy: 0.0")
print(f"best estimated annualized Sharpe among {N_STRATEGIES}: {best_sr:.3f}")
print(f"theoretical sd of a single SR estimate: {sd_annual:.3f}")

# %%
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.hist(sr_annual, bins=40, color=NOISE_COLOR, alpha=0.8)
ax.axvline(best_sr, color=ACCENT_COLOR, linewidth=1.6)
ax.annotate(
    f"Best of {N_STRATEGIES:,}: SR = {best_sr:.1f}",
    xy=(best_sr, 1),
    xytext=(best_sr - 1.6, ax.get_ylim()[1] * 0.85),
    arrowprops={"arrowstyle": "->", "color": ACCENT_COLOR},
    color=ACCENT_COLOR,
)
ax.set_xlabel("estimated annualized Sharpe ratio")
ax.set_ylabel("number of strategies")
ax.set_title(
    f"All {N_STRATEGIES:,} strategies are noise, yet the best one reports SR {best_sr:.1f}"
)
plt.show()

# %% [markdown]
# ## 2. The winning equity curve
#
# Presented on its own, the best strategy's equity curve is
# indistinguishable from a genuine discovery. Nothing in the picture warns
# that it was picked from a large pool of noise.

# %%
equity = np.cumprod(1.0 + returns[:, best_idx])
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(equity, color=EDGE_COLOR, linewidth=1.4)
ax.set_xlabel("trading day")
ax.set_ylabel("growth of 1 unit")
ax.set_title(f"A Sharpe {best_sr:.1f} equity curve produced by pure noise")
plt.show()

# %% [markdown]
# ## 3. The False Strategy theorem
#
# For $N$ independent zero-skill trials whose Sharpe estimates have standard
# deviation $\sigma_{\widehat{SR}}$, Bailey, Borwein, Lopez de Prado and Zhu
# (2014) give the approximation
#
# $$\mathrm{E}\left[\max_n \widehat{SR}_n\right] \approx \sigma_{\widehat{SR}}
# \left[(1-\gamma)\,\Phi^{-1}\!\left(1-\tfrac{1}{N}\right)
# + \gamma\,\Phi^{-1}\!\left(1-\tfrac{1}{Ne}\right)\right]$$
#
# with $\gamma \approx 0.5772$ the Euler-Mascheroni constant. The cell below
# checks the approximation by brute force: for each $N$ it simulates
# `N_REPS` full backtest pools of $N$ strategies over $T = 504$ days and
# records the maximum estimated Sharpe of each pool. Standard normal draws
# are used directly because the Sharpe ratio does not depend on the volatility
# scale.

# %%
rng = np.random.default_rng(SEED)
sim_means = []
for n in N_LIST:
    batch_size = max(1, int(2.5e7 // (n * T_OBS)))
    maxima = []
    done = 0
    while done < N_REPS:
        b = min(batch_size, N_REPS - done)
        X = rng.standard_normal((b, n, T_OBS))
        srs = X.mean(axis=2) / X.std(axis=2, ddof=1) * np.sqrt(252.0)
        maxima.append(srs.max(axis=1))
        done += b
    sim_means.append(float(np.concatenate(maxima).mean()))
for n, mean_max in zip(N_LIST, sim_means):
    theory = expected_max_sharpe(n, sd_annual)
    print(f"N = {n:>6,}: simulated mean max SR = {mean_max:.3f}, theorem = {theory:.3f}")

# %%
# Numerical check: the approximation is asymptotic in N, so require close
# agreement from N = 100 up and looser agreement below.
for n, mean_max in zip(N_LIST, sim_means):
    theory = expected_max_sharpe(n, sd_annual)
    tolerance = 0.05 if n >= 100 else 0.10
    assert abs(theory - mean_max) / mean_max < tolerance, (n, theory, mean_max)
print("simulated maxima agree with the False Strategy theorem")

# %%
ax = plot_expected_max_curve(N_LIST, sim_means, sd_annual)
ax.set_title("Trying more strategies buys a higher best Sharpe ratio, skill not required")
plt.show()

# %% [markdown]
# ## Conclusion
#
# Across 1,000 skill-less strategies backtested on two years of simulated
# daily data, the best annualized Sharpe ratio is about 2.7, and the
# observed maxima track the expected-maximum curve of the False Strategy
# theorem across four orders of magnitude of N. An impressive best-of-many
# backtest is exactly what noise produces.
#
# The next notebooks turn this observation into tests: CSCV/PBO asks whether
# the in-sample winner keeps its rank out of sample (notebook 02), the
# Deflated Sharpe Ratio discounts the observed SR for the number of trials
# (notebook 03), and MinBTL states how much history a given number of trials
# requires (notebook 03).

# %% [markdown]
# ## Limitations
#
# - Returns are iid normal. Serial correlation, volatility clustering and
#   fat tails change the sampling distribution of the Sharpe estimate.
# - No transaction costs, so even the "winning" curves are optimistic.
# - The standard deviation $\sqrt{252/T}$ of the SR estimate is the
#   zero-Sharpe approximation; for nonzero true SR the variance carries an
#   additional $SR^2/2$ term.
#
# ## References
#
# - Bailey, D. H., Borwein, J. M., Lopez de Prado, M., & Zhu, Q. J. (2014).
#   Pseudo-Mathematics and Financial Charlatanism: The Effects of Backtest
#   Overfitting on Out-of-Sample Performance. *Notices of the American
#   Mathematical Society*, 61(5), 458-471.
# - Bailey, D. H., & Lopez de Prado, M. (2014). The Deflated Sharpe Ratio:
#   Correcting for Selection Bias, Backtest Overfitting, and Non-Normality.
#   *Journal of Portfolio Management*, 40(5), 94-107.
# - Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*.
#   Wiley. Chapters 11 and 14.
