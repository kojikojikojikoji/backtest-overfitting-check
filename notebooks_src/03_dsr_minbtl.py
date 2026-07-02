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
# # 03 Deflated Sharpe Ratio and Minimum Backtest Length
#
# A Sharpe ratio means little without two more numbers: how long the sample
# was and how many things were tried before this one was picked. The
# Probabilistic Sharpe Ratio (PSR) handles the first, the Deflated Sharpe
# Ratio (DSR) handles both, and Minimum Backtest Length (MinBTL) inverts
# the question into "how many years does N trials cost me".

# %% [markdown]
# **日本語要約**（4行）
#
# - PSR は SR 推定量の分布（歪度・尖度補正つき標準誤差）から「真の SR がベンチマークを超える確率」を返す。
# - DSR は False Strategy 定理の期待最大 SR をベンチマークにした PSR で、試行数 N が増えるほど同じ推定 SR を割り引く。
# - 年率 SR 1.0・4 年の戦略でも、数十回の試行の中のベストなら DSR は 0.5 を割る。
# - MinBTL はほぼ 2 ln N で伸びる。N=45 の試行には約 5 年のバックテストが必要になる（論文の代表値を再現）。

# %% [markdown]
# ## What this notebook shows
#
# - The sampling distribution of the Sharpe estimate and its closed-form
#   PSR, verified against the exact normal-case formula in-cell.
# - A DSR waterfall: an annualized SR of 1.0 over four years falls below a
#   coin flip once it is the best of a few dozen trials.
# - A simulation showing that the decision rule "DSR >= 0.95" keeps the
#   false positive rate under the nominal 5%.
# - MinBTL reproducing the published example: 45 trials at a target SR of
#   1.0 require about 5 years of daily data.

# %%
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from btoverfit.metrics import (
    dsr,
    min_btl,
    min_btl_upper,
    psr,
)
from btoverfit.plotting import (
    ACCENT_COLOR,
    EDGE_COLOR,
    NOISE_COLOR,
    plot_dsr_vs_trials,
    set_style,
)

set_style()

CI = os.environ.get("CI", "").lower() == "true"
N_REPS = 200 if CI else 2_000
SEED = 301
T_OBS = 1008  # four years of daily data
SR_ANNUAL = 1.0
SR_DAILY = SR_ANNUAL / np.sqrt(252.0)
print(f"CI mode: {CI} -> {N_REPS} repetitions in the simulation sections")

# %% [markdown]
# ## 1. The distribution of the Sharpe estimate
#
# For returns with skewness $\gamma_3$ and raw kurtosis $\gamma_4$ (normal
# distribution: $\gamma_4 = 3$), the estimated Sharpe ratio $\widehat{SR}$
# over $T$ observations is asymptotically normal around the true $SR$ with
#
# $$\sigma^2_{\widehat{SR}} \approx
# \frac{1 - \gamma_3\,\widehat{SR} + \frac{\gamma_4 - 1}{4}\widehat{SR}^2}{T-1}$$
#
# and the Probabilistic Sharpe Ratio is the probability that the true SR
# exceeds a benchmark $SR^*$:
#
# $$PSR(SR^*) = \Phi\!\left(\frac{(\widehat{SR}-SR^*)\sqrt{T-1}}
# {\sqrt{1-\gamma_3 \widehat{SR}+\frac{\gamma_4-1}{4}\widehat{SR}^2}}\right)$$
#
# All Sharpe ratios here are non-annualized (daily units for daily data);
# `btoverfit.metrics.psr` implements exactly this expression and rejects
# raw kurtosis below 1 to catch the common excess-kurtosis mix-up. Negative
# skew and fat tails widen the distribution, so the same estimated SR
# carries less evidence.

# %%
# Figure 1: same true SR, different higher moments
sr_grid = np.linspace(-0.5, 2.5, 400) / np.sqrt(252.0)  # x-axis in annual units below
sd_normal = np.sqrt((1 - 0.0 * SR_DAILY + (3 - 1) / 4 * SR_DAILY**2) / (T_OBS - 1))
sd_ugly = np.sqrt((1 - (-2.0) * SR_DAILY + (10 - 1) / 4 * SR_DAILY**2) / (T_OBS - 1))

fig, ax = plt.subplots(figsize=(8, 4.5))
x_annual = sr_grid * np.sqrt(252.0)
for sd, color, label in [
    (sd_normal, EDGE_COLOR, "normal returns (skew 0, kurt 3)"),
    (sd_ugly, ACCENT_COLOR, "skew -2, kurt 10"),
]:
    ax.plot(
        x_annual,
        norm.pdf(sr_grid, loc=SR_DAILY, scale=sd) / np.sqrt(252.0),
        color=color,
        label=label,
    )

# overlay a simulated histogram for the normal case
rng = np.random.default_rng(SEED)
sim_returns = rng.normal(SR_DAILY * 0.01, 0.01, size=(N_REPS, T_OBS))
sim_sr = sim_returns.mean(axis=1) / sim_returns.std(axis=1, ddof=1) * np.sqrt(252.0)
ax.hist(
    sim_sr, bins=40, density=True, color=NOISE_COLOR, alpha=0.35, label="simulated (normal case)"
)
ax.set_xlabel("estimated annualized Sharpe ratio")
ax.set_ylabel("density")
ax.set_title("Same true SR of 1.0, wider tails once returns are skewed and fat-tailed")
ax.legend()
plt.show()

# %%
# PSR sanity check against the exact closed form for normal returns:
# with skew 0 and raw kurtosis 3 the denominator reduces to 1 + SR^2 / 2,
# so PSR(0) = Phi(SR * sqrt(T-1) / sqrt(1 + SR^2 / 2)) exactly, and
# Phi(SR * sqrt(T-1)) in the small-SR limit.
for sr in [0.01, 0.05, 0.1]:
    for t in [100, 1000]:
        exact = norm.cdf(sr * np.sqrt(t - 1) / np.sqrt(1 + sr**2 / 2))
        assert abs(psr(sr, 0.0, t) - exact) < 1e-12
base_psr = psr(SR_DAILY, 0.0, T_OBS)
print(f"PSR(0) of annual SR {SR_ANNUAL} over {T_OBS} days: {base_psr:.4f}")
assert base_psr > 0.95

# %% [markdown]
# ## 2. The Deflated Sharpe Ratio
#
# The False Strategy theorem (notebook 01) gives the expected maximum SR of
# $N$ zero-skill trials whose SR estimates have standard deviation
# $\sigma_{\widehat{SR}}$:
#
# $$SR^* = \sigma_{\widehat{SR}}\left[(1-\gamma)\,\Phi^{-1}\!\left(1-\tfrac1N\right)
# + \gamma\,\Phi^{-1}\!\left(1-\tfrac{1}{Ne}\right)\right]$$
#
# DSR plugs this $SR^*$ into the PSR: $DSR = PSR(SR^*)$. In practice
# $\sigma_{\widehat{SR}}$ is estimated as the sample standard deviation of
# the SR estimates across the trials. The strategy below is fixed at an
# annualized SR of 1.0 over four years; only the number of trials it was
# selected from changes. `expected_max_sharpe` requires $N \ge 2$ (the
# approximation degenerates at $N = 1$), so $N = 1$ is displayed as the
# undeflated PSR(0).

# %%
sr_std_daily = np.sqrt(1.0 / T_OBS)  # SR-estimate sd of a zero-skill daily trial
n_trials_list = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 5000, 10000]
dsr_values = [
    psr(SR_DAILY, 0.0, T_OBS) if n == 1 else dsr(SR_DAILY, sr_std_daily, n, T_OBS)
    for n in n_trials_list
]
waterfall = pd.DataFrame({"n_trials": n_trials_list, "dsr": np.round(dsr_values, 4)})
print(waterfall.to_string(index=False))

ax = plot_dsr_vs_trials(SR_ANNUAL, T_OBS, n_trials_list, sr_std_daily)
ax.set_title("A four-year Sharpe 1.0 strategy drops below a coin flip within a few dozen trials")
plt.show()

# check the crossing claimed in the conclusion
assert dsr(SR_DAILY, sr_std_daily, 10, T_OBS) > 0.5 > dsr(SR_DAILY, sr_std_daily, 50, T_OBS)

# %% [markdown]
# ### Sensitivity to skewness and kurtosis
#
# The same deflation, recomputed on the grid skew $\in \{0, -1, -2\}$ and
# raw kurtosis $\in \{3, 6, 10\}$ at $N = 100$ trials. Negative skew and
# fat tails lower the DSR further because they widen the SR distribution.

# %%
rows = []
for g3 in [0.0, -1.0, -2.0]:
    row = {"skew": g3}
    for g4 in [3.0, 6.0, 10.0]:
        row[f"kurt {g4:.0f}"] = round(dsr(SR_DAILY, sr_std_daily, 100, T_OBS, skew=g3, kurt=g4), 4)
    rows.append(row)
print(pd.DataFrame(rows).set_index("skew").to_string())

# %% [markdown]
# ## 3. Does "DSR >= 0.95" hold its size? A false positive check
#
# The decision rule "call the discovery significant when DSR is at least
# 0.95" targets a 5% false positive rate. The experiment: draw $N$ zero-skill
# strategies over $T = 1008$ days, keep the best one, estimate
# $\sigma_{\widehat{SR}}$ from the same $N$ trial SRs (as a practitioner
# would), and compute its DSR. Repeat `N_REPS` times per $N$ and count how
# often the rule fires. Every firing is a false positive because no
# strategy has skill.

# %%
rng = np.random.default_rng(SEED)
fp_n_list = [2, 5, 10, 20, 50, 100]
fp_rates = []
for n in fp_n_list:
    false_positives = 0
    done = 0
    while done < N_REPS:
        b = min(max(1, int(2.5e7 // (n * T_OBS))), N_REPS - done)
        X = rng.standard_normal((b, n, T_OBS)) * 0.01
        srs = X.mean(axis=2) / X.std(axis=2, ddof=1)
        best_sr = srs.max(axis=1)
        sr_std_hat = srs.std(axis=1, ddof=1)
        for j in range(b):
            if dsr(best_sr[j], sr_std_hat[j], n, T_OBS) >= 0.95:
                false_positives += 1
        done += b
    fp_rates.append(false_positives / N_REPS)
    print(f"N = {n:>4}: false positive rate = {fp_rates[-1]:.4f}")

assert all(rate <= 0.05 for rate in fp_rates), fp_rates

# %%
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(fp_n_list, fp_rates, marker="o", color=EDGE_COLOR, label="simulated false positive rate")
ax.axhline(0.05, color=ACCENT_COLOR, linestyle="--", label="nominal 5%")
ax.set_xscale("log")
ax.set_ylim(0, 0.08)
ax.set_xlabel("number of trials N (log scale)")
ax.set_ylabel("share of runs with DSR >= 0.95")
ax.set_title("The DSR >= 0.95 rule stays below its nominal 5% false positive rate")
ax.legend()
plt.show()

# %% [markdown]
# ## 4. Minimum Backtest Length
#
# Instead of deflating an observed SR, MinBTL asks how much history keeps
# the noise maximum at bay. Using the approximation that the annualized SR
# estimate over $y$ years of daily data has standard deviation about
# $1/\sqrt{y}$, the expected noise maximum stays below a target annualized
# Sharpe $\bar{SR}$ only when
#
# $$MinBTL \approx \left[\frac{(1-\gamma)\,\Phi^{-1}\!\left(1-\frac1N\right)
# + \gamma\,\Phi^{-1}\!\left(1-\frac{1}{Ne}\right)}{\bar{SR}}\right]^2
# \; < \; \frac{2\,\ln N}{\bar{SR}^2}$$
#
# years. Bailey, Borwein, Lopez de Prado and Zhu (2014) quote the case
# $N = 45$, $\bar{SR} = 1.0$: about five years of daily data.

# %%
years_45 = min_btl(45, 1.0)
print(f"MinBTL(N = 45, target annual SR 1.0) = {years_45:.3f} years")
assert abs(years_45 - 5.0) < 0.05

n_grid = np.unique(np.geomspace(2, 10_000, 300).astype(int))
minbtl_curve = [min_btl(n, 1.0) for n in n_grid]
upper_curve = [min_btl_upper(n, 1.0) for n in n_grid]

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(n_grid, minbtl_curve, color=EDGE_COLOR, label="MinBTL")
ax.plot(
    n_grid,
    upper_curve,
    color=NOISE_COLOR,
    linestyle="--",
    label="upper bound $2\\ln N / \\bar{SR}^2$",
)
ax.scatter([45], [years_45], color=ACCENT_COLOR, zorder=3)
ax.annotate(
    f"N = 45 -> {years_45:.1f} years",
    xy=(45, years_45),
    xytext=(90, years_45 - 2.2),
    arrowprops={"arrowstyle": "->", "color": ACCENT_COLOR},
    color=ACCENT_COLOR,
)
ax.set_xscale("log")
ax.set_xlabel("number of trials N (log scale)")
ax.set_ylabel("required backtest length (years)")
ax.set_title("Every extra round of strategy search must be paid for with more history")
ax.legend()
plt.show()

# %% [markdown]
# ## Conclusion
#
# An annualized Sharpe ratio of 1.0 estimated over four years looks
# significant when it is the only trial (PSR ≈ 0.98), but its Deflated
# Sharpe Ratio falls below 0.5 once it is the best of a few dozen trials.
# MinBTL grows roughly like 2 ln N, so every additional round of strategy
# search has to be paid for with a longer backtest.

# %% [markdown]
# ## Limitations
#
# - $SR^*$ assumes the trials are independent. Correlated trials (the usual
#   case for a parameter grid) require an estimate of the effective number
#   of independent trials, which this repository does not implement.
# - $\sigma_{\widehat{SR}}$ is itself estimated from the trial SRs and is
#   noisy for small $N$, as the false positive experiment with $N = 2$
#   already hints.
# - The expected-maximum approximation is asymptotic in $N$ and the MinBTL
#   derivation uses the $1/\sqrt{y}$ approximation for the SR standard
#   error, which ignores higher moments.
#
# ## References
#
# - Bailey, D. H., & Lopez de Prado, M. (2012). The Sharpe Ratio Efficient
#   Frontier. *Journal of Risk*, 15(2), 3-44.
# - Bailey, D. H., & Lopez de Prado, M. (2014). The Deflated Sharpe Ratio:
#   Correcting for Selection Bias, Backtest Overfitting, and Non-Normality.
#   *Journal of Portfolio Management*, 40(5), 94-107.
# - Bailey, D. H., Borwein, J. M., Lopez de Prado, M., & Zhu, Q. J. (2014).
#   Pseudo-Mathematics and Financial Charlatanism. *Notices of the American
#   Mathematical Society*, 61(5), 458-471.
