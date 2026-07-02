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
# # 02 CSCV and the Probability of Backtest Overfitting
#
# Combinatorially Symmetric Cross-Validation (CSCV) answers one question
# from the returns matrix alone: how often does the in-sample best strategy
# fall below the median out of sample? That frequency is the Probability of
# Backtest Overfitting (PBO). This notebook builds the algorithm step by
# step on a small example, then applies it to a noise-only strategy set and
# a set with genuine skill differences.

# %% [markdown]
# **日本語要約**（4行）
#
# - CSCV は時系列ブロックの全対称分割を使い、「IS で最良だった戦略の OOS 順位」の分布から PBO を推定する。
# - 小さな例（T=200, N=10, S=4）でアルゴリズムの各ステップ（分割・組合せ・IS 最良・OOS 順位・logit）を中間値つきで確認する。
# - ノイズのみの 100 戦略では PBO ≈ 0.5、真のシャープに勾配を付けた 100 戦略では PBO < 0.1 となり、両者が明確に分離する。
# - PBO は単一の行列に対しては推定ばらつきを持つため、複数シードでの分布も確認する。

# %% [markdown]
# ## What this notebook shows
#
# - The CSCV algorithm, implemented cell by cell against the pseudocode of
#   Bailey, Borwein, Lopez de Prado and Zhu (2017), with intermediate values
#   printed on a small example.
# - PBO near 0.5 for 100 noise-only strategies and PBO below 0.1 for 100
#   strategies whose true annualized Sharpe ratios spread over [0, 2].
# - In-sample versus out-of-sample degradation plots that separate selection
#   bias from persistent edge.

# %%
import itertools
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata

from btoverfit.cscv import cscv
from btoverfit.metrics import sharpe_matrix
from btoverfit.plotting import (
    EDGE_COLOR,
    NOISE_COLOR,
    plot_degradation,
    plot_logit_distribution,
    set_style,
)
from btoverfit.simulation import simulate_strategy_returns

set_style()

CI = os.environ.get("CI", "").lower() == "true"
N_BLOCKS = 16  # C(16, 8) = 12,870 combinations; fast enough to keep in CI
SEED_NOISE = 17
SEED_EDGE = 202
print(f"CI mode: {CI}; CSCV uses S = {N_BLOCKS} blocks in both modes")

# %% [markdown]
# ## 1. The algorithm on a small example
#
# Input: a returns matrix $M$ with $T$ rows (time) and $N$ columns
# (strategies), a block count $S$ (even) and a performance metric $R$
# (Sharpe ratio here; only ranks matter, so annualization changes nothing).
#
# 1. Split the rows of $M$, in time order, into $S$ equal blocks.
# 2. For every choice $c$ of $S/2$ blocks: the chosen blocks form the
#    in-sample set $J$, the rest the out-of-sample set $\bar J$.
# 3. Compute $R_{IS}$ and $R_{OOS}$ for all strategies, pick
#    $n^* = \arg\max_n R_{IS}[n]$, and record the relative out-of-sample
#    rank $\bar\omega_c = \mathrm{rank}(R_{OOS}[n^*]) / (N+1)$
#    (ascending ranks, 1 = worst, ties get average ranks).
# 4. Convert to a logit $\lambda_c = \ln\frac{\bar\omega_c}{1-\bar\omega_c}$
#    and report $PBO = \frac{1}{|C|}\sum_c \mathbf{1}[\lambda_c \le 0]$.
#
# $\lambda_c \le 0$ means the in-sample winner did no better than the
# out-of-sample median. For pure noise $\bar\omega$ is uniform and PBO
# approaches 0.5. The walk-through below uses $T=200$, $N=10$, $S=4$.

# %%
T_SMALL, N_SMALL, S_SMALL = 200, 10, 4
M_small = simulate_strategy_returns(N_SMALL, T_SMALL, true_sharpe_annual=0.0, seed=2)

# step 1: block split (time order preserved, no shuffling)
block_len = T_SMALL // S_SMALL
blocks = M_small.reshape(S_SMALL, block_len, N_SMALL)
print(f"step 1: {S_SMALL} blocks of {block_len} rows x {N_SMALL} strategies")

# step 2: all combinations of S/2 blocks
combos = list(itertools.combinations(range(S_SMALL), S_SMALL // 2))
print(f"step 2: C({S_SMALL}, {S_SMALL // 2}) = {len(combos)} combinations: {combos}")

# %%
# steps 3 and 4 for the first combination, with every intermediate value
combo = combos[0]
oos_blocks = sorted(set(range(S_SMALL)) - set(combo))
is_matrix = np.concatenate([blocks[b] for b in combo])
oos_matrix = np.concatenate([blocks[b] for b in oos_blocks])
r_is = sharpe_matrix(is_matrix)
r_oos = sharpe_matrix(oos_matrix)
n_star = int(np.argmax(r_is))
ranks = rankdata(r_oos, method="average")
omega = ranks[n_star] / (N_SMALL + 1)
lam = np.log(omega / (1 - omega))
print(f"combination {combo}: IS blocks {combo}, OOS blocks {tuple(oos_blocks)}")
print("R_IS  =", np.round(r_is, 3))
print("R_OOS =", np.round(r_oos, 3))
print(f"step 3: n* = {n_star} (IS best), OOS rank = {ranks[n_star]:.0f} of {N_SMALL}")
print(f"step 4: omega = {omega:.3f}, lambda = {lam:.3f}")

# %%
# the same numbers from the packaged implementation (first combination)
result_small = cscv(M_small, n_blocks=S_SMALL)
assert abs(result_small.logits[0] - lam) < 1e-12
print("all 6 logits:", np.round(result_small.logits, 3))
print(f"PBO of the small example: {result_small.pbo:.3f}")

# %% [markdown]
# ### Figure 1: how the blocks are recombined
#
# Each row below is one train/test split of the same time axis. CSCV never
# reorders rows inside a block, and every block appears in-sample in exactly
# half of the combinations, which is what makes the procedure symmetric.

# %%
fig, ax = plt.subplots(figsize=(8, 2.8))
shown = [combos[0], combos[1], combos[-1]]
grid = np.array([[1 if b in c else 0 for b in range(S_SMALL)] for c in shown])
ax.imshow(grid, aspect="auto", cmap=plt.matplotlib.colors.ListedColormap([NOISE_COLOR, EDGE_COLOR]))
for spine in ax.spines.values():
    spine.set_visible(False)
ax.set_xticks(range(S_SMALL), [f"block {b}" for b in range(S_SMALL)])
ax.set_yticks(range(len(shown)), [f"split {c}" for c in shown])
ax.set_xlabel("time (each block = 50 consecutive days)")
ax.set_title("Three of the six CSCV splits: blue = in-sample, gray = out-of-sample")
for i in range(len(shown)):
    for j in range(S_SMALL):
        ax.text(j, i, "IS" if grid[i, j] else "OOS", ha="center", va="center", color="white")
plt.show()

# %% [markdown]
# ## 2. Full run: noise-only versus genuine, heterogeneous skill
#
# Two strategy sets, each with $N = 100$ and $T = 2000$ daily observations,
# evaluated with $S = 16$ blocks (12,870 combinations):
#
# - **noise set**: every true annualized Sharpe ratio is 0;
# - **edge set**: true annualized Sharpe ratios spread evenly over
#   `linspace(0, 2, 100)`, one value per strategy.
#
# The spread matters. If all skilled strategies shared one identical
# positive Sharpe, the in-sample best would be a random pick among equals,
# its out-of-sample rank would be uniform, and PBO would sit at 0.5 despite
# the real skill. Heterogeneous skill is what a persistent winner looks
# like.

# %%
M_noise = simulate_strategy_returns(100, 2000, true_sharpe_annual=0.0, seed=SEED_NOISE)
true_sr_edge = np.linspace(0.0, 2.0, 100)
M_edge = simulate_strategy_returns(100, 2000, true_sharpe_annual=true_sr_edge, seed=SEED_EDGE)

result_noise = cscv(M_noise, n_blocks=N_BLOCKS)
result_edge = cscv(M_edge, n_blocks=N_BLOCKS)
print(f"noise set: PBO = {result_noise.pbo:.3f}, P(OOS < 0) = {result_noise.prob_oos_loss:.3f}")
print(f"edge set : PBO = {result_edge.pbo:.3f}, P(OOS < 0) = {result_edge.prob_oos_loss:.3f}")

assert 0.4 <= result_noise.pbo <= 0.6, result_noise.pbo
assert result_edge.pbo <= 0.1, result_edge.pbo

# %% [markdown]
# ### Figure 2: the logit distributions separate the two worlds

# %%
ax = plot_logit_distribution(result_noise.logits, result_noise.pbo, "noise only", color=NOISE_COLOR)
plot_logit_distribution(result_edge.logits, result_edge.pbo, "heterogeneous skill", ax=ax)
ax.set_title("CSCV logits: noise centers on zero, real skill shifts far right")
assets_dir = Path("..") / "assets"
assets_dir.mkdir(exist_ok=True)
plt.savefig(assets_dir / "readme_pbo_logits.png")
plt.show()

# %% [markdown]
# ### Figure 3: in-sample versus out-of-sample degradation
#
# Each point is one CSCV split: the in-sample annualized Sharpe of the
# selected strategy against its out-of-sample annualized Sharpe. For noise
# the cloud collapses toward zero and about half the points land below
# zero; for real skill the cloud stays high.

# %%
ANN = np.sqrt(252.0)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
plot_degradation(
    result_noise.is_perf * ANN, result_noise.oos_perf * ANN, ax=axes[0], color=NOISE_COLOR
)
axes[0].set_title("Noise only: the IS winner mean-reverts")
plot_degradation(result_edge.is_perf * ANN, result_edge.oos_perf * ANN, ax=axes[1])
axes[1].set_title("Heterogeneous skill: performance persists")
plt.show()

# %% [markdown]
# ### Figure 4: the out-of-sample rank $\bar\omega$ itself
#
# PBO is just the mass of this distribution at or below one half. The noise
# set is close to uniform on $(0, 1)$; the edge set piles up near 1.

# %%
omega_noise = 1.0 / (1.0 + np.exp(-result_noise.logits))
omega_edge = 1.0 / (1.0 + np.exp(-result_edge.logits))
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.hist(omega_noise, bins=25, alpha=0.6, density=True, color=NOISE_COLOR, label="noise only")
ax.hist(omega_edge, bins=25, alpha=0.6, density=True, color=EDGE_COLOR, label="heterogeneous skill")
ax.axvline(0.5, color="black", linestyle="--", linewidth=1.1)
ax.set_xlabel("relative out-of-sample rank $\\bar\\omega$ of the in-sample best")
ax.set_ylabel("density")
ax.set_title("Noise ranks are near-uniform; skilled winners stay near the top")
ax.legend()
plt.show()

# %% [markdown]
# ### Sampling variability of PBO across data draws
#
# A single returns matrix gives a single PBO estimate, and that estimate
# carries sampling noise because all 12,870 splits reuse the same data. The
# cell below repeats the noise-only experiment over independent seeds; the
# average lands near 0.5 while individual draws spread widely. Treat a PBO
# from one matrix as an estimate, not a certainty.

# %%
n_repeat = 6 if CI else 20
pbo_draws = []
for seed in range(n_repeat):
    M = simulate_strategy_returns(100, 2000, true_sharpe_annual=0.0, seed=seed)
    pbo_draws.append(cscv(M, n_blocks=N_BLOCKS).pbo)
print("noise-only PBO by seed:", np.round(pbo_draws, 3))
print(f"mean = {np.mean(pbo_draws):.3f}, sd = {np.std(pbo_draws):.3f}")

# %% [markdown]
# ## Conclusion
#
# With fixed seeds, CSCV assigns a PBO of about 0.5 to the noise-only set
# and a PBO below 0.1 to the set with genuine, heterogeneous skill. The
# logit distribution and the in-sample versus out-of-sample degradation
# plot separate selection bias from persistent edge using nothing but the
# returns matrix.

# %% [markdown]
# ## Limitations
#
# - Blocking preserves serial dependence only within blocks; dependence
#   across block boundaries is broken by the recombination.
# - The choice of $S$ trades combination count against block length: larger
#   $S$ gives more splits but shorter, noisier blocks.
# - PBO is a statement about relative ranks. A low PBO does not promise
#   positive absolute returns, and a single-matrix PBO estimate carries the
#   sampling variability shown above.
#
# ## References
#
# - Bailey, D. H., Borwein, J. M., Lopez de Prado, M., & Zhu, Q. J. (2017).
#   The Probability of Backtest Overfitting. *Journal of Computational
#   Finance*, 20(4), 39-69.
# - Bailey, D. H., Borwein, J. M., Lopez de Prado, M., & Zhu, Q. J. (2014).
#   Pseudo-Mathematics and Financial Charlatanism. *Notices of the American
#   Mathematical Society*, 61(5), 458-471.
# - Lopez de Prado, M. (2018). *Advances in Financial Machine Learning*.
#   Wiley. Chapter 11.
