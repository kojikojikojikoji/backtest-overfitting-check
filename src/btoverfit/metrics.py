"""Sharpe ratio metrics and overfitting corrections.

Convention used throughout this module: Sharpe ratios are handled at the
observation frequency of the input returns (daily returns give a daily SR).
Annualization happens only at display time via the ``ann_factor`` argument
of :func:`sharpe` and :func:`sharpe_matrix`. In particular, :func:`psr` and
:func:`dsr` expect a NON-annualized Sharpe ratio. Passing an annualized SR
is the most common usage error and produces wildly inflated probabilities.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

EULER_GAMMA: float = 0.5772156649015329
"""Euler-Mascheroni constant, used by the False Strategy theorem."""


def sharpe(returns: np.ndarray | pd.Series, ann_factor: int | None = None) -> float:
    """Sharpe ratio of a single return series.

    Args:
        returns: One-dimensional array of periodic returns.
        ann_factor: If given (for example 252 for daily data), the ratio is
            multiplied by ``sqrt(ann_factor)``. If ``None`` the ratio stays
            at the observation frequency.

    Returns:
        Mean over sample standard deviation (``ddof=1``), optionally scaled.
    """
    arr = np.asarray(returns, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"returns must be one-dimensional, got shape {arr.shape}")
    if arr.size < 2:
        raise ValueError("need at least two observations")
    sr = arr.mean() / arr.std(ddof=1)
    if ann_factor is not None:
        sr *= np.sqrt(ann_factor)
    return float(sr)


def sharpe_matrix(M: np.ndarray, ann_factor: int | None = None) -> np.ndarray:
    """Column-wise Sharpe ratios of a T-by-N return matrix.

    Args:
        M: Return matrix with observations in rows and strategies in columns.
        ann_factor: Same meaning as in :func:`sharpe`.

    Returns:
        Array of length N with one Sharpe ratio per column.
    """
    arr = np.asarray(M, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"M must be two-dimensional, got shape {arr.shape}")
    if arr.shape[0] < 2:
        raise ValueError("need at least two observations per column")
    std = arr.std(axis=0, ddof=1)
    # Constant columns have no defined Sharpe ratio; return NaN rather than
    # inf/-inf so callers can exclude them explicitly. Rounding leaves a
    # constant column with std around 1e-18, so use the same 1e-12 cutoff as
    # the CSCV fast path instead of comparing with zero.
    std = np.where(std <= 1e-12, np.nan, std)
    with np.errstate(invalid="ignore"):
        srs = arr.mean(axis=0) / std
    if ann_factor is not None:
        srs = srs * np.sqrt(ann_factor)
    return srs


def psr(
    sr: float,
    sr_benchmark: float,
    n_obs: int,
    skew: float = 0.0,
    kurt: float = 3.0,
) -> float:
    """Probabilistic Sharpe Ratio (Bailey and Lopez de Prado, 2012).

    Probability that the true Sharpe ratio exceeds ``sr_benchmark`` given an
    estimate ``sr`` over ``n_obs`` observations::

        PSR = Phi( (sr - sr_benchmark) * sqrt(n_obs - 1)
                   / sqrt(1 - skew * sr + (kurt - 1) / 4 * sr**2) )

    Args:
        sr: Estimated Sharpe ratio, NON-annualized (daily SR for daily data).
        sr_benchmark: Benchmark Sharpe ratio in the same (non-annual) units.
        n_obs: Number of return observations T.
        skew: Sample skewness of the returns.
        kurt: RAW kurtosis of the returns (normal distribution = 3). Note
            that ``scipy.stats.kurtosis`` returns EXCESS kurtosis by default;
            add 3 before passing it here.

    Returns:
        Probability in [0, 1].

    Raises:
        ValueError: If ``kurt < 1`` (impossible for any distribution and a
            telltale sign that excess kurtosis was passed), if ``n_obs < 2``,
            or if the variance adjustment term is not positive.
    """
    if kurt < 1.0:
        raise ValueError(
            f"kurt={kurt} is below 1; pass RAW kurtosis (normal = 3), "
            "not the excess kurtosis returned by scipy.stats.kurtosis"
        )
    if n_obs < 2:
        raise ValueError("n_obs must be at least 2")
    denom_sq = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2
    if denom_sq <= 0.0:
        raise ValueError(
            f"variance adjustment 1 - skew*sr + (kurt-1)/4*sr^2 = {denom_sq:.6g} "
            "is not positive; check that sr is non-annualized"
        )
    z = (sr - sr_benchmark) * np.sqrt(n_obs - 1.0) / np.sqrt(denom_sq)
    return float(norm.cdf(z))


def expected_max_sharpe(n_trials: int, sr_std: float) -> float:
    """Expected maximum SR among independent zero-skill trials.

    False Strategy theorem approximation (Bailey et al., 2014)::

        E[max SR] ~ sr_std * ( (1 - gamma) * Phi^-1(1 - 1/N)
                               + gamma * Phi^-1(1 - 1/(N*e)) )

    Args:
        n_trials: Number of independent trials N (must be >= 2; for N = 1
            the first quantile term degenerates to Phi^-1(0) = -inf).
        sr_std: Standard deviation of the SR estimates across trials, in the
            same (non-annual) units as the SR being tested.

    Returns:
        Expected maximum Sharpe ratio (same units as ``sr_std``).
    """
    if n_trials < 2:
        raise ValueError("n_trials must be at least 2")
    if sr_std <= 0.0:
        raise ValueError("sr_std must be positive")
    n = float(n_trials)
    z1 = norm.ppf(1.0 - 1.0 / n)
    z2 = norm.ppf(1.0 - 1.0 / (n * np.e))
    return float(sr_std * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


def dsr(
    sr: float,
    sr_std: float,
    n_trials: int,
    n_obs: int,
    skew: float = 0.0,
    kurt: float = 3.0,
) -> float:
    """Deflated Sharpe Ratio (Bailey and Lopez de Prado, 2014).

    PSR evaluated against the expected maximum SR of ``n_trials``
    zero-skill trials: ``DSR = PSR(expected_max_sharpe(n_trials, sr_std))``.

    Args:
        sr: Estimated SR of the selected strategy, NON-annualized.
        sr_std: Standard deviation of the SR estimates across the trials
            (non-annualized). In practice the sample standard deviation of
            the trial SRs.
        n_trials: Number of trials the strategy was selected from (>= 2).
        n_obs: Number of return observations T.
        skew: Sample skewness of the selected strategy's returns.
        kurt: RAW kurtosis (normal = 3); see :func:`psr`.

    Returns:
        Probability that the true SR exceeds zero after deflating for
        selection bias across ``n_trials`` trials.
    """
    sr_star = expected_max_sharpe(n_trials, sr_std)
    return psr(sr, sr_star, n_obs, skew=skew, kurt=kurt)


def _max_z_factor(n_trials: int) -> float:
    """Expected maximum of N standard normals (False Strategy approximation)."""
    if n_trials < 2:
        raise ValueError("n_trials must be at least 2")
    n = float(n_trials)
    z1 = norm.ppf(1.0 - 1.0 / n)
    z2 = norm.ppf(1.0 - 1.0 / (n * np.e))
    return float((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)


def min_btl(n_trials: int, target_sr_annual: float) -> float:
    """Minimum Backtest Length in years (Bailey et al., 2014).

    Years of daily data needed so that the expected maximum annualized SR
    among ``n_trials`` zero-skill trials stays below ``target_sr_annual``.
    Uses the approximation that the annualized SR estimate over y years has
    standard deviation about ``1 / sqrt(y)``.

    Args:
        n_trials: Number of trials N (>= 2).
        target_sr_annual: Annualized SR level to protect (> 0).

    Returns:
        Required backtest length in years.
    """
    if target_sr_annual <= 0.0:
        raise ValueError("target_sr_annual must be positive")
    return float((_max_z_factor(n_trials) / target_sr_annual) ** 2)


def min_btl_upper(n_trials: int, target_sr_annual: float) -> float:
    """Upper bound ``2 * ln(N) / target_sr_annual**2`` on :func:`min_btl`."""
    if n_trials < 2:
        raise ValueError("n_trials must be at least 2")
    if target_sr_annual <= 0.0:
        raise ValueError("target_sr_annual must be positive")
    return float(2.0 * np.log(n_trials) / target_sr_annual**2)
