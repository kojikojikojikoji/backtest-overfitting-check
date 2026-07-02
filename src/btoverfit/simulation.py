"""Synthetic return and price generators used by the notebooks and tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS: int = 252


def simulate_strategy_returns(
    n_strategies: int,
    n_obs: int,
    true_sharpe_annual: float | np.ndarray = 0.0,
    vol_daily: float = 0.01,
    seed: int | None = None,
) -> np.ndarray:
    """Simulate iid normal daily strategy returns.

    Args:
        n_strategies: Number of strategies (columns).
        n_obs: Number of daily observations (rows).
        true_sharpe_annual: True annualized Sharpe ratio. Either a scalar
            applied to all strategies or an array of length ``n_strategies``
            giving each strategy its own true Sharpe.
        vol_daily: Daily return volatility (default 1%, about 15.9% a year).
        seed: Seed for ``numpy.random.default_rng``.

    Returns:
        Array of shape ``(n_obs, n_strategies)``. The daily mean of column
        ``j`` is ``true_sharpe_annual[j] * vol_daily / sqrt(252)``.
    """
    sr = np.broadcast_to(np.asarray(true_sharpe_annual, dtype=float), (n_strategies,))
    mu_daily = sr * vol_daily / np.sqrt(TRADING_DAYS)
    rng = np.random.default_rng(seed)
    return rng.normal(loc=mu_daily, scale=vol_daily, size=(n_obs, n_strategies))


def simulate_gbm_prices(
    n_obs: int,
    mu_annual: float = 0.05,
    sigma_annual: float = 0.16,
    s0: float = 100.0,
    seed: int | None = None,
) -> pd.Series:
    """Simulate a geometric Brownian motion price path on business days.

    Args:
        n_obs: Number of daily prices.
        mu_annual: Annual drift of the price process.
        sigma_annual: Annual volatility.
        s0: Initial price.
        seed: Seed for ``numpy.random.default_rng``.

    Returns:
        Price series indexed by business days starting 2000-01-03.
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / TRADING_DAYS
    drift = (mu_annual - 0.5 * sigma_annual**2) * dt
    shocks = rng.normal(loc=drift, scale=sigma_annual * np.sqrt(dt), size=n_obs - 1)
    log_prices = np.concatenate([[0.0], np.cumsum(shocks)])
    index = pd.bdate_range("2000-01-03", periods=n_obs)
    return pd.Series(s0 * np.exp(log_prices), index=index, name="gbm")
