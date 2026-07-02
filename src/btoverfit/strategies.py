"""Toy long/flat strategies for the real-data case study.

Both strategy families compute their signal from closes up to day t and
apply the position to the day t+1 return, so no future information leaks
into the backtest (checked by the look-ahead test in ``tests/``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

WARMUP_DAYS: int = 252

MA_FAST_GRID: tuple[int, ...] = (5, 10, 15, 20, 25, 30, 40, 50)
MA_SLOW_GRID: tuple[int, ...] = (60, 80, 100, 120, 150, 200)
MOM_LOOKBACK_GRID: tuple[int, ...] = (5, 10, 15, 21, 42, 63, 84, 105, 126, 147, 168, 210, 252)
MOM_HOLDING_GRID: tuple[int, ...] = (1, 5, 21, 63)


def ma_cross_returns(prices: pd.Series, fast: int, slow: int) -> pd.Series:
    """Daily returns of a moving-average cross strategy (long or flat).

    The strategy is long the day after ``SMA_fast > SMA_slow`` (both
    computed on closes up to and including the signal day) and flat
    otherwise. No transaction costs.

    Args:
        prices: Close prices with an ascending ``DatetimeIndex``.
        fast: Fast SMA window in days (must be smaller than ``slow``).
        slow: Slow SMA window in days.

    Returns:
        Strategy return series starting at the first day with a defined
        position (index position ``slow`` of the price series).
    """
    if fast >= slow:
        raise ValueError(f"fast ({fast}) must be smaller than slow ({slow})")
    rets = prices.pct_change()
    sma_fast = prices.rolling(fast).mean()
    sma_slow = prices.rolling(slow).mean()
    signal = (sma_fast > sma_slow).astype(float)
    position = signal.shift(1)
    return (position * rets).iloc[slow:]


def momentum_returns(prices: pd.Series, lookback: int, holding: int) -> pd.Series:
    """Daily returns of a time-series momentum strategy (long or flat).

    On each rebalance day t (the first day the lookback return exists, then
    every ``holding`` days) the strategy goes long if
    ``P_t / P_{t - lookback} - 1 > 0`` and flat otherwise. The position is
    held until the next rebalance and applies from the day t+1 return.

    Args:
        prices: Close prices with an ascending ``DatetimeIndex``.
        lookback: Momentum lookback in days (>= 1).
        holding: Days between rebalances (>= 1).

    Returns:
        Strategy return series starting the day after the first rebalance.
    """
    if lookback < 1 or holding < 1:
        raise ValueError("lookback and holding must be at least 1")
    rets = prices.pct_change()
    momentum = prices / prices.shift(lookback) - 1.0
    rebalance_idx = np.arange(lookback, len(prices), holding)
    signal = pd.Series(np.nan, index=prices.index)
    signal.iloc[rebalance_idx] = (momentum.iloc[rebalance_idx] > 0).astype(float)
    position = signal.ffill().shift(1)
    return (position * rets).iloc[lookback + 1 :]


def build_strategy_grid(prices: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the 100-strategy return matrix used in notebook 04.

    48 moving-average cross strategies (8 fast x 6 slow windows) and 52
    momentum strategies (13 lookbacks x 4 holding periods). All columns are
    aligned to a common index that starts after the longest warm-up
    (252 days), so the matrix contains no NaN.

    Args:
        prices: Close prices with an ascending ``DatetimeIndex`` and more
            than ``WARMUP_DAYS + 1`` observations.

    Returns:
        A tuple ``(returns, meta)``. ``returns`` is a T-by-100 DataFrame
        with columns like ``ma_5_60`` and ``mom_21_5``; ``meta`` has one row
        per strategy with columns ``name``, ``family``, ``param1``,
        ``param2`` in the same order as the return columns.
    """
    if len(prices) <= WARMUP_DAYS + 1:
        raise ValueError(f"need more than {WARMUP_DAYS + 1} prices, got {len(prices)}")
    common_index = prices.index[WARMUP_DAYS + 1 :]
    columns: dict[str, pd.Series] = {}
    meta_rows: list[dict[str, object]] = []
    for fast in MA_FAST_GRID:
        for slow in MA_SLOW_GRID:
            name = f"ma_{fast}_{slow}"
            columns[name] = ma_cross_returns(prices, fast, slow).reindex(common_index)
            meta_rows.append({"name": name, "family": "ma_cross", "param1": fast, "param2": slow})
    for lookback in MOM_LOOKBACK_GRID:
        for holding in MOM_HOLDING_GRID:
            name = f"mom_{lookback}_{holding}"
            columns[name] = momentum_returns(prices, lookback, holding).reindex(common_index)
            meta_rows.append(
                {"name": name, "family": "momentum", "param1": lookback, "param2": holding}
            )
    returns = pd.DataFrame(columns, index=common_index)
    if returns.isna().any().any():
        raise AssertionError("strategy grid contains NaN after the common warm-up")
    return returns, pd.DataFrame(meta_rows)
