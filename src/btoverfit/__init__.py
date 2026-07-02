"""Tools for detecting backtest overfitting.

Implements CSCV/PBO, the Probabilistic and Deflated Sharpe Ratio,
Minimum Backtest Length and the expected maximum Sharpe ratio under
multiple testing, following Bailey, Borwein, Lopez de Prado and Zhu.
"""

from btoverfit.cscv import CSCVResult, cscv
from btoverfit.data import download_spx, load_prices, to_returns
from btoverfit.metrics import (
    dsr,
    expected_max_sharpe,
    min_btl,
    min_btl_upper,
    psr,
    sharpe,
    sharpe_matrix,
)
from btoverfit.simulation import simulate_gbm_prices, simulate_strategy_returns
from btoverfit.strategies import build_strategy_grid, ma_cross_returns, momentum_returns

__all__ = [
    "CSCVResult",
    "cscv",
    "download_spx",
    "load_prices",
    "to_returns",
    "sharpe",
    "sharpe_matrix",
    "psr",
    "expected_max_sharpe",
    "dsr",
    "min_btl",
    "min_btl_upper",
    "simulate_strategy_returns",
    "simulate_gbm_prices",
    "ma_cross_returns",
    "momentum_returns",
    "build_strategy_grid",
]
