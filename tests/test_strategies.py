"""Tests for the toy strategies (TC-9 look-ahead, TC-10 grid) and data helpers."""

import numpy as np
import pandas as pd
import pytest

from btoverfit.data import load_prices, to_returns
from btoverfit.simulation import simulate_gbm_prices, simulate_strategy_returns
from btoverfit.strategies import build_strategy_grid, ma_cross_returns, momentum_returns

PRICES = simulate_gbm_prices(1500, seed=42)


class TestLookAhead:
    """TC-9: removing the last price must not change earlier positions."""

    @pytest.mark.parametrize(("fast", "slow"), [(5, 60), (20, 100), (50, 200)])
    def test_ma_cross(self, fast, slow):
        full = ma_cross_returns(PRICES, fast, slow)
        trimmed = ma_cross_returns(PRICES.iloc[:-1], fast, slow)
        common = trimmed.index
        assert np.allclose(full.loc[common], trimmed, atol=0, rtol=0, equal_nan=True)

    @pytest.mark.parametrize(("lookback", "holding"), [(5, 1), (21, 5), (252, 63)])
    def test_momentum(self, lookback, holding):
        full = momentum_returns(PRICES, lookback, holding)
        trimmed = momentum_returns(PRICES.iloc[:-1], lookback, holding)
        common = trimmed.index
        assert np.allclose(full.loc[common], trimmed, atol=0, rtol=0, equal_nan=True)


class TestStrategyDefinitions:
    def test_ma_cross_rejects_fast_ge_slow(self):
        with pytest.raises(ValueError):
            ma_cross_returns(PRICES, 60, 60)
        with pytest.raises(ValueError):
            ma_cross_returns(PRICES, 100, 60)

    def test_ma_cross_long_or_flat(self):
        rets = ma_cross_returns(PRICES, 10, 60)
        market = PRICES.pct_change().loc[rets.index]
        position = rets / market.replace(0.0, np.nan)
        assert set(np.round(position.dropna(), 12)).issubset({0.0, 1.0})

    def test_momentum_matches_day_by_day_oracle(self):
        # Independent oracle: for each return day t, the position must equal
        # the sign (0/1) of the lookback momentum at the most recent
        # rebalance day at or before t - 1.
        lookback, holding = 21, 5
        rets = momentum_returns(PRICES, lookback, holding)
        prices = PRICES.to_numpy()
        rebalance_days = np.arange(lookback, len(PRICES), holding)
        for t in range(lookback + 1, lookback + 301):  # spot-check 300 days
            last_rebalance = rebalance_days[rebalance_days <= t - 1].max()
            momentum = prices[last_rebalance] / prices[last_rebalance - lookback] - 1.0
            expected_position = 1.0 if momentum > 0 else 0.0
            market_ret = prices[t] / prices[t - 1] - 1.0
            assert rets.iloc[t - (lookback + 1)] == pytest.approx(
                expected_position * market_ret, abs=1e-15
            )


class TestGrid:
    """TC-10: shape, NaN, names and parameter constraints of the grid."""

    def test_shape_and_no_nan(self):
        returns, meta = build_strategy_grid(PRICES)
        assert returns.shape == (1500 - 253, 100)
        assert not returns.isna().any().any()
        assert len(meta) == 100

    def test_names_match_meta(self):
        returns, meta = build_strategy_grid(PRICES)
        assert list(returns.columns) == list(meta["name"])
        for _, row in meta.iterrows():
            prefix = "ma" if row["family"] == "ma_cross" else "mom"
            assert row["name"] == f"{prefix}_{row['param1']}_{row['param2']}"

    def test_no_fast_ge_slow(self):
        _, meta = build_strategy_grid(PRICES)
        ma = meta[meta["family"] == "ma_cross"]
        assert (ma["param1"] < ma["param2"]).all()
        assert len(ma) == 48
        assert len(meta[meta["family"] == "momentum"]) == 52


class TestDataHelpers:
    def test_to_returns(self):
        prices = pd.Series([100.0, 110.0, 99.0], index=pd.bdate_range("2020-01-01", periods=3))
        rets = to_returns(prices)
        assert np.allclose(rets.to_numpy(), [0.1, -0.1])
        assert len(rets) == 2

    def test_load_prices_synthetic_fallback(self, tmp_path):
        prices = load_prices(data_dir=tmp_path, synthetic_fallback=True, seed=401)
        assert prices.name == "synthetic"
        assert len(prices) == 6300
        assert prices.index.is_monotonic_increasing

    def test_load_prices_missing_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_prices(data_dir=tmp_path, synthetic_fallback=False)

    def test_load_prices_reads_csv(self, tmp_path):
        raw = tmp_path / "raw"
        raw.mkdir()
        (raw / "spx_daily.csv").write_text(
            "Date,Open,High,Low,Close\n2020-01-03,2,3,1,2.5\n2020-01-02,1,2,1,1.5\n"
        )
        prices = load_prices(data_dir=tmp_path)
        assert prices.name == "spx"
        assert list(prices) == [1.5, 2.5]  # sorted ascending by date


class TestSimulation:
    def test_strategy_returns_shape_and_mean(self):
        true_sr = np.linspace(0.0, 2.0, 10)
        M = simulate_strategy_returns(10, 200_000, true_sharpe_annual=true_sr, seed=9)
        assert M.shape == (200_000, 10)
        expected_mu = true_sr * 0.01 / np.sqrt(252)
        assert np.allclose(M.mean(axis=0), expected_mu, atol=1e-4)

    def test_gbm_reproducible(self):
        a = simulate_gbm_prices(100, seed=1)
        b = simulate_gbm_prices(100, seed=1)
        pd.testing.assert_series_equal(a, b)
        assert a.index[0] == pd.Timestamp("2000-01-03")
