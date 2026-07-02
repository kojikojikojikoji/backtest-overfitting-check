"""Unit and numerical-verification tests for btoverfit.metrics.

Covers TC-1 (sharpe), TC-2 (PSR closed form), TC-3 (DSR properties),
TC-4 (False Strategy theorem vs simulation), TC-5 (MinBTL) and TC-13
(numbers from the Deflated Sharpe Ratio paper).
"""

import numpy as np
import pytest
from scipy.stats import norm

from btoverfit.metrics import (
    dsr,
    expected_max_sharpe,
    min_btl,
    min_btl_upper,
    psr,
    sharpe,
    sharpe_matrix,
)


class TestSharpe:
    def test_tc1_known_value(self):
        # mean = 0.01, sample std (ddof=1) = 0.02 / sqrt(2), SR = sqrt(2) / 2
        arr = np.array([0.0, 0.02])
        expected = np.sqrt(2.0) / 2.0
        assert abs(sharpe(arr) - expected) < 1e-10 * expected

    def test_tc1_annualization(self):
        arr = np.array([0.0, 0.02, -0.01, 0.03])
        assert abs(sharpe(arr, 252) - sharpe(arr) * np.sqrt(252)) < 1e-12

    def test_tc1_matrix_matches_columns(self):
        rng = np.random.default_rng(7)
        M = rng.normal(size=(100, 5))
        cols = np.array([sharpe(M[:, j]) for j in range(5)])
        assert np.allclose(sharpe_matrix(M), cols, rtol=1e-12)
        assert np.allclose(sharpe_matrix(M, 252), cols * np.sqrt(252), rtol=1e-12)

    def test_rejects_bad_input(self):
        with pytest.raises(ValueError):
            sharpe(np.zeros((3, 2)))
        with pytest.raises(ValueError):
            sharpe(np.array([0.01]))


class TestPSR:
    @pytest.mark.parametrize("sr", [0.01, 0.05, 0.1])
    @pytest.mark.parametrize("n_obs", [100, 1000])
    def test_tc2_closed_form_normal(self, sr, n_obs):
        # With skew 0 and raw kurtosis 3 the variance adjustment of the PSR
        # formula reduces to 1 + sr^2 / 2 (Lo, 2002), so the exact closed
        # form is Phi(sr * sqrt(T - 1) / sqrt(1 + sr^2 / 2)).
        expected = norm.cdf(sr * np.sqrt(n_obs - 1) / np.sqrt(1.0 + sr**2 / 2.0))
        assert abs(psr(sr, 0.0, n_obs) - expected) < 1e-12

    @pytest.mark.parametrize("n_obs", [100, 1000])
    def test_tc2_small_sr_limit(self, n_obs):
        # For sr -> 0 the adjustment vanishes and PSR(0) ~ Phi(sr * sqrt(T-1))
        sr = 0.01
        assert abs(psr(sr, 0.0, n_obs) - norm.cdf(sr * np.sqrt(n_obs - 1))) < 1e-5

    def test_rejects_excess_kurtosis(self):
        with pytest.raises(ValueError, match="RAW kurtosis"):
            psr(0.05, 0.0, 1000, kurt=0.0)


class TestDSR:
    def test_tc3a_equal_benchmark_gives_half(self):
        sr_star = expected_max_sharpe(50, 0.03)
        assert abs(dsr(sr_star, 0.03, 50, 1000) - 0.5) < 1e-12

    def test_tc3b_monotone_nonincreasing_in_trials(self):
        values = [dsr(0.08, 0.03, n, 1008) for n in [2, 5, 10, 50, 100, 1000, 10000]]
        assert all(a >= b - 1e-15 for a, b in zip(values, values[1:]))

    def test_tc3c_single_trial_rejected(self):
        with pytest.raises(ValueError):
            dsr(0.08, 0.03, 1, 1008)
        with pytest.raises(ValueError):
            expected_max_sharpe(1, 0.03)


class TestFalseStrategyTheorem:
    # The approximation is asymptotic in N; the measured error against
    # 10,000 simulated maxima is 2.3% at N = 10 and below 1% from N = 100.
    @pytest.mark.parametrize(("n_trials", "rel_tol"), [(10, 0.03), (100, 0.02), (1000, 0.02)])
    def test_tc4_simulated_maximum(self, n_trials, rel_tol):
        rng = np.random.default_rng(0)
        sim_mean = rng.standard_normal((10_000, n_trials)).max(axis=1).mean()
        theory = expected_max_sharpe(n_trials, 1.0)
        assert abs(theory - sim_mean) / sim_mean < rel_tol


class TestMinBTL:
    def test_tc5a_paper_value(self):
        # Bailey et al. (2014), Notices of the AMS: N = 45 trials at a
        # target annualized SR of 1.0 need about 5 years of daily data.
        assert abs(min_btl(45, 1.0) - 5.0) < 0.05

    @pytest.mark.parametrize("n_trials", [2, 5, 10, 45, 100, 1000, 10000])
    def test_tc5b_below_upper_bound(self, n_trials):
        assert min_btl(n_trials, 1.0) < min_btl_upper(n_trials, 1.0)

    @pytest.mark.parametrize("n_trials", [5, 45, 500])
    @pytest.mark.parametrize("target", [0.5, 1.0, 2.0])
    def test_tc5c_roundtrip(self, n_trials, target):
        years = min_btl(n_trials, target)
        assert abs(expected_max_sharpe(n_trials, 1.0 / np.sqrt(years)) - target) < 1e-10


class TestDeflatedSharpePaperExample:
    """TC-13: worked example from Bailey and Lopez de Prado (2014, JPM).

    Setup from the paper: annualized SR 2.5 over 5 years of daily data
    (T = 1250, 250 observations per year), skewness -3, raw kurtosis 10,
    best of N = 100 independent trials with V[SR_n] = 1 / (2 * 250).
    """

    SR_DAILY = 2.5 / np.sqrt(250.0)
    SR_STD = np.sqrt(1.0 / (2.0 * 250.0))

    def test_expected_max_matches_paper(self):
        # Paper: SR0 ~ 0.1132 (non-annualized)
        assert abs(expected_max_sharpe(100, self.SR_STD) - 0.1132) < 5e-5

    def test_dsr_matches_paper(self):
        # Paper: DSR = 0.9004 < 0.95, so the discovery is rejected
        value = dsr(self.SR_DAILY, self.SR_STD, 100, 1250, skew=-3.0, kurt=10.0)
        assert abs(value - 0.9004) < 5e-5

    def test_dsr_46_trials_matches_paper(self):
        # Paper: with only N = 46 trials the DSR would have been 0.9505
        value = dsr(self.SR_DAILY, self.SR_STD, 46, 1250, skew=-3.0, kurt=10.0)
        assert abs(value - 0.9505) < 5e-5

    def test_dsr_normal_returns_matches_paper(self):
        # Paper: with normal returns (skew 0, kurtosis 3) DSR = 0.9505
        # would have been reached after N = 88 independent trials
        value = dsr(self.SR_DAILY, self.SR_STD, 88, 1250, skew=0.0, kurt=3.0)
        assert abs(value - 0.9505) < 5e-4
