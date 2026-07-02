"""Shared matplotlib styling and figure helpers for the notebooks."""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from btoverfit.metrics import dsr, expected_max_sharpe, psr

NOISE_COLOR = "#8c8c8c"
EDGE_COLOR = "#2b6cb0"
ACCENT_COLOR = "#c05621"


def set_style() -> None:
    """Apply the shared plot style (white background, light grid, >= 11pt)."""
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.grid": True,
            "grid.color": "#dddddd",
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.labelsize": 11,
            "legend.fontsize": 10.5,
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_logit_distribution(
    logits: np.ndarray,
    pbo: float,
    label: str = "",
    ax: plt.Axes | None = None,
    color: str = EDGE_COLOR,
) -> plt.Axes:
    """Histogram of CSCV logits with a lambda = 0 line and a PBO note.

    Pass the same ``ax`` twice to overlay two strategy sets.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4.5))
    tag = f"{label}: PBO = {pbo:.2f}" if label else f"PBO = {pbo:.2f}"
    ax.hist(logits, bins=40, density=True, alpha=0.55, color=color, label=tag)
    ax.axvline(0.0, color="black", linewidth=1.2, linestyle="--")
    ax.set_xlabel("logit of out-of-sample rank, $\\lambda$")
    ax.set_ylabel("density")
    ax.legend()
    return ax


def plot_degradation(
    is_perf: np.ndarray,
    oos_perf: np.ndarray,
    ax: plt.Axes | None = None,
    color: str = EDGE_COLOR,
) -> plt.Axes:
    """IS versus OOS scatter with an OLS line, slope and P(OOS < 0) notes."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    slope, intercept = np.polyfit(is_perf, oos_perf, 1)
    prob_loss = float(np.mean(oos_perf < 0.0))
    ax.scatter(is_perf, oos_perf, s=8, alpha=0.25, color=color, edgecolors="none")
    xs = np.linspace(is_perf.min(), is_perf.max(), 50)
    ax.plot(xs, slope * xs + intercept, color=ACCENT_COLOR, linewidth=1.8)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.annotate(
        f"slope = {slope:.2f}\nP(OOS < 0) = {prob_loss:.2f}",
        xy=(0.03, 0.97),
        xycoords="axes fraction",
        va="top",
        fontsize=10.5,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85, "edgecolor": "#cccccc"},
    )
    ax.set_xlabel("in-sample Sharpe ratio (annualized)")
    ax.set_ylabel("out-of-sample Sharpe ratio (annualized)")
    return ax


def plot_dsr_vs_trials(
    sr_annual: float,
    n_obs: int,
    n_trials_list: Sequence[int],
    sr_std: float,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """DSR of a fixed strategy as the number of trials grows (log x-axis).

    Args:
        sr_annual: Annualized SR of the strategy under evaluation.
        n_obs: Number of daily observations behind the estimate.
        n_trials_list: Trial counts to evaluate. ``1`` is shown as PSR(0)
            because the expected-maximum correction needs at least 2 trials.
        sr_std: Standard deviation of the trial SRs, non-annualized.
        ax: Optional axes to draw on.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4.5))
    sr_daily = sr_annual / np.sqrt(252.0)
    values = [
        psr(sr_daily, 0.0, n_obs) if n == 1 else dsr(sr_daily, sr_std, n, n_obs)
        for n in n_trials_list
    ]
    ax.plot(n_trials_list, values, marker="o", color=EDGE_COLOR, linewidth=1.6)
    ax.axhline(0.95, color=ACCENT_COLOR, linewidth=1.0, linestyle="--", label="0.95 (significant)")
    ax.axhline(0.5, color="black", linewidth=1.0, linestyle=":", label="0.50 (coin flip)")
    ax.set_xscale("log")
    ax.set_xlabel("number of trials N (log scale)")
    ax.set_ylabel("Deflated Sharpe Ratio")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="lower left")
    return ax


def plot_expected_max_curve(
    n_list: Sequence[int],
    sim_means: Sequence[float],
    sr_std: float,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Theoretical E[max SR] curve with simulated means overlaid.

    Args:
        n_list: Trial counts of the simulation points.
        sim_means: Simulated mean maximum SR for each entry of ``n_list``.
        sr_std: Standard deviation of a single trial's SR estimate (same
            units as ``sim_means``, typically annualized here).
        ax: Optional axes to draw on.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4.5))
    dense = np.unique(np.geomspace(2, max(n_list), 200).astype(int))
    theory = [expected_max_sharpe(n, sr_std) for n in dense]
    ax.plot(dense, theory, color=EDGE_COLOR, linewidth=1.8, label="False Strategy theorem")
    ax.scatter(n_list, sim_means, color=ACCENT_COLOR, zorder=3, s=30, label="simulation")
    ax.set_xscale("log")
    ax.set_xlabel("number of trials N (log scale)")
    ax.set_ylabel("expected maximum Sharpe ratio")
    ax.legend(loc="upper left")
    return ax
