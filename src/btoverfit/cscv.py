"""Combinatorially Symmetric Cross-Validation (CSCV) and the PBO.

Implements the algorithm of Bailey, Borwein, Lopez de Prado and Zhu (2017),
"The Probability of Backtest Overfitting". Rows of the return matrix are
split, in time order, into S equal blocks; every choice of S/2 blocks forms
one in-sample set, the complement the out-of-sample set. For each split the
in-sample best strategy is located and its out-of-sample relative rank is
converted to a logit. The Probability of Backtest Overfitting (PBO) is the
share of splits whose logit is at or below zero, meaning the in-sample
winner performed no better than the out-of-sample median.
"""

from __future__ import annotations

import functools
import itertools
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

from btoverfit.metrics import sharpe_matrix


@dataclass(frozen=True)
class CSCVResult:
    """Output of :func:`cscv`.

    Attributes:
        logits: Logit of the out-of-sample relative rank of the in-sample
            best strategy, one per block combination
            (length ``C(n_blocks, n_blocks // 2)``).
        pbo: Probability of Backtest Overfitting, ``mean(logits < 0)`` per the paper.
        is_perf: In-sample metric of the in-sample best strategy per split.
        oos_perf: Out-of-sample metric of the same strategy per split.
        prob_oos_loss: ``mean(oos_perf < 0)``.
        slope: OLS slope of ``oos_perf`` on ``is_perf``.
    """

    logits: np.ndarray
    pbo: float
    is_perf: np.ndarray
    oos_perf: np.ndarray
    prob_oos_loss: float
    slope: float


def _combination_matrix(n_blocks: int) -> np.ndarray:
    """0/1 indicator matrix of all C(S, S/2) in-sample block choices.

    Combinations are enumerated in the lexicographic order of
    ``itertools.combinations`` so results are deterministic.
    """
    combos = list(itertools.combinations(range(n_blocks), n_blocks // 2))
    ind = np.zeros((len(combos), n_blocks), dtype=float)
    for i, combo in enumerate(combos):
        ind[i, list(combo)] = 1.0
    return ind


def _sharpe_from_block_sums(
    ind: np.ndarray,
    block_sums: np.ndarray,
    block_sumsq: np.ndarray,
    rows_per_set: int,
    ann_factor: int | None,
) -> np.ndarray:
    """Sharpe ratios for every (combination, strategy) pair from block sums.

    Combining per-block sums and sums of squares gives the mean and the
    ``ddof=1`` variance of each in-sample or out-of-sample set in O(1) per
    block, so the full CSCV loop avoids touching the raw T-by-N matrix.
    """
    s = ind @ block_sums  # (n_combos, N) sums
    ss = ind @ block_sumsq  # (n_combos, N) sums of squares
    mean = s / rows_per_set
    var = (ss - rows_per_set * mean**2) / (rows_per_set - 1)
    # A constant column has no defined Sharpe ratio. Mark it NaN (the naive
    # path does the same) instead of clamping the variance, which produced
    # huge finite values that could win in-sample selection.
    var = np.where(var <= 1e-24, np.nan, var)
    with np.errstate(invalid="ignore"):
        srs = mean / np.sqrt(var)
    if ann_factor is not None:
        srs = srs * np.sqrt(ann_factor)
    return srs


def _resolve_fast_path(metric: Callable[[np.ndarray], np.ndarray]) -> tuple[bool, int | None]:
    """Detect whether ``metric`` is the built-in Sharpe metric.

    Returns ``(fast, ann_factor)``. The fast block-sum path applies to
    ``sharpe_matrix`` itself and to ``functools.partial(sharpe_matrix,
    ann_factor=...)``. Any other callable falls back to the generic path.
    """
    if metric is sharpe_matrix:
        return True, None
    if (
        isinstance(metric, functools.partial)
        and metric.func is sharpe_matrix
        and not metric.args
        and set(metric.keywords) <= {"ann_factor"}
    ):
        return True, metric.keywords.get("ann_factor")
    return False, None


def cscv(
    M: np.ndarray,
    n_blocks: int = 16,
    metric: Callable[[np.ndarray], np.ndarray] = sharpe_matrix,
) -> CSCVResult:
    """Run CSCV on a T-by-N strategy return matrix.

    Args:
        M: Return matrix, observations in rows (time order), strategies in
            columns. Rows beyond ``T - T % n_blocks`` are dropped.
        n_blocks: Number of blocks S (even, default 16 which yields
            C(16, 8) = 12,870 combinations).
        metric: Performance metric mapping a T-by-N matrix to a length-N
            vector. Defaults to the (non-annualized) Sharpe ratio. Because
            PBO uses ranks only, annualization does not change the PBO.

    Returns:
        A :class:`CSCVResult`. ``logits`` follow the enumeration order of
        ``itertools.combinations(range(n_blocks), n_blocks // 2)``.

    Raises:
        ValueError: If ``n_blocks`` is odd or the matrix is too small to
            give at least two rows per in-sample set.
    """
    if n_blocks % 2 != 0:
        raise ValueError(f"n_blocks must be even, got {n_blocks}")
    arr = np.asarray(M, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"M must be two-dimensional, got shape {arr.shape}")
    t_obs, n_strat = arr.shape
    block_len = t_obs // n_blocks
    if block_len < 1 or block_len * (n_blocks // 2) < 2:
        raise ValueError(f"matrix with {t_obs} rows is too short for {n_blocks} blocks")
    arr = arr[: block_len * n_blocks]

    ind = _combination_matrix(n_blocks)
    n_combos = ind.shape[0]
    fast, ann_factor = _resolve_fast_path(metric)

    if fast:
        blocks = arr.reshape(n_blocks, block_len, n_strat)
        block_sums = blocks.sum(axis=1)
        block_sumsq = (blocks**2).sum(axis=1)
        rows_per_set = block_len * (n_blocks // 2)
        r_is = _sharpe_from_block_sums(ind, block_sums, block_sumsq, rows_per_set, ann_factor)
        r_oos = _sharpe_from_block_sums(
            1.0 - ind, block_sums, block_sumsq, rows_per_set, ann_factor
        )
    else:
        blocks = arr.reshape(n_blocks, block_len, n_strat)
        r_is = np.empty((n_combos, n_strat))
        r_oos = np.empty((n_combos, n_strat))
        all_blocks = frozenset(range(n_blocks))
        for i, combo in enumerate(itertools.combinations(range(n_blocks), n_blocks // 2)):
            oos_blocks = sorted(all_blocks - set(combo))
            r_is[i] = metric(np.concatenate([blocks[b] for b in combo], axis=0))
            r_oos[i] = metric(np.concatenate([blocks[b] for b in oos_blocks], axis=0))

    # NaN columns (undefined Sharpe) must never be selected in-sample and
    # must rank worst out-of-sample; rankdata would otherwise rank NaN highest.
    r_is_sel = np.where(np.isnan(r_is), -np.inf, r_is)
    r_oos_rank = np.where(np.isnan(r_oos), -np.inf, r_oos)
    best = np.argmax(r_is_sel, axis=1)  # ties resolved to the lowest index
    rows = np.arange(n_combos)
    oos_ranks = rankdata(r_oos_rank, method="average", axis=1)  # ascending, 1 = worst
    omega = oos_ranks[rows, best] / (n_strat + 1)
    logits = np.log(omega / (1.0 - omega))

    is_perf = r_is[rows, best]
    oos_perf = r_oos[rows, best]
    slope = float(np.polyfit(is_perf, oos_perf, 1)[0])
    return CSCVResult(
        logits=logits,
        pbo=float(np.mean(logits < 0.0)),
        is_perf=is_perf,
        oos_perf=oos_perf,
        prob_oos_loss=float(np.mean(oos_perf < 0.0)),
        slope=slope,
    )
