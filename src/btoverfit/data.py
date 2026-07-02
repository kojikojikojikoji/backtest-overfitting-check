"""Loading daily price data, with a synthetic fallback for offline runs.

Local configuration comes from a ``.env`` file (see ``.env.example``): the
only key is ``DATA_DIR``, which defaults to ``./data`` relative to the
current working directory.
"""

from __future__ import annotations

import io
import os
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from btoverfit.simulation import simulate_gbm_prices

STOOQ_CSV_URL = "https://stooq.com/q/d/l/?s=%5Espx&i=d&d1={d1}&d2={d2}"
RAW_FILENAME = "spx_daily.csv"


def _data_dir(data_dir: Path | None = None) -> Path:
    if data_dir is not None:
        return Path(data_dir)
    load_dotenv()
    return Path(os.environ.get("DATA_DIR", "./data"))


def download_spx(dest: Path, start: str = "2000-01-01", end: str = "2024-12-31") -> Path:
    """Download S&P 500 (^SPX) daily data from Stooq to a CSV file.

    Uses the Stooq CSV endpoint through ``urllib`` (the Stooq reader was
    removed from pandas-datareader 0.11). Stooq sometimes serves a browser
    verification page to non-browser clients; in that case this function
    raises with instructions for a manual download.

    Args:
        dest: Output CSV path, for example ``data/raw/spx_daily.csv``.
        start: Start date, ``YYYY-MM-DD``.
        end: End date, ``YYYY-MM-DD``.

    Returns:
        The path the CSV was written to.

    Raises:
        RuntimeError: On network failure or when Stooq does not return CSV.
    """
    url = STOOQ_CSV_URL.format(d1=start.replace("-", ""), d2=end.replace("-", ""))
    manual_hint = (
        "Stooq did not return CSV data (network failure or a browser "
        "verification page). Either rerun 'python scripts/download_data.py' "
        f"later, or open {url} in a browser and save the file as {dest}. "
        "Without the file, notebook 04 falls back to synthetic prices."
    )
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            body = resp.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, OSError) as exc:
        raise RuntimeError(manual_hint) from exc
    if not body.startswith("Date,"):
        raise RuntimeError(manual_hint)
    frame = pd.read_csv(io.StringIO(body))
    if "Close" not in frame.columns or len(frame) < 100:
        raise RuntimeError(manual_hint)
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(body)
    return dest


def load_prices(
    data_dir: Path | None = None,
    synthetic_fallback: bool = False,
    seed: int = 401,
) -> pd.Series:
    """Load the ^SPX close series from ``<DATA_DIR>/raw/spx_daily.csv``.

    Args:
        data_dir: Data directory. Defaults to the ``DATA_DIR`` environment
            variable (loaded from ``.env``), falling back to ``./data``.
        synthetic_fallback: If the CSV is missing, return a GBM path from
            :func:`btoverfit.simulation.simulate_gbm_prices` instead of
            raising. The returned series is named ``"synthetic"`` so callers
            can tell the two cases apart.
        seed: Seed for the synthetic fallback.

    Returns:
        Close prices with an ascending ``DatetimeIndex``. Named ``"spx"``
        for real data and ``"synthetic"`` for the fallback.

    Raises:
        FileNotFoundError: If the CSV is missing and fallback is disabled.
    """
    csv_path = _data_dir(data_dir) / "raw" / RAW_FILENAME
    if not csv_path.exists():
        if synthetic_fallback:
            prices = simulate_gbm_prices(6300, mu_annual=0.05, sigma_annual=0.16, seed=seed)
            return prices.rename("synthetic")
        raise FileNotFoundError(
            f"{csv_path} not found. Run 'python scripts/download_data.py' first, "
            "or pass synthetic_fallback=True."
        )
    frame = pd.read_csv(csv_path, parse_dates=["Date"])
    frame = frame.sort_values("Date").set_index("Date")
    return frame["Close"].astype(float).rename("spx")


def to_returns(prices: pd.Series) -> pd.Series:
    """Simple returns ``P_t / P_{t-1} - 1`` with the leading NaN dropped."""
    return prices.pct_change().dropna()
