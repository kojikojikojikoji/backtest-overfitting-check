"""Download S&P 500 (^SPX) daily closes from Stooq into DATA_DIR/raw/.

Usage:
    python scripts/download_data.py

The target directory comes from the DATA_DIR environment variable (see
.env.example) and defaults to ./data. The raw CSV is gitignored because
Stooq's redistribution terms could not be confirmed. If Stooq serves a
browser verification page instead of CSV, the error message explains how
to download the file manually; notebook 04 also runs without the file by
falling back to synthetic prices.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dotenv import load_dotenv

from btoverfit.data import RAW_FILENAME, download_spx


def main() -> int:
    load_dotenv()
    data_dir = Path(os.environ.get("DATA_DIR", "./data"))
    dest = data_dir / "raw" / RAW_FILENAME
    try:
        path = download_spx(dest)
    except RuntimeError as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        return 1
    print(f"Saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
