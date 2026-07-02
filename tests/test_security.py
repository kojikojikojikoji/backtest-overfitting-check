"""TC-12: no local absolute paths in committed files, notebooks included.

Executed notebooks bake working directories into tracebacks and printed
output, so the scan covers .ipynb files as plain text.
"""

import re
from pathlib import Path

# assembled from fragments so this file does not match its own pattern
FORBIDDEN = re.compile("|".join(["/User" + "s/", "/private/tm" + "p/", "/hom" + "e/[a-z]"]))
SCAN_SUFFIXES = {".py", ".ipynb", ".md", ".toml", ".txt", ".yml", ".yaml", ".cfg", ".example"}
SKIP_DIRS = {".git", ".venv", "data", "__pycache__", ".pytest_cache", ".ruff_cache"}

REPO_ROOT = Path(__file__).resolve().parents[1]


def iter_scannable_files():
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.relative_to(REPO_ROOT).parts):
            continue
        if path.suffix in SCAN_SUFFIXES or path.name in {".env.example", ".gitignore"}:
            yield path


def test_tc12_no_local_paths_anywhere():
    offenders = []
    for path in iter_scannable_files():
        text = path.read_text(errors="replace")
        for i, line in enumerate(text.splitlines(), start=1):
            if FORBIDDEN.search(line):
                offenders.append(f"{path.relative_to(REPO_ROOT)}:{i}")
    assert not offenders, "local paths found in: " + ", ".join(offenders[:20])
