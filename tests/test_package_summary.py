"""PyPI refuses an upload whose core-metadata Summary is over 512 characters.

The publish workflow runs only after a release is created, so a summary that
grew past the limit is found after the tag exists. This catches it in CI.
"""

import tomllib
from pathlib import Path

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"


def test_summary_fits_pypi_limit() -> None:
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    summary = project["description"]
    assert "\n" not in summary
    assert len(summary) <= 512
