"""AMIP all-grid launchers must not list refused cube cases (#2782).

Their cube cases (retired finite_volume, or fv3_duo with the main-path smoke
physics) are refused until FV3-duo parity
(docs/architecture/cube_duo_only_retirement.md), so they can only ever fail.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO_ROOT))

from scripts.validate import smoke_test_amip_all_grids as allgrids  # noqa: E402


def test_allgrids_smoke_has_no_cube_case():
    grids = {c["grid_type"] for c in allgrids._GRID_RESOLUTIONS.values()}
    assert grids, "all-grids smoke matrix is empty"
    assert "cubed_sphere" not in grids


@pytest.mark.parametrize("script", ["run_amip30y_allgrids_local.sh",
                                    "amip_pipeline_proof.sh"])
def test_allgrids_shell_cases_have_no_cube_row(script):
    text = (_REPO_ROOT / "scripts" / "run" / script).read_text()
    block = re.search(r"^CASES=\((.*?)^\)", text, re.S | re.M)
    assert block is not None, f"{script}: CASES array not found"
    assert re.search(r'"\s*gaussian\s', block.group(1)), f"{script}: no gaussian row"
    assert "cubed_sphere" not in block.group(0), block.group(0)


@pytest.mark.parametrize("script", ["run_amip30y_allgrids_local.sh",
                                    "amip_pipeline_proof.sh"])
def test_allgrids_shell_cases_have_no_latlon_row(script):
    """--dt-auto refuses lat-lon (#2820); under set -e a lat-lon row aborts
    the launcher before the remaining grids run."""
    text = (_REPO_ROOT / "scripts" / "run" / script).read_text()
    assert "--dt-auto" in text
    block = re.search(r"^CASES=\((.*?)^\)", text, re.S | re.M)
    assert block is not None, f"{script}: CASES array not found"
    assert not re.search(r'"\s*latlon\s', block.group(1)), block.group(0)
