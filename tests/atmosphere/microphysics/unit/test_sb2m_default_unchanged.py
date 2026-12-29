"""V110 default-path arrays captured once from pinned main, compared bitwise."""

import json
from pathlib import Path

import numpy as np
import pytest

from scripts.validate import icon_sb2m_default_goldens as cases

GOLDEN = Path(__file__).with_name("data") / "sb2m_default_goldens_main.npz"


@pytest.mark.parametrize("lane", cases.CASES)
def test_sb2m_default_unchanged(lane):
    actual, meta = cases.run_lane(lane)
    prefix = f"{lane}/"
    with np.load(GOLDEN, allow_pickle=False) as archive:
        saved = json.loads(archive[f"{prefix}meta"].item())
        assert saved.pop("git_sha") == cases.MAIN_SHA
        assert meta == saved
        expected = {
            name.removeprefix(prefix): archive[name]
            for name in archive.files if name.startswith(prefix) and name != f"{prefix}meta"
        }

    if lane == "scm":
        # The main pin predates the two inactive ICON carry placeholders.
        carries = ["state[1]"] + [f"tendencies[{i}][1]" for i in range(saved["steps"])]
        for carry in carries:
            tke = expected[f"{carry}.tke"]
            for field in ("icon_turb_state", "qc_sgs"):
                expected[f"{carry}.{field}"] = np.zeros((tke.shape[0], 1, 1), dtype=tke.dtype)

    if lane == "mpas_nh":
        # The core has changed since the pin (#3028, #3119): only the first call,
        # on the start state, is the scheme's alone.
        expected = {n: v for n, v in expected.items() if n.startswith("tendencies[0]")}
        actual = {n: v for n, v in actual.items() if n.startswith("tendencies[0]")}
        assert any(v.any() for v in expected.values())

    assert actual.keys() == expected.keys(), actual.keys() ^ expected.keys()
    for name, want in expected.items():
        got = actual[name]
        label = f"{lane}/{name}"
        assert got.shape == want.shape, label
        assert got.dtype == want.dtype, label
        assert not (np.isnan(got).any() or np.isnan(want).any()), label
        assert np.array_equal(got, want), label
        # Numeric equality also equates positive and negative zero.
        assert np.array_equal(got.ravel().view(np.uint8), want.ravel().view(np.uint8)), label
