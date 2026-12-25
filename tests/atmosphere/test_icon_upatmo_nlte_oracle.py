"""ICON 2026.10 non-LTE CO2/O3 infrared scheme (radiation/icon_upatmo_nlte.py): the hard form against compiled ICON.

Bitwise on every banked case, in a subprocess with ICON_EXACT_XLA_FLAGS and glibc's exp and log; and what the port does
where ICON has no defined result (RULES.md, votes B4, B5, B7)."""
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import numpy as np
import pytest
from legoesm.atmosphere.physics.radiation import icon_upatmo_nlte as nlte

from tests.atmosphere.conftest import ICON_EXACT_XLA_FLAGS

jax.config.update("jax_enable_x64", True)

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "upatmo_nlte_co2_o3_ir"
BANK = PV / "banked"


def _load_script():
    spec = importlib.util.spec_from_file_location("upatmo_nlte_compare_port", PV / "port" / "compare_port.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cp = _load_script()


def test_hard_form_is_icon_bit_for_bit_and_planted_faults_are_noticed():
    env = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu", XLA_FLAGS=ICON_EXACT_XLA_FLAGS)
    r = subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(BANK), "--mutants"],
                       env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "RESULT hard port: 20 cases, 74/74 arrays bitwise" in r.stdout
    assert f"RESULT mutants: {len(cp.MUTANTS)}/{len(cp.MUTANTS)} noticed; not noticed: none" in r.stdout


def test_shipped_tables_are_the_compiled_arrays():
    meta = json.loads(Path(nlte.ICON_NLTE_TABLE_FILE).with_suffix(".json").read_text())["arrays"]
    bank = cp.load(BANK, "tables")[1]
    with np.load(nlte.ICON_NLTE_TABLE_FILE) as z:
        assert set(z.files) == set(meta)
        for name in z.files:
            assert z[name].tobytes() == bank[name].tobytes()
            assert hashlib.sha256(z[name].tobytes()).hexdigest() == meta[name]["sha256"]


# --- where ICON has no defined result ---

def _dark_column(case="heat_deep", col=0):
    """One fixture column, {input: (1, nlev)}, and x = ln(1000 hPa / p) of its levels."""
    z = cp.load(BANK, case)[0]
    column = {k: z[k][col:col + 1] for k in cp.COLUMNS if k != "prmu0"}
    return column, np.log(100000.0 / column["p"][0])


def _heating(column):
    out = jax.jit(nlte.icon_nlte_heating)(*column.values(), np.array([-0.5]))
    return np.asarray(out.dtdt)[0], np.asarray(out.lw_factor)[0]


@pytest.mark.parametrize("low, high", [(9.25, 12.5), (12.5, 16.5)])
def test_column_without_a_level_in_one_range(low, high):
    """The same column with one more level inside the range, on the line between its neighbours, is defined in ICON; the
    other levels must be heated alike."""
    column, x = _dark_column()
    keep = (x < low) | (x > high)
    above = int(np.flatnonzero(keep & (x > high)).max())        # index 0 = model top
    gap = {k: v[:, keep] for k, v in column.items()}
    at = above + 1                                              # place of the extra level in the reduced column
    w = (0.5 * (low + high) - x[keep][at - 1]) / (x[keep][at] - x[keep][at - 1])

    def between(k, v):
        shift = 1.0 if k == "o" else 0.0                        # ICON interpolates ln(o + 1)
        return np.exp((1.0 - w) * np.log(v[0, at - 1] + shift) + w * np.log(v[0, at] + shift)) - shift

    full = {k: np.insert(v, at, between(k, v), axis=1) for k, v in gap.items()}
    got, factor = _heating(gap)
    want, want_factor = (np.delete(v, at) for v in _heating(full))
    assert np.all(np.isfinite(got)) and np.all(np.isfinite(want))
    np.testing.assert_allclose(got, want, rtol=0.0, atol=1e-12 * np.abs(want).max())
    np.testing.assert_array_equal(factor, want_factor)
    assert np.all(got[x[keep] > low] != 0.0)


def test_no_co2_gives_nan_in_the_far_infrared_range():
    column, x = _dark_column()
    column["co2"] = np.zeros_like(column["co2"])
    heating, factor = _heating(column)
    assert np.all(np.isnan(heating) == (x >= 9.25))
    assert np.all(heating[x < 9.25] == 0.0) and np.all(np.isfinite(factor))
    assert np.isnan(nlte.intp_lin(np.nan, np.arange(4.0), np.arange(4.0)))      # ICON reads yn(0) (:2261)


@pytest.mark.parametrize("field, value", [("co2", 0.0), ("cp", np.nan), ("cp", 0.0)])
def test_dark_column_that_ends_below_the_far_infrared_range_is_not_heated(field, value):
    """ICON leaves its initial 0 and 1 there and never looks at the heat capacity (:1795, :1868-1875, :1985-1988)."""
    column, x = _dark_column()
    column = {k: v[:, x < 9.25] for k, v in column.items()}
    column[field] = np.full_like(column[field], value)
    heating, factor = _heating(column)
    assert np.all(heating == 0.0) and np.all(factor == 1.0)
