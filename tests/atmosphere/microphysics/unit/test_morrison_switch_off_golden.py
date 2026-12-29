"""prognostic_droplet_number OFF leaves Morrison bit-identical (user decision 4a, 2026-10-19).

Golden ``oracle_fixtures/morrison_switch_off_golden.npz`` = every output leaf of
``morrison_microphysics`` for four switch-off configurations on the MG2 oracle
columns, a cold copy and a frozen copy (homogeneous freezing active), written by
``scripts/validate/oracle/morrison_mg2_warm_rain/make_switch_off_golden.py`` at the
commit recorded in its meta.  Regenerated 2026-10-21 on the
rebase onto main (bit-identical to main) and 2026-10-22 for the smooth Bigg -4 C
step (user decision 3a: cold column set only, max relative change 1.8e-3), and
2026-11-01 at 3db9432886 for the smooth specified-number early droplet size reset
(#2216, user decision RULE 3; the two kk2000_cam6 configs only, every changed leaf
<= 3.2e-14 of its array maximum).  It runs at ``sed_cfl_substeps_width`` 0, MG2's
whole-number fall sub-step counts, with which it was recorded.

Recorded again for PR #2619 (the two kk2000_cam6 configs only, 12 arrays each,
largest change 188 times the stored array's maximum; the other arrays are the
stored ones).  Compared to 1e-10 of each array's maximum: another CPU moves the
unchanged code by up to 4.4e-12 of it.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[4]
GOLDEN = ROOT / "tests/atmosphere/microphysics/oracle_fixtures/morrison_switch_off_golden.npz"
GEN = ROOT / "scripts/validate/oracle/morrison_mg2_warm_rain/make_switch_off_golden.py"


def _gen():
    spec = importlib.util.spec_from_file_location("make_switch_off_golden", GEN)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("config", sorted(_gen().CONFIGS))
def test_switch_off_matches_golden(config):
    gen = _gen()
    gold = dict(np.load(GOLDEN))
    meta = json.loads(str(gold.pop("meta")))
    env = gen.environment()
    hint = (f"golden recorded at legoESM {meta['legoesm_sha']} with jax {meta['jax']} / jaxlib "
            f"{meta['jaxlib']} on {meta['cpu']}; here jax {env['jax']} / jaxlib {env['jaxlib']} on "
            f"{env['cpu']}.")
    sets, dt = gen.column_sets()
    n = 0
    for sname, g in sets.items():
        got = gen.leaves(gen.run(gen.CONFIGS[config], g, dt))
        want = {k[len(f"{sname}/{config}/"):]: v for k, v in gold.items()
                if k.startswith(f"{sname}/{config}/")}
        assert set(got) == set(want), (sname, set(got) ^ set(want))
        for k, v in want.items():
            assert got[k].shape == v.shape and np.allclose(
                got[k], v, rtol=0.0, atol=1e-10 * np.abs(v).max()
            ), f"{sname}/{config}/{k} differs. {hint}"
            n += 1
    assert n > 20
    # the frozen set must exercise homogeneous freezing, the process whose ice
    # number reads the droplet number (otherwise its bit identity is vacuous)
    assert np.abs(gold[f"frozen/{config}/['qc_budget']['homogeneous_freezing']"]).max() > 1e-12


def test_switch_defaults_off():
    from legoesm.atmosphere.physics.microphysics.config import MorrisonConfig
    assert MorrisonConfig._field_defaults["prognostic_droplet_number"] is False
    assert MorrisonConfig._field_defaults["specified_nc_droplet_sedimentation"] is False
    # appended (positional ABI), then the two RULE 5 widths of 2026-10-22, the
    # readjust, early-reset and sedimentation-reset widths of 2026-11-01 (#2216),
    # then the specified-number droplet sedimentation switch, the qsfm and cirrus
    # fields, then the opt-in Boutle (2014) relvar fields
    assert MorrisonConfig._fields[-23:-9] == (
        "prognostic_droplet_number", "mg2_presence_ramp_top", "mg2_frozen_rain_ice_ramp_frac",
        "mg2_drop_readjust_log_width", "mg2_drop_early_reset_log_width",
        "mg2_drop_sed_reset_log_width", "specified_nc_droplet_sedimentation",
        "qsfm_freeze_ramp_K", "cirrus_nucleation", "cirrus_T_width_K", "cirrus_rel_width",
        "relvar_scheme", "boutle_fsd_factor", "boutle_overcast_ramp_width")
    assert MorrisonConfig._field_defaults["relvar_scheme"] == "cam6_clubb"
    # then MG2 snow-collects-ice (CAM6 prai/nprai), enabled by B25
    assert MorrisonConfig._fields[-9] == "mg2_snow_accretes_ice"
    assert MorrisonConfig._field_defaults["mg2_snow_accretes_ice"] is True
    # then the CAM6 collection / freezing options, all at main's behaviour, and
    # the width of the fall sub-step counts
    assert MorrisonConfig._fields[-8:-2] == (
        "mg2_snow_accretes_rain", "cirrus_mixed_phase_standin", "cirrus_number_cap",
        "hetfrz_T_width_K", "hetfrz_rel_width", "sed_cfl_substeps_width")
    assert MorrisonConfig._field_defaults["mg2_snow_accretes_rain"] is False
    assert MorrisonConfig._field_defaults["cirrus_mixed_phase_standin"] == "cooper"
    assert MorrisonConfig._field_defaults["cirrus_number_cap"] == "none"
    # then the factor on snow growing from cloud water by vapour (CAM's own 1)
    assert MorrisonConfig._fields[-2] == "mg2_berg_eff_factor"
    assert MorrisonConfig._field_defaults["mg2_berg_eff_factor"] == 1.0
    # then MG2's own density and number of new crystals, off
    assert MorrisonConfig._fields[-1] == "mg2_cam_inputs"
    assert MorrisonConfig._field_defaults["mg2_cam_inputs"] is False
