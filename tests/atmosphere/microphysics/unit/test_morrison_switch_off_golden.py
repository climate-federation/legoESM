"""prognostic_droplet_number OFF leaves Morrison unchanged (user decision 4a, 2026-10-19).

Golden ``oracle_fixtures/morrison_switch_off_golden.npz`` = every output leaf of
``morrison_microphysics`` for four switch-off configurations on the MG2 oracle
columns, a cold copy and a frozen copy (homogeneous freezing active), written by
``scripts/validate/oracle/morrison_mg2_warm_rain/make_switch_off_golden.py`` on the
CPU and jaxlib named in its meta.  It runs at ``sed_cfl_substeps_width`` 0, MG2's
whole-number fall sub-step counts.

Compared bit for bit where the CPU and jaxlib equal the ones in the meta.
Elsewhere another CPU or XLA build may round differently, so each array is compared
to 1e-10 of its maximum.  Decision 4a is about the switch (turning it off leaves
Morrison bit-identical), not about every later change of the scheme: such a change
is recorded here again, with its cause.

Recorded again since the first recording:

* PR #2619, commit bd61a493dc: cloud ice is sedimented after the process rates, so
  ice formed in a step falls in that step, as CAM6 MG2 does (micro_mg2_0.F90
  2206-2209).  The two kk2000_cam6 configs, 12 arrays each, up to 188 times the
  old array maximum.
* Issue #3416: without a snow number, droplets now freeze after sedimentation, as
  CAM6 does (:2650-2672), so accretion and riming act on them first and none
  freezes and falls in one step.  kk2000_cam6 configs, frozen set (precipitation
  of one column 1.51e-3 -> 1.78e-3 kg m-2 s-1; droplet and ice numbers now follow
  MG2's count); in the cold set only the freezing term of the qc budget, whose
  smooth tail below 1e-200 became zero.
* PR #2454 (q_sat cap without cancellation): round-off, up to 1.1e-11 of the maximum.
* PR #2705: round-off, up to 7.5e-16, kk2000_cam6 configs.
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
def test_switch_off_is_bit_identical(config):
    gen = _gen()
    gold = dict(np.load(GOLDEN))
    meta = json.loads(str(gold.pop("meta")))
    env = gen.environment()
    same_build = all(env[k] == meta[k] for k in ("cpu", "jaxlib"))
    hint = (f"golden recorded at legoESM {meta['legoesm_sha']} with jaxlib {meta['jaxlib']} on "
            f"{meta['cpu']}; here jaxlib {env['jaxlib']} on {env['cpu']} "
            f"({'bit for bit' if same_build else 'to 1e-10 of each array maximum'}).")
    sets, dt = gen.column_sets()
    n = 0
    for sname, g in sets.items():
        got = gen.leaves(gen.run(gen.CONFIGS[config], g, dt))
        want = {k[len(f"{sname}/{config}/"):]: v for k, v in gold.items()
                if k.startswith(f"{sname}/{config}/")}
        assert set(got) == set(want), (sname, set(got) ^ set(want))
        for k, v in want.items():
            assert got[k].shape == v.shape, f"{sname}/{config}/{k} shape. {hint}"
            same = (np.array_equal(got[k], v) if same_build
                    else np.allclose(got[k], v, rtol=0.0, atol=1e-10 * np.abs(v).max()))
            assert same, f"{sname}/{config}/{k} differs. {hint}"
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
