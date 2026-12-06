"""CAM6 bulk-aerosol / by-radius optics port vs the cesm-jax translation of aer_rad_props.F90.

Fixture: scripts/validate/oracle/cam6_bulk_aerosol/make_fixture.py (cesm-jax RUN on random columns).
The CAM property files live outside the repo: set LEGOESM_CESM_INPUTDATA to the inputdata root.
"""
import json
import os
from pathlib import Path

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)  # fp64 comparison against the fp64 translation

import jax.numpy as jnp  # noqa: E402
from jax.test_util import check_grads  # noqa: E402

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics.radiation.rrtmgp.optics import cam6_bulk_aerosol_optics as bao  # noqa: E402

HERE = Path(__file__).parent / "oracle_fixtures"
FIX = HERE / "cam6_bulk_aerosol.npz"
GAPS = HERE / "cam6_bulk_aerosol_gaps.json"
INPUTDATA = Path(os.environ.get("LEGOESM_CESM_INPUTDATA", "/work/bb1596/b309178/diffESM/legoesm_ap/data/cesm_inputdata"))
PROPS = INPUTDATA / "atm" / "cam" / "physprops"
pytestmark = pytest.mark.skipif(not (FIX.exists() and PROPS.exists()), reason="CAM property files or fixture not on this machine")
OUT = ("tau", "tau_w", "tau_w_g", "tau_w_f", "lw_abs")


@pytest.fixture(scope="module")
def case():
    f = np.load(FIX)
    species = [bao.load_cam6_aerosol_species(PROPS / str(n)) for n in f["files"]]
    assert float(f["rga"]) == pytest.approx(1.0 / constants.g, rel=1e-15)  # CAM gravity == legoesm.constants.g
    mass = jnp.asarray(f["mmr"] * f["pdeldry"][None] / constants.g)
    radius = {13 + k: jnp.asarray(f["radius"][k]) for k in range(3)}
    return f, species, mass, radius


def _run(case, width):
    f, species, mass, radius = case
    return bao.cam6_aerosol_optics(species, mass, jnp.asarray(f["q"] / f["qs"]), radius,
                                   bao.Cam6BulkAerosolConfig(rh_cap_width=width))


def test_hard_limit_matches_cam(case):
    """rh_cap_width = 0 is CAM: every band, every case, to round-off."""
    f = case[0]
    for name, got in zip(OUT, _run(case, 0.0)):
        ref = f[name]
        assert np.abs(np.asarray(got) - ref).max() <= 1e-12 * np.abs(ref).max(), name


def test_species_kinds_cover_the_three_methods(case):
    kinds = [s.kind for s in case[1]]
    assert kinds.count("hygroscopic") == 6 and kinds.count("insoluble") == 7
    assert kinds[13:] == ["volcanic_radius1", "volcanic_radius2", "volcanic_radius3"]
    assert case[1][0].sw_ext.shape == (bao.NRH, 14) and case[1][0].lw_abs.shape == (bao.NRH, 16)


def test_default_width_gap_is_the_recorded_gap(case):
    """KNOWN DIFFERENCE: the smooth humidity cap changes only cells within width/2 of saturation.
    Per-column gap of each output stored with the test (1e-6 relative, 1e-12 absolute floor)."""
    f = case[0]
    w = bao.Cam6BulkAerosolConfig().rh_cap_width
    gaps = {n: (np.abs(np.asarray(g) - f[n]).reshape(f[n].shape[0], -1).max(1) / np.abs(f[n]).max()).tolist()
            for n, g in zip(OUT, _run(case, w))}
    if os.environ.get("LEGOESM_WRITE_GAPS") == "1":
        GAPS.write_text(json.dumps({"rh_cap_width": w, "gaps": gaps}, indent=1))
    rec = json.loads(GAPS.read_text())
    assert rec["rh_cap_width"] == w
    rh = f["q"] / f["qs"]
    near = (np.abs(rh - 1.0) < 0.5 * w).any(1)
    for n in OUT:
        np.testing.assert_allclose(gaps[n], rec["gaps"][n], rtol=1e-6, atol=1e-12)
        assert max(np.asarray(gaps[n])[~near], default=0.0) <= 1e-12, n   # untouched away from saturation
        assert max(gaps[n]) > 1e-9, n                                    # and the cap does bind in the fixture


def test_gradient_through_humidity_at_the_default(case):
    f, species, mass, _ = case
    hyg = [s for s in species if s.kind == "hygroscopic"][:1]

    def fn(rh):
        return bao.cam6_aerosol_optics(hyg, mass[:1, :1, :3], rh)[0].sum()

    for r0 in (0.5, 0.998, 1.0, 1.003):
        rh = jnp.full((1, 3), r0) + jnp.asarray([[0.0, 1.0e-4, -1.0e-4]])
        g = jax.grad(fn)(rh)
        assert np.isfinite(np.asarray(g)).all()
        if r0 < 1.0:
            assert (np.asarray(g) != 0.0).all()   # extinction grows with humidity below the cap
    # off the table nodes (multiples of 1/NRH), where the piecewise-linear lookup has kinks
    check_grads(fn, (jnp.asarray([[0.31037, 0.60071, 0.9975]]),), order=1, modes=["rev"], rtol=1e-4)


def test_solver_band_rotation():
    x = np.arange(14.0)
    np.testing.assert_array_equal(np.asarray(bao.rrtmg_sw_to_solver_bands(jnp.asarray(x))), np.r_[13.0, np.arange(13.0)])


def test_volcanic_species_needs_its_radius(case):
    f, species, mass, _ = case
    with pytest.raises(ValueError, match="geometric radius"):
        bao.cam6_aerosol_optics(species, mass, jnp.asarray(f["q"] / f["qs"]))


def test_unknown_kind_raises(case):
    bad = case[1][0]._replace(kind="mystery")
    with pytest.raises(ValueError, match="unknown optics kind"):
        bao.cam6_aerosol_optics([bad], case[2][:1], jnp.ones(case[2].shape[1:]))


def test_core_saturation_reproduces_cam_qsat(case):
    """The humidity fed to the lookup uses legoesm.thermo's CAM table with legoESM's constants (user ruling
    2026-12-02: core constants and functions).  KNOWN DIFFERENCE: 1.5e-5 relative against CAM's qsat on the
    fixture (constants), i.e. the same relative shift of q/qs."""
    import math

    from legoesm.thermo import saturation_specific_humidity_cam_table
    f = case[0]
    qs = saturation_specific_humidity_cam_table(jnp.asarray(f["T"]), jnp.asarray(f["p"]),
                                                clamp_sharpness=math.inf, cap_sharpness=math.inf)
    rel = np.abs(np.asarray(qs) / f["qs"] - 1.0)
    assert rel.max() < 2.0e-5 and rel.max() > 1.0e-6, rel.max()


def test_layer_optics_and_delta_scaling_keep_absorption_and_transport():
    tau = jnp.asarray([0.0, 0.3, 0.2, 0.5])
    w0, g0 = jnp.asarray([0.0, 0.0, 0.9, 0.99]), jnp.asarray([0.0, 0.0, 0.7, 0.8])
    tw, twg = tau * w0, tau * w0 * g0
    t, w, g = bao.aerosol_layer_optics(tau, tw, twg)
    np.testing.assert_allclose(t, tau); np.testing.assert_allclose(w, w0); np.testing.assert_allclose(g, g0)
    td, wd, gd = bao.aerosol_layer_optics(tau, tw, twg, twg * g0)
    assert np.isfinite(np.asarray([td, wd, gd])).all()
    np.testing.assert_allclose(td * (1 - wd), tau * (1 - w0), rtol=1e-13)            # absorption optical depth
    np.testing.assert_allclose(td * (1 - wd * gd), tau * (1 - w0 * g0), rtol=1e-13)  # transport optical depth
    np.testing.assert_allclose(gd[2:], g0[2:] / (1 + g0[2:]), rtol=1e-13)            # f = g^2
    assert float(td[3]) < float(tau[3])
