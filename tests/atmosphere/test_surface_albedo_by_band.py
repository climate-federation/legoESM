"""The RRTMGP shortwave solver with a visible and a near-infrared surface albedo
(``solve_columns(sfc_albedo_split=...)``), as CAM6's ``rrtmg_sw_rad.F90`` takes them."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.physics.radiation import integration as rad_int
from legoesm.atmosphere.physics.radiation.config import RadiationConfig, RRTMGPConfig
from legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp import RRTMGP
from tests.atmosphere.test_radiation_column_chunk import _make_inputs

# leaves, snow on an ice sheet, water: mean, half difference, albedo of the beam
MEAN = jnp.asarray([0.16, 0.82, 0.06])
SPLIT = jnp.asarray([-0.12, 0.15, 0.0])
BEAM = jnp.asarray([0.18, 0.80, 0.03])


@pytest.fixture(scope="module")
def solver():
    return RRTMGP.from_legoesm_config(RRTMGPConfig())


def test_each_band_meets_its_own_albedo(solver):
    """The solve is the sum of three solves of a part of the spectrum with one
    albedo each: visible, near infrared, and the band across 0.7 micron."""
    inp = _make_inputs(3, 12)
    got = solver.solve_columns(**inp, sfc_albedo=MEAN, sfc_albedo_direct=BEAM, sfc_albedo_split=SPLIT)
    gas, w = solver.optics_lib.gas_optics_sw, np.asarray(solver.optics_lib.solar_fraction_by_gpt)
    lo, hi = np.asarray(gas.bnd_lims_wn)[np.asarray(gas.g_point_to_bnd)].T
    vis, nir = lo >= 16000.0, hi <= 12850.0
    up = down = x = 0.0
    for part, sign in ((vis, 1.0), (nir, -1.0), (~(vis | nir), 0.0)):
        assert w[part].sum() > 0.02 * w.sum()
        one = solver.solve_columns(**inp, sfc_albedo=MEAN + sign * SPLIT, sfc_albedo_direct=BEAM + sign * SPLIT,
                                   solar_spectral_fraction=jnp.asarray(w * part))
        share = w[part].sum() / w.sum()
        up, down = up + share * one.sw_flux_up, down + share * one.sw_flux_down
        x = x + sign * share * one.sw_flux_down[:, -1]
    np.testing.assert_allclose(got.sw_flux_up, up, rtol=1e-6)
    np.testing.assert_allclose(got.sw_flux_down, down, rtol=1e-6)
    np.testing.assert_allclose(got.sw_flux_down_sfc_split, x, rtol=1e-5, atol=1e-4)
    flat = solver.solve_columns(**inp, sfc_albedo=MEAN, sfc_albedo_direct=BEAM)
    assert np.abs(np.asarray(got.sw_flux_up - flat.sw_flux_up))[:2, 0].min() > 1.0       # [W/m2] else vacuous


def test_the_surface_reflects_mean_and_split_and_no_split_is_the_flat_solve(solver):
    inp = _make_inputs(3, 12)
    got = solver.solve_columns(**inp, sfc_albedo=MEAN, sfc_albedo_split=SPLIT, clear_sky=True)
    np.testing.assert_allclose(got.sw_flux_up[:, -1], MEAN * got.sw_flux_down[:, -1]
                               + SPLIT * got.sw_flux_down_sfc_split, rtol=1e-6)
    np.testing.assert_allclose(got.sw_flux_up_toa_clr, got.sw_flux_up[:, 0], rtol=1e-6)   # no clouds here
    flat, zero = (solver.solve_columns(**inp, sfc_albedo=MEAN, **kw)
                  for kw in ({}, dict(sfc_albedo_split=0.0 * SPLIT)))
    assert flat.sw_flux_down_sfc_split is None
    np.testing.assert_array_equal(flat.sw_flux_up, zero.sw_flux_up)
    np.testing.assert_array_equal(flat.heating_rate, zero.heating_rate)
    chunked = solver.solve_columns_chunked(column_chunk_size=1, **inp, sfc_albedo=MEAN, sfc_albedo_split=SPLIT)
    np.testing.assert_allclose(chunked.sw_flux_down_sfc_split, got.sw_flux_down_sfc_split, rtol=1e-6)


def test_gradient_through_the_split(solver):
    inp = _make_inputs(1, 8)
    f = jax.jit(lambda d: solver.solve_columns(**inp, sfc_albedo=MEAN[:1], sfc_albedo_split=d).sw_flux_up[0, 0])
    d, h = SPLIT[:1], 1e-2
    slope = float(jax.grad(f)(d)[0])
    assert np.isfinite(slope) and abs(slope) > 1.0
    np.testing.assert_allclose(slope, float(f(d + h) - f(d - h)) / (2 * h), rtol=2e-2)


def test_other_schemes_refuse_the_split():
    with pytest.raises(ValueError, match="surface albedo by band"):
        rad_int._call_radiation_backend(
            RadiationConfig(scheme="gray"), T=None, p_full=None, p_half=None, sfc_temperature=None,
            lat=None, q_v=None, insolation=None, sfc_albedo_split=SPLIT)
