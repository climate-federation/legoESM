"""The RRTMGP shortwave solver with one surface albedo each for visible and near-infrared,
beam and diffuse light (``solve_columns(sfc_albedo_bands=...)``), as CAM6 has them."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.physics.radiation import integration as rad_int
from legoesm.atmosphere.physics.radiation.config import RadiationConfig, RRTMGPConfig
from legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp import RRTMGP
from tests.atmosphere.test_radiation_column_chunk import _make_inputs

# visible beam, visible diffuse, near-infrared beam, near-infrared diffuse of leaves,
# snow on an ice sheet, water
BANDS = jnp.asarray([[0.04, 0.05, 0.23, 0.28], [0.98, 0.97, 0.64, 0.71], [0.03, 0.06, 0.03, 0.06]])


@pytest.fixture(scope="module")
def solver():
    return RRTMGP.from_legoesm_config(RRTMGPConfig())


def test_each_kind_of_light_meets_its_own_albedo(solver):
    """The solve is the sum of three solves of a part of the spectrum with one beam
    and one diffuse albedo each: visible, near infrared, and, at the mean of both,
    the band across 0.7 micron."""
    inp = _make_inputs(3, 12)
    got = solver.solve_columns(**inp, sfc_albedo_bands=BANDS)
    gas, w = solver.optics_lib.gas_optics_sw, np.asarray(solver.optics_lib.solar_fraction_by_gpt)
    lo, hi = np.asarray(gas.bnd_lims_wn)[np.asarray(gas.g_point_to_bnd)].T
    vis, nir = lo >= 16000.0, hi <= 12850.0
    up = down = visible = 0.0
    for part, v in ((vis, 1.0), (nir, 0.0), (~(vis | nir), 0.5)):
        assert w[part].sum() > 0.02 * w.sum()
        beam, diffuse = (v * BANDS[:, k] + (1.0 - v) * BANDS[:, k + 2] for k in (0, 1))
        one = solver.solve_columns(**inp, sfc_albedo=diffuse, sfc_albedo_direct=beam,
                                   solar_spectral_fraction=jnp.asarray(w * part))
        share = w[part].sum() / w.sum()
        up, down = up + share * one.sw_flux_up, down + share * one.sw_flux_down
        visible = visible + v * share * one.sw_flux_down[:, -1]
    np.testing.assert_allclose(got.sw_flux_up, up, rtol=1e-6)
    np.testing.assert_allclose(got.sw_flux_down, down, rtol=1e-6)
    np.testing.assert_allclose(got.sw_flux_down_sfc_bands[:, :2].sum(1), visible, rtol=1e-6)


def test_the_surface_reflects_the_four_and_equal_values_are_the_flat_solve(solver):
    inp = _make_inputs(3, 12)
    got = solver.solve_columns(**inp, sfc_albedo_bands=BANDS, clear_sky=True)
    parts = np.asarray(got.sw_flux_down_sfc_bands)
    assert (parts > 1.0).all()                                                  # [W/m2]
    np.testing.assert_allclose(parts.sum(1), got.sw_flux_down[:, -1], rtol=1e-6)
    np.testing.assert_allclose((parts * BANDS).sum(1), got.sw_flux_up[:, -1], rtol=1e-6)
    np.testing.assert_allclose(got.sw_flux_up_toa_clr, got.sw_flux_up[:, 0], rtol=1e-6)   # no clouds here
    a = BANDS[:, 0]
    flat, same = (solver.solve_columns(**inp, **kw)
                  for kw in (dict(sfc_albedo=a), dict(sfc_albedo_bands=jnp.stack([a] * 4, axis=-1))))
    assert flat.sw_flux_down_sfc_bands is None
    np.testing.assert_allclose(same.sw_flux_up, flat.sw_flux_up, rtol=1e-6)
    chunked = solver.solve_columns_chunked(column_chunk_size=1, **inp, sfc_albedo_bands=BANDS)
    np.testing.assert_allclose(chunked.sw_flux_down_sfc_bands, parts, rtol=1e-6)


def test_gradient_through_the_four(solver):
    inp = _make_inputs(1, 8)
    f = jax.jit(lambda a: solver.solve_columns(**inp, sfc_albedo_bands=a).sw_flux_up[0, 0])
    a, h = BANDS[:1], 1e-2
    slope = np.asarray(jax.grad(f)(a))[0]
    assert np.isfinite(slope).all() and (slope > 1.0).all()
    for k in range(4):
        e = h * jnp.eye(4)[k][None]
        np.testing.assert_allclose(slope[k], float(f(a + e) - f(a - e)) / (2 * h), rtol=2e-2)


def test_open_water_corrects_both_beams_and_other_schemes_refuse(solver, monkeypatch):
    """``open_ocean_frac``: the beam over open water takes CESM's curve at the call's
    own sun, in both bands; diffuse light and the other tiles keep theirs."""
    seen = {}

    class _Solver:
        def solve_columns(self, **kw):
            seen.update(kw)
            raise StopIteration

    inp, n = _make_inputs(3, 12), 3
    frac, mu = jnp.asarray([0.0, 0.25, 1.0]), jnp.asarray([0.3, 0.6, 0.9])
    call = lambda scheme, **kw: rad_int._call_radiation_backend(  # noqa: E731
        RadiationConfig(scheme=scheme), T=inp["T"], p_full=inp["p_full"], p_half=inp["p_half"],
        sfc_temperature=inp["sfc_temperature"], lat=jnp.zeros(n), q_v=inp["q_v"], insolation=jnp.full(n, 300.0),
        cos_sza=mu, sfc_albedo_override=jnp.full(n, 0.06), sfc_albedo_bands=BANDS, rrtmgp_solver=_Solver(), **kw)
    with pytest.raises(StopIteration):
        call("rrtmgp", open_ocean_frac=frac)
    water = frac * (rad_int.cesm_ocean_albedo_direct(mu) - rad_int.OCEAN_ALBEDO_DIFFUSE_CESM)
    np.testing.assert_allclose(seen["sfc_albedo_bands"], BANDS + jnp.stack([water, 0 * water] * 2, axis=-1), rtol=1e-12)
    with pytest.raises(ValueError, match="surface albedo by band"):
        call("gray")
