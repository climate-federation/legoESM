"""Snow seen by the radiation (CAM6 do_snow_optics): the snow path joins the
radiative ice, sizes merge by extinction, the switch reaches the solver through
the real backend, is selected by the AGU prescribed deck, and refuses where it
would be inert."""
from __future__ import annotations

import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm import constants
from legoesm.atmosphere.physics.clouds.cloud_fraction import (
    CloudProperties, add_snow_to_ice_optics)
from legoesm.atmosphere.physics.clouds.config import CloudConfig, build_cloud_config
from legoesm.atmosphere.physics.microphysics.morrison import snow_psd_slope

jax.config.update("jax_enable_x64", True)

_RHO_S, _LO, _HI, _RHO_CI = 250.0, 1.0 / 2000.0e-6, 1.0 / 10.0e-6, 500.0
_DP = jnp.full((2, 3), 5000.0)


def _props(iwp=2e-3, r_ice=3e-5):
    shp = (2, 3)
    return CloudProperties(cloud_fraction=jnp.full(shp, 0.5), lwp=jnp.full(shp, 1e-3),
                           iwp=jnp.full(shp, iwp), r_eff_liq=jnp.full(shp, 1e-5),
                           r_eff_ice=jnp.full(shp, r_ice))


def _add(props, q_s, N_s):
    return add_snow_to_ice_optics(props, q_s, N_s, _DP, rho_snow=_RHO_S, lams_min=_LO,
                                  lams_max=_HI, rho_cloud_ice=_RHO_CI)


def test_snow_slope_formula_and_clamp():
    q = jnp.array([1e-4, 1e-4, 0.0]); n = jnp.array([1e4, 1e12, 1e4])
    lam = np.asarray(snow_psd_slope(q, n, _RHO_S, _LO, _HI))
    assert lam[0] == pytest.approx((np.pi * _RHO_S * 1e4 / 1e-4) ** (1 / 3), rel=1e-12)
    assert lam[1] == pytest.approx(_HI) and lam[2] == pytest.approx(_HI)   # clamped


def test_no_snow_leaves_ice_unchanged():
    out = _add(_props(), jnp.zeros((2, 3)), jnp.zeros((2, 3)))
    assert np.asarray(out.iwp) == pytest.approx(2e-3, rel=1e-12)
    assert np.asarray(out.r_eff_ice) == pytest.approx(3e-5, rel=1e-8)


def test_snow_path_adds_and_sizes_merge_by_extinction():
    q_s, N_s = jnp.full((2, 3), 2e-4), jnp.full((2, 3), 3e4)
    out = _add(_props(), q_s, N_s)
    swp = 2e-4 * 5000.0 / constants.g
    assert np.asarray(out.iwp) == pytest.approx(2e-3 + swp, rel=1e-12)
    lam = (np.pi * _RHO_S * 3e4 / 2e-4) ** (1 / 3)
    r_snow = 1.5 / lam * _RHO_S / _RHO_CI                      # pipeline radius convention
    r_merged = (2e-3 + swp) / (2e-3 / 3e-5 + swp / r_snow)    # harmonic (extinction) mean
    assert np.asarray(out.r_eff_ice) == pytest.approx(r_merged, rel=1e-8)
    assert np.asarray(out.lwp) == pytest.approx(1e-3) and np.asarray(out.cloud_fraction) == pytest.approx(0.5)


def test_snow_only_cell_takes_the_snow_size():
    q_s, N_s = jnp.full((2, 3), 2e-4), jnp.full((2, 3), 3e4)
    out = _add(_props(iwp=0.0), q_s, N_s)
    lam = (np.pi * _RHO_S * 3e4 / 2e-4) ** (1 / 3)
    assert np.asarray(out.r_eff_ice) == pytest.approx(1.5 / lam * _RHO_S / _RHO_CI, rel=1e-6)


def test_gradient_through_snow_is_finite_and_nonzero():
    def f(q_s):
        out = _add(_props(), q_s, jnp.full((2, 3), 3e4))
        return jnp.sum(out.iwp / out.r_eff_ice)               # extinction proxy
    q0 = jnp.full((2, 3), 2e-4)
    g = jax.grad(f)(q0)
    assert np.all(np.isfinite(g)) and np.all(np.abs(g) > 0)
    check_grads(f, (q0,), order=2, modes=["rev"], eps=1e-9, rtol=1e-4)


def test_two_column_coverage_optics_is_refused():
    p = _props()._replace(iwp_lw=jnp.full((2, 3), 2e-3))
    with pytest.raises(ValueError, match="two_column"):
        _add(p, jnp.full((2, 3), 1e-4), jnp.full((2, 3), 1e4))


class _Stop(Exception):
    pass


def _solver_kwargs(cloud_config, **snow):
    from legoesm.atmosphere.physics.radiation import integration as rad_int
    from legoesm.atmosphere.physics.radiation.config import RadiationConfig
    seen = {}

    class _Solver:
        def solve_columns(self, **kw):
            seen.update(kw); raise _Stop()
    ncol, nlev = 3, 4
    p_full = jnp.array([[30000.0, 60000.0, 80000.0, 95000.0]] * ncol)
    p_half = jnp.array([[10000.0, 45000.0, 70000.0, 90000.0, 100000.0]] * ncol)
    cfg = RadiationConfig(scheme="rrtmgp", cloud_scheme=cloud_config.scheme, cloud_config=cloud_config)
    with pytest.raises(_Stop):
        rad_int._call_radiation_backend(
            cfg, T=jnp.full((ncol, nlev), 250.0), p_full=p_full, p_half=p_half,
            sfc_temperature=jnp.full(ncol, 250.0), lat=jnp.zeros(ncol),
            q_v=jnp.full((ncol, nlev), 1e-4), insolation=jnp.zeros(ncol),
            q_cloud=jnp.zeros((ncol, nlev)), q_ice=jnp.full((ncol, nlev), 1e-5),
            rrtmgp_solver=_Solver(), **snow)
    return seen


_SNOW = dict(q_snow=jnp.full((3, 4), 1e-4), n_snow=jnp.full((3, 4), 1e4),
             snow_psd_params=(_RHO_S, _LO, _HI))


def test_snow_reaches_the_solver_only_when_switched_on():
    """Fails if the backend hook is removed: the ice path must grow by the snow path."""
    on = CloudConfig(scheme="xu_randall", cloud_vertical_overlap_optics="none", cloud_snow_optics=True)
    k_on = _solver_kwargs(on, **_SNOW)
    k_off = _solver_kwargs(on._replace(cloud_snow_optics=False), **_SNOW)
    dp = np.array([35000.0, 25000.0, 20000.0, 10000.0])
    swp = 1e-4 * dp / constants.g
    diff = np.asarray(k_on["cloud_path_ice"]) - np.asarray(k_off["cloud_path_ice"])
    assert diff == pytest.approx(np.broadcast_to(swp, (3, 4)), rel=1e-9)
    assert not np.allclose(np.asarray(k_on["cloud_r_eff_ice"]), np.asarray(k_off["cloud_r_eff_ice"]))


def test_switched_on_without_snow_columns_refuses():
    on = CloudConfig(scheme="xu_randall", cloud_vertical_overlap_optics="none", cloud_snow_optics=True)
    from legoesm.atmosphere.physics.radiation import integration as rad_int  # noqa: F401
    with pytest.raises(ValueError, match="snow mass and number"):
        _solver_kwargs(on)


def test_cloud_config_builder_threads_the_switch():
    assert build_cloud_config("xu_randall").cloud_snow_optics is False
    assert build_cloud_config("xu_randall", cloud_snow_optics=True).cloud_snow_optics is True


def test_cli_flag_round_trips_and_inert_lanes_refuse():
    from scripts.run.run_amip import _postprocess_args, build_arg_parser, build_config_from_args
    from legoesm.driver.config import ExperimentConfig, GridConfig
    parser = build_arg_parser()
    off = build_config_from_args(_postprocess_args(parser.parse_args(["--dataset", "analytical"]), parser))
    on = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--cloud-snow-optics"]), parser))
    assert off.cloud_snow_optics is False and on.cloud_snow_optics is True
    bad = ExperimentConfig(grid=GridConfig(grid_type="cubed_sphere"), microphysics="morrison",
                           cloud_snow_optics=True)
    with pytest.raises(Exception, match="cloud_snow_optics"):
        bad.validate_strict()


def test_agu_prescribed_deck_selects_snow_optics():
    import importlib.util
    root = pathlib.Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "_ryaml", root / "packages/coupler/legoesm/driver/run_config_yaml.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    deck = mod.read_yaml_with_includes(str(root / "config/amip/agu2026_prescribed_land.yaml"))
    assert deck["cloud_snow_optics"] is True
