"""MPAS column lane: open-ocean emissivity in radiation (issue #2826).

``mpas_radiation_ocean_emissivity`` gives the radiation's open-ocean part the
config's ocean emissivity ``sfc_emissivity`` (CAM6/CESM: 1), weighted per
column by the open-ocean fraction ``(1 - f_land) * (1 - sic)``; sea ice and
land keep the radiation's own ``rrtmgp.sfc_emissivity`` (0.98).  Off = no
per-column emissivity reaches radiation (today's behaviour).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm.forcing.surface_utils import blend_surface_property
from tests.unit import test_mpas_multilayer_land_port as lp


def _patch_mixed_land(monkeypatch):
    """Land fraction 0 south of 20S, 1 north of 40N, 0.5 between: pure ocean,
    pure land and mixed columns on one mesh."""
    lp._patch_land_loaders(monkeypatch)
    import legoesm.grids.topography as topo

    def frac(grid, path, *a, **k):
        lat = jnp.rad2deg(jnp.asarray(grid.grid_lat))
        return jnp.where(lat < -20.0, 0.0, jnp.where(lat > 40.0, 1.0, 0.5))

    monkeypatch.setattr(topo, "load_land_fraction", frac)


def _record_radiation_boundary(monkeypatch):
    """Every radiation call records (forcing T_sfc, open_ocean_frac, the T and
    emissivity handed to the backend; None emissivity = the config scalar)."""
    import legoesm.atmosphere.physics.radiation.integration as _rint
    real_bc = _rint.resolve_prescribed_radiative_bc
    calls = []

    def _bc(forcing, cfg, ncol, T_col, alb, emis):
        T_out, alb_out, emis_out = real_bc(forcing, cfg, ncol, T_col, alb,
                                           emis)
        e_cfg = float(cfg.rrtmgp.sfc_emissivity)
        if emis_out is None:
            jax.debug.callback(
                lambda *xs: calls.append(
                    [np.asarray(x) for x in xs] + [None, e_cfg]),
                jnp.asarray(forcing["T_sfc"]).reshape(-1),
                jnp.asarray(forcing["open_ocean_frac"]).reshape(-1), T_out)
        else:
            jax.debug.callback(
                lambda *xs: calls.append([np.asarray(x) for x in xs] + [e_cfg]),
                jnp.asarray(forcing["T_sfc"]).reshape(-1),
                jnp.asarray(forcing["open_ocean_frac"]).reshape(-1), T_out,
                jnp.broadcast_to(jnp.asarray(emis_out), (ncol,)))
        return T_out, alb_out, emis_out

    monkeypatch.setattr(_rint, "resolve_prescribed_radiative_bc", _bc)
    return calls


def _run(tmp_path, monkeypatch, **extra):
    _patch_mixed_land(monkeypatch)
    calls = _record_radiation_boundary(monkeypatch)
    d = lp._build_driver(str(tmp_path), lp.TWO_STEPS_DAYS, radiation="rrtmgp",
                         turbulence="louis", use_multilayer=False,
                         dynamic_albedo=True, **extra)
    assert d.run() == "COMPLETED"
    assert calls, "radiation never ran"
    return d, calls


def test_default_off_hands_radiation_no_per_column_emissivity(
        tmp_path, monkeypatch):
    _, calls = _run(tmp_path, monkeypatch, sfc_emissivity=1.0)
    for T_in, ocn, T_out, emis, e_cfg in calls:
        assert emis is None              # every column at the config scalar
        np.testing.assert_array_equal(T_out, T_in)


def test_switch_on_open_ocean_at_one_ice_and_land_at_radiation_value(
        tmp_path, monkeypatch):
    d, calls = _run(tmp_path, monkeypatch, sfc_emissivity=1.0,
                    mpas_radiation_ocean_emissivity=True)
    checked = set()
    for T_in, ocn, T_out, emis, e_cfg in calls:
        assert e_cfg == pytest.approx(0.98)
        # only the emissivity changes: radiation emits from the same T_sfc
        np.testing.assert_array_equal(T_out, T_in)
        # the 8 Dec replay's formula (variant D_ocn1), bit for bit
        np.testing.assert_array_equal(emis, e_cfg * (1.0 - ocn) + 1.0 * ocn)
        pure = ocn == 1.0
        none = ocn == 0.0
        mixed = ~pure & ~none
        np.testing.assert_array_equal(emis[pure], 1.0)
        np.testing.assert_array_equal(emis[none], e_cfg)
        assert np.all((emis[mixed] > e_cfg) & (emis[mixed] < 1.0))
        checked |= {k for k, m in (("pure", pure), ("none", none),
                                   ("mixed", mixed)) if m.any()}
    assert checked == {"pure", "none", "mixed"}, checked
    # mixed ocean/ice cells (land-free) are weighted by the ice fraction
    f = np.asarray(d._f_land).reshape(-1)
    sea_ice = (f == 0.0) & (calls[0][1] < 1.0)
    if sea_ice.any():
        sic = 1.0 - calls[0][1][sea_ice]
        np.testing.assert_allclose(calls[0][3][sea_ice],
                                   sic * 0.98 + (1.0 - sic) * 1.0,
                                   rtol=0.0, atol=1e-15)


def test_switch_changes_the_run_and_off_ignores_sfc_emissivity(
        tmp_path, monkeypatch):
    a, _ = _run(tmp_path / "a", monkeypatch)
    b, _ = _run(tmp_path / "b", monkeypatch, sfc_emissivity=1.0)
    c, _ = _run(tmp_path / "c", monkeypatch, sfc_emissivity=1.0,
                mpas_radiation_ocean_emissivity=True)
    Ta, Tb, Tc = (np.asarray(x.state.T.data) for x in (a, b, c))
    np.testing.assert_array_equal(Ta, Tb)     # field unread without switch
    assert np.max(np.abs(Tc - Ta)) > 0.0


@pytest.mark.parametrize("over,match", [
    (dict(dynamic_albedo=False), "dynamic_albedo"),
    (dict(radiation="gray"), "rrtmg/rrtmgp"),
    (dict(sfc_emissivity=1.01), r"\(0, 1\]"),
])
def test_validate_strict_refuses_unusable_settings(over, match):
    from legoesm.driver.config import (
        DycoreConfig, ExperimentConfig, GridConfig,
    )
    kw = dict(grid=GridConfig(grid_type="mpas", resolution=3, nlev=8),
              dycore=DycoreConfig(discretization="mpas", dt=300.0),
              radiation="rrtmgp", dynamic_albedo=True, sfc_emissivity=1.0,
              mpas_radiation_ocean_emissivity=True)
    ExperimentConfig(**kw).validate_strict()      # the usable combinations
    ExperimentConfig(**{**kw, "radiation": "rrtmg"}).validate_strict()
    with pytest.raises(ValueError, match=match):
        ExperimentConfig(**{**kw, **over}).validate_strict()


def test_cli_round_trip():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]
                           / "scripts" / "run"))
    from run_amip import (
        _postprocess_args, build_arg_parser, build_config_from_args)
    p = build_arg_parser()
    off = build_config_from_args(_postprocess_args(
        p.parse_args(["--dataset", "analytical"]), p))
    assert off.mpas_radiation_ocean_emissivity is False
    on = build_config_from_args(_postprocess_args(p.parse_args([
        "--dataset", "analytical", "--mpas-radiation-ocean-emissivity",
        "--sfc-emissivity", "1.0"]), p))
    assert on.mpas_radiation_ocean_emissivity is True
    assert on.sfc_emissivity == 1.0


def test_gradient_through_the_blend_and_rrtmgp_is_finite():
    """d(outgoing and surface upward LW)/d(ocean emissivity) through the
    driver's blend and the production RRTMGP solve: finite and non-zero."""
    from legoesm import constants
    from legoesm.atmosphere.physics.radiation.config import RRTMGPConfig
    from legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp import RRTMGP
    solver = RRTMGP.from_legoesm_config(RRTMGPConfig(include_clouds=False))
    ncol, nlev = 3, 20
    p_half = jnp.tile(jnp.linspace(100.0, 1.0e5, nlev + 1), (ncol, 1))
    p_full = 0.5 * (p_half[:, 1:] + p_half[:, :-1])
    T = 200.0 + 90.0 * (p_full / 1.0e5) ** (constants.R_d / constants.c_pd)
    q = 0.01 * (p_full / 1.0e5) ** 3
    T_s = jnp.array([300.0, 290.0, 280.0])
    ocn = jnp.array([0.0, 0.5, 1.0])

    def lw(eps_ocn):
        emis = blend_surface_property(ocn, eps_ocn, 0.98)
        o = solver.solve_columns(T, p_full, p_half, T_s, q,
                                 jnp.full((ncol,), 0.5), sfc_emissivity=emis)
        return jnp.sum(o.lw_flux_up[:, 0]) + jnp.sum(o.lw_flux_up[:, -1])

    g = jax.grad(lw)(1.0)
    assert np.isfinite(float(g)) and abs(float(g)) > 0.0
    check_grads(lw, (1.0,), order=1, modes=("rev",), atol=1e-3, rtol=1e-3)
