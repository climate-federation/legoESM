"""CAM-style top diffusion sponge for the MPAS dycore: a per-level multiplier
on the del2 viscosity, geometric from `factor` at the model top to 1 below the
top n layers; off state (0 / 1.0) is exactly ones so production is byte-identical."""
from __future__ import annotations

import os
import sys

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import MPASPrimitiveEquationConfig
from legoesm.core.sponge import del2_sponge_multiplier
from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                os.pardir, os.pardir, "scripts", "run"))
from run_amip import build_arg_parser, build_config_from_args  # noqa: E402


def test_profile_off_state_is_exact_ones_and_ramp_is_geometric():
    assert np.array_equal(np.asarray(del2_sponge_multiplier(30, 0, 1.0)), np.ones(30))
    assert np.array_equal(np.asarray(del2_sponge_multiplier(30, 3, 1.0)), np.ones(30))
    prof = np.asarray(del2_sponge_multiplier(30, 3, 8.0))
    np.testing.assert_allclose(prof[:4], [8.0, 4.0, 2.0, 1.0], rtol=1e-12)
    assert np.array_equal(prof[3:], np.ones(27))
    assert MPASPrimitiveEquationConfig().sponge_del2_top_layers == 0
    assert MPASPrimitiveEquationConfig().sponge_del2_top_factor == 1.0
    jit_prof = jax.jit(lambda f: del2_sponge_multiplier(30, 3, f))(8.0)
    np.testing.assert_allclose(np.asarray(jit_prof), prof, rtol=1e-14)
    g = jax.grad(lambda f: del2_sponge_multiplier(30, 3, f).sum())(8.0)
    assert np.isfinite(g) and g != 0.0


def test_config_defaults_gates_and_wiring():
    assert DycoreConfig().mpas_sponge_del2_top_layers == 0
    assert DycoreConfig().mpas_sponge_del2_top_factor == 1.0
    mpas = dict(discretization="mpas")
    grid = GridConfig(grid_type="mpas", vertical_coord="sigma", nlev=36, resolution=6)
    ExperimentConfig(dycore=DycoreConfig(mpas_sponge_del2_top_layers=3,
                                         mpas_sponge_del2_top_factor=8.0, **mpas),
                     grid=grid).validate_strict()
    for bad in (dict(mpas_sponge_del2_top_layers=-1), dict(mpas_sponge_del2_top_layers=36),
                dict(mpas_sponge_del2_top_factor=0.5),
                dict(mpas_sponge_del2_top_factor=float("inf")),
                dict(mpas_sponge_del2_top_layers=2, model_type="nonhydrostatic"),
                dict(mpas_sponge_del2_top_layers=2, a_h_scale=0.0)):
        with pytest.raises(ValueError, match="mpas_sponge_del2"):
            ExperimentConfig(dycore=DycoreConfig(**mpas, **bad), grid=grid).validate_strict()
    ExperimentConfig(dycore=DycoreConfig(mpas_sponge_del2_top_layers=0,
                                         a_h_scale=0.0, **mpas),
                     grid=grid).validate_strict()
    with pytest.raises(ValueError, match="mpas_sponge_del2"):
        ExperimentConfig(dycore=DycoreConfig(discretization="cdgrid",
                                             mpas_sponge_del2_top_layers=2)).validate_strict()
    args = build_arg_parser().parse_args(["--mpas-sponge-del2-top-layers", "3",
                                          "--mpas-sponge-del2-top-factor", "8"])
    cfg = build_config_from_args(args)
    assert cfg.dycore.mpas_sponge_del2_top_layers == 3
    assert cfg.dycore.mpas_sponge_del2_top_factor == 8.0


@pytest.mark.parametrize("nu_del4", [0.0, 1.0e17])
def test_tendency_applies_the_profile_only_to_the_top_layers(nu_del4):
    """The enabled sponge changes the del2 momentum tendency by exactly the
    per-level factor in the top layers and nowhere else, independently of the
    del4 term."""
    import importlib.util
    import pathlib
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import mpas_pe_tendencies
    from legoesm.grids.vertical import create_sigma_coordinate
    helpers_path = pathlib.Path(__file__).with_name("test_mpas_atmosphere.py")
    spec = importlib.util.spec_from_file_location("_mpas_atm_helpers", helpers_path)
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    nlev = 8
    mesh = helpers._make_mesh(level=2)
    sig = create_sigma_coordinate(nlev, dtype=jnp.float64)
    state = helpers._add_perturbation_hydro(helpers._make_hydrostatic_state(mesh, nlev), mesh, nlev)
    on = MPASPrimitiveEquationConfig(nu_del2=1.0e5, nu_del4=nu_del4,
                                     sponge_del2_top_layers=2,
                                     sponge_del2_top_factor=4.0)
    off = MPASPrimitiveEquationConfig(nu_del2=1.0e5, nu_del4=nu_del4)

    def du(cfg):
        return np.asarray(mpas_pe_tendencies(state, mesh, sig, cfg, vertical_form="legacy").du_dt.data)

    du_on, du_off = du(on), du(off)
    increment = du_on - du_off
    if nu_del4 == 0.0:
        zero = du(off._replace(nu_del2=0.0))
        visc_on, visc_off = du_on - zero, du_off - zero        # isolate the del2 term
        assert np.abs(visc_off).max() > 0.0                      # non-vacuous
        np.testing.assert_allclose(visc_on[:, 0], 4.0 * visc_off[:, 0], rtol=1e-9, atol=1e-14)
        np.testing.assert_allclose(visc_on[:, 1], 2.0 * visc_off[:, 1], rtol=1e-9, atol=1e-14)
        assert np.array_equal(visc_on[:, 2:], visc_off[:, 2:])
    else:
        du_off_del2_only = du(MPASPrimitiveEquationConfig(nu_del2=1.0e5, nu_del4=0.0))
        du_on_del2_only = du(MPASPrimitiveEquationConfig(nu_del2=1.0e5, nu_del4=0.0,
                                                         sponge_del2_top_layers=2,
                                                         sponge_del2_top_factor=4.0))
        np.testing.assert_allclose(increment, du_on_del2_only - du_off_del2_only,
                                   rtol=1e-9, atol=1e-14)
        assert not np.array_equal(du_off, du_off_del2_only)      # del4 term is active
    assert np.abs(increment).max() > 0.0


# --- the sponge's own base del2 coefficient (sponge_del2_base) -------------

def _tendency_fn(vertical_form="legacy"):
    import importlib.util
    import pathlib
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import mpas_pe_tendencies
    from legoesm.grids.vertical import create_sigma_coordinate
    helpers_path = pathlib.Path(__file__).with_name("test_mpas_atmosphere.py")
    spec = importlib.util.spec_from_file_location("_mpas_atm_helpers", helpers_path)
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    nlev = 8
    mesh = helpers._make_mesh(level=2)
    if vertical_form == "as83":
        from legoesm.grids.vertical import standard_hybrid_levels
        sig = standard_hybrid_levels(nlev)
    else:
        sig = create_sigma_coordinate(nlev, dtype=jnp.float64)
    state = helpers._add_perturbation_hydro(helpers._make_hydrostatic_state(mesh, nlev), mesh, nlev)

    def du(cfg):
        return np.asarray(mpas_pe_tendencies(state, mesh, sig, cfg, vertical_form=vertical_form).du_dt.data)
    return du


_A = 2.01e5          # m2/s, the order of the production a_h_scale=0.375 coefficient
_SPONGE = dict(sponge_del2_top_layers=2, sponge_del2_top_factor=8.0)


@pytest.mark.parametrize("vertical_form", ["legacy", "as83"])
@pytest.mark.parametrize("nu_del4", [0.0, 1.0e17])
def test_own_base_off_by_default_and_equal_base_is_bit_identical(nu_del4, vertical_form):
    """Default 0.0 = today's sponge; a base equal to nu_del2 reproduces
    today's momentum tendency bit-for-bit on every level."""
    assert MPASPrimitiveEquationConfig().sponge_del2_base == 0.0
    du = _tendency_fn(vertical_form)
    today = MPASPrimitiveEquationConfig(nu_del2=_A, nu_del4=nu_del4, **_SPONGE)
    # Pre-PR expression: nu_del2 * 8**(1-k/2) on the first two levels.
    # Evaluate each scalar coefficient without a sponge, independently of
    # the new per-level replacement branch; del4 remains unchanged.
    historical = np.empty_like(du(today))
    for k in range(historical.shape[-1]):
        multiplier = 8.0 ** (1.0 - k / 2.0) if k < 2 else 1.0
        scalar = today._replace(sponge_del2_top_layers=0,
                                nu_del2=_A * multiplier)
        historical[:, k] = du(scalar)[:, k]
    np.testing.assert_array_equal(du(today), historical)
    assert np.array_equal(du(today), du(today._replace(sponge_del2_base=_A)))
    # the field is live: another base changes the top layers only
    other = du(today._replace(sponge_del2_base=2.0 * _A))
    assert not np.array_equal(other[:, :2], du(today)[:, :2])
    assert np.array_equal(other[:, 2:], du(today)[:, 2:])


@pytest.mark.parametrize("nu_del4", [0.0, 1.0e17])
def test_own_base_with_background_off_is_the_baseline_sponge_on_top_only(nu_del4):
    """nu_del2 = 0 + own base A: the top two layers carry exactly the del2
    term today's sponge (nu_del2 = A) applies there; below, no del2 at all."""
    du = _tendency_fn()
    zero = MPASPrimitiveEquationConfig(nu_del2=0.0, nu_del4=nu_del4)
    today = MPASPrimitiveEquationConfig(nu_del2=_A, nu_del4=nu_del4, **_SPONGE)
    new = zero._replace(sponge_del2_base=_A, **_SPONGE)
    du_zero, du_today, du_new = du(zero), du(today), du(new)
    visc_today, visc_new = du_today - du_zero, du_new - du_zero
    assert np.abs(visc_today[:, :2]).max() > 0.0                 # non-vacuous
    # del4 on: the del2 branch reuses the inner Laplacian (round-off only)
    tol = dict(rtol=1e-9, atol=1e-14 * np.abs(du_zero).max())
    np.testing.assert_allclose(visc_new[:, :2], visc_today[:, :2], **tol)
    np.testing.assert_allclose(du_new[:, 2:], du_zero[:, 2:], **tol)
    if nu_del4 == 0.0:
        assert np.array_equal(du_new[:, 2:], du_zero[:, 2:])
    assert np.abs(visc_today[:, 2:]).max() > 0.0                 # today has del2 below


def test_own_base_coefficient_matches_a_h_formula_bitwise():
    from types import SimpleNamespace
    from legoesm.driver.component_factory import compute_diffusion, mpas_sponge_del2_base
    grid = SimpleNamespace(dcEdge=np.array([2.3e5, 2.21e5, 2.4e5]))
    dc = DycoreConfig(discretization="mpas", dt=225.0, a_h_scale=0.375,
                      mpas_sponge_del2_base_scale=0.375)
    assert mpas_sponge_del2_base(grid, dc) == compute_diffusion(grid, dc).A_h
    assert mpas_sponge_del2_base(grid, dc._replace(mpas_sponge_del2_base_scale=0.0)) == 0.0
    assert mpas_sponge_del2_base(grid, dc._replace(dt=dc.dt / 2)) == 2 * compute_diffusion(grid, dc).A_h


def test_own_base_validation_and_cli():
    assert DycoreConfig().mpas_sponge_del2_base_scale == 0.0
    grid = GridConfig(grid_type="mpas", vertical_coord="sigma", nlev=36, resolution=6)
    mpas = dict(discretization="mpas", mpas_sponge_del2_top_layers=2,
                mpas_sponge_del2_top_factor=8.0)
    ExperimentConfig(dycore=DycoreConfig(a_h_scale=0.0, mpas_sponge_del2_base_scale=0.375,
                                         **mpas), grid=grid).validate_strict()
    for bad in (dict(a_h_scale=0.0),
                dict(mpas_sponge_del2_base_scale=-1.0),
                dict(mpas_sponge_del2_base_scale=float("nan")),
                dict(mpas_sponge_del2_base_scale=float("inf")),
                dict(mpas_sponge_del2_base_scale=True),
                dict(mpas_sponge_del2_base_scale=0.375, energy_fixer=False),
                dict(mpas_sponge_del2_base_scale=0.375, mpas_sponge_del2_top_layers=0)):
        with pytest.raises(ValueError, match="mpas_sponge_del2"):
            ExperimentConfig(dycore=DycoreConfig(**{**mpas, **bad}), grid=grid).validate_strict()
    parser = build_arg_parser()
    assert build_config_from_args(parser.parse_args([])).dycore.mpas_sponge_del2_base_scale == 0.0
    cfg = build_config_from_args(parser.parse_args(["--mpas-sponge-del2-base-scale", "0.375"]))
    assert cfg.dycore.mpas_sponge_del2_base_scale == 0.375


def test_factory_resolves_logs_and_checks_the_effective_top_coefficient(caplog):
    """Driver wiring must publish physical units and warn on oversized bases."""
    import logging
    from legoesm.driver.component_factory import create_atmosphere_dycore, compute_diffusion
    from legoesm.grids.factory import create_grid
    from legoesm.grids.vertical import create_sigma_coordinate
    mesh = create_grid("mpas", 1, lloyd_iterations=2)
    sigma = create_sigma_coordinate(8, dtype=jnp.float64)
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="mpas", resolution=1, nlev=8),
        dycore=DycoreConfig(discretization="mpas", dt=225.0, a_h_scale=0.0,
                            mpas_sponge_del2_top_layers=2,
                            mpas_sponge_del2_top_factor=8.0,
                            mpas_sponge_del2_base_scale=0.375))
    with caplog.at_level(logging.INFO):
        model = create_atmosphere_dycore(cfg, mesh, sigma)
    expected = compute_diffusion(mesh, cfg.dycore._replace(a_h_scale=0.375)).A_h
    assert model.config.sponge_del2_base == expected > 0.0
    assert model.config.nu_del2 == 0.0
    assert model.config.energy_fixer is True
    assert "resolved base=" in caplog.text and "m2/s" in caplog.text
    assert "inverse timestep dependence" in caplog.text
    assert "max stable" not in caplog.text
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        huge = cfg._replace(dycore=cfg.dycore._replace(mpas_sponge_del2_base_scale=100.0))
        create_atmosphere_dycore(huge, mesh, sigma)
    assert "MPAS top del2" in caplog.text and "max stable" in caplog.text
    with pytest.raises(ValueError, match="energy_fixer"):
        create_atmosphere_dycore(cfg._replace(
            dycore=cfg.dycore._replace(energy_fixer=False)), mesh, sigma)
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import MPASPrimitiveEquationModel
    with pytest.raises(ValueError, match="energy_fixer"):
        MPASPrimitiveEquationModel(mesh, sigma, model.config._replace(energy_fixer=False))


def test_production_deck_selects_equal_replacement_base():
    """The committed production selection preserves its previous tendency."""
    from pathlib import Path
    from tests.unit.test_run_amip_cli import _resolved_deck_fields
    deck = Path(__file__).resolve().parents[2] / "config/amip/amip_production_sponge_own_base.yaml"
    fields = _resolved_deck_fields(deck)
    assert fields["dycore.mpas_sponge_del2_base_scale"] == fields["dycore.a_h_scale"] == 0.375
    assert fields["dycore.energy_fixer"] is True
