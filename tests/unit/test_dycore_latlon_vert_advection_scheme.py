"""DycoreConfig / run_amip switch for the lat-lon vertical temperature transport.

``latlon_vert_advection_scheme`` -> lat-lon C-grid PE ``vert_advection_scheme``.
Default "auto" = centred Simmons-Burridge on hybrid levels, upwind on sigma
(user decision 2026-11-26); "upwind" is the opt-out reproducing earlier runs.
"""
from __future__ import annotations

import pytest

from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy

_NLEV = 8
_F = "latlon_vert_advection_scheme"


@pytest.fixture(autouse=True)
def _fp64_policy():
    prev = get_policy()
    set_policy(PrecisionPolicy.fp64())
    try:
        yield
    finally:
        set_policy(prev)


def _cfg(grid_type="latlon", resolution=24, vertical_coord="hybrid", **dycore):
    from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig
    disc = "spectral" if grid_type == "gaussian" else "latlon_cgrid"
    return ExperimentConfig(
        grid=GridConfig(grid_type=grid_type, resolution=resolution, nlev=_NLEV,
                        vertical_coord=vertical_coord),
        dycore=DycoreConfig(model_type="hydrostatic", discretization=disc,
                            energy_fixer=False, dt=300.0, **dycore))


def _build(cfg):
    from legoesm.driver.component_factory import create_atmosphere_dycore
    from legoesm.grids.factory import create_grid
    from legoesm.grids.vertical import create_sigma_coordinate
    grid = create_grid(cfg.grid.grid_type, cfg.grid.resolution)
    return create_atmosphere_dycore(cfg, grid, create_sigma_coordinate(_NLEV))


def _errors(cfg):
    try:
        cfg.validate_strict()
    except ValueError as exc:
        return str(exc)
    return ""


def test_default_is_auto_not_upwind():
    """Fails if the production default reverts to the upwind T transport."""
    from legoesm.driver.config import DycoreConfig
    assert getattr(DycoreConfig(), _F) == "auto"


@pytest.mark.parametrize("scheme", ["upwind", "auto"])
def test_threaded_into_the_latlon_dycore(scheme):
    on, default = _build(_cfg(**{_F: scheme})), _build(_cfg())
    assert on.config.vert_advection_scheme == scheme
    assert default.config.vert_advection_scheme == "auto"
    # an explicit scheme keeps the legacy form it selects (vote 2026-11-29)
    assert on.config.vertical_form == ("as83" if scheme == "auto" else "legacy")
    assert on.config._replace(vert_advection_scheme="auto",
                              vertical_form="as83") == default.config


@pytest.mark.parametrize("kw, match", [
    (dict(grid_type="gaussian", resolution=21, **{_F: "upwind"}), "lat-lon C-grid dycore only"),
    (dict(vertical_coord="sigma", **{_F: "sb"}), "acts only"),
    (dict(vertical_form="as83", **{_F: "sb"}), "acts only"),
    (dict(**{_F: "van_leer"}), "must be one of"),
])
def test_validate_strict_refuses(kw, match):
    assert match in _errors(_cfg(**kw))


@pytest.mark.parametrize("kw", [
    dict(**{_F: "sb"}), dict(**{_F: "upwind"}), dict(vertical_coord="sigma", **{_F: "upwind"}),
    dict(vertical_form="sb81_theta", **{_F: "sb"}),
])
def test_validate_strict_accepts(kw):
    """The setting adds no validation error over the same config at "auto"."""
    base = {k: v for k, v in kw.items() if k != _F}
    assert _errors(_cfg(**kw)) == _errors(_cfg(**base))


def test_driver_built_model_explicit_schemes_keep_legacy():
    """Through the driver factory and the model's own entry points (the
    ``tendencies`` method and one ``step``, which share the tendency dispatch
    of every lat-lon lane) on a CAM L32 hybrid coordinate: an explicit "sb" /
    "upwind" keeps the legacy form it selected before the default moved to
    Arakawa-Suarez (vote 2026-11-29), and the two transports differ; the
    default ("auto") runs as83, which differs from both."""
    import jax.numpy as jnp
    import numpy as np
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonHydrostaticState)
    from legoesm.driver.component_factory import create_atmosphere_dycore
    from legoesm.grids.factory import create_grid
    from legoesm.grids.vertical import make_cam6_l32_levels
    grid, coord = create_grid("latlon", 24), make_cam6_l32_levels()
    nj, ni, nk = grid.n_lat, grid.n_lon, 32
    rng = np.random.default_rng(3)
    k = jnp.arange(float(nk))
    st = CGridLatLonHydrostaticState(
        u=10.0 + 0.5 * k + jnp.asarray(rng.normal(size=(nj, ni + 1, nk))),
        v=jnp.asarray(rng.normal(size=(nj + 1, ni, nk))).at[0].set(0.0).at[-1].set(0.0),
        T=200.0 + 2.5 * k + jnp.asarray(rng.normal(size=(nj, ni, nk))),
        p_s=1e5 + 300.0 * jnp.asarray(rng.normal(size=(nj, ni))),
        phis=jnp.zeros((nj, ni)))
    out = {}
    for s in ("auto", "sb", "upwind"):
        cfg = _cfg(**({} if s == "auto" else {_F: s}))
        cfg = cfg._replace(grid=cfg.grid._replace(nlev=nk))
        model = create_atmosphere_dycore(cfg, grid, coord)
        assert model.config.vert_advection_scheme == s
        assert model.config.vertical_form == ("as83" if s == "auto" else "legacy")
        dT = np.asarray(model.tendencies(st)[2])
        T1 = np.asarray(model.step(st, 60.0).T)
        assert np.all(np.isfinite(dT)) and np.all(np.isfinite(T1))
        out[s] = (dT, T1)
    for x, y in (("sb", "upwind"), ("auto", "sb"), ("auto", "upwind")):
        for a, b in zip(out[x], out[y]):
            assert not np.allclose(a, b, rtol=0.0, atol=1e-12), (x, y)


@pytest.mark.parametrize("lane", [
    {}, {"enable_latlon_spmd": True}, {"distributed": True}])
@pytest.mark.parametrize("coord", ["hybrid", "sigma"])
def test_auto_vertical_form_is_decomposition_independent(lane, coord):
    """``vertical_form="auto"`` resolves per solver, never per decomposition:
    the lat-lon C-grid dycore runs as83 serial, lat-band SPMD (1-D bands or a
    2-D lat x lon mesh) and MPI alike (codex 2026-11-29 HIGH: it used to pick legacy off serial)."""
    from legoesm.driver.component_factory import resolve_vertical_form
    cfg = _cfg(vertical_coord=coord)._replace(**lane)
    assert cfg.dycore.vertical_form == "auto"
    assert resolve_vertical_form(cfg) == "as83"
    for scheme in ("sb", "upwind"):       # explicit legacy-form knob: legacy
        c = cfg._replace(dycore=cfg.dycore._replace(**{_F: scheme}))
        assert resolve_vertical_form(c) == "legacy"
    explicit = cfg._replace(dycore=cfg.dycore._replace(vertical_form="sb81_theta"))
    assert resolve_vertical_form(explicit) == "sb81_theta"


def test_auto_vertical_form_off_latlon_is_legacy():
    from legoesm.driver.component_factory import resolve_vertical_form
    assert resolve_vertical_form(_cfg(grid_type="gaussian", resolution=21)) == "legacy"


def test_serial_driver_built_model_runs_as83_by_default():
    """The default driver config builds the lat-lon dycore on as83 (serial)."""
    assert _build(_cfg()).config.vertical_form == "as83"
    assert _build(_cfg(vertical_coord="sigma")).config.vertical_form == "as83"


@pytest.mark.parametrize("scheme", ["sb", "upwind"])
def test_validate_strict_refuses_scheme_under_explicit_as83(scheme):
    """An explicit legacy-form transport with an explicit as83 form is inert
    there and refused (sb was already; upwind now too)."""
    assert "inert" in _errors(_cfg(vertical_form="as83", **{_F: scheme}))


def test_cli_and_yaml_round_trip(tmp_path):
    from legoesm.driver.restart import resolved_config_record
    from legoesm.driver.run_config_yaml import load_yaml_config
    from scripts.run import run_amip
    p = run_amip.build_arg_parser()
    up = run_amip.build_config_from_args(
        p.parse_args(["--latlon-vert-advection-scheme", "upwind"]))
    deck = tmp_path / "deck.yaml"
    deck.write_text(f"{_F}: upwind\n")
    p2 = run_amip.build_arg_parser()
    p2.set_defaults(**load_yaml_config(deck, p2))
    up_yaml = run_amip.build_config_from_args(p2.parse_args([]))
    off = run_amip.build_config_from_args(run_amip.build_arg_parser().parse_args([]))
    for cfg in (up, up_yaml):
        assert getattr(cfg.dycore, _F) == "upwind"
        assert resolved_config_record(cfg)["dycore"][_F] == "upwind"
    assert getattr(off.dycore, _F) == "auto"


def test_validate_strict_reports_non_string_vertical_form():
    """A malformed vertical_form with an explicit scheme reports the form
    error instead of crashing in the scheme check."""
    cfg = _cfg(**{_F: "upwind"})
    cfg = cfg._replace(dycore=cfg.dycore._replace(vertical_form=3))
    assert "vertical_form must be 'auto' or one of" in _errors(cfg)
