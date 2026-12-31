"""Gate: no lateral tracer operator makes heat or salt, on any grid that runs over topography.

One model step without forcing and WITHOUT the global fixers of heat, salt and volume,
which would hide a leak by a uniform correction, and WITHOUT frictional heating, which
warms the water by the energy it lost (test_friction_heat.py, test_lateral_mixing_budget.py).
Rough sea floor with partial bottom cells, a
sloping sea surface, an island, random T and S.  Demands on every option:

* sum(area * live thickness * tracer) is unchanged to round-off, and so is the volume;
* the wet cells do not notice which values are stored below the sea floor;
* it changes the step, so it did run.

A new lateral operator or filter gets a line in the tables below.  The overflow
step (BBL) runs after the model's step and has content tests of its own in
test_bbl_adv.py and test_bbl_adv_mpas.py.
"""
import sys
from functools import lru_cache, partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.ocean.physics.lateral_mixing.config import GMRediConfig
from legoesm.ocean.vertical import (
    compute_layer_thickness, create_ocean_z_star, create_partial_cell_coordinate)

DT = 300.0
LATLON = {
    "advection only": {},
    "K_h": dict(K_h=1.0e5),
    "K_bih": dict(K_bih=1.0e16),
    "K_h and K_bih": dict(K_h=1.0e5, K_bih=1.0e16),
    "GM/Redi centered": dict(gm_redi=GMRediConfig(slope_scheme="centered")),
    "GM/Redi triads": dict(gm_redi=GMRediConfig(slope_scheme="triads")),
    "GM/Redi nemo_iso_lap": dict(gm_redi=GMRediConfig(slope_scheme="nemo_iso_lap", kappa_GM=0.0)),
}
# K_h large enough that the rows at 67.5 degrees mix implicitly
POLAR = {"polar filter": dict(use_polar_filter=True, K_h=5.0e8, gm_redi=GMRediConfig())}
MPAS = {
    "advection only": {},
    "K_h": dict(K_h=1.0e5),
    "K_bih": dict(K_bih=1.0e16),
    "GM/Redi": dict(gm_redi=GMRediConfig(slope_scheme="centered")),
    "GM/Redi implicit K33": dict(gm_redi=GMRediConfig(slope_scheme="centered", implicit_K33=True)),
}


@pytest.fixture(autouse=True)
def _fp64():
    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(old)


def _latlon(option, tripole=None, driver=None):
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids import tripole as synthetic
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
    from legoesm.ocean.init_latlon_cgrid import replace_land_mask, rest_state_latlon_cgrid_ocean
    from legoesm.ocean.state import LatLonCGridOceanConfig
    grid = (getattr(synthetic, tripole) if tripole else create_latlon_grid)(12, 16)
    if tripole:     # its fold lies at the pole, where a face has no width: open it
        grid = grid._replace(dx_v=grid.dx_v.at[-1].set(grid.dx_v[-2]))
    z = create_ocean_z_star(6, H_max=3000.0)
    state = rest_state_latlon_cgrid_ocean(grid, z, H_max=3000.0, land_lat_threshold=90.0)
    land = state.land_mask.data.at[0].set(0.0).at[5:7, 4].set(0.0)
    state = replace_land_mask(state, land if tripole else land.at[-1].set(0.0))
    cfg = LatLonCGridOceanConfig.from_flat(**{**dict(
        use_conservation_fixer=False, fix_eta_drift=False, implicit_vertical_mixing=True, K_v=0.0,
        barotropic_solver="implicit_cn", enable_runtime_checks=False,
        frictional_heating=False), **option})
    if driver is not None:      # the whole configuration of a driver, without its fixers
        cfg = driver.replace_flat(use_conservation_fixer=False, fix_eta_drift=False,
                                  enable_runtime_checks=False, frictional_heating=False, **option)
    return lambda zc: LatLonCGridOceanModel(grid, zc, cfg), state, z, grid.area, cfg


def _tripole(option):
    return _latlon(option, tripole="create_synthetic_tripole")


def _tripole_pivot(option):
    return _latlon(option, tripole="create_synthetic_tripole_pivot")


def _mpas(option):
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.ocean.dynamics.ocean_model_mpas import MPASOceanModel
    from legoesm.ocean.init_mpas import rest_state_mpas_ocean
    from legoesm.ocean.mpas_config import MPASOceanConfig
    mesh, z = create_voronoi_mesh(2), create_ocean_z_star(6, H_max=3000.0)
    state = rest_state_mpas_ocean(mesh, z)
    state = state._replace(land_mask=state.land_mask.replace(data=state.land_mask.data.at[7:9].set(0.0)))
    cfg = MPASOceanConfig(use_conservation_fixer=False, K_v=0.0, frictional_heating=False)._replace(**option)
    return lambda zc: MPASOceanModel(mesh, zc, cfg), state, z, mesh.areaCell, cfg


def _driver_config(name, tmp_path):
    """What the drivers build, external forcing, so that nothing enters a step without it."""
    from legoesm.driver.coupled_esm_driver import CoupledESMDriver
    from scripts.run.run_omip import _create_setup
    if name == "coupled tripole":
        return CoupledESMDriver._build_tripole_ocean_config(None).replace_flat(A_h=1.0e5)
    kw = dict(forcing_mode="jra55_do_tropical")
    if name == "lat-lon":
        return _create_setup("latlon", "18x36", 6, 3000.0, "none", "II", use_bathymetry=True,
                             implicit_vertical_mixing=True, **kw)[2]
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "grids"))
    from test_tripole_multifile_mesh import _write_tripole_like_mesh
    _write_tripole_like_mesh(tmp_path / "mesh.nc", 8, 12, dead_north_row=False)
    return _create_setup("tripole", "eorca1", 3, 1000.0, "none", "II",
                         tripole_mesh=str(tmp_path / "mesh.nc"),
                         tripole_fold_convention="(n_lon-i)%n_lon", **kw)[2]


class _Case:
    """One step of ``core`` with the option ``name``, on the same water every time."""

    def __init__(self, core, name):
        table = MPAS if core is _mpas else {**LATLON, **POLAR}
        model, state, z, area, self.cfg = core(name if isinstance(name, dict) else table[name])
        cfg = self.cfg
        rng = np.random.default_rng(0)
        self.wet = wet = np.asarray(state.land_mask.data) > 0.5
        self.H = jnp.asarray(np.where(wet, rng.uniform(300.0, 3000.0, wet.shape), 0.0))
        self.zc = create_partial_cell_coordinate(z, self.H)
        self.active = np.asarray(self.zc.is_active) & wet[..., None]
        self.T, self.S = (rng.uniform(a, b, self.active.shape)
                          for a, b in ((-1.0, 9.0), (33.0, 36.0)))
        eta = jnp.asarray(np.where(wet, rng.uniform(-0.5, 0.5, wet.shape), 0.0))
        self.state = state._replace(H_bathy=state.H_bathy.replace(data=self.H),
                                    eta=state.eta.replace(data=eta))
        self.area, self.min_column = np.asarray(area * wet)[..., None], cfg.min_water_column_m
        self.model = model(self.zc)
        self.step = self.model.step

    def run(self, fill_T=0.0, fill_S=0.0):
        s = self.state
        s0 = s._replace(T=s.T.replace(data=jnp.asarray(np.where(self.active, self.T, fill_T))),
                        S=s.S.replace(data=jnp.asarray(np.where(self.active, self.S, fill_S))))
        return s0, self.step(s0, DT)

    def content(self, s, x):
        h = compute_layer_thickness(s.eta.data, self.H, self.zc, min_water_column_m=self.min_column)
        return self.area * np.asarray(h) * np.asarray(x) * self.active


@lru_cache
def _advection_only(core):
    return np.asarray(_Case(core, "advection only").run()[1].T.data)


@pytest.mark.parametrize("core, name", [(c, n) for c in (_latlon, _tripole) for n in LATLON]
                         + [(_latlon, "polar filter"), (_tripole_pivot, "K_h and K_bih")]
                         + [(_mpas, n) for n in MPAS])
def test_one_step_keeps_heat_and_salt_and_ignores_the_rock(core, name):
    case = _Case(core, name)
    s0, s1 = case.run()
    assert np.abs(np.asarray(s1.eta.data - s0.eta.data)).max() > 1e-3    # water moves
    for x in ("T", "S"):             # and carries tracer: no vertical mixing in this file
        moved = np.abs(np.asarray(getattr(s1, x).data - getattr(s0, x).data))
        assert moved[case.active].max() > 1e-6
    if name != "advection only":
        assert np.abs(np.asarray(s1.T.data) - _advection_only(core))[case.active].max() > 1e-6
    for a, b in ((1.0, 1.0), (s0.T.data, s1.T.data), (s0.S.data, s1.S.data)):
        old, new = case.content(s0, a), case.content(s1, b)
        assert abs(new.sum() - old.sum()) < 1e-12 * np.abs(old).sum()
    _, other = case.run(20.0, 5.0)
    for x in ("T", "S", "eta"):
        a, b = (np.asarray(getattr(s, x).data) for s in (s1, other))
        w = case.wet if x == "eta" else case.active
        np.testing.assert_allclose(a[w], b[w], rtol=0, atol=1e-11)


@pytest.mark.parametrize("ratio", [None, (1.0, 1.0, 2.0, 4.0, 8.0, 16.0)], ids=["", "long deep steps"])
@pytest.mark.parametrize("option", [MPAS["GM/Redi implicit K33"], dict(K_v=1.0e-5)], ids=["K33", "K_v"])
def test_single_precision_keeps_heat_and_salt_of_the_implicit_solves(option, ratio):
    """20 steps on MPAS in fp32.  A solve that drops ``T_lo`` loses 9e-11 of the heat; an
    account of the longer deep steps without it, 3e-8 (K33) and 2e-7 (K_v)."""
    set_policy(PrecisionPolicy.fp32())
    build, state, z, area, cfg = _mpas(dict(tracer_dt_level_ratio=ratio, **option))
    wet, rng = np.asarray(state.land_mask.data) > 0.5, np.random.default_rng(0)

    def water(field, top, bottom, spread):
        q = np.linspace(top, bottom, 6) + rng.uniform(-spread, spread, (wet.size, 1))
        return field.replace(data=jnp.asarray(np.where(wet[:, None], q, 0.0), field.data.dtype))
    model = build(z)
    s = s0 = model.seed_accel_sink(state._replace(
        T=water(state.T, 12.0, 2.0, 2.0), S=water(state.S, 34.0, 35.5, 0.3)))
    step = jax.jit(lambda s: model.step(s, DT))
    for _ in range(20):
        s = step(s)
    assert s.T.data.dtype == jnp.float32 and float(jnp.abs(s.T.data - s0.T.data).max()) > 1e-3

    def content(s, x):
        eta, H, q, lo = (np.asarray(getattr(s, f).data, float) for f in ("eta", "H_bathy", x, x + "_lo"))
        h = compute_layer_thickness(eta, H, z, min_water_column_m=cfg.min_water_column_m)
        return float(np.sum(np.asarray(area * wet, float)[:, None] * np.asarray(h) * (q + lo)))
    for x, account in (("T", s.accel_heat), ("S", s.accel_salt)):
        booked = 0.0 if ratio is None else float(
            np.sum(np.asarray(area * wet, float) * np.asarray(account.data, float)))
        assert ratio is None or abs(booked) > 1e-7 * content(s0, x)      # the longer steps do something
        assert abs(content(s, x) - content(s0, x) - booked) < 1e-11 * content(s0, x), x


@pytest.mark.parametrize("floor, slot", [(False, False), (True, False), (True, True)],
                         ids=["z-star", "partial cells", "solve over reference distances"])
@pytest.mark.parametrize("scheme", ["triads", "centered"])
def test_a_step_mixes_the_vertical_redi_part_once(scheme, floor, slot):
    """Explicit and implicit form of ``K33 dT/dz`` agree in a short step of the model; a
    form counted twice, or lost, would differ by the whole term."""
    from legoesm.ocean.physics.lateral_mixing.gm_redi_latlon_cgrid import (
        compute_isoneutral_K33_latlon)
    from legoesm.ocean.physics.vertical_mixing import (
        build_dz_half, implicit_vertical_diffusion_ocean)
    cfg = GMRediConfig(slope_scheme=scheme, kappa_GM=0.0, kappa_Redi=1.0e5)
    with pytest.raises(ValueError, match="implicit_K33 requires"):          # nor lost
        model, _, z, _, _ = _latlon(dict(gm_redi=cfg._replace(implicit_K33=True),
                                         implicit_vertical_mixing=False))
        model(z)
    with pytest.raises(ValueError, match="does not go with slope_scheme"):  # nor misplaced
        model, _, z, _, _ = _latlon(dict(implicit_vmix_dzw_slot=True, gm_redi=cfg._replace(
            slope_scheme="nemo_iso_lap", slope_positions="nemo_native", implicit_K33=True)))
        model(z)
    out = {}
    for implicit in (False, True):
        model, state, z, _, conf = _latlon(dict(
            gm_redi=cfg._replace(implicit_K33=implicit), implicit_vmix_dzw_slot=slot))
        wet = np.asarray(state.land_mask.data) > 0.5
        if floor:
            rng = np.random.default_rng(0)
            H = jnp.asarray(np.where(wet, rng.uniform(1500.0, 3000.0, wet.shape), 0.0))
            state = state._replace(H_bathy=state.H_bathy.replace(data=H))
        zc = create_partial_cell_coordinate(z, state.H_bathy.data) if floor else z
        shape = state.T.data.shape
        active = np.broadcast_to(getattr(zc, "is_active", True), shape) & wet[..., None]
        depth = np.cumsum(np.asarray(z.dz_ref)) - 0.5 * np.asarray(z.dz_ref)
        T = (15.0 * np.exp(-depth / 900.0) + 1.0 + 1.5 * np.sin(np.arange(shape[1]))[:, None]
             * np.exp(-depth / 900.0) + 0.4 * np.arange(shape[0])[:, None, None])
        s0 = state._replace(T=state.T.replace(data=jnp.asarray(np.where(active, T, 0.0))),
                            S=state.S.replace(data=jnp.asarray(np.where(active, 38.0 - 0.2 * T, 0.0))))
        s1 = model(zc).step(s0, 1.0)
        out[implicit] = {x: np.asarray(getattr(s1, x).data) for x in "TS"}
    K33 = compute_isoneutral_K33_latlon(
        s0.T.data, s0.S.data, s0.eta.data, s0.H_bathy.data, model(zc).grid, zc,
        conf.gm_redi, eos=conf.eos, eos_linear=conf.eos_linear, mask=s0.land_mask.data)
    dz = compute_layer_thickness(s0.eta.data, s0.H_bathy.data, zc,
                                 min_water_column_m=conf.min_water_column_m)
    deep = active & ~np.append(active[..., 1:], np.zeros((*active.shape[:2], 1), bool), -1)
    for x in "TS":
        q = getattr(s0, x).data
        term = np.asarray(implicit_vertical_diffusion_ocean(
            q, K33, dz, build_dz_half(dz), 1.0) - q)
        for where in (active, deep) if floor else (active,):    # and in the bottom cells
            size = np.abs(term[where]).max()
            assert size > 1e-9
            assert np.abs((out[True][x] - out[False][x])[where]).max() < 0.02 * size


@pytest.mark.parametrize("coef", [dict(K_h=1.0e3), dict(K_bih=1.0e13)])
def test_heat_does_not_diffuse_through_a_wall_between_two_wet_cells(coef):
    """The state's face masks may close a face the sea floor leaves open.  The tripolar
    fold is one: closed for the currents, so closed for the diffusion too."""
    from legoesm.ocean.dynamics.ocean_pe_latlon_cgrid import _bc_tracer_tendencies
    model, state, z, _, cfg = _tripole(coef)
    grid = model(z).grid
    j, i = grid.n_lat - 1, 3
    T = jnp.zeros(state.T.data.shape).at[j, i].set(1.0)
    um = state.u_mask.data.at[j, i + 1].set(0.0)      # wall to the eastern neighbour
    h = jnp.broadcast_to(jnp.asarray(z.dz_ref), T.shape)
    dT, _, _ = _bc_tracer_tendencies(T, T, cfg, grid, state.land_mask.data, jnp.ones(T.shape[:2]),
                                  z, h, (um, state.v_mask.data), DT)
    assert float(jnp.abs(dT[j, i - 1]).min()) > 0.0
    for closed in (i + 1, int(grid.fold.perm_T[i])):
        assert float(jnp.abs(dT[j, closed]).max()) == 0.0


@pytest.mark.parametrize("name", ["lat-lon", "tripole", "coupled tripole"])
def test_the_drivers_own_setup_keeps_heat_and_salt_and_has_a_gradient(name, tmp_path):
    """With the vertical part of Redi in the implicit solve, their default since #3468."""
    core = partial(_latlon, driver=_driver_config(name, tmp_path),
                   tripole=None if name == "lat-lon" else "create_synthetic_tripole")
    case = _Case(core, {})
    gm = case.cfg.gm_redi
    assert gm.implicit_K33 and case.cfg.implicit_vertical_mixing
    s0, s1 = case.run()
    explicit = _Case(core, dict(gm_redi=gm._replace(implicit_K33=False))).run()[1]
    assert np.abs(np.asarray(s1.T.data - explicit.T.data))[case.active].max() > 1e-6
    for a, b in ((1.0, 1.0), (s0.T.data, s1.T.data), (s0.S.data, s1.S.data)):
        old, new = case.content(s0, a), case.content(s1, b)
        assert abs(new.sum() - old.sum()) < 1e-12 * np.abs(old).sum()

    weight = jnp.asarray(case.area * case.active)

    def variance(kappa):
        cfg = case.cfg._replace(gm_redi=gm._replace(kappa_Redi=kappa))
        return jnp.sum(weight * case.model._step_impl(s0, DT, config=cfg).T.data ** 2) / weight.sum()

    k = float(gm.kappa_Redi)
    slope, variance = float(jax.jit(jax.grad(variance))(k)), jax.jit(variance)
    h = 1e-3 * k
    assert slope != 0.0
    np.testing.assert_allclose(slope, float(variance(k + h) - variance(k - h)) / (2 * h),
                               rtol=1e-5)
