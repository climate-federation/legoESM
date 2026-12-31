"""Plant hydraulics: the steady flow satisfies CLM5's four equations (spacF of PhotosynthesisMod.F90, by hand)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm.land.canopy import plant_hydraulics as ph

CFG = ph.PlantHydraulicsConfig()
Z_I = np.array([0.0, 0.0029, 0.0088, 0.0205, 0.044, 0.091, 0.185, 0.37, 0.75, 1.5, 3.0])
Z = 0.5 * (Z_I[1:] + Z_I[:-1])


def _plants(n=400, seed=0):
    """Plants of all types over soils from wet to beyond the wilting point, by night and in the sun."""
    r = np.random.default_rng(seed)
    kind = r.integers(1, 17, n)
    lai, sai = r.uniform(0.05, 7.0, n), r.uniform(0.1, 1.5, n)
    sun = r.uniform(0.1, 0.9, n)
    height = np.where(kind < 9, r.uniform(5.0, 30.0, n), r.uniform(0.1, 1.5, n))
    demand = r.uniform(0.0, 3.0e-4, n) * (r.uniform(size=n) > 0.1)
    share = r.uniform(0.2, 0.9, n)
    psi = -10.0 ** r.uniform(-1.0, 3.0, (n, Z.size))
    k = 10.0 ** r.uniform(-14.0, -6.0, (n, Z.size))
    c = ph.soil_to_root_conductance(jnp.asarray(kind), jnp.asarray(lai), jnp.asarray(sai), jnp.asarray(psi), k, Z_I, CFG)
    return dict(demand_sun=demand * share, demand_shade=demand * (1 - share), leaf_sun=lai * sun,
                leaf_shade=lai * (1 - sun), stem_area=sai, height=height, conductance=np.asarray(c),
                psi_soil=jnp.asarray(psi), z_node=Z, kind=kind)


def test_the_four_flows_balance_as_in_clm5():
    p = _plants()
    w = ph.plant_water(**p, cfg=CFG)
    mm, kmax = 1000.0, 2.0e-8
    plc = lambda x: 2.0 ** (-(np.maximum(-np.asarray(x), 0.0) / np.asarray(ph.PSI50_M)[p["kind"]]) ** 3.95)  # noqa: E731
    x_sun, x_sha, x_xyl, x_root = (mm * np.asarray(v) for v in w[:4])
    fx, fr = plc(w.psi_stem), plc(w.psi_root)
    into_sun = p["leaf_sun"] * kmax * fx * (x_xyl - x_sun)
    into_sha = p["leaf_shade"] * kmax * fx * (x_xyl - x_sha)
    up = p["stem_area"] * kmax / p["height"] * fr * (x_root - x_xyl - mm * p["height"])
    soil = np.sum(p["conductance"] * (mm * p["psi_soil"] - x_root[:, None] - mm * Z), axis=1)
    alive = np.minimum(fx, fr) > 1e-6
    assert alive.mean() > 0.6
    size = (p["demand_sun"] + p["demand_shade"] + 1e-12)[alive]
    for got in (p["demand_sun"] * plc(w.psi_sun) - into_sun, p["demand_shade"] * plc(w.psi_shade) - into_sha,
                into_sun + into_sha - up, up - soil):
        np.testing.assert_allclose(got[alive] / size, 0.0, atol=1e-6)
    np.testing.assert_allclose(w.flow, soil, atol=1e-12)
    assert np.all((np.asarray(w.open_sun) >= 0) & (np.asarray(w.open_sun) <= 1) & np.isfinite(np.asarray(w.psi_sun)))


def test_layers_give_exactly_the_transpiration():
    p = _plants()
    t = np.asarray(ph.plant_water(**p, cfg=CFG).flow)
    given = np.asarray(ph.layer_uptake(t, np.full(t.size, 0.4), p["conductance"], p["psi_soil"], Z))
    np.testing.assert_allclose(given.sum(1), t, rtol=1e-9, atol=1e-17)
    assert (given < 0).any()                                     # wet roots feed dry layers
    assert np.all(given[:, Z < CFG.rootless_depth_m] == 0.0)


def test_more_demand_closes_stomata_and_dry_soil_too():
    p = {k: np.repeat(np.asarray(v)[:1], 40, axis=0) if k != "z_node" else v for k, v in _plants(seed=3).items()}
    p |= dict(demand_sun=np.linspace(0, 4e-4, 40), demand_shade=np.zeros(40), psi_soil=jnp.full((40, 10), -5.0))
    opened = np.asarray(ph.plant_water(**p, cfg=CFG).open_sun)
    assert np.all(np.diff(opened) < 0) and opened[0] > 0.99
    p |= dict(demand_sun=np.full(40, 1e-4), psi_soil=-np.geomspace(1, 1500, 40)[:, None] * np.ones(10))
    assert np.all(np.diff(np.asarray(ph.plant_water(**p, cfg=CFG).open_sun)) <= 0)


def test_stress_factor_undoes_the_boundary_layer():
    gs0, gb, opening = 0.3, 1.2, np.array([0.05, 0.4, 0.9, 1.0])
    b = ph.stress_from_opening(opening, gs0 / gb)
    series = lambda g: 1.0 / (1.0 / g + 1.0 / gb)  # noqa: E731
    np.testing.assert_allclose(series(b * gs0), opening * series(gs0), rtol=1e-12)


def test_derivatives():
    p = _plants(6, seed=5)

    def total(demand, psi, lai):
        w = ph.plant_water(**(p | dict(demand_sun=demand, psi_soil=psi, leaf_sun=lai)), cfg=CFG)
        return w.open_sun, w.open_shade, 1e4 * w.flow
    psi = np.maximum(p["psi_soil"], -300.0)
    check_grads(total, (jnp.asarray(p["demand_sun"]) + 1e-5, jnp.asarray(psi), jnp.asarray(p["leaf_sun"])), order=1,
                modes=("fwd", "rev"), eps=1e-6, rtol=2e-3)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_night_and_leafless_plants(dtype):
    p = {k: v if k == "kind" else jnp.asarray(v, dtype) for k, v in _plants(8, seed=1).items()}
    p |= dict(demand_sun=jnp.zeros(8, dtype), demand_shade=jnp.zeros(8, dtype), leaf_sun=jnp.zeros(8, dtype))
    f = lambda psi: jnp.sum(ph.plant_water(**(p | dict(psi_soil=psi)), cfg=CFG).open_shade)  # noqa: E731
    assert np.all(np.isfinite(jax.grad(f)(p["psi_soil"]))) and np.all(np.asarray(ph.plant_water(**p, cfg=CFG).flow) == 0.0)


# --- in the land step ---

def _land(n_steps, start_T=295.0, dry=None, forcing=None, snow=0.0, **scheme):
    from legoesm.land.multilayer_land import step_multilayer_land_with_diagnostics
    from legoesm.land.soil_hydraulics import theta_from_psi
    from tests.land.unit import test_plant_types as tpt
    cfg = tpt._cfg(3, max_iters=60, plant_water_stress="hydraulics", **scheme)
    s = tpt._start(cfg, start_T, snow=snow, leaf_water=0.0)
    if dry is not None:
        psi = jnp.broadcast_to(jnp.asarray(dry), s.psi_soil.shape)
        s = s._replace(psi_soil=psi, theta_soil=theta_from_psi(psi, cfg.hydraulics))
    f = tpt._DAY._replace(precip_total=jnp.zeros(3)) if forcing is None else forcing
    lp, out = tpt._lp(3), []
    step = jax.jit(lambda s_: step_multilayer_land_with_diagnostics(
        s_, f, cfg, 1.0, 1800.0, lat=jnp.asarray([1.1, 0.1, 0.7]), land_params=lp))
    for _ in range(n_steps):
        s2, r, _, so = step(s)
        out.append((s, s2, r, so))
        s = s2
    return cfg, f, out


_DRY_ABOVE = -np.array([400.0, 400.0, 300.0, 200.0, 100.0, 30.0, 10.0, 5.0])   # [m] eight layers


@pytest.mark.parametrize("case", ["sun", "dry top soil", "snow"])
def test_land_water_and_energy_close(case):
    from tests.land.unit import test_plant_types as tpt
    cfg, f, out = _land(6, **{"sun": {}, "dry top soil": dict(dry=_DRY_ABOVE),
                              "snow": dict(start_T=270.0, snow=40.0, forcing=tpt._COLD)}[case])
    water, given, dry_top = tpt._store(cfg), 0.0, case == "dry top soil"
    for s, s2, r, so in out:
        res = water(s2) - water(s) + (r.surface_mass_flux + s2.runoff_surface + s2.runoff_subsurface
                                      - f.precip_total) * 1800.0
        np.testing.assert_allclose(np.asarray(res), 0.0, atol=1e-9)
        assert np.all(np.asarray(so.n_held) == 0) and np.all(np.asarray(so.converged))
        np.testing.assert_allclose(np.asarray(so.shflx + so.lhflx + so.G_soil), np.asarray(so.sw_net + so.lw_net),
                                   rtol=0, atol=1e-6)
        given = given + np.asarray(r.surface_mass_flux) * 1800.0
    if case != "snow":
        assert (given > (0.02 if dry_top else 0.2)).all()                    # kg/m2 in three hours


def test_dry_soil_and_strong_sun_hold_the_leaves_back():
    leaves = lambda **k: np.asarray(_land(1, **k)[2][0][3].LE_canopy)  # noqa: E731
    wet, dry = leaves(), leaves(dry=-250.0)
    assert np.all(dry < 0.6 * wet) and np.all(dry > 0.0)


def test_six_passes_settle_the_stress(monkeypatch):
    """The stress is one pass behind the leaves; twice the passes change the evaporation by less than 1 %."""
    from legoesm.land.surface_scheme import two_leaf_canopy as tl
    soil = dict(dry=np.linspace(-150.0, -40.0, 8))
    six = np.asarray(_land(1, **soil)[2][0][3].LE_canopy)
    monkeypatch.setattr(tl, "_DEFAULT_N_PICARD", 12)
    np.testing.assert_allclose(six, np.asarray(_land(1, **soil)[2][0][3].LE_canopy), rtol=1e-2)


def test_stress_acts_on_carboxylation_and_respiration_alone():
    """CLM5 ci_func_PHS: ``ac`` and ``lmr`` times bsun; a leaf short of light keeps its rate."""
    from legoesm.land.canopy.photosynthesis import c3_assimilation, c4_assimilation
    T, ci, half = jnp.asarray(298.0), jnp.asarray(280.0), jnp.asarray(0.5)
    for f, extra in ((c3_assimilation, (jnp.asarray(20.0),)), (c4_assimilation, ())):
        bright, dim = (f(T, ci, jnp.asarray(par), jnp.asarray(50.0), *extra) for par in (4000.0, 20.0))
        held, held_dim = (f(T, ci, jnp.asarray(par), jnp.asarray(50.0), *extra, stress=half) for par in (4000.0, 20.0))
        assert float(held.a_gross) < 0.75 * float(bright.a_gross)
        np.testing.assert_allclose(float(held_dim.a_gross), float(dim.a_gross), rtol=0.03)
        np.testing.assert_allclose(float(held.rd), 0.5 * float(bright.rd), rtol=1e-12)


@pytest.mark.parametrize("asked", [0.0, 1.0e-6])
@pytest.mark.parametrize("z_interface", [Z_I, Z_I[:5], Z_I[:4]], ids=["ten layers", "one with roots", "none below the bound"])
def test_uptake_is_what_was_asked_even_from_hard_frozen_soil(z_interface, asked):
    """Layers with roots keep CLM5's least conductance: nothing asked is left without a source."""
    z = 0.5 * (z_interface[1:] + z_interface[:-1])
    assert np.sum(z > CFG.rootless_depth_m) == {11: 7, 5: 1, 4: 0}[z_interface.size]
    kind = jnp.arange(1, 17)
    psi, one = jnp.full((16, z.size), ph.LOWEST_POTENTIAL_M), jnp.ones(16)
    k = ph.soil_to_root_conductance(kind, one, one, psi, jnp.zeros_like(psi), z_interface, CFG)
    given = ph.layer_uptake(asked * one, one, k, psi, z)
    np.testing.assert_allclose(np.asarray(given.sum(1)), asked, rtol=1e-6, atol=1e-18)


# demand over the width -> stress of the sunlit leaves with the hard switch less that with the smooth one
_SMOOTH_START_GAP = {-2.0: 0.0, 0.1: -3.749413884812647e-06, 1.0 / 3.0: -6.867692560308392e-06,
                     0.9: -4.191613685033957e-07, 1.0: 0.0, 300.0: 0.0}


def _stress(demand, width, lai=2.0, soil=-80.0, **traits):
    n = np.shape(demand)[0]
    one = jnp.ones(n)
    psi = jnp.asarray(soil) * jnp.ones((n, Z.size))
    kind, cfg = jnp.full(n, 13), CFG._replace(demand_width=width, **traits)
    k = ph.soil_to_root_conductance(kind, lai * one, 0.3 * one, psi, jnp.full_like(psi, 1e-12), Z_I, cfg)
    return ph.leaf_stress(jnp.asarray(demand), 0.0 * one, one, one, lai * one, one, 0.3 * one, 0.5 * one, k, psi, Z,
                          kind, cfg)[0]


def test_demand_starts_smoothly():
    """RULE 5: hard switch at width 0, stored gap of the default, derivatives across zero."""
    w = CFG.demand_width
    d = w * np.asarray(list(_SMOOTH_START_GAP))
    hard, smooth = np.asarray(_stress(d, 0.0)), np.asarray(_stress(d, w))
    np.testing.assert_array_equal(hard, np.asarray(_stress(np.maximum(d, 0.0), 0.0)))
    np.testing.assert_allclose(hard - smooth, list(_SMOOTH_START_GAP.values()), rtol=1e-6, atol=1e-12)
    slope = jax.vmap(jax.grad(lambda x, width: _stress(x[None], width)[0]), (0, None))
    near = w * np.asarray([-1e-6, 1e-6])
    assert abs(np.diff(np.asarray(slope(near, w)))[0]) < 1e-5 * abs(float(slope(near, 0.0)[1]))
    check_grads(lambda x: _stress(w * x, w), (jnp.asarray([-0.5, 0.2, 0.7, 40.0]),), order=1, modes=("rev",), eps=1e-4)


def test_refusals():
    from legoesm.land.surface_scheme import TwoLeafCanopyConfig
    for bad in (dict(plant_water_stress="roots"), dict(plant_water_stress="hydraulics"),
                dict(plant_water_stress="hydraulics", stomatal_model="medlyn_clm")):
        with pytest.raises(ValueError, match="plant_water_stress"):
            TwoLeafCanopyConfig(**bad).validate()


# potential of the soil [m] -> stress with CLM5's cut-offs less that of the default
_CUTOFF_GAP = {-1.0: -1.758726534084598e-05, -200.0: -0.003184460756041063, -400.0: -0.008849882738736992,
               -500.0: -0.009834243934037909, -600.0: -0.010524256397766605, -1500.0: -0.01}


def test_cutoffs_of_clm5_come_back():
    """RULE 5: with the switch, plants with less than 0.5 % of a tissue or 1 % of the stomata left close; stored gap."""
    soil = np.asarray(list(_CUTOFF_GAP))[:, None]
    hard, default = (np.asarray(_stress(np.full(soil.size, 3.0e-5), 0.0, soil=soil, clm5_cutoffs=c)) for c in (True, False))
    assert hard[0] > 0.9 and hard[-1] == 0.0 and np.all((hard == 0.0) | (hard >= 0.01))
    np.testing.assert_allclose(hard - default, list(_CUTOFF_GAP.values()), rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize("dry", [-700.0, -5000.0])
def test_plants_that_cutoffs_closed_stay_finite(dry):
    """The passes after a stress of exactly 0, one type without leaves among them."""
    out = _land(2, dry=dry, plant_hydraulics=CFG._replace(clm5_cutoffs=True))[2]
    for _, s2, _, so in out:
        assert all(np.all(np.isfinite(np.asarray(v))) for v in (so.lhflx, so.shflx, so.LE_canopy, s2.T_soil, s2.theta_soil))
        assert np.all(np.asarray(so.n_held) == 0) and np.all(np.asarray(so.LE_canopy) < 20.0)


def test_rock_has_no_roots_as_in_clm5():
    """Rock at 1, 3 and 50 m: the conductances of PhotosynthesisMod.F90 with the roots of
    RootBiophysMod.F90 (what would grow in rock is spread evenly over the soil's layers), by hand;
    the root takes from and gives to rock nothing, day or night."""
    from legoesm.land.soil_grid import CLM5_GRID, make_soil_grid
    from legoesm.land.water_table import bedrock_layers
    grid, r = make_soil_grid(CLM5_GRID), np.random.default_rng(1)
    z, dz, zi = (np.asarray(x) for x in (grid.z_node, grid.dz, grid.z_interface))
    kind, n = np.arange(1, 17).repeat(3), 48
    rock = np.asarray(bedrock_layers(np.tile([1.0, 3.0, 50.0], 16), grid.z_interface))
    lai, sai = r.uniform(0.5, 6.0, n), r.uniform(0.1, 1.5, n)
    psi, hk = np.where(rock, ph.LOWEST_POTENTIAL_M, -10.0 ** r.uniform(-1.0, 2.5, rock.shape)), 10.0 ** r.uniform(-14.0, -6.0, rock.shape)
    k = np.asarray(ph.soil_to_root_conductance(kind, lai, sai, jnp.asarray(psi), hk, zi, CFG, rock))
    share = np.asarray(ph.root_profile(np.asarray(ph.ROOT_PROFILE_BETA)[kind], zi))
    alive = np.asarray(ph.vulnerability(psi, np.asarray(ph.PSI50_M)[kind][:, None], CFG.vulnerability_shape))
    if CFG.clm5_cutoffs:
        alive = np.where(alive < 0.005, 0.0, alive)
    want = np.zeros_like(k)
    for p in range(n):
        t, last = kind[p], int((~rock[p]).sum())
        rootfr = np.where(rock[p], 0.0, share[p] + share[p, last:].sum() / last)
        for j in range(last):
            carbon = ph.FINE_ROOT_PER_LEAF[t] * lai[p] / ph.LEAF_AREA_PER_CARBON[t]
            density = max(2.0, 2.0 * carbon * rootfr[j] / dz[j]) / (CFG.fine_root_density_g_m3 * np.pi * CFG.fine_root_radius_m ** 2)
            soil = max(hk[p, j] / np.sqrt(1.0 / (np.pi * density)), 1e-16)
            root = max(alive[p, j] * (lai[p] + sai[p]) * ph.FINE_ROOT_PER_LEAF[t] * rootfr[j] * ph.ROOT_CONDUCTANCE[t]
                       / (CFG.lateral_root_length_m + z[j]), 1e-16)
            want[p, j] = 1.0 / (1.0 / soil + 1.0 / root) if z[j] >= CFG.rootless_depth_m else 0.0
    assert rock[:, :20].any() and (k[rock] == 0.0).all()
    np.testing.assert_allclose(k, want, rtol=1e-12)
    for asked in (0.0, 1e-5):
        given = np.asarray(ph.layer_uptake(jnp.full(n, asked), jnp.ones(n), jnp.asarray(k), jnp.asarray(psi), z))
        assert (given[rock] == 0.0).all()
        np.testing.assert_allclose(given.sum(1), asked, rtol=0, atol=1e-13 * np.abs(given).max() + 1e-18)


def test_rock_stays_dry_under_plants_even_if_the_water_step_does_not_settle():
    """The whole land step with three plant types on CLM5's column, by day and by night, wet soil on
    rock at 1, 3 and 50 m, two rounds for the water step: rock keeps its water to round-off, warm
    and frozen."""
    from legoesm.land.clm_surface_map import with_clm5_bedrock
    from legoesm.land.multilayer_land import step_multilayer_land_with_diagnostics
    from legoesm.land.soil_grid import CLM5_GRID
    from tests.land.test_layered_snowpack import _clm5_soil
    from tests.land.unit import test_plant_types as tpt
    cfg = tpt._snowy()._replace(surface_scheme=tpt._cfg(3, plant_water_stress="hydraulics").surface_scheme,
                                soil_grid=CLM5_GRID, surface_water_scheme="clm5")
    cfg = with_clm5_bedrock(_clm5_soil(cfg, 3), dict(bedrock_depth=np.array([1.0, 3.0, 50.0])))
    cfg = cfg._replace(richards=cfg.richards._replace(max_iter=2))
    rock = cfg.thermal.bedrock
    lp = tpt._lp(3)._replace(saturated_area=jnp.full(3, 0.1), topographic_slope_deg=jnp.array([0.2, 2.0, 5.0]))
    rain = tpt._DAY._replace(precip_total=jnp.full(3, 2.0e-3))
    night = tpt._DAY._replace(sw_down=jnp.zeros(3), cos_zenith=jnp.zeros(3), precip_total=jnp.zeros(3))
    step = jax.jit(lambda s, f: step_multilayer_land_with_diagnostics(
        s, f, cfg, 1.0, 1800.0, lat=jnp.asarray([1.1, 0.1, 0.7]), land_params=lp))
    for T, weather in ((293.0, (rain, rain, night, night)), (250.0, (tpt._COLD,) * 3)):
        s, drawn = tpt._start(cfg, T), 0.0
        for f in weather:
            new, _, _, so = step(s, f)
            assert T > 273.0 or not so.soil_unconverged.any()                 # frozen: settled steps
            np.testing.assert_allclose(new.theta_soil[rock], s.theta_soil[rock], rtol=1e-12, err_msg=f"{T} K")
            drawn, s = drawn + jnp.abs(so.LE_canopy).sum(), new
        assert (drawn > 1.0 or T < 273.0) and (s.theta_soil[~rock] > 0.05).all()
