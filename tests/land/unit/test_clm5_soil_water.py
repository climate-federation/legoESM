"""CLM5's soil water: properties per layer (SoilStateInitTimeConstMod.F90), water that stays
liquid below freezing (SoilTemperatureMod.F90, PhaseChange_beta) and frozen soil whose liquid
water alone moves (SoilWaterMovementMod.F90).  Run with JAX_ENABLE_X64=1."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm import constants
from legoesm.land.clm_surface_map import clm5_soil_hydraulics_config
from legoesm.land.config import MultiLayerLandConfig
from legoesm.land.multilayer_land import ice_drawn_by_evaporation, plant_water_limits, root_zone_beta_soil
from legoesm.land.richards import RichardsConfig, solve_richards
from legoesm.land.soil_grid import CLM5_GRID, SoilGridConfig, make_soil_grid
from legoesm.land.soil_hydraulics import (
    SoilHydraulicsConfig, hydraulic_conductivity, hydraulics_beside_ice, least_liquid, lift_beside_ice, moisture_capacity,
    psi_from_theta, theta_from_psi)
from legoesm.land.soil_thermal import (
    CLM5_FREEZE_CURVE_WIDTH_K, SoilThermalConfig, compute_apparent_heat_capacity, compute_thermal_conductivity,
    invert_soil_layer_enthalpy, liquid_water_content, soil_layer_enthalpy)
from legoesm.thermo import latent_heat_fusion

pytestmark = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="needs JAX_ENABLE_X64=1")

GRID = make_soil_grid(SoilGridConfig(n_layers=10, total_depth=3.0))
TF = constants.T_freeze


def _surface_map(ncol=5, seed=0):
    rng = np.random.default_rng(seed)
    sand = rng.uniform(5.0, 60.0, (ncol, 10))
    return dict(pct_sand_levels=sand, pct_clay_levels=rng.uniform(5.0, 95.0 - sand),
                organic=np.linspace(0.0, 1.0, ncol)[:, None] * np.linspace(140.0, 20.0, 10),
                glacier_frac=np.zeros(ncol))


def level_by_hand(z_interface):
    """The loop of SoilStateInitTimeConstMod.F90 that finds the surface-file level of each layer (0-based)."""
    node = [0.025 * (np.exp(0.5 * (j - 0.5)) - 1.0) for j in range(1, 11)]
    zisoifl = [0.0] + [0.5 * (a + b) for a, b in zip(node[:-1], node[1:])]
    zisoifl.append(node[9] + 0.5 * (node[9] - node[8]))
    out = [0]
    for zisoi in np.asarray(z_interface)[2:]:
        found = [j for j in range(1, 10) if zisoifl[j] <= zisoi < zisoifl[j + 1]]
        out.append(found[0] if found else out[-1])              # no level found: the values of the layer above stay
    return out


def _by_hand(sand, clay, organic, z):
    """One layer as written in SoilStateInitTimeConstMod.F90 (mm, mm/s)."""
    om = min(organic / 130.0, 1.0)
    watsat, bsw = 0.489 - 0.00126 * sand, 2.91 + 0.159 * clay
    sucsat, xksat = 10.0 * 10.0 ** (1.88 - 0.0131 * sand), 0.0070556 * 10.0 ** (-0.884 + 0.0153 * sand)
    om_watsat, om_b = max(0.93 - 0.1 * z / 0.5, 0.83), min(2.7 + 9.3 * z / 0.5, 12.0)
    om_sucsat, om_hksat = min(10.3 - 0.2 * z / 0.5, 10.1), max(0.28 - 0.2799 * z / 0.5, xksat)
    perc = 0.5 ** -0.139 * (om - 0.5) ** 0.139 if om > 0.5 else 0.0
    uncon = (1.0 - om) + (1.0 - perc) * om
    k_uncon = uncon / ((1.0 - om) / xksat + (1.0 - perc) * om / om_hksat) if om < 1.0 else 0.0
    return ((1.0 - om) * watsat + om_watsat * om, (1.0 - om) * bsw + om * om_b,
            -((1.0 - om) * sucsat + om_sucsat * om) / 1000.0,
            (uncon * k_uncon + perc * om * om_hksat) / 1000.0)


def _soil(grid=GRID, **kw):
    return clm5_soil_hydraulics_config(_surface_map(**kw), grid.z_interface, SoilHydraulicsConfig())


def _thermal(soil, **kw):
    return SoilThermalConfig(**{**dict(enable_freeze_thaw=True, supercooled=soil,
                                       freeze_curve_width_K=CLM5_FREEZE_CURVE_WIDTH_K), **kw})


@pytest.mark.parametrize("grid", [GRID, make_soil_grid(CLM5_GRID)], ids=["own layers", "CLM5's layers"])
def test_properties_are_clm5s(grid):
    m, soil, z, edges = _surface_map(), _soil(grid), np.asarray(grid.z_node), grid.z_interface
    level = level_by_hand(edges)
    if len(level) == 25:
        assert level[:12] == [0, 2, 3, 4, 5, 5, 6, 7, 7, 8, 8, 8]
    for c in range(5):
        for k, lev in enumerate(level):
            hand = _by_hand(m["pct_sand_levels"][c, lev], m["pct_clay_levels"][c, lev], m["organic"][c, lev], z[k])
            for name, want in zip(("theta_sat", "b_ch", "psi_sat", "K_sat"), hand):
                np.testing.assert_allclose(getattr(soil, name)[c, k], want, rtol=1e-6, err_msg=f"{name} {c} {k}")
    assert soil.retention_curve == "clapp_hornberger" and soil.theta_r == 0.0
    ice_sheet = clm5_soil_hydraulics_config({**m, "glacier_frac": np.ones(5)}, edges, SoilHydraulicsConfig())
    np.testing.assert_allclose(ice_sheet.theta_sat, 0.489 - 0.00126 * m["pct_sand_levels"][:, level], rtol=1e-12)
    with pytest.raises(ValueError, match="needs ORGANIC"):
        clm5_soil_hydraulics_config({**m, "organic": None}, edges, SoilHydraulicsConfig())


CASES = [(c, share, below) for c in (0, 2, 4) for share in (0.5, 1.0) for below in (-0.2, 0.1, 0.5, 2.0, 10.0)]
SOIL = SoilHydraulicsConfig(
    retention_curve="clapp_hornberger", theta_r=0.0, theta_sat=jnp.array([[0.45], [0.0], [0.65], [0.0], [0.9]]),
    b_ch=jnp.array([[6.0], [1.0], [4.5], [1.0], [2.9]]), psi_sat=jnp.array([[-0.2], [-1.0], [-0.1], [-1.0], [-0.0101]]))


def _liquid_share(c, share, below, **kw):
    pores = SOIL.theta_sat[c, 0]
    one = SOIL._replace(theta_sat=pores, b_ch=SOIL.b_ch[c, 0], psi_sat=SOIL.psi_sat[c, 0])
    return float(liquid_water_content(jnp.array(TF - below), share * pores, _thermal(one, **kw))[0] / pores)


def _clm5_share(c, share, below):
    if below <= 0.0:
        return share                                        # CLM5 freezes nothing above T_freeze
    suction = latent_heat_fusion(TF) * below / (constants.g * (TF - below))
    return min(share, float((suction / -SOIL.psi_sat[c, 0]) ** (-1.0 / SOIL.b_ch[c, 0])))


def test_hard_limit_is_clm5s_supercooled_water():
    for case in CASES:
        got = _liquid_share(*case, freeze_curve_width_K=1e-4, supercooled_min_rel_width=0.0)
        np.testing.assert_allclose(got, _clm5_share(*case), rtol=2e-5, err_msg=str(case))   # 1e-6 K of 0.1 K


# default minus CLM5, share of the pores, in the order of CASES (KNOWN DIFFERENCE)
RECORDED_GAPS = (0.0, -0.0122901232, 4.84884722e-06, -2.53733235e-08, -3.86139962e-09,
                 -1.21028982e-06, 0.0548216175, 2.75477816e-05, -2.53733235e-08, -3.86139959e-09,
                 0.0, 0.0147134161, 1.14901256e-05, -1.95107266e-08, -2.71073212e-09,
                 -0.000719454424, 0.0743148771, 3.41890599e-05, -1.95107266e-08, -2.71073212e-09,
                 -0.00117381627, 0.0477720703, 2.03499386e-05, -5.25934642e-09, -5.97658142e-10,
                 -0.0101669212, 0.107373531, 4.30488729e-05, -5.25934642e-09, -5.97658142e-10)


def test_smooth_default_keeps_its_recorded_gaps():
    gaps = [_liquid_share(*case) - _clm5_share(*case) for case in CASES]
    print("RECORDED_GAPS =", tuple(float(f"{g:.9g}") for g in gaps))
    np.testing.assert_allclose(gaps, RECORDED_GAPS, rtol=1e-6, atol=1e-9)


def test_liquid_water_rises_with_temperature_and_has_the_derivative_it_reports():
    soil = _soil()
    th = _thermal(soil)
    T = jnp.linspace(TF - 40.0, TF + 5.0, 400)[:, None]
    for c in range(5):
        one = jax.tree.map(lambda x: x[c:c + 1, 3:4] if jnp.ndim(x) == 2 else x, th)
        liq, slope = liquid_water_content(T, 0.7 * one.supercooled.theta_sat, one)
        assert np.all(np.asarray(slope) >= 0.0) and np.all(np.diff(np.asarray(liq)[:, 0]) >= -1e-15)
        assert np.all((np.asarray(liq) > 0.0) & (np.asarray(liq) <= 0.7 * float(one.supercooled.theta_sat[0, 0]) + 1e-15))
        f = lambda t: liquid_water_content(t, 0.7 * one.supercooled.theta_sat, one)[0].sum()  # noqa: B023,E731
        check_grads(f, (jnp.array([[TF - 0.7]]),), order=2, rtol=1e-4)
        h = 1e-4
        up, dn = (liquid_water_content(T + s, 0.7 * one.supercooled.theta_sat, one)[0] for s in (h, -h))
        np.testing.assert_allclose(slope, (up - dn) / (2 * h), rtol=1e-4, atol=1e-7)


def test_enthalpy_belongs_to_the_heat_capacity_and_inverts():
    """d(enthalpy)/dT is the apparent heat capacity, and the inversion returns the temperature."""
    soil = _soil()
    th = _thermal(soil)
    rng = np.random.default_rng(1)
    theta = jnp.asarray(rng.uniform(0.2, 1.0, soil.theta_sat.shape)) * soil.theta_sat
    for spread in (0.5, 5.0, 40.0):
        T = TF + jnp.asarray(rng.uniform(-spread, 0.3 * spread, theta.shape))
        E = soil_layer_enthalpy(T, theta, GRID.dz, soil, th)
        slope = jax.jvp(lambda t: soil_layer_enthalpy(t, theta, GRID.dz, soil, th), (T,), (jnp.ones_like(T),))[1]
        np.testing.assert_allclose(slope, compute_apparent_heat_capacity(T, theta, soil, th) * GRID.dz, rtol=1e-12)
        np.testing.assert_allclose(invert_soil_layer_enthalpy(E, T + 3.0, theta, GRID.dz, soil, th), T, atol=1e-9)


def test_frozen_soil_conducts_heat_by_its_own_share_of_ice():
    """SoilTemperatureMod.F90:686-697 with the supercooled water of the soil's real water."""
    soil = _soil()
    th = _thermal(soil, scheme="clm5", organic_frac=0.0, freeze_curve_width_K=1e-3,
                  supercooled_min_rel_width=0.0, kersten_smoothing_width=0.0)
    for share in (0.15, 0.6, 1.0):
        theta = share * soil.theta_sat
        k = compute_thermal_conductivity(theta, soil, th, jnp.full(theta.shape, TF - 2.0))
        suction = latent_heat_fusion(TF) * 2.0 / (constants.g * (TF - 2.0))
        liquid = np.minimum(1.0, np.asarray((suction / -soil.psi_sat) ** (-1.0 / soil.b_ch)) / share)
        pores = np.asarray(soil.theta_sat)
        rho_b = 2700.0 * (1.0 - pores)
        dry = (0.135 * rho_b + 64.7) / (2700.0 - 0.947 * rho_b)
        wet = th.k_solid ** (1.0 - pores) * 0.57 ** (liquid * pores) * 2.29 ** ((1.0 - liquid) * pores)
        np.testing.assert_allclose(k, share * wet + (1.0 - share) * dry, rtol=5e-3)


def _by_ice(soil, share_ice=0.6, share_liquid=0.2):
    ice, liquid = share_ice * soil.theta_sat, share_liquid * soil.theta_sat
    return ice, liquid, hydraulics_beside_ice(soil, ice, 0.0)


def test_liquid_beside_ice_keeps_the_curves_of_all_pores():
    """compute_hydraulic_properties: suction and conductivity from the liquid's share of ALL pores,
    their slope, and no more liquid than the ice leaves room for; what liquid holds at -1e5 m
    and 1 % of the soil stay open."""
    soil = _soil()
    ice, liquid, beside = _by_ice(soil)
    share = np.asarray(liquid / soil.theta_sat)
    psi = psi_from_theta(liquid, beside)
    np.testing.assert_allclose(psi, soil.psi_sat * share ** -np.asarray(soil.b_ch), rtol=1e-12)
    np.testing.assert_allclose(theta_from_psi(psi, beside), liquid, rtol=1e-12)
    np.testing.assert_allclose(hydraulic_conductivity(psi, liquid, beside),
                               soil.K_sat * share ** (2.0 * np.asarray(soil.b_ch) + 3.0), rtol=1e-12)
    np.testing.assert_allclose(moisture_capacity(psi, liquid, beside), -liquid / (soil.b_ch * psi), rtol=1e-12)
    least = jnp.maximum(theta_from_psi(jnp.asarray(-1e5), soil), 0.01)
    np.testing.assert_allclose(beside.theta_sat, jnp.maximum(soil.theta_sat - ice, least), rtol=1e-12)
    full = hydraulics_beside_ice(soil, 1.09 * soil.theta_sat, 0.0)
    np.testing.assert_allclose(full.theta_sat, least, rtol=1e-12)
    np.testing.assert_allclose(theta_from_psi(jnp.asarray(0.0), full), full.theta_sat, rtol=1e-2)        # no store in tension
    dry = hydraulics_beside_ice(soil, 0.0, 0.0)
    for k in ("theta_sat", "psi_sat", "K_sat", "b_ch", "S_s"):
        np.testing.assert_allclose(getattr(dry, k), jnp.broadcast_to(getattr(soil, k), dry.theta_sat.shape), rtol=1e-12)
    with pytest.raises(ValueError, match="clapp_hornberger"):
        hydraulics_beside_ice(SoilHydraulicsConfig(retention_curve="van_genuchten"), 0.0, 0.0)


@pytest.mark.parametrize("between", ["geometric", "mean_wetness"])
def test_flux_between_a_frozen_and_a_thawed_layer(between):
    """A twentieth of a second: what crosses each interface is K (d psi / dz + 1), K of CLM5 (SoilWaterMovementMod:
    upper layer's, at the mean of both liquid shares, with 10^(-6 mean ice share)) or the geometric mean."""
    soil = _soil()
    k = jnp.arange(10)
    ice = jnp.where(k < 3, 0.5, 0.0) * soil.theta_sat
    liquid = jnp.where(k < 3, 0.35, 0.7) * soil.theta_sat
    beside = hydraulics_beside_ice(soil, ice, 0.1)
    psi, log_imp, dt = psi_from_theta(liquid, beside), -6.0 * np.log(10.0) * ice / soil.theta_sat, 0.05
    cfg = RichardsConfig(interface_conductivity=between, bottom_bc="zero_flux", theta_tol=1e-15, max_iter=60)
    out = solve_richards(psi, liquid, GRID, soil, cfg, jnp.zeros(5), jnp.zeros_like(liquid), dt,
                         log_impedance=log_imp, ice_volume=ice)
    down = -np.cumsum(np.asarray(out.theta_new - liquid) * GRID.dz, 1)[:, :-1] / dt                     # m/s through each interface
    share = np.asarray(liquid / soil.theta_sat)
    b, imp = np.asarray(soil.b_ch), np.exp(0.5 * np.asarray(log_imp[:, :-1] + log_imp[:, 1:]))
    if between == "mean_wetness":
        K = np.asarray(soil.K_sat)[:, :-1] * (0.5 * (share[:, :-1] + share[:, 1:])) ** (2.0 * b[:, :-1] + 3.0)
    else:
        node = np.asarray(soil.K_sat) * share ** (2.0 * b + 3.0)
        K = np.sqrt(node[:, :-1] * node[:, 1:])
    want = K * imp * (np.asarray(psi[:, :-1] - psi[:, 1:]) / np.asarray(GRID.dz_interface) + 1.0)
    np.testing.assert_allclose(down, want, rtol=5e-3, atol=1e-12)
    assert (want[:, 2] < -1e-9).all() and out.converged.all()                                           # up, into the frozen soil


@pytest.mark.parametrize("between", ["geometric", "mean_wetness"])
def test_freezing_soil_draws_water_from_below(between):
    """Ten days, top 9 cm at -1 C beside thawed soil, closed below: the frozen layers gain, the ones
    below lose as much."""
    soil = _soil()
    thermal = _thermal(soil)
    T = jnp.broadcast_to(jnp.where(GRID.z_node < 0.09, TF - 1.0, TF + 2.0), soil.theta_sat.shape)
    start = theta = 0.6 * soil.theta_sat
    cfg = RichardsConfig(interface_conductivity=between, bottom_bc="zero_flux")

    @jax.jit
    def step(theta):
        liquid = liquid_water_content(T, theta, thermal)[0]
        ice = theta - liquid
        out = solve_richards(psi_from_theta(liquid, hydraulics_beside_ice(soil, ice, 0.1)), liquid, GRID, soil, cfg,
                             jnp.zeros(5), jnp.zeros_like(theta), 1800.0, ice_volume=ice,
                             log_impedance=-6.0 * np.log(10.0) * ice / soil.theta_sat)
        return theta - liquid + out.theta_new, out.converged

    for _ in range(480):
        theta, converged = step(theta)
        assert converged.all()
    gain = np.asarray((theta - start) * GRID.dz) * 1000.0                                               # kg/m2
    frozen = np.asarray(GRID.z_node) < 0.09
    np.testing.assert_allclose(gain.sum(1), 0.0, atol=1e-8)
    assert (gain[:, frozen].sum(1) > 0.1).all(), gain


def test_soil_nearly_full_of_ice_takes_melt_water_without_circling():
    """Melt water on 300 columns that are full or nearly so.  When the ice counted 9 % more than its
    water it pushed liquid out, which seeped back in every iteration: half of the columns at -1 C
    never settled."""
    rng = np.random.default_rng(3)
    n = 300
    soil, thermal = _soil(ncol=n), SoilThermalConfig(enable_freeze_thaw=True)
    T = jnp.asarray(TF + rng.uniform(-2.0, 0.5, (n, 1)) + rng.uniform(-0.2, 0.2, (n, 10)))
    theta = soil.theta_sat * jnp.asarray(rng.uniform(0.8, 1.0, (n, 10)))
    liquid = liquid_water_content(T, theta, thermal._replace(supercooled=soil))[0]
    ice = theta - liquid
    solve = lambda iterations, tolerance: solve_richards(                      # noqa: E731
        psi_from_theta(liquid, hydraulics_beside_ice(soil, ice, 0.1)), liquid, GRID, soil,
        RichardsConfig(interface_conductivity="mean_wetness", max_iter=iterations, theta_tol=tolerance, pond_max=jnp.inf),
        jnp.full(n, 5e-8), jnp.zeros_like(theta), 1800.0, surface_water=jnp.zeros(n), ice_volume=ice,
        log_impedance=-6.0 * np.log(10.0) * ice / soil.theta_sat)
    out, exact = solve(30, 1e-6), solve(400, 1e-11)
    gained = ((out.theta_new - liquid) * GRID.dz).sum(1) + out.surface_water
    np.testing.assert_allclose(gained, 1800.0 * (5e-8 - out.runoff_subsurface / constants.rho_water), atol=1e-12)
    # What counts as settled is the solution, not a state that the limits hold still: the same with
    # 400 iterations to 1e-11, and Darcy's flux written out by hand carries what the layers gained.
    # Of 2400 columns (8 sets of soils) 4 miss the tolerance of 1e-6 in 30 iterations, by 4e-6 at most.
    assert (~out.converged).sum() <= 1 and exact.converged.all()
    assert jnp.abs(out.theta_new - exact.theta_new).max() < 5e-6
    mean = lambda x: 0.5 * (x[:, :-1] + x[:, 1:])                                    # noqa: E731
    filled = mean(out.theta_new / soil.theta_sat)
    frozen = mean(ice / soil.theta_sat)
    K = soil.K_sat[:, :-1] * filled ** (2.0 * soil.b_ch[:, :-1] + 3.0) * 10.0 ** (-6.0 * frozen)
    K = jnp.minimum(K, 0.9 * jnp.minimum(GRID.dz[:-1], GRID.dz[1:]) / 1800.0)
    darcy = K * ((out.psi_new[:, :-1] - out.psi_new[:, 1:]) / GRID.dz_interface + 1.0)
    passed = 5e-8 - (out.surface_water[:, None] + jnp.cumsum((out.theta_new - liquid) * GRID.dz, 1))[:, :-1] / 1800.0
    open_pores = hydraulics_beside_ice(soil, ice, 0.1).theta_sat
    free = (out.theta_new < open_pores * (1.0 - 1e-9)).all(1)            # no layer brim-full
    assert free.sum() > 200 and jnp.abs(darcy - passed)[free].max() * 1.8e6 < 1e-4      # mm in the step


def test_dry_layers_count_as_one_percent_full_before_the_mean():
    """CLM5 floors the filled share of each LAYER (s2), then averages (s1): 0.5 % and 2 % full give
    the conductivity of (1 % + 2 %) / 2; the floor on their mean, 1.25 %, would give a fifth of it."""
    soil = SoilHydraulicsConfig(retention_curve="clapp_hornberger", theta_r=0.0, theta_sat=0.45, psi_sat=-0.1, b_ch=3.0, K_sat=0.1)
    theta = 0.45 * jnp.full((1, 10), 0.02).at[:, 4].set(0.005)
    psi = psi_from_theta(theta, soil)
    out = solve_richards(psi, theta, GRID, soil, RichardsConfig(interface_conductivity="mean_wetness", bottom_bc="zero_flux"),
                         jnp.zeros(1), jnp.zeros_like(theta), 100.0)
    down = 0.1 * 0.015 ** 9.0 * ((psi[0, 3] - psi[0, 4]) / GRID.dz_interface[3] + 1.0)
    np.testing.assert_allclose(jnp.sum((theta - out.theta_new)[0, :4] * GRID.dz[:4]), 100.0 * down, rtol=1e-3)


@pytest.mark.parametrize("smoothing", [0.0, 0.1])
def test_full_frozen_soil_takes_in_no_more_than_its_pores(smoothing):
    """Two days of melt water on nearly full ground at -1 C: freezing makes no new room, step after
    step (up to the elastic 3e-5 of the pores under the weight of the water)."""
    soil, thermal = _soil(), SoilThermalConfig(enable_freeze_thaw=True)
    thermal = thermal._replace(supercooled=soil)
    T, start = jnp.full((5, 10), TF - 1.0), 0.97 * soil.theta_sat

    def step(theta, _):
        liquid = liquid_water_content(T, theta, thermal)[0]
        ice = theta - liquid
        out = solve_richards(
            psi_from_theta(liquid, hydraulics_beside_ice(soil, ice, smoothing)), liquid, GRID, soil,
            RichardsConfig(interface_conductivity="mean_wetness", bottom_bc="zero_flux", pond_max=0.0, ice_smoothing=smoothing),
            jnp.full(5, 5e-8), jnp.zeros_like(theta), 100.0, surface_water=jnp.zeros(5), ice_volume=ice)
        return theta - liquid + out.theta_new, None

    end = jax.jit(lambda x: jax.lax.scan(step, x, None, length=1728)[0])(start)
    assert (end <= soil.theta_sat * (1.0 + 1e-4)).all() and (((end - start) * GRID.dz).sum(1) > 5e-4).all()


def test_evaporation_takes_ice_in_its_share():
    water, liquid, drawn = jnp.array([0.4, 0.4, 0.2]), jnp.array([0.1, 0.1, 0.2]), jnp.array([0.02, -0.02, 0.02])
    for smoothing in (0.0, 0.1):                                              # the band is 1e-4 of the water
        np.testing.assert_allclose(ice_drawn_by_evaporation(water, liquid, drawn, smoothing), [0.015, 0.0, 0.0], atol=1e-17)
    assert ice_drawn_by_evaporation(0.4, 0.1, 9.0, 0.1) == 0.4 - 0.1          # never more than there is


def test_plants_limits_are_per_layer_at_the_same_suctions():
    soil = _soil()
    cfg = MultiLayerLandConfig(hydraulics=soil, plant_water_limits="suction")
    wp, fc = plant_water_limits(None, cfg)
    assert plant_water_limits(None, cfg._replace(plant_water_limits="volumetric")) == (cfg.theta_wp, cfg.theta_fc)
    with pytest.raises(ValueError, match="Unknown plant_water_limits"):
        plant_water_limits(None, cfg._replace(plant_water_limits="tuned"))
    assert wp.shape == fc.shape == (5, 10) and np.all(np.asarray(fc) > np.asarray(wp))
    np.testing.assert_allclose(wp, theta_from_psi(jnp.asarray(-150.0), soil), rtol=1e-3)
    root = jnp.full((5, 10), 0.1)
    dry, wet = (root_zone_beta_soil(x, root, wp, fc, 0.0, spatial=True)[0] for x in (wp, fc))
    np.testing.assert_allclose((dry, wet), (np.zeros(5), np.ones(5)), atol=1e-12)
    flat = root_zone_beta_soil(fc, root, wp[:, 0], fc[:, 0], 0.0, spatial=True)
    np.testing.assert_array_equal(flat[1], root_zone_beta_soil(
        fc, root, jnp.broadcast_to(wp[:, :1], (5, 10)), jnp.broadcast_to(fc[:, :1], (5, 10)), 0.0, spatial=True)[1])


def _icy_columns(n=60, seed=5):
    """Columns with some layers full or nearly so, a random part of their water frozen."""
    rng, soil = np.random.default_rng(seed), _soil(ncol=n, seed=seed)
    pores = np.asarray(soil.theta_sat)
    water = pores * np.where(rng.random(pores.shape) < 0.8, rng.uniform(0.97, 1.0, pores.shape), rng.uniform(0.5, 1.0, pores.shape))
    liquid = np.minimum(water, np.maximum(least_liquid(soil), water * rng.uniform(0.1, 1.1, pores.shape)))
    return soil, jnp.asarray(liquid), jnp.asarray((water - liquid) * constants.rho_water / constants.rho_ice)


def test_liquid_beside_expanding_ice_is_lifted_as_in_clm5():
    """SoilHydrologyMod.F90, LateralFlowPowerLaw, "excess water above saturation", line by line (hard
    limit), water kept; the smooth default's difference on the ground per column, stored."""
    soil, liquid, ice = _icy_columns()
    dz, pores = np.asarray(GRID.dz) * 1e3, np.asarray(soil.theta_sat)
    held = np.array(liquid) * dz                                                      # mm
    least = np.maximum(0.01, least_liquid(soil))           # known difference: what cannot freeze stays
    ground = np.zeros(60)
    for c in range(60):
        eff = np.maximum(least[c], pores[c] - np.minimum(pores[c], np.asarray(ice[c]))) * dz
        for j in range(9, 0, -1):
            xsi = max(held[c, j] - eff[j], 0.0)
            held[c, j] = min(eff[j], held[c, j])
            held[c, j - 1] += xsi
        full = max(least[c, 0] * dz[0], pores[c, 0] * dz[0] - float(ice[c, 0]) * dz[0] * constants.rho_ice / constants.rho_water)
        ground[c] = max(held[c, 0] - full, 0.0)            # xs1: the top layer's ice by its mass, h2osoi_ice
        held[c, 0] -= ground[c]
    out, onto = lift_beside_ice(liquid, ice, soil, GRID.dz, 0.0)
    np.testing.assert_allclose(out * dz, held, atol=1e-10)
    np.testing.assert_allclose(onto * 1e3, ground, atol=1e-10)
    assert (ground > 1.0).sum() > 20 and (ground == 0.0).sum() == 4
    smooth, up = lift_beside_ice(liquid, ice, soil, GRID.dz, 0.1)
    np.testing.assert_allclose((smooth * dz).sum(1) + up * 1e3, (np.asarray(liquid) * dz).sum(1), rtol=1e-13)
    gap = np.asarray(up) * 1e3 - ground
    stored = {1: -0.00100805744, 5: -0.00890796355, 15: -0.00473505179, 16: -0.0100686095, 18: -0.0128417764,
              20: -0.0118564994, 21: -0.489913444, 22: -8.95683371e-05, 23: -0.595479268, 25: -0.108697233,
              30: -0.0210429981, 31: -0.00479060533, 32: -0.0168209204, 38: -5.2514169, 46: -0.309351609,
              56: -0.071793529}                                                           # mm; mean lift 7.2
    np.testing.assert_allclose(gap[list(stored)], list(stored.values()), rtol=1e-6, atol=1e-12)
    assert np.abs(np.delete(gap, list(stored))).max() < 1e-12


def test_nothing_is_lifted_without_ice_and_the_lift_has_a_slope():
    soil, liquid, ice = _icy_columns()
    full = soil.theta_sat
    out, onto = lift_beside_ice(full, jnp.zeros_like(full), soil, GRID.dz, 0.1)
    np.testing.assert_array_equal(out, full)
    np.testing.assert_array_equal(onto, 0.0)
    f = lambda x, i: jnp.sum(lift_beside_ice(x, i, soil, GRID.dz, 0.1)[1]) * 10.0
    check_grads(f, (liquid, ice), order=1, modes=("rev",), eps=1e-7, atol=1e-3, rtol=1e-3)
    assert (jnp.abs(jax.grad(f)(liquid, ice)).sum(1) > 0).mean() > 0.3
