"""ICON TMX on the native ICON-NH state: budgets of the conserving default, ICON's form,
gradients. Terrain, moist, perturbed Jablonowski-Williamson state on the 320-cell grid."""
import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.test_util import check_grads  # noqa: E402

from legoesm.atmosphere.dynamics.gcm import icon_nh_ic as ic  # noqa: E402
from legoesm.atmosphere.dynamics.gcm.icon_nh import cell_kinetic_energy_h, cell_kinetic_energy_w  # noqa: E402
from legoesm.atmosphere.dynamics.gcm.icon_nh_column import tv_factor  # noqa: E402
from legoesm.atmosphere.dynamics.gcm.icon_nh_metrics import ICONVerticalConfig, build_icon_metrics  # noqa: E402
from legoesm.atmosphere.dynamics.gcm.icon_nh_tmx import TmxSurfaceFluxes, tmx_step  # noqa: E402
from legoesm.atmosphere.physics.turbulence import icon_tmx as tmx  # noqa: E402
from legoesm.grids.icon_grid import create_icon_grid  # noqa: E402

NAMES = ("q_v", "q_c", "q_i", "q_r", "q_s", "q_g", "passive")
DT = 600.0
DEFAULT = tmx.IconTmxConfig()
EXACT = tmx.IconTmxConfig(icon_exact=True, **tmx.ICON_TMX_HARD_LIMIT)


@pytest.fixture(scope="module")
def case():
    g = create_icon_grid(2)
    topo = 1500.0 * np.exp(-((np.asarray(g.cell_lat) - 0.6) / 0.4) ** 2) * (1 + np.cos(np.asarray(g.cell_lon))) / 2
    m = build_icon_metrics(g, ICONVerticalConfig(num_levels=12), topography=topo)
    rng = np.random.default_rng(0)
    nat = ic.jablonowski_williamson(g, m, perturbed=True)
    q = jnp.asarray(rng.uniform(0.5, 1.0, nat.rho.shape + (len(NAMES),))
                    * np.array([8e-3, 3e-4, 1e-4, 1e-4, 1e-4, 1e-5, 1e-2])
                    * np.exp(-np.asarray(m.z_mc) / 3000.0)[:, :, None])
    nat = nat._replace(tracers=q, w=nat.w.at[:, 1:-1].add(rng.normal(0.0, 0.3, nat.w[:, 1:-1].shape)),
                       vn=nat.vn + rng.normal(0.0, 1.0, nat.vn.shape))
    n = g.n_cells
    sfc = TmxSurfaceFluxes(shflx=jnp.asarray(rng.uniform(-50.0, 300.0, n)), evap=jnp.asarray(rng.uniform(-2e-5, 1e-4, n)),
                           tau_x=jnp.asarray(rng.normal(0.0, 0.2, n)), tau_y=jnp.asarray(rng.normal(0.0, 0.2, n)))
    return g, m, nat, sfc


def _step(case, cfg, **over):
    g, m, nat, sfc = case
    return tmx_step(over.pop("nat", nat), DT, grid=g, metrics=m, tracer_names=NAMES, cfg=cfg,
                    surface=over.pop("sfc", sfc), **over)


def _masses(case, nat):
    """Global air, water, dry-air and passive-tracer mass, and per-column air mass."""
    g, m, _, _ = case
    air = nat.rho * m.ddqz_z_full
    total = lambda f: float((g.cell_area[:, None] * f).sum())                    # noqa: E731
    water = nat.tracers[:, :, :6].sum(axis=2)
    return total(air), total(air * water), total(air * (1 - water)), total(air * nat.tracers[:, :, 6]), air.sum(axis=1)


def _energy(case, nat):
    """Global ICON moist internal energy plus the model's kinetic energy [J]."""
    g, m, _, _ = case
    T = nat.theta_v * nat.exner / tv_factor(nat.tracers, NAMES)
    q = {k: nat.tracers[:, :, i] for i, k in enumerate(NAMES)}
    u = tmx.internal_energy_tmx(0.0 * T, q["q_r"], q["q_s"], q["q_g"], T, q["q_v"], q["q_c"], q["q_i"])
    k = cell_kinetic_energy_h(nat.vn, g) + cell_kinetic_energy_w(nat.w)
    return float((g.cell_area[:, None] * nat.rho * m.ddqz_z_full * (u + k)).sum())


def test_default_conserves_mass_and_water(case):
    g, _, nat, sfc = case
    new = _step(case, DEFAULT)
    (a0, w0, d0, p0, c0), (a1, w1, d1, p1, c1) = _masses(case, nat), _masses(case, new)
    gain = float((g.cell_area * sfc.evap).sum()) * DT
    assert abs(gain) > 1e-7 * a0                                  # resolved by the checks below
    np.testing.assert_allclose(c1 - c0, sfc.evap * DT, atol=1e-10)     # air: every column
    np.testing.assert_allclose([a1 - a0, w1 - w0], gain, atol=1e-14 * a0)
    np.testing.assert_allclose([d1, p1], [d0, p0], rtol=1e-13)
    # without surface fluxes the interior still mixes vapour, cloud water and ice, and only those
    calm = _step(case, DEFAULT, sfc=TmxSurfaceFluxes(*(0 * x for x in sfc)))
    moved = np.abs(np.asarray(calm.tracers - nat.tracers))[:, :-1].max(axis=(0, 1))
    assert (moved[:3] > 1e-3 * np.asarray(nat.tracers).max(axis=(0, 1))[:3]).all() and (moved[3:] == 0).all(), moved


def test_default_closes_energy(case):
    g, _, nat, sfc = case
    T = (nat.theta_v * nat.exner / tv_factor(nat.tracers, NAMES))[:, -1]
    cvv = tmx.icon_aes_graupel_constants()["cvv"]
    want = DT * float((g.cell_area * (sfc.shflx + sfc.evap * cvv * T)).sum())
    e0 = _energy(case, nat)
    new = _step(case, DEFAULT)
    assert abs(want) > 1e-6 * e0
    np.testing.assert_allclose(_energy(case, new) - e0, want, atol=1e-12 * e0)
    # without the kinetic-energy heat the budget is open
    off = _step(case, DEFAULT._replace(dissipation_factor=0.0))
    assert abs(_energy(case, off) - e0 - want) > 1e-10 * e0


def test_icon_form_keeps_the_air_mass_and_gains_water(case):
    g, _, nat, sfc = case
    new = _step(case, EXACT)
    np.testing.assert_array_equal(new.rho, nat.rho)
    # ICON's columns: vertical mixing alone moves no air, evaporation displaces dry air; its sideways
    # mixing has no thickness, so the global water budget is open over terrain
    gain = float((g.cell_area * sfc.evap).sum()) * DT
    np.testing.assert_allclose(_masses(case, new)[1] - _masses(case, nat)[1], gain, rtol=1e-6)


def test_strong_sideways_mixing_over_terrain_conserves_water_only_in_the_default(case):
    """A large constant viscosity makes the missing thickness of ICON's form show."""
    g, _, nat, sfc = case
    gain = float((g.cell_area * sfc.evap).sum()) * DT
    a0, w0, *_ = _masses(case, nat)
    strong = dict(use_km_const=True, km_const=1.0e4)
    new, icon = (abs(_masses(case, _step(case, c._replace(**strong)))[1] - w0 - gain) for c in (DEFAULT, EXACT))
    assert new < 1e-14 * a0 and icon > 100.0 * 1e-14 * a0, (new / a0, icon / a0)


def test_water_crosses_the_surface_without_momentum(case):
    g, m, nat, sfc = case
    dry = _step(case, DEFAULT, sfc=sfc._replace(evap=0 * sfc.evap))
    wet = _step(case, DEFAULT)
    c = np.asarray(g.c_lin_e)[:, :, None]
    m_dry, m_wet = ((c * np.asarray(n.rho * m.ddqz_z_full)[np.asarray(g.e2c)]).sum(axis=1) for n in (dry, wet))
    p = np.asarray(m_dry * dry.vn)
    assert np.abs(m_wet - m_dry).max() > 1e-3 and np.asarray(sfc.evap).min() < 0 < np.asarray(sfc.evap).max()
    np.testing.assert_allclose(m_wet * np.asarray(wet.vn), p, rtol=0, atol=1e-13 * np.abs(p).max())


def test_surface_drag_slows_the_lowest_layer(case):
    g, m, nat, sfc = case
    calm = sfc._replace(tau_x=0 * sfc.tau_x, tau_y=0 * sfc.tau_y, evap=0 * sfc.evap)
    from legoesm.atmosphere.dynamics.gcm.icon_nh_column import cell_wind
    u, v = (x[:, -1] for x in cell_wind(nat.vn, g))
    drag = calm._replace(tau_x=-0.05 * u, tau_y=-0.05 * v)
    k = [float((g.cell_area * cell_kinetic_energy_h(_step(case, DEFAULT, sfc=s).vn, g)[:, -1]).sum())
         for s in (calm, drag)]
    assert k[1] < k[0]


def test_jit_matches_eager(case):
    new, jitted = _step(case, DEFAULT), jax.jit(lambda n, s: _step(case, DEFAULT, nat=n, sfc=s))(case[2], case[3])
    for f in ("vn", "w", "rho", "exner", "theta_v", "tracers", "exner_pr"):
        a, b = getattr(new, f), getattr(jitted, f)
        np.testing.assert_allclose(b, a, rtol=0, atol=1e-11 * float(jnp.abs(a).max()), err_msg=f)


def test_gradients_at_the_default(case):
    _, _, nat, sfc = case
    scale = {f: 1.0 / float(jnp.abs(getattr(nat, f)).max()) for f in ("vn", "w", "rho", "theta_v")}

    def f(vn, theta, heat, evap, tau):
        n = nat._replace(vn=nat.vn * (1 + vn), theta_v=nat.theta_v * (1 + theta))
        s = sfc._replace(shflx=sfc.shflx * (1 + heat), evap=sfc.evap * (1 + evap), tau_x=sfc.tau_x * (1 + tau))
        new = _step(case, DEFAULT, nat=n, sfc=s)
        return [scale[k] * (getattr(new, k) - getattr(nat, k)) for k in scale]
    f = jax.jit(f)
    x = tuple(jnp.zeros_like(a) for a in (nat.vn, nat.theta_v, sfc.shflx, sfc.evap, sfc.tau_x))
    check_grads(f, x, order=1, modes=("fwd", "rev"), eps=1e-7, atol=1e-5, rtol=1e-3)
    grads = jax.vjp(f, *x)[1]([jnp.ones_like(a) for a in f(*x)])
    assert all(bool(jnp.isfinite(a).all()) and float(jnp.abs(a).max()) > 0 for a in grads)


def test_refuses_a_dry_state(case):
    g, m, nat, sfc = case
    with pytest.raises(ValueError, match="needs a q_v tracer"):
        tmx_step(nat, DT, grid=g, metrics=m, tracer_names=("passive",), cfg=DEFAULT, surface=sfc)
