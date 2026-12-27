"""ICON-NH dycore: conservation, rest states, RULE 5 switches, AD.  fp64."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.dynamics.gcm import icon_nh as nh
from legoesm.atmosphere.dynamics.gcm import icon_nh_ic as ic
from legoesm.atmosphere.dynamics.gcm.icon_nh_metrics import (
    ICONVerticalConfig,
    build_icon_metrics,
)
from legoesm.core import operators_icon as op
from legoesm.core.conservation import column_angular_momentum
from legoesm.grids.icon_grid import create_icon_grid

pytestmark = pytest.mark.skipif(not jax.config.read("jax_enable_x64"),
                                reason="fp64 conservation test (JAX_ENABLE_X64=1)")

VC = ICONVerticalConfig(num_levels=20, model_top_height=30000.0, flat_height=16000.0,
                        rayleigh_damping_height=22000.0)


def _mountain(g, h0=2000.0):
    lat, lon = np.asarray(g.cell_lat), np.asarray(g.cell_lon)
    r = np.arccos(np.clip(np.sin(lat) * np.sin(math.pi / 4) + np.cos(lat) * np.cos(math.pi / 4)
                          * np.cos(lon - 1.5 * math.pi), -1, 1))
    return np.where(r < math.pi / 4, 0.5 * h0 * (1 + np.cos(math.pi * r / (math.pi / 4))), 0.0)


@pytest.fixture(scope="module")
def setup():
    g = create_icon_grid(3)
    m_flat = build_icon_metrics(g, VC)
    m_topo = build_icon_metrics(g, VC, topography=_mountain(g))
    return g, m_flat, m_topo


def test_mass_conserved_to_roundoff_over_terrain(setup):
    """Flux-form rho: total mass drift <= 1e-13 over 4 steps of the perturbed
    JW wave over a 2 km mountain (diffusion and divergence damping on)."""
    g, _, m = setup
    st = ic.jablonowski_williamson(g, m, perturbed=True)
    model = nh.ICONNonhydrostaticModel(g, m)
    m0 = float(model.compute_dry_mass(st))
    drift = []
    for _ in range(4):
        st = model.step(st, 900.0)
        drift.append(abs(float(model.compute_dry_mass(st)) / m0 - 1.0))
    assert np.all(np.isfinite(np.asarray(st.vn)))
    assert np.max(drift) < 1e-13, drift
    # the run is not trivially static
    assert float(jnp.max(jnp.abs(st.w))) > 1e-4


def test_surface_mass_flux_is_zero(setup):
    """The implicit rho update has no surface flux although w_sfc = w_concorr != 0:
    sum(area dz (rho_new - rho_expl)) == 0 with a nonzero surface w and a nonzero
    surface rho_ic in the input (ICON never sets rho_ic at the surface)."""
    g, _, m = setup
    nC, K = g.n_cells, m.nlev
    key = jax.random.PRNGKey(3)
    k1, k2, k3 = jax.random.split(key, 3)
    rho = m.rho_ref_mc
    exner = m.exner_ref_mc
    th = m.theta_ref_mc
    wcc = jnp.zeros((nC, K + 1)).at[:, -1].set(jax.random.normal(k1, (nC,)))
    rho_ic = jnp.concatenate([jnp.zeros((nC, 1)), 0.5 * (rho[:, 1:] + rho[:, :-1]),
                              rho[:, -1:]], axis=1)
    th_ic = jnp.concatenate([jnp.zeros((nC, 1)), 0.5 * (th[:, 1:] + th[:, :-1]), th[:, -1:]], 1)
    w_expl = 0.01 * jax.random.normal(k2, (nC, K + 1))
    mass_fl = jnp.zeros((g.n_edges, K))
    w, rho_new, _, _, contr = nh.implicit_solve(
        jnp.zeros((nC, K + 1)), rho, exner, th, exner - m.exner_ref_mc, w_expl, wcc, rho_ic,
        th_ic, mass_fl, mass_fl, g, m, 60.0, jnp.ones(K + 1))
    rho_expl = rho  # zero horizontal flux, contr from w_now = 0 and wcc interior = 0
    dm = jnp.sum(g.cell_area[:, None] * m.ddqz_z_full * (rho_new - rho_expl))
    scale = jnp.sum(g.cell_area[:, None] * m.ddqz_z_full * jnp.abs(rho_new - rho_expl))
    assert float(jnp.abs(w[:, -1] - wcc[:, -1]).max()) == 0.0
    assert float(scale) > 0.0
    # round-off of rho (~1 kg/m^3) against changes of ~1e-6: 4e-13 of the sum
    assert abs(float(dm / scale)) < 1e-12


def test_flat_reference_rest_is_exact(setup):
    """Flat ground, reference atmosphere at rest: stays at rest to round-off."""
    g, m, _ = setup
    st = nh.make_state(jnp.zeros((g.n_edges, m.nlev)), jnp.zeros((g.n_cells, m.nlev + 1)),
                       m.rho_ref_mc, m.exner_ref_mc, m.theta_ref_mc, m)
    model = nh.ICONNonhydrostaticModel(g, m)
    for _ in range(3):
        st = model.step(st, 900.0)
    assert float(jnp.max(jnp.abs(st.vn))) < 1e-12
    assert float(jnp.max(jnp.abs(st.w))) < 1e-12


def test_isothermal_rest_over_mountain(setup):
    """Isothermal (T0 = 300 K, not the reference state) at rest over a 2 km
    mountain, discretely balanced by ICON's adjustment.  Spurious winds after
    6 h are bounded by the measured value (Taylor-hydro pressure gradient +
    truly-horizontal temperature diffusion truncation; ICON is not exactly
    at rest over terrain).  Measured at level 3 / 20 levels: see assert."""
    g, _, m = setup
    st = ic.isothermal_rest(g, m, T0=300.0)
    model = nh.ICONNonhydrostaticModel(g, m)
    for _ in range(24):
        st = model.step(st, 900.0)
    vmax = float(jnp.max(jnp.abs(st.vn)))
    wmax = float(jnp.max(jnp.abs(st.w)))
    assert np.isfinite(vmax)
    assert vmax < 0.5, vmax
    assert wmax < 0.05, wmax


# --------------------------------------------------------------------------- #
# RULE 5 switches
# --------------------------------------------------------------------------- #

def _miura_reference(vn, vt, rho_pr, th_pr, g, m, dt):
    """icon4py _compute_backward_trajectory_from_edge_center +
    _compute_upwind_values_of_rho_and_theta_v_at_edges, literally (numpy)."""
    from legoesm.core import operators_icon as op
    gr = [np.asarray(x) for x in op.grad_green_gauss(rho_pr, g)]
    gt = [np.asarray(x) for x in op.grad_green_gauss(th_pr, g)]
    vn, vt = np.asarray(vn), np.asarray(vt)
    rho_pr, th_pr = np.asarray(rho_pr), np.asarray(th_pr)
    pos = vn >= 0.0
    sel = lambda a: np.where(pos, np.asarray(a)[:, 0:1], np.asarray(a)[:, 1:2])  # noqa: E731
    d1 = -(vn * 0.5 * dt + sel(g.pos_on_tplane_e_x))
    d2 = -(vt * 0.5 * dt + sel(g.pos_on_tplane_e_y))
    b1 = d1 * sel(g.primal_normal_cell_x) + d2 * sel(g.dual_normal_cell_x)
    b2 = d1 * sel(g.primal_normal_cell_y) + d2 * sel(g.dual_normal_cell_y)
    e2c = np.asarray(g.e2c)
    c = np.where(pos, e2c[:, 0:1], e2c[:, 1:2])
    kk = np.arange(vn.shape[1])[None, :]
    rho_e = np.asarray(m.rho_ref_me) + rho_pr[c, kk] + b1 * gr[0][c, kk] + b2 * gr[1][c, kk]
    th_e = np.asarray(m.theta_ref_me) + th_pr[c, kk] + b1 * gt[0][c, kk] + b2 * gt[1][c, kk]
    return rho_e, th_e


def _fields(g, m, seed=0):
    k = jax.random.split(jax.random.PRNGKey(seed), 4)
    vn = 10.0 * jax.random.normal(k[0], (g.n_edges, m.nlev))
    vn = vn.at[:5, :].set(0.0)                         # exact ties
    vt = 10.0 * jax.random.normal(k[1], (g.n_edges, m.nlev))
    rho_pr = 0.01 * jax.random.normal(k[2], (g.n_cells, m.nlev))
    th_pr = jax.random.normal(k[3], (g.n_cells, m.nlev))
    return vn, vt, rho_pr, th_pr


def test_miura_hard_limit_matches_reference(setup):
    g, _, m = setup
    vn, vt, rp, tp = _fields(g, m)
    rho_e, th_e = nh.miura_rho_theta_e(vn, vt, rp, tp, g, m, 60.0, 0.0)
    r_ref, t_ref = _miura_reference(vn, vt, rp, tp, g, m, 60.0)
    np.testing.assert_allclose(rho_e, r_ref, rtol=1e-14, atol=0)
    np.testing.assert_allclose(th_e, t_ref, rtol=1e-14, atol=0)


#: measured max |smooth - hard| (rho_e [kg m-3], theta_v_e [K]) on the
#: `_fields(seed=0)` fixture (level 3, 20 levels, mountain metrics), default
#: upwind_width = 1e-3 m/s.  Only the 101 edges with |vn| < 5e-4 m/s differ (100
#: exact ties vn = 0, where the reference picks cell e2c[0] and the smooth form
#: averages both upwind values; the mass flux rho_e * vn is unaffected there).
MIURA_GAP_MEASURED = [0.014004801255820236, 1.2255722065295913]


def test_miura_default_gap_recorded(setup):
    g, _, m = setup
    vn, vt, rp, tp = _fields(g, m)
    w = nh.ICONNHConfig().upwind_width
    s = nh.miura_rho_theta_e(vn, vt, rp, tp, g, m, 60.0, w)
    h = nh.miura_rho_theta_e(vn, vt, rp, tp, g, m, 60.0, 0.0)
    gap = [float(jnp.max(jnp.abs(a - b))) for a, b in zip(s, h)]
    band = np.abs(np.asarray(vn)) < 0.5 * w
    # outside the smoothing band the default is exactly the reference
    for a, b in zip(s, h):
        np.testing.assert_array_equal(np.asarray(a)[~band], np.asarray(b)[~band])
    rec = MIURA_GAP_MEASURED
    np.testing.assert_allclose(gap, rec, rtol=1e-6, atol=1e-12)


def test_diffusion_limiter_hard_limit_and_gap(setup):
    """Smagorinsky limiter: width 0 == clip(kh - offset, 0, limit) exactly."""
    x = jnp.linspace(-1e-3, 0.2, 2001)
    co = nh.diffusion_coefficients(nh.ICONNHConfig())
    hard = nh._clip(x - co["smag_offset"], 0.0, co["smag_limit"], 0.0)  # noqa: SLF001
    ref = np.minimum(np.maximum(np.asarray(x) - co["smag_offset"], 0.0), co["smag_limit"])
    np.testing.assert_array_equal(np.asarray(hard), ref)
    soft = nh._clip(x - co["smag_offset"], 0.0, co["smag_limit"], 1e-5)  # noqa: SLF001
    assert float(jnp.max(jnp.abs(soft - hard))) <= 1e-5 / 8 + 1e-18


def test_gradient_through_one_step_default(setup):
    """Reverse-mode AD through a full ICON-NH step (smooth defaults) agrees with
    a central finite difference along a random direction."""
    g, m, _ = setup
    st = ic.jablonowski_williamson(g, m, perturbed=True)
    cfg = nh.ICONNHConfig(ndyn_substeps=2)

    def loss(vn):
        new, _ = nh.icon_nh_step(st._replace(vn=vn), 600.0, grid=g, metrics=m, cfg=cfg)
        return jnp.sum(new.vn ** 2) + jnp.sum(new.w ** 2)

    gfun = jax.jit(jax.grad(loss))
    gr = gfun(st.vn)
    d = jax.random.normal(jax.random.PRNGKey(7), st.vn.shape)
    eps = 1e-4
    fd = (loss(st.vn + eps * d) - loss(st.vn - eps * d)) / (2 * eps)
    an = jnp.sum(gr * d)
    assert bool(jnp.all(jnp.isfinite(gr)))
    assert abs(float(an)) > 0.0
    # measured |an/fd - 1| = 2.6e-5 at eps = 1e-4 (FD truncation of the central
    # difference on this nonlinear step; a wrong adjoint is O(1) off)
    assert abs(float(an / fd) - 1.0) < 1e-4


def test_vct_a_cap_branch_without_thick_layers_and_damping_guard(setup):
    from legoesm.atmosphere.dynamics.gcm.icon_nh_metrics import compute_vct_a
    cfg = ICONVerticalConfig(num_levels=100, model_top_height=10000.0,
                             lowest_layer_thickness=100.0, maximal_layer_thickness=1000.0)
    v = compute_vct_a(cfg)                     # icon4py aborts here (empty max)
    assert v[0] == 10000.0 and v[-1] == 0.0
    g, _, _ = setup
    with pytest.raises(ValueError, match="damping"):
        build_icon_metrics(g, VC._replace(rayleigh_damping_height=0.0))


def test_padded_gather_ignores_nonfinite_dummy(setup):
    """Pentagon padding (-1) must not read f[0]."""
    from legoesm.core import operators_icon as op
    g, _, _ = setup
    f = jnp.ones(g.n_edges).at[0].set(jnp.nan)
    pent = np.where((np.asarray(g.v2e) < 0).any(1))[0]
    touches0 = (np.asarray(g.v2e) == 0).any(1)
    rows = [r for r in pent if not touches0[r]]
    zeta = op.curl(f, g)
    assert len(rows) > 0 and np.all(np.isfinite(np.asarray(zeta)[rows]))


def test_cold_pool_hard_limit_and_neutral_when_inactive(setup):
    """Hard limit == icon4py max(kh, max_E2C(enh)) with VP_NEG_HUGE sentinel;
    with no cold pool kh is unchanged at the default widths."""
    g, m, _ = setup
    st = nh.make_state(jnp.zeros((g.n_edges, m.nlev)), jnp.zeros((g.n_cells, m.nlev + 1)),
                       m.rho_ref_mc, m.exner_ref_mc, m.theta_ref_mc, m)
    cfg = nh.ICONNHConfig(conserve_energy=False)
    # no cold pool: theta = reference -> diffusion leaves theta unchanged at rest
    _, _, th, *_ = nh.apply_diffusion(st.vn, st.w, st.theta_v, st.exner, g, m, 900.0, cfg)
    np.testing.assert_array_equal(np.asarray(th), np.asarray(st.theta_v))
    # a 12 K cold cell: hard limit vs literal reference
    th_c = st.theta_v.at[7, -1].add(-12.0)
    hard = cfg._replace(upwind_width=0.0, cfl_width=0.0, smag_width=0.0, coldpool_width=0.0,
                        coldpool_max_width=0.0)
    _, _, th_h, *_ = nh.apply_diffusion(st.vn, st.w, th_c, st.exner, g, m, 900.0, hard)
    tc = np.asarray(th_c)
    tr = np.asarray(m.theta_ref_mc)
    c2e2c, e2c = np.asarray(g.c2e2c), np.asarray(g.e2c)
    dd = (tc - tc[c2e2c].sum(1) / 3) - (tr - tr[c2e2c].sum(1) / 3)
    tref = tr - tr[c2e2c].sum(1) / 3
    cond = ((dd < -5.0) & (tref < 0)) | (dd < -7.5)
    enh = np.where(cond, (-5.0 - dd) * 5e-4, -np.finfo(float).max)
    kh = np.maximum(0.0, np.maximum(enh[e2c[:, 0]], enh[e2c[:, 1]]))   # kh_smag = 0 at rest
    k = np.arange(m.nlev)
    kh = np.where(k[None, :] >= m.nlev - 2, kh, 0.0)
    inv = np.asarray(g.inv_dual_edge_length)[:, None]
    z = np.sum(np.asarray(g.geofac_div)[:, :, None]
               * (kh * inv * (tc[e2c[:, 1]] - tc[e2c[:, 0]]))[np.asarray(g.c2e)], axis=1)
    ref = tc + np.asarray(g.cell_area)[:, None] * z
    steep = np.asarray(m.zd_diffcoef) != 0
    np.testing.assert_allclose(np.asarray(th_h)[~steep], ref[~steep], rtol=1e-14, atol=0)
    assert np.abs(np.asarray(th_h) - tc).max() > 1e-6     # the boost acts


def test_flat_ground_has_zero_terrain_slopes(setup):
    """No spurious contravariant correction on flat ground (ddxt from vertex
    departures, not from c_intp-interpolated heights)."""
    _, m, _ = setup
    assert float(jnp.max(jnp.abs(m.ddxn_z_full))) == 0.0
    assert float(jnp.max(jnp.abs(m.ddxt_z_full))) == 0.0


@pytest.mark.parametrize("width", [0.01, 1e-5])
def test_rule5_switch_primitives(width):
    """Hard limit (width 0) == reference clip / step exactly; smooth default
    deviates only inside the band, by at most width/8 (clip) and is C1 with a
    finite, nonzero gradient through the transition (check_grads)."""
    from jax.test_util import check_grads
    band_pts = jnp.linspace(-2 * width, 2 * width, 801)      # resolves each band
    x = jnp.concatenate([band_pts, jnp.linspace(0.0, 1.0, 1001), 1.0 + band_pts])
    hard = nh._clip(x, 0.0, 1.0, 0.0)  # noqa: SLF001
    np.testing.assert_array_equal(np.asarray(hard), np.clip(np.asarray(x), 0.0, 1.0))
    np.testing.assert_array_equal(np.asarray(nh._step(x - 0.5, 0.0)),  # noqa: SLF001
                                  (np.asarray(x) >= 0.5).astype(float))
    np.testing.assert_array_equal(np.asarray(nh._step(x - 0.5, 0.0, True)),  # noqa: SLF001
                                  (np.asarray(x) > 0.5).astype(float))
    soft = nh._clip(x, 0.0, 1.0, width)  # noqa: SLF001
    gap = np.abs(np.asarray(soft - hard))
    band = (np.abs(np.asarray(x)) < width / 2) | (np.abs(np.asarray(x) - 1.0) < width / 2)
    assert np.all(gap[~band] == 0.0)
    assert gap.max() <= width / 8 * (1 + 1e-12)
    assert gap.max() >= width / 8 * (1 - 1e-6)           # the band was sampled
    xin = jnp.asarray([0.1 * width, 1.0 - 0.1 * width])
    check_grads(lambda y: nh._clip(y, 0.0, 1.0, width), (xin,), order=1, eps=width * 1e-3)  # noqa: SLF001
    check_grads(lambda y: nh._step(y, width), (jnp.asarray([0.1 * width]),), order=1,
                eps=width * 1e-3)  # noqa: SLF001
    assert float(jax.grad(lambda y: nh._step(y, width))(0.1 * width)) > 0.0  # noqa: SLF001


def test_every_step_conserves_total_energy(setup):
    """legoESM addition ``conserve_energy``: a flux-form energy budget per cell
    in the dynamics substeps and in the diffusion, over steep terrain too.
    Reference ICON (flag off) is not closed, so the test is not vacuous."""
    g, _, m = setup
    assert float(jnp.max(m.zd_diffcoef)) > 0.0           # z-level mixing is on
    ref = nh.ICONNHConfig(conserve_energy=False, conserve_momentum=False)
    st = nh.make_state(*(getattr(ic.jablonowski_williamson(g, m, perturbed=True), f)
                         for f in ("vn", "w", "rho", "exner", "theta_v")), m)

    def run(cfg, s):
        model = nh.ICONNonhydrostaticModel(g, m, cfg)
        e0, drift = float(model.compute_total_energy(s)), []
        for _ in range(3):
            s = model.step(s, 900.0)
            drift.append(abs(float(model.compute_total_energy(s)) / e0 - 1.0))
        return s, np.max(drift)                 # np.max: a NaN step fails
    (closed, drift), (icon, open_drift) = run(nh.ICONNHConfig(), st), run(ref, st)
    assert drift < 5e-15
    assert open_drift > 1e-8
    # the heat is the truncation error of the wind equations, cell by cell: a
    # flux of the wrong sign would also cancel in the sum, and blow up here
    dT = np.abs(np.asarray(closed.theta_v * closed.exner - icon.theta_v * icon.exner))
    assert dT.max() < 0.3 and np.sqrt((dT ** 2).mean()) < 0.03, (dT.max(), dT.std())

    def diffuse(cfg):
        vn, w, th, ex, _ = nh.apply_diffusion(st.vn, st.w, st.theta_v, st.exner, g, m, 900.0,
                                           cfg, st.rho)
        out = st._replace(vn=vn, w=w, theta_v=th, exner=ex)
        return abs(float(nh.total_energy(out, g, m)) / float(nh.total_energy(st, g, m)) - 1.0)
    assert diffuse(nh.ICONNHConfig()) < 5e-16
    assert diffuse(ref) > 1e-10
    with pytest.raises(ValueError, match="rho"):
        nh.apply_diffusion(st.vn, st.w, st.theta_v, st.exner, g, m, 900.0, nh.ICONNHConfig())


def test_heating_has_no_bias_in_single_precision():
    """``ratio ** (cv/cp)`` is 1e-8 low on average, at every call; what the
    result cannot hold comes back as the third value."""
    rng, n = np.random.default_rng(0), 200000
    th, ex, dE = (jnp.asarray(x, jnp.float32) for x in (
        rng.uniform(280.0, 600.0, n), rng.uniform(0.3, 1.0, n), 0.01 * rng.standard_normal(n)))
    out = nh.add_heat_at_fixed_density(th, ex, dE)
    assert all(x.dtype == jnp.float32 for x in out)
    th, ex, dE, th1, ex1, owed = (np.asarray(x, float) for x in (th, ex, dE, *out))
    heat = constants.c_vd * th * ex
    short = heat + dE - constants.c_vd * th1 * ex1
    assert abs(np.mean(short / heat)) < 1e-9
    assert np.max(np.abs(short)) > 1e-3 and np.max(np.abs(short - owed)) < 1e-6


def _single(tree):
    return jax.tree.map(
        lambda x: x.astype(jnp.float32) if getattr(x, "dtype", None) == jnp.float64 else x, tree)


def test_single_precision_keeps_the_energy(setup):
    """Without ``heat_lo`` 12 steps gain 4e-8 of the energy, and every later step
    more: the returned heat is below half the last digit of the temperature."""
    g, _, m = setup
    double = lambda t: jax.tree.map(  # noqa: E731
        lambda x: x.astype(jnp.float64) if x.dtype == jnp.float32 else x, t)
    st = _single(ic.jablonowski_williamson(g, m, perturbed=True))
    st = nh.make_state(st.vn, st.w, st.rho, st.exner, st.theta_v, _single(m))
    assert st.heat_lo is not None
    model = nh.ICONNonhydrostaticModel(_single(g), _single(m))

    def drift(s):
        e0 = float(model.compute_total_energy(double(s)))
        for _ in range(12):
            s = model.step(s, 900.0)
        assert s.theta_v.dtype == jnp.float32
        return float(model.compute_total_energy(double(s))) / e0 - 1.0
    kept, lost = drift(st), drift(st._replace(heat_lo=None))
    print("ENERGY", kept, lost)
    assert abs(kept) < 1e-8 < 2e-8 < abs(lost), (kept, lost)


def test_owed_heat_follows_its_mass(setup):
    """``heat_lo`` is per kg: a cell whose density changes in the substep still
    returns ``rho heat_lo`` of the old density (an unscaled 1 kJ/kg: 1e-9)."""
    g, _, m = setup
    st = ic.jablonowski_williamson(g, m, perturbed=True)
    owed = 1e3 * jnp.asarray(np.random.default_rng(3).standard_normal(st.rho.shape))
    st = st._replace(heat_lo=owed)
    model = nh.ICONNonhydrostaticModel(g, m)
    out = model.step(st, 900.0)
    assert float(jnp.max(jnp.abs(out.heat_lo))) < 1e-6      # fp64 holds all of it
    e0, e1 = (float(model.compute_total_energy(s)) for s in (st, out))
    assert abs(e1 / e0 - 1.0) < 2e-15, e1 / e0 - 1.0


def test_diffusion_does_not_round_away_what_is_owed(setup):
    """1e-5 J/kg beside a kinetic energy of hundreds, in fp32."""
    g, _, m = setup
    st = ic.jablonowski_williamson(g, m, perturbed=True)
    vn, w, th, ex, rho = _single((st.vn, st.w, st.theta_v, st.exner, st.rho))

    def heat(owed):
        _, _, th1, ex1, left = nh.apply_diffusion(
            vn, w, th, ex, _single(g), _single(m), 900.0, nh.ICONNHConfig(), rho,
            jnp.full_like(rho, owed))
        assert left.dtype == jnp.float32
        th1, ex1, left = (np.asarray(x, float) for x in (th1, ex1, left))
        return constants.c_vd * th1 * ex1 + left
    windy = np.asarray(nh.cell_kinetic_energy_h(st.vn, g)) > 100.0
    gained = (heat(1e-5) - heat(0.0))[windy]
    assert windy.sum() > 1000 and abs(gained.mean() / 1e-5 - 1.0) < 0.05, gained.mean()


def test_momentum_changes_by_the_mountain_torque_alone(setup):
    """legoESM addition ``conserve_momentum``: over steep terrain the axial
    angular momentum follows the push of the mountain, the total energy stays
    exact; reference ICON (flag off) loses it."""
    g, _, m = setup
    st = ic.jablonowski_williamson(g, m, perturbed=True)
    turn = op.rotation_wind(g)[:, None]

    def momentum(s, absolute=1.0):
        mass = g.cell_area[:, None] * m.ddqz_z_full * s.rho
        return float(column_angular_momentum(
            lambda u: jnp.sum(mass * nh.cell_kinetic_energy_h(u, g), axis=1),
            absolute * s.vn, turn, g.omega * g.radius if absolute else 1.0).sum())
    arm = momentum(st, 0.0)

    def run(on):
        model = nh.ICONNonhydrostaticModel(g, m, nh.ICONNHConfig(conserve_momentum=on))
        s, left, e0 = st, [], float(model.compute_total_energy(st))
        for _ in range(3):
            new = model.step(s, 900.0)
            push = 450.0 * float((nh.mountain_push(s, g, m) + nh.mountain_push(new, g, m)).sum())
            left.append(abs(momentum(new) - momentum(s) - push) / arm)
            s = new
        return np.max(left), abs(float(model.compute_total_energy(s)) / e0 - 1.0), abs(push) / arm
    left, energy, push = run(True)
    assert left < 1e-9 and energy < 5e-15, (left, energy)        # [m/s] of mean wind
    assert run(False)[0] > 1e-5 and push > 1e-5


def test_mountain_push(setup):
    """No torque in total on an isothermal atmosphere at rest; the torque of
    a pressure pattern of known answer, ``dp = P x`` over ``h = H y``:
    ``-P H a 4 pi / 3``; the unit rotation wind has no divergence."""
    g, _, m = setup
    rest = nh.mountain_push(ic.isothermal_rest(g, m), g, m)
    assert float(jnp.abs(rest).max()) > 1e9
    assert abs(float(rest.sum())) < 1e-13 * float(jnp.abs(rest).sum())
    x, y = g.cell_xyz[:, 0], g.cell_xyz[:, 1]
    st = ic.isothermal_rest(g, m)
    level = m._replace(ddqz_z_full=0.0 * m.ddqz_z_full, topography=1e2 * y)
    p = 1e5 + 100.0 * x
    st = st._replace(exner=jnp.broadcast_to(
        ((p / constants.p_ref) ** constants.kappa)[:, None], st.exner.shape))
    np.testing.assert_allclose(float(nh.mountain_push(st, g, level).sum()),
                               -100.0 * 1e2 * g.radius * 4.0 * np.pi / 3.0, rtol=0.02)
    turn = op.rotation_wind(g)
    np.testing.assert_allclose(np.asarray(turn), np.asarray(
        g.primal_normal_v1 * jnp.cos(g.edge_lat)), atol=5e-3)
    assert float(jnp.abs(op.divergence(turn[:, None], g)).max()) * g.radius < 1e-12


def test_diffusion_does_not_drain_a_thin_cell(setup):
    """An exchange takes the harmonic mean of the two heat capacities: a cell
    a million times lighter than its neighbours ends between their
    temperatures, on the z-level mixing of steep slopes too."""
    g, _, m = setup
    st = ic.jablonowski_williamson(g, m, perturbed=True)
    c, k = np.argwhere(np.asarray(m.zd_diffcoef) > 0.0)[0]
    donor = int(g.c2e2c[c, 0])
    level = int(m.zd_vertidx[c, 0, k])
    rho = st.rho.at[donor, level].multiply(1e-6)
    _, _, th, *_ = nh.apply_diffusion(st.vn, st.w, st.theta_v, st.exner, g, m, 900.0,
                                     nh.ICONNHConfig(), rho)
    # what the donor exchanges with: its neighbours at its level, and those
    # whose z-level mixing reads the donor at this level
    around = np.asarray(g.c2e2c[donor])
    theta = np.asarray(st.theta_v)
    lo = np.asarray(m.zd_vertidx)[around]                # (3, 3, nlev)
    reads = ((np.asarray(g.c2e2c)[around] == donor)[..., None]
             & ((lo == level) | (lo == level - 1))
             & (np.asarray(m.zd_diffcoef)[around] > 0.0)[:, None]).any(axis=1)
    assert reads.any()
    near = np.concatenate([theta[around, level], theta[around][reads], theta[donor, [level]]])
    got = float(th[donor, level])
    assert near.min() < got < near.max(), (near.min(), got, near.max())


def test_dcmip31_background_is_constant_n_from_the_specified_surface_temperature():
    """DCMIP 3-1 background (dtheta = 0, u0 = 0): T = G + (T_s - G) exp(N^2 z/g),
    so the lowest level sits near T_eq = 300 K and the Brunt-Vaisala
    frequency is N = 0.01 (planted bug, icon4py-oracle review 2026-12-01:
    T = G T_s / (G + (T_s - G) exp(N^2 z/g)) gave ~1000 K and N ~ 0.0185, a
    63 m/s first-mode front instead of 31.8 m/s)."""
    from legoesm.atmosphere.dynamics.gcm import icon_nh_ic as ic
    g = create_icon_grid(2, radius=constants.R_earth / 125.0, omega=0.0)
    m = build_icon_metrics(g, ICONVerticalConfig(num_levels=20, model_top_height=10000.0,
                                                 lowest_layer_thickness=0.0,
                                                 flat_height=10000.0,
                                                 rayleigh_damping_height=2e4))
    st = ic.dcmip31_gravity_wave(g, m, dtheta=0.0, u0=0.0)
    T = np.asarray(st.theta_v * st.exner)
    z = np.asarray(m.z_mc)
    G = constants.g ** 2 / (0.01 ** 2 * constants.c_pd)
    T_an = G + (300.0 - G) * np.exp(0.01 ** 2 * z / constants.g)
    assert np.abs(T - T_an).max() < 0.5, np.abs(T - T_an).max()
    th = np.asarray(st.theta_v)
    n2 = constants.g * np.diff(np.log(th), axis=1) / np.diff(z, axis=1)
    np.testing.assert_allclose(np.sqrt(n2), 0.01, rtol=2e-3)
