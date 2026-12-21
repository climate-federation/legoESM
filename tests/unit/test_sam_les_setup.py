"""Direct checks of the SAM deck setup against the Fortran formulas."""
import importlib
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import jax
import jax.numpy as jnp
from jax.test_util import check_grads
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.dynamics.les import spectral_les_plane as sl
from legoesm.atmosphere.physics.radiation.simple_lw import (
    SimpleLWConfig,
    simple_lw_temperature_tendency,
)


_ROOT = Path(__file__).resolve().parents[2]
_DECKS = _ROOT / "data" / "les_cases"
_DTYPE = jnp.float64


@pytest.fixture
def drivers(monkeypatch):
    monkeypatch.syspath_prepend(str(_ROOT / "scripts" / "run"))
    return SimpleNamespace(
        bomex=importlib.import_module("run_bomex_les"),
        dycoms=importlib.import_module("run_dycoms_les"),
        rico=importlib.import_module("run_rico_les"),
        setup=importlib.import_module("sam_les_setup"),
    )


def _args(monkeypatch, driver, deck, *flags):
    monkeypatch.setattr(sys, "argv", [
        driver.__name__, "--case-dir", str(_DECKS / deck),
        "--nx", "4", "--ny", "4", *flags,
    ])
    return driver.parse_args()


@pytest.mark.parametrize("nz,dz", [(75, 40.0), (100, 25.0)], ids=["bomex", "astex"])
def test_sam_sponge_rates(drivers, nz, dz):
    z = (np.arange(nz) + 0.5) * dz
    n_damp = 0
    for k in range(nz - 1, -1, -1):
        if z[-1] - z[k] < 0.3 * z[-1]:
            n_damp = nz - k
    base = nz - 1 - n_damp
    expected = np.zeros(nz)
    for k in range(nz - 1, base - 1, -1):
        expected[k] = 1 / (60 * 30 ** ((z[-1] - z[k]) / (z[-1] - z[base])))
    rc, rf = drivers.setup.sam_sponge_rates(jnp.asarray(z))
    np.testing.assert_allclose(rc, expected, rtol=1e-14, atol=0)
    np.testing.assert_array_equal(rf[:-1], rc)
    np.testing.assert_array_equal(rc[:base], 0)
    assert rf[-1] == 0


def test_sam_sponge_rejects_base_below_grid(drivers):
    z = jnp.array([80.0, 90.0, 100.0])
    with pytest.raises(ValueError, match="SAM sponge base.*lowest level"):
        drivers.setup.sam_sponge_rates(z)


def test_sam_subsidence_local_upwind(drivers):
    dt, dz = 2.0, 10.0
    w_ls = jnp.array([-0.2, -0.3, 0.2, -0.4, -0.5])
    exner = jnp.linspace(1.0, 0.85, 5)
    # The columns have opposite gradients. A slab-mean stencil misses both.
    f = jnp.array([[[0., 2., 3., 7., 10.], [5., 4., 2., -1., -3.]]])
    theta_l = 290.0 + f
    q_t = 0.01 + 1e-4 * f ** 2
    q_c = 1e-5 * (6.0 + f)
    lv_cp_pi = constants.L_v / (constants.c_pd * exner)
    extra = jnp.stack([1e-5 * i * (4.0 + f) for i in range(1, 9)], axis=-1)
    tr = jnp.concatenate([(q_t - q_c)[..., None], q_c[..., None], extra], axis=-1)
    state = sl.SpectralLESState(
        u=2 * f, v=-f, theta=theta_l + lv_cp_pi * q_c, tracers=tr,
        w=None, rhs_u_prev=None, rhs_v_prev=None, rhs_w_prev=None,
    )
    step = jax.jit(drivers.setup.sam_subsidence_step)
    out = step(state, dt, w_ls, dz, exner)

    def expected(field):
        delta = np.zeros_like(field)
        delta[..., 1] = 0.3 * (field[..., 2] - field[..., 1]) / dz
        delta[..., 2] = -0.2 * (field[..., 2] - field[..., 1]) / dz
        delta[..., 3] = 0.4 * (field[..., 4] - field[..., 3]) / dz
        return field + dt * delta

    np.testing.assert_allclose(out.u, expected(state.u), rtol=0, atol=1e-14)
    np.testing.assert_allclose(out.v, expected(state.v), rtol=0, atol=1e-14)
    np.testing.assert_allclose(out.theta - lv_cp_pi * out.tracers[..., 1],
                               expected(theta_l), rtol=0, atol=1e-12)
    np.testing.assert_allclose(out.tracers[..., :2].sum(-1), expected(q_t),
                               rtol=0, atol=1e-16)
    np.testing.assert_allclose(out.tracers[..., 1], expected(q_c), rtol=0, atol=1e-16)
    for i in range(2, tr.shape[-1]):
        np.testing.assert_allclose(out.tracers[..., i], expected(tr[..., i]),
                                   rtol=0, atol=1e-16, err_msg=f"tracer slot {i}")
    for field in ("u", "v", "theta"):
        np.testing.assert_array_equal(getattr(out, field)[..., [0, -1]],
                                      getattr(state, field)[..., [0, -1]])
    np.testing.assert_array_equal(out.tracers[..., [0, -1], :], tr[..., [0, -1], :])
    dry = state._replace(theta=theta_l, tracers=tr.at[..., 0].set(q_t).at[..., 1].set(0))
    out_dry = step(dry, dt, w_ls, dz, exner)
    np.testing.assert_allclose(out_dry.theta, expected(theta_l), rtol=0, atol=1e-12)


def test_sam_upper_boundary_relaxes_top_two_to_time_interpolated_sounding(drivers,
                                                                           tmp_path):
    snd = tmp_path / "snd"
    snd.write_text(
        "z p tp q u v\n"
        "0., 3, 1000. day,levels,pres0\n"
        "0 -999 280 6 0 0\n100 -999 290 8 0 0\n200 -999 300 10 0 0\n"
        "4., 3, 1000. day,levels,pres0\n"
        "0 -999 300 10 0 0\n125 -999 310 15 0 0\n250 -999 320 20 0 0\n")
    z_c = jnp.array([25., 75., 125., 175.])
    exner = jnp.array([1., 0.99, 0.98, 0.97])
    days, profiles = drivers.bomex.read_sam_snd_series(snd)
    # Build each profile separately to exercise the operator's interpolation.
    targets = [
        drivers.setup.upper_boundary_sounding(days[k:k + 1], (profile,), z_c, exner, _DTYPE)[1][0]
        for k, profile in enumerate(profiles)
    ]
    sounding = jnp.asarray(days, _DTYPE), jnp.stack(targets)
    theta = jnp.array([[[285., 289., 291., 292.], [290., 294., 299., 311.]]])
    tracers = jnp.broadcast_to(jnp.array([0.01, 0.001, 0.0001, 25.]), (*theta.shape, 4))
    state = sl.SpectralLESState(
        theta=theta, tracers=tracers, u=theta, v=-theta,
        w=jnp.zeros((1, 2, 5)), rhs_u_prev=None, rhs_v_prev=None, rhs_w_prev=None)
    dt, time_s = 18., jnp.asarray(86400.)
    coef = dt / 3600.
    # day0 + elapsed = day 2. The two blocks use different height grids.
    th_target = np.array([301.25, 305.75])
    qt_target = np.array([0.01175, 0.01325])
    old_thl = theta[..., -2:] - constants.L_v * 0.001 / (constants.c_pd * exner[-2:])
    step = drivers.setup.sam_upper_boundary_step
    out = jax.jit(step, static_argnames=("day0",))(state, dt, time_s, exner, sounding, day0=1.)
    eager = step(state, dt, time_s, exner, sounding, day0=1.)
    np.testing.assert_allclose(out.theta, eager.theta, rtol=0, atol=1e-13)
    np.testing.assert_allclose(out.tracers, eager.tracers, rtol=0, atol=2e-18)
    np.testing.assert_allclose(out.theta[..., -2:] - theta[..., -2:],
                               coef * (th_target - old_thl), rtol=0, atol=3e-14)
    old_qt = tracers[..., -2:, :2].sum(-1)
    np.testing.assert_allclose(out.tracers[..., -2:, :2].sum(-1) - old_qt,
                               coef * (qt_target - old_qt), rtol=0, atol=3e-18)
    np.testing.assert_array_equal(out.theta[..., :-2], theta[..., :-2])
    np.testing.assert_array_equal(out.tracers[..., :-2, :], tracers[..., :-2, :])
    np.testing.assert_array_equal(out.tracers[..., 1:], tracers[..., 1:])
    for name in ("u", "v", "w"):
        np.testing.assert_array_equal(getattr(out, name), getattr(state, name))
    dtheta_dt = jax.grad(lambda t: step(state, dt, t, exner, sounding, day0=1.).theta.sum())(time_s)
    np.testing.assert_allclose(dtheta_dt, 2 * coef * (17.5 + 16.5) / (4 * 86400.),
                               rtol=1e-14, atol=0)


@pytest.mark.parametrize("driver,deck,flags", [
    ("bomex", "BOMEX", ()),
    ("dycoms", "ASTEX209", ("--case", "astex")),
])
@pytest.mark.parametrize("field,increment", [("theta", 1.0), ("q_v", 0.001)])
def test_build_rejects_differing_upper_boundary_targets(
        drivers, monkeypatch, driver, deck, flags, field, increment):
    mod = getattr(drivers, driver)
    args = _args(monkeypatch, mod, deck, *flags, "--nz", "12", "--microphysics", "kessler")
    days, (first, *_) = mod.read_sam_snd_series(_DECKS / deck / "snd")
    second = first._replace(**{field: getattr(first, field) + increment})
    monkeypatch.setattr(mod, "read_sam_snd_series",
                        lambda _: (np.array([days[0], days[0] + 1.0]), (first, second)))
    with pytest.raises(ValueError, match="identical upper-boundary targets"):
        mod.build(args, _DTYPE)


@pytest.mark.parametrize("driver, flags, deck", [
    ("bomex", ("--micro-order", "pre"), "BOMEX"),
    ("bomex", ("--micro-order", "post"), "BOMEX"),
    ("dycoms", ("--case", "astex"), "ASTEX209"),
    ("dycoms", ("--case", "dycoms"), "DYCOMS_RF01"),
    ("dycoms", ("--case", "rf02"), "DYCOMS_RF02"),
    ("rico", (), "RICO"),
], ids=["bomex-pre", "bomex-post", "astex", "rf01", "rf02", "rico"])
def test_upper_boundary_driver_step(drivers, monkeypatch, tmp_path, driver, flags, deck):
    mod = getattr(drivers, driver)
    is_deck = deck in ("BOMEX", "ASTEX209")
    args = _args(monkeypatch, mod, deck, *flags, "--microphysics", "kessler",
                 "--nz", "12", "--dt", "1", "--hours", "0.001", "--micro-every", "2",
                 "--record-frames", "0", "--output", str(tmp_path))
    monkeypatch.setattr(mod, "parse_args", lambda: args)
    shared = drivers.bomex if driver in ("bomex", "rico") else mod
    built = shared.build(args, _DTYPE)
    g, _, ref, forc = built[:4]
    monkeypatch.setattr(shared, "build", lambda *_: built)
    if driver == "dycoms":
        forc["w_ls"] = jnp.zeros_like(g.z_c)
        monkeypatch.setattr(mod, "make_stevens_lw", lambda *_: lambda tr: jnp.zeros_like(tr[..., 0]))
    else:
        monkeypatch.setattr(shared, "make_forcing_fn", lambda *_, **kw: lambda state, dt: state)

    states = []

    def dycore(state, **kwargs):
        states.append(state)
        return state, jnp.asarray(0.)

    monkeypatch.setattr(sl, "step", dycore)
    monkeypatch.setattr(sl, "project", lambda u, v, w, **kw: (u, v, w))
    if is_deck:
        # Each dycore step starts with an existing deficit or surplus at the
        # lid. The first step skips microphysics, so its nudge must persist.
        snd = shared.read_sam_snd(_DECKS / deck / "snd")
        th_target = np.interp(g.z_c[-2:], snd.z, snd.theta)
        qt_target = np.interp(g.z_c[-2:], snd.z, snd.q_v)
        day0 = 180. if driver == "bomex" else 0.
        targets = jnp.array([th_target, qt_target])
        # Use a changing sounding so the driver must pass its elapsed time
        # and the case's day0 on every step.
        change = jnp.array([[1., 2.], [0.0005, 0.00075]])
        forc["upper_boundary_sounding"] = (
            jnp.array([day0, day0 + 1.]),
            jnp.stack([targets, targets + change]))
        state = built[1]
        theta = state.theta.at[..., -2:].set(th_target + 2.)
        tracers = state.tracers.at[..., -2:, 0].set(qt_target + 0.001)
        built = (g, state._replace(theta=theta, tracers=tracers), *built[2:])

    class ReachedMicrophysics(Exception):
        pass

    def micro(theta, tracers):
        first = states[0]
        if is_deck:
            q_c = first.tracers[..., -2:, 1]
            thl = first.theta[..., -2:] - constants.L_v * q_c / (constants.c_pd * ref.exner_c[-2:])
            qt = first.tracers[..., -2:, :2].sum(-1)
            # Pre splitting sees step 1's nudge. Post splitting sees two.
            count = 1 if flags == ("--micro-order", "pre") else 2
            expected_thl, expected_qt = thl, qt
            for n in range(1, count + 1):
                target_thl, target_qt = targets + n / 86400. * change
                expected_thl = expected_thl + (target_thl - expected_thl) / 3600.
                expected_qt = expected_qt + (target_qt - expected_qt) / 3600.
            np.testing.assert_allclose(theta[..., -2:] - first.theta[..., -2:],
                                       expected_thl - thl, rtol=0, atol=1e-13)
            np.testing.assert_allclose(tracers[..., -2:, :2].sum(-1) - qt,
                                       expected_qt - qt, rtol=0, atol=5e-18)
        else:
            np.testing.assert_array_equal(np.asarray(theta).view(np.uint64),
                                          np.asarray(first.theta).view(np.uint64))
            np.testing.assert_array_equal(np.asarray(tracers).view(np.uint64),
                                          np.asarray(first.tracers).view(np.uint64))
        raise ReachedMicrophysics

    micro.scheme_name = "kessler"
    monkeypatch.setattr(mod, "make_les_microphysics_fn", lambda *_: micro)
    with jax.disable_jit(), pytest.raises(ReachedMicrophysics):
        mod.main()


def test_astex_noise_lowest_five_levels(drivers, monkeypatch):
    dy = drivers.dycoms
    args = _args(monkeypatch, dy, "ASTEX209", "--case", "astex", "--nz", "100",
                 "--microphysics", "kessler")
    g, st, ref, _ = dy.build(args, _DTYPE)
    noise = dy._initial_theta_noise(args, g.z_c, ref.exner_c, _DTYPE)
    monkeypatch.setattr(dy, "_initial_theta_noise", lambda *_: jnp.zeros_like(noise))
    _, without_noise, _, _ = dy.build(args, _DTYPE)
    np.testing.assert_allclose(st.theta - without_noise.theta, noise, rtol=0, atol=3e-14)
    noise_K = np.asarray(noise * ref.exner_c)
    assert np.all(np.any(noise_K[..., :5] != 0, axis=(0, 1)))
    np.testing.assert_array_equal(noise_K[..., 5:], 0)
    assert np.all(np.abs(noise_K[..., :5]) <= 0.02 * np.arange(5, 0, -1))
    draw = 1 - 2 * jax.random.uniform(jax.random.PRNGKey(0), noise_K.shape, _DTYPE)
    np.testing.assert_allclose(noise_K[..., :5], draw[..., :5] * (0.02 * np.arange(5, 0, -1)),
                               rtol=0, atol=1e-16)


def test_bomex_noise_uses_one_draw_and_no_wind_noise(drivers, monkeypatch):
    bx = drivers.bomex
    # Put a centre exactly at 1600 m to exercise the inclusive cutoff.
    args = _args(monkeypatch, bx, "BOMEX", "--nz", "8", "--Lz", "5120",
                 "--microphysics", "kessler")
    g, st, ref, _, theta = bx.build(args, _DTYPE)
    snd = bx.read_sam_snd(_DECKS / "BOMEX" / "snd")
    z = np.asarray(g.z_c)
    q = np.interp(z, snd.z, snd.q_v)
    noise_K = (st.theta - theta) * ref.exner_c
    noise_q = st.tracers[..., 0] - q
    seeded = z <= 1600.0
    assert np.any(z == 1600.0)
    assert np.all(np.any(np.asarray(noise_K)[..., seeded] != 0, axis=(0, 1)))
    np.testing.assert_array_equal(np.asarray(noise_K)[..., ~seeded], 0)
    np.testing.assert_array_equal(np.asarray(noise_q)[..., ~seeded], 0)
    assert np.max(np.abs(noise_K)) <= 0.1
    assert np.max(np.abs(noise_q)) <= 0.025e-3
    np.testing.assert_allclose(noise_q / 0.025e-3, noise_K / 0.1,
                               rtol=0, atol=4e-13)
    for field, velocity in [(st.u, snd.u), (st.v, snd.v)]:
        wind = np.interp(z, snd.z, velocity)
        np.testing.assert_array_equal(field, np.broadcast_to(wind, field.shape))


def _wall_grid(stress):
    return sl.make_grid(sl.SpectralLESConfig(
        nx=4, ny=4, nz=4, Lx=160., Ly=160., Lz=160.,
        fixed_surface_stress=stress,
    ), dtype=_DTYPE)


def _wall_stress(g, u, v):
    cd, flux = sl.surface_boundary(u, v, None, g, 0.01, None)
    assert flux == 0.01
    w = jnp.zeros((*u.shape[:-1], u.shape[-1] + 1), dtype=u.dtype)
    tx, ty, _, _ = sl.sgs_vertical_momentum_flux_faces(u, v, w, jnp.zeros_like(u), g, cd)
    return -tx[..., 0], -ty[..., 0]


@pytest.mark.parametrize("wind", [0.25, 1.02, -8.75])
def test_fixed_stress_hard_floor_matches_sam(wind):
    g = _wall_grid(sl.FixedSurfaceStress(0.0784, math.inf))
    shape = (4, 4, 4)
    u = wind + jnp.linspace(-0.6, 0.6, math.prod(shape)).reshape(shape)
    v = jnp.flip(u, axis=1) - wind + 0.1
    speed = max(1.0, np.hypot(np.asarray(u)[..., 0].mean(), np.asarray(v)[..., 0].mean()))
    for actual, component in zip(_wall_stress(g, u, v), (u, v)):
        np.testing.assert_allclose(actual, -0.0784 * component[..., 0] / speed,
                                   rtol=1e-14, atol=1e-16)


@pytest.mark.parametrize("wind,gap", [
    (8.75, 0.0),                       # BOMEX sounding wind, rounded in fp64
    (0.98, 9.739770447544096e-05),      # resolve the smoothing near the floor
    (1.0, 5.396865673336644e-04),
    (1.02, 9.743910112221195e-05),
])
def test_fixed_stress_smooth_default_gap(wind, gap):
    g = _wall_grid(sl.FixedSurfaceStress(0.0784))
    assert g.cfg.fixed_surface_stress.wind_floor_sharpness == 100.0
    u = jnp.full((4, 4, 4), -wind, dtype=_DTYPE)
    tx, ty = _wall_stress(g, u, jnp.zeros_like(u))
    np.testing.assert_allclose(0.0784 * wind / max(1.0, wind) - tx, gap,
                               rtol=1e-6, atol=1e-12)
    np.testing.assert_array_equal(ty, 0)


def test_fixed_stress_default_has_finite_nonzero_gradient():
    g = _wall_grid(sl.FixedSurfaceStress(0.0784))

    def stress(wind):
        u = jnp.full((4, 4, 4), wind, dtype=_DTYPE)
        return _wall_stress(g, u, jnp.zeros_like(u))[0].mean()

    wind = jnp.asarray(1.01, dtype=_DTYPE)
    check_grads(stress, (wind,), order=1, modes=("fwd", "rev"),
                eps=1e-5, rtol=1e-5, atol=1e-8)
    gradient = jax.jit(jax.grad(stress))(wind)
    assert np.isfinite(gradient) and gradient < -1e-3


def test_fixed_stress_rejects_prescribed_surface_temperature():
    g = _wall_grid(sl.FixedSurfaceStress(0.0784))
    u = jnp.ones((4, 4, 4), _DTYPE)
    with pytest.raises(ValueError, match="fixed_surface_stress.*t_sfc"):
        sl.surface_boundary(u, u, 290 * u, g, 0.0, 291.0)


def test_rk_friction_velocity_uses_fixed_stress():
    g = _wall_grid(sl.FixedSurfaceStress(0.0784, math.inf))
    u = jnp.full((4, 4, 4), -8.75, dtype=_DTYPE)
    v = jnp.zeros_like(u)
    w = jnp.zeros((4, 4, 5), dtype=_DTYPE)
    state = sl.SpectralLESState(u, v, w, v, v, w)
    _, u_star = sl.step(state, g, 1.0, u_geo=(0.0, 0.0), f_cor=0.0)
    np.testing.assert_allclose(u_star, 0.28, rtol=1e-14, atol=1e-16)


@pytest.mark.parametrize("case,deck,top", [("astex", "ASTEX209", 3000.), ("bomex", "BOMEX", 2500.)])
def test_lsf_tendencies_zero_above_table(drivers, monkeypatch, case, deck, top):
    drv = drivers.dycoms if case == "astex" else drivers.bomex
    flags = ["--case", "astex"] if case == "astex" else []
    args = _args(monkeypatch, drv, deck, "--nz", "3", "--Lz", str(2 * top),
                 "--microphysics", "kessler", *flags)
    lsf = drv.read_sam_lsf(_DECKS / deck / "lsf")
    # The real table ends at zero, so plant a nonzero top row to expose clamping.
    patched = {}
    for name, value in (("w_ls", -0.05), ("T_ls", 1e-4), ("qv_ls", -1e-6)):
        patched[name] = getattr(lsf, name).copy()
        patched[name][0, -1] = value
    monkeypatch.setattr(drv, "read_sam_lsf", lambda _: lsf._replace(**patched))
    g, _, _, forc, *_ = drv.build(args, _DTYPE)
    np.testing.assert_array_equal(g.z_c, [top / 3, top, 5 * top / 3])
    fields = [("w_ls", "w_ls")]
    if case == "bomex":
        fields += [("tls", "T_ls"), ("qls", "qv_ls")]
    for field, source in fields:
        expected = np.interp(g.z_c, lsf.z[0], patched[source][0], right=0.0)
        np.testing.assert_array_equal(forc[field], expected)
    for field, source in [("ug", lsf.u_ls), ("vg", lsf.v_ls)]:
        np.testing.assert_array_equal(forc[field], np.interp(g.z_c, lsf.z[0], source[0]))


@pytest.mark.parametrize("case,deck,noise_top", [
    ("dycoms", "DYCOMS_RF01", 840.0), ("rf02", "DYCOMS_RF02", 795.0),
])
def test_dycoms_setup_is_bitwise_legacy(drivers, monkeypatch, case, deck, noise_top):
    dy = drivers.dycoms
    args = _args(monkeypatch, dy, deck, "--case", case)
    g, state, ref, forc = dy.build(args, _DTYPE)
    assert "upper_boundary_sounding" not in forc
    config = dy._STRATOCUMULUS_CASES[case]["longwave"]
    assert config == SimpleLWConfig()
    expected_w = (-3.75e-6 * g.z_c).astype(_DTYPE)
    shape = (args.ny, args.nx, args.nz)
    seed = (g.z_c < noise_top).astype(_DTYPE)
    expected_noise = 0.1 * jax.random.normal(jax.random.PRNGKey(0), shape, _DTYPE) * seed

    def legacy_sponge(z):
        start = 0.85 * args.Lz
        return jnp.where(z > start, 0.5 * (1.0 - jnp.cos(
            jnp.pi * (z - start) / (args.Lz - start))), 0.0).astype(_DTYPE) / 30.0

    spc, spf, tau = dy._sponge_profile(args, g, _DTYPE)
    # The cb6e598e8e driver always passed SimpleLWConfig() to this kernel.
    tracers = state.tracers
    qc = tracers[..., 1]
    legacy_lw = simple_lw_temperature_tendency(
        qc, tracers[..., 0] + qc, ref.rho_c, g.dz, g.z_f, SimpleLWConfig(),
        z_full=g.z_c) / ref.exner_c[None, None, :]
    pairs = [
        (forc["w_ls"], expected_w),
        (dy._initial_theta_noise(args, g.z_c, ref.exner_c, _DTYPE), expected_noise),
        (spc / tau, legacy_sponge(g.z_c)),
        (spf / tau, legacy_sponge(g.z_f)),
        (dy.make_stevens_lw(g, ref, _DTYPE, config)(tracers), legacy_lw),
    ]
    for actual, expected in pairs:
        np.testing.assert_array_equal(np.asarray(actual).view(np.uint64),
                                      np.asarray(expected).view(np.uint64))


def test_astex_longwave_config(drivers):
    config = drivers.dycoms._STRATOCUMULUS_CASES["astex"]["longwave"]
    assert config.density_at_inversion is False
    assert config.cp_j_kg_k == 1015.0


def test_astex_longwave_matches_sam_local_density(drivers):
    dy = drivers.dycoms
    dz = 25.0
    z_f = np.arange(101) * dz
    z_c = z_f[:-1] + dz / 2
    rho = 1.2 * np.exp(-z_c / 8200.0)
    exner = np.linspace(1.0, 0.92, z_c.size)
    q_c = np.where((z_c > 400.0) & (z_c < 650.0), 0.0004, 0.0)
    q_t = np.where(z_c < 650.0, 0.009, 0.004)
    tracers = jnp.asarray(np.stack((q_t - q_c, q_c), axis=-1)[None, None])
    grid = SimpleNamespace(dz=dz, z_c=jnp.asarray(z_c), z_f=jnp.asarray(z_f))
    ref = SimpleNamespace(rho_c=rho, exner_c=exner)

    def tendency(case):
        config = dy._STRATOCUMULUS_CASES[case]["longwave"]
        return np.asarray(jax.jit(dy.make_stevens_lw(grid, ref, _DTYPE, config))(tracers))[0, 0]

    # SAM rad_simple.f90:40,52-84,94, with the documented cell density
    # approximation for rhow(k). Accumulate the two optical paths as SAM does.
    cp_spec = 1015.0
    optical_depth = 85.0 * rho * q_c * dz
    itop = np.flatnonzero(q_t > 0.008)[-1] + 1
    z_i = z_f[itop]
    flux = np.empty_like(z_f)
    above, below = optical_depth.sum(), 0.0
    for k, z in enumerate(z_f):
        flux[k] = 70.0 * np.exp(-above) + 22.0 * np.exp(-below)
        if k > itop:
            rhow = rho[min(k, rho.size - 1)]
            flux[k] += cp_spec * rhow * 3.75e-6 * (0.25 * z + 0.75 * z_i) * (z - z_i)**(1/3)
        if k < rho.size:
            above -= optical_depth[k]
            below += optical_depth[k]
    expected = -np.diff(flux) / (cp_spec * rho * dz) / exner
    astex = tendency("astex")
    np.testing.assert_allclose(astex[itop:], expected[itop:], rtol=1e-12, atol=0.0)
    astex_2400 = np.interp(2400.0, z_c, astex)
    dycoms_2400 = np.interp(2400.0, z_c, tendency("dycoms"))
    assert abs(astex_2400 - dycoms_2400) > 0.10 * abs(dycoms_2400)


def test_legacy_shared_setup_record_without_fixed_stress(drivers, monkeypatch):
    bx = drivers.bomex
    args = _args(monkeypatch, bx, "RICO", "--nz", "12", "--microphysics", "kessler")
    del args.sam_bomex_deck
    g, _, ref, forc, _ = bx.build(args, _DTYPE)
    assert g.cfg.fixed_surface_stress is None
    setup = bx._les_setup(args, g, args.dt, bx.MicrophysicsConfig(), ref, forc["p_sfc"])
    assert setup["deck_record_version"] == 4
    assert setup["longwave"] is None
    assert setup["upper_boundary_nudging"] is None
    assert setup["subsidence_species"] == ["q_v"]


@pytest.mark.parametrize("driver,deck,flags,error", [
    ("dycoms", "ASTEX209", ("--case", "astex", "--microphysics", "morrison"),
     "ASTEX requires --microphysics kessler"),
    ("bomex", "BOMEX", ("--microphysics", "morrison"),
     "BOMEX requires --microphysics kessler"),
    ("bomex", "BOMEX", ("--microphysics", "kessler", "--lagrangian-sdm"),
     "BOMEX does not support --lagrangian-sdm"),
], ids=["astex-morrison", "bomex-morrison", "bomex-lagrangian-sdm"])
def test_sam_deck_rejects_other_microphysics(drivers, monkeypatch, capsys,
                                            driver, deck, flags, error):
    with pytest.raises(SystemExit) as exc:
        _args(monkeypatch, getattr(drivers, driver), deck, *flags)
    assert exc.value.code == 2
    assert error in capsys.readouterr().err
