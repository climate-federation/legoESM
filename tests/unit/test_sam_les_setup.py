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


_ROOT = Path(__file__).resolve().parents[2]
_DECKS = _ROOT / "data" / "les_cases"
_DTYPE = jnp.float64


@pytest.fixture
def drivers(monkeypatch):
    monkeypatch.syspath_prepend(str(_ROOT / "scripts" / "run"))
    return SimpleNamespace(
        bomex=importlib.import_module("run_bomex_les"),
        dycoms=importlib.import_module("run_dycoms_les"),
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
    g, _, ref, forc = dy.build(args, _DTYPE)
    expected_w = (-3.75e-6 * g.z_c).astype(_DTYPE)
    shape = (args.ny, args.nx, args.nz)
    seed = (g.z_c < noise_top).astype(_DTYPE)
    expected_noise = 0.1 * jax.random.normal(jax.random.PRNGKey(0), shape, _DTYPE) * seed

    def legacy_sponge(z):
        start = 0.85 * args.Lz
        return jnp.where(z > start, 0.5 * (1.0 - jnp.cos(
            jnp.pi * (z - start) / (args.Lz - start))), 0.0).astype(_DTYPE) / 30.0

    spc, spf, tau = dy._sponge_profile(args, g, _DTYPE)
    pairs = [
        (forc["w_ls"], expected_w),
        (dy._initial_theta_noise(args, g.z_c, ref.exner_c, _DTYPE), expected_noise),
        (spc / tau, legacy_sponge(g.z_c)),
        (spf / tau, legacy_sponge(g.z_f)),
    ]
    for actual, expected in pairs:
        np.testing.assert_array_equal(np.asarray(actual).view(np.uint64),
                                      np.asarray(expected).view(np.uint64))


def test_legacy_shared_setup_record_without_fixed_stress(drivers, monkeypatch):
    bx = drivers.bomex
    args = _args(monkeypatch, bx, "RICO", "--nz", "12", "--microphysics", "kessler")
    del args.sam_bomex_deck
    g, _, ref, forc, _ = bx.build(args, _DTYPE)
    assert g.cfg.fixed_surface_stress is None
    setup = bx._les_setup(args, g, args.dt, bx.MicrophysicsConfig(), ref, forc["p_sfc"])
    assert "deck_record_version" not in setup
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
