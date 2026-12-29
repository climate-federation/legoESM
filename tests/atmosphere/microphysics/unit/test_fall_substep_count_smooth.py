"""MG2's whole-number fall sub-step count ``nstep = 1 + floor(max_k C)`` as a
smooth function of the state (RULE 5, ``output.fading_substep``): one more
sub-step fades in just below the Courant number C where the count jumps.

Rain, snow and graupel fall through ``sedimentation_tendency``, cloud ice and
droplets through ``mg2_cloud_fallout``; every test below covers both.
"""
from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

jax.config.update("jax_enable_x64", True)

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics.microphysics import _warm_rain as W  # noqa: E402
from legoesm.atmosphere.physics.microphysics import morrison as M  # noqa: E402
from legoesm.atmosphere.physics.microphysics import output as O  # noqa: E402
from legoesm.atmosphere.physics.microphysics.config import MorrisonConfig  # noqa: E402
from legoesm.thermo import saturation_mixing_ratio_ice  # noqa: E402

WIDTH = MorrisonConfig._field_defaults["sed_cfl_substeps_width"]
DT, NLEV, CAP = 600.0, 10, 24
_RNG = np.random.default_rng(28)
SPEED = _RNG.uniform(0.2, 0.9, NLEV)      # fall speed profile, level 6 fastest
SPEED[6] = 1.0
AIR = _RNG.uniform(300.0, 1500.0, NLEV)   # air mass of a layer [kg/m^2]
Q = _RNG.uniform(1.0e-6, 1.0e-4, NLEV)    # condensate [kg/kg]
CLOUD = _RNG.uniform(0.2, 1.0, NLEV)      # cloud fraction


def _rain(c, q, width, cap=CAP, dt=DT):
    """``c`` full-step Courant number per level -> (dq/dt, dq_v/dt, surface flux)."""
    dz = jnp.full_like(c, 500.0)
    dq, sfc = O.sedimentation_tendency(q, jnp.asarray(AIR, c.dtype) / dz, c * dz / DT, dz, dt=dt,
                                       return_surface_flux=True, n_substeps_max=cap,
                                       count_width=width)
    return dq, jnp.zeros_like(dq), sfc


def _ice(c, q, width, cap=CAP, dt=DT):
    p_half = jnp.asarray(np.cumsum(np.r_[2.0e4, AIR * constants.g]), c.dtype) * jnp.ones_like(c[:, :1])
    f = c * jnp.diff(p_half, axis=1) / DT
    dq, _, dqv, sfc, _ = W.mg2_cloud_fallout(q, 1.0e9 * q, f, 0.5 * f, jnp.asarray(CLOUD, c.dtype) * jnp.ones_like(c),
                                             p_half, dt, cap, width)
    return dq, dqv, sfc


FALLS = pytest.mark.parametrize("fall", (_rain, _ice), ids=("rain_snow_graupel", "ice_droplets"))


def _columns(courant):
    c = np.asarray(courant)[:, None] * SPEED
    return jnp.asarray(c), jnp.asarray(np.tile(Q, (len(c), 1)))


def _mg2_loop(fall, courant, more=0):
    """MG2's loop on layer masses, column by column, with ``more`` sub-steps than its count."""
    stays = np.ones(NLEV) if fall is _rain else np.r_[1.0, np.minimum(CLOUD[1:] / CLOUD[:-1], 1.0)]
    out = []
    for c in np.asarray(courant)[:, None] * SPEED:
        n = 1 + int(np.floor(c.max())) + more
        mass, vapour, surface = AIR * Q, np.zeros(NLEV), 0.0
        for _ in range(n):
            leaves = c / n * mass
            enters = np.r_[0.0, leaves[:-1]]
            mass = mass - leaves + stays * enters
            vapour, surface = vapour + (1.0 - stays) * enters, surface + leaves[-1]
        out.append(((mass / AIR - Q) / DT, vapour / AIR / DT, surface / DT))
    return tuple(np.array(x) for x in zip(*out))


@FALLS
def test_width_zero_is_mg2s_whole_number_loop(fall):
    courant = np.array([0.4, 0.97, 1.02, 1.96, 3.5, 4.999, 17.3])
    c, q = _columns(courant)
    hard = fall(c, q, 0.0)
    for got, want in zip(hard, _mg2_loop(fall, courant)):
        np.testing.assert_allclose(got, want, rtol=1.0e-11, atol=1.0e-13 * np.abs(want).max())
    # the default: bit for bit MG2 outside the band, different inside it
    band = courant % 1.0 > 1.0 - WIDTH
    assert band.sum() == 3
    for got, want in zip(fall(c, q, WIDTH), hard):
        np.testing.assert_array_equal(np.asarray(got)[~band], np.asarray(want)[~band])
    assert np.all(np.abs(np.asarray(fall(c, q, WIDTH)[0] - hard[0])).max(axis=1)[band] > 0.0)


# KNOWN DIFFERENCE at the default width, per column: the largest |smooth - whole
# number| of dq/dt over the levels, as a fraction of the column's largest |dq/dt|.
GAP_COURANT = [n - x * WIDTH for n in (1, 2, 3, 6) for x in (0.75, 0.5, 0.25)]
GAP = {"_rain": [0.103446086, 0.277737478, 0.319721763, 0.0387919298, 0.111646927, 0.130860136,
                 0.0249197551, 0.0851011489, 0.105484773, 0.00635898314, 0.0207535619, 0.0254384847],
       "_ice": [0.114753673, 0.308096682, 0.354670226, 0.0336976647, 0.10819709, 0.131549903,
                0.0149333075, 0.0459010961, 0.0583380828, 0.00500556754, 0.0177724113, 0.022609479]}


@FALLS
def test_recorded_gap_at_the_default_width(fall):
    c, q = _columns(GAP_COURANT)
    hard = np.asarray(fall(c, q, 0.0)[0])
    size = np.abs(hard).max(axis=1)
    gap = np.abs(np.asarray(fall(c, q, WIDTH)[0]) - hard).max(axis=1) / size
    print(fall.__name__, [float(f"{x:.9g}") for x in gap])
    np.testing.assert_allclose(gap, GAP[fall.__name__], rtol=1.0e-6, atol=1.0e-12)
    # never more than MG2's own jump to one sub-step more
    jump = np.abs(_mg2_loop(fall, GAP_COURANT, more=1)[0] - hard).max(axis=1) / size
    assert np.all(gap > 0.0) and np.all(gap < jump), (gap, jump)


def _mg2_snow_columns(width):
    from tests.atmosphere.microphysics.unit import test_mg2_ice_snow_oracle as S
    fx = S._fx()
    return S._run_columns(fx, S._cfg(fx)._replace(sed_cfl_substeps_width=width))


def _cam_rain_columns(width):
    from tests.atmosphere.microphysics.unit import test_mg2_rain_fall_speed_oracle as R
    fx = dict(np.load(R.FIXTURE))
    _, rows, cfg, snow = R._cases(fx)[0]
    return R._run({k: jnp.asarray(fx[f"dump_col_{k}"][rows]) for k in R.FIELDS}, float(fx["dt"]),
                  cfg._replace(sed_cfl_substeps_width=width), snow)


# The same on the columns of the two whole-scheme MG2 oracles, every other switch
# at its hard limit (at width 0 they match MG2 to 1e-10 in their own tests).
# Fraction of the column's largest |dq/dt|, which can be smaller than MG2's own
# jump: in a steady shaft the net tendency is a small difference of two fluxes.
MG2_GAP = {_mg2_snow_columns: {"dq_s_dt": [0.0, 0.0, 0.225838043, 0.0, 0.0],
                               "dq_r_dt": [1.40818045e-06, 0.0, 0.0, 0.0, 0.0]},
           _cam_rain_columns: {"dq_r_dt": [0.0, 0.0, 1.88620739, 0.0, 1.08451408] + [0.0] * 7}}


@pytest.mark.parametrize("columns", MG2_GAP, ids=lambda f: f.__name__.strip("_"))
def test_recorded_gap_on_the_mg2_columns(columns):
    hard, soft = columns(0.0), columns(WIDTH)
    gaps = {}
    for key in MG2_GAP[columns]:
        a, b = np.asarray(getattr(hard, key)), np.asarray(getattr(soft, key))
        size = np.abs(a).max(axis=1)
        gaps[key] = np.abs(b - a).max(axis=1) / np.where(size > 0.0, size, 1.0)
        print(columns.__name__, key, [float(f"{x:.9g}") for x in gaps[key]])
    for key, recorded in MG2_GAP[columns].items():
        np.testing.assert_allclose(gaps[key], recorded, rtol=1.0e-6, atol=1.0e-12)
    assert max(x.max() for x in gaps.values()) > 1.0e-3   # the oracle columns reach the band


@FALLS
@pytest.mark.parametrize("below", (0.6, 0.02, 0.0), ids=("in_band", "near_its_end", "at_the_crossing"))
def test_gradient_through_the_crossing(fall, below):
    """Order 2 against finite differences, in the fall speed and the condensate.
    The third derivative of the C2 step jumps at the crossing (by 60/width^3 per
    sub-step), so the order-2 difference there is only first-order accurate."""
    c, q = _columns([2.0 - below * WIDTH, 5.0 - below * WIDTH])
    size = [float(jnp.abs(x).max()) + 1.0e-30 for x in fall(c, q, 0.0)]

    def f(speed, amount, width=WIDTH):
        return [x / s for x, s in zip(fall(speed * c, amount * q, width), size)]

    args = (jnp.asarray(1.0), jnp.ones(NLEV))
    check_grads(f, args, order=1, modes=("fwd", "rev"), eps=1.0e-6)
    check_grads(f, args, order=2, modes=("fwd", "rev"), eps=1.0e-6 if below else 1.0e-7, atol=1.0e-2 if below == 0.0 else None)
    slope = np.asarray(jax.jacfwd(f)(*args)[0])
    assert np.all(np.isfinite(slope)) and np.abs(slope).max() > 1.0e-2
    if below == 0.0:   # the whole number: a finite difference across the jump
        with pytest.raises(AssertionError):
            check_grads(lambda *a: f(*a, width=0.0), args, order=1, modes=("fwd",), eps=1.0e-6)


@FALLS
def test_water_budget_and_no_jump_at_the_crossing(fall):
    e = 1.0e-9
    courant = np.array([n + d for n in (1, 3, 7) for d in (-0.99 * WIDTH, -0.5 * WIDTH, -0.01 * WIDTH, -e, e)])
    c, q = _columns(courant)
    dq, dqv, sfc = (np.asarray(x) for x in fall(c, q, WIDTH))
    residual = ((dq + dqv) * AIR).sum(axis=1) + sfc
    np.testing.assert_allclose(residual, 0.0, atol=1.0e-14 * (AIR * Q).sum() / DT)
    assert np.all(Q + DT * dq >= 0.0) and np.all(dqv >= 0.0) and np.all(sfc > 0.0)
    # the last two of each group sit on either side of the crossing
    left, right = sfc.reshape(3, 5)[:, 3:].T
    np.testing.assert_allclose(left, right, rtol=1.0e-7)
    hard = np.asarray(fall(c, q, 0.0)[2]).reshape(3, 5)[:, 3:].T
    assert np.all(np.abs(hard[0] / hard[1] - 1.0) > 1.0e-3)


def test_the_sub_steps_add_up_to_the_time_step():
    """Below the reach of its top, a uniform shaft rains V q rho whatever the count."""
    courant = np.array([1.0 - 0.3 * WIDTH, 2.0 - 0.5 * WIDTH, 3.0 - 0.8 * WIDTH])
    nlev, dz, rho, q = 12, 500.0, 0.8, 1.0e-4
    one = jnp.ones((3, nlev))
    v = jnp.asarray(courant * dz / DT)[:, None] * one
    _, sfc = O.sedimentation_tendency(q * one, rho * one, v, dz * one, dt=DT, return_surface_flux=True,
                                      n_substeps_max=CAP, count_width=WIDTH)
    np.testing.assert_allclose(sfc, v[:, 0] * q * rho, rtol=1.0e-13)


@pytest.mark.parametrize("pair", ("two_levels", "mass_and_number"))
def test_a_change_of_the_fastest_one_leaves_no_kink(pair):
    """Two levels, or the mass and the number speed of one level, trade places."""
    n = jnp.full((1, 1), 2)

    def share(x):
        c = 2.0 - 0.5 * WIDTH + x * jnp.asarray([[1.0, -1.0]])
        speeds = (c,) if pair == "two_levels" else (c[:, :1], c[:, 1:])
        return O.fading_substep(speeds, 1.0, n, CAP, WIDTH)[0][0, 0]
    h = 1.0e-5 * WIDTH
    middle, slope = float(share(0.0)), float((share(h) - share(0.0)) / h) * WIDTH
    assert 0.0 < middle < 1.0 and abs(slope) < 1.0e-3   # the largest C alone would give 1.9
    check_grads(share, (0.0,), order=2, eps=1.0e-6)


@FALLS
def test_at_the_static_cap_the_count_stays_hard(fall):
    # required count = cap: no room for another sub-step and no jump either
    c, q = _columns([3.0 - 0.5 * WIDTH])
    for a, b in zip(fall(c, q, WIDTH, cap=3), fall(c, q, 0.0, cap=3)):
        np.testing.assert_array_equal(a, b)


@FALLS
def test_a_non_finite_speed_stays_in_its_place(fall):
    """A NaN number speed leaves the mass of its column as with whole numbers and
    reaches the gradient of the time step, which all columns share, no sooner."""
    c, q = _columns([2.0 - 0.5 * WIDTH] * 2)
    broken = jnp.ones_like(c).at[1, 3].set(jnp.nan)

    def mass(dt, width):   # the mass speed is finite, the paired number speed of column 1 is not
        if fall is _rain:
            dz = jnp.full_like(c, 500.0)
            return O.sedimentation_tendency(q, jnp.asarray(AIR) / dz, c * dz / DT, dz, dt=dt, n_substeps_max=CAP,
                                            cfl_speed=broken, count_width=width)
        p_half = jnp.asarray(np.cumsum(np.r_[2.0e4, AIR * constants.g])) * jnp.ones_like(c[:, :1])
        f = c * jnp.diff(p_half, axis=1) / DT
        return W.mg2_cloud_fallout(q, q, f, broken * 0.5 * f, jnp.ones_like(c), p_half, dt, CAP, width)[0]
    hard, soft = np.asarray(mass(DT, 0.0)), np.asarray(mass(DT, WIDTH))
    assert np.all(np.isfinite(hard)) and np.any(soft[0] != hard[0])
    np.testing.assert_array_equal(soft[1], hard[1])
    slope = {w: float(jax.grad(lambda dt, w=w: jnp.sum(mass(dt, w)[0] ** 2))(DT)) for w in (0.0, WIDTH)}
    print(fall.__name__, "d(clean column)/d(dt)", slope)
    assert np.isfinite(slope[WIDTH]) == np.isfinite(slope[0.0])
    if fall is _rain:   # no number is moved in this call
        assert np.isfinite(slope[WIDTH]) and slope[WIDTH] != 0.0


def test_an_infinite_speed_drains_the_level_once():
    """At the static cap the last pass is unused: the donor bound's finite result
    and its gradient in the time step stay."""
    one = jnp.ones((1, 1))

    def drain(dt, width):
        return W.mg2_cloud_fallout(2.0**-10 * one, one, jnp.inf * one, 0.0 * one, one, jnp.asarray([[1.0, 2.0]]),
                                   dt, 1, width)[:4]
    for a, b in zip(drain(1.0, WIDTH), drain(1.0, 0.0)):
        assert np.all(np.isfinite(b))
        np.testing.assert_array_equal(a, b)
    hard, soft = (jax.grad(lambda dt, w=w: drain(dt, w)[0].sum())(1.0) for w in (0.0, WIDTH))
    assert soft == hard == 2.0**-10


@FALLS
def test_fp32_default(fall):
    c, q = (x.astype(jnp.float32) for x in _columns([0.3, 2.0 - 0.5 * WIDTH, 2.0 - 1.0e-6, 2.0]))
    out = fall(c, q, WIDTH)
    assert all(x.dtype == jnp.float32 and np.all(np.isfinite(x)) for x in out)
    exact = fall(*(x.astype(jnp.float64) for x in (c, q)), WIDTH)
    traced = jax.jit(lambda dt: fall(c, q, WIDTH, dt=dt))(jnp.float64(DT))   # keeps the state's dtype
    for a, b, t in zip(out, exact, traced):
        np.testing.assert_allclose(a, b, atol=2.0e-5 * np.abs(np.asarray(b)).max())
        assert t.dtype == jnp.float32
        np.testing.assert_allclose(t, b, atol=2.0e-5 * np.abs(np.asarray(b)).max())
    grad = jax.grad(lambda c: jnp.sum(fall(c, q, WIDTH)[0] ** 2) * 1.0e14)(c)
    assert np.all(np.isfinite(grad)) and np.abs(np.asarray(grad)).max() > 0.0


@pytest.mark.parametrize("bad", (-0.1, 1.5, float("nan"), True))
def test_width_outside_zero_to_one_is_refused(bad):
    with pytest.raises(ValueError, match="width"):
        O.fading_substep((jnp.ones((1, 2)),), 1.0, jnp.full((1, 1), 2), CAP, bad)


# --- the scheme --------------------------------------------------------------
MG2 = MorrisonConfig(warm_rain_scheme="kk2000_cam6", warm_rain_incloud=True, sed_cfl_substeps_max=64,
                     specified_nc_droplet_sedimentation=True)


def _scheme(cfg, dt=DT, n_g=None, change=lambda hyd: hyd, ice_saturated=False):
    """One mixed-phase column with every species; returns the output and its water residual."""
    one = jnp.ones((1, NLEV))
    dz, rho = 400.0 * one, jnp.linspace(0.5, 1.0, NLEV)[None, :]
    p_half = 3.0e4 + jnp.concatenate([0.0 * one[:, :1], jnp.cumsum(constants.g * rho * dz, axis=1)], axis=1)
    amount = jnp.asarray(Q)[None, :]
    hyd = O.HydrometeorState(q_c=amount, q_r=amount, q_i=0.1 * amount, q_s=amount, q_g=amount, N_c=1.0e8 * one,
                             N_r=1.0e3 * one, N_i=1.0e4 * one, N_s=2.0e3 * one, N_g=n_g)
    p = 0.5 * (p_half[:, 1:] + p_half[:, :-1])
    q_v = saturation_mixing_ratio_ice(265.0 * one, p) if ice_saturated else 1.5e-3 * one
    out = M.morrison_microphysics(265.0 * one, q_v, change(hyd), p, p_half, rho, dz, dt, cfg, cloud_fraction=0.4 * one)
    water = sum(getattr(out, f"dq_{x}_dt") for x in "vcrisg")
    return out, (jnp.sum(water * rho * dz) + out.precipitation[0]) / out.precipitation[0]


@pytest.mark.parametrize("cfg,falls", ((MG2, 7), (MorrisonConfig(morrison_flavor="sam"), 8)), ids=("mg2", "sam"))
def test_every_fall_of_the_scheme_reads_the_width(monkeypatch, cfg, falls):
    """MG2: rain, snow, graupel, both numbers, ice, droplets; SAM: four masses, four numbers."""
    seen, fall, fallout = [], M.sedimentation_tendency, W.mg2_cloud_fallout
    monkeypatch.setattr(M, "sedimentation_tendency", lambda *a, **k: seen.append(k["count_width"]) or fall(*a, **k))
    monkeypatch.setattr(W, "mg2_cloud_fallout", lambda *a: seen.append(a[8]) or fallout(*a))
    _scheme(cfg._replace(sed_cfl_substeps_width=0.07), n_g=None if cfg is MG2 else 1.0e2 * jnp.ones((1, NLEV)))
    assert seen == [0.07] * falls


def test_the_scheme_has_no_jump_and_closes_its_water_at_the_default():
    assert MG2.sed_cfl_substeps_width == WIDTH > 0.0
    run = {w: jax.jit(lambda dt, w=w: _scheme(MG2._replace(sed_cfl_substeps_width=w), dt)) for w in (0.0, WIDTH)}
    count = lambda dt: int(run[0.0](dt)[0].sed_substeps_required[0])  # noqa: E731
    lo, hi = 300.0, 900.0      # bisect for a time step where the largest count changes
    n = count(lo)
    assert count(hi) > n
    while hi - lo > 1.0e-7:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if count(mid) == n else (lo, mid)
    jump = {}
    for width in (0.0, WIDTH):
        (a, ra), (b, rb) = run[width](lo), run[width](hi)
        assert max(abs(float(ra)), abs(float(rb))) < 1.0e-12
        jump[width] = max(float(jnp.abs(getattr(a, k) - getattr(b, k)).max() / jnp.abs(getattr(a, k)).max())
                          for k in ("dq_r_dt", "dq_s_dt", "dq_g_dt", "dq_i_dt"))
    assert jump[0.0] > 1.0e-4 and jump[WIDTH] < 1.0e-3 * jump[0.0], jump


def test_flag_deck_and_leaf_carry_the_width():
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import thread_morrison_scalars
    from legoesm.driver.run_config_yaml import load_yaml_config
    from scripts.run.run_amip import build_arg_parser, build_config_from_args
    parser = build_arg_parser()
    deck = load_yaml_config(Path(__file__).resolve().parents[4] / "config/amip/amip_production.yaml", parser)
    name = "morrison_sed_cfl_substeps_width"
    assert deck[name] == ExperimentConfig._field_defaults[name] == WIDTH
    for width in (WIDTH, 0.0, 0.25):
        cfg = build_config_from_args(parser.parse_args(["--morrison-sed-cfl-substeps-width", str(width)]))
        assert getattr(cfg, name) == width
        assert thread_morrison_scalars(cfg, "morrison", MorrisonConfig()).sed_cfl_substeps_width == width
        assert getattr(ExperimentConfig.from_amip_config(cfg.to_amip_config()), name) == width


@pytest.mark.parametrize("fields,message", (({"morrison_sed_cfl_substeps_width": 1.5}, "must be a finite float"),
                                            ({"morrison_sed_cfl_substeps_width": 0.2,
                                              "morrison_sed_cfl_substeps": False}, "silently inert")))
def test_driver_refuses_a_bad_or_unread_width(fields, message):
    from tests.unit.test_cam6_cloud_fraction import _exp_cfg
    with pytest.raises(ValueError, match=message):
        _exp_cfg(microphysics="morrison", morrison_warm_rain_incloud=True, **fields).validate_strict()
