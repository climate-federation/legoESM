"""RULE 5 tests of the KF-Eta port's wind roots (E11) and moisture borrow (D7is), #2280.

E11: |V| at cloud base and mid-level (TIMEC) and the cloud-layer shear are C1 at
zero (``wind_sqrt_width_m2s2``).  D7is: a layer that the compensating subsidence
leaves without vapour is filled by a C1 amount, for which the whole column pays in
proportion to its vapour (``borrow_width_kgkg``).  Hard limit = the oracle
(test_kain_fritsch_oracle.py runs ``KF_HARD``); per-case gaps at the default:
``oracle_fixtures/kf_eta_rule5_gaps.json``.
"""
from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.atmosphere.physics.convection import _kf_eta as kfe

from tests.atmosphere.test_kf_eta_counts import _DT, _DX, _FX, _same_profile, _water, _wind_column
from tests.atmosphere.test_kain_fritsch_oracle import _consts
from tests.atmosphere.test_kf_eta_rule5_local import _DEFAULT

_WW, _WB, _FLOOR = _DEFAULT.wind_sqrt_width_m2s2, _DEFAULT.borrow_width_kgkg, kfe._QG_FLOOR


@pytest.fixture(autouse=True)
def _clear_jax_caches():
    yield
    jax.clear_caches()


# --- E11 -----------------------------------------------------------------------

def test_speed_is_the_oracle_root_from_the_band_on_and_smooth_inside():
    b = _WW ** 0.5  # [m/s]
    u = b * jnp.asarray([-40.0, -2.0, -1.0, 1.0, 3.0, 200.0])
    np.testing.assert_array_equal(kfe._speed(u, 0.0, _WW), jnp.abs(u))
    np.testing.assert_array_equal(kfe._speed(u, u, 0.0), jnp.sqrt(u * u + u * u))
    x = b * jnp.linspace(-1.0, 1.0, 2001)
    short = jnp.abs(x) - kfe._speed(x, 0.0, _WW)
    assert float(short.min()) >= -1e-16 and 0.3 * b < float(short.max()) <= 0.37 * b

    def slope(x, w):
        return float(jax.grad(kfe._speed)(x, 0.0, w))

    assert slope(1e-9, 0.0) - slope(-1e-9, 0.0) == pytest.approx(2.0)  # the oracle's kink
    assert abs(slope(1e-9, _WW) - slope(-1e-9, _WW)) < 1e-6
    assert abs(slope(b * (1 + 1e-9), _WW) - slope(b * (1 - 1e-9), _WW)) < 1e-6
    at = (0.4 * b, 0.3 * b)
    check_grads(lambda u, v: kfe._speed(u, v, _WW), at, order=2, modes=("fwd", "rev"), eps=1e-5)
    assert float(jax.grad(kfe._speed)(*at, _WW)) > 0.1
    for dtype in (jnp.float32, jnp.float64):  # calm air: no NaN from the root
        assert float(jax.grad(kfe._speed)(jnp.asarray(0.0, dtype), jnp.asarray(0.0, dtype), _WW)) == 0.0


def _calm_base_column(s, smoothing, lcl=5):
    """Audit column 0 with wind ``s`` [m/s] at the cloud base only (level ``lcl``):
    DX / VCONV is 7.46 time steps at s = 0, inside the band of the TIMEC count, so TIMEC
    follows the speed at the cloud base."""
    T = jnp.asarray(_FX["T"][:1, ::-1])
    q, p = (jnp.asarray(np.asarray(_FX[k])[:1, ::-1]) for k in ("q", "p_full"))
    u = jnp.full_like(T, 2.0 * _DX / (_DT * 7.46)).at[0, lcl - 1].set(s)
    return kfe.kf_eta_para(
        u, jnp.zeros_like(T), T, q, p, jnp.asarray(_FX["dz_bu"][:1]), jnp.full_like(T, 0.05),
        jnp.asarray(_FX["rhoe_L_bu"][:1]), dt=_DT, dx=_DX, constants=_consts(_FX, "L"),
        trigger=3, warm_rain=True, cudt=5.0, smoothing=smoothing)


def test_heating_is_smooth_where_the_cloud_base_wind_turns():
    """With the oracle's root the convective time and the heating have a kink where
    the wind at the cloud base passes zero; with the default width the two one-sided
    slopes agree there, and from 0.1 m/s on nothing changes."""
    before = _DEFAULT._replace(wind_sqrt_width_m2s2=0.0)
    b = _WW ** 0.5
    slopes = {}
    for name, sm in (("before", before), ("default", _DEFAULT)):
        run = jax.jit(lambda s, sm=sm: _calm_base_column(s, sm))
        o = run(0.5 * b)
        assert bool(o["fired"][0]) and int(o["ishall"][0]) == 0 and int(o["lcl"][0]) == 5
        slopes[name] = {k: [float((jnp.sum(run(x + 1e-4)[k]) - jnp.sum(run(x - 1e-4)[k])) / 2e-4)
                            for x in (-2e-3, 2e-3, 0.5 * b)] for k in ("timec", "dtdt")}
    for k in ("timec", "dtdt"):
        lo, hi, _ = slopes["before"][k]
        assert lo * hi < 0.0 and abs(hi + lo) < 0.05 * abs(hi - lo), (k, slopes)
        lo, hi, mid = slopes["default"][k]
        assert abs(hi - lo) < 1e-2 * abs(slopes["before"][k][1] - slopes["before"][k][0]), (k, slopes)
        assert abs(mid) > 0.1 * abs(slopes["before"][k][2]), (k, slopes)  # and it does respond
    for s in (b, -2.0 * b, 5.0):
        x, y = _calm_base_column(s, before), _calm_base_column(s, _DEFAULT)
        _same_profile(x["dtdt"], y["dtdt"], f"dtdt {s}")


# --- D7is: the borrow on its own ---------------------------------------------------

def _borrow(q, m, w=_WB):
    """A padded cloud; levels without mass are outside it."""
    return kfe._borrow_c1(q, m, m > 0.0, w)


def _oracle_sweep(q, m, base):
    """WRF l.2028-2059, transcribed."""
    q = np.array(q, np.float64)
    n = len(q) - 2
    for k in range(1, n + 1):
        if q[k] < 0.0:
            up = base if k == n else k + 1
            tma, tmb = q[up] * m[up], q[k - 1] * m[k - 1]
            tmm = (q[k] - 1e-9) * m[k]
            bco = -tmm / ((tma * tma) / tmb + tmb)
            aco = bco * tma / tmb
            q[k], q[up], q[k - 1] = 1e-9, tma * (1 - aco) / m[up], tmb * (1 - bco) / m[k - 1]
    return q


def _cloud(rng, n=12):
    m = np.zeros(n + 2)
    m[1:-1] = 3e11 * rng.uniform(0.3, 1.5, n)  # layer mass [kg]
    q = np.zeros(n + 2)
    q[1:-1] = 1.5e-2 * np.exp(-np.arange(n) / 4.0) * rng.uniform(0.7, 1.3, n)
    return q, m


def test_a_profile_without_deficit_is_untouched():
    q, m = _cloud(np.random.default_rng(1))
    q[5] = _FLOOR + 0.5 * _WB * (1 + 1e-9)
    np.testing.assert_array_equal(_borrow(jnp.asarray(q), jnp.asarray(m)), q)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_borrow_conserves_water_and_is_never_negative(dtype):
    """Neighbouring dry layers, empty neighbours, a dry top, a cloud that ends below the
    column's top: the same water in and out, nothing below zero, the dry layers at the
    oracle's 1e-9 kg/kg and the others lowered by one common factor.  The oracle's sweep
    leaves negative vapour in some of these clouds, the clip alone creates water in all."""
    rng = np.random.default_rng(2)
    borrow = jax.jit(_borrow)
    oracle_negative = 0
    for i in range(300):
        q, m = _cloud(rng)
        dry = rng.choice(np.arange(2, 13), size=int(rng.integers(1, 6)), replace=False)
        q[dry] = -(10.0 ** rng.uniform(-6.5, -2.6, dry.size))
        if i % 5 == 0:
            q[10:13], m[12] = (0.0, -2e-4, -1e-3), 0.0
        assert (q * m).sum() > 0.0
        x = np.asarray(q, dtype)
        got = np.asarray(borrow(jnp.asarray(x), jnp.asarray(m, dtype)), np.float64)
        x = np.asarray(x, np.float64)
        tol = 64 * np.finfo(dtype).eps * (np.abs(x) * m).sum()
        assert abs(((got - x) * m).sum()) <= tol < ((np.maximum(x, _FLOOR) - x) * m).sum(), i
        assert got[m > 0.0].min() > 0.0 and np.array_equal(got[m == 0.0], x[m == 0.0]), i
        wet, neg = (m > 0.0) & (x > _WB), (m > 0.0) & (x < -_WB)
        ratio = got[wet] / x[wet]
        assert np.ptp(ratio) <= 8 * np.finfo(dtype).eps and np.all(got[neg] <= 1.001 * _FLOOR), i
        with np.errstate(all="ignore"):
            oracle_negative += _oracle_sweep(q, m, int(rng.integers(1, 10)))[m > 0.0].min() < 0.0
    assert oracle_negative >= 10


def test_borrow_is_continuous_and_twice_differentiable_through_its_threshold():
    """As one layer dries out the oracle jumps by 1e-9 kg/kg at zero and its slope
    from 1 to 0; the default moves from "nothing" to "filled up" inside the band."""
    q0, m = _cloud(np.random.default_rng(3))
    k, base = 6, 3
    r = np.random.default_rng(4).normal(size=q0.size)

    def f(z):  # z: the layer's vapour in bands from the floor
        q = jnp.asarray(q0).at[k].set(_FLOOR + z * _WB)
        return jnp.sum((_borrow(q, jnp.asarray(m)) - q0) * r) / _WB

    g = jax.jit(jax.grad(f))
    for z in (-0.3, 0.05, 0.4):
        check_grads(f, (z,), order=2, modes=("fwd", "rev"), eps=1e-3, rtol=1e-3)
    for z in (-0.5, 0.0, 0.5):  # joins of the band and the oracle's threshold
        assert abs(float(f(z + 1e-6) - f(z - 1e-6))) < 1e-4
        assert abs(float(g(z + 1e-6) - g(z - 1e-6))) < 1e-3
    assert abs(float(g(1.0)) - r[k]) < 1e-9 < abs(float(g(-1.0)) - r[k])

    def oracle(z):
        q = q0.copy()
        q[k] = z * _WB
        return _oracle_sweep(q, m, base)[k]

    assert oracle(-1e-6) - oracle(1e-6) == pytest.approx(1e-9, rel=1e-3)


def test_borrow_is_continuous_where_the_neighbours_of_a_dry_layer_are_empty():
    """Two dry layers above each other: as the layer above them passes zero the oracle
    hands the deficit back to the level it has just emptied.  The default changes by what
    the layer's own vapour changes, and is twice differentiable with both neighbours empty."""
    q0, m = _cloud(np.random.default_rng(5))
    k = 6
    q0[k - 1], q0[k] = -1e-4, -5e-4

    def run(x, borrow):
        q = q0.copy()
        q[k + 1] = x
        return np.asarray(borrow(q))

    xs = np.linspace(-4e-9, 4e-9, 81)
    soft = np.array([run(x, lambda q: _borrow(jnp.asarray(q), jnp.asarray(m))) for x in xs])
    hard = np.array([run(x, lambda q: _oracle_sweep(q, m, 3)) for x in xs])
    assert np.abs(np.diff(soft, axis=0)).max() <= 1.01 * (xs[1] - xs[0])
    assert np.abs(np.diff(hard, axis=0)).max() > 1e-5
    assert soft.min() >= 0.0 > hard.min()
    r = np.random.default_rng(8).normal(size=q0.size)

    def f(z):  # the neighbours, in bands
        q = jnp.asarray(q0).at[k - 1].set(z[0] * _WB).at[k + 1].set(z[1] * _WB)
        return jnp.sum((_borrow(q, jnp.asarray(m)) - q0) * r) / _WB

    check_grads(f, (jnp.zeros(2),), order=2, modes=("fwd", "rev"), eps=1e-3, rtol=1e-3)
    assert np.all(np.abs(np.asarray(jax.grad(f)(jnp.zeros(2)))) > 1e-3)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32])
def test_borrow_gradient_is_finite_for_dry_and_idle_columns(dtype):
    q0, m0 = _cloud(np.random.default_rng(6))
    dry, tiny = np.zeros_like(q0), np.full_like(q0, 1e-30)
    gap = q0.copy()
    gap[5:8] = 0.0, -1e-4, 0.0
    for name, q, m in (("empty neighbours", gap, m0), ("dry", dry, m0), ("nearly dry", tiny, m0), ("idle", q0, dry)):
        run = lambda q, m: jnp.sum(_borrow(q, m) * jnp.arange(q.size))
        v, g = jax.value_and_grad(run, argnums=(0, 1))(jnp.asarray(q, dtype), jnp.asarray(m, dtype))
        assert np.isfinite(v) and all(np.all(np.isfinite(np.asarray(x))) for x in g), name


# --- D7is: whole columns ----------------------------------------------------------

def _planted(monkeypatch, take):
    """``take`` (level from the surface -> fraction of its vapour, above 1 leaves a
    deficit) is moved at every subsidence step to a level inside the cloud (LCL 5, top
    10): three above them, for the cloud top three below."""
    step, to = kfe._upstream_step, max(take) + 3 if max(take) < 8 else min(take) - 3

    def planted(X, OMG, FXM, inc, LTOP, kk, src, dtime, EMSD, uw=None):
        out = step(X, OMG, FXM, inc, LTOP, kk, src, dtime, EMSD, uw)
        is_q = (jnp.max(jnp.abs(X)) < 1.0) & (jnp.max(X) > 1e-3)  # not theta, not condensate
        for k, f in take.items():
            d = jnp.where(is_q, f * jnp.maximum(out[k], 0.0), 0.0)
            out = out.at[k].add(-d).at[to].add(d * EMSD[to] / EMSD[k])
        return out

    monkeypatch.setattr(kfe, "_upstream_step", planted)


# The largest change of dqdt [1/s] against the oracle's borrow, measured with this test
# (level the deficit is planted in, other switches hard?): the known difference.
_PLANTED_GAP = {(5, False): 7.703771130319292e-09, (10, False): 2.6604358986277507e-09,
                (5, True): 7.20180739040609e-09, (10, True): 3.874459901117268e-09}


@pytest.mark.parametrize("take", [{5: 1.02}, {10: 1.02}, {5: 0.9, 6: 1.3, 7: 1.0}])
@pytest.mark.parametrize("hard", [False, True])
def test_column_water_closes_and_vapour_stays_nonnegative(monkeypatch, take, hard):
    """The closure's own borrow in a firing column, with the other switches at their
    defaults and hard: a dry layer in the cloud, a dry cloud top, and a layer that needs
    more than the one below holds, under a layer that holds nothing.  In the third the
    oracle's borrow leaves negative vapour; in the first two it only charges other
    levels (recorded gap)."""
    base = kfe.KF_HARD if hard else _DEFAULT
    o = _wind_column(7.3, base)
    assert bool(o["fired"][0]) and int(o["ltop"][0]) == 10
    _planted(monkeypatch, take)
    o, old = (_wind_column(7.3, base._replace(borrow_width_kgkg=w)) for w in (_WB, 0.0))
    assert bool(o["fired"][0]) and np.asarray(o["qg"]).min() >= 0.0
    assert np.asarray(o["qg"])[0, max(k for k in take if take[k] > 1.0) - 1] < 2.0 * _FLOOR  # it borrowed
    res, scale = _water(o, np.asarray(_FX["dz_bu"][:1] * _FX["rhoe_L_bu"][:1]))
    print("water residual / exchange", res / scale, "min vapour, oracle's borrow", np.asarray(old["qg"]).min())
    assert np.all(res <= 1e-12 * scale)
    if len(take) > 1:
        assert np.asarray(old["qg"]).min() < -1e-5
    else:
        got, (level,) = np.abs(np.asarray(o["dqdt"] - old["dqdt"])).max(), take
        print("PLANTED_GAP", (level, hard), repr(float(got)), "largest dqdt", np.abs(np.asarray(old["dqdt"])).max())
        assert got == pytest.approx(_PLANTED_GAP[level, hard], rel=1e-6, abs=1e-12)


def test_column_gradient_through_the_borrow_band(monkeypatch):
    """One layer ends within the band of zero vapour: the reverse-mode slope of the
    vapour tendencies is the finite-difference one."""
    r = np.random.default_rng(7).normal(size=_FX["T"].shape[1])

    def f(z):  # the layer keeps 1e-5 z of its ~ 3 g/kg
        with monkeypatch.context() as m:
            _planted(m, {5: 1.0 - 1e-5 * z})
            o = _wind_column(7.3, _DEFAULT)
        return jnp.sum(o["dqdt"][0] * r) * 1e10, o["qg"][0, 4]

    run = jax.jit(f)
    z, h = 0.5, 0.02
    left = float(run(z)[1])
    assert _FLOOR < left < _FLOOR + 0.5 * _WB and float(run(-10.0)[1]) == pytest.approx(_FLOOR, rel=1e-3)
    g = float(jax.grad(f, has_aux=True)(z)[0])
    fd = float(8 * (run(z + h)[0] - run(z - h)[0]) - (run(z + 2 * h)[0] - run(z - 2 * h)[0])) / (12 * h)
    print("vapour left", left, "slope", g, fd)
    assert abs(fd) > 0.0
    np.testing.assert_allclose(g, fd, rtol=1e-4)


def test_borrow_width_is_validated():
    with pytest.raises(ValueError, match="borrow_width_kgkg"):
        kfe.validate_kf_smoothing(_DEFAULT._replace(borrow_width_kgkg=2.1e-6))
