"""Differentiable form of the aerosol-aware WRF Thompson step (RULE 5).

The hard limit against the oracle is in ``test_thompson_wrf_aerosol_oracle.py`` and
``test_hard_limit_*`` here; this file adds what the smooth default promises: the gap to
WRF stored per fixture column, closed budgets, derivatives equal to finite differences.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm.atmosphere.physics.microphysics import thompson_wrf_aerosol as WA
from legoesm.atmosphere.physics.microphysics import thompson_wrf_smooth as SM
from legoesm.atmosphere.physics.microphysics import thompson_wrf_tables as W
from legoesm.atmosphere.physics.microphysics.thompson_wrf import thompson_wrf_step

jax.config.update("jax_enable_x64", True)

DEF, HARD = SM.ThompsonSmoothing(), SM.THOMPSON_HARD


def test_hard_and_default_differ_in_every_field():
    assert all(a != b for a, b in zip(DEF, HARD))
    SM.validate_thompson_smoothing(DEF)
    SM.validate_thompson_smoothing(HARD)


@pytest.mark.parametrize("field,value", [("temperature_width_K", -1.0),
                                         ("temperature_width_K", 11.0),
                                         ("number_rel_width", False),
                                         ("table_interpolation", 1)])
def test_illegal_widths_are_refused(field, value):
    with pytest.raises(ValueError, match=field):
        SM.validate_thompson_smoothing(DEF._replace(**{field: value}))


# ---- the freezing tables -----------------------------------------------------------
def test_freezing_is_the_table_at_its_nodes():
    """At a node (content and nuclei moved up by the mean truncation) the smooth form
    returns WRF's entry: droplets and rain, several whole degrees and decades."""
    shift = np.exp(SM._DECADE_SHIFT)
    c = W.init_constants()
    m = 37                                           # Nt_IN(37) = 1e4, T_adjust = -1
    tabs = W.freeze_h2o(m)
    rng = np.random.default_rng(1)
    i, j = rng.integers(0, 37, 200), rng.integers(0, 70, 200)
    k = rng.integers(1, 46, 200)
    nc = c["t_Nc"][0] * np.exp(c["nic1"] * j / W.NBC)
    args = (jnp.asarray(-1.0 * k), jnp.full(200, W.NT_IN[m - 1] * shift))
    mass, number = SM.freeze_cloud(jnp.asarray(W.R_C[i] * shift), jnp.asarray(nc), *args)
    np.testing.assert_allclose(mass, tabs[4][i, j, k - 1], rtol=1e-10, atol=1e-29)
    np.testing.assert_allclose(number, tabs[5][i, j, k - 1], rtol=1e-10, atol=1e-29)
    r1 = rng.integers(0, 37, 200)
    rain = SM.freeze_rain(jnp.asarray(W.R_R[i] * shift), jnp.asarray(W.N0R_EXP[r1] * shift), *args)
    for got, want in zip(rain, tabs[:4]):
        np.testing.assert_allclose(got, want[i, r1, k - 1], rtol=1e-10, atol=1e-29)


def test_freezing_has_wrfs_mean_and_the_physical_slope():
    """Over whole decades of content and nuclei and over whole degrees the mean of
    ln(freezing) equals WRF's (a node-centred interpolation is 0.4 to 0.5 above it), and
    one decade more nuclei freeze as much as one degree less, a factor e."""
    rng = np.random.default_rng(0)
    n = 4000
    c = W.init_constants()
    rc, nc = 10 ** rng.uniform(-5, -3, n), 10 ** rng.uniform(7, 8.5, n)
    k = rng.integers(12, 25, n)
    tc = -(k + rng.uniform(-0.5, 0.5, n))
    xni = 10 ** rng.uniform(2, 4, n)
    # WRF's look-up at the nuclei indices of the sample
    m = np.floor(np.log10(xni)).astype(int)
    dig = np.floor(xni / 10.0 ** m).astype(int)
    m_in = 9 * m + dig                               # 1-based Nt_IN index
    ec = np.floor(np.log10(rc)).astype(int)
    i = (np.floor(rc / 10.0 ** ec) - 1 + 9 * (ec + 6)).astype(int)
    j = np.clip(np.floor(1.5 + W.NBC * np.log(nc / c["t_Nc"][0]) / c["nic1"]).astype(int), 1, 100)
    hard = np.empty(n)
    for mm in np.unique(m_in):
        s = m_in == mm
        hard[s] = W.freeze_h2o(int(mm))[4][i[s], j[s] - 1, k[s] - 1]
    f = lambda t, x: SM.freeze_cloud(jnp.asarray(rc), jnp.asarray(nc), t, x)[0]  # noqa: E731
    tcj, xj = jnp.asarray(tc), jnp.asarray(xni)
    gap = np.log(np.asarray(f(tcj, xj)) / hard)
    print("mean ln(smooth/WRF)", gap.mean(), "+-", gap.std() / n ** 0.5, "median |.|",
          np.median(np.abs(gap)))
    assert abs(gap.mean()) < 0.05
    slope_x = jax.grad(lambda x: jnp.sum(jnp.log(f(tcj, x))))(xj) * xj * np.log(10.0)
    slope_t = -jax.grad(lambda t: jnp.sum(jnp.log(f(t, xj))))(tcj)
    np.testing.assert_allclose(slope_x, slope_t, rtol=1e-9)
    assert 0.95 < float(jnp.median(slope_x)) <= 1.001


# ---- order-2 derivatives through every crossing --------------------------------------
_RC, _NC = 2.0e-4, 6.0e7
CROSSINGS = {
    "idx_IN": lambda s: SM.freeze_cloud(_RC, _NC, -18.0, 3.0e3 * (1 + s))[0] * 1e12,
    "idx_tc": lambda s: SM.freeze_cloud(_RC, _NC, -18.5 + s, 3.3e3)[0] * 1e12,
    "idx_c": lambda s: SM.freeze_cloud(_RC * (1 + s), _NC, -18.3, 3.3e3)[1],
    "idx_n": lambda s: SM.freeze_cloud(_RC, 6.1e7 * (1 + s), -18.3, 3.3e3)[0] * 1e12,
    "idx_r": lambda s: SM.freeze_rain(3.0e-4 * (1 + s), 3.3e7, -12.2, 2.2e2)[2] * 1e8,
    "idx_r1": lambda s: SM.freeze_rain(3.3e-4, 3.0e7 * (1 + s), -12.2, 2.2e2)[3],
    "rain and cloud above 1e-6": lambda s: SM.table_threshold(1.2e-6 * (1 + s), 1e-6,
                                                              DEF.content_ln_width),
    "ssati 0.25": lambda s: SM.step(None, s, DEF.ice_supersaturation_width),
    "T 253.15": lambda s: SM.step(None, s, DEF.temperature_width_K),
    "nu_c": lambda s: SM.drop_shape(1.0e9 / 5.5 * (1 + s), 1.0e9, 15.0, DEF.number_rel_width).ccg3
    / 1e3,
    "idx_d": lambda s: SM.evaporated_droplets(1.21e-10 * (1 + s), _RC, _NC) / 1e6,
    "k of the CCN table": lambda s: WA.activ_ncloud(268.15 + s, 0.3, 2.0e8, clip_width=0.1,
                                                    interpolate_temperature=True) / 1e8,
    "w at the table's end": lambda s: WA.activ_ncloud(268.0, 0.011 + 0.01 * s, 2.0e8, clip_width=0.1,
                                                      interpolate_temperature=True) / 1e6,
    "dust floor": lambda s: WA.ice_demott(-20.0, 0.0, 0.0, 0.0, 1.29226, 5.0e5 * (1 + s),
                                          floor_width=0.1) / 1e2,
    "activation": lambda s: SM.onset(None, 5.0e-4 + 1e-2 * s, DEF.activation_onset_width),
    "first droplets lost": lambda s: SM.onset(None, 4e-5 + 1e-3 * s, DEF.evaporation_onset_width),
    "last droplets": lambda s: SM.onset(None, 0.02 + s, DEF.evaporation_end_width),
    "droplet deficit": lambda s: SM.shortfall(1.0, 0.95 * (1 + s), DEF.number_rel_width),
}


@pytest.mark.parametrize("name", CROSSINGS)
def test_second_order_gradients_at_each_crossing(name):
    f = CROSSINGS[name]
    x = jnp.zeros(())
    slope = float(jax.grad(f)(x))
    assert np.isfinite(slope) and slope != 0.0, slope
    check_grads(f, (x,), order=2, modes=("fwd", "rev"), eps=1e-5, rtol=1e-3, atol=1e-6)


def test_step_is_finite():
    """No NaN forward or backward on the fixture columns of the scheme without aerosols,
    given a CCN, dust and droplet number."""
    from pathlib import Path
    fx = np.load(Path(__file__).resolve().parents[1] / "oracle_fixtures/thompson_wrf.npz")
    keys = ("T", "p", "dz", "w", "qv", "qc", "qi", "qr", "qs", "qg", "ni", "nr")
    for tag in ("cols", "snow", "ice"):
        a = [jnp.asarray(fx[f"{tag}_in_{v}"]) for v in keys]
        one = jnp.ones_like(a[0])

        def loss(T, w, qv, qc, nc, nwfa, nifa):
            o = thompson_wrf_step(T, a[1], a[2], w, qv, qc, *a[6:], 300.0, n_sed_max=64,
                                  cloud_sed_to_rain=True, nc=nc, nwfa=nwfa, nifa=nifa)
            return (jnp.sum(o.qc + 2.0 * o.qi + 3.0 * o.qs + 1.5 * o.qr) * 1e3
                    + jnp.sum(o.pptrain + o.pptsnow))

        v, g = jax.value_and_grad(loss, argnums=tuple(range(7)))(
            a[0], a[3], a[4], a[5], 1.0e8 * one, 3.0e8 * one, 2.0e6 * one)
        print(tag, float(v), [float(jnp.abs(x).max()) for x in g])
        assert np.isfinite(float(v))
        assert all(bool(jnp.all(jnp.isfinite(x))) for x in g)
