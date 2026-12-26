"""RULE 5 tests of atmosphere/physics/icon_nwp_util_phys.py: the smooth default.

Hard limit = ICON bitwise: test_icon_nwp_util_phys.py (all banked files, the band files included).
Here: the recorded gap of the default per column, a gap and a gradient for every switch on the band
fixtures (columns placed inside its band), jit = eager, water closure, the weights of the inversion search.
"""
import functools
import importlib.util
import json
from pathlib import Path

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.test_util import check_grads  # noqa: E402

from legoesm.atmosphere.physics import icon_nwp_util_phys as nup  # noqa: E402

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_util_phys"
FIX = PV / "banked"
GAPS = json.loads(Path(__file__).with_name("icon_nwp_util_phys_smooth_gaps.json").read_text())

_spec = importlib.util.spec_from_file_location("nwp_util_phys_smooth_gaps", PV / "port" / "smooth_gaps.py")
sg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sg)
cp, DEFAULT, HARD = sg.cp, sg.DEFAULT, sg.cp.HARD
K = 3                                      # fixtures.BAND_LEV: the level that carries the switch


@functools.lru_cache(maxsize=None)
def bank(name):
    return cp.load(FIX / f"{name}.npz")


# --------------------------------------------------------------------------- recorded gaps
@pytest.mark.parametrize("name", sorted(GAPS))
def test_recorded_gaps(name, icon_gaps):
    now = icon_gaps.measure(PV / "port" / "smooth_gaps.py", FIX)
    assert now.keys() == GAPS.keys() and now[name].keys() == GAPS[name].keys()
    for arm, out in GAPS[name].items():
        assert now[name][arm].keys() == out.keys()
        for k, rec in out.items():
            icon_gaps.check(now[name][arm][k], rec)


# --------------------------------------------------------------------------- one entry per switch
def _tend(i):
    return ("ddt_tracer_pconv", (K, i), lambda fx, st: 0.02 * fx["rho"][:, K] * fx["tracer"][:, K, i] / st["pdtime"])


def _q(name, i, step):
    return (name, (K, i), step)


# file, switch -> (width field, output that shows it, (input, trailing index, input step that crosses the band))
SWITCHES = {
    ("band_gusts", "uadd_sso_max0"): ("positive_part_rel_width", "vgust_itune1_lim100", ("u_env", (), 0.1)),
    ("band_gusts", "offset_max0"): ("positive_part_rel_width", "vgust_itune2_lim100", ("u_env", (), 0.12)),
    ("band_gusts", "gust_nonlin_min2"): ("limiter_rel_width", "vgust_itune1_lim100", ("u_10m", (), 0.2)),
    ("band_gusts", "gust_nonlin_max0"): ("positive_part_rel_width", "vgust_itune1_lim100", ("u_10m", (), 0.2)),
    ("band_gusts", "mtn_lim_min1"): ("limiter_rel_width", "vgust_itune1_lim20", ("u_10m", (), 0.4)),
    ("band_gusts", "mtn_lim_max0"): ("positive_part_rel_width", "vgust_itune1_lim20", ("u_10m", (), 0.8)),
    ("band_gusts", "tcm_floor"): ("limiter_rel_width", "ustar", ("tcm", (), 1.0e-5)),
    ("band_con_gust", "con_gust_max0"): ("positive_part_rel_width", "vgust_con", ("u_850", (), 0.2)),
    ("band_humidity", "t3_kink"): ("temperature_width_K", "rh_ifs_satpres1", ("temp", (0,), 0.1)),
    ("band_humidity", "rh_cap"): ("limiter_rel_width", "rh_ifs_clip_satpres1", ("qv", (0,), 2.0e-4)),
    ("band_phytend", "clip_qv"): ("positive_part_rel_width", "tracer_mass", _tend(0)),
    ("band_phytend", "clip_qc"): ("positive_part_rel_width", "tracer_mass", _tend(1)),
    ("band_phytend", "clip_qr"): ("positive_part_rel_width", "tracer_mass", _tend(3)),
    ("band_phytend", "vapour_deficit"): ("positive_part_rel_width", "tracer_mass", (
        "ddt_tracer_pconv", (K, 1), lambda fx, st: 0.02 * fx["rho"][:, K] * fx["tracer"][:, K, 0] / st["pdtime"])),
    ("band_phytend", "rain_max0"): ("positive_part_rel_width", "rain_con_rate_corr", ("rain_con_rate", (), 5.0e-6)),
    ("band_phytend", "snow_max0"): ("positive_part_rel_width", "snow_con_rate_corr", ("snow_con_rate", (), 2.5e-6)),
    ("band_phytend", "art_max0"): ("positive_part_rel_width", "conv_tracer", (
        "conv_tracer_tend", (K, 0), lambda fx, st: 0.02 * fx["rho"][:, K] * fx["conv_tracer"][:, K, 0] / st["pdtime"])),
    ("band_phytend", "noise_mass"): ("presence_width", "tracer_mass", _q("tracer", 6, 1.0e-9)),
    ("band_phytend", "noise_number"): ("presence_width", "tracer_number", _q("tracer", 11, 1.0e-9)),
    ("band_phytend", "set_qnr"): ("presence_width", "tracer_number", _q("ddt_tracer_pconv", 3, 1.0e-9 / 600.0)),
    ("band_phytend", "set_qns"): ("presence_width", "tracer_number", _q("ddt_tracer_pconv", 4, 1.0e-9 / 600.0)),
    # te of every level above the layer (0-based levels 0..k): moves only that layer's gradient
    ("band_inversion", "lapse_limit"): ("comparison_rel_width", "jktop1_w_inversion", ("te", (slice(0, 26),), 0.05)),
    ("band_inversion", "above_zmin"): ("comparison_rel_width", "jktop1_w_inversion", ("zsurf", (), 2.0)),
    ("band_inversion", "above_zmax"): ("comparison_rel_width", "jktop1_w_inversion", ("zsurf", (), 60.0)),
    ("band_inversion", "peak_above"): ("comparison_rel_width", "jktop1_w_inversion", ("te", (slice(0, 26),), 0.08)),
    ("band_inversion", "peak_below"): ("comparison_rel_width", "jktop1_w_inversion", ("te", (slice(0, 25),), 0.08)),
}
IDS = ["-".join(k) for k in SWITCHES]


def _columns(name, switch):
    fx, st, _ = bank(name)
    cols = np.flatnonzero(st["switch"] == switch)
    if switch == "rh_cap":                                   # a sweep: only the columns inside the band
        rec = GAPS[name]["limiter_rel_width"]["rh_ifs_clip_satpres1"]
        cols = np.array([c for c in cols if str(c) in rec])
    return fx, st, cols


def test_every_band_column_has_an_entry():
    seen = {(f, s) for f in GAPS if f.startswith("band_") for s in np.unique(bank(f)[1]["switch"])}
    assert seen == set(SWITCHES)


@pytest.mark.parametrize("name, switch", SWITCHES, ids=IDS)
def test_switch_gap_belongs_to_its_width(name, switch):
    """In the band columns of a switch its own width alone gives the whole gap; the other widths give none."""
    field, output, _ = SWITCHES[name, switch]
    _, _, cols = _columns(name, switch)
    assert cols.size >= 4
    rec = GAPS[name]
    for c in map(str, cols):
        assert rec[field][output][c] > 0.0 and rec["all"][output][c] == rec[field][output][c]
        assert not [f for f in sg.FIELDS if f != field and c in rec[f][output]]


@pytest.mark.parametrize("name, switch", SWITCHES, ids=IDS)
def test_switch_gradient_at_the_default(name, switch):
    """d(output)/d(position in the band): finite, non-zero and equal to finite differences in both AD modes
    (``check_grads``) in every band column; not the hard form's in at least three (the C1 positive part has the
    hard slope at one third of its band; the kink at t3 is weak because both saturation curves meet at 273.15 K)."""
    _, output, (inp, idx, step) = SWITCHES[name, switch]
    fx, st, cols = _columns(name, switch)
    fx = {k: v[cols] for k, v in fx.items()}
    st = dict(st, i_startidx=1, i_endidx=cols.size)
    step = np.broadcast_to(step(fx, st) if callable(step) else step, cols.shape)

    def f(s, cfg):
        d = (s * step).reshape((-1,) + (1,) * (fx[inp].ndim - 1))
        a = dict(fx, **{inp: jnp.asarray(fx[inp]).at[(slice(None), *idx)].add(jnp.broadcast_to(
            d, fx[inp].shape)[(slice(None), *idx)])})
        out = sg.outputs(name, a, st, cfg)[output]
        return out.reshape(out.shape[0], -1)
    s0 = jnp.zeros(cols.size)
    tangent = lambda cfg: np.asarray(jax.jvp(lambda s: f(s, cfg), (s0,), (jnp.ones_like(s0),))[1])  # noqa: E731
    g, h = tangent(DEFAULT), tangent(HARD)
    size = np.abs(g).max(axis=1)
    assert np.isfinite(g).all() and (size > 0.0).all()
    assert (np.abs(g - h).max(axis=1) > 1e-5 * size).sum() >= 3
    check_grads(lambda s: f(s, DEFAULT) / size[:, None], (s0,), order=1, modes=["fwd", "rev"], eps=1e-4, atol=1e-5,
                rtol=1e-5)


def test_gradients_of_the_kernels_without_a_switch():
    """swdir_s and rel_hum (WMO): derivative with respect to every input, on ordinary fixture points."""
    fx = bank("swdir")[0]
    check_grads(nup.swdir_s, tuple(jnp.asarray(fx[k][20:30]) for k in ("albedo", "swdifd_s", "sobs")), order=2,
                modes=["fwd", "rev"], rtol=1e-4)
    fx = bank("humidity")[0]
    t, q, p = (jnp.asarray(fx[k][10, 10:20]) for k in ("temp", "qv", "exner"))
    # relative steps in and out: vapour and RH span six decades on these points
    f = lambda a, b, c: jnp.log(nup.rel_hum(DEFAULT, t + 10.0 * a, q * jnp.exp(b), p * jnp.exp(c)))  # noqa: E731
    check_grads(f, (jnp.zeros(10),) * 3, order=2, modes=["fwd", "rev"], rtol=1e-4)


# --------------------------------------------------------------------------- whole fixtures
@pytest.mark.parametrize("name", ["gusts", "con_gust", "humidity", "set_qn", "phytend_twomom_detrain_dt1",
                                  "phytend_sbm_l2moment_noconv", "phytend_noconv_twomom_detrain_art", "inversion",
                                  "inversion_exact"])
def test_default_gradients_are_finite_everywhere(name):
    """Every column of the banked files, zero winds, empty cells, signed zeros and exact ties included."""
    fx, st, _ = bank(name)
    diff = {k: jnp.asarray(v) for k, v in fx.items() if k not in ("group", "pres")}

    def total(a):
        return sum(jnp.sum(v) for v in sg.outputs(name, a, st, DEFAULT).values())
    if name.startswith("inversion"):
        def total(a):                                        # noqa: F811
            z = a["z"]
            return sum(jnp.sum(w * z) for w in sg.outputs(name, a, st, DEFAULT).values())
    for k, v in jax.grad(total)(diff).items():
        assert np.isfinite(np.asarray(v)).all(), k


@pytest.mark.parametrize("name", ["gusts", "con_gust", "humidity", "set_qn", "phytend_twomom_lwf_detrain_kstart5",
                                  "phytend_art1_kstart5_partial", "inversion_shallow"])
def test_jit_equals_eager_at_the_default(name):
    fx, st, _ = bank(name)
    if name.startswith("inversion"):
        a = {k: jnp.asarray(v) for k, v in fx.items()}
        eager = nup.inversion_level_weights(DEFAULT, **a, jktop=4)
        jitted = jax.jit(lambda a: nup.inversion_level_weights(DEFAULT, **a, jktop=4))(a)
        pairs = zip(eager, jitted)
    else:
        eager, jitted = (cp.port_outputs(name, fx, st, DEFAULT, w) for w in (lambda f: f, jax.jit))
        pairs = ((eager[k][0], jitted[k][0]) for k in eager)
    for e, j in pairs:
        np.testing.assert_allclose(np.asarray(j), np.asarray(e), rtol=1e-12, atol=1e-300)


# --------------------------------------------------------------------------- water bookkeeping
def _water(case, cfg, every=False):
    """Column water [kg/m^2/s] that appears from nothing, the magnitude of all terms, and the residual the kernel
    returns.  ``case`` = (inputs, settings); gain = the convective tracers (``every``: all mass tracers), rain and snow
    after the update minus (before + dt * tendency)."""
    fx, st = case
    fx = {k: v[int(st["i_startidx"]) - 1:int(st["i_endidx"])] for k, v in fx.items()}
    _, out = cp.run_phytend(cfg, fx, dict(st, i_startidx=1, i_endidx=len(fx["rho"])))
    conv = 0 if st["inwp_convection"] == 0 else 5 if st["ldetrain_conv_prec"] else 3
    n, dt, k0 = int(st["iqm_max"]) if every else conv, float(st["pdtime"]), int(st["kstart_moist"]) - 1
    w = (fx["ddqz_z_full"] / dt)[:, k0:, None]
    m = w * fx["rho"][:, k0:, None] * fx["tracer"][:, k0:, :n]
    after = w * fx["rho"][:, k0:, None] * np.asarray(out["tracer"])[:, k0:, :n]
    tend = np.zeros_like(m)
    tend[..., :conv] = w * dt * fx["ddt_tracer_pconv"][:, k0:, :conv]
    rate = fx["rain_con_rate"] + fx["snow_con_rate"]
    paid = (np.asarray(out["rain_con_rate_corr"]) + np.asarray(out["snow_con_rate_corr"]) - rate) if conv else 0.0
    total = lambda x: x.sum(axis=(1, 2))  # noqa: E731
    return (total(after) + paid - total(m) - total(tend), total(np.abs(m)) + total(np.abs(tend)) + rate,
            np.asarray(out["water_residual"]))


def _near_exhaustion(n=400, seed=7):
    """Columns in which every convective tracer, rain and snow are within about 1 % of exhaustion, several at once."""
    fx, st, _ = bank("phytend_gscp1_detrain")
    rng, dt = np.random.default_rng(seed), float(st["pdtime"])
    c = rng.integers(int(st["i_startidx"]) - 1, int(st["i_endidx"]), n)
    fx = {k: v[c].copy() for k, v in fx.items()}
    near = lambda *s: 1.0 + rng.uniform(-0.01, 0.01, s)  # noqa: E731
    fx["tracer"][..., :5] = 10.0 ** rng.uniform(-6.0, -3.0, fx["tracer"][..., :5].shape)
    m = fx["rho"][..., None] * fx["tracer"][..., :5]
    fx["ddt_tracer_pconv"][..., :5] = -m / dt * near(*m.shape)
    x = m + dt * fx["ddt_tracer_pconv"][..., :5]
    vapour = np.maximum(0.0, x[..., 0]) + np.minimum(0.0, x).sum(-1)
    deficit = -(fx["ddqz_z_full"] / dt * np.minimum(0.0, vapour)).sum(1)
    share = rng.choice([0.0, 0.5, 1.0], n)                   # who pays: snow, both, rain
    fx["rain_con_rate"], fx["snow_con_rate"] = (deficit * s * near(n) for s in (share, 1.0 - share))
    return fx, dict(st, i_startidx=1, i_endidx=n)


PHYTEND = ["near exhaustion", *sorted(k for k in GAPS if "phytend" in k)]


def _case(name):
    return _near_exhaustion() if name == "near exhaustion" else bank(name)[:2]


@pytest.mark.parametrize("cfg", [HARD, DEFAULT], ids=["hard", "default"])
@pytest.mark.parametrize("name", PHYTEND)
def test_water_budget_closes_with_the_residual(name, cfg):
    """RULE 0, every column of every file: water after = water before + tendencies + the returned residual, to
    round-off, over all mass tracers, rain and snow; also where ICON's own clip creates water."""
    gain, size, residual = _water(_case(name), cfg, every=True)
    assert (np.abs(gain - residual) <= 1e-13 * size).all()
    assert (np.abs(residual) > 1e-12 * size).any()           # there is something to report in every file


@pytest.mark.parametrize("name", [k for k in PHYTEND if "noconv" not in k])
def test_water_created_beyond_icon_is_bounded(name):
    """Every column: against ICON the default loses no water and creates at most 1/8 of the band of each clip, i.e.
    0.125 % of the norms of the terms of each tracer, of vapour as payer, of rain and of snow (from the inputs)."""
    fx, st = case = _case(name)
    (soft, size, _), (hard, *_) = _water(case, DEFAULT), _water(case, HARD)
    c, k0 = slice(int(st["i_startidx"]) - 1, int(st["i_endidx"])), int(st["kstart_moist"]) - 1
    n, dt, e = 5 if st["ldetrain_conv_prec"] else 3, float(st["pdtime"]), 0.01 / 8.0
    m = (fx["rho"][..., None] * fx["tracer"][..., :n])[c, k0:]
    d = dt * fx["ddt_tracer_pconv"][c, k0:, :n]
    own = np.hypot(m, d).sum(-1)
    clipped = e * own - np.minimum(0.0, m + d).sum(-1)                       # upper bound of the booked mass
    vapour = np.sqrt(m[..., 0] ** 2 + d[..., 0] ** 2 + clipped ** 2)
    w = fx["ddqz_z_full"][c, k0:] / dt
    due = (w * (e * vapour - np.minimum(0.0, np.maximum(0.0, m + d)[..., 0] - clipped))).sum(1)
    most = e * ((w * (own + vapour)).sum(1) + sum(np.hypot(fx[k][c], due) for k in ("rain_con_rate", "snow_con_rate")))
    extra = soft - hard
    assert (extra >= -1e-13 * size).all() and (extra <= most + 1e-13 * size).all()
    assert name != "near exhaustion" or (extra > 0.1 * most).sum() > 20


@pytest.mark.parametrize("name", ["phytend_gscp1_detrain", "phytend_gscp2_kstart5_noacc", "band_phytend"])
def test_water_closes_wherever_it_closes_in_icon(name):
    """Votes B1, T1: the smooth clip books what it adds, so the default closes the water of the convective tracers to
    round-off in every column in which ICON does, while somebody can pay."""
    (hard, size, _), (soft, *_) = _water(bank(name)[:2], HARD), _water(bank(name)[:2], DEFAULT)
    closed = np.abs(hard) < 1e-13 * size
    if name == "band_phytend":                               # the last payer within 0.5 % of exhaustion
        closed &= bank(name)[1]["switch"] != "snow_max0"
    assert closed.sum() >= 8
    assert (np.abs(soft[closed]) < 1e-13 * size[closed]).all()
    assert name == "band_phytend" or (hard[~closed] > 0.0).all()      # what nobody can pay is created, as in ICON


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_booked_clip_parts(dtype):
    """``_split`` alone: the booked part is never above MIN(0, x) and the kept part never below MAX(0, x), also one
    rounding error inside the joins of the band, and the derivative there is that of the parabola; at exact cancellation
    it is 1/2 (less the change of the band) at every magnitude of the terms, also where their squares underflow."""
    sw, eps = nup._switches(DEFAULT), float(jnp.finfo(dtype).eps)
    scale = jnp.asarray(10.0 ** np.random.default_rng(3).uniform(-6.0, 0.0, 20000), dtype)
    edge = jnp.asarray(np.random.default_rng(4).choice([-1.0, 1.0], 20000), dtype)
    x = edge * scale * jnp.asarray(0.005 * (1.0 - eps * np.random.default_rng(5).integers(-4, 9, 20000)), dtype)
    pos, neg = nup._split(sw, None, None, x, scale)
    assert pos.dtype == neg.dtype == dtype
    assert (neg <= jnp.minimum(0.0, x)).all() and (pos >= jnp.maximum(0.0, x)).all()
    x = 0.5 - jnp.asarray(eps ** np.random.default_rng(6).uniform(0.2, 0.8, 1000), dtype)    # just below the upper join
    slope = jax.jvp(lambda t: nup._split(sw, None, None, t, jnp.full_like(x, 100.0))[1], (x,), (jnp.ones_like(x),))[1]
    np.testing.assert_allclose(slope, 0.5 - x, rtol=0.0, atol=4.0 * eps)      # W = 1: d(neg)/dx = W/2 - x
    a = jnp.asarray(10.0 ** np.arange(-30.0, 0.0), dtype)
    slope = jax.jvp(lambda t: nup._split(sw, None, None, a + t, a, t)[0], (-a,), (jnp.ones_like(a),))[1]
    np.testing.assert_allclose(slope, 0.5 - 0.01 / 8.0 / np.sqrt(2.0), rtol=1e-5)


def _every_payer_in_its_band(n=12):
    """Near-exhaustion columns whose rain and snow are both within 0.3 % of what is asked of them (the residual of a run
    without them), so that all steps of the chain sit inside their bands at once."""
    fx, st = _near_exhaustion(n, seed=11)
    fx["rain_con_rate"], fx["snow_con_rate"], e = np.zeros(n), np.zeros(n), np.linspace(-0.003, 0.003, n)
    for k, off in (("rain_con_rate", e), ("snow_con_rate", e[::-1])):
        fx[k] = np.asarray(cp.run_phytend(DEFAULT, fx, st)[1]["water_residual"]) * (1.0 + off)
    return fx, st


def test_slope_of_every_clip_inside_its_band():
    """One clip at a time, element by element: the slope of a condensate is the derivative of ``x^2/2W + x/2 + W/8``,
    ``W`` = 1 % of the norm; vapour, rain and snow have slopes strictly between ICON's 0 and 1."""
    fx, st = _every_payer_in_its_band()
    dt, n = float(st["pdtime"]), len(fx["rho"])
    j = {k: jnp.asarray(v) for k, v in fx.items() if k != "group"}
    m, d = fx["rho"][..., None] * fx["tracer"][..., :5], dt * fx["ddt_tracer_pconv"][..., :5]
    x, norm = m + d, np.hypot(m, d)
    band = 0.01 * norm
    slope = x / band + 0.5 + (0.125 - 0.5 * (x / band) ** 2) * 0.01 * d / norm

    def run(key, tangent):
        f = lambda v: cp.run_phytend(DEFAULT, dict(j, **{key: v}), st)[1]  # noqa: E731
        return jax.jvp(f, (j[key],), (jnp.asarray(tangent),))[1]
    for i in range(5):
        one = np.zeros_like(m)
        one[..., i] = 1.0 / dt
        got = np.asarray(run("ddt_tracer_pconv", one)["tracer"])[..., i] * fx["rho"]
        inside = np.abs(x[..., i]) < 0.49 * band[..., i]
        if i == 0:                                           # vapour also pays: its balance is x + the others' clips
            pays = (np.where(np.abs(x) < 0.5 * band, -(0.5 * band - np.abs(x)) ** 2 / (2.0 * band), 0.0)
                    + np.minimum(0.0, x))[..., 1:].sum(-1)
            inside = np.abs(x[..., 0] + pays) < 0.0045 * norm[..., 0]
            assert ((got > 0.02) & (got < 0.98))[inside].all()
        else:
            np.testing.assert_allclose(got[inside], slope[..., i][inside], rtol=1e-9)
        assert inside.sum() >= 20
    for k, out in (("rain_con_rate", "rain_con_rate_corr"), ("snow_con_rate", "snow_con_rate_corr")):
        got = np.asarray(run(k, np.ones(n))[out])
        assert ((got > 0.05) & (got < 0.95)).all(), (k, got)


def test_gradient_with_every_clip_inside_its_band():
    """``check_grads`` in the tendencies, tracers and incoming rates of such columns, outputs over the column's size.
    The step is far below snow's band, 6e-8 of that size."""
    fx, st = _every_payer_in_its_band(6)
    size = (np.abs(fx["rho"][..., None] * fx["tracer"][..., :5]) * fx["ddqz_z_full"][..., None]).sum((1, 2)) / 600.0
    w = (fx["rho"] * fx["ddqz_z_full"])[..., None] / 600.0

    def f(tend, tracer, rain, snow):                         # inputs as factors around 1
        a = dict(fx, ddt_tracer_pconv=fx["ddt_tracer_pconv"] * tend, tracer=fx["tracer"] * tracer,
                 rain_con_rate=fx["rain_con_rate"] * rain, snow_con_rate=fx["snow_con_rate"] * snow)
        out = cp.run_phytend(DEFAULT, {k: jnp.asarray(v) for k, v in a.items()}, st)[1]
        col = jnp.sum(w * out["tracer"], axis=1)[:, :5].T
        return jnp.stack([*col, out["rain_con_rate_corr"], out["snow_con_rate_corr"], out["water_residual"]]) / size
    one = (jnp.ones((6, 1, 5)), jnp.ones((6, 1, fx["tracer"].shape[2])), jnp.ones(6), jnp.ones(6))
    check_grads(f, one, order=1, modes=["fwd", "rev"], eps=3e-10, atol=1e-5, rtol=1e-5)


def test_last_clip_is_the_same_for_every_kind_of_tracer():
    """The smooth last clip of a mass tracer, all 132 spectral bins and the numbers, each at its own place in the band:
    value and slope of the C1 positive part ``x t (2 - t)`` with ``t = x / 1e-9``."""
    fx, st, _ = bank("phytend_sbm_l2moment_noconv")
    where = jnp.array([int(st["iqm_max"]), *st["iqbin"], *range(int(st["iqni"]), int(st["ininact"]) + 1)]) - 1
    t = jnp.linspace(0.1, 0.6, where.size)
    f = lambda v: cp.run_phytend(  # noqa: E731
        DEFAULT, dict(fx, tracer=jnp.asarray(fx["tracer"]).at[:, 10, where].set(v)), st)[1]["tracer"][:, 10, where]
    y, dy = jax.jvp(f, (1e-9 * t,), (jnp.ones_like(t),))
    np.testing.assert_allclose(y, np.broadcast_to(1e-9 * t * t * (2.0 - t), y.shape), rtol=1e-12)
    np.testing.assert_allclose(dy, np.broadcast_to(4.0 * t - 3.0 * t ** 2, y.shape), rtol=1e-12)


@pytest.mark.parametrize("name", ["phytend_gscp1_detrain", "phytend_twomom_detrain_dt1", "band_phytend"])
def test_smooth_clip_signs(name):
    """Nothing negative; no hydrometeor below ICON's value; the corrected rain and snow never above the input rates."""
    fx, st, _ = bank(name)
    hard, soft = (cp.run_phytend(c, fx, st)[1] for c in (HARD, DEFAULT))
    mass = [np.asarray(o["tracer"])[..., :5] for o in (hard, soft)]
    assert (mass[1] >= 0.0).all() and (mass[1][..., 1:] >= mass[0][..., 1:]).all()
    for k in ("rain", "snow"):
        rate = np.asarray(soft[f"{k}_con_rate_corr"])
        assert (rate >= 0.0).all() and (rate <= fx[f"{k}_con_rate"]).all()


def _vapour_column(case):
    """One quiet column in which vapour at level K passes through zero with ``s``: consumed by its own tendency, or
    by a cloud-water deficit of exactly its mass while its own tendency passes zero.  Returns (outputs of s and
    cfg as [q_v, rain, snow], each over the level's vapour mass [kg/m2/s]), and that mass."""
    fx, st, _ = bank("band_phytend")
    fx = {k: jnp.asarray(v[:1]) for k, v in fx.items()}
    st, dt = dict(st, i_startidx=1, i_endidx=1), float(st["pdtime"])
    fx["ddt_tracer_pconv"] = 0.0 * fx["ddt_tracer_pconv"]
    unit = float(fx["rho"][0, K] * fx["tracer"][0, K, 0]) / dt
    mass = unit * float(fx["ddqz_z_full"][0, K])
    if case != "with rain":
        fx = dict(fx, rain_con_rate=0.0 * fx["rain_con_rate"], snow_con_rate=0.0 * fx["snow_con_rate"])
    tend = fx["ddt_tracer_pconv"]
    if case == "cloud water deficit":
        fx["tracer"] = fx["tracer"].at[0, K, 1].set(0.0)
        tend = tend.at[0, K, 1].set(-unit)

    def f(s, cfg):
        a = dict(fx, ddt_tracer_pconv=tend.at[0, K, 0].set((s if case == "cloud water deficit" else s - 1.0) * unit))
        out = cp.run_phytend(cfg, a, st)[1]
        q = out["tracer"][0, K, 0] * fx["rho"][0, K] * fx["ddqz_z_full"][0, K] / dt
        return jnp.stack([q, out["rain_con_rate_corr"][0], out["snow_con_rate_corr"][0]]) / mass
    return f


@pytest.mark.parametrize("case", ["with rain", "no rain", "cloud water deficit"])
def test_vapour_through_zero_has_no_kink(case):
    """codex, votes 5 and 6: left and right derivatives of vapour, rain and snow agree where the balance of vapour is
    exactly zero (default), also where one of its terms is; ICON's hard form jumps by 1 there."""
    f, jump = _vapour_column(case), {}
    for tag, cfg in (("hard", HARD), ("smooth", DEFAULT)):
        d = lambda s, c=cfg: np.asarray(jax.jvp(lambda x: f(x, c), (s,), (1.0,))[1])  # noqa: E731
        jump[tag] = np.abs(d(1e-9) - d(-1e-9)).max()
    assert jump["hard"] > 0.9 and jump["smooth"] < 1e-5


def test_water_created_when_nobody_can_pay_is_bounded():
    """Vapour exactly exhausted, no rain, no snow: ICON closes at that very point, the default creates 1/8 of the
    band (0.125 % of the norm of vapour's terms) and never more; a few bands to either side both agree."""
    f = _vapour_column("no rain")
    gain = lambda s, cfg: float(np.asarray(f(s, cfg)).sum() - s)  # noqa: E731
    assert abs(gain(0.0, HARD)) < 1e-14
    first = 0.01 / 8.0 * np.sqrt(2.0)                        # kept by vapour's own clip, then a term of its second one
    peak = 0.01 / 8.0 * np.sqrt(2.0 + first ** 2)
    np.testing.assert_allclose(gain(0.0, DEFAULT), peak, rtol=1e-9)
    s = np.linspace(-0.03, 0.03, 25)
    extra = np.array([gain(x, DEFAULT) - gain(x, HARD) for x in s])
    assert (extra > -1e-14).all() and extra.max() < 1.01 * peak and np.abs(extra[np.abs(s) > 0.0075]).max() < 1e-14


# --------------------------------------------------------------------------- inversion weights
def _random_columns(n=200, seed=5):
    fx, _, _ = bank("inversion")
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(fx["z"]), n)
    fx = {k: v[pick] for k, v in fx.items()}
    fx["te"] = fx["te"] + rng.normal(0.0, 0.3, fx["te"].shape)      # noise: many candidates and near ties
    return fx


@pytest.mark.parametrize("cfg", [HARD, DEFAULT, DEFAULT._replace(comparison_rel_width=0.5)], ids=["hard", "1%", "50%"])
def test_inversion_weights_follow_the_search(cfg):
    """Against an independent forward simulation of ICON's bottom-up loop as a random search: (running, base
    index) states, one level at a time.  Both weight sets are non-negative and sum to 1."""
    fx = _random_columns()
    n, nlev = fx["z"].shape
    w_inv, w_ent = map(np.asarray, nup.inversion_level_weights(cfg, **{k: jnp.asarray(v) for k, v in fx.items()}))
    th = (fx["te"] - nup._ALVDCP * fx["qc"]) / fx["exner"]
    g = (th[:, :-1] - th[:, 1:]) / (fx["z"][:, :-1] - fx["z"][:, 1:])
    w = cfg.comparison_rel_width

    def step(x, scale):
        if w == 0.0:
            return float(x > 0.0)
        t = min(max(x / (w * scale), 0.0), 1.0)
        return t * t * (3.0 - 2.0 * t)
    for c in range(n):
        agl = fx["z"][c] - fx["zsurf"][c]
        run, done = np.zeros(nlev), np.zeros(nlev)           # weight per entrainment-zone index, search on / over
        run[-1] = 1.0
        inv = np.zeros(nlev)
        for k in range(nlev - 4, 0, -1):
            d3, d2, d1 = g[c, k - 1], g[c, k], g[c, k + 1]
            cand = (step(d2 - nup._LAPSE_LIM, abs(d2) + nup._LAPSE_LIM)
                    * step(agl[k + 1] - 100.0, abs(agl[k + 1]) + 100.0))
            peak = step(d2 - d3, abs(d2) + abs(d3)) * step(d2 - d1, abs(d2) + abs(d1))
            over = step(agl[k] - 3000.0, abs(agl[k]) + 3000.0)
            inv[k + 1] += run.sum() * cand * peak
            done += run * cand * peak
            moved, run = run.sum() * (1.0 - cand), run * cand * (1.0 - peak)
            run[k] += moved
            done, run = done + run * over, run * (1.0 - over)
        inv[-1] += 1.0 - inv.sum()
        np.testing.assert_allclose(w_inv[c], inv, rtol=0.0, atol=1e-9)
        np.testing.assert_allclose(w_ent[c], run + done, rtol=0.0, atol=1e-9)
    for x in (w_inv, w_ent):
        assert (x >= 0.0).all()
        np.testing.assert_allclose(x.sum(axis=1), 1.0, rtol=0.0, atol=1e-14)
    if w == 0.0:
        k_inv, k_ent = nup.inversion_height_index(**{k: jnp.asarray(v) for k, v in fx.items()})
        assert (w_inv[np.arange(n), np.asarray(k_inv) - 1] == 1.0).all() and np.unique(k_inv).size > 5
        assert (w_ent[np.arange(n), np.asarray(k_ent) - 1] == 1.0).all()


def test_neutral_column_has_no_inversion():
    """All gradients exactly 0, so every relative band of the search is empty: weight 1 on "none found", finite
    gradients (GLM, final review)."""
    z = jnp.linspace(4000.0, 20.0, 12)[None]
    w, back = jax.vjp(lambda te: jnp.stack(nup.inversion_level_weights(
        DEFAULT, z, jnp.zeros(1), 0.0 * z, te, 1.0 + 0.0 * z)), 300.0 + 0.0 * z)
    assert (np.asarray(w[0, 0]) == np.eye(12)[-1]).all() and np.asarray(w).sum() == 2.0
    assert np.isfinite(np.asarray(back(jnp.broadcast_to(z, w.shape))[0])).all()


# --------------------------------------------------------------------------- float32
@pytest.mark.parametrize("name", ["gusts", "humidity", "phytend_twomom_detrain_dt1", "inversion"])
def test_float32_stays_float32_with_finite_gradients(name):
    fx, st, _ = bank(name)
    a = {k: jnp.asarray(v, jnp.float32) for k, v in fx.items() if k not in ("group", "pres")}
    out = sg.outputs(name, a, st, DEFAULT)
    assert all(v.dtype == jnp.float32 for v in out.values()), {k: v.dtype for k, v in out.items()}
    g = jax.grad(lambda a: sum(jnp.sum(v * v) for v in sg.outputs(name, a, st, DEFAULT).values()))(a)
    for k, v in g.items():
        assert np.isfinite(np.asarray(v)).all(), k
