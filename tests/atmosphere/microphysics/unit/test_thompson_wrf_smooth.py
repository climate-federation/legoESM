"""Differentiable form of the aerosol-aware WRF Thompson step (RULE 5).

The hard limit against the compiled WRF is in ``test_thompson_wrf_aerosol_oracle.py``;
this file holds what the smooth default promises: the gap to WRF stored per fixture
column, closed budgets, no negative amounts, derivatives equal to finite differences.
"""
from __future__ import annotations

import functools
import importlib.util
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm.atmosphere.physics.microphysics import thompson_wrf_aerosol as WA
from legoesm.atmosphere.physics.microphysics import thompson_wrf_smooth as SM
from legoesm.atmosphere.physics.microphysics import thompson_wrf_tables as W
from legoesm.atmosphere.physics.microphysics.thompson_wrf import rslf, thompson_air_density

jax.config.update("jax_enable_x64", True)

DEF, HARD = SM.ThompsonSmoothing(), SM.THOMPSON_HARD
WATER = ("qv", "qc", "qi", "qr", "qs", "qg")


def _module(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GEN = _module(Path(__file__).resolve().parents[4]
              / "scripts/validate/oracle/thompson/make_smooth_gaps.py")
FX = GEN.load()
ONE_STEP, MANY_STEPS = GEN.sets(FX)


def test_hard_and_default_differ_in_every_field():
    assert all(a != b for a, b in zip(DEF, HARD))
    SM.validate_thompson_smoothing(DEF)
    SM.validate_thompson_smoothing(HARD)


@pytest.mark.parametrize("field,value", [("temperature_width_K", -1.0),
                                         ("temperature_width_K", 11.0),
                                         ("number_rel_width", False),
                                         ("close_water_budget", 0.0),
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


def test_freezing_has_wrfs_total_and_the_physical_slope():
    """Over whole decades of content and nuclei and over whole degrees as much water and
    as many droplets freeze as in WRF (a node-centred interpolation: 20 to 30 % more), and
    one decade more nuclei freeze as much as one degree less, a factor e."""
    rng = np.random.default_rng(0)
    n = 200000
    c = W.init_constants()
    rc, nc = 10 ** rng.uniform(-5, -3, n), 10 ** rng.uniform(7, 8.5, n)
    k = rng.integers(12, 25, n)
    tc = -(k + rng.uniform(-0.5, 0.5, n))
    xni = 10 ** rng.uniform(2, 4, n)
    # WRF's look-up at the nuclei indices of the sample
    m = np.floor(np.log10(xni)).astype(int)
    m_in = 9 * m + np.floor(xni / 10.0 ** m).astype(int)       # 1-based Nt_IN index
    ec = np.floor(np.log10(rc)).astype(int)
    i = (np.floor(rc / 10.0 ** ec) - 1 + 9 * (ec + 6)).astype(int)
    j = np.clip(np.floor(1.5 + W.NBC * np.log(nc / c["t_Nc"][0]) / c["nic1"]).astype(int), 1, 100)
    hard = np.empty((2, n))
    for mm in np.unique(m_in):
        on = m_in == mm
        tabs = W.freeze_h2o(int(mm))[4:6]
        hard[:, on] = [t[i[on], j[on] - 1, k[on] - 1] for t in tabs]
    tcj, xj = jnp.asarray(tc), jnp.asarray(xni)
    freeze = functools.partial(SM.freeze_cloud, jnp.asarray(rc), jnp.asarray(nc))
    ratio = [float(jnp.sum(x) / h.sum()) for x, h in zip(freeze(tcj, xj), hard)]
    print("total smooth/WRF: water, droplets", ratio)
    np.testing.assert_allclose(ratio, 1.0, atol=0.08)

    def ln(t, x):
        return jnp.sum(jnp.log(freeze(t, x)[0]))
    slope_x = jax.grad(ln, 1)(tcj, xj) * xj * np.log(10.0)
    np.testing.assert_allclose(slope_x, -jax.grad(ln)(tcj, xj), rtol=1e-9)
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
    "activation": lambda s: SM.onset(None, DEF.activation_onset_width * (0.5 + 10.0 * s),
                                     DEF.activation_onset_width),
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


# ---- the whole step ------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _gaps():
    return GEN.gaps()


def test_gap_to_wrf_is_the_recorded_one():
    """RULE 5: every fixture column keeps its measured mismatch, after one step and along
    the sequence, to 1e-6 with a floor of 1e-12 of the largest value the variable takes."""
    want, got = json.loads(GEN.OUT.read_text()), _gaps()
    print(GEN.summary(got))
    assert set(got) == set(want)
    bad = {}
    for tag, rec in want.items():
        assert got[tag]["names"] == rec["names"]
        for kind in ("gap", "wrf", "smooth"):
            for v, w in rec[kind].items():
                top = np.max(np.abs(FX[f"{tag.split('_')[0] if tag.startswith('seq') else tag}_"
                                       f"{'out_' if v in GEN.STATE else ''}{v}"])) \
                    if kind == "gap" else max(w)
                miss = np.abs(np.array(got[tag][kind][v]) - w)
                over = miss / (1e-6 * np.abs(w) + 1e-12 * top + 1e-300)
                if not over.max() <= 1.0:                 # also true for a NaN
                    j = int(over.argmax())
                    bad[tag, kind, v, rec["names"][j]] = (float(over[j]), w[j])
    assert not bad, bad


def _deep(a):
    """Levels 1e18 m deep: what falls out of a level in a step is below round-off."""
    return dict(a, dz=jnp.full_like(a["dz"], 1.0e18), nwfa2d=0.0 * a["nwfa2d"],
                nifa2d=0.0 * a["nifa2d"])


@pytest.mark.parametrize("tag", ONE_STEP + MANY_STEPS)
def test_water_closes_and_nothing_is_negative(tag):
    """Every level closes its water, and every column water and precipitation, to round-off,
    also with negative input vapour (column ``dry``); WRF makes water of a negative input,
    where rain meets snow or ice and where rain falls, and drops traces (R1 = 1e-12 kg/m^3
    for each of five species).  No mass, number or precipitation is negative, except a
    negative input."""
    a, dt, opt = GEN.inputs(FX, tag)
    leaks = {}
    for form, sm in (("smooth", DEF), ("wrf", HARD)):
        o = GEN.step(_deep(a), dt, opt, smoothing=sm, cloud_sed_to_rain=True)
        made = np.abs(np.asarray(sum(getattr(o, v) - a[v] for v in WATER)))
        if form == "wrf":                 # leaks other than that of a negative input
            made = np.where(np.all([np.asarray(a[v]) >= 0.0 for v in WATER], axis=0), made, 0.0)
        leaks[form] = made > (1e-15 if form == "smooth" else 10.0 * W.R1)
        print(tag, form, made.size, "levels,", int(leaks[form].sum()), "make water, at most",
              float(made.max()), "elsewhere", float(np.where(leaks[form], 0.0, made).max()))
    assert not np.any(leaks["smooth"])
    assert tag == "limits" or np.any(leaks["wrf"])
    rho = np.asarray(thompson_air_density(a["T"], a["p"], a["qv"]))
    mass, before = rho * np.asarray(a["dz"]), np.asarray(sum(a[v] for v in WATER))
    miss = {}
    for form, sm in (("smooth", DEF), ("wrf", HARD)):
        o = GEN.step(a, dt, opt, smoothing=sm, cloud_sed_to_rain=True)
        after = np.asarray(sum(getattr(o, v) for v in WATER))
        fell = np.asarray(sum(getattr(o, v) for v in GEN.PPT))
        miss[form] = np.abs(((after - before) * mass).sum(1) + fell)
        j = int(miss[form].argmax())
        print(tag, form, "column water made at most", miss[form][j], "kg/m2 of",
              (before * mass).sum(1)[j], "in", FX[f"{tag}_names"][j])
    assert np.all(miss["smooth"] <= 1e-13 * (np.abs(before) * mass).sum(1))
    o = GEN.step(a, dt, opt)
    for v in WATER + ("ni", "nr", "nc", "nwfa", "nifa") + GEN.PPT:
        x, had = np.asarray(getattr(o, v)), np.asarray(a.get(v, 0.0))
        assert np.all(np.isfinite(x)), v
        assert np.all(x >= np.minimum(had, 0.0)), (v, float(x.min()))


def test_negative_condensate_comes_back_as_it_came():
    """The processes read it as 0; it is in the result besides what they made of the 0, and
    the column closes.  WRF makes it 0: new water."""
    a, dt, opt = GEN.inputs(FX, "dt300")
    ncol, k, amount = a["T"].shape[0], 5, -1.0e-6
    put = {v: jnp.arange(ncol) % 5 == i for i, v in enumerate(WATER[1:])}     # one per column
    neg = dict(a, **{v: a[v].at[:, k].set(jnp.where(on, amount, a[v][:, k])) for v, on in put.items()})
    zero = dict(a, **{v: jnp.maximum(neg[v], 0.0) for v in put})
    o, ref, wrf = (GEN.step(x, dt, opt, smoothing=sm, cloud_sed_to_rain=True)
                   for x, sm in ((neg, DEF), (zero, DEF), (neg, HARD)))
    for v, on in put.items():
        want = np.asarray(getattr(ref, v)) + np.asarray(neg[v] - zero[v])
        np.testing.assert_allclose(np.asarray(getattr(o, v)), want, rtol=1e-12, atol=1e-18)
        assert np.count_nonzero(np.asarray(neg[v] < 0.0)) == int(on.sum()), v
        assert np.all(np.asarray(getattr(wrf, v)) >= 0.0), v
    mass = np.asarray(thompson_air_density(a["T"], a["p"], a["qv"]) * a["dz"])
    made = (np.asarray(sum(getattr(o, v) - neg[v] for v in WATER)) * mass).sum(1) \
        + np.asarray(sum(getattr(o, v) for v in GEN.PPT))
    assert np.all(np.abs(made) <= 1e-13 * (np.abs(np.asarray(sum(a[v] for v in WATER))) * mass).sum(1))


def _fog(w):
    """A saturated cloud of 25 um droplets, too thin to rain, in a bottom level 1 m deep;
    clear air above."""
    T, p = jnp.full((1, 4), 285.0), jnp.full((1, 4), 9.0e4)
    clear = {v: jnp.zeros((1, 4)) for v in GEN.FIN + GEN.AERO}
    qs = rslf(p, T)
    low = jnp.array([[1.0, 0.0, 0.0, 0.0]])
    return dict(clear, T=T, p=p, dz=jnp.array([[1.0, 50.0, 50.0, 50.0]]), w=jnp.full((1, 4), w),
                qv=qs * (0.5 + 0.5 * low), qc=8.0e-6 * low, nc=1.0e6 * low,
                nwfa=jnp.full((1, 4), 3.0e8), nifa=jnp.full((1, 4), 1.0e6),
                nwfa2d=jnp.zeros(1), nifa2d=jnp.zeros(1))


def test_dry_levels_above_a_cloud_get_no_water():
    """Levels without vapour, and one with -1e-6 kg/kg, above a cloud in an updraught of
    1 m/s: they come back as they came and the column closes.  WRF lifts them to 1e-10."""
    a = _fog(1.0)                                          # 1 % supersaturated: it condenses
    a["qv"] = (1.01 * a["qv"]).at[0, 1:].set(jnp.array([0.0, -1.0e-6, 0.0]))
    mass = np.asarray(thompson_air_density(a["T"], a["p"], a["qv"]) * a["dz"])
    made = {}
    for form, sm in (("smooth", DEF), ("wrf", HARD)):
        o = GEN.step(a, 300.0, 1, smoothing=sm, cloud_sed_to_rain=True)
        made[form] = float(np.sum(np.asarray(sum(getattr(o, v) - a[v] for v in WATER)) * mass)
                           + sum(getattr(o, v)[0] for v in GEN.PPT))
        assert float(o.qcten[0, 0]) > 0.0
        if form == "smooth":
            np.testing.assert_array_equal(np.asarray(o.qv[0, 1:]), np.asarray(a["qv"][0, 1:]))
    print("column water made [kg/m2]", made)
    assert abs(made["smooth"]) < 1e-13 * float(np.sum(np.abs(np.asarray(a["qv"])) * mass))
    assert made["wrf"] > 1e-5


def test_settling_takes_no_more_cloud_than_there_is():
    """300 s at w = 0.1 m/s, where the smooth test lets half of the droplets settle: they
    would fall several metres out of a 1 m level.  WRF has no limit just below 0.1 m/s."""
    def water(a, sm):
        o = GEN.step(a, 300.0, 1, smoothing=sm, cloud_sed_to_rain=True)
        mass = thompson_air_density(a["T"], a["p"], a["qv"]) * a["dz"]
        before = sum(float(jnp.sum(a[v] * mass)) for v in WATER)
        after = sum(float(jnp.sum(getattr(o, v) * mass)) for v in WATER)
        fell = float(sum(getattr(o, v)[0] for v in GEN.PPT))
        return o, (after + fell - before) / float(jnp.sum(a["qc"] * mass)), fell
    for w in (0.05, 0.1, 0.105):
        o, made, fell = water(_fog(w), DEF)
        print("w", w, "water made / cloud water", made, "precipitation", fell)
        assert fell > 0.0 and float(o.qc.min()) >= 0.0 and float(o.nc.min()) >= 0.0
        assert abs(made) < 1e-9
    _, made, _ = water(_fog(0.09), HARD)
    print("WRF at w = 0.09: water made / cloud water", made)
    assert made > 1.0


def test_past_the_end_of_the_graupel_tables():
    """Heavy rain of many small drops with graupel: WRF reads past its rain-graupel tables
    (the hard form returns NaN); the smooth form reads the right entry, and with WRF's
    index it keeps the last one."""
    cell = {v: jnp.full((1, 4), x) for v, x in dict(
        T=262.0, p=6.0e4, dz=1.0e15, w=0.2, qv=2.0e-3, qr=1.6e-2, nr=1.0e7, qg=1.0e-3,
        nwfa=3.0e8, nifa=1.0e6).items()}              # rain 1.2e-2 kg/m^3, idx_r1 > 33
    a = {v: cell.get(v, jnp.zeros((1, 4))) for v in GEN.FIN + GEN.AERO}
    a |= {v: jnp.zeros(1) for v in ("nwfa2d", "nifa2d")}
    assert np.isnan(np.asarray(GEN.step(a, 60.0, 1, smoothing=HARD).T)).all()

    for own in (True, False):
        def frozen(qr, own=own):
            o = GEN.step(dict(a, qr=qr), 60.0, 1, cloud_sed_to_rain=True,
                         smoothing=DEF._replace(own_graupel_entry=own))
            return jnp.sum(o.qg + o.qi), o
        (total, o), slope = jax.value_and_grad(frozen, has_aux=True)(a["qr"])
        assert np.isfinite(float(total)) and np.all(np.isfinite(slope)) and np.any(slope != 0.0)
        left = np.asarray(sum(getattr(o, v) - a[v] for v in WATER))
        print("own entry", own, "qg", np.asarray(o.qg)[0, 0], "qr", np.asarray(o.qr)[0, 0],
              "water made", left[0, 0])
        assert np.abs(left).max() < 1e-11


@pytest.mark.parametrize("T,table", [(262.0, "tmr_racg"), (285.0, "tcg_racg")])
def test_own_graupel_entry_belongs_to_the_rain_of_the_level(T, table, monkeypatch):
    """The derivative with respect to the table shows the one entry a step reads: that of
    the level's rain content and exponential intercept, WRF's is four intercepts further."""
    from legoesm.atmosphere.physics.microphysics import thompson_wrf as TW
    a = {v: jnp.full((1, 4), x) for v, x in dict(
        {v: 0.0 for v in GEN.FIN + GEN.AERO}, T=T, p=8.0e4, dz=1.0e15, w=0.2, qr=1.0e-3, nr=3.0e4,
        qg=1.0e-3, nwfa=3.0e8, nifa=1.0e6).items()}
    a |= {v: jnp.zeros(1) for v in ("nwfa2d", "nifa2d")}
    a["qv"] = rslf(a["p"], a["T"])
    tables = TW._tables

    def read(own):
        def graupel(t):
            monkeypatch.setattr(TW, "_tables", lambda *x: dict(tables(*x), **{table: t}))
            return GEN.step(a, 1.0, 1, smoothing=HARD._replace(own_graupel_entry=own)).qg[0, 0]
        at = np.argwhere(np.asarray(jax.grad(graupel)(jnp.asarray(tables("float64", True)[table]))))
        assert len(at) == 1, at
        return at[0]
    own, wrf = read(True), read(False)
    rho = float(thompson_air_density(a["T"], a["p"], a["qv"])[0, 0])
    rain, drops = 1.0e-3 * rho, 3.0e4 * rho
    intercept = drops * (np.pi * W.RHO_W * drops / rain) ** (1.0 / 3.0)    # N0 = N lambda
    assert W.R_R[own[3]] <= rain < W.R_R[own[3] + 1]
    assert W.N0R_EXP[own[2]] <= intercept < W.N0R_EXP[own[2] + 1]
    assert tuple(wrf) == (own[0], own[1], own[2] + W.IDX_BG1 - 1, own[3])


def test_a_slowly_condensing_cloud_keeps_its_droplets():
    """A saturated cloud in which little condenses per step: WRF activates droplets as soon
    as anything condenses.  60 steps of 20 s; with ``activation_onset_width = 1e-3`` the
    cloud kept 43 % of WRF's water and 22 % of its droplets."""
    a, _, opt = GEN.inputs(FX, "dt60")
    j = [str(n) for n in FX["dt60_names"]].index("evaporating_cloud")
    a = {v: x[j:j + 1] for v, x in a.items()}
    mass = thompson_air_density(a["T"], a["p"], a["qv"]) * a["dz"]

    def left(sm):
        state, _ = GEN.sequence(a, 0.0, 20.0, opt, 60, 60, smoothing=sm)
        return [float(jnp.sum(state[v][0] * mass)) for v in ("qc", "nc")]
    wrf, mine = left(HARD), left(DEF)
    print("cloud water [kg/m2] and droplets [1/m2]: hard", wrf, "smooth", mine)
    np.testing.assert_allclose(mine, wrf, rtol=0.05)


def test_a_limit_cuts_the_drop_number_with_the_mass():
    """Graupel melts and is swept up by rain until it is gone: the drops made per kg of it
    are those of a short step (1.4 times as many when a limit scales the masses only)."""
    cell = dict(T=283.0, p=8.0e4, dz=1.0e18, w=0.2, qr=1.0e-3, nr=2.0e3, qg=1.0e-4,
                nwfa=3.0e8, nifa=1.0e6)
    a = {v: jnp.full((1, 4), cell.get(v, 0.0)) for v in GEN.FIN + GEN.AERO}
    a |= {v: jnp.zeros(1) for v in ("nwfa2d", "nifa2d")}
    a["qv"] = rslf(a["p"], a["T"])

    def lost_and_made(dt):
        o, dry = (GEN.step(dict(a, qg=g * a["qg"]), dt, 1, cloud_sed_to_rain=True)
                  for g in (1.0, 0.0))
        return float((a["qg"] - o.qg)[0, 0]), float((o.nr - dry.nr)[0, 0])
    mass, drops = lost_and_made(1.0)
    all_mass, all_drops = lost_and_made(1.4 * cell["qg"] / mass)
    assert 0.0 < mass < all_mass == cell["qg"]
    print("drops per kg, long / short step", all_drops / all_mass / (drops / mass))
    np.testing.assert_allclose(all_drops / all_mass, drops / mass, rtol=1e-9)


@pytest.mark.parametrize("tag", ONE_STEP)
def test_reverse_derivatives_are_finite(tag):
    """With respect to every input but dz.  Not jitted: XLA needs minutes for the reverse
    mode of the whole step on a CPU (also without aerosols)."""
    a, dt, opt = GEN.inputs(FX, tag)
    wrt = tuple(v for v in GEN.FIN + GEN.AERO if v != "dz")

    def loss(b):
        o = GEN.step(dict(a, **b), dt, opt)
        return (sum(jnp.sum(getattr(o, v)) for v in WATER) * 1e3 + jnp.sum(o.T)
                + 1e-6 * jnp.sum(o.ni + o.nr) + 1e-8 * jnp.sum(o.nc + o.nwfa + o.nifa)
                + sum(jnp.sum(getattr(o, v)) for v in GEN.PPT))
    g = jax.grad(loss)({v: a[v] for v in wrt})
    print(tag, {v: float(jnp.abs(x).max()) for v, x in g.items()})
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in g.values())


# ---- the derivatives a seeding study needs ----------------------------------------------
def _after(a, heat, dt, opt, nstep):
    """Ice number, cloud water and precipitation of each column after ``nstep`` steps."""
    state, ppt = GEN.sequence(a, heat, dt, opt, nstep, nstep)
    out = GEN.column_sums(a, *({v: x[0] for v, x in t.items()} for t in (state, ppt)))
    return jnp.stack([out[k] for k in GEN.SUMS], -1)


def _slopes(f, h):
    """f(0), its forward derivative, and the central difference over +-h."""
    zero = jnp.zeros(())
    f = jax.jit(f)
    value, slope = jax.jvp(f, (zero,), (jnp.ones(()),))
    return tuple(np.asarray(x) for x in (value, slope, (f(zero + h) - f(zero - h)) / (2.0 * h)))


@pytest.mark.parametrize("control", ["nifa", "nwfa", "w"])
def test_twenty_minutes_of_arctic_cloud_against_finite_differences(control):
    """60 steps with cloud-top cooling, three Arctic columns: the derivatives of ice number,
    cloud water and precipitation with respect to ln(dust), ln(CCN) at the start and to the
    updraught equal central differences to 1e-4."""
    a, dt, opt = GEN.inputs(FX, "seq")
    names = [str(n) for n in FX["seq_names"]]
    on = np.array([i for i, n in enumerate(names) if n.startswith("arctic")])
    assert len(on) == 3
    a, heat = {v: x[on] for v, x in a.items()}, jnp.asarray(FX["seq_dTdt"])[on] * dt

    def f(s):
        moved = a["w"] + s if control == "w" else a[control] * jnp.exp(s)
        return _after(dict(a, **{control: moved}), heat, dt, opt, int(FX["seq_steps"][-1]))
    value, slope, diff = _slopes(f, 1e-5)
    for n, v, x, d in zip(np.array(names)[on], value, slope, diff):
        print(control, n, dict(zip(GEN.SUMS, zip(v, x, d))))
    assert np.all(np.abs(diff - slope) <= 1e-4 * np.abs(slope) + 1e-9 * np.abs(value).max(0))
    if control == "nifa":
        ice, cloud = GEN.SUMS.index("ice_number"), GEN.SUMS.index("cloud_water")
        seeded = list(np.array(names)[on]).index("arctic_seeded")
        assert slope[seeded, ice] > 0.3 * value[seeded, ice]
        assert slope[seeded, cloud] < -0.2 * value[seeded, cloud]
        # it also predicts a finite change: +-20 % more dust
        far = np.asarray(f(0.2) - f(-0.2))[seeded] / 0.4
        np.testing.assert_allclose(far[[ice, cloud]], slope[seeded, [ice, cloud]], rtol=0.1)


def _ice_fog():
    """Supercooled fog from the ground to 400 m at 249 K, cooled by 5 K/h, no ice yet, with
    the aerosols ``thompson_init`` gives when there are no data, and no dust source."""
    a, dt, opt = GEN.inputs(FX, "seq")
    j = [str(n) for n in FX["seq_names"]].index("arctic_cold_hi")
    a = {v: x[j:j + 1] for v, x in a.items()}
    z = jnp.cumsum(a["dz"], -1) - 0.5 * a["dz"]
    fog, none = z < 400.0, jnp.zeros_like(z)
    nwfa, nifa, _ = WA.wrf_aerosol_profiles(z)
    a |= dict(nwfa=nwfa, nifa=nifa, nwfa2d=jnp.zeros(1), nifa2d=jnp.zeros(1), qi=none, ni=none,
              qs=none, qc=jnp.where(fog, 1.0e-4, 0.0), nc=jnp.where(fog, 6.0e7, 0.0),
              qv=jnp.where(fog, 1.002 * rslf(a["p"], a["T"]), a["qv"]))
    return a, jnp.where(fog, -5.0 * dt / 3600.0, 0.0), dt, opt


def test_the_first_emitted_dust_acts():
    """WRF counts at least 0.5 dust particles per cm^3; its default profile lies above that
    (0.65 per cm^3 aloft), so the smooth form has WRF's full slope there, and a surface
    source that starts from zero raises the ice number and lowers the cloud water."""
    a, heat, dt, opt = _ice_fog()
    aloft = float(a["nifa"][0, -1])

    def ln_n(s):
        return jnp.log(WA.ice_demott(-20.0, 0.0, 0.0, 0.0, 1.0, aloft * jnp.exp(s),
                                     floor_width=DEF.number_rel_width))
    np.testing.assert_allclose(jax.grad(ln_n)(0.0), 0.0264 * 20.0 + 0.0033, rtol=1e-3)

    def f(s):                             # 1 = 1000 particles per kg and second
        return _after(dict(a, nifa2d=a["nifa2d"] + 1.0e3 * s), heat, dt, opt, 60)
    value, slope, diff = _slopes(f, 1e-4)
    print("dust source", dict(zip(GEN.SUMS, zip(value[0], slope[0], diff[0]))))
    np.testing.assert_allclose(diff, slope, rtol=1e-4)
    assert slope[0, 0] > 1e-3 * value[0, 0] and slope[0, 1] < 0.0
