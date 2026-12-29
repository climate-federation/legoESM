"""A level that holds only a trace of rain, snow, cloud ice or droplets follows its
column's number of fall sub-steps instead of setting it (RULE 5,
``output.trace_count_share``).  In MG2 every level sets it, and the fall speed of a
trace jumps with the size of a residue.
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
from tests.atmosphere.microphysics.unit import test_fall_substep_count_smooth as S  # noqa: E402

TRACE = MorrisonConfig._field_defaults["sed_cfl_substeps_trace"]
WIDTH, DT, NLEV, CAP, AIR = S.WIDTH, S.DT, S.NLEV, S.CAP, S.AIR
LEVEL = 3             # the level with the trace
PER_KG = 1.0e9        # particles per kg of condensate
SLOW = 0.4            # number falls at this share of the speed of the mass


def _fall(ice, c, q, trace, width=WIDTH, dtype=None, cap=CAP):
    """Full-step Courant numbers ``c`` of the mass -> ``(dq, dn, dq_v, surface mass flux,
    surface number flux, count)``; the number flux is None for ice."""
    c, q = (jnp.asarray(x, dtype) for x in (c, q))
    share = O.trace_count_share(q, trace)
    if ice:
        p_half = jnp.asarray(np.cumsum(np.r_[2.0e4, AIR * constants.g]), c.dtype) * jnp.ones_like(c[:, :1])
        f = c * jnp.diff(p_half, axis=1) / DT
        dq, dn, dqv, sfc, n = W.mg2_cloud_fallout(q, PER_KG * q, f, SLOW * f, jnp.asarray(S.CLOUD, c.dtype) * jnp.ones_like(c),
                                                  p_half, DT, cap, width, share)
        return dq, dn, dqv, sfc, None, n
    dz = jnp.full_like(c, 500.0)
    rho, v = jnp.asarray(AIR, c.dtype) / dz, c * dz / DT
    kw = dict(dt=DT, return_surface_flux=True, n_substeps_max=cap, return_substeps=True, count_width=width, count_share=share)
    dq, sfc, n = O.sedimentation_tendency(q, rho, v, dz, cfl_speed=SLOW * v, **kw)
    dn, sfc_n, _ = O.sedimentation_tendency(PER_KG * q, rho, SLOW * v, dz, cfl_speed=v, **kw)
    return dq, dn, jnp.zeros_like(dq), sfc, sfc_n, n


SPECIES = pytest.mark.parametrize("ice", (False, True), ids=("rain_snow", "ice_droplets"))


def _columns(cases, amount=0.01 * TRACE):
    """``cases``: (largest Courant number of the levels that carry the condensate, that of the trace)."""
    c, q = (np.asarray(x).copy() for x in S._columns([a for a, _ in cases]))
    c[:, LEVEL], q[:, LEVEL] = [b for _, b in cases], amount
    return c, q


def _loop(ice, c, q, n, speed=1.0):
    """``n`` equal sub-steps of one column; a level never loses more than it holds -> (d/dt, vapour, surface)."""
    stays = np.r_[1.0, np.minimum(S.CLOUD[1:] / S.CLOUD[:-1], 1.0)] if ice else np.ones(NLEV)
    mass, vapour, surface = AIR * q, np.zeros(NLEV), 0.0
    for _ in range(n):
        leaves = np.minimum(speed * c / n, 1.0) * mass
        enters = np.r_[0.0, leaves[:-1]]
        mass, vapour, surface = mass - leaves + stays * enters, vapour + (1.0 - stays) * enters, surface + leaves[-1]
    return (mass / AIR - q) / DT, vapour / AIR / DT, surface / DT


@SPECIES
def test_zero_is_mg2_and_at_the_default_the_trace_follows(ice):
    cases = ((0.4, 7.3), (1.5, 3.4), (2.6, 17.2), (3.5, 0.3))
    c, q = _columns(cases)
    for trace, setter in ((0.0, max), (TRACE, lambda a, b: a)):
        dq, dn, dqv, sfc, _, n = (None if x is None else np.asarray(x) for x in _fall(ice, c, q, trace, width=0.0))
        want = [1 + int(np.floor(setter(*x))) for x in cases]
        assert list(n) == want
        assert list(_fall(ice, c, q, trace, width=0.0, cap=1)[-1]) == want      # a single pass reports the number it would take
        for k in range(len(cases)):
            a, v, s = _loop(ice, c[k], q[k], want[k])
            for got, ref in ((dq[k], a), (dqv[k], v), (sfc[k], s), (dn[k], PER_KG * _loop(ice, c[k], q[k], want[k], SLOW)[0])):
                np.testing.assert_allclose(got, ref, rtol=1.0e-10, atol=1.0e-13 * max(np.abs(ref).max(), 1.0e-30))
    # where the trace is the slower one nothing changes, bit for bit
    a, b = (_fall(ice, c[3:], q[3:], t) for t in (0.0, TRACE))
    assert all(np.array_equal(x, y) for x, y in zip(a, b) if x is not None)


# KNOWN DIFFERENCE at the default, per column: the largest |default - MG2| of dq/dt over
# the levels (MG2: trace 0; both at the default count width), as a fraction of the
# column's largest |dq/dt|.
GAP_CASES = ((0.4, 1.5), (0.4, 7.3), (1.5, 3.4), (1.5, 17.2), (2.6, 7.3), (2.6, 17.2), (1.95, 2.6), (3.5, 0.3))
GAP = {False: [0.192928758, 0.553827198, 0.422841649, 0.854770329, 0.660634441, 0.870134988, 0.0651151633, 0.0],
       True: [0.40803297, 0.966723367, 0.369061471, 0.720966202, 0.212041807, 0.287319749, 0.0315514832, 0.0]}


def _gap(hard, soft):
    size = np.abs(hard).max(axis=1)
    return np.abs(soft - hard).max(axis=1) / np.where(size > 0.0, size, 1.0)


@SPECIES
def test_recorded_gap_at_the_default(ice):
    c, q = _columns(GAP_CASES)
    gap = _gap(*(np.asarray(_fall(ice, c, q, t)[0]) for t in (0.0, TRACE)))
    print("ice" if ice else "rain", [float(f"{x:.9g}") for x in gap])
    np.testing.assert_allclose(gap, GAP[ice], rtol=1.0e-6, atol=1.0e-12)
    assert np.all(gap[:-1] > 0.0) and gap[-1] == 0.0


def _ice_columns(**kw):
    from tests.atmosphere.microphysics.unit import test_mg2_ice_snow_oracle as T
    fx = T._fx()
    return T._run_columns(fx, T._cfg(fx)._replace(**kw))


def _cam_columns(**kw):
    from tests.atmosphere.microphysics.unit import test_mg2_rain_fall_speed_oracle as R
    fx = dict(np.load(R.FIXTURE))
    _, rows, cfg, snow = R._cases(fx)[0]
    return R._run({k: jnp.asarray(fx[f"dump_col_{k}"][rows]) for k in R.FIELDS}, float(fx["dt"]), cfg._replace(**kw), snow)


# The same on the columns of the two whole-scheme MG2 oracles, every other switch at its
# hard limit (at trace 0 they match MG2 to 1e-10 in their own tests).  A trace sets the
# number in one of the seventeen; there the net tendency is a small difference of two fluxes.
MG2_GAP = {_ice_columns: {"dq_s_dt": [0.0] * 5, "dq_i_dt": [0.0] * 5, "dq_r_dt": [0.0] * 5},
           _cam_columns: {"dq_r_dt": [0.0, 1.31562401] + [0.0] * 10}}


@pytest.mark.parametrize("columns", MG2_GAP, ids=lambda f: f.__name__.strip("_"))
def test_recorded_gap_on_the_mg2_columns(columns):
    hard, soft = columns(), columns(sed_cfl_substeps_trace=TRACE)
    gap = {key: _gap(*(np.asarray(getattr(x, key)) for x in (hard, soft))) for key in MG2_GAP[columns]}
    print(columns.__name__, {key: [float(f"{x:.9g}") for x in v] for key, v in gap.items()})
    for key, recorded in MG2_GAP[columns].items():
        np.testing.assert_allclose(gap[key], recorded, rtol=1.0e-6, atol=1.0e-12)


@SPECIES
def test_a_jump_of_the_trace_s_speed_does_not_reach_the_column(ice):
    """The size of a residue doubles its fall speed: MG2 changes the whole column."""
    before, after = (_columns(((1.5, x),)) for x in (4.2, 8.8))
    change = {}
    for trace in (0.0, TRACE):
        a, b = (np.asarray(_fall(ice, *x, trace)[0]) for x in (before, after))
        change[trace] = np.abs(b - a).max() / np.abs(a).max()
    assert change[0.0] > 1.0e-2 and change[TRACE] < 1.0e-14, change


@SPECIES
@pytest.mark.parametrize("share", (0.3, 0.5, 0.8))
def test_gradient_while_a_trace_becomes_a_setter(ice, share):
    """The amount in the level is on its way through the C2 step and its share of the
    speed takes the count through a whole number: order 2 against finite differences."""
    step = lambda t: 6.0 * t**5 - 15.0 * t**4 + 10.0 * t**3  # noqa: E731
    way = np.linspace(-0.2, 1.4, 321)
    np.testing.assert_allclose(O.trace_count_share(jnp.asarray(way) * TRACE, TRACE), step(np.clip(way, 0.0, 1.0)), atol=1.0e-14)
    c, q = _columns(((1.5, (2.0 - 0.5 * WIDTH) / step(share)),), amount=share * TRACE)
    here = jnp.asarray(np.arange(NLEV) == LEVEL)
    size = np.abs(np.asarray(_fall(ice, c, q, TRACE)[0])).max()

    def f(amount, speed):   # both as factors on the level with the trace
        return _fall(ice, jnp.where(here, speed * c, c), jnp.where(here, amount * q, q), TRACE)[0] / size

    check_grads(f, (1.0, 1.0), order=1, modes=("fwd", "rev"), eps=1.0e-6)
    check_grads(f, (1.0, 1.0), order=2, modes=("fwd", "rev"), eps=1.0e-6)
    for slope in jax.jacfwd(f, (0, 1))(1.0, 1.0):
        assert np.all(np.isfinite(slope)) and np.abs(slope).max() > 1.0e-2


@SPECIES
@pytest.mark.parametrize("alone", (False, True), ids=("in_real_snow", "nothing_but_the_trace"))
def test_no_jump_on_the_way_from_nothing_to_a_setter(ice, alone):
    """MG2 switches the level on at 1e-18 kg/kg.  Also with the trace alone: there its own fall cannot hide behind the rest."""
    amounts = np.linspace(0.0, 1.2, 40001) * TRACE
    c, q = (np.repeat(x, len(amounts), axis=0) for x in _columns(((1.5, 7.3),), amount=0.0))
    q = np.where(np.arange(NLEV) == LEVEL, amounts[:, None], 0.0 if alone else q)
    dq, dn, dqv, sfc, _, n = (None if x is None else np.asarray(x) for x in _fall(ice, c, q, TRACE))
    assert n[0] == (1 if alone else 2) and n[-1] == 8
    for x in (dq, dn, dqv, sfc[:, None]):
        way = np.abs(np.diff(x, axis=0)).max()
        assert way <= 0.02 * np.abs(x - x[0]).max(), (way, np.abs(x - x[0]).max())


@SPECIES
def test_mass_and_number_budget_of_the_column_and_of_the_trace(ice):
    cases = tuple((a, b) for a in (0.4, 1.0 - 0.5 * WIDTH, 1.5, 2.0 - 0.3 * WIDTH, 3.7) for b in (0.6, 2.3, 4.9, 19.0))
    c, q = _columns(cases)
    alone = np.where(np.arange(NLEV) == LEVEL, q, 0.0)      # nothing but the trace: a loss of it cannot hide
    for amounts in (q, alone):
        dq, dn, dqv, sfc, sfc_n, _ = _fall(ice, c, amounts, TRACE)
        store = (AIR * amounts).sum(axis=1) / DT
        np.testing.assert_allclose(((np.asarray(dq) + dqv) * AIR).sum(axis=1) + sfc, 0.0, atol=1.0e-14 * store.max())
        assert np.all(amounts + DT * np.asarray(dq) >= -1.0e-15 * amounts.max()) and np.all(np.asarray(dqv) >= 0.0)
        assert np.all(amounts + DT * np.asarray(dn) / PER_KG >= -1.0e-15 * amounts.max())
        if not ice:
            np.testing.assert_allclose((np.asarray(dn) * AIR).sum(axis=1) + sfc_n, 0.0, atol=1.0e-14 * PER_KG * store.max())
    # the trace alone: what leaves its level arrives below, and mass and number leave together
    left, left_n = (np.asarray(x)[:, LEVEL] for x in (alone + DT * np.asarray(dq), alone + DT * np.asarray(dn) / PER_KG))
    fast = np.array([SLOW * b >= 1.0 for _, b in cases])
    assert fast.any() and np.all(left[fast] <= 1.0e-15 * TRACE) and np.all(left_n[fast] <= 1.0e-15 * TRACE)
    assert np.all(left[~fast] <= left_n[~fast] + 1.0e-15 * TRACE)      # the number lags, never the mass


@SPECIES
def test_fp32_default(ice):
    c, q = _columns(((1.5, 7.3), (2.0 - 0.5 * WIDTH, 17.2), (0.4, 1.5)))
    q[1, LEVEL] = 0.4 * TRACE
    out, exact = (_fall(ice, c, q, TRACE, dtype=t) for t in (jnp.float32, jnp.float64))
    for a, b in zip(out[:4], exact):
        assert a.dtype == jnp.float32
        np.testing.assert_allclose(a, b, atol=2.0e-5 * np.abs(np.asarray(b)).max())
    grad = jax.grad(lambda q: jnp.sum(_fall(ice, c, q, TRACE, dtype=jnp.float32)[0] ** 2) * 1.0e14)(jnp.asarray(q, jnp.float32))
    assert np.all(np.isfinite(grad)) and np.abs(np.asarray(grad)).max() > 0.0


# --- the scheme --------------------------------------------------------------
def _with_traces(n_s=2.0e-10):
    """The mixed-phase column of the sibling test with nothing but traces in its upper three layers."""
    at_top = lambda trace, x: jnp.where(np.arange(NLEV) < 3, trace, x)  # noqa: E731
    return lambda hyd: hyd._replace(q_s=at_top(1.0e-16, hyd.q_s), N_s=at_top(n_s, hyd.N_s),
                                    q_r=at_top(1.0e-16, hyd.q_r), N_r=at_top(1.0e-9, hyd.N_r),
                                    q_i=at_top(1.0e-16, hyd.q_i), N_i=at_top(1.0e-6, hyd.N_i),
                                    q_c=at_top(1.0e-16, hyd.q_c), q_g=at_top(0.0, hyd.q_g))


@pytest.mark.parametrize("cfg", (S.MG2, S.MG2._replace(sed_cfl_substeps_trace=0.0), MorrisonConfig(morrison_flavor="sam")),
                         ids=("mg2", "mg2_trace_0", "sam"))
def test_every_fall_of_the_mg2_mode_reads_the_trace(monkeypatch, cfg):
    """Rain and snow (mass and number share the step of the mass), ice, droplets.  Not graupel, and
    not the SAM flavour: below 1e-14 kg/kg nothing falls there."""
    calls, fall, fallout = [], M.sedimentation_tendency, W.mg2_cloud_fallout
    monkeypatch.setattr(M, "sedimentation_tendency", lambda *a, **k: calls.append((a[0], k.get("count_share"))) or fall(*a, **k))
    monkeypatch.setattr(W, "mg2_cloud_fallout", lambda *a: calls.append((a[0], a[9])) or fallout(*a))
    sam = cfg.morrison_flavor == "sam"
    S._scheme(cfg, n_g=1.0e2 * jnp.ones((1, NLEV)) if sam else None, change=_with_traces())
    assert len(calls) == (8 if sam else 7)
    if sam or cfg.sed_cfl_substeps_trace == 0.0:
        assert all(s is None for _, s in calls)
        return
    (ice, s_i), (rain, s_r), (snow, s_s), (_, s_g), (_, s_nr), (_, s_ns), (drops, s_c) = calls
    assert s_g is None
    for mass, share in ((ice, s_i), (rain, s_r), (snow, s_s), (rain, s_nr), (snow, s_ns), (drops, s_c)):
        np.testing.assert_array_equal(share, O.trace_count_share(mass, TRACE))
    assert float(s_s.min()) < 1.0e-3 and float(s_s.max()) == 1.0


def _water_residual(out, air=400.0 * np.linspace(0.5, 1.0, NLEV)):
    """Water gained by the column of ``S._scheme`` (its layers: ``air`` kg/m^2) plus precipitation, as a share of all that moved."""
    rates = np.stack([np.asarray(getattr(out, f"dq_{x}_dt"))[0] * air for x in "vcrisg"])
    return (rates.sum() + float(out.precipitation[0])) / np.abs(rates).sum()


def _sizes_are_sound(cfg, before, out, rho=np.linspace(0.5, 1.0, NLEV)):
    """After the step no level has particles without mass, and every mean size is within MG2's bounds."""
    for x, density, lo, hi, per_m3 in (("s", cfg.rho_snow, cfg.lams_min, cfg.lams_max, 1.0),
                                       ("r", constants.rho_water, cfg.lamr_min, cfg.lamr_max, rho)):
        q, n = (np.asarray(getattr(before, f"{k}_{x}") + DT * getattr(out, f"d{k}_{x}_dt"))[0] for k in ("q", "N"))
        some = q >= 1.0e-18
        slope = np.cbrt(np.pi * density * (n / per_m3)[some] / q[some])
        assert some.any() and np.all((slope > 0.95 * lo) & (slope < 1.05 * hi)), (x, slope)
        assert np.all(np.abs(n[~some]) <= 1.0e-12 * np.asarray(getattr(before, f"N_{x}")).max()), (x, n)


def test_the_scheme_the_size_of_a_trace_does_not_move_the_column():
    """Fewer flakes in a trace of snow fall faster.  In MG2 the snow below then falls in three
    sub-steps instead of two; at the default it does not notice.  Water closes, and mass and number
    stay together (saturated over ice, so that the trace does not sublimate)."""
    change = {}
    for trace in (0.0, TRACE):
        cfg, seen = S.MG2._replace(sed_cfl_substeps_trace=trace), []
        a, b = (S._scheme(cfg, change=lambda hyd, n=n: seen.append(_with_traces(n_s=n)(hyd)) or seen[-1],
                          ice_saturated=True)[0] for n in (2.0e-10, 2.0e-8))
        for before, out in zip(seen, (a, b)):
            assert abs(_water_residual(out)) < 1.0e-14, _water_residual(out)
            _sizes_are_sound(cfg, before, out)
        change[trace] = float(jnp.abs(a.dq_s_dt - b.dq_s_dt).max() / jnp.abs(a.dq_s_dt).max())
    print(change)
    assert change[0.0] > 1.0e-2 and change[TRACE] < 1.0e-8, change


def test_flag_deck_and_leaf_carry_the_trace():
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import thread_morrison_scalars
    from legoesm.driver.run_config_yaml import load_yaml_config
    from scripts.run.run_amip import build_arg_parser, build_config_from_args
    parser = build_arg_parser()
    deck = load_yaml_config(Path(__file__).resolve().parents[4] / "config/amip/amip_production.yaml", parser)
    name = "morrison_sed_cfl_substeps_trace"
    assert deck[name] == ExperimentConfig._field_defaults[name] == TRACE > 0.0
    for trace in (TRACE, 0.0, 1.0e-12):
        cfg = build_config_from_args(parser.parse_args(["--morrison-sed-cfl-substeps-trace", str(trace)]))
        assert getattr(cfg, name) == trace
        assert thread_morrison_scalars(cfg, "morrison", MorrisonConfig()).sed_cfl_substeps_trace == trace
        assert getattr(ExperimentConfig.from_amip_config(cfg.to_amip_config()), name) == trace


@pytest.mark.parametrize("bad", (-1.0e-14, 1.0e-30, 1.0e-6, float("nan"), True))
def test_a_bad_amount_is_refused_by_routine_and_driver(bad):
    from tests.unit.test_cam6_cloud_fraction import _exp_cfg
    with pytest.raises(ValueError, match="trace"):
        O.trace_count_share(jnp.ones((1, 2)), bad)
    with pytest.raises(ValueError, match="morrison_sed_cfl_substeps_trace"):
        _exp_cfg(microphysics="morrison", morrison_warm_rain_incloud=True, morrison_sed_cfl_substeps_trace=bad).validate_strict()


def test_driver_refuses_an_amount_that_nothing_reads():
    from tests.unit.test_cam6_cloud_fraction import _exp_cfg
    name = "morrison_sed_cfl_substeps_trace"

    def complaint(**fields):
        try:
            _exp_cfg(**{"microphysics": "morrison", "morrison_warm_rain_incloud": True, **fields}).validate_strict()
        except ValueError as exc:
            return str(exc)
        return ""

    for unread in ({"morrison_sed_cfl_substeps": False}, {"morrison_warm_rain_incloud": False}, {"microphysics": "sundqvist"}):
        assert name not in complaint(**unread)
        assert f"{name}=0.0 is read only with" in complaint(**unread, **{name: 0.0})
    assert name not in complaint(**{name: 0.0})
