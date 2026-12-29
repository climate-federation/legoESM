"""The number of fall sub-steps of rain, snow and cloud ice comes from MG2's cap of the
fall speed (RULE 5, ``_warm_rain.mg2_fall_speed_cap``).  MG2 takes it from the fastest
level of the column, where the speed of a trace jumps with the size of a residue.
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

WIDTH, DT, NLEV, CAP, AIR = S.WIDTH, S.DT, S.NLEV, S.CAP, S.AIR
LEVEL, TRACE = 3, 1.0e-16   # the level with the trace [kg/kg]
PER_KG, SLOW = 1.0e9, 0.4   # particles per kg of condensate; their speed over that of the mass


def _fall(ice, c, q, top, width=WIDTH, dtype=None):
    """Courant numbers ``c`` of the mass, ``top`` of the cap (None = MG2) -> ``(dq, dn, dq_v, surface mass
    flux, surface number flux, count)``; the number flux is None for ice."""
    c, q = (jnp.asarray(x, dtype) for x in (c, q))
    top = None if top is None else jnp.asarray(top, c.dtype)
    if ice:
        p_half = jnp.asarray(np.cumsum(np.r_[2.0e4, AIR * constants.g]), c.dtype) * jnp.ones_like(c[:, :1])
        per = jnp.diff(p_half, axis=1) / DT
        dq, dn, dqv, sfc, n = W.mg2_cloud_fallout(q, PER_KG * q, c * per, SLOW * c * per, jnp.asarray(S.CLOUD, c.dtype) * jnp.ones_like(c),
                                                  p_half, DT, CAP, width, None if top is None else top * per)
        return dq, dn, dqv, sfc, None, n
    dz = jnp.full_like(c, 500.0)
    rho, v = jnp.asarray(AIR, c.dtype) / dz, c * dz / DT
    kw = dict(dt=DT, return_surface_flux=True, n_substeps_max=CAP, return_substeps=True, count_width=width,
              count_speed=None if top is None else top * dz / DT)
    dq, sfc, n = O.sedimentation_tendency(q, rho, v, dz, cfl_speed=SLOW * v, **kw)
    dn, sfc_n, _ = O.sedimentation_tendency(PER_KG * q, rho, SLOW * v, dz, cfl_speed=v, **kw)
    return dq, dn, jnp.zeros_like(dq), sfc, sfc_n, n


SPECIES = pytest.mark.parametrize("ice", (False, True), ids=("rain_snow", "ice"))


def _columns(cases):
    """``cases``: largest Courant numbers of the condensate and of the cap -> ``c, q, top``."""
    c, q = (np.asarray(x) for x in S._columns([a for a, _ in cases]))
    return c, q, np.array([b for _, b in cases])[:, None] * (0.9 + 0.1 * S.SPEED)


def _loop(ice, c, q, n):
    """``n`` equal sub-steps of one column -> (d/dt, vapour, surface)."""
    stays = np.r_[1.0, np.minimum(S.CLOUD[1:] / S.CLOUD[:-1], 1.0)] if ice else np.ones(NLEV)
    mass, vapour, surface = AIR * q, np.zeros(NLEV), 0.0
    for _ in range(n):
        leaves = c / n * mass
        enters = np.r_[0.0, leaves[:-1]]
        mass, vapour, surface = mass - leaves + stays * enters, vapour + (1.0 - stays) * enters, surface + leaves[-1]
    return (mass / AIR - q) / DT, vapour / AIR / DT, surface / DT


CASES = ((0.4, 1.5), (0.4, 7.3), (1.5, 3.4), (2.6, 17.2), (1.97, 2.02), (3.5, 3.95))


@SPECIES
def test_the_cap_alone_sets_the_number(ice):
    c, q, top = _columns(CASES)
    for given, setter in ((None, 0), (top, 1)):
        dq, dn, dqv, sfc, _, n = (None if x is None else np.asarray(x) for x in _fall(ice, c, q, given, width=0.0))
        want = [1 + int(np.floor(x[setter])) for x in CASES]
        assert list(n) == want
        for k in range(len(CASES)):
            a, v, s = _loop(ice, c[k], q[k], want[k])
            for got, ref in ((dq[k], a), (dqv[k], v), (sfc[k], s), (dn[k], PER_KG * _loop(ice, SLOW * c[k], q[k], want[k])[0])):
                np.testing.assert_allclose(got, ref, rtol=1.0e-10, atol=1.0e-13 * max(np.abs(ref).max(), 1.0e-30))


# KNOWN DIFFERENCE at the default, per column: the largest |default - MG2| of dq/dt over the
# levels, both at the default count width, as a fraction of the column's largest |dq/dt|.
GAP = {False: [0.131559858, 0.208402191, 0.151970623, 0.233690663, 0.00214562035, 0.0455855549],
       True: [0.145940533, 0.232741787, 0.208820469, 0.171375804, 0.00306887022, 0.0222499889]}


def _gap(hard, soft, size=None):
    size = np.abs(hard if size is None else size).max(axis=1)
    return np.abs(soft - hard).max(axis=1) / np.where(size > 0.0, size, 1.0)


@SPECIES
def test_recorded_gap_at_the_default(ice):
    c, q, top = _columns(CASES)
    gap = _gap(*(np.asarray(_fall(ice, c, q, t)[0]) for t in (None, top)))
    print("ice" if ice else "rain", [float(f"{x:.9g}") for x in gap])
    np.testing.assert_allclose(gap, GAP[ice], rtol=1.0e-6, atol=1.0e-12)


def _ice_columns(**kw):
    from tests.atmosphere.microphysics.unit import test_mg2_ice_snow_oracle as T
    fx = T._fx()
    return T._run_columns(fx, T._cfg(fx)._replace(**kw)), {x: fx[f"col_q_{x}"] / float(fx["dt"]) for x in "rs"}


def _cam_columns(**kw):
    from tests.atmosphere.microphysics.unit import test_mg2_rain_fall_speed_oracle as R
    fx = dict(np.load(R.FIXTURE))
    _, rows, cfg, snow = R._cases(fx)[0]
    a, dt = {k: jnp.asarray(fx[f"dump_col_{k}"][rows]) for k in R.FIELDS}, float(fx["dt"])
    return R._run(a, dt, cfg._replace(**kw), snow), {"r": np.asarray(a["q_r"]) / dt}


# The same on the columns of the two whole-scheme MG2 oracles, every other switch at its hard
# limit (with MG2's own number they match MG2 to 1e-10 in their own tests), as a fraction of the
# largest amount in the column per time step.  Above 1 in the CAM columns: there one step makes
# and drops several times the rain that the column holds, and how much of it is still in the air
# at the end depends on the number of sub-steps.
MG2_GAP = {_ice_columns: {"s": [0.0950539023, 0.146822619, 0.132111971, 2.07782021e-07, 0.00599694517],
                          "r": [0.117382019, 6.41814534e-12, 0.0, 1.8433136e-06, 1.26039176e-09]},
           _cam_columns: {"r": [0.617199756, 0.166048751, 1.03730678, 0.253659914, 0.998452396, 0.82501167,
                                4.72034241, 2.80088451, 2.47084331, 2.0116013, 2.9424731, 1.83861652]}}


@pytest.mark.parametrize("columns", MG2_GAP, ids=lambda f: f.__name__.strip("_"))
def test_recorded_gap_on_the_mg2_columns(columns):
    (hard, amount), (soft, _) = columns(sed_cfl_substeps_from_cap=False), columns(sed_cfl_substeps_from_cap=True)
    gap = {x: _gap(*(np.asarray(getattr(o, f"dq_{x}_dt")) for o in (hard, soft)), amount[x]) for x in MG2_GAP[columns]}
    print(columns.__name__, {x: [float(f"{y:.9g}") for y in v] for x, v in gap.items()})
    for x, recorded in MG2_GAP[columns].items():
        np.testing.assert_allclose(gap[x], recorded, rtol=1.0e-6, atol=1.0e-12)


@pytest.mark.parametrize("species,slope,speeds", (
    ("rain", (MorrisonConfig._field_defaults["lamr_min"], 1.0e6), W.mg2_rain_fall_speeds),
    ("snow", (1.0e2, 1.0e6), W.mg2_snow_fall_speeds), ("ice", (1.0e2, 1.0e6), W.mg2_ice_fall_speeds)))
@pytest.mark.parametrize("dtype", (jnp.float64, jnp.float32), ids=("fp64", "fp32"))
def test_no_particle_falls_faster_than_the_cap(species, slope, speeds, dtype):
    """So the number is always large enough; snow and ice do reach the cap."""
    rho = jnp.geomspace(0.005, 1.4, 60, dtype=dtype)[:, None]
    fall = jnp.stack(speeds(jnp.geomspace(*slope, 400, dtype=dtype)[None, :], rho, S.MG2))
    cap = W.mg2_fall_speed_cap(species, rho, S.MG2)
    assert bool(jnp.all(fall <= cap)) and (species == "rain" or bool(jnp.all((fall == cap).any(axis=(0, 2)))))


@SPECIES
@pytest.mark.parametrize("below", (0.6, 0.02, 0.0), ids=("in_band", "near_its_end", "at_the_crossing"))
def test_gradient_while_the_number_changes(ice, below):
    """In the cap (the air density), the amount and the speed: order 1 and 2 against finite differences."""
    c, q, top = _columns(((1.5, 4.0 - below * WIDTH),))
    size = np.abs(np.asarray(_fall(ice, c, q, top)[0])).max()

    def f(cap, amount, speed):
        return _fall(ice, speed * c, amount * q, cap * top)[0] / size

    at = (jnp.asarray(1.0), jnp.ones(NLEV), jnp.asarray(1.0))
    check_grads(f, at, order=1, modes=("fwd", "rev"), eps=1.0e-6)
    # the third derivative of the C2 step jumps at the crossing: a first-order difference there
    check_grads(f, at, order=2, modes=("fwd", "rev"), eps=1.0e-6 if below else 1.0e-7, atol=None if below else 1.0e-2)
    for slope in jax.jacfwd(f, (1, 2))(*at) + ((jax.jacfwd(f)(*at),) if below == 0.6 else ()):
        assert np.all(np.isfinite(slope)) and np.abs(slope).max() > 1.0e-2


@SPECIES
def test_mass_and_number_budget_of_the_column(ice):
    c, q, top = _columns(CASES)
    dq, dn, dqv, sfc, sfc_n, _ = _fall(ice, c, q, top)
    store = (AIR * q).sum(axis=1) / DT
    np.testing.assert_allclose(((np.asarray(dq) + dqv) * AIR).sum(axis=1) + sfc, 0.0, atol=1.0e-14 * store.max())
    assert np.all(q + DT * np.asarray(dq) >= 0.0) and np.all(np.asarray(dqv) >= 0.0) and np.all(q + DT * np.asarray(dn) / PER_KG >= 0.0)
    if not ice:
        np.testing.assert_allclose((np.asarray(dn) * AIR).sum(axis=1) + sfc_n, 0.0, atol=1.0e-14 * PER_KG * store.max())


@SPECIES
def test_fp32_default(ice):
    c, q, top = _columns(CASES)
    out, exact = (_fall(ice, c, q, top, dtype=t) for t in (jnp.float32, jnp.float64))
    for a, b in zip(out[:4], exact):
        assert a.dtype == jnp.float32
        np.testing.assert_allclose(a, b, atol=2.0e-5 * np.abs(np.asarray(b)).max())


@SPECIES
def test_a_non_finite_speed_is_reported_as_without_the_cap(ice):
    """The strict gate reads the count: a column without a sound speed must not look like one."""
    c, q, top = _columns(((1.5, 3.4), (1.5, 3.4)))
    c = np.where((np.arange(2)[:, None] == 1) & (np.arange(NLEV) == LEVEL), np.nan, c)
    (*_, own), (dq, *_, n) = (_fall(ice, c, q, t) for t in (None, top))
    assert int(n[0]) == 4 and int(n[1]) == int(own[1]) != 4 and np.all(np.isfinite(dq[0]))


# --- the scheme --------------------------------------------------------------
def _column(cfg, n_trace=2.0e-10, warmer=0.0, n_g=None):
    """The mixed-phase column of the sibling test with only a trace of rain, snow and ice in its upper
    three layers, saturated over ice so that they stay -> output, column residual over all water that moved."""
    one, at_top = jnp.ones((1, NLEV)), lambda trace, x: jnp.where(np.arange(NLEV) < 3, trace, x)
    dz, rho = 400.0 * one, jnp.linspace(0.5, 1.0, NLEV)[None, :]
    p_half = 3.0e4 + jnp.concatenate([0.0 * one[:, :1], jnp.cumsum(constants.g * rho * dz, axis=1)], axis=1)
    p, T, Q = 0.5 * (p_half[:, 1:] + p_half[:, :-1]), (265.0 + warmer) * one, jnp.asarray(S.Q)[None, :]
    hyd = O.HydrometeorState(q_c=at_top(TRACE, Q), q_r=at_top(TRACE, Q), q_i=at_top(TRACE, 0.1 * Q), q_s=at_top(TRACE, Q),
                             q_g=at_top(0.0, Q), N_c=1.0e8 * one, N_r=at_top(1.0e-9, 1.0e3 * one),
                             N_i=at_top(1.0e-6, 1.0e4 * one), N_s=at_top(n_trace, 2.0e3 * one), N_g=n_g)
    from legoesm.thermo import saturation_mixing_ratio_ice
    out = M.morrison_microphysics(T, saturation_mixing_ratio_ice(265.0 * one, p), hyd, p, p_half, rho, dz, DT, cfg,
                                  cloud_fraction=0.4 * one)
    rates = np.stack([np.asarray(getattr(out, f"dq_{x}_dt") * rho * dz) for x in "vcrisg"])
    return out, (rates.sum() + float(out.precipitation[0])) / np.abs(rates).sum()


def test_the_size_of_a_trace_does_not_move_the_column():
    """Fewer flakes in a trace of snow fall faster.  In MG2 the snow below then falls in more sub-steps; at
    the default it does not notice.  Water closes either way."""
    change = {}
    for from_cap in (False, True):
        (a, ra), (b, rb) = (_column(S.MG2._replace(sed_cfl_substeps_from_cap=from_cap), n_trace=n) for n in (2.0e-10, 2.0e-8))
        assert max(abs(ra), abs(rb)) < 1.0e-14, (ra, rb)
        change[from_cap] = float(jnp.abs(a.dq_s_dt - b.dq_s_dt).max() / jnp.abs(a.dq_s_dt).max())
    print(change)
    assert change[False] > 1.0e-2 and change[True] < 1.0e-8, change


MODES = {"mg2": S.MG2, "mg2_own_number": S.MG2._replace(sed_cfl_substeps_from_cap=False),
         "bulk_speeds": S.MG2._replace(fall_speed_scheme="bulk_qpower"), "sam": MorrisonConfig(morrison_flavor="sam")}


@pytest.mark.parametrize("mode", MODES)
def test_rain_snow_and_ice_of_the_mg2_mode_read_the_cap(monkeypatch, mode):
    """Mass and number alike.  Graupel and droplets keep their own speed, and so do the other modes."""
    calls, fall, fallout = [], M.sedimentation_tendency, W.mg2_cloud_fallout
    monkeypatch.setattr(M, "sedimentation_tendency", lambda *a, **k: calls.append((k.get("count_speed"), a[1])) or fall(*a, **k))
    monkeypatch.setattr(W, "mg2_cloud_fallout", lambda *a: calls.append((a[9] if len(a) > 9 else None, None)) or fallout(*a))
    cfg = MODES[mode]
    _column(cfg, n_g=1.0e2 * jnp.ones((1, NLEV)) if mode == "sam" else None)
    if mode != "mg2":
        assert len(calls) >= 7 and all(x is None for x, _ in calls)
        return
    (ice, _), (rain, rho), (snow, _), (graupel, _), (n_rain, _), (n_snow, _), (drops, _) = calls
    assert graupel is None and drops is None
    for speed, species in ((rain, "rain"), (snow, "snow"), (n_rain, "rain"), (n_snow, "snow"), (ice / (constants.g * rho), "ice")):
        np.testing.assert_allclose(speed, {"rain": 9.1}.get(species, 1.2) * (cfg.rho_su / rho) ** 0.54, rtol=1.0e-14)
    calls.clear()
    _column(cfg._replace(sed_cfl_substeps=False))      # one pass: ice, too, reports the number for its actual speed
    assert calls[0][0] is None


def test_flag_deck_and_leaf_carry_the_switch():
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.physics_pipeline import thread_morrison_scalars
    from legoesm.driver.run_config_yaml import load_yaml_config
    from scripts.run.run_amip import build_arg_parser, build_config_from_args
    parser = build_arg_parser()
    deck = load_yaml_config(Path(__file__).resolve().parents[4] / "config/amip/amip_production.yaml", parser)
    name, leaf = "morrison_sed_cfl_substeps_from_cap", "sed_cfl_substeps_from_cap"
    assert deck[name] is ExperimentConfig._field_defaults[name] is MorrisonConfig._field_defaults[leaf] is True
    for args, on in (([], True), (["--no-morrison-sed-cfl-substeps-from-cap"], False), (["--morrison-sed-cfl-substeps-from-cap"], True)):
        cfg = build_config_from_args(parser.parse_args(args))
        assert getattr(cfg, name) is on
        assert getattr(thread_morrison_scalars(cfg, "morrison", MorrisonConfig()), leaf) is on
        assert getattr(ExperimentConfig.from_amip_config(cfg.to_amip_config()), name) is on


@pytest.mark.parametrize("fields,message", (({"morrison_sed_cfl_substeps_from_cap": 1}, "must be a bool"),
                                            ({"morrison_sed_cfl_substeps_from_cap": False, "microphysics": "sundqvist"}, "silently inert"),
                                            ({"morrison_sed_cfl_substeps_from_cap": False, "morrison_warm_rain_incloud": False}, "read only with"),
                                            ({"morrison_sed_cfl_substeps_from_cap": False, "morrison_sed_cfl_substeps": False}, "read only with")))
def test_driver_refuses_a_bad_or_unread_switch(fields, message):
    from tests.unit.test_cam6_cloud_fraction import _exp_cfg
    with pytest.raises(ValueError, match=message):
        _exp_cfg(**{"microphysics": "morrison", "morrison_warm_rain_incloud": True, **fields}).validate_strict()


def test_the_scheme_refuses_a_text_for_the_switch():
    """A deck's "false" would switch the cap on."""
    with pytest.raises(TypeError, match="sed_cfl_substeps_from_cap"):
        _column(S.MG2._replace(sed_cfl_substeps_from_cap="false"))
