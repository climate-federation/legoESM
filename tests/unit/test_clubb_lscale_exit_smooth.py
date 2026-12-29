"""CLUBB's mixing length without a jump where a parcel just passes an inversion (RULE 5,
``clubb._parcel_distance_spread``, issue 3343): the starting energies of a level's parcels
have a small spread, so the share that passes changes smoothly.  Width 0 is CLUBB's parcel.
"""
from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

jax.config.update("jax_enable_x64", True)

from legoesm.atmosphere.physics.turbulence import clubb as C  # noqa: E402
from tests.atmosphere import test_clubb_core_oracle as O  # noqa: E402
from tests.unit import test_clubb_column_budget as B  # noqa: E402
from tests.unit import test_clubb_scheme as D  # noqa: E402
from tests.unit.test_clubb_mixing_length import _GRAD_GOLDEN_NPZ, _golden_inputs  # noqa: E402

WIDTH = C.CLUBBConfig._field_defaults["lscale_exit_rel_width"]
LEVEL = 8       # the inversion


def _length(kw, width=WIDTH, **change):
    return C.compute_mixing_length(**dict(kw, **change), exit_rel_width=width)


def _steps():
    """The inputs of the sibling's gradient reference: smoothing binds upward and downward."""
    ref = np.load(_GRAD_GOLDEN_NPZ)
    thv = jnp.asarray(ref["thvm"])
    return dict(_golden_inputs(), em=jnp.asarray(ref["em"]), thvm=thv, thlm=thv, thv_ds=thv)


def _oracle(case):
    """The length's inputs in the Fortran states of the CLUBB core oracle, as that test forms them."""
    fx = dict(np.load(O._FIX_IMPL))
    gr, _, env = O._inputs(fx, case)
    st, rcm = O._state(fx, case, 0)
    thv, exner, cfg = env["thv_ds_zt"], env["exner_zt"], O._CFG
    thvm = st.thlm + C._EP1 * thv * st.rtm + (C.constants.L_v / (C.constants.c_pd * exner) - C._EP2 * thv) * rcm
    ng = st.thlm.shape[0]
    return dict(thvm=thvm, thlm=st.thlm, rtm=st.rtm, em=jnp.maximum(0.5 * (st.wp2 + st.up2 + st.vp2), cfg.tke_min),
                Lscale_max=C.set_Lscale_max(False, None, None, ng), p_in_Pa=env["p_in_Pa_zt"], exner=exner, thv_ds=thv,
                mu=jnp.full((ng,), cfg.params.mu), lmin=C.derive_lmin(cfg.params.lmin_coef), l_implemented=False, gr=gr)


@pytest.mark.parametrize("inputs", (_golden_inputs, _steps), ids=("golden", "steps"))
def test_a_small_width_gives_clubbs_length(inputs):
    kw = inputs()
    for hard, soft in zip(_length(kw, 0.0), _length(kw, 1.0e-7)):
        np.testing.assert_allclose(soft, hard, rtol=1.0e-5)


# KNOWN DIFFERENCE at the default, per column: the largest |smooth - CLUBB| of the length over the
# levels, as a fraction of the column's largest length.
GAP = {"golden": [1.68440855e-05, 0.00040830038, 1.55980968e-05],
       "steps": [3.03206504e-05, 1.48025728e-05, 1.56097082e-05]}
# ... and in the states of the Fortran core oracle (scripts/validate/oracle/clubb_core).
ORACLE_GAP = {"bomex": [0.000563869568], "dycoms2_rf01": [1.24874319e-06], "mpace_b": [7.5459577e-07],
              "arm": [1.70310065e-05], "bomex_bigup2": [8.23721371e-05]}


def _gap(kw):
    hard, soft = (np.asarray(_length(kw, w)[0]) for w in (0.0, WIDTH))
    return np.abs(soft - hard).max(axis=1) / hard.max(axis=1)


@pytest.mark.parametrize("name,inputs", (("golden", _golden_inputs), ("steps", _steps)), ids=("golden", "steps"))
def test_recorded_gap_at_the_default(name, inputs):
    gap = _gap(inputs())
    print(name, [float(f"{x:.9g}") for x in gap])
    np.testing.assert_allclose(gap, GAP[name], rtol=1.0e-6, atol=1.0e-12)


def test_recorded_gap_on_the_fortran_states():
    gap = {case: _gap(_oracle(case)) for case in O._IMPL_CASES}
    print({k: [float(f"{x:.9g}") for x in v] for k, v in gap.items()})
    assert set(gap) == set(ORACLE_GAP)
    for case, v in gap.items():
        np.testing.assert_allclose(v, ORACLE_GAP[case], rtol=1.0e-6, atol=1.0e-12, err_msg=case)


def _inversion(up, bumps=(0.05,)):
    """Neutral air with one warm layer (cold for the way down), or several two levels apart -> inputs, launch level, length as a
    function of the energy of all parcels [m2/s2]."""
    kw = _golden_inputs()
    kw = {k: (v[:1] if getattr(v, "ndim", 0) else v) for k, v in kw.items() if k != "gr"} | {"gr": C.CLUBBGrid(*(x[:1] for x in _golden_inputs()["gr"]))}
    thv = jnp.full_like(kw["thvm"], 300.0)
    for n, bump in enumerate(bumps):
        thv = thv.at[0, LEVEL + (2 * n if up else -2 * n)].add(bump if up else -bump)
    kw = dict(kw, thvm=thv, thlm=thv, thv_ds=thv, rtm=jnp.zeros_like(thv))
    launch = LEVEL - 1 if up else LEVEL + 1
    shape = kw["em"]
    return kw, launch, lambda e, width=WIDTH, **change: _length(dict(kw, em=jnp.full_like(shape, 1.0) * e, **change), width)[1 if up else 2][0, launch]


def _edge(length):
    """The two neighbouring energies between which CLUBB's length jumps."""
    lo, hi = 1.0e-4, 100.0
    below, above = float(length(lo, 0.0)), float(length(hi, 0.0))
    while (mid := 0.5 * (lo + hi)) not in (lo, hi):
        here = float(length(mid, 0.0))
        if here - below < above - here:       # the larger half holds the jump
            lo, below = mid, here
        else:
            hi, above = mid, here
    return lo, hi


WAY = pytest.mark.parametrize("up", (True, False), ids=("up", "down"))


@WAY
def test_no_jump_where_a_parcel_just_passes(up):
    _, _, length = _inversion(up)
    lo, hi = _edge(length)
    jump = {w: abs(float(length(hi, w) - length(lo, w))) / float(length(hi, 0.0)) for w in (0.0, WIDTH)}
    assert jump[0.0] > 0.2 and jump[WIDTH] < 1.0e-9, jump
    # on the way through: from CLUBB's one side to its other, without a detour or a step
    way = np.array(jax.vmap(length)(lo * jnp.linspace(1.0 - WIDTH, 1.0 + WIDTH, 401)))
    ends = [float(length(lo * f, 0.0)) for f in (1.0 - WIDTH, 1.0 + WIDTH)]
    np.testing.assert_allclose(way[[0, -1]], ends, rtol=2.0e-3)
    assert np.all(np.diff(way) >= 0.0) and np.diff(way).max() < 0.02 * (way[-1] - way[0])


@WAY
@pytest.mark.parametrize("place", (0.8, 1.0, 1.2), ids=("before", "at_the_edge", "behind"))
def test_gradient_on_the_way_through(up, place):
    """Order 1 and 2 against finite differences, in the energy and in the warmth of the layer."""
    kw, _, length = _inversion(up)
    lo, _ = _edge(length)
    e0 = lo * (1.0 + (place - 1.0) * WIDTH)
    bump = kw["thvm"] - 300.0

    def f(energy, warmth):
        thv = 300.0 + warmth * bump
        return length(energy * e0, thvm=thv, thlm=thv, thv_ds=thv) / 1.0e3

    check_grads(f, (1.0, 1.0), order=1, modes=("fwd", "rev"), eps=1.0e-6)
    check_grads(f, (1.0, 1.0), order=2, modes=("fwd", "rev"), eps=1.0e-6)
    d_energy, d_warmth = jax.grad(f, (0, 1))(1.0, 1.0)
    assert d_energy > 0.1 and d_warmth < -0.1


@WAY
@pytest.mark.parametrize("width", (WIDTH, 0.5))
@pytest.mark.parametrize("bumps", ((0.05,), (1.0,), (0.05, 0.01)), ids=("weak", "strong", "two_barriers"))
def test_the_length_is_the_mean_of_clubbs_own_parcels(up, bumps, width):
    """2,000 parcels of CLUBB's loop, their energies drawn evenly from the density: checks the
    share, the density and the three points of the quadrature.  Good to one parcel in 2,000."""
    from legoesm.core.smooth import smoothstep_quintic
    _, _, length = _inversion(up, bumps)
    lo, _ = _edge(length)
    r = np.linspace(0.0, 1.0, 20001)
    rank = np.interp((np.arange(2000) + 0.5) / 2000, np.asarray(smoothstep_quintic(jnp.asarray(r))), r)
    for place in (0.7, 1.0, 1.3):
        e0 = lo * (1.0 + (place - 1.0) * width)
        parcels = jax.vmap(lambda e: length(e, 0.0))(e0 * (1.0 + width * (jnp.asarray(rank) - 0.5)))
        mean, own = float(jnp.mean(parcels)), float(length(e0, width))
        print("up" if up else "down", bumps, width, place, own, mean, own / mean - 1.0)
        np.testing.assert_allclose(own, mean, rtol=0.0, atol=float(jnp.ptp(parcels)) / 2000)


@pytest.mark.parametrize("dtype", (jnp.float32, jnp.float64), ids=("fp32", "fp64"))
def test_where_a_parcel_stops_in_a_layer(dtype):
    """Rising into a cold layer with hardly any energy left, slowing down, and both together."""
    b, bend, z = (jnp.asarray(x, dtype) for x in ((0.1, -0.02, -0.02, 0.0), (-0.004, 0.0, 1.0e-4, -0.004), (50.0, 30.0, 40.0, 60.0)))
    energy = -(b * z + 0.5 * bend * z**2)
    energy = energy.at[0].set(1.0e-8)
    np.testing.assert_allclose(C._first_zero(energy, b, bend), z, rtol=1.0e-5)
    slope = jax.grad(lambda *x: jnp.sum(C._first_zero(*x)), (0, 1, 2))(energy, b, bend)
    speed = -(b + bend * z)       # d z / d energy, d b, d bend
    for g, want in zip(slope, (1.0 / speed, z / speed, 0.5 * z**2 / speed)):
        np.testing.assert_allclose(g, want, rtol=1.0e-4)


def test_gradient_of_a_whole_profile_is_finite():
    kw = _steps()
    for k, g in jax.grad(lambda x: jnp.sum(_length(dict(kw, **x))[0]))({k: kw[k] for k in ("thvm", "thlm", "rtm", "em", "mu")}).items():
        assert np.all(np.isfinite(g)), k


def test_fp32_default():
    """Value and gradient."""
    kw = _steps()
    low = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, kw)
    for a, b in zip(_length(low), _length(kw)):
        assert a.dtype == jnp.float32
        print("fp32, largest relative error of a level", float(jnp.abs(a / b - 1.0).max()))
        np.testing.assert_allclose(a, b, rtol=2.0e-3)
    total = lambda em, kw: jnp.sum(_length(dict(kw, em=em))[0])  # noqa: E731
    g32, g64 = jax.grad(total)(low["em"], low), jax.grad(total)(kw["em"], kw)
    np.testing.assert_allclose(g32, g64, atol=1.0e-2 * float(jnp.abs(g64).max()))


def test_flag_deck_and_leaf_carry_the_width():
    from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig
    from legoesm.atmosphere.physics.turbulence.integration import materialize_sub_config
    from legoesm.driver.physics_pipeline import turbulence_config_for
    from legoesm.driver.run_config_yaml import load_yaml_config
    from scripts.run.run_amip import build_arg_parser
    from tests.unit.test_clubb_host_interface import _errors, _exp
    name = "clubb_lscale_exit_rel_width"
    deck = load_yaml_config(Path(__file__).resolve().parents[2] / "config/amip/amip_production.yaml", build_arg_parser())
    assert deck[name] == WIDTH > 0.0
    leaf = lambda c: materialize_sub_config(turbulence_config_for(c)).clubb.lscale_exit_rel_width  # noqa: E731
    assert leaf(_exp([])) == WIDTH
    for w in (0.0, 0.3):
        cfg = _exp(["--clubb-lscale-exit-rel-width", str(w)])
        assert leaf(cfg) == w and not _errors(cfg, name)
    for bad in (-0.1, 1.5, float("nan"), True):
        assert _errors(cfg._replace(**{name: bad}), name), bad
        with pytest.raises(ValueError, match=name):
            turbulence_config_for(cfg._replace(**{name: bad}))
    unread = cfg._replace(turbulence="louis", clubb_prognostic=False, clubb_liquid_partition=False)
    assert _errors(unread, name)
    with pytest.raises(ValueError, match=name):
        turbulence_config_for(unread)
    with pytest.raises(ValueError, match=name):
        turbulence_config_for(cfg._replace(turbulence_override=TurbulenceConfig(
            scheme="clubb", clubb=C.CLUBBConfig(prognostic=True), liquid_partition=True)))


def test_both_clubb_paths_read_the_width_and_water_closes(monkeypatch):
    """The prognostic core and the diagnostic scheme.  The length only sets how fast CLUBB mixes: what
    leaves a layer still arrives in the next (energy: test_clubb_column_budget, run at the default)."""
    seen, plain = [], C.compute_mixing_length
    monkeypatch.setattr(C, "compute_mixing_length", lambda *a, **k: seen.append(k["exit_rel_width"]) or plain(*a, **k))
    kw, out = B._column(), {}
    dp_g = np.diff(np.asarray(kw["p_half"]), axis=1) / C.constants.g
    for w in (0.0, 0.3):
        out[w] = B._run(kw, cfg=C.CLUBBConfig(prognostic=True, clubb_dt=B.CLUBB_DT, trop_cloud_top_press=15000.0, lscale_exit_rel_width=w))
        gain = (dp_g * np.asarray(out[w].dq_v_dt)).sum(axis=1)
        if out[w].dq_c_dt is not None:
            gain = gain + (dp_g * np.asarray(out[w].dq_c_dt)).sum(axis=1)
        np.testing.assert_allclose(gain, out[w].evap_sfc, rtol=1.0e-9)
        n = len(seen)
        assert n and set(seen) == {w}
        D.clubb_turbulence(**dict(D._column(), config=C.CLUBBConfig(trop_cloud_top_press=0.0, lscale_exit_rel_width=w)))
        assert len(seen) > n and set(seen) == {w}
        seen.clear()
    assert not np.array_equal(out[0.0].dT_dt, out[0.3].dT_dt)
