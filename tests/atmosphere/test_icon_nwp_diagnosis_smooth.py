"""RULE 5 tests of atmosphere/physics/icon_nwp_diagnosis.py: the smooth default.

Hard limit = ICON bitwise: test_icon_nwp_diagnosis.py (all banked calls, the band_* calls included).  Here: the recorded gap of the
default per column, a gap and a gradient for every switch on the band_* calls (columns placed inside its band), smooth-only mutants,
jit = eager, finite gradients everywhere, the level searches against an enumeration, bounds.
"""
import functools
import importlib.util
import itertools
import json
import re
from pathlib import Path

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.test_util import check_grads  # noqa: E402

from legoesm.atmosphere.physics import icon_nwp_diagnosis as nd  # noqa: E402

PV = Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle" / "nwp_diagnosis_column"
FIX, RECORDED = PV / "banked" / "fixtures", Path(__file__).with_name("icon_nwp_diagnosis_smooth_gaps.json")
GAPS = json.loads(RECORDED.read_text())

_spec = importlib.util.spec_from_file_location("nwp_diagnosis_column_smooth_gaps", PV / "port" / "smooth_gaps.py")
sg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sg)
cp, DEFAULT, HARD = sg.cp, sg.DEFAULT, sg.HARD
TM = nd.constants.T_freeze


@functools.lru_cache(maxsize=None)
def bank():
    return cp.load(FIX)


# --------------------------------------------------------------------------- recorded gaps
@pytest.mark.parametrize("name", sorted(GAPS))
def test_recorded_gaps(name, icon_gaps):
    now = icon_gaps.measure(PV / "port" / "smooth_gaps.py", FIX)
    assert now.keys() == GAPS.keys() == bank().keys() and now[name].keys() == GAPS[name].keys()
    for arm, out in GAPS[name].items():
        assert now[name][arm].keys() == out.keys()
        for k, rec in out.items():
            icon_gaps.check(now[name][arm][k], rec)


def test_changes_of_the_smooth_form_are_noticed(icon_gaps):
    """The gap table can fail: each single change of the port, against its unchanged hard form, moves the calls that hold its columns."""
    found = icon_gaps.measure(PV / "port" / "smooth_gaps.py", "--mutants", RECORDED, FIX)
    heights, tv = {f"band_output_hzerocl{t}" for t in (1, 2, 3)}, {"band_calcmod"}
    assert found.keys() == sg.SMOOTH_MUTANTS.keys()
    for what, need in {"search from the ground up": heights, "0 C: a warm start level forgotten": {"output_edges_hzerocl1"},
                       "0 C: not found not counted": heights - {"band_output_hzerocl2"}, "0 C: thin layers divided by themselves": heights,
                       "dry top: not found not counted": heights, "larger of two on both sides": tv | {"band_moist", "band_statistics"},
                       "wrong width for the parcel": heights, "base pressure averaged, not the factor": tv}.items():
        assert need <= set(found[what]), what


# --------------------------------------------------------------------------- one entry per switch
K, C, L, P = nd.NWP_DIAGNOSIS_WIDTH_FIELDS                   # temperature, comparison, limiter, positive part
OUT = "band_output_hzerocl1"
# (call, switch): (width field, output that shows it, input, index after the column, input step that crosses the band)
SWITCHES = {
    ("band_statistics", "gust10"): (P, "gust10", "con_gust", (), 0.3),
    ("band_statistics", "tot_pr_max"): (P, "tot_pr_max", "prec_gsp_rate", (), 2.0e-5),
    ("band_statistics", "kef_hail_max_s"): (P, "kef_hail_max_s", "kef_hail_s", (), 0.02),
    ("band_statistics", "tmax_2m"): (K, "tmax_2m", "t_tilemax_inst_2m", (), 0.1),
    ("band_statistics", "tmin_2m"): (K, "tmin_2m", "t_tilemin_inst_2m", (), 0.1),
    ("band_statistics", "rain_t_2m"): (K, "freez_rain_prec", "t_2m", (), 0.1),
    ("band_statistics", "rain_t_g"): (K, "freez_rain_prec", "t_g", (), 0.1),
    ("band_statistics", "rain_t_s"): (K, "freez_rain_prec", "t_s", (), 0.1),
    ("band_statistics", "frost_t_2m"): (K, "freez_rain_prec", "t_2m", (), 0.1),
    ("band_statistics", "frost_t_g"): (K, "freez_rain_prec", "t_g", (), 0.1),
    ("band_statistics", "direct"): (P, "asodird_s", "swflxsfc", (), 24.0),               # weight of the new value 1 / 24
    ("band_statistics", "direct_os"): (P, "asodird_s_os", "swflxsfc_os", (), 24.0),
    ("band_statistics", "direct_tan_os"): (P, "asodird_s_tan_os", "swflxsfc_tan_os", (), 24.0),
    ("band_gusts", "ramp_zero"): (P, "dyn_gust", "u", (-1,), 0.6),
    ("band_gusts", "ramp_one"): (L, "dyn_gust", "u", (-1,), 0.3),
    ("band_gusts", "limit_min"): (L, "dyn_gust", "gust_lim", (), 1.7),
    ("band_moist", "overlap_min"): (P, "clcm", "clc", (8,), 9.0e-3),
    ("band_moist", "layer_floor"): (L, "clcm", "clc", (9,), 2.0e-9),
    ("band_moist", "sum_floor"): (L, "clct", "clc", (16,), 2.0e-9),
    ("band_moist", "calib_low"): (L, "clcl", "clc", (16,), 2.0e-3),
    ("band_moist", "calib_mid"): (L, "clcm", "clc", (8,), 3.0e-3),
    ("band_moist", "total_root"): (P, "clct", "clc", (8,), 8.0e-3),
    ("band_moist", "layer_larger"): (P, "clcm", "clc", (9,), 1.2e-2),
    ("band_calcmod", "cover_alone"): (C, "clct_mod", "clc", (2,), 1.0e-2),
    ("band_calcmod", "cover_low_deck"): (C, "clct_mod", "clc", (3,), 1.0e-2),
    ("band_calcmod", "cover_deck_edge"): (C, "clct_mod", "clc", (2,), 1.0e-2),
    ("band_calcmod", "cover_pair"): (C, "clct_mod", "clc", (3,), 1.0e-2),
    ("band_calcmod", "taper"): (P, "clct_mod", "pres_ifc", (6,), 250.0),
    ("band_calcmod", "column_larger"): (P, "clct_mod", "clc", (3,), 1.2e-2),
    ("band_calcmod", "depth_cap"): (L, "cldepth", "dpres_mc", (slice(None),), 280.0),
    (OUT, "buoyancy_first"): (K, "htop_dc", "tempv", (10,), 0.1),
    (OUT, "buoyancy"): (K, "htop_dc", "tempv", (7,), 0.1),
    (OUT, "saturation"): (C, "htop_dc", "tracer", (11, 0), 1.4e-4),
    (OUT, "zero_nose"): (K, "hzerocl", "temp", (3,), 0.1),
    (OUT, "zero_node"): (K, "hzerocl", "temp", (4,), 0.1),
    (OUT, "zero_none"): (K, "hzerocl", "temp", (11,), 0.1),
    (OUT, "zero_flat"): (K, "hzerocl", "temp", (5,), 0.05),
    (OUT, "zero_thin"): (K, "hzerocl", "temp", (4,), 0.05),
    (OUT, "richardson"): (C, "hpbl", "u", (7,), 0.05),
    (OUT, "richardson_start"): (C, "hpbl", "theta_v", (0,), 1.4e-4),
    ("band_output_hzerocl2", "zero_nose"): (K, "hzerocl", "temp", (3,), 0.1),
    ("band_output_hzerocl3", "zero_none"): (K, "hzerocl", "temp", (11,), 0.1),
    ("band_output_hzerocl3", "extrapolated"): (K, "hzerocl", "temp", (11,), 0.1),
}
# the floor of the wind and ICON's floor of the cover step act where another switch of the same formula is inside its band too
COUPLED = {(OUT, "wind_floor"): (C, L, "hpbl", "u", (7,), 1.0e-5), ("band_calcmod", "step_floor"): (C, L, "clct_mod", "clc", (3,), 1.0e-2)}
UNSEEN = {("band_moist", "root_floor")}                      # the other arm wins there (vote S10)
IDS = ["-".join(k) for k in SWITCHES]


def _columns(call, switch):
    m, arrays, _ = bank()[call]
    cols = np.flatnonzero(np.array(m["switch"]) == switch)
    assert cols.size == 4
    return m, arrays, cols


def test_every_band_column_has_an_entry():
    seen = {(re.sub(r"hzerocl\d", "hzerocl1", c), s) for c, (m, *_) in bank().items() for s in m.get("switch", ())}
    assert seen == {(re.sub(r"hzerocl\d", "hzerocl1", c), s) for c, s in [*SWITCHES, *COUPLED, *UNSEEN]}


@pytest.mark.parametrize("call, switch", SWITCHES, ids=IDS)
def test_switch_gap_belongs_to_its_width(call, switch):
    """In the band columns of a switch its own width alone gives the whole gap; the other widths give none."""
    field, output, *_ = SWITCHES[call, switch]
    *_, cols = _columns(call, switch)
    rec = GAPS[call]
    for c in map(str, cols):
        assert rec[field][output][c] > 0.0 and abs(rec["all"][output][c] - rec[field][output][c]) <= 1e-12
        assert not [f for f in (*sg.FIELDS, "gust") if f != field and rec[f].get(output, {}).get(c, 0.0) > 1e-12]


@pytest.mark.parametrize("call, switch", COUPLED, ids=["-".join(k) for k in COUPLED])
def test_coupled_floor_has_a_gap_of_its_own(call, switch):
    comparison, limiter, output, *_ = COUPLED[call, switch]
    *_, cols = _columns(call, switch)
    rec = GAPS[call]
    gap = lambda arm, c: rec[arm].get(output, {}).get(str(c), 0.0)  # noqa: E731
    if switch == "wind_floor":                               # Ri / MAX(1e-6, wind^2): the floor moves Ri inside its band
        assert all(gap("all", c) > 0.0 and gap("all", c) != gap(comparison, c) for c in cols)
    else:                                                    # alone it is the smooth floor; with the band of cover 0.5 the floor is half that band
        assert all(gap(limiter, c) > 0.0 and gap("all", c) > 0.0 and abs(gap("all", c) - gap(comparison, c)) <= 1e-12 for c in cols)


def test_floors_that_never_decide_leave_no_gap():
    """SQRT(1 / MAX(0.05, cover)) is above 4.4 there and the calibration factor at most 4; LOG(MAX(1e-7, cover)) belongs to the arm that is
    a thousand times larger, so near 1e-7 only the floor of the sum shows, in the total cover."""
    for switch, outputs in (("root_floor", cp.COVERS), ("sum_floor", cp.COVERS[1:])):
        *_, cols = _columns("band_moist", switch)
        for arm in GAPS["band_moist"].values():
            assert not [k for k in outputs if set(map(str, cols)) & set(arm.get(k, {}))]


def _along(call, cols, inp, idx, step, output, cfgs):
    """(function of the position s and a config, s0): ``output`` of the columns ``cols`` with ``inp[idx]`` moved by ``s * step``."""
    m, arrays, _ = bank()[call]
    n = len(m["switch"])
    a = {k: (v if v.shape[:1] != (n,) else v[cols]) if k != "grad_topo" else v[:, cols] for k, v in arrays.items()}

    def f(s, cfg):
        x = jnp.asarray(a[inp])
        d = jnp.broadcast_to((s * step).reshape((-1,) + (1,) * (x.ndim - 1)), x.shape)
        return cp.port_outputs(m, {**a, inp: x.at[(slice(None), *idx)].add(d[(slice(None), *idx)])}, base=cfg)[output]
    s0 = jnp.zeros(len(cols))
    return f, s0, [np.asarray(jax.jvp(lambda s: f(s, c), (s0,), (jnp.ones_like(s0),))[1]) for c in cfgs]


@pytest.mark.parametrize("call, switch", [*SWITCHES, *COUPLED], ids=["-".join(k) for k in [*SWITCHES, *COUPLED]])
def test_switch_gradient_at_the_default(call, switch):
    """d(output)/d(position in the band): finite, non-zero and equal to finite differences in both AD modes in all four columns, and
    not the hard form's in at least three (a C1 positive part has the hard slope at one third of its band)."""
    output, inp, idx, step = ({**SWITCHES, **{k: v[1:] for k, v in COUPLED.items()}}[call, switch])[1:]
    *_, cols = _columns(call, switch)
    f, s0, (g, h) = _along(call, cols, inp, idx, step, output, (DEFAULT, HARD))
    assert np.isfinite(g).all() and (g != 0.0).all()
    assert (np.abs(g - h) > 1e-5 * np.abs(g)).sum() >= 3
    check_grads(lambda s: f(s, DEFAULT) / np.abs(g), (s0,), order=1, modes=["fwd", "rev"], eps=1e-4, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("name, args", [
    ("_max", (jnp.array([0.985, 0.997, 1.003, 1.015]) * 1.0e-7, 1.0e-7)), ("_max", (jnp.array([0.985, 0.997, 1.003, 1.015]) * 0.05, 0.05)),
    ("_min", (jnp.array([0.985, 0.997, 1.003, 1.015]), 1.0)), ("_larger", (jnp.full(4, 0.6), 0.6 * jnp.array([1.003, 1.008, 1.012, 1.025]))),
    ("_smaller", (jnp.full(4, 0.6), 0.6 * jnp.array([0.997, 0.992, 0.988, 0.975])))])
def test_gradient_of_the_limiters_themselves(name, args):
    """Also at the two floors that decide no output (vote S10): places inside, at and outside the band; not the hard form's derivative inside."""
    f = lambda s, cfg=DEFAULT: getattr(nd, name)(nd._switches(cfg), args[0] * (1.0 + s), args[1]) / args[0]  # noqa: E731
    check_grads(f, (jnp.zeros(4),), order=1, modes=["fwd", "rev"], eps=1e-6, atol=1e-5, rtol=1e-5)
    g, h = (np.asarray(jax.jvp(lambda s: f(s, cfg), (jnp.zeros(4),), (jnp.ones(4),))[1]) for cfg in (DEFAULT, HARD))
    assert np.isfinite(g).all() and (np.abs(g - h) > 0.01).sum() >= 2


# --------------------------------------------------------------------------- whole calls
def _gradients(m, real, fixed, ref):
    """d(sum of all outputs)/d(inputs); the outputs themselves are finite where ICON's are (it leaves some elements unset: NaN in the bank)."""
    def f(a):
        out = cp.port_outputs(m, {**a, **fixed}, base=DEFAULT)
        return sum(jnp.nansum(v) for v in out.values()), out
    g, out = jax.grad(f, has_aux=True)(real)
    assert out.keys() == ref.keys()
    assert [k for k, v in out.items() if not np.array_equal(np.isfinite(np.asarray(v)), np.isfinite(ref[k]))] == []
    return g


@pytest.mark.parametrize("name", sorted(GAPS))
def test_default_gradients_are_finite_everywhere(name):
    """Every column of every call: calm wind, clear sky, night, exact ties, signed zeros."""
    m, arrays, ref = bank()[name]
    real = {k: jnp.asarray(v) for k, v in arrays.items() if v.dtype == np.float64}
    fixed = {k: v for k, v in arrays.items() if k not in real}
    g = _gradients(m, real, fixed, ref)
    assert [k for k, v in g.items() if not np.isfinite(np.asarray(v)).all()] == []


@pytest.mark.parametrize("name", ["moist_latdep", "calcmod_base", "output_hzerocl3", "output_edges_hzerocl2", "gusts_3_t480", "gstke_3_t180",
                                  "stat_avg_all", "stat_acc_all", "band_moist", "band_calcmod", OUT])
def test_jit_equals_eager_at_the_default(name):
    m, arrays, _ = bank()[name]
    eager, jitted = (cp.port_outputs(m, arrays, w, base=DEFAULT) for w in (lambda f: f, jax.jit))
    assert eager.keys() == jitted.keys()
    for k, e in eager.items():
        np.testing.assert_allclose(np.asarray(jitted[k]), np.asarray(e), rtol=0.0, atol=1e-12 * np.abs(np.asarray(e)).max(), err_msg=k)


@pytest.mark.parametrize("call", ["band_moist", "band_calcmod", "band_output_hzerocl2", "band_output_hzerocl3", "band_gusts", "band_statistics"])
def test_single_precision_stays_single_at_the_default(call):
    m, arrays, _ = bank()[call]
    single = {k: v.astype(np.float32) if v.dtype == np.float64 else v for k, v in arrays.items()}
    out = cp.port_outputs({**m, **{k: np.float32(m[k]) for k in ("dt", "p_sim_time")}}, single, wrap=lambda f: lambda a: jax.eval_shape(f, a),
                          base=DEFAULT)
    assert {k: v.dtype for k, v in out.items()} == dict.fromkeys(out, jnp.float32)


@pytest.mark.parametrize("call, switch", [*SWITCHES, *COUPLED], ids=["-".join(k) for k in [*SWITCHES, *COUPLED]])
def test_no_kink_across_the_band(call, switch):
    """The derivative along a path that enters and leaves the band has no jump: its largest change between neighbouring points falls
    with their distance."""
    output, inp, idx, step = ({**SWITCHES, **{k: v[1:] for k, v in COUPLED.items()}}[call, switch])[1:]
    *_, cols = _columns(call, switch)
    f, _, _ = _along(call, np.repeat(cols[1:2], 801), inp, idx, step, output, ())
    s = jnp.linspace(-1.5, 1.5, 801)
    g = np.asarray(jax.jvp(lambda x: f(x, DEFAULT), (s,), (jnp.ones_like(s),))[1])
    assert 0.0 < np.abs(np.diff(g)).max() < 0.7 * np.abs(np.diff(g[::2])).max()


@pytest.mark.parametrize("name", ["moist_base", "moist_latdep", "moist_nocalib", "moist_nest", "calcmod_base", "output_hzerocl1", "output_hzerocl2",
                                  "output_hzerocl3", "output_noconv", *(k for k in sorted(GAPS) if k.startswith("band_"))])
def test_the_smooth_form_tends_to_icon(name):
    """Bands a million times narrower: no gap is left on columns that do not sit within rounding of a threshold."""
    m, arrays, _ = bank()[name]
    narrow = HARD._replace(**{k: 1e-6 * getattr(DEFAULT, k) for k in sg.FIELDS})
    hard, soft = (cp.port_outputs(m, arrays, base=c) for c in (HARD, narrow))
    for k, h in hard.items():
        np.testing.assert_allclose(np.asarray(soft[k]), np.asarray(h), rtol=0.0, atol=1e-7 * np.abs(np.asarray(h)).max(), err_msg=k)


@pytest.mark.parametrize("name", ["output_hzerocl2", "output_edges_hzerocl2", "band_output_hzerocl2"])
def test_the_flag_stands_where_icon_writes_it(name):
    m, arrays, ref = bank()[name]
    flag = np.asarray(cp.port_outputs(m, arrays, base=DEFAULT)["hzerocl"]) == -999.0
    np.testing.assert_array_equal(flag, ref["hzerocl"] == -999.0)
    assert name == "output_hzerocl2" or flag.any()


@pytest.mark.parametrize("call", ["moist_edges", "calcmod_edges", "output_edges_hzerocl3", "gusts_edges_limit", "gstke_3_t180", "stat_avg_all",
                                  *(k for k in sorted(GAPS) if k.startswith("band_"))])
def test_single_precision_gradients_are_finite(call):
    m, arrays, ref = bank()[call]
    single = {k: jnp.asarray(v, jnp.float32) if v.dtype == np.float64 else v for k, v in arrays.items()}
    real, fixed = {k: v for k, v in single.items() if v.dtype == jnp.float32}, {k: v for k, v in single.items() if v.dtype != jnp.float32}
    m = {**m, **{k: np.float32(m[k]) for k in ("dt", "p_sim_time")}}
    g = _gradients(m, real, fixed, ref)
    assert [k for k, v in g.items() if v.dtype != jnp.float32 or not np.isfinite(np.asarray(v)).all()] == []


def test_direct_shortwave_has_no_kink_where_the_net_flux_is_zero():
    """Diffuse down 80, up 81: the direct flux 1 + net is inside its band; the width of the band must not have a kink at net = 0."""
    m, arrays, _ = bank()["stat_avg"]
    a = {**arrays, **{k: np.full(48, v) for k, v in dict(asodifd_s=80.0, swflx_dn_sfc_diff=80.0, asodifu_s=81.0, swflx_up_sfc=81.0, swflxsfc=0.0).items()}}
    f = lambda net: cp.port_outputs(m, {**a, "swflxsfc_a": net}, base=DEFAULT)["asodird_s"]  # noqa: E731
    s = jnp.where(jnp.arange(48) < 24, -1.0e-9, 1.0e-9)
    y, d = jax.jvp(f, (s,), (jnp.ones(48),))
    assert (np.asarray(y) < 0.99).all()                      # inside the band
    np.testing.assert_allclose(d, d[0], rtol=1e-8)


@pytest.mark.parametrize("net", [0.0, 1.0e-25, 1.005e-25])
@pytest.mark.parametrize("diffuse", [0.0, 1.0e-25])
def test_direct_shortwave_of_vanishing_fluxes(net, diffuse):
    """In float32 the squares of these fluxes are 0: no negative flux and no infinite derivative may come of it (night included)."""
    m, arrays, _ = bank()["stat_avg"]
    a = {k: jnp.asarray(v, jnp.float32) for k, v in arrays.items()}
    a.update({k: jnp.full(48, v, jnp.float32) for k, v in dict(asodifd_s=diffuse, swflx_dn_sfc_diff=diffuse, asodifu_s=0.0, swflx_up_sfc=0.0,
                                                               swflxsfc=net, swflxsfc_a=net).items()})
    m = {**m, **{k: np.float32(m[k]) for k in ("dt", "p_sim_time")}}
    f = lambda x: cp.port_outputs(m, {**a, "swflxsfc_a": x[0], "asodifd_s": x[1], "asodifu_s": x[2]}, base=DEFAULT)["asodird_s"]  # noqa: E731
    x = tuple(a[k] for k in ("swflxsfc_a", "asodifd_s", "asodifu_s"))
    y = np.asarray(f(x))
    assert y.dtype == np.float32 and (y >= 0.0).all() and (y <= 1.0e-25).all()
    assert all(np.isfinite(np.asarray(g)).all() for g in jax.grad(lambda x: jnp.sum(f(x)))(x))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_a_stopped_parcel_does_not_cool_on(dtype):
    """Two layers of 1 and 25.5 km: lifted through both, the parcel would pass the pole of the saturation curve at 35.86 K.  It stops at the
    first one, so no value and no derivative may come from the second."""
    a = [jnp.asarray([x], dtype) for x in ([200.0, 280.0, 290.0], [210.0, 290.0, 291.0], [2.0e3, 8.9e4, 1.0e5], [0.0] * 3)]
    z_mc, z_ifc = jnp.asarray([[26510.0, 1010.0, 10.0]], dtype), jnp.asarray([[40000.0, 13000.0, 510.0, 0.0]], dtype)
    f = lambda *x: nd.dry_convection_top(DEFAULT, *x, z_mc, z_ifc, jnp.asarray([-500.0], dtype), ih_clch=1, ih_clcm=1)[0]  # noqa: E731
    assert f(*a) == 0.0
    assert all(np.isfinite(np.asarray(g)).all() for g in jax.grad(f, argnums=(0, 1, 2, 3))(*a))


# --------------------------------------------------------------------------- bounds
@pytest.mark.parametrize("name", [k for k in sorted(GAPS) if k.startswith(("moist", "chain", "band_moist", "calcmod", "band_calcmod", "output"))])
def test_covers_and_depth_stay_between_0_and_1(name):
    m, arrays, _ = bank()[name]
    out = cp.port_outputs(m, arrays, base=DEFAULT)
    top = 1.0 + 4.0 * np.finfo(float).eps                   # c + x - c x rounds above 1 in ICON's own arithmetic too
    for k in {*cp.COVERS, "cldepth", "clct_mod"} & out.keys():
        assert ((np.asarray(out[k]) >= 0.0) & (np.asarray(out[k]) <= top)).all(), k


@pytest.mark.parametrize("n, top, slope, dz", [(90, 1.0, -0.001, 25.0), (90, 0.9, -0.001, 25.0), (90, 0.5, 0.0, 5.0), (90, 0.6, 0.001, 25.0),
                                               (2, 0.99, 0.01, 25.0)])
def test_overlap_gaps_do_not_add_up_over_the_levels(n, top, slope, dz):
    """Thin layers.  Under a cover that falls slowly downward, and for equal cover in every layer, the total is ICON's; under a cover that
    rises slowly it lags behind once, not once per level; so does a layer of cover 1 under one of 0.99."""
    z, c = dz * np.arange(n, 0, -1.0), top + slope * np.arange(n)
    hard, soft = (float(nd.cloud_cover(cfg._replace(lcalib_clcov=False), jnp.asarray(c)[None], jnp.asarray(z)[None], jnp.zeros(1), jnp.ones(n),
                                       jnp.array([2]), jnp.array([3]), jnp.zeros(1), jnp.zeros(1)).clct[0]) for cfg in (HARD, DEFAULT))
    assert hard - (0.003 if slope > 0.0 else 1e-12) <= soft <= hard + 1e-12
    assert slope <= 0.0 or soft < hard


@pytest.mark.parametrize("land", [0.0, 1.0])
def test_an_overcast_sky_stays_overcast(land):
    """One layer of cover 1, high, middle or low, in clear air: the calibration's MIN of factor and root is a tie there."""
    c, z = jnp.zeros((3, 9)).at[jnp.arange(3), jnp.array([1, 4, 7])].set(1.0), jnp.tile(500.0 * jnp.arange(9.0, 0.0, -1.0), (3, 1))
    out = nd.cloud_cover(DEFAULT, c, z, jnp.zeros(3), jnp.ones(9), jnp.full(3, 4), jnp.full(3, 7), jnp.full(3, land), jnp.zeros(3))
    np.testing.assert_allclose(out.clct, 1.0, rtol=0.0, atol=4.0 * np.finfo(float).eps)


def test_running_extremes_never_leave_the_range_of_old_and_new():
    """A thousand steps with a value inside the band: the smooth extreme is monotone, never beyond the value, and stays where it is
    once it is there (the two-sided MAX would creep above it)."""
    base = {k: jnp.asarray(v[:1]) for k, v in bank()["stat_avg"][1].items()}
    fixed = {**base, "dyn_gust": jnp.array([20.0]), "con_gust": jnp.array([0.0]), "t_tilemax_inst_2m": jnp.array([290.0]),
             "t_tilemin_inst_2m": jnp.array([280.0])}

    def step(x, _):
        out = nd.nwp_statistics(DEFAULT, {**fixed, **x}, dt=300.0, p_sim_time=7200.0)
        x = {k: out[k] for k in x}
        return x, x
    _, path = jax.lax.scan(step, {"gust10": jnp.array([19.9]), "tmax_2m": jnp.array([289.95]), "tmin_2m": jnp.array([280.05])}, None, length=1000)
    for k, end, sign in (("gust10", 20.0, 1.0), ("tmax_2m", 290.0, 1.0), ("tmin_2m", 280.0, -1.0)):
        x = sign * np.asarray(path[k])[:, 0]
        assert (np.diff(x) >= 0.0).all() and (x <= sign * end).all() and x[-1] > x[0]


# --------------------------------------------------------------------------- the searches against an enumeration
def _enumerate(weights, answer):
    """Mean of ``answer(hits)`` over all yes/no outcomes of independent tests with these probabilities: what a chain of weights must give."""
    total = 0.0
    for hits in itertools.product((False, True), repeat=len(weights)):
        p = np.prod([w if h else 1.0 - w for w, h in zip(weights, hits)])
        total += p * answer(hits) if p > 0.0 else 0.0
    return total


def _c1_step(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def test_freezing_level_is_the_mean_over_all_outcomes():
    """Several neighbouring levels inside the band at once; the search written as ICON's loop, the weights with plain numpy."""
    rng, n = np.random.default_rng(1), 7
    z, z_sfc = 1000.0 * np.arange(n, 0, -1.0), 480.0
    for _ in range(20):
        t = TM + rng.choice([-3.0, 3.0, -0.02, -0.04, -0.06, -0.08], n) + rng.uniform(-0.01, 0.01, n)
        cold = _c1_step((TM - t) / 0.1)
        dt = np.diff(t)
        rise = np.where(dt >= 0.1, dt, 0.05 + np.maximum(dt, 0.0) ** 2 / 0.2)
        h = z[:-1] + 1000.0 * (t[:-1] - TM) / rise
        answer = lambda c: next((h[k] for k in range(n - 1) if c[k] and not c[k + 1]), z_sfc)  # noqa: E731
        z_ifc = jnp.asarray(np.append(z + 500.0, z_sfc))[None]
        got = nd.freezing_level(DEFAULT, jnp.asarray(t)[None], jnp.asarray(z)[None], z_ifc)
        np.testing.assert_allclose(got, _enumerate(cold, answer), rtol=1e-12)


def test_boundary_layer_height_is_the_mean_over_all_outcomes():
    rng, n = np.random.default_rng(2), 7
    z = np.append(100.0 * np.arange(n, 0, -1.0), 0.0)        # theta_v(lowest) = grav, theta_v - it = 1 K, so Ri = z / wind**2
    g = nd.constants.g_icon
    th = jnp.asarray(np.append(np.full(n, g + 1.0), g))[None]
    for _ in range(20):
        ri = 0.28 * rng.choice([0.5, 2.0, 1.004, 1.008, 1.012, 1.016], n)
        over = _c1_step((ri - 0.28) / (0.01 * (ri + 0.28)))

        def answer(o):
            k = next((k for k in range(n) if o[k] and not (k + 1 < n and o[k + 1])), 0)
            return z[k] if o[0] else 0.0
        u = jnp.asarray(np.append(np.sqrt(z[:-1] / ri), 1.0))[None]
        got = nd.boundary_layer_height(DEFAULT, th, u, 0.0 * u, jnp.asarray(z)[None], jnp.zeros(1))
        np.testing.assert_allclose(got, _enumerate(over, answer), rtol=1e-10)


def test_wind_floor_and_critical_richardson_number_together():
    """The two switches of one formula, value written out: wind**2 near its floor 1e-6 and Ri inside its band, 17 or 27 m high."""
    *_, cols = _columns(OUT, "wind_floor")
    m, arrays, _ = bank()[OUT]
    w2, th = arrays["u"][cols, 7] ** 2, arrays["theta_v"][cols]
    band = 0.01 * (w2 + 1.0e-6)
    ri = (th[:, 7] - th[:, 11]) * 7.0 / (1.0e-6 + (w2 - 1.0e-6 + 0.5 * band) ** 2 / (2.0 * band))
    over = _c1_step((ri - 0.28) / (0.01 * (ri + 0.28)))
    assert ((over > 0.05) & (over < 0.95)).all()
    np.testing.assert_allclose(np.asarray(cp.port_outputs(m, arrays, base=DEFAULT)["hpbl"])[cols], 17.0 * over + 27.0 * (1.0 - over), rtol=1e-6)


def test_modified_cover_is_the_mean_over_all_outcomes():
    rng, n = np.random.default_rng(3), 7
    p, ps = 1.0e4 * np.arange(2.5, 2.5 + n), 9.2e4
    for _ in range(20):
        c = rng.choice([0.1, 0.9, 0.492, 0.494, 0.496, 0.498], n)
        c[rng.integers(n)] = 0.95
        dense = 1.0 - _c1_step((0.5 - c) / 0.01)
        d = c[:-1] - c[1:]
        step = np.where(d >= 0.01, d, 0.005 + np.maximum(d, 0.0) ** 2 / 0.02)
        base = np.append((c[:-1] - 0.5) / step * np.diff(p) + p[:-1], ps)
        x = np.cos(0.5 * np.pi * (6.0e4 - base) / 4.0e4)
        t = np.clip(x / 0.01, 0.0, 1.0)
        factor = np.where(base < 2.0e4, 0.0, np.where(base < 6.0e4, np.where(t < 1.0, x * t * (2.0 - t), x), 1.0))
        answer = lambda o: next((factor[k] for k in range(n - 1, -1, -1) if o[k]), 0.0)  # noqa: E731
        got = nd.modified_cloud_cover(DEFAULT, jnp.asarray(c)[None], jnp.asarray(p)[None], jnp.array([ps]))
        np.testing.assert_allclose(got, 0.95 * _enumerate(dense, answer), rtol=1e-12)


def test_dry_top_is_the_mean_over_all_outcomes():
    """Dry air: every level's test is its buoyancy alone; the parcel temperature written out here."""
    rng, n = np.random.default_rng(4), 7
    z_ifc = 100.0 * np.arange(n + 1, -1, -1.0) + 20.0
    z = 0.5 * (z_ifc[:-1] + z_ifc[1:])
    parcel = 290.25 - nd.constants.g_icon / nd.constants.c_pd * (z[:-1] - z[-1])
    for _ in range(20):
        buoyancy = rng.choice([1.0, 1.0, -1.0, 0.03, 0.05, 0.07], n)
        tempv = jnp.asarray(np.append(parcel - buoyancy, 290.0))[None]
        up = _c1_step(buoyancy / 0.1)

        def answer(o):
            k = n
            while k > 0 and o[k - 1]:
                k -= 1
            return z_ifc[k] if k < n else 0.0
        got = nd.dry_convection_top(DEFAULT, jnp.full((1, n + 1), 290.0), tempv, jnp.full((1, n + 1), 9.0e4), jnp.zeros((1, n + 1)),
                                    jnp.asarray(z)[None], jnp.asarray(z_ifc)[None], jnp.array([-500.0]), ih_clch=1, ih_clcm=1)
        np.testing.assert_allclose(got, _enumerate(up, answer), rtol=1e-9)
