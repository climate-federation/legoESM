"""ICON 2026.10 NWP slow-physics interface kernels (physics/icon_slowphys_interface.py).

Oracle: ICON's own lines of mo_nwp_{conv,gw,cldcov}_interface.f90, compiled; banked in
.physics-validator/icon_oracle/nwp_slowphys_interface_postproc/banked/fixtures (RULES.md there).

RULE 5, per switch site (:data:`SITES`):
* HARD LIMIT: every width 0 is bitwise with the oracle on all 39 banked calls (subprocess, fp64, the
  XLA flags of ``_XLA``), and one changed operation per oracle entry makes that comparison fail.
* GAP: each width at its default (others 0) and all at default, per fixture, output array and column,
  against icon_slowphys_interface_smooth_gaps.json (rtol 1e-6, atol 1e-12, same non-zero columns).
* GRADIENT: at the default, check_grads through the switch from a point inside its band; the
  derivative is finite, non-zero and not the hard form's.  A scan across the whole band shows value
  and slope without a jump, and the same scan finds the jump of the hard form.
Tolerances, bounds, seeds and probe points: votes T1-T7, U1-U7, W1-W14 (tables in RULES.md); the gap
table's rtol / atol are CLAUDE.md RULE 5's.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from jax.test_util import check_grads  # noqa: E402
from legoesm.atmosphere.physics import icon_slowphys_interface as sp  # noqa: E402


ROOT = Path(__file__).resolve().parents[2]
PV = ROOT / ".physics-validator" / "icon_oracle" / "nwp_slowphys_interface_postproc"
FIX = PV / "banked" / "fixtures"
GAPS = json.loads(Path(__file__).with_name("icon_slowphys_interface_smooth_gaps.json").read_text())
_XLA = "--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"

_spec = importlib.util.spec_from_file_location("slowphys_smooth_gaps", PV / "port" / "smooth_gaps.py")
sg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sg)
cp = sg.cp
CASES = {name: (dict(z), m) for name, z, m in sg.cases(FIX)}
DEFAULT = sp.IconSlowphysConfig()

# mutant: exactly the banked arrays that differ
MUTANT_HITS = {
    "pre_sum": {"z_dtdt", "z_dtdt_sv"},
    "post_latent": {"ddt_temp_pconv"},
    "post_max_order": {"lpi_con_max", "mlpi_con_max", "lfd_con_max"},
    "sso_top": {"ddt_u_sso", "ddt_v_sso"},
    "cld_sum": {"tot_cld"},
    "cld_max_order": {"tot_cld"},
    "gwd_factor": {"ddt_u_gwd", "ddt_v_gwd"},
}

# Every switch on traced state: width field, fixture, (input, cell, unit), (output, cell, unit).
# The cell lies inside the switch's band and outside every other band of the same column (column 28: also
# the other two running maxima, separate inputs and outputs); the units make the derivative of order 1.
# Tracer slots: 0 qv, 1 qc, 2 qi.
_LIM, _POS, _TK = "limiter_rel_width", "positive_part_rel_width", "temperature_width_K"
# Gradients are taken this far (in units) from the banked cell: still inside every band, and off the
# exact ties, where the derivative 1/2 of a hard jnp.minimum equals a central difference.
OFF_TIE = 0.15
SITES = {
    "conv :679 ice tendency > 0": (
        "detrainment_width", "conv_post_band",
        ("ddt_tracer_pconv", (1, 3, 2), 1e-12), ("ddt_qi", (1, 3), 1e-12)),
    "conv :680 MIN(1, 0.25 (T - 256.15))": (
        _LIM, "conv_post_band",
        ("temp", (4, 3), 0.04), ("ddt_qi", (4, 3), 1e-9)),
    "conv :680 MAX(0, wfac)": (
        _POS, "conv_post_band",
        ("temp", (7, 3), 0.04), ("ddt_qi", (7, 3), 1e-9)),
    "conv :681 MIN(0, T(mtop_con) - 256.15)": (
        _TK, "conv_post_band",
        ("temp", (10, 1), 0.1), ("ddt_qi", (10, 3), 1e-9)),
    "conv :764 MAX(0, T(k950) - 273.15)": (
        _TK, "conv_post_band",
        ("temp", (13, 7), 0.1), ("rain_con_rate", (13,), 1e-5)),
    "conv :765 MAX(0, t_2m - 274.65)": (
        _TK, "conv_post_band",
        ("t_2m", (16,), 0.1), ("rain_con_rate", (16,), 1e-5)),
    "conv :764 MIN(1, convfac)": (
        _LIM, "conv_post_band",
        ("t_2m", (19,), 0.01), ("rain_con_rate", (19,), 1e-6)),
    "gust MAX(0, V850 - V950)": (
        _POS, "conv_post_band",
        ("u", (22, 5), 0.4), ("con_gust", (22,), 0.1)),
    "conv :787 MIN(1, 0.5 z_ddspeed)": (
        _LIM, "conv_post_band",
        ("z_ddspeed", (25,), 0.02), ("con_gust", (25,), 0.1)),
    "conv :798 running maximum lpi": (
        _LIM, "conv_post_band",
        ("lpi_con", (28,), 0.1), ("lpi_con_max", (28,), 0.1)),
    "conv :800 running maximum mlpi": (
        _LIM, "conv_post_band",
        ("mlpi_con", (28,), 0.1), ("mlpi_con_max", (28,), 0.1)),
    "conv :809 running maximum lfd": (
        _LIM, "conv_post_band",
        ("lfd_con", (28,), 0.1), ("lfd_con_max", (28,), 0.1)),
    "gw :200 cap, positive tendency": (
        _LIM, "sso_synth_low",
        ("ddt_u_sso", (2, 3), 5e-4), ("ddt_u_sso", (2, 3), 5e-4)),
    "gw :202 cap, negative tendency": (
        _LIM, "sso_synth_low",
        ("ddt_v_sso", (2, 3), 5e-4), ("ddt_v_sso", (2, 3), 5e-4)),
    "cldcov :553 qv_tot < 0.1 qv": (
        _LIM, "cldcov_band",
        ("tracer", (0, 1, 0), 1e-6), ("qc_tot", (0, 1), 1e-6)),
    "cldcov :554 MAX(zcldlim, qc + qi)": (
        _LIM, "cldcov_band_eps",
        ("tot_cld", (3, 1, 2), 1e-10), ("qi_tot", (3, 1), 1e-10)),
    "cldcov :555 MAX(0, qc)": (
        _POS, "cldcov_band",
        ("tracer", (4, 1, 0), 1e-6), ("qc_tot", (4, 1), 1e-6)),
    "cldcov :556 MAX(0, qi)": (
        _POS, "cldcov_band",
        ("tracer", (5, 1, 0), 1e-6), ("qi_tot", (5, 1), 1e-6)),
    "cldcov :561 qc + qi < zcldlim": (
        "presence_width", "cldcov_band_eps",
        ("tot_cld", (0, 1, 1), 1e-9), ("clc", (0, 1), 1.0)),
}


def _port(*args):
    env = dict(os.environ, XLA_FLAGS=_XLA, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu")
    return subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(FIX), *args],
                          capture_output=True, text=True, env=env, cwd=ROOT)


def test_hard_limit_is_bitwise_with_the_oracle():
    r = _port()
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert "RESULT constants: 14/14 of the oracle's values bitwise" in r.stdout
    assert "RESULT hard port: 173/173 items bitwise (39 fixtures" in r.stdout, r.stdout[-3000:]


@pytest.mark.parametrize("mutant", sorted(cp.MUTANTS))
def test_mutant_controls_fail(mutant):
    """Exit 4 (difference found; a crash exits otherwise) and exactly the expected arrays differ."""
    r = _port("--mutant", mutant)
    assert r.returncode == cp.MISMATCH_EXIT, r.stdout[-2000:] + r.stderr[-2000:]
    hit = {ln.split()[1].rstrip(":") for ln in r.stdout.splitlines() if "NOT bitwise" in ln}
    assert hit == MUTANT_HITS[mutant]


def test_every_oracle_entry_has_a_mutant():
    assert {m[0] for m in cp.MUTANTS.values()} == set(cp.ENTRIES)


@pytest.mark.parametrize("field", sg.FIELDS)
def test_default_gap_per_column_is_the_recorded_one(icon_gaps, field):
    got, want = icon_gaps.measure(PV / "port" / "smooth_gaps.py", FIX, "--write")[field], GAPS[field]
    assert want and got.keys() == want.keys()
    for name in want:
        assert got[name].keys() == want[name].keys(), name
        for array in want[name]:
            icon_gaps.check(got[name][array], want[name][array])


def _through(site, cfg, shift=None, output=None):
    """The site's output (one cell, in its unit) as a function of its input cell's displacement;
    ``shift = (input, cell, amount)`` first moves another input, ``output`` replaces the site's output."""
    _, name, (key, cell, du), (out, ocell, unit) = SITES[site]
    z, m = CASES[name]
    if shift:
        z = dict(z, **{f"in_{shift[0]}": z[f"in_{shift[0]}"].copy()})
        z[f"in_{shift[0]}"][shift[1]] += shift[2]
    run = {"conv_post": cp.port_conv_post, "sso": cp.port_sso, "cldcov": cp.port_cldcov}[m["entry"]]

    def f(x):
        arr = jnp.asarray(z[f"in_{key}"])
        res = run(dict(z, **{f"in_{key}": arr.at[cell].add(du * x)}), m, cfg, wrap=lambda g: g)
        res = dict(zip(("ssolim", "ddt_u_sso", "ddt_v_sso"), res)) if m["entry"] == "sso" else res._asdict()
        if output == "total water":
            return (res["qv_tot"] + res["qc_tot"] + res["qi_tot"])[ocell] / unit
        return res[out][ocell] / unit
    return f


@pytest.mark.parametrize("site", sorted(SITES))
def test_gradient_through_each_switch_at_the_default(site):
    field = SITES[site][0]
    f = jax.jit(_through(site, DEFAULT))
    check_grads(f, (OFF_TIE,), order=1, modes=["fwd", "rev"], eps=1e-4, atol=1e-6, rtol=1e-6)
    g = float(jax.grad(f)(OFF_TIE))
    hard = float(jax.grad(_through(site, DEFAULT._replace(**{field: 0.0})))(OFF_TIE))
    assert math.isfinite(g) and abs(g) > 0.1, g
    assert abs(g - hard) > 1e-6 * abs(g), (g, hard)      # the width carries this derivative


# What keeps a second switch out of a scan.  :554: on the banked cell the vapour limiter is off at the tie of the
# MAX; less water keeps it on throughout.  :555, :556: where the clip closes the cloud falls below zcldlim and is
# removed; the removal does not change total water, the clip does.
SCAN = {"cldcov :554 MAX(zcldlim, qc + qi)": dict(shift=("tracer", (3, 1, 1), -2.3e-10)),
        "cldcov :555 MAX(0, qc)": dict(output="total water"), "cldcov :556 MAX(0, qi)": dict(output="total water")}


@pytest.mark.parametrize("site", sorted(SITES))
def test_value_and_slope_have_no_jump_across_the_band(site):
    """Two units to each side of the cell cover the band of this switch alone, with both edges.  Over one grid step
    a smooth function changes half as much as over two; across a jump of the value or the slope it changes as much.
    The grid avoids round numbers: AD gives a tie of jnp.maximum the mean slope, which would halve the jump."""
    x = jnp.linspace(-2.0, 2.0, 4001) + 3.3e-4

    def worst(cfg):
        out = jax.jit(jax.vmap(jax.value_and_grad(_through(site, cfg, **SCAN.get(site, {})))))(x)
        assert all(np.isfinite(a).all() for a in out)
        steps = [[float(jnp.abs(a[n:] - a[:-n]).max()) for n in (1, 2)] for a in out]
        return max(one / two for one, two in steps if two > 0.0)

    assert worst(DEFAULT) < 0.6
    assert worst(DEFAULT._replace(**{SITES[site][0]: 0.0})) > 0.9      # the scan does cross the switch


@pytest.mark.parametrize("site", sorted(SITES))
def test_every_switch_has_a_recorded_gap(site):
    """The table itself: a non-zero entry at the site's column (that the port still gives it is the test of the table above)."""
    field, name, _, (out, ocell, _) = SITES[site]
    assert GAPS[field][name][out][str(ocell[0])] > 1e-12


@pytest.mark.parametrize("name", sorted(CASES))
def test_jit_equals_eager_and_the_vjp_is_finite(name):
    z, m = CASES[name]
    run = {"conv_post": cp.port_conv_post, "sso": cp.port_sso, "cldcov": cp.port_cldcov}[m["entry"]]
    keys = {"conv_post": ("temp", "ddt_tracer_pconv", "z_dtdt", "u", "v", "t_2m", "z_ddspeed", "rho",
                          "lpi_con"),
            "sso": ("ddt_u_sso", "ddt_v_sso"), "cldcov": ("tracer", "tot_cld", "clc")}[m["entry"]]

    def f(wrap, *arrays):
        out = run(dict(z, **{f"in_{k}": a for k, a in zip(keys, arrays)}), m, DEFAULT, wrap=wrap)
        return tuple(out)

    x = [jnp.asarray(z[f"in_{k}"]) for k in keys]
    eager = f(lambda g: g, *x)
    for a, b in zip(f(jax.jit, *x), eager):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-13 * float(np.abs(b).max()))

    def total(*a):
        return sum(jnp.sum(o / (jnp.abs(e).max() + 1e-300)) for o, e in zip(f(lambda g: g, *a), eager))

    grads = jax.grad(total, argnums=tuple(range(len(x))))(*x)
    assert all(np.isfinite(g).all() for g in grads)
    # an input can be inert in one fixture (lpi_con with its flag off): non-zero per switch above
    assert any(np.any(np.asarray(g) != 0) for g in grads)


def test_invariants_of_the_default():
    z, m = CASES["conv_post_synth"]
    out = cp.port_conv_post(z, m, DEFAULT)
    t = z["in_ddt_tracer_pconv"]
    np.testing.assert_allclose(out.ddt_qc + out.ddt_qi, t[..., 1] + t[..., 2], rtol=0, atol=1e-20)
    np.testing.assert_allclose(out.rain_con_rate + out.snow_con_rate,
                               z["in_rain_con_rate_3d"][:, -1] + z["in_snow_con_rate_3d"][:, -1], rtol=1e-14)
    # running maximum: between the stored value and the true maximum
    new, stored = z["in_lpi_con"], z["in_lpi_con_max"]
    assert np.all(out.lpi_con_max >= stored) and np.all(out.lpi_con_max <= np.maximum(new, stored))
    for name in ("sso_synth_low", "sso_l90_strong_x8"):
        lim, du, dv = cp.port_sso(*CASES[name], DEFAULT)
        assert np.all(np.abs(du) <= lim) and np.all(np.abs(dv) <= lim)
    for name in ("cldcov_band", "cldcov_synth"):
        z, m = CASES[name]
        (out, hard), k = (cp.port_cldcov(z, m, c) for c in (DEFAULT, cp.HARD)), m["kstart_moist"] - 1
        qv, qc, qi = (z["in_tracer"][:, k:, q] for q in range(3))
        assert np.all(out.qv_tot[:, k:] >= 0.1 * qv)                       # ICON's vapour floor
        excess, icon = (np.asarray(o.qv_tot + o.qc_tot + o.qi_tot)[:, k:] - (qv + qc + qi) for o in (out, hard))
        cond = z["in_tot_cld"][:, k:, 1] + z["in_tot_cld"][:, k:, 2]
        assert np.all(excess >= -3.0e-3 * cond - 1e-18)                    # the smooth clips: vote C6
        assert np.all(excess <= icon + 3.0e-11)                            # the smooth floor and vapour limiter


def test_smooth_cloud_check_creates_a_little_water_near_zcldlim():
    """KNOWN DIFFERENCE: at most 3e-11 kg/kg more than ICON creates."""
    def surplus(cfg, qv, qc, qi, qc_tot, qi_tot):
        out = sp.icon_cldcov_sanity_check(qv, qc, qi, qv * 0.0, qc_tot, qi_tot, cfg=cfg)
        return np.asarray(out.qv_tot + out.qc_tot + out.qi_tot) - (qv + qc + qi)

    # ice only, ICON conserves water: condensate = zcldlim (smooth floor); vapour limiter at its tie (smooth limiter)
    for qv, qi_tot, want in ((1.0e-8, 1.0e-8, 1.0e-9 * (1.0 - 1.0 / 1.0025)), (5.0e-9, 4.5e-9, 1.25e-12 * 0.55)):
        cell = [np.array([x]) for x in (qv, 0.0, 0.0, 0.0, qi_tot)]
        assert abs(surplus(cp.HARD, *cell)[0]) < 1e-23
        np.testing.assert_allclose(surplus(DEFAULT, *cell)[0], want, rtol=1e-6)
    # random non-negative cells around the threshold, each species absent in a third of them
    rng = np.random.default_rng(0)
    cells = [10.0 ** rng.uniform(-12.0, -7.0, 400_000) * (rng.random(400_000) > 1 / 3) for _ in range(5)]
    more, cond = surplus(DEFAULT, *cells) - surplus(cp.HARD, *cells), cells[3] + cells[4]
    assert 2.0e-11 < more.max() <= 3.0e-11 and np.all(more[cond > 1.0101e-8] <= 1e-21)
    assert np.all(more >= -3.0e-3 * cond - 1e-21)


def test_zero_operands_have_a_finite_derivative():
    """KNOWN DIFFERENCE: the relative bands close where both operands are 0."""
    sw = sp._switches(DEFAULT)
    assert jax.grad(lambda s, n: sp._running_max(sw, s, n), argnums=(0, 1))(0.0, 0.0) == (1.0, 0.0)

    def liquid(qc_tot):         # ice cloud that must give up half its water; no liquid
        return sp.icon_cldcov_sanity_check(1.0e-4, 0.0, 0.0, 0.5, qc_tot, 1.8e-4).qc_tot

    # clip_q: the derivative of the clip's argument; in this case also the slope of a phase that appears
    np.testing.assert_allclose(jax.grad(liquid)(0.0), 0.5, rtol=1e-12)
    np.testing.assert_allclose(liquid(1.0e-9) / 1.0e-9, 0.5, rtol=1e-5)


def test_calm_wind_has_a_finite_gradient_and_a_nan_wind_stays_nan():
    def gust(u, cfg=DEFAULT):       # one column, penetrative convection: wind u at 850 hPa (level 2), calm at 950 hPa (level 4)
        wind = jnp.array([[u, u, 0.0, 0.0]])
        return sp.icon_conv_gust(wind, jnp.zeros((1, 4)), np.array([2]), np.array([4]), np.array([1]), jnp.array([4.0]), cfg=cfg)[0]

    assert gust(3.0) > 0.0 and jax.grad(gust)(0.0) == 0.0
    for cfg in (DEFAULT, cp.HARD):
        assert np.isnan(gust(np.nan, cfg))


def test_float32_stays_float32_and_its_gradient_is_finite():
    for name in ("conv_post_band", "sso_synth_low", "cldcov_band"):
        z, m = CASES[name]
        z32 = {k: v.astype(np.float32) if v.dtype == np.float64 else v for k, v in z.items()}
        run = {"conv_post": cp.port_conv_post, "sso": cp.port_sso, "cldcov": cp.port_cldcov}[m["entry"]]
        skip = int(m["entry"] == "sso")            # ssolim itself is a host float64 profile
        out = tuple(run(z32, m, DEFAULT))[skip:]
        for a in out:
            assert a.dtype == jnp.float32 and np.isfinite(a).all()
        x = {k: jnp.asarray(v) for k, v in z32.items() if k.startswith("in_") and v.dtype == np.float32}
        x.pop("in_vct_a", None)                    # static heights

        def total(x):
            new = tuple(run(dict(z32, **x), m, DEFAULT, wrap=lambda g: g))[skip:]
            return sum(jnp.sum(a) / (float(jnp.abs(b).max()) + 1e-30) for a, b in zip(new, out))

        for k, g in jax.grad(total)(x).items():
            assert g.dtype == jnp.float32 and np.isfinite(g).all(), (name, k)


def test_configuration():
    assert set(sp.ICON_SLOWPHYS_HARD_LIMIT) == set(sp.IconSlowphysConfig._fields)
    assert not any(sp.ICON_SLOWPHYS_HARD_LIMIT.values()) and all(DEFAULT)
    assert {s[0] for s in SITES.values()} == set(sp.IconSlowphysConfig._fields)
    assert len(SITES) == 19             # every row of the switch table of RULES.md; no entry may be dropped
    with pytest.raises(ValueError, match="temperature_width_K"):
        sp.icon_conv_rain_snow_split(1.0, 0.0, jnp.full((1, 1), 280.0), np.array([1]), 280.0, cfg=DEFAULT._replace(temperature_width_K=-1.0))


def test_sso_limit_profile_values():
    """0.05 m/s2 up to and including 20 km, e-folding over 10 km above, nest offset."""
    vct_a = np.array([41000.0, 39000.0, 21000.0, 19000.0, 1000.0, 0.0])     # full levels 40, 30, 20 km
    lim = sp.icon_sso_tendency_limit(vct_a, 5)
    np.testing.assert_allclose(lim, [0.05 * math.exp(-2.0), 0.05 * math.exp(-1.0), 0.05, 0.05, 0.05],
                               rtol=1e-15)
    np.testing.assert_array_equal(sp.icon_sso_tendency_limit(vct_a, 3, nshift_total=2), lim[2:])
    with pytest.raises(ValueError, match="needs 3 half-level heights"):   # NumPy would broadcast these two
        sp.icon_sso_tendency_limit(np.array([60000.0, 40000.0]), 2)


def test_level_index_outside_the_column_is_clipped():
    """KNOWN DIFFERENCE: non-convective columns carry mtop_con = -1; the gather stays in range."""
    z, m = CASES["conv_post_synth"]
    ice = np.zeros_like(z["in_temp"])

    def run(k):
        return sp.icon_conv_detrained_ice_to_liquid(ice, ice, ice + 1e-7, z["in_temp"], z["in_rho"],
                                                    np.full(24, k))

    for low, high in ((-1, 1), (99, 20)):
        for a, b in zip(run(low), run(high)):
            np.testing.assert_array_equal(a, b)
