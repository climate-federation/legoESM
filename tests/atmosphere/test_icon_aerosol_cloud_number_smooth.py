"""RULE 5 tests of the smooth default of the ICON aerosol / cloud-droplet-number port.

* HARD LIMIT: every width at 0 is bitwise with the compiled oracle
  (test_icon_aerosol_cloud_number_oracle.py::test_icon_aerosol_cloud_number_oracle_bitwise).
* GAP: per fixture column, each width at its default (others 0) and all together vs the hard limit,
  stored in icon_aerosol_cloud_number_smooth_gaps.json (port/smooth_gaps.py), checked through
  ``icon_gaps``.  port/mutant_sweep.py puts each smoothed site back to ICON's hard form, one at a
  time: the table changes for every site but MIN(8, ..), which has no visible gap.
* GRADIENT: at the default, per smoothed site, on the columns built for it with the largest gap of
  its field: forward derivative converges to central differences, ``check_grads``, and the VJP is
  finite and differs from that of the port with THAT ONE SITE put back to ICON's hard form.  Limits no
  banked column reaches or shows have direct tests at the tie: MIN(8, ..), DeMott's and the dust routine's.
Plus jit = eager, and the facts behind the switches that stay hard (votes C9, C10, C13).
"""
import importlib.util
import json
import types
from pathlib import Path

import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.test_util import check_grads  # noqa: E402

from legoesm.atmosphere.physics.microphysics import icon_aerosol_cloud_number as acn  # noqa: E402

PV = (Path(__file__).resolve().parents[2] / ".physics-validator" / "icon_oracle"
      / "nwp_aerosol_cloud_number_coupling")
FIX = PV / "banked" / "fixtures"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sg = _load("aerosol_smooth_gaps", PV / "port" / "smooth_gaps.py")
HARD_SITES = _load("aerosol_mutant_sweep", PV / "port" / "mutant_sweep.py").SITES
fd_bad = _load("aes_smooth_tests", Path(__file__).parent / "microphysics" / "unit"
               / "test_icon_aes_graupel_smooth.py").fd_bad

GAPS = json.loads(Path(__file__).with_name("icon_aerosol_cloud_number_smooth_gaps.json").read_text())
CASES = {name: (arrays, m) for name, arrays, m in sg.cases(FIX)}
DEFAULTS = {"limiter_rel_width": 0.01, "positive_part_rel_width": 0.01, "comparison_rel_width": 0.01}
HARD = acn.ICON_AEROSOL_CLOUD_NUMBER_HARD_LIMIT
LIM, POS, CMP = DEFAULTS
C = acn.icon_aerosol_cloud_number_constants()
TABS = acn.icon_lookupcreate_segalkhain(C)
AER = ("aer_ss", "aer_so4", "aer_org", "aer_dust")
STATE = {"interp4d": ("ncn", "wcb"), "interp2d": ("ncn", "wcb"), "specccn_simple": ("ncn",),
         "specccn_cams": ("ncn", "w", "rho"), "cdnc": ("pres_sfc", "pres", "cloud_num", "eis"),
         "ncn_tegen": AER, "update_cloud_num": AER, "cooper": ("t",), "demott": ("t", "aerncn"), "dust": ("aer_dust",),
         "init_cloud_num_cdnc": ("ncn", "w", "rho"),                        # the CAMS arm
         "calc_cloud_num_cdnc": ("pres_sfc", "pres", "cloud_num", "eis")}   # the profile arm
# smoothed site: (its width field, fixture, the fixture's columns built for it, its label in
# mutant_sweep.SITES; None: a site of icon_effective_radius.py, compared with the whole field hard)
SITES = {
    "lookup_4d_ln_ncn": (POS, "interp4d_tiny", range(12, 30), "ln_ncn"),
    "lookup_2d_ln_ncn": (POS, "interp2d_tiny", range(12, 30), "ln_ncn"),
    "lookup_4d_w": (POS, "interp4d_bands", range(16), "w_table_start"),
    "lookup_2d_w": (POS, "interp2d_bands", range(16), "w_table_start"),
    "lookup_4d_cap": (LIM, "interp4d_bands", range(16, 55), "cap"),
    "lookup_2d_cap": (LIM, "interp2d_bands", range(16, 55), "cap"),
    "lookup_4d_reset": (CMP, "interp4d_tiny", range(12), "reset"),
    "lookup_2d_reset": (CMP, "interp2d_tiny", range(12), "reset"),
    "simple_floor": (LIM, "specccn_simple_bands", range(64), "simple_floor"),
    "cams_qnc_floor": (LIM, "specccn_cams_bands", range(6), "cams_qnc_floor"),
    "cams_w_floor": (LIM, "specccn_cams_bands", range(6, 11), "cams_w_floor"),
    "cams_maxval": (LIM, "specccn_cams_bands", range(11, 16), "cams_maxval"),
    "gate_ratio": (CMP, "cdnc_bands", range(8), "gate_ratio"),
    "gate_eis": (CMP, "cdnc_bands", range(8, 14), "gate_eis"),
    "wfac_max": (LIM, "cdnc_bands", range(15), "wfac_max"),
    "ncn_bg": (LIM, "cdnc_bands", range(15, 20), "ncn_bg"),
    "dust_level_test": (CMP, "dust_inverted", range(192), None),        # the only comparison of that routine
}


def test_defaults_and_hard_limit():
    assert acn.icon_aerosol_cloud_number_widths() == DEFAULTS
    assert HARD == {k: 0.0 for k in DEFAULTS}
    assert set(GAPS) == set(DEFAULTS) | {"all_default"}
    assert all(set(g) == set(CASES) for g in GAPS.values())
    with pytest.raises(ValueError, match="limiter_rel_width"):
        acn.icon_aerosol_cloud_number_widths(acn.IconAerosolCloudNumberConfig(limiter_rel_width=-0.1))


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("field", sorted(DEFAULTS) + ["all_default"])
def test_default_gap_per_column_is_the_recorded_one(icon_gaps, field, name):
    gaps = icon_gaps.measure(PV / "port" / "smooth_gaps.py", FIX)
    icon_gaps.check(gaps[field][name], GAPS[field][name])


def _copy_of_the_port(label=None):
    """A second copy of the port; ``label``: with that smoothed site put back to ICON's hard form."""
    src = Path(acn.__file__).read_text()
    if label:
        _, old, new = HARD_SITES[label]
        assert src.count(old) == 1, label
        src = src.replace(old, new)
    mod = types.ModuleType(acn.__name__)
    exec(compile(src, acn.__file__, "exec"), mod.__dict__)  # noqa: S102 (own source)
    return mod


def _relative_fn(name, cols, widths, tag=""):
    """Outputs (flattened, normalised per array by the hard form's max) as a function of a relative
    perturbation ``u`` of the routine's state inputs, ``x (1 + u)``, on the selected columns.  Returns
    also the point ``u0`` the derivatives are taken at: every state array shifted by a different
    0.1-0.4 %, off the table nodes the fixtures sit on (the interpolation has kinks there, vote C5)."""
    arrays, m = CASES[name]
    sel = np.asarray(list(cols))
    a = {k: jnp.asarray(v[sel]) for k, v in arrays.items()}
    st = STATE[m["entry"]]
    s = {k: (1 if k == "istart" else len(sel) if k in ("n", "ie", "iend") else v) for k, v in m["scalars"].items()}
    sizes = [a[k].size for k in st]
    key = f"{tag}{name}{sel.tolist()}"          # the runners cache the compiled kernel under it

    def call(st_arrays, w):
        return sg.cp.RUNNERS[m["entry"]](key, dict(a, **st_arrays), s, C, TABS, w)
    hard = call({}, HARD)
    outs = sorted(k for k in hard if not (m["entry"] == "cdnc" and k == "cloud_num"))      # passed through
    norm = {k: 1.0 / max(float(jnp.abs(hard[k]).max()), 1e-300) for k in outs}

    def f(u):
        parts = jnp.split(u, np.cumsum(sizes)[:-1])
        out = call({k: a[k] * (1.0 + p.reshape(a[k].shape)) for k, p in zip(st, parts)}, widths)
        return jnp.concatenate([(out[k] * norm[k]).ravel() for k in outs])
    u0 = jnp.concatenate([jnp.full(n, 1.0e-3 * (i + 1)) for i, n in enumerate(sizes)])
    return f, u0, outs, [int(np.size(hard[k])) for k in outs]


def _largest_gap(field, name, cols, n=4):
    g = {int(i): v for i, v in GAPS[field][name].items() if int(i) in cols}
    return sorted(sorted(g, key=lambda i: -g[i])[:n])


def _vjp(f, u0):
    ct = jax.random.normal(jax.random.PRNGKey(0), jax.eval_shape(f, u0).shape)
    return np.asarray(jax.vjp(jax.jit(f), u0)[1](ct)[0])


# A site counts when hardening it moves the VJP by more than this part of the largest derivative (vote D5).
# Measured: 5.9e-3 (wfac_max) to 1.0 over the sites, 0 for an unchanged copy of the port.
SITE_VJP_CHANGE = 1.0e-3


@pytest.mark.parametrize("site", sorted(SITES))
def test_gradients_at_the_default(site, monkeypatch):
    field, name, cols, label = SITES[site]
    cols = _largest_gap(field, name, cols)
    assert cols, f"{site}: no column of {name} has a {field} gap, the gradient test would be vacuous"
    f, u0, outs, sizes = _relative_fn(name, cols, DEFAULTS)
    f = jax.jit(f)
    bad = fd_bad(f, u0, outs, sizes)
    assert not bad, (name, cols, bad)
    check_grads(f, (u0,), order=1, modes=["rev"], eps=1e-7, atol=1e-6, rtol=1e-3)
    g = _vjp(f, u0)
    if label:
        monkeypatch.setattr(sg.cp, "acn", _copy_of_the_port(label))
    gh = _vjp(_relative_fn(name, cols, DEFAULTS if label else dict(DEFAULTS, **{field: 0.0}), tag=f"hard {site} ")[0], u0)
    assert np.isfinite(g).all() and np.abs(g).max() > 0.0
    assert np.abs(g - gh).max() > SITE_VJP_CHANGE * np.abs(g).max(), f"{site}: its smoothing carries no derivative on {name} {cols}"


@pytest.mark.parametrize("name", ["cdnc_bands", "specccn_cams_bands"])
def test_an_unchanged_copy_of_the_port_does_not_count(name, monkeypatch):
    """Control of the test above: its criterion must not fire when nothing but the compilation changes."""
    f, u0, *_ = _relative_fn(name, range(16), DEFAULTS)
    g = _vjp(f, u0)
    monkeypatch.setattr(sg.cp, "acn", _copy_of_the_port())
    gc = _vjp(_relative_fn(name, range(16), DEFAULTS, tag="copy ")[0], u0)
    assert np.abs(g - gc).max() <= SITE_VJP_CHANGE * np.abs(g).max()


@pytest.mark.parametrize("name", ["ncn_tegen_full", "cooper", "demott", "update_cloud_num_full", "init_g2_c0", "calc_g1"])
def test_the_other_routines_are_differentiable(name):
    """The Tegen profile (linear in the optical depths) and Cooper's formula have no switch on state; the
    dispatchers pass the derivative of the arm they select."""
    if name in ("ncn_tegen_full", "cooper"):
        assert not any(GAPS[f][name] for f in GAPS)
    f, u0, _, _ = _relative_fn(name, range(1, 9), DEFAULTS)
    f = jax.jit(f)
    check_grads(f, (u0,), order=1, modes=["rev"], eps=1e-7, atol=1e-6, rtol=1e-3)
    assert np.abs(np.asarray(jax.grad(lambda u: f(u).sum())(u0))).max() > 0.0


@pytest.mark.parametrize("routine, limit, x_ref", [("demott", 1.0e7, 1.0e3), ("demott", 1.0e-7, 1.0e3),
                                                   ("dust", 1.0e5, 1.0e-4), ("dust", 1.0, 1.0e-4)])
def test_limits_of_the_ice_and_dust_numbers(routine, limit, x_ref):
    """No banked point sits in the band of these limits (icon_effective_radius.py): the aerosol number
    (DeMott) or the optical depth (dust, surface at 900 m, far from its 3000 m tests) is placed there."""
    def number(x, widths):
        if routine == "demott":
            return sg.cp.run_demott("", dict(t=jnp.full(3, 255.0), aerncn=x), {}, C, TABS, widths)["znin"]
        return sg.cp.run_dust("", dict(hhl=jnp.full(3, 1000.0), hhl1=jnp.full(3, 900.0), aer_dust=x), {}, C, TABS,
                              widths)["ncn_dust"]
    one = np.asarray(number(jnp.full(3, x_ref), HARD))
    slope = np.log(np.asarray(number(jnp.full(3, 2.0 * x_ref), HARD)) / one) / np.log(2.0)   # a power law inside
    x = jnp.asarray(x_ref * (limit * np.array([0.997, 1.0, 1.003]) / one) ** (1.0 / slope))
    gap = (np.asarray(number(x, DEFAULTS)) - np.asarray(number(x, HARD))) / limit * (-1.0 if limit > 1.0 else 1.0)
    assert (gap > 0.0).all() and (gap <= 0.0025 * (1 + 1e-9)).all()
    f = jax.jit(lambda u: number(x * (1.0 + u), DEFAULTS) / limit)
    check_grads(f, (jnp.zeros(3),), order=1, modes=["rev"], eps=1e-7, atol=1e-6, rtol=1e-3)
    g = np.asarray(jax.grad(lambda u: f(u).sum())(jnp.zeros(3)))
    assert (g > 0.0).all() and 0.45 < g[1] / slope[1] < 0.55        # the hard form gives 0 or 1 at the limit


@pytest.mark.parametrize("name", ["interp4d_bands", "interp2d_tiny", "specccn_simple_bands", "specccn_cams_bands",
                                  "cdnc_bands", "update_cloud_num_full"])
def test_eager_vs_jit_parity_at_the_default(name):
    f, u0, _, _ = _relative_fn(name, range(CASES[name][1]["scalars"].get("ie", 55 if "bands" in name else 30)), DEFAULTS)
    with jax.disable_jit():
        eager = np.asarray(f(u0))
    np.testing.assert_allclose(eager, np.asarray(jax.jit(f)(u0)), rtol=1e-9, atol=1e-18)


def _out(name, widths):
    arrays, m = CASES[name]
    return sg.run(name, arrays, m, widths, C, TABS)


def test_omitted_widths_are_the_config_defaults():
    a, _ = CASES["interp2d_bands"]
    got = np.asarray(acn.icon_interpol_nccn_segalkhain_2d(C, TABS[1], a["ncn"], a["wcb"]))
    np.testing.assert_allclose(got, _out("interp2d_bands", DEFAULTS)["nccn"], rtol=1e-12)
    hard = _out("interp2d_bands", HARD)["nccn"]
    assert np.abs(got - hard).max() > 1e-3 * hard.max()


def test_gradients_are_finite_without_aerosol_or_updraft():
    """ncn = 0 (LOG(0) in ICON's lookup), w <= 0, zero optical depths."""
    zero = jnp.zeros(3)
    w = jnp.array([-1.0, 0.0, 2.0])
    for fn, x in ((lambda n: acn.icon_interpol_nccn_segalkhain_2d(C, TABS[1], n, w), zero),
                  (lambda v: acn.icon_interpol_nccn_segalkhain_2d(C, TABS[1], 1.0e9, v), w),
                  (lambda n: acn.icon_interpol_nccn_segalkhain_4d(C, TABS[0], 0.0355, 0.3, n, w), zero),
                  (lambda n: acn.icon_specccn_segalkhain_simple(C, TABS[1], n, zero), zero),
                  (lambda n: acn.icon_specccn_segalkhain_cams(C, TABS[0], n, jnp.zeros((3, 5)), jnp.ones((3, 4)),
                                                              zero)[1], jnp.zeros((3, 4, 11))),
                  (lambda t: acn.icon_update_cloud_num(C, TABS[1], CASES["update_cloud_num_full"][0]["hhl"][:3],
                                                       t, t, t, t, zero), zero)):
        assert np.isfinite(np.asarray(jax.grad(lambda v: fn(v).sum())(x))).all()


def test_bounds_the_smooth_default_keeps():
    """Never more droplets than aerosol, never below ICON's floors, never a negative number."""
    for name, (a, m) in CASES.items():
        out = _out(name, DEFAULTS)
        written = {k: v[v != -999.0] for k, v in out.items()}
        if m["entry"] in ("interp4d", "interp2d"):
            assert (out["nccn"] <= a["ncn"]).all() and (out["nccn"] >= 0.0).all(), name
        if m["entry"] in ("specccn_simple", "update_cloud_num"):
            assert (written["cloud_num"] >= 1.0e7).all(), name
        if m["entry"] == "specccn_cams":
            assert (written["qnc"] >= 1.0e7).all() and (written["cloud_num"] >= 1.0e7).all(), name
        if m["entry"] == "cdnc":
            assert (written["acdnc"] > 0.0).all(), name


def test_column_maximum_fold():
    """Vote C11: never below the maximum, at most (2 + w)/(2 - w) times it, exact when the largest
    level stands out by more than the band."""
    w = DEFAULTS[LIM]
    sw = acn._sw(DEFAULTS)
    for n in (2, 12, 90):
        m = float(acn._column_max(sw, jnp.full((1, n), 3.0e7))[0]) / 3.0e7
        assert 1.0 + w / 4 - 1e-12 <= m <= (2 + w) / (2 - w) + 1e-12
    q = jnp.asarray(np.random.default_rng(0).uniform(1.0e7, 1.0e9, (200, 90)))
    m, top2 = np.asarray(acn._column_max(sw, q)), np.sort(np.asarray(q), axis=1)[:, -2:]
    assert (m >= top2[:, 1]).all() and (m <= top2[:, 1] * (2 + w) / (2 - w)).all()
    clear = top2[:, 0] * 1.02 < top2[:, 1]
    assert clear.any() and (m[clear] == top2[clear, 1]).all()


def test_the_floors_after_the_first_bind_only_by_rounding():
    """Vote C10: without aerosol every cell sits on 10e6 to rounding, not 0.25 % above it."""
    out = _out("specccn_cams_floor", DEFAULTS)
    np.testing.assert_allclose(out["qnc"], 1.0e7, rtol=4e-16)
    assert (out["cloud_num"] <= 1.0e7 * 1.01006).all()


def test_the_log_guard_cannot_reach_the_output():
    """Vote C9: an aerosol number below 2e-8 activates to exactly 0 for every CAMS species and updraft, in
    both forms, so ICON's MAX(ncn_j, 1e-18) stays hard."""
    ncn = jnp.array([0.0, 1.0e-30, 1.0e-18, 1.0e-9, 1.99e-8])[:, None, None]
    w = jnp.array([0.05, 0.3, 1.0, 5.0, 9.0])[:, None]
    for wd in (HARD, DEFAULTS):
        got = acn.icon_interpol_nccn_segalkhain_4d(C, TABS[0], jnp.asarray(C["cams_r2"]), jnp.asarray(C["cams_lsigs"]),
                                                   ncn, w, widths=wd)
        assert got.shape == (5, 5, 11) and not np.any(np.asarray(got))


def test_upper_limit_of_the_pressure_factor():
    """MIN(8, 0.8 pres_sfc/pres) enters as EXP(1 - 64): lowering the 8 to 7.5 changes no bit of any
    profile, so its smoothing has no recorded gap (mutant_sweep.py: "wfac_min" is not caught).  The same
    line is therefore tested with the limit at 2, where the profile shows it: value and derivative at the
    tie, hard form outside the band."""
    for wd in (HARD, DEFAULTS):
        for name in ("cdnc_bands", "cdnc_default", "cdnc_sc7"):
            arrays, m = CASES[name]
            low = sg.run(name, arrays, m, wd, dict(C, cdnc_wfac_max=7.5), TABS)["acdnc"]
            np.testing.assert_array_equal(low, _out(name, wd)["acdnc"], err_msg=name)

    def above_bg(r, wd):        # (profile - background) / (cloud_num - background) = EXP(1 - wfac**2) at pres = r * tie
        n = r.shape[0]
        out = acn.icon_calc_cdnc_from_cloud_num(dict(C, cdnc_wfac_max=2.0), jnp.full(n, 1.0e5), 4.0e4 * r[:, None],
                                                jnp.zeros((n, 1)), jnp.full(n, 2.0e8), jnp.zeros(n, int), jnp.zeros(n),
                                                1000.0, widths=wd)
        return (out[:, 0] - 5.0e7) / 1.5e8
    r = jnp.array([0.98, 1.0 - 1e-9, 1.0, 1.0 + 1e-9, 1.02])      # limit binds below 1; band 0.99 .. 1.01
    v, vh = (np.asarray(above_bg(r, wd)) for wd in (DEFAULTS, HARD))
    np.testing.assert_allclose(v[[0, 4]], vh[[0, 4]], rtol=1e-12)
    np.testing.assert_allclose(vh[2], np.exp(-3.0), rtol=1e-12)
    np.testing.assert_allclose(v[2], np.exp(1.0 - (2.0 * (1.0 - 0.01 / 4)) ** 2), rtol=1e-12)
    g, gh = (np.asarray(jax.grad(lambda x: above_bg(x, wd).sum())(r)) for wd in (DEFAULTS, HARD))
    np.testing.assert_allclose(g[[0, 4]], gh[[0, 4]], rtol=1e-9, atol=1e-12)
    assert gh[1] == 0.0 < gh[3] and 0.45 < g[2] / gh[3] < 0.55     # the hard form gives 0 or 1 here
    check_grads(lambda x: above_bg(x, DEFAULTS), (jnp.array([0.996, 1.0, 1.003]),), order=1, modes=["rev"], eps=1e-7,
                atol=1e-6, rtol=1e-3)


def test_an_inversion_level_outside_the_column_raises():
    """Vote D3: only where the value is known (not under jit) and only for the columns computed."""
    def cdnc(kc, **r):
        one = jnp.ones(2)
        return acn.icon_calc_cdnc_from_cloud_num(C, 1.0e5 * one, 9.0e4 * jnp.ones((2, 3)), jnp.zeros((2, 3)), 2.0e8 * one,
                                                 kc, one, 7.0, **r)
    for kc in (-1, 3):
        with pytest.raises(ValueError, match="kc_inv outside 0..2"):
            cdnc(jnp.array([kc, 1]))
        assert np.isfinite(np.asarray(cdnc(jnp.array([kc, 1]), iv_start=1))).all()
        jax.jit(cdnc)(jnp.array([kc, 1]))


def test_the_inversion_level_comparison_is_an_index_test():
    """Vote C13: with pressure increasing downward ``pres >= pres(kc_inv)`` is ``k >= kc_inv`` and
    ``pres >= pres_sfc`` is false (column 15 of the older fixtures holds the planted exact tie)."""
    for name in ("cdnc_bands", "cdnc_default"):
        a, _ = CASES[name]
        kc, p = a["kc_inv"] - 1, a["pres"]
        assert (np.diff(p, axis=1) > 0.0).all()
        np.testing.assert_array_equal(p >= np.take_along_axis(p, kc[:, None], axis=1),
                                      np.arange(p.shape[1])[None, :] >= kc[:, None])
        tie = np.argwhere(p >= a["pres_sfc"][:, None]).tolist()
        assert tie == ([] if name == "cdnc_bands" else [[14, 11]])
