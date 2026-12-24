"""RULE 5 tests of the smoothed ICON ecRad-interface port (method of test_icon_effective_radius_smooth.py).

* HARD LIMIT: every width 0 is ICON's own form, bitwise with the compiled oracle next to every threshold too
  (cases ``bands_*``; test_icon_ecrad_interface_oracle.py).
* GAP: per case, kernel and column, and per switch site, soft vs hard, as stored in
  icon_ecrad_interface_smooth_gaps.json (port/smooth_gaps.py), measured under fixed XLA flags (``icon_gaps``).
* GRADIENT: per switch site, on the column that sits inside its band: check_grads at the default, a non-zero
  derivative that differs from the one with that switch hard.
Plus jit vs eager, finite gradients in every column of the cases without NaN (all but ``edge_*``), single precision, and
the bounds the smooth forms keep.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.test_util import check_grads  # noqa: E402

from legoesm.atmosphere.physics.radiation import icon_ecrad_interface as iei  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PV = ROOT / ".physics-validator" / "icon_oracle" / "nwp_ecrad_interface_kernels"
_spec = importlib.util.spec_from_file_location("ecrad_smooth_gaps", PV / "port" / "smooth_gaps.py")
sg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sg)
cp = sg.cp

TABLE = json.loads(Path(__file__).with_name("icon_ecrad_interface_smooth_gaps.json").read_text())
CONSTS = iei.icon_ecrad_interface_constants()
CASES = {(c, k): z for c, k, z in sg.cases()}
# state inputs perturbed in the gradient tests
STATE = {"clouds": ("qc", "qi", "qr", "qs", "qg", "clc", "temp", "pres", "acdnc", "reff_liq", "reff_frz"),
         "store_fluxes": (*cp.FLUX, "sw_dn_surf_band", "sw_dn_direct_surf_band"),
         "add_3d": ("clc", "pres", "temp", *cp.DIFF3D)}


def _inputs(z, kernel):
    if kernel == "clouds":
        return cp.cloud_inputs(z)
    if kernel == "store_fluxes":
        flux, wts = cp.flux_inputs(z)
        return dict(flux, cosmu0=jnp.asarray(z["in_cosmu0"]), cosmu0mask=jnp.asarray(z["in_mask"] != 0)), wts
    return cp.diffuse_inputs(z), {}


def _call(kernel, cfg, a, static):
    """The kernel's floating outputs as a flat dict."""
    if kernel == "clouds":
        out = iei.ecrad_set_clouds(cfg, CONSTS, **a, **static)
        for k in ("mixing_ratio", "effective_radius"):
            out.update({f"{k}[{i}]": v for i, v in enumerate(out.pop(k))})
    elif kernel == "store_fluxes":
        flux = {k: v for k, v in a.items() if k not in ("cosmu0", "cosmu0mask")}
        out = iei.ecrad_store_fluxes(cfg, flux, cosmu0=a["cosmu0"], cosmu0mask=a["cosmu0mask"], zsct=1.0, **static)
    else:
        out = iei.add_3d_diffuse_rad(cfg, CONSTS, **a)
    return {k: v for k, v in out.items() if v is not None}


def _relative(case, kernel, cols, widths, outputs=None):
    """``f(u)``: outputs on the columns ``cols``, scaled by their hard maximum, as a function of a relative
    perturbation ``x (1 + u)`` of every state input."""
    z = CASES[case, kernel]
    a, static = _inputs(z, kernel)
    sel = np.asarray(cols)
    a = {k: v[sel] if v.ndim else v for k, v in a.items()}
    names = [k for k in STATE[kernel] if k in a]
    hard = _call(kernel, cp.config(z, **sg.HARD), a, static)
    outputs = outputs or tuple(hard)
    scale = {k: 1.0 / max(float(jnp.abs(hard[k]).max()), 1e-300) for k in outputs}
    cfg = cp.config(z, **widths)

    def f(u):
        out = _call(kernel, cfg, dict(a, **{k: a[k] * (1.0 + u[k]) for k in names}), static)
        return jnp.concatenate([(out[k] * scale[k]).ravel() for k in outputs])
    return f, {k: jnp.zeros_like(a[k]) for k in names}


def test_defaults_and_hard_limit():
    assert sg.DEFAULTS == dict.fromkeys(("limiter_rel_width", "positive_part_rel_width", "comparison_rel_width"), 0.01)
    assert iei.ICON_ECRAD_INTERFACE_HARD_LIMIT == dict.fromkeys(sg.DEFAULTS, 0.0)
    assert set(TABLE["gaps"]) == {*sg.DEFAULTS, "all_default"} and set(TABLE["sites"]) == set(sg.SITES)
    p = jnp.full((1, 2), 5.0e4)
    with pytest.raises(ValueError, match="limiter_rel_width"):
        iei.reff_crystal(iei.IconEcradInterfaceConfig(limiter_rel_width=-0.1), p)


@pytest.fixture(scope="module")
def measured(icon_gaps):
    return icon_gaps.measure(PV / "port" / "smooth_gaps.py")


@pytest.mark.parametrize("field", sorted(TABLE["gaps"]))
def test_gap_per_column_is_the_recorded_one(field, measured, icon_gaps):
    got, rec = measured["gaps"][field], TABLE["gaps"][field]
    assert set(got) == set(rec) == {f"{c}/{k}" for c, k in CASES}
    for name in rec:
        icon_gaps.check(got[name], rec[name])


@pytest.mark.parametrize("site", sorted(sg.SITES))
def test_gap_per_switch_site_is_the_recorded_one(site, measured, icon_gaps):
    rec = TABLE["sites"][site]
    assert set(rec) == set(sg.SITES[site][4]) and min(rec.values()) > 0.0, "the site's column misses its band"
    icon_gaps.check(measured["sites"][site], rec)


@pytest.mark.parametrize("site", sorted(sg.SITES))
def test_gradient_through_each_switch(site):
    case, kernel, col, field, outputs = sg.SITES[site]
    f, u = _relative(case, kernel, [col], sg.DEFAULTS, outputs)
    check_grads(jax.jit(f), (u,), order=1, modes=["fwd", "rev"], eps=1e-6, atol=1e-6, rtol=1e-4)
    ct = jnp.asarray(np.random.default_rng(0).uniform(0.5, 1.5, jax.eval_shape(f, u).shape))
    g = jax.vjp(f, u)[1](ct)[0]
    h = jax.vjp(_relative(case, kernel, [col], dict(sg.DEFAULTS, **{field: 0.0}), outputs)[0], u)[1](ct)[0]
    size = max(float(jnp.abs(v).max()) for v in g.values())
    assert np.isfinite(size) and size > 1e-6
    assert max(float(jnp.abs(g[k] - h[k]).max()) for k in g) > 1e-3 * size, f"{field} carries no derivative at {site}"


@pytest.mark.parametrize("case, kernel", sorted(CASES))
def test_gradients_are_finite_in_every_column(case, kernel):
    n = CASES[case, kernel]["in_ncol"]
    f, u = _relative(case, kernel, np.arange(int(n)), sg.DEFAULTS)
    g = jax.jit(jax.grad(lambda u: jnp.sum(f(u))))(u)
    assert all(np.isfinite(v).all() for v in g.values()) and any(np.any(v != 0.0) for v in g.values())


@pytest.mark.parametrize("case, kernel", [("bands_own", "clouds"), ("bands_general", "clouds"),
                                          ("bands_own", "store_fluxes"), ("bands_own", "add_3d")])
def test_jit_equals_eager_at_the_default(case, kernel):
    f, u = _relative(case, kernel, np.arange(int(CASES[case, kernel]["in_ncol"])), sg.DEFAULTS)
    with jax.disable_jit():
        eager = np.asarray(f(u))
    np.testing.assert_allclose(np.asarray(jax.jit(f)(u)), eager, rtol=1e-12, atol=1e-14)


def test_derivatives_away_from_the_switches():
    """check_grads where no switch acts: surface fields, half-level temperature, a tanh gas, all flux outputs on dark
    and lit columns, aerosol optics."""
    for case in ("reff_coupled", "default"):                               # with and without the optional 3-D fluxes
        z = np.load(sg.BANK / f"{case}.npz")
        f, u = _relative(case, "store_fluxes", np.arange(12), sg.DEFAULTS)
        assert 0 < int(z["in_mask"].sum()) < 12 and bool(z["set_l_3d_rad_fluxes"]) == (case == "reff_coupled")
        check_grads(jax.jit(f), (u,), order=1, modes=["fwd", "rev"], eps=1e-6, atol=1e-6, rtol=1e-6)
    names = ("cosmu0", "tsfc", "albvisdif", "albnirdif", "albvisdir", "albnirdir", "emis_rad")

    def surface(s):
        out = iei.ecrad_set_single_level(iei.IconEcradInterfaceConfig(), day=1, hour=0, minute=0, lon=s[:, 0],
                                         lat=s[:, 0], **{k: s[:, i] for i, k in enumerate(names)})
        return jnp.concatenate([v.reshape(s.shape[0], -1) for k, v in out.items() if k != "iseed"], axis=1)
    np.testing.assert_array_equal(jax.jacrev(lambda s: surface(s[None])[0])(jnp.asarray(z["in_sfc"][0])), np.eye(7))
    x = [jnp.asarray(z[f"in_{k}"][:2]) for k in ("temp", "pres", "pres_ifc")]

    def thermo(ut, up):
        out = iei.ecrad_set_thermodynamics(x[0] * (1.0 + ut), x[1] * (1.0 + up), x[2])
        return out["temperature_hl"] / 300.0
    zero = jnp.zeros_like(x[0])
    check_grads(thermo, (zero, zero), order=1, modes=["fwd", "rev"], eps=1e-7, atol=1e-5, rtol=1e-5)
    cfg = iei.IconEcradInterfaceConfig()
    check_grads(lambda u: iei.ecrad_set_gas(cfg, CONSTS, pres=x[1] * (1.0 + u), qv=x[1])["ch4"] * 1e6, (zero,), order=2,
                modes=["fwd", "rev"], eps=1e-4, atol=1e-5, rtol=1e-5)
    zaeq, scal, bands = cp.tegen_inputs(z)

    def tegen(u):                       # each species on its own: a common factor would leave ssa and g unchanged
        out = iei.nwp_ecrad_prep_aerosol_tegen([q[:2] * (1.0 + u[i]) for i, q in enumerate(zaeq)], *scal, **bands)
        return jnp.concatenate([out[k] for k in ("od_lw", "od_sw", "ssa_sw", "g_sw")], axis=-1)
    check_grads(tegen, (jnp.zeros((5, 2, 16)),), order=1, modes=["fwd", "rev"], eps=1e-5, atol=1e-6, rtol=1e-6)


def test_smooth_forms_keep_the_bounds():
    """At the default: cloud fraction in [0, max(1, cloud cover)], diffuse fractions in [0, 1], radii inside the clamps,
    diffuse <= total."""
    for (case, kernel), z in CASES.items():
        a, static = _inputs(z, kernel)
        out = {k: np.asarray(v) for k, v in _call(kernel, cp.config(z, **sg.DEFAULTS), a, static).items()}
        for k, v in out.items():
            if k.startswith("fr_"):
                assert v.min() >= 0.0 and v.max() <= 1.0, (case, k)
        if kernel == "add_3d":
            lit = np.asarray(a["cosmu0"]) > 0.05
            total = np.asarray(a["sw_dn"])[lit, -1] / np.asarray(a["cosmu0"])[lit]
            assert np.all(out["trsol_dn_sfc_diff"][lit] <= total * (1.0 + 1e-15)), case
        if kernel == "clouds":
            for i, lo, hi in ((0, 2.0e-6, 32.0e-6), (1, 4.0e-6, 99.0e-6)):
                r = out[f"effective_radius[{i}]"]
                assert lo * (1.0 - 1e-15) <= r.min() and r.max() <= hi * (1.0 + 1e-15), (case, i)
            assert out["fraction"].min() >= 0.0 and np.all(out["fraction"] <= np.maximum(1.0, a["clc"])), case
            if bool(z["set_ecrad_check_input"]):
                assert out["fraction"].max() == 1.0, case


def test_zero_and_negative_water():
    """Clear and dry cells: finite gradients; negative water keeps ICON's answer (ice: 4 um, liquid: NaN)."""
    cfg = iei.IconEcradInterfaceConfig()
    hard = cfg._replace(**iei.ICON_ECRAD_INTERFACE_HARD_LIMIT)
    w = jnp.array([0.0, -1e-8, 0.1])

    def droplet(c, w):
        return iei.reff_droplet(c, w, 1.0e8, 0.0, 0.0, iei.ICON_FACT_REFFC)
    for c in (cfg, hard):
        assert np.asarray(iei.reff_crystal(c, w))[:2].tolist() == [4.0e-6, 4.0e-6]
        r = np.asarray(droplet(c, w))
        assert r[0] == 2.0e-6 and np.isnan(r[1]) and np.isfinite(r[2])
        assert float(iei.reff_droplet(c, w[2], jnp.zeros(()), 0.0, 0.0, iei.ICON_FACT_REFFC)) == 32.0e-6   # x / 0
    assert np.asarray(jax.vmap(jax.grad(lambda x: iei.reff_crystal(cfg, x)))(w))[:2].tolist() == [0.0, 0.0]
    assert float(jax.grad(lambda x: droplet(cfg, x))(0.0)) == 0.0
    for dt in (jnp.float32, jnp.float64):       # water without droplets: water, number, land, glacier, factor
        x = [dt(v) for v in (10.0, 0.0, 0.3, 0.0, iei.ICON_FACT_REFFC)]
        for x[1] in (dt(0.0), dt(2e-32), dt(1e-30)):        # ... or hardly any: float32 water / number, 1 / number**2 = Inf
            no_drops = jax.grad(lambda *x: iei.reff_droplet(cfg, *x), tuple(range(5)))(*x)
            assert [float(v) for v in no_drops] == [0.0] * 5
    for x in ((0.1, 0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0, iei.ICON_FACT_REFFC)):     # hard form: ICON's 0 * Inf, 0 / 0
        assert np.isnan(iei.reff_droplet(hard, *x))
    assert float(iei.reff_droplet(cfg, 0.1, 0.0, 0.0, 0.0, iei.ICON_FACT_REFFC)) == 32.0e-6         # Python floats


@pytest.mark.parametrize("lo, hi, k", [(2.0e-6, 32.0e-6, 0), (5.0e-6, 99.0e-6, 1)])
def test_smooth_radius_clamp_never_leaves_its_bounds(lo, hi, k):
    """A dense sweep through both bands of the external-radius clamps."""
    x = jnp.concatenate([jnp.linspace(0.97, 1.03, 20001) * b for b in (lo, hi)])[None]
    o = jnp.ones_like(x)
    for general in (False, True):
        r = np.asarray(iei.ecrad_set_clouds(
            iei.IconEcradInterfaceConfig(), CONSTS, qc=o, qi=o, clc=o, temp=o, pres=o, lat=jnp.zeros(1), icpl_reff=1,
            reff_liq=x, reff_frz=x, use_general_cloud_optics=general)["effective_radius"][k])
        assert (r.min(), r.max()) == (lo, hi)


@pytest.mark.parametrize("case, kernel", [("bands_own", "clouds"), ("bands_own", "store_fluxes"),
                                          ("thresholds", "add_3d"), ("bands_general", "clouds"),
                                          ("reff_coupled", "clouds")])
def test_single_precision_state_stays_single_with_finite_gradients(case, kernel):
    z = CASES[case, kernel]
    a, static = _inputs(z, kernel)
    a = {k: v.astype(jnp.float32) if v.dtype == jnp.float64 and v.ndim else v for k, v in a.items()}
    a.update({k: float(v) for k, v in a.items() if k in ("fact_reffc", "clc_min")})
    cfg = cp.config(z, **sg.DEFAULTS)
    out = _call(kernel, cfg, a, static)
    assert {k: v.dtype for k, v in out.items()} == dict.fromkeys(out, jnp.float32)
    names = [k for k in STATE[kernel] if k in a]
    g = jax.grad(lambda s: sum(jnp.sum(v) for v in _call(kernel, cfg, dict(a, **s), static).values()))(
        {k: a[k] for k in names})
    assert all(np.isfinite(v).all() for v in g.values())


def test_grazing_sun_has_finite_derivatives_in_single_precision():
    """cosmu0 = 2**-70: every transmissivity is 1, its derivative -2**70 is a float32 number, 1 / cosmu0**2 is not.
    Above the EPSILON floor the diffuse fraction does not depend on cosmu0: only rounding is left of its derivative
    (vote D5)."""
    mu, two = jnp.array([2.0**-70], jnp.float32), jnp.ones((1, 2), jnp.float32)
    flux = {k: two * (0.0 if "up" in k or k == "sw_dn_direct" else 2.0**-70) for k in cp.FLUX}
    flux.update(sw_up=two * 2.0**-70 * jnp.array([1.0, 0.0], jnp.float32), sw_dn_surf_band=two[:, :1] * 2.0**-70,
                sw_dn_direct_surf_band=two[:, :1] * 0.0)

    def f(mu):
        out = iei.ecrad_store_fluxes(iei.IconEcradInterfaceConfig(), flux, cosmu0=mu, cosmu0mask=mu > 0.0, zsct=1.0,
                                     **dict.fromkeys(("nir_weights", "vis_weights", "par_weights"), ((0,), (1.0,))))
        return jnp.stack([out["trsolall"][0, 1], out["trsol_up_toa"][0], out["trsol_dn_sfc_diff"][0], out["trsol_nir_sfc"][0]])
    np.testing.assert_array_equal(f(mu), np.ones(4))
    for jac in (jax.jacrev, jax.jacfwd):
        np.testing.assert_array_equal(jac(f)(mu)[:, 0], np.full(4, -(2.0**70)))
    flux.update(sw_dn_surf_band=two[:, :1] * 5 * 2.0**-73, sw_dn_direct_surf_band=two[:, :1] * 3 * 2.0**-73)

    def fraction(mu):
        return iei.ecrad_store_fluxes(iei.IconEcradInterfaceConfig(), flux, cosmu0=mu, cosmu0mask=mu > 0.0, zsct=1.0, **dict.fromkeys(
            ("nir_weights", "vis_weights", "par_weights"), ((0,), (1.0,))))["fr_nir_sfc_diff"][0]
    np.testing.assert_allclose(fraction(mu), 0.4, rtol=1e-6)
    for jac in (jax.jacrev, jax.jacfwd):
        assert abs(float(jac(fraction)(mu)[0])) * float(mu[0]) <= 4.0 * np.finfo(np.float32).eps


def test_tegen_and_gas_keep_single_precision():
    q = [jnp.full((1, 2), 1e-3, jnp.float32)] * 5
    tables = [np.full((3, 5), v, np.float32) for v in (0.2, 0.5, 0.7)]
    out = iei.nwp_ecrad_prep_aerosol_tegen(q, *tables, n_bands_lw=1, n_bands_sw=2)
    assert all(v.dtype == jnp.float32 for v in out.values())
    p = jnp.full((1, 2), 5e4, jnp.float32)
    gas = iei.ecrad_set_gas(iei.IconEcradInterfaceConfig(), CONSTS, pres=p, qv=p)
    assert all(v.dtype == jnp.float32 for v in gas.values())


def test_integer_and_mixed_input_types():
    """Integer pressure (gases, half-level temperature) and latitude (single-column mode) give what the same float values
    give (vote D4); the seed is int32 whatever the integer type of the date; single-precision sun with double clouds."""
    cfg = iei.IconEcradInterfaceConfig(l_scm_mode=True, lon_scm=14.0, lat_scm=52.0, decorr_pole=1000.0)
    p, a, o = jnp.array([[50000, 90000]]), jnp.array([1]), jnp.ones((1, 2))
    for f in (lambda t: iei.ecrad_set_gas(cfg, CONSTS, pres=p.astype(t), qv=0.01 * o),
              lambda t: iei.ecrad_set_clouds(cfg, CONSTS, qc=o, qi=o, clc=o, temp=o, pres=o, lat=a.astype(t), icpl_reff=1,
                                             reff_liq=o, reff_frz=o)["decorrelation_length"],
              lambda t: iei.ecrad_set_thermodynamics(280.0 * o, p.astype(jnp.int32 if t is int else t),
                                                     jnp.array([[1000, 60000, 100000]], jnp.int32 if t is int else t))):
        jax.tree.map(np.testing.assert_array_equal, f(int), f(float))
    assert float(iei.ecrad_set_gas(cfg, CONSTS, pres=p, qv=0.01 * o)["o2"][0, 0]) == cfg.vmr_o2
    for t in (jnp.int8, jnp.int32, jnp.int64):
        seed = iei.create_rdm_seed(0.0, 0.0, iei.create_rdm_seed_in_time(t(31), t(23), t(59)))
        assert seed.dtype == jnp.int32 and int(seed) == 23 * 60 + 59 + 31
        assert iei.create_rdm_seed(0.0, 0.0, t(5)).dtype == jnp.int32
    out = iei.ecrad_set_thermodynamics(*(x.astype(jnp.float32) for x in (280.0 * o, p, jnp.array([[1000, 60000, 100000]]))))
    assert {v.dtype for v in out.values()} == {jnp.dtype(jnp.float32)}
    # faint surface light in double precision next to single-precision broadband fluxes: EPSILON is that of the bands
    flux = {k: jnp.ones((1, 2), jnp.float32) for k in cp.FLUX}
    flux.update(sw_dn_surf_band=jnp.array([[1e-8]]), sw_dn_direct_surf_band=jnp.array([[5e-9]]))
    for cfg in (iei.IconEcradInterfaceConfig(), iei.IconEcradInterfaceConfig(**sg.HARD)):
        fr = iei.ecrad_store_fluxes(cfg, flux, cosmu0=jnp.ones(1), cosmu0mask=jnp.ones(1, bool), zsct=1.0,
                                    **dict.fromkeys(("nir_weights", "vis_weights", "par_weights"), ((0,), (1.0,))))
        np.testing.assert_allclose(fr["fr_nir_sfc_diff"], 0.5, rtol=1e-12)
    z = CASES["bands_own", "add_3d"]
    a = cp.diffuse_inputs(z)
    for cfg in (cp.config(z), cp.config(z, **sg.DEFAULTS)):
        mixed = iei.add_3d_diffuse_rad(cfg, CONSTS, **dict(a, cosmu0=a["cosmu0"].astype(jnp.float32)))
        np.testing.assert_allclose(mixed["fr_nir_sfc_diff"], iei.add_3d_diffuse_rad(cfg, CONSTS, **a)["fr_nir_sfc_diff"], rtol=1e-12)
