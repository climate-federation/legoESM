"""RULE 5 tests of the smoothed ICON cloud-cover port: the five switch fields of the
ICON microphysics ports (icon_switches) and their method (test_icon_aes_graupel_smooth.py).

* HARD LIMIT: every field at 0 is the literal hard form, bitwise with the compiled
  oracle (test_icon_cloud_cover.py::test_icon_cloud_cover_oracle_bitwise).
* GAP: per fixture column, that field at its default (others 0) vs the hard limit,
  stored in icon_cloud_cover_smooth_gaps.json (port/smooth_gaps.py --write), asserted
  at rtol 1e-6 / atol 1e-12 plus the non-zero pattern; the all-fields-default gap too.
* GRADIENT: at the default, on the 4 columns of the fixture with that field's largest
  gap: forward derivative converges to central differences per output array, the VJP
  is finite and differs from the one with that field hard (its smoothing carries
  derivative), plus ``check_grads`` where its single eps does not cross a band edge.
Plus eager vs jit parity at the default.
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

from legoesm.atmosphere.physics.clouds import icon_cloud_cover as icc  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "cloud_cover"
FIX = PV / "banked" / "fixtures"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sg = _load("cldcov_smooth_gaps", PV / "port" / "smooth_gaps.py")
# the FD-convergence criterion of the AES graupel port's RULE 5 tests, reused
fd_bad = _load("aes_smooth_tests", ROOT / "tests" / "atmosphere" / "microphysics" / "unit"
               / "test_icon_aes_graupel_smooth.py").fd_bad

GAPS = json.loads(Path(__file__).with_name("icon_cloud_cover_smooth_gaps.json").read_text())
CASES = {name: (z, m) for name, z, m in sg.cases(FIX)}
DEFAULTS = {"presence_width": 1e-9, "temperature_width_K": 0.1, "limiter_rel_width": 0.01,
            "positive_part_rel_width": 0.01, "comparison_rel_width": 0.01}
# perturbed inputs and differentiated outputs per routine
STATE = {"koe": ("tt", "qv", "qc", "qi", "qs", "pmfude_rate", "plu", "rhoc_tend"),
         "cosmo": ("t", "qv", "qc", "qi"), "simple": ("qc", "qi")}
OUTS = {"koe": ("cc_tot", "qc_tot", "qi_tot", "qc_sgs", "ttend_clcov"),
        "cosmo": ("clc_sgs", "clc_con", "zwv", "zclc", "zclwc", "zciwc"),
        "simple": ("cc_tot", "qc_tot", "qi_tot")}
# fields whose largest-gap columns hold cells on a C1 band edge, so check_grads' single
# eps 1e-7 cannot certify them; FD convergence (first order allowed) carries the claim
EDGE_FIELDS = set()


def test_defaults_and_hard_limit():
    assert icc.icon_cloud_cover_widths(icc.IconCloudCoverConfig()) == DEFAULTS
    assert icc.ICON_CLOUD_COVER_HARD_LIMIT == {k: 0.0 for k in DEFAULTS}
    assert set(DEFAULTS) | {"all_default"} == set(GAPS)
    with pytest.raises(ValueError, match="limiter_rel_width"):
        icc.icon_cloud_cover_widths(icc.IconCloudCoverConfig(limiter_rel_width=-0.1))


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("field", sorted(DEFAULTS) + ["all_default"])
def test_default_gap_per_column_is_the_recorded_one(field, name):
    z, m = CASES[name]
    hard = sg.run(z, m, icc.ICON_CLOUD_COVER_HARD_LIMIT)
    widths = DEFAULTS if field == "all_default" else sg.one_field(field)
    gap = sg.column_gap(sg.run(z, m, widths), hard)
    rec = np.zeros_like(gap)
    for i, v in GAPS[field][name].items():
        rec[int(i)] = v
    np.testing.assert_allclose(gap, rec, rtol=1e-6, atol=1e-12)
    assert np.array_equal(gap > 0.0, rec > 0.0)


def _largest_gap(field, n=4):
    name = max(GAPS[field], key=lambda c: max(GAPS[field][c].values(), default=0.0))
    g = GAPS[field][name]
    return name, sorted(int(i) for i in sorted(g, key=lambda i: -g[i])[:n])


def _relative_fn(name, cols, widths):
    """Outputs (flattened, normalised per array by the hard form's max) as a function of
    a relative perturbation ``u`` of the routine's state inputs, ``x (1 + u)``."""
    z, m = CASES[name]
    kind = m["kind"]
    sel = np.asarray(cols)
    a = {k[3:]: z[k][sel] for k in z.files if k.startswith("in_")}
    st, outs = STATE[kind], OUTS[kind]
    base = {k: jnp.asarray(a[k]) for k in st}
    ncol = len(cols)
    if kind == "koe":
        cfg = sg.cp.koe_config(m)
        o = m["opts"]
        a["lstratocumulus"] = a.pop("lstrato") != 0
        f0 = icc.KoeFields(**{k: jnp.asarray(a[k]) for k in icc.KoeFields._fields})

        def call(s, w):
            return icc.icon_cldcov_koe(f0._replace(**s), icc.icon_cloud_cover_constants(cfg), cfg,
                                       linit=bool(o["linit"]), dtime=o["dtime"], k_start=o["kstart"] - 1,
                                       widths=w)
    elif kind == "cosmo":
        cfg = icc.IconCloudCoverConfig(itype_satpres=m["opts"]["itype_satpres"])
        for k in ("llandmask", "ldcum"):
            a[k] = a[k] != 0
        f0 = icc.CosmoFields(**{k: jnp.asarray(a[k]) for k in icc.CosmoFields._fields})

        def call(s, w):
            return icc.icon_cover_cosmo(f0._replace(**s), icc.icon_cloud_cover_constants(cfg), cfg,
                                        k_start=m["opts"]["kstart"] - 1, widths=w)
    else:
        cfg = icc.IconCloudCoverConfig(zcldlim=m["zcldlim"])
        o = m["opts"]

        def call(s, w):
            return icc.icon_cloud_cover_simple(o["inwp_cldcover"], s["qc"], s["qi"], jnp.asarray(a["cc_tot"]),
                                               jnp.asarray(a["qc_tot"]), jnp.asarray(a["qi_tot"]),
                                               icc.icon_cloud_cover_constants(cfg), cfg,
                                               k_start=o["kstart"] - 1, widths=w)
    hard = call(base, icc.ICON_CLOUD_COVER_HARD_LIMIT)
    norm = {k: 1.0 / max(float(jnp.abs(getattr(hard, k)).max()), 1e-300) for k in outs}

    def f(u):
        s = {k: base[k] * (1.0 + u[i]) for i, k in enumerate(st)}
        out = call(s, widths)
        return jnp.concatenate([(getattr(out, k) * norm[k]).ravel() for k in outs])
    return f, (len(st), ncol, base[st[0]].shape[1]), outs


@pytest.mark.parametrize("field", sorted(DEFAULTS))
def test_gradients_at_the_default(field):
    name, cols = _largest_gap(field)
    assert cols, f"no fixture column has a {field} gap: gradient test would be vacuous"
    f, shp, outs = _relative_fn(name, cols, DEFAULTS)
    f = jax.jit(f)
    u = jnp.zeros(shp)
    bad = fd_bad(f, u, outs, [shp[1] * shp[2]] * len(outs), first_order=field in EDGE_FIELDS)
    assert not bad, (name, cols, bad)
    if field not in EDGE_FIELDS:
        check_grads(f, (u,), order=1, modes=["rev"], eps=1e-7, atol=1e-6, rtol=1e-3)
    ct = jax.random.normal(jax.random.PRNGKey(0), jax.eval_shape(f, u).shape)
    g = np.asarray(jax.jit(lambda v: jax.vjp(f, v)[1](ct)[0])(u))
    fh = jax.jit(_relative_fn(name, cols, dict(DEFAULTS, **{field: 0.0}))[0])
    gh = np.asarray(jax.jit(lambda v: jax.vjp(fh, v)[1](ct)[0])(u))
    assert np.isfinite(g).all()
    assert np.abs(g - gh).max() > 0.0, f"{field}: its smoothing carries no derivative on {name} {cols}"


@pytest.mark.parametrize("name", ["koe_base", "koe_ice_diag2", "cosmo_base"])
def test_eager_vs_jit_parity_at_the_default(name):
    z, m = CASES[name]
    cols = list(range(8))
    f, shp, outs = _relative_fn(name, cols, DEFAULTS)
    u = jnp.zeros(shp)
    with jax.disable_jit():
        eager = np.asarray(f(u))
    np.testing.assert_allclose(eager, np.asarray(jax.jit(f)(u)), rtol=1e-9, atol=1e-18)


@pytest.mark.parametrize("name", ["koe_base", "cosmo_base", "simple_gridscale"])
def test_omitted_widths_are_the_config_defaults(name):
    """The public kernels with ``widths`` omitted run the config's (smooth) defaults."""
    z, m = CASES[name]
    omitted = sg.run_raw(z, m, None)
    explicit = sg.run(z, m, DEFAULTS)
    hard = sg.run(z, m, icc.ICON_CLOUD_COVER_HARD_LIMIT)
    for k in hard:
        np.testing.assert_array_equal(omitted[k], explicit[k], err_msg=k)
    assert any(np.any(omitted[k] != hard[k]) for k in hard)


def test_cc_tot_stays_in_unit_interval_at_the_default():
    """Every KOE fixture at the default widths: 0 <= cc_tot <= 1 in the computed range
    (vote Y1); outside it the caller's value is kept."""
    for name, (z, m) in CASES.items():
        if m["kind"] == "koe":
            o = m["opts"]
            cc = sg.run(z, m, DEFAULTS)["cc_tot"]
            sel = np.zeros(cc.shape, bool)
            sel[o["kidia"] - 1:o["kfdia"], o["kstart"] - 1:] = True
            assert np.all((cc[sel] >= 0.0) & (cc[sel] <= 1.0)), (name, float(cc[sel].min()), float(cc[sel].max()))
            np.testing.assert_array_equal(cc[~sel], z["in_cc_tot"][~sel])


@pytest.mark.parametrize("ab", [(0.0, 0.0), (1.0, 1.0), (0.5, 0.5), (1.0, 0.999), (0.0, 1e-300)])
def test_cc_tot_combination_has_finite_gradients_at_degenerate_points(ab):
    """smooth min(smooth max(cc_turb, cc_conv), 1): finite derivative where the relative
    band has zero width (both 0) and on its edges (review round 2)."""
    from legoesm.atmosphere.physics.microphysics.icon_switches import Switches

    sw = Switches(DEFAULTS)

    def f(a, b):
        c = sw.max(a, b)
        return sw.min(c, jnp.ones_like(c))
    g = jax.grad(f, argnums=(0, 1))(*map(jnp.asarray, ab))
    assert all(np.isfinite(float(x)) for x in g), g
    assert float(f(*map(jnp.asarray, ab))) <= 1.0


def test_ice_diag2_vjp_finite_at_zero_ice_number():
    """itype_icecloud_diag 2 at the default: finite VJP w.r.t. qni, rho and deltaz with
    qni = 0 cells present (the sqrt radicand goes through Switches.safe)."""
    z, m = CASES["koe_ice_diag2"]
    cfg = sg.cp.koe_config(m)
    a = {k[3:]: z[k] for k in z.files if k.startswith("in_")}
    a["lstratocumulus"] = a.pop("lstrato") != 0
    assert (a["qni"] == 0.0).any()
    f0 = icc.KoeFields(**{k: jnp.asarray(a[k]) for k in icc.KoeFields._fields})
    c = icc.icon_cloud_cover_constants(cfg)

    def loss(qni, rho, dz):
        o = icc.icon_cldcov_koe(f0._replace(qni=qni, rho=rho, deltaz=dz), c, cfg, linit=False,
                                dtime=m["opts"]["dtime"])
        return jnp.sum(o.cc_tot) + jnp.sum(o.qi_tot) / jnp.max(jnp.abs(o.qi_tot))
    g = jax.grad(loss, argnums=(0, 1, 2))(f0.qni, f0.rho, f0.deltaz)
    assert all(np.isfinite(np.asarray(x)).all() for x in g)
