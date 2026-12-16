"""RULE 5 tests of the smoothed ICON AES TMX port (votes V8-V14).

* HARD LIMIT: every width at 0 is ICON, bitwise with the compiled oracle
  (test_icon_tmx.py::test_icon_tmx_oracle_bitwise).
* GAP: per banked case and per column, each width field at its default (others
  0) and all at default vs the hard limit, stored in icon_tmx_smooth_gaps.json
  (port/smooth_gaps.py --write), asserted at rtol 1e-6 / atol 1e-12 plus the
  non-zero pattern.
* GRADIENT: at the default, on the columns with that field's largest gap,
  reverse-mode ``check_grads`` (relative perturbations of the switch's traced
  inputs) and the VJP differs from the one with that field hard.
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

from legoesm.atmosphere.physics.turbulence import icon_tmx as tmx  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "aes_tmx"
_spec = importlib.util.spec_from_file_location("tmx_smooth_gaps", PV / "port" / "smooth_gaps.py")
sg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sg)

GAPS = json.loads(Path(__file__).with_name("icon_tmx_smooth_gaps.json").read_text())
CASES = {name: (fx, st) for name, fx, st in sg.cases(PV / "banked")}
DEFAULT = tmx.IconTmxConfig()


def test_defaults_and_hard_limit():
    assert {k: getattr(DEFAULT, k) for k in tmx.TMX_WIDTH_FIELDS} == dict.fromkeys(tmx.TMX_WIDTH_FIELDS, 0.01)
    assert tmx.ICON_TMX_HARD_LIMIT == dict.fromkeys(tmx.TMX_WIDTH_FIELDS, 0.0)
    tmx.validate_config(DEFAULT)


def test_stored_gaps_per_case():
    got = sg.gaps(PV / "banked")
    assert got.keys() == GAPS.keys()
    for case, arms in GAPS.items():
        for arm, outs in arms.items():
            for k, ref in outs.items():
                g, r = np.asarray(got[case][arm][k]), np.asarray(ref)
                np.testing.assert_allclose(g, r, rtol=1e-6, atol=1e-12, err_msg=f"{case}/{arm}/{k}")
                np.testing.assert_array_equal(g > 0, r > 0, err_msg=f"{case}/{arm}/{k} pattern")


def test_every_switch_has_a_nonzero_gap_somewhere():
    """Non-vacuity of the gap table (comparison_rel_width is exercised by its gradient test)."""
    for field in ("limiter_rel_width", "positive_part_rel_width", "ri_abs_width"):
        assert any(max(GAPS[c][field]["km_ic"] + GAPS[c][field]["km_c"]) > 0 for c in GAPS), field


def _cols(case, field, out, n=3):
    """Up to ``n`` columns with the largest non-zero gap of ``field`` whose interior shear is non-zero (V10)."""
    fx, _ = CASES[case]
    ok = (fx["mech_prod"][:, 1:-1] > 0).all(axis=1)
    g = np.where(ok, np.asarray(GAPS[case][field][out]), -1.0)
    cols = np.argsort(g)[::-1][:n]
    cols = cols[g[cols] > 0]
    assert cols.size, (case, field)
    return cols


def _km_fn(case, cfg, cols, out):
    fx, _ = CASES[case]
    s = lambda k: jnp.asarray(fx[k][cols])  # noqa: E731
    rho_ic = tmx.full_to_half(s("rho"), s("wgtfac_c"), s("wgtfacq_c"), s("wgtfacq1_c"))
    mls = tmx.mixing_length_sq(s("dz_ic"), s("geopot_agl_ic"), s("area"), cfg.smag_constant, cfg.max_turb_scale)
    lf = tmx.louis_scaling_factor(s("area"))
    mp0, n20 = s("mech_prod"), s("bruvais_in")

    def f(u):
        km, _ = tmx.eddy_viscosity_tmx(cfg, mp0 * (1.0 + u[0]), n20 * (1.0 + u[1]), rho_ic, mls, lf,
                                       s("fract_land"), s("fract_ice"))
        return tmx.eddy_viscosity_to_cell(cfg, km) if out == "km_c" else km
    return f, jnp.zeros((2,) + mp0.shape)


@pytest.mark.parametrize("case,field,out", [
    ("classic", "positive_part_rel_width", "km_ic"),
    ("louis_land_ice_off", "positive_part_rel_width", "km_ic"),
    ("default", "limiter_rel_width", "km_ic"),
    ("default", "limiter_rel_width", "km_c"),
    ("default", "ri_abs_width", "km_ic"),
])
def test_gradient_through_switch(case, field, out):
    _, st = CASES[case]
    base = sg.cp.config(st, "hard")
    cfg = base._replace(**{k: getattr(DEFAULT, k) for k in tmx.TMX_WIDTH_FIELDS})
    cols = _cols(case, field, out)
    f, u0 = _km_fn(case, cfg, cols, out)
    check_grads(f, (u0,), order=1, modes=("rev",), eps=1e-7)
    ct = jax.random.normal(jax.random.PRNGKey(0), f(u0).shape)
    g = jax.vjp(f, u0)[1](ct)[0]
    f_hard, _ = _km_fn(case, cfg._replace(**{field: 0.0}), cols, out)
    g_hard = jax.vjp(f_hard, u0)[1](ct)[0]
    assert np.isfinite(np.asarray(g)).all()
    assert not np.allclose(np.asarray(g), np.asarray(g_hard), rtol=1e-6, atol=0.0)


def test_gradient_through_fract_ice_comparison():
    """``fract_ice > 0.5`` (use_louis_ice off): inside the band the weight blends
    the classic and Louis terms and carries d km / d fract_ice."""
    fx, st = CASES["louis_land_ice_off"]
    col = int(np.flatnonzero((fx["fract_land"] <= 0.5) & (fx["mech_prod"][:, 1:-1] > 0).all(axis=1))[0])
    base = sg.cp.config(st, "hard")
    cfg = base._replace(**{k: getattr(DEFAULT, k) for k in tmx.TMX_WIDTH_FIELDS})
    s = lambda k: jnp.asarray(fx[k][col:col + 1])  # noqa: E731
    rho_ic = tmx.full_to_half(s("rho"), s("wgtfac_c"), s("wgtfacq_c"), s("wgtfacq1_c"))
    mls = tmx.mixing_length_sq(s("dz_ic"), s("geopot_agl_ic"), s("area"), cfg.smag_constant, cfg.max_turb_scale)
    lf = tmx.louis_scaling_factor(s("area"))

    def f(fi, c=cfg):
        return tmx.eddy_viscosity_tmx(c, s("mech_prod"), s("bruvais_in"), rho_ic, mls, lf, s("fract_land"), fi)[0]
    fi0 = jnp.array([0.504])                           # inside 0.5 < fi < 0.5 + 0.01 (|fi| + 0.5)
    check_grads(f, (fi0,), order=1, modes=("rev",), eps=1e-7)
    assert np.abs(np.asarray(jax.jacrev(f)(fi0))).max() > 0.0
    hard = lambda fi: f(fi, cfg._replace(comparison_rel_width=0.0))  # noqa: E731
    assert np.abs(np.asarray(jax.jacrev(hard)(fi0))).max() == 0.0
    np.testing.assert_array_equal(np.asarray(f(jnp.array([0.52]))), np.asarray(hard(jnp.array([0.52]))))
