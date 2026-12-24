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
KM_FLOOR_COLUMNS = 1        # banked columns entering the km_min band (louis_ice_off, gap 8.8e-7)


def test_defaults_and_hard_limit():
    assert {k: getattr(DEFAULT, k) for k in tmx.TMX_WIDTH_FIELDS} == dict.fromkeys(tmx.TMX_WIDTH_FIELDS, 0.01)
    assert tmx.ICON_TMX_HARD_LIMIT == dict.fromkeys(tmx.TMX_WIDTH_FIELDS, 0.0)
    tmx.validate_config(DEFAULT)


def test_stored_gaps_per_case(icon_gaps):
    got = icon_gaps.measure(PV / "port" / "smooth_gaps.py", PV / "banked", "--write")
    assert got.keys() == GAPS.keys()
    for case, arms in GAPS.items():
        assert got[case].keys() == arms.keys(), case            # codex round 11: no arm / output
        for arm, outs in arms.items():                         # may vanish from the stored table
            assert got[case][arm].keys() == outs.keys(), f"{case}/{arm}"
            for k, ref in outs.items():
                g, r = np.asarray(got[case][arm][k]), np.asarray(ref)
                assert g.shape == r.shape, f"{case}/{arm}/{k}"
                np.testing.assert_allclose(g, r, rtol=1e-6, atol=1e-12, err_msg=f"{case}/{arm}/{k}")
                np.testing.assert_array_equal(g > 0, r > 0, err_msg=f"{case}/{arm}/{k} pattern")


def test_km_floor_gap_isolated_and_entered():
    """V26: the cell floor's own stored gap (oracle km_ic in, Louis cannot contribute) is
    non-zero in at least one banked column; the count is pinned so thinning coverage shows."""
    n = sum(int((np.asarray(GAPS[c]["km_floor"]["km_c"]) > 0).sum()) for c in GAPS)
    assert n == KM_FLOOR_COLUMNS, n


def test_gap_writer_refuses_non_finite(tmp_path):
    """codex round 5: the committed gap table is written strictly (no NaN / inf tokens)."""
    with pytest.raises(ValueError):
        sg.write_gaps(tmp_path / "g.json", {"c": {"all": {"km_ic": [float("nan")]}}})


def test_every_switch_has_a_nonzero_gap_somewhere():
    """Non-vacuity of the gap table: every width field moves some banked output."""
    for field in tmx.TMX_WIDTH_FIELDS:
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
    assert np.linalg.norm(np.asarray(g - g_hard)) > 1e-6 * np.linalg.norm(np.asarray(g_hard))   # vote V22


def test_louis_root_argument_never_negative():
    """GLM round 2: the smooth Louis MAX must not push the root's argument below 0.
    max_rel(a, b) >= max(a, b) (inside the band b + u^2/(2w) - a = (d - w/2)^2/(2w) >= 0),
    so with the quartic b >= 0 the argument stays >= 0; checked at Ri around 1/rPr
    (a = 1 - Ri rPr crosses 0 and the quartic) for Louis factors 1 .. 1e4."""
    cfg = DEFAULT
    rpr = tmx.rturb_prandtl(cfg)
    mp = jnp.full((3, 2001), 1e-4)
    ri = (1.0 / rpr) * (1.0 + jnp.linspace(-0.1, 0.1, 2001))
    n2 = 0.5 * ri * mp
    sw = tmx._switches(cfg)
    for s in (1.0, 1e2, 1e4):
        st = tmx.stability_term_louis(sw, mp, n2, rpr, cfg.louis_constant_b, s, cfg.ri_abs_width)
        hard = tmx.stability_term_louis(tmx._switches(cfg._replace(**tmx.ICON_TMX_HARD_LIMIT)), mp, n2, rpr,
                                        cfg.louis_constant_b, s, 0.0)
        assert np.isfinite(np.asarray(st)).all() and (np.asarray(st) >= np.asarray(hard) * (1.0 - 1e-12)).all()   # V30 form: ulp-level
        if s == 1.0:
            assert (np.asarray(st) > np.asarray(hard)).any()          # the band is entered
    a = jnp.linspace(-1.0, 1.0, 4001)
    for b in (0.0, 1e-17, 1e-3, 0.5):
        m = tmx._switches(cfg).max(a, jnp.full_like(a, b))
        assert (np.asarray(m) >= np.maximum(np.asarray(a), b)).all()


def test_gradient_through_km_min_limiter():
    """``MAX(km_min, avg)`` alone (codex review): averages straddling km_min."""
    cfg = DEFAULT
    # averages within +-2 % of km_min: the relative band is +-0.5 % around the crossing
    km_ic = jnp.asarray(cfg.km_min * (1.0 + np.linspace(-0.02, 0.02, 41))[None, :] * np.array([[1.0], [1.003]]))
    f = lambda k: tmx.eddy_viscosity_to_cell(cfg, k)  # noqa: E731
    hard = lambda k: tmx.eddy_viscosity_to_cell(cfg._replace(limiter_rel_width=0.0), k)  # noqa: E731
    np.testing.assert_array_equal(np.asarray(hard(km_ic)),
                                  np.maximum(cfg.km_min, (np.asarray(km_ic)[:, :-1] + np.asarray(km_ic)[:, 1:]) * 0.5))
    assert np.abs(np.asarray(f(km_ic) - hard(km_ic))).max() > 0.0
    check_grads(f, (km_ic,), order=1, modes=("rev",), eps=1e-9)
    ct = jnp.ones((2, 40))
    g, g_hard = jax.vjp(f, km_ic)[1](ct)[0], jax.vjp(hard, km_ic)[1](ct)[0]
    assert np.linalg.norm(np.asarray(g - g_hard)) > 1e-6 * np.linalg.norm(np.asarray(g_hard))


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
