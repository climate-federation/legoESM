"""ICON TMX horizontal terms: compiled-oracle match, recorded gaps, gradients, conservation.

* HARD LIMIT (widths 0, ``icon_exact=True``): bitwise with the banked compiled ICON on
  the 80-cell grid, in a subprocess with the flags of aes_tmx/RULES.md.
* GAPS (RULE 5): ``MAX(km_min, km)`` at vertices and edges at its default width against
  the hard limit, per row, and the conserving form (layer thickness, edge-to-vertex
  distance) against ICON's (KNOWN DIFFERENCES), stored in icon_tmx_horizontal_gaps.json by
  ``python test_icon_tmx_horizontal.py --write``. They run in the same flagged
  subprocess: the zero / non-zero pattern depends on the CPU's code generation.
"""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.test_util import check_grads  # noqa: E402

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics.turbulence import icon_tmx as tmx  # noqa: E402
from legoesm.atmosphere.physics.turbulence import icon_tmx_horizontal as h  # noqa: E402
from legoesm.core import operators_icon as op  # noqa: E402
from legoesm.grids.icon_grid import create_icon_grid, default_rbf_scale  # noqa: E402

ORACLE = Path(__file__).resolve().parents[4] / ".physics-validator" / "icon_oracle" / "aes_tmx"
BANK = Path(os.environ.get("ICON_TMX_HORIZONTAL_BANK", ORACLE / "banked" / "horizontal"))
GAPS = Path(__file__).with_name("icon_tmx_horizontal_gaps.json")
_spec = importlib.util.spec_from_file_location("tmx_compare_horizontal", ORACLE / "port" / "compare_horizontal.py")
ch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ch)
FLAGS = "--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"
WIDTH = tmx.IconTmxConfig().limiter_rel_width
FLOORED = ("km_iv", "km_ie", "tracer_tend", "energy_tend", "vn_tend", "w_tend")


@pytest.fixture(scope="module")
def bank():
    return ch.load(BANK)


def _subprocess(*args):
    env = dict(os.environ, XLA_FLAGS=FLAGS, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu",
               ICON_TMX_HORIZONTAL_BANK=str(BANK))
    return subprocess.run([sys.executable, *map(str, args)], env=env, capture_output=True, text=True, timeout=1800)


def test_bitwise_vs_oracle():
    r = _subprocess(ORACLE / "port" / "compare_horizontal.py", BANK)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-2000:]
    assert "RESULT horizontal port-vs-oracle: 84 arrays, 82 BITWISE, 2 sign of zero, 0 differ" in r.stdout
    assert "rest/grad: EQUAL, sign of zero differs" in r.stdout
    assert "rest/vt_e: EQUAL, sign of zero differs" in r.stdout


@pytest.mark.parametrize("flag,array", [("--mutant", "vn_tend"), ("--transpose", "grad"), ("--default-form", "w_tend"),
                                        ("--default-form", "vn_tend"), ("--default-form", "tracer_tend"),
                                        ("--default-form", "energy_tend")])
def test_controls_fail(flag, array):
    r = _subprocess(ORACLE / "port" / "compare_horizontal.py", BANK, flag)
    assert r.returncode == 1, r.stdout[-2000:] + r.stderr[-2000:]
    assert f"smooth/{array}: DIFF" in r.stdout


def measure_gaps():
    """``{case: {arm: {output: per-row max |arm - ICON form| / max |ICON form|}}}``."""
    grid, cases = ch.load(BANK)
    out = {}
    for name, (fx, st, _) in cases.items():
        ref = ch.run(ch.config(st), grid, fx, st["zfactor"])
        arms = {"limiter_rel_width": ({"limiter_rel_width": WIDTH}, FLOORED),
                "conserving": ({"exact": False}, FLOORED[2:])}
        out[name] = {}
        for arm, (over, names) in arms.items():
            new = ch.run(ch.config(st, **over), grid, fx, st["zfactor"])
            out[name][arm] = {k: (np.abs(np.asarray(new[k] - ref[k])).max(axis=1)
                                  / max(float(jnp.abs(ref[k]).max()), 1e-300)).tolist() for k in names}
    return out


def check_gaps():
    got, rec = measure_gaps(), json.loads(GAPS.read_text())
    assert got.keys() == rec.keys()
    for case, arms in got.items():
        assert arms.keys() == rec[case].keys()
        for arm, outs in arms.items():
            assert outs.keys() == rec[case][arm].keys()
            for k, v in outs.items():
                np.testing.assert_allclose(v, rec[case][arm][k], rtol=1e-6, atol=1e-12, err_msg=f"{case}/{arm}/{k}")
                assert np.array_equal(np.array(v) > 0, np.array(rec[case][arm][k]) > 0), f"{case}/{arm}/{k}"


def test_recorded_gaps():
    r = _subprocess(__file__, "--check")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    rec = json.loads(GAPS.read_text())
    for k in ("km_iv", "km_ie"):       # both floors are reached inside their band
        assert max(rec["band"]["limiter_rel_width"][k]) > 0.0
    assert all(max(rec["smooth"]["conserving"][k]) > 0.0 for k in FLOORED[2:])


def _tendencies(cfg, grid, fx, st):
    def f(u, v, w, psi, km_ic):
        out = ch.run(cfg, grid, dict(fx, u=u, v=v, w=w, psi=psi, km_ic=km_ic), st["zfactor"])
        return {k: out[k] for k in ("tracer_tend", "vn_tend", "u_tend", "w_tend", "mech_prod")}
    return f, tuple(fx[k] for k in ("u", "v", "w", "psi", "km_ic"))


def test_gradients_at_the_default(bank):
    grid, cases = bank
    fx, st, _ = cases["band"]
    cfg = ch.config(st, exact=False, limiter_rel_width=WIDTH)
    f, args = _tendencies(cfg, grid, fx, st)
    scale = [1.0 / max(float(jnp.abs(x).max()), 1e-300) for x in jax.tree.leaves(f(*args))]

    def g(*rel):                       # inputs and outputs normalised to O(1)
        out = jax.tree.leaves(f(*(a * (1.0 + r) for a, r in zip(args, rel))))
        return [s * x for s, x in zip(scale, out)]
    zeros = tuple(jnp.zeros_like(a) for a in args)
    check_grads(g, zeros, order=2, modes=("fwd", "rev"), eps=1e-6, atol=1e-5, rtol=1e-3)
    grads = jax.vjp(g, *zeros)[1]([jnp.ones_like(x) for x in g(*zeros)])
    assert all(bool(jnp.isfinite(x).all()) and float(jnp.abs(x).max()) > 0 for x in grads)


def test_floor_gradient_differs_from_the_hard_limit(bank):
    grid, cases = bank
    fx, st, _ = cases["band"]

    def grad(width):
        cfg = ch.config(st, limiter_rel_width=width)
        return jax.grad(lambda km: sum(x.sum() for x in h.viscosity_at_vertex_and_edge(cfg, km, grid)))(fx["km_ic"])
    soft, hard = grad(WIDTH), grad(0.0)
    assert float(jnp.linalg.norm(soft - hard)) > 1e-6 * float(jnp.linalg.norm(hard))


def test_jit_matches_eager(bank):
    grid, cases = bank
    fx, st, _ = cases["smooth"]
    f, args = _tendencies(tmx.IconTmxConfig(), grid, fx, st)
    eager, jitted = f(*args), jax.jit(f)(*args)
    for k, v in eager.items():
        np.testing.assert_allclose(jitted[k], v, rtol=1e-12, atol=1e-12 * float(jnp.abs(v).max()), err_msg=k)


def test_scalar_tendency_conserves_and_is_down_gradient(bank):
    grid, cases = bank
    fx, st, _ = cases["smooth"]
    cfg = tmx.IconTmxConfig()
    km_ie = h.viscosity_at_vertex_and_edge(cfg, fx["km_ic"], grid)[1]
    psi, rho = fx["psi"], fx["rho"]
    dz = 1.0 / fx["inv_dz_ic"][:, 1:]
    assert float((dz.max(axis=0) / dz.min(axis=0)).max()) > 1.05    # terrain: thickness varies along a level

    def mass_change(cfg):
        return grid.cell_area[:, None] * rho * dz * h.scalar_tendency(cfg, psi, km_ie, rho, dz, grid)
    d = mass_change(cfg)
    residual = lambda d: jnp.abs(d.sum(axis=0) / jnp.abs(d).sum(axis=0))      # noqa: E731
    assert float(residual(d).max()) < 1e-13
    assert float(residual(mass_change(cfg._replace(icon_exact=True))).min()) > 1e-6    # ICON's form does not
    assert bool(((d * psi).sum(axis=0) < 0).all())                # variance only decreases
    # exact up to the round-off of a constant's difference, which is 0
    np.testing.assert_array_equal(h.scalar_tendency(cfg, jnp.ones_like(psi), km_ie, rho, dz, grid), 0.0)


def test_uniform_layers_give_icons_form(bank):
    """Thickness weighting drops out on flat layers (vote W4); the ``w`` term keeps its distance fix."""
    grid, cases = bank
    fx, st, _ = cases["smooth"]
    row = fx["inv_dz_ic"][:1]
    fx = dict(fx, inv_dz_ic=jnp.broadcast_to(row, fx["inv_dz_ic"].shape),
              inv_dz_iv=jnp.broadcast_to(row, fx["inv_dz_iv"].shape))
    grid = grid._replace(edge_cell_length=grid.edge_vert_length)
    new, ref = (ch.run(ch.config(st, icon_exact=x), grid, fx, st["zfactor"]) for x in (False, True))
    for k in FLOORED[2:]:
        np.testing.assert_allclose(new[k], ref[k], rtol=0, atol=1e-12 * float(jnp.abs(ref[k]).max()), err_msg=k)


def test_each_stress_carries_its_own_thickness(bank):
    """One cell's or one vertex's viscosity at a time: at every edge the conserving form is ICON's
    times the thickness of THAT cell or vertex over the edge's (a swap of the two sides fails)."""
    grid, cases = bank
    fx, st, _ = cases["smooth"]
    # interpolation weights are positive, so no interpolated thickness can change sign
    assert float(grid.c_lin_e.min()) > 0 and float(grid.c_intp[grid.v2c >= 0].min()) > 0
    d = h.horizontal_diagnostics(fx["u"], fx["v"], fx["w"], inv_dz_e=fx["inv_dz_e"], wgtfac_e=fx["wgtfac_e"],
                                 wgtfacq_e=fx["wgtfacq_e"], wgtfacq1_e=fx["wgtfacq1_e"], grid=grid)
    vt_e = op.tangential_wind(d["vn"], grid)
    dz, rho_e = 1.0 / fx["inv_dz_ic"][:, 1:], op.cell_to_edge(fx["rho"], grid)
    dz_ic, dz_iv = 1.0 / fx["inv_dz_ic"], 1.0 / fx["inv_dz_iv"]
    grid = grid._replace(edge_cell_length=grid.edge_vert_length)      # thickness is the only difference left
    nc, nv, nlev = grid.c2e.shape[0], grid.v2c.shape[0], dz.shape[1]

    def vn_tend(exact, km_c, km_iv):
        return h.normal_wind_tendency(ch.config(st, icon_exact=exact), d["vn"], d["u_vert"], d["v_vert"],
                                      km_c, km_iv, d["div_c"], rho_e, dz, grid)

    def w_tend(exact, km_ic, km_iv):          # each cell's three edges, unaveraged: [3, nc, nlev - 1]
        slot = lambda j: grid._replace(e_bln_c_s=jnp.zeros_like(grid.e_bln_c_s).at[:, j].set(1.0))   # noqa: E731
        return jnp.stack([h.vertical_wind_tendency(
            ch.config(st, icon_exact=exact), fx["u"], fx["v"], vt_e, d["u_vert"], d["v_vert"], d["w_vert"],
            d["w_ie"], km_ic, km_iv, fx["inv_dz_ic"], fx["inv_dz_iv"], slot(j))[:, 1:-1] for j in range(3)])

    def check(f, n, viscosities, dz_n, dz_e):
        new, ref = (jax.vmap(lambda i: f(x, *viscosities(i)))(jnp.arange(n)) for x in (False, True))
        assert bool((jnp.abs(ref).reshape(n, -1).max(axis=1) > 0).all())
        want = ref * dz_n.reshape((n,) + (1,) * (ref.ndim - 2) + (-1,))
        np.testing.assert_allclose(new * dz_e, want, rtol=0, atol=1e-12 * float(jnp.abs(want).max()))
    one = lambda n, k, i: jnp.zeros((n, k)).at[i].set(1.0)            # noqa: E731
    dz_e, dz_ie = op.cell_to_edge(dz, grid), op.cell_to_edge(dz_ic[:, 1:-1], grid)[grid.c2e].swapaxes(0, 1)
    no_cell, no_vertex = jnp.zeros((nc, nlev + 1)), jnp.zeros((nv, nlev + 1))
    check(vn_tend, nc, lambda i: (one(nc, nlev, i), no_vertex), dz, dz_e)
    check(vn_tend, nv, lambda i: (no_cell[:, 1:], one(nv, nlev + 1, i)), h.thickness_at_vertex(dz, grid), dz_e)
    check(w_tend, nc, lambda i: (one(nc, nlev + 1, i), no_vertex), dz_ic[:, 1:-1], dz_ie)
    check(w_tend, nv, lambda i: (no_cell, one(nv, nlev + 1, i)), dz_iv[:, 1:-1], dz_ie)


def test_evaporation_adds_mass_to_the_lowest_layer():
    rng = np.random.default_rng(0)
    mair = jnp.asarray(rng.uniform(100.0, 900.0, (5, 6)))
    qv, qc, trace = (jnp.asarray(rng.uniform(0.0, x, (5, 6))) for x in (0.02, 1e-3, 1e-6))
    inv_dzh, kh = jnp.full((5, 7), 1e-2), jnp.asarray(rng.uniform(0.1, 30.0, (5, 7)))
    evap, dt = jnp.asarray([-1e-4, -5e-5, 0.0, 2e-5, -3e-4]), 600.0       # positive down
    qv1 = tmx.vdiff_tracer(2, dt, mair, inv_dzh, kh, evap, qv)[1]
    qc1 = tmx.vdiff_tracer(2, dt, mair, inv_dzh, kh, 0.0 * evap, qc)[1]
    m, *q = tmx.add_evaporation_mass(dt, mair, evap, qv1, qc1, trace)

    def dry(m, qv, qc):
        return (m * (1.0 - qv - qc)).sum(axis=1)
    np.testing.assert_allclose(m.sum(axis=1) - mair.sum(axis=1), -evap * dt, atol=1e-12)
    np.testing.assert_array_equal(m[:, :-1], mair[:, :-1])
    np.testing.assert_allclose((m * q[0]).sum(axis=1) - (mair * qv).sum(axis=1), -evap * dt, atol=1e-12)
    np.testing.assert_allclose((m * q[2]).sum(axis=1), (mair * trace).sum(axis=1), rtol=1e-14)
    np.testing.assert_allclose(dry(m, q[0], q[1]), dry(mair, qv, qc), rtol=1e-14)
    # ICON's fixed air mass loses exactly the evaporated mass of dry air
    np.testing.assert_allclose(dry(mair, qv1, qc1) - dry(mair, qv, qc), evap * dt, atol=1e-11)
    check_grads(lambda e, q: tmx.add_evaporation_mass(dt, mair, 1e-4 * e, jnp.asarray(1e-2 * q)), (evap * 1e4, qv * 1e2),
                order=2, modes=("fwd", "rev"))


def test_cell_rbf_coefficients_solve_icon_system():
    """ICON's defining equations (mo_intp_rbf_coeffs.f90:960-1145, scale
    mo_interpol_config.f90:177-186),
    written out independently of ``_rbf_coeffs``: ``A c`` parallel to the right-hand side with the
    Gaussian kernel, and ``sum(c * t.n) = 1``."""
    for shrink, scale in ((1.0, 0.5), (4000.0, None)):
        radius = constants.R_earth / shrink    
        g = create_icon_grid(1, radius=radius)
        if scale is None:
            resol = np.sqrt(4 * np.pi * radius**2 / g.n_cells) / 1000.0
            assert 0.125 < resol < 2.5
            scale = 0.5 / (1.0 + 1.8 * np.log(2.5 / resol) ** 3.75)
        e, n, x = (np.asarray(a) for a in (g.edge_xyz, g.primal_normal_xyz, g.cell_xyz))
        lat, lon = np.asarray(g.cell_lat), np.asarray(g.cell_lon)
        for c in range(g.n_cells):
            idx = [k for nb in np.asarray(g.c2e2c)[c] for k in np.asarray(g.c2e)[nb]]
            assert idx == np.asarray(g.c2e2c2e)[c].tolist() and len(set(idx)) == 9
            def kern(a, b):
                return np.exp(-((np.arccos(np.clip(a @ b, -1.0, 1.0)) / scale) ** 2))
            A = np.array([[(n[i] @ n[j]) * kern(e[i], e[j]) for j in idx] for i in idx])
            targets = ((g.rbf_vec_coeff_c1, [-np.sin(lon[c]), np.cos(lon[c]), 0.0]),
                       (g.rbf_vec_coeff_c2, [-np.sin(lat[c]) * np.cos(lon[c]), -np.sin(lat[c]) * np.sin(lon[c]),
                                             np.cos(lat[c])]))
            for coeff, t in targets:
                coeff, tn = np.asarray(coeff)[c], n[idx] @ np.array(t)
                rhs = tn * np.array([kern(x[c], e[i]) for i in idx])
                lhs = A @ coeff
                lam = (lhs @ rhs) / (rhs @ rhs)
                assert np.isfinite(lam) and lam > 0
                np.testing.assert_allclose(lhs, lam * rhs, atol=1e-6 * np.abs(lam * rhs).max(), rtol=0)
                np.testing.assert_allclose(coeff @ tn, 1.0, rtol=1e-12)


@pytest.mark.parametrize("resol", [0.05, 0.125, 0.3, 2.4, 2.5, 80.0])
def test_cell_rbf_scale_is_icons(resol):
    """mo_interpol_config.f90:177-186, resol in km."""
    ref = 0.5 if resol >= 2.5 else 0.5 / (1.0 + 1.8 * np.log(2.5 / resol) ** 3.75)
    if resol <= 0.125:
        ref *= (resol / 0.125) ** 0.9
    np.testing.assert_allclose(default_rbf_scale("cell", 1000.0 * resol), ref, rtol=1e-14)


@pytest.mark.parametrize("lloyd", [0, 50])
def test_rbf_underflow_raises(lloyd):
    """80 cells on a 159 m sphere: ICON's normalisation is 0/0 there."""
    with pytest.raises(ValueError, match="non-finite gaussian RBF weights"):
        create_icon_grid(1, radius=constants.R_earth / 40000.0, lloyd_iterations=lloyd)


def test_cell_rbf_reproduces_solid_body_rotation():
    """The 9-edge reconstruction converges to the cell wind of a smooth flow."""
    err = []
    for level in (2, 3):
        g = create_icon_grid(level)
        axis = np.array([0.3, -0.5, 0.8])
        u, v = op.rbf_cell(jnp.sum(jnp.cross(axis, g.edge_xyz) * g.primal_normal_xyz, axis=1), g)
        lat, lon = g.cell_lat, g.cell_lon
        wind = jnp.cross(axis, g.cell_xyz)
        east = jnp.stack([-jnp.sin(lon), jnp.cos(lon), 0 * lon], 1)
        north = jnp.stack([-jnp.sin(lat) * jnp.cos(lon), -jnp.sin(lat) * jnp.sin(lon), jnp.cos(lat)], 1)
        err.append(float(jnp.hypot(u - (wind * east).sum(1), v - (wind * north).sum(1)).max()))
    assert err[1] < 0.02 and err[1] < 0.4 * err[0], err


if __name__ == "__main__":
    if sys.argv[1] == "--write":
        GAPS.write_text(json.dumps(measure_gaps(), indent=1, allow_nan=False) + "\n")
    else:
        check_gaps()
