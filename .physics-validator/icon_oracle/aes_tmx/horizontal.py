"""Fixtures and compiled-oracle run for the horizontal TMX terms (oracle_horizontal.f90).

    python horizontal.py <liboracle.so> <outdir>      # needs legoesm on PYTHONPATH, JAX_ENABLE_X64=1

The grid is the repo's 80-cell :class:`ICONGrid`, banked as ``grid.npz`` so both sides
read the same geometry and coefficients (votes Q2, H3).  Pentagon vertices have 5
neighbours: the repo pads their 6th slot with -1, ICON repeats a valid index with a
zero coefficient, so the bridge below substitutes one.
"""
import ctypes
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import fixtures  # noqa: E402

NLEV = 7
DEFAULT = dict(turb_prandtl=0.33333333333, km_min=0.001, zfactor=1.0)
CASES = {
    "smooth": dict(seed=1),
    "scaled_floor": dict(seed=2, turb_prandtl=0.7, km_min=1.0, zfactor=0.7),   # floor binds in part
    "rest": dict(seed=3),
    "band": dict(seed=4, km_min=1.0),                                          # km inside the C1 band
}
DIAG = ("vn", "u_vert", "v_vert", "w_vert", "w_ie", "grad", "shear", "div_stress", "div_c", "mech_prod")


def make(g, name, seed, km_min=DEFAULT["km_min"], **_):
    """Smooth random fields plus noise on the grid ``g`` (dict of ICONGrid arrays)."""
    rng = np.random.default_rng(seed)
    nc, xyz = g["c2e"].shape[0], g["cell_xyz"]

    def field(amp, n):
        x = sum(np.sin(xyz @ rng.normal(0.0, 2.0, 3) + rng.uniform(0, 6))[:, None] * rng.normal(0.0, 1.0, n)
                for _ in range(4))
        return amp * (x + 0.05 * rng.normal(size=(nc, n)))
    col = fixtures.column_grid(rng, nc, NLEV)               # terrain, so thickness varies along levels

    def to_edge(a):
        c = g["c_lin_e"]
        return c[:, :1] * a[g["e2c"][:, 0]] + c[:, 1:] * a[g["e2c"][:, 1]]
    dz_ic = np.asarray(col["dz_ic"])
    aw = g["c_intp"] / g["c_intp"].sum(axis=1, keepdims=True)
    fx = dict(u=field(15.0, NLEV), v=field(8.0, NLEV), w=field(0.5, NLEV + 1),
              psi=0.01 + field(1e-3, NLEV), energy=2.5e5 + field(5e3, NLEV),
              rho=1.1 * np.exp(-col["zf"] / 8000.0), rho_ic=1.1 * np.exp(-col["zh"] / 8000.0),
              km_ic=10.0 ** rng.uniform(-4.0, 1.5, (nc, NLEV + 1)),
              mflux_u=field(0.1, 1)[:, 0], mflux_v=field(0.1, 1)[:, 0],
              inv_dz_ic=1.0 / dz_ic, wgtfac_c=col["wgtfac_c"], inv_dz_e=1.0 / to_edge(col["dz"]),
              wgtfac_e=to_edge(col["wgtfac_c"]), wgtfacq_e=to_edge(col["wgtfacq_c"]),
              wgtfacq1_e=to_edge(col["wgtfacq1_c"]),
              inv_dz_iv=1.0 / np.einsum("vk,vkl->vl", aw, dz_ic[np.maximum(g["v2c"], 0)]))
    if name == "rest":
        for k in ("u", "v", "w", "mflux_u", "mflux_v"):
            fx[k] = np.zeros_like(fx[k])
    if name == "band":
        fx["km_ic"] = km_min * (1.0 + rng.uniform(-0.03, 0.03, (nc, NLEV + 1)))
    return fx


def ptr(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def F(a):
    return np.asfortranarray(a, dtype=np.float64)


def setup(lib, g, fx):
    def idx(name, transpose=False):
        a = np.array(g[name])
        valid = a >= 0
        a = np.where(valid, a, a[np.arange(len(a)), valid.sum(axis=1) - 1][:, None]) + 1
        return np.asfortranarray(a.T if transpose else a, dtype=np.int32)

    def pair(stem):
        return F(np.stack([g[f"{stem}_x"], g[f"{stem}_y"]], axis=-1))

    def rbf(k):
        return F(np.stack([g[f"rbf_vec_coeff_{k}1"].T, g[f"rbf_vec_coeff_{k}2"].T], axis=1))
    args = [idx("c2e"), idx("e2c"), idx("e2c2v"), idx("v2c"), idx("c2e2c2e", True), idx("e2c2e", True),
            idx("v2e", True), pair("primal_normal_vert"), pair("dual_normal_vert"), pair("primal_normal_cell")]
    args += [F(g[k]) for k in ("tangent_orientation", "inv_primal_edge_length", "inv_dual_edge_length",
                               "inv_vert_vert_length", "edge_cell_length", "c_lin_e", "e_bln_c_s", "geofac_div",
                               "c_intp")]
    args += [rbf("c"), F(g["rbf_vec_coeff_e"].T), rbf("v")]
    args += [F(fx[k]) for k in ("wgtfac_c", "wgtfac_e", "wgtfacq_e", "wgtfacq1_e", "inv_dz_e", "inv_dz_iv")]
    sizes = [ctypes.c_int(n) for n in (len(g["c2e"]), len(g["e2c"]), len(g["v2c"]), NLEV)]
    lib.oracle_h_setup(*sizes, *map(ptr, args))


def run(lib, g, fx, st):
    setup(lib, g, fx)
    nc, ne, nv, k = len(g["c2e"]), len(g["e2c"]), len(g["v2c"]), NLEV
    shapes = dict(vn=(ne, k), u_vert=(nv, k), v_vert=(nv, k), w_vert=(nv, k + 1), w_ie=(ne, k + 1),
                  grad=(ne, k, 3, 3), shear=(ne, k), div_stress=(ne, k), div_c=(nc, k), mech_prod=(nc, k + 1),
                  km_c=(nc, k), km_iv=(nv, k + 1), km_ie=(ne, k + 1), tracer_tend=(nc, k), energy_tend=(nc, k),
                  vn_tend=(ne, k), stress_e=(ne,), u_tend=(nc, k), v_tend=(nc, k), vt_e=(ne, k), w_tend=(nc, k + 1))
    out = {n: np.zeros(s, order="F") for n, s in shapes.items()}
    D = ctypes.c_double
    i = {n: F(a) for n, a in fx.items()}
    inv_rho_ic = F(1.0 / fx["rho_ic"])

    def p(*names):
        return [ptr(out[n] if n in out else i[n]) for n in names]
    rpr = D(1.0 / st["turb_prandtl"])
    lib.oracle_h_diagnostics(*p("u", "v", "w", *DIAG))
    lib.oracle_h_viscosity(*p("km_ic"), D(st["km_min"]), *p("km_c", "km_iv", "km_ie"))
    lib.oracle_h_tracer(rpr, *p("km_ie", "rho", "psi", "tracer_tend"))
    lib.oracle_h_energy(rpr, D(st["zfactor"]), *p("km_ie", "rho", "energy", "energy_tend"))
    lib.oracle_h_hor_wind(*p("rho", "vn", "u_vert", "v_vert", "km_c", "km_iv", "div_c", "mflux_u", "mflux_v",
                             "vn_tend", "stress_e", "u_tend", "v_tend"))
    lib.oracle_h_vert_wind(*p("u", "v", "vn", "u_vert", "v_vert", "w_vert", "w_ie", "km_ic", "km_iv", "inv_dz_ic"),
                           ptr(inv_rho_ic), *p("vt_e", "w_tend"))
    return out


def main(lib_path, outdir):
    from legoesm.grids.icon_grid import create_icon_grid
    lib, outdir = ctypes.CDLL(str(lib_path)), pathlib.Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    g = {k: np.asarray(v) for k, v in create_icon_grid(1)._asdict().items()}
    np.savez_compressed(outdir / "grid.npz", **g)
    for name, over in CASES.items():
        st = {k: over.get(k, v) for k, v in DEFAULT.items()}
        fx = make(g, name, **over)
        out = run(lib, g, fx, st)
        if not all(np.isfinite(v).all() for v in out.values()):
            raise SystemExit(f"case {name}: non-finite oracle output")
        np.savez_compressed(outdir / f"{name}.npz", **{f"in_{k}": np.ascontiguousarray(v) for k, v in fx.items()},
                            **{f"set_{k}": v for k, v in st.items()},
                            **{f"out_{k}": np.ascontiguousarray(v) for k, v in out.items()})
        print(f"case {name}: {len(out)} outputs")
    print(f"RESULT horizontal fixtures {len(CASES)} cases, {len(g['c2e'])} cells written to {outdir}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
