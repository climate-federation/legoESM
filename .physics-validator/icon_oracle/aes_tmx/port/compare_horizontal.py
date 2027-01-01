"""JAX port (turbulence/icon_tmx_horizontal.py) vs the banked compiled oracle.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python compare_horizontal.py BANK_DIR [--mutant] [--transpose] [--default-form]

Hard limit and ``icon_exact=True``; every array must be bitwise. ``--mutant`` plants a
sign error in the strain part of the edge-wind flux, ``--transpose`` transposes the
velocity-gradient tensor (invisible in the shear and its trace), ``--default-form`` uses the
port's conserving form (layer thickness, edge-to-vertex distance); all must fail.

``rest/vt_e`` and ``rest/grad`` equal ICON except for the sign of zero: ICON adds ``-0.0``
terms to ``-0.0``, the repo's ``nsum`` starts from ``+0.0`` (reported separately, not as BITWISE).
"""
import argparse
import pathlib

import jax.numpy as jnp
import numpy as np

from legoesm.atmosphere.physics.turbulence import icon_tmx as tmx
from legoesm.atmosphere.physics.turbulence import icon_tmx_horizontal as h
from legoesm.core import operators_icon as op
from legoesm.grids.icon_grid import ICONGrid


def load(bank):
    """``(grid, {case: (inputs, settings, oracle outputs)})``."""
    bank = pathlib.Path(bank)
    z = np.load(bank / "grid.npz")
    # omega is newer than the bank; the mixing does not use it
    grid = ICONGrid(omega=None, **{k: (z[k].item() if z[k].ndim == 0 else jnp.asarray(z[k]))
                                   for k in ICONGrid._fields if k != "omega"})
    cases = {}
    for f in sorted(bank.glob("*.npz")):
        if f.stem == "grid":
            continue
        z = np.load(f)
        part = {p: {k[len(p):]: z[k] for k in z.files if k.startswith(p)} for p in ("in_", "set_", "out_")}
        cases[f.stem] = ({k: jnp.asarray(v) for k, v in part["in_"].items()},
                         {k: float(v) for k, v in part["set_"].items()}, part["out_"])
    return grid, cases


def config(st, exact=True, **over):
    """Hard limit; ``exact=False`` leaves ``icon_exact`` at the config's own default."""
    base = dict(tmx.ICON_TMX_HARD_LIMIT, **({"icon_exact": True} if exact else {}), turb_prandtl=st["turb_prandtl"], km_min=st["km_min"])
    return tmx.IconTmxConfig(**{**base, **over})


def run(cfg, grid, fx, zfactor):
    """ICON's call sequence; keys are the oracle's output names. ICON's inputs have no layer
    thickness: the default form gets the mean of the two half-level distances."""
    dz = 0.5 * (1.0 / fx["inv_dz_ic"][:, :-1] + 1.0 / fx["inv_dz_ic"][:, 1:])
    d = h.horizontal_diagnostics(fx["u"], fx["v"], fx["w"], inv_dz_e=fx["inv_dz_e"], wgtfac_e=fx["wgtfac_e"],
                                 wgtfacq_e=fx["wgtfacq_e"], wgtfacq1_e=fx["wgtfacq1_e"], grid=grid)
    out = {k: d[k] for k in ("vn", "u_vert", "v_vert", "w_vert", "w_ie", "div_c")}
    out.update(grad=d["grad"], shear=d["shear_e"], div_stress=d["div_e"])
    out["mech_prod"] = jnp.pad(tmx._full_to_half_interior(d["shear"], fx["wgtfac_c"]), ((0, 0), (1, 1)))
    km_c = tmx.eddy_viscosity_to_cell(cfg, fx["km_ic"])
    km_iv, km_ie = h.viscosity_at_vertex_and_edge(cfg, fx["km_ic"], grid)
    vn_tend = h.normal_wind_tendency(cfg, d["vn"], d["u_vert"], d["v_vert"], km_c, km_iv, d["div_c"],
                                     op.cell_to_edge(fx["rho"], grid), dz, grid)
    u_tend, v_tend = h.cell_wind_tendency(vn_tend, grid)
    vt_e = op.tangential_wind(d["vn"], grid)
    w_e = h.vertical_wind_tendency(cfg, fx["u"], fx["v"], vt_e, d["u_vert"], d["v_vert"], d["w_vert"], d["w_ie"],
                                   fx["km_ic"], km_iv, fx["inv_dz_ic"], fx["inv_dz_iv"], grid)
    out.update(km_c=km_c, km_iv=km_iv, km_ie=km_ie, vn_tend=vn_tend, u_tend=u_tend, v_tend=v_tend, vt_e=vt_e,
               stress_e=h.normal_component_at_edge(fx["mflux_u"], fx["mflux_v"], grid),
               tracer_tend=h.scalar_tendency(cfg, fx["psi"], km_ie, fx["rho"], dz, grid),
               energy_tend=h.scalar_tendency(cfg, fx["energy"], km_ie, fx["rho"], dz, grid, zfactor),
               w_tend=(1.0 / fx["rho_ic"]) * w_e)          # as in icon_tmx.vdiff_vert_wind
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bank")
    ap.add_argument("--mutant", action="store_true")
    ap.add_argument("--transpose", action="store_true")
    ap.add_argument("--default-form", action="store_true")
    a = ap.parse_args()
    if a.mutant:
        h._Z_2BY3 = -h._Z_2BY3
    if a.transpose:
        tensor = h.velocity_gradient_tensor
        h.velocity_gradient_tensor = lambda *x: jnp.swapaxes(tensor(*x), -1, -2)
    grid, cases = load(a.bank)
    n = bad = zero = 0
    for name, (fx, st, ref) in cases.items():
        out = run(config(st, exact=not a.default_form), grid, fx, st["zfactor"])
        assert set(ref) == set(out), set(ref) ^ set(out)
        for k, v in out.items():
            v, r = np.asarray(v), ref[k]
            n += 1
            if v.shape != r.shape or v.dtype != r.dtype:
                bad += 1
                print(f"{name}/{k}: SHAPE/DTYPE {v.shape} {v.dtype} vs {r.shape} {r.dtype}")
            elif v.tobytes() != r.tobytes() and np.array_equal(v, r):
                zero += 1
                print(f"{name}/{k}: EQUAL, sign of zero differs")
            elif v.tobytes() != r.tobytes():
                bad += 1
                d = np.abs(v - r)
                print(f"{name}/{k}: DIFF max_abs {d.max():.3e} rel {d.max() / max(np.abs(r).max(), 1e-300):.3e} "
                      f"n {int((d > 0).sum())}/{d.size}")
    print(f"RESULT horizontal port-vs-oracle: {n} arrays, {n - bad - zero} BITWISE, {zero} sign of zero, {bad} differ")
    raise SystemExit(1 if bad or not n else 0)


if __name__ == "__main__":
    main()
