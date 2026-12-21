"""JAX port (turbulence/icon_tmx.py) vs the banked compiled-oracle outputs.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python compare_port.py FIXTURE_DIR [--libm] [--widths hard|default] [--mutant | --swap-site SITE] [--gap-json OUT]

--libm     swap the port's ``_pow`` hook for glibc ``pow`` (host callback)
--widths   hard = ICON_TMX_HARD_LIMIT (oracle match), default = IconTmxConfig widths (gaps)
--mutant   control: replace the implicit solve's TDMA order by the repo's default
           normalised Thomas order (must NOT be bitwise, else the compare cannot fail)
--swap-site  control: ONE hard MIN/MAX call site (SITES) with its operands swapped; the
           nan_* cases must then differ for every site whose order any input can see
           (votes V27, round 4)
--stage2     compare a P1-P7 oracle fixture directory
--routine    report P1, P2, ..., P7 individually (Stage 2)
--mutate-stage2  plant a fault in the selected routine and run the ordinary hard gate
Prints one line per (case, array): BITWISE or the max abs / rel difference.  Where the
oracle has NaN, BITWISE means NaN at the same positions (payloads are not compared) and
every other element bitwise.
"""
import argparse
import ctypes
import ctypes.util
import inspect
import json
import os
import pathlib
import platform
import subprocess
import sys
import textwrap

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics.turbulence import icon_tmx as tmx

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from fixtures import STAGE2_CO2_OUTPUTS, STAGE2_OUTPUTS  # noqa: E402


def glibc_pow():
    fn = ctypes.CDLL(ctypes.util.find_library("m")).pow
    fn.restype, fn.argtypes = ctypes.c_double, [ctypes.c_double] * 2
    vf = np.frompyfunc(fn, 2, 1)

    def host(a, b):
        a, b = np.broadcast_arrays(np.asarray(a, np.float64), np.asarray(b, np.float64))
        return np.asarray(vf(a, b), dtype=np.float64).reshape(a.shape)

    def hook(x, y):
        x, y = jnp.broadcast_arrays(jnp.asarray(x, jnp.float64), jnp.asarray(y, jnp.float64))
        return jax.pure_callback(host, jax.ShapeDtypeStruct(x.shape, x.dtype), x, y, vmap_method="expand_dims")
    return hook


def config(st, widths):
    b = lambda k: bool(int(st[k]))  # noqa: E731
    cfg = tmx.IconTmxConfig(
        solver_type=int(st["solver_type"]), energy_type=int(st["energy_type"]), use_louis=b("use_louis"),
        use_louis_land=b("use_louis_land"), use_louis_ice=b("use_louis_ice"),
        louis_constant_b=float(st["louis_constant_b"]), use_km_const=b("use_km_const"),
        km_const=float(st["km_const"]), use_scale_turb_energy_flux=b("use_scale_turb_energy_flux"),
        scale_turb_energy_flux=float(st["scale_turb_energy_flux"]), smag_constant=float(st["smag_constant"]),
        max_turb_scale=float(st["max_turb_scale"]), turb_prandtl=float(st["turb_prandtl"]),
        km_min=float(st["km_min"]), dissipation_factor=float(st["dissipation_factor"]))
    return cfg._replace(**tmx.ICON_TMX_HARD_LIMIT) if widths == "hard" else cfg


def run_port(fx, cfg):
    """The same call sequence as run_oracle.run_case, on the oracle's own inputs."""
    J = lambda k: jnp.asarray(fx[k])  # noqa: E731
    out = {}
    mls = tmx.mixing_length_sq(J("dz_ic"), J("geopot_agl_ic"), J("area"), cfg.smag_constant, cfg.max_turb_scale)
    lf = tmx.louis_scaling_factor(J("area")) if cfg.use_louis else jnp.zeros_like(J("area"))
    out.update(mix_len_sq=mls, louis_factor=lf)
    ghf = tmx.geopotential_height_above_ground(J("zf"), J("zh"))
    se = tmx.static_energy(tmx._CPD, J("temp"), ghf)
    ie = tmx.internal_energy_tmx(ghf, J("qr"), J("qs"), J("qg"), J("temp"), J("qv"), J("qc"), J("qi"))
    out.update(ghf=ghf, static_energy=se, temp_from_static=tmx.temp_from_static_energy(tmx._CPD, se, ghf),
               internal_energy=ie,
               temp_from_internal=tmx.temp_from_internal_energy_tmx(ghf, J("qr"), J("qs"), J("qg"), ie, J("qv"),
                                                                    J("qc"), J("qi")),
               uvi=tmx.internal_energy_vi(J("rho"), J("dz"), J("qr"), J("qs"), J("qg"), J("temp"), J("qv"),
                                          J("qc"), J("qi")))
    thv = tmx.virtual_potential_temperature(J("temp_virt"), J("pres"))
    out["theta_v"] = thv
    m = [J(k) for k in ("wgtfac_c", "wgtfacq_c", "wgtfacq1_c")]
    rho_ic = tmx.full_to_half(J("rho"), *m)
    out.update(rho_ic=rho_ic, bruvais=tmx.brunt_vaisala(thv, *m, J("inv_dz_ic")))
    km, kh = tmx.eddy_viscosity_tmx(cfg, J("mech_prod"), J("bruvais_in"), rho_ic, mls, lf, J("fract_land"),
                                    J("fract_ice"))
    out.update(km_ic=km, kh_ic=kh, km_c=tmx.eddy_viscosity_to_cell(cfg, km))
    for et in (1, 2):
        out[f"flux_x_{et}"] = tmx.surface_energy_flux(et, J("shfl"), J("ufts"), J("ufvs"))
    inv_mair = 1.0 / J("mair")
    for half in (0, 1):
        for pre in (0, 1):
            a, b, c = tmx.diffusion_matrix(inv_mair, J("inv_dz_ic"), kh, zprefac=0.7 if pre else None,
                                           lhalflvl=bool(half))
            out.update({f"mat{half}{pre}_a": a, f"mat{half}{pre}_b": b, f"mat{half}{pre}_c": c})
    n, k = int(fx["ncol"]), int(fx["nlev"])
    rhs = jnp.asarray(np.linspace(-1e-3, 1e-3, n * k).reshape(n, k))
    tend0 = jnp.full((n, k), 0.25)
    a, b, c = out["mat00_a"], out["mat00_b"], out["mat00_c"]
    out["diffuse_0"] = tmx.diffuse_vertical_explicit(a, b, c, rhs, J("temp"), tend0)
    out["diffuse_1"] = tmx.diffuse_vertical_implicit(a, c, b, rhs, 1.0 / float(fx["dtime"]), J("temp"), tend0)
    dt = float(fx["dtime"])
    for name, flx, co2 in (("qv", "evapotrans", False), ("qc", None, False), ("co2", "evapotrans", True)):
        sf = J(flx) if flx else jnp.zeros(n)
        t, s = tmx.vdiff_tracer(cfg.solver_type, dt, J("mair"), J("inv_dz_ic"), kh, sf,
                                J("qv" if name == "co2" else name), co2_sign=co2)
        out.update({f"vdiff_{name}_tend": t, f"vdiff_{name}_new": s})
    t, s = tmx.vdiff_temperature(cfg, dt, J("mair"), J("inv_dz_ic"), kh, ghf, J("shfl"), J("ufts"), J("ufvs"),
                                 J("qr"), J("qs"), J("qg"), J("qv"), J("qc"), J("qi"), J("qv_new"), J("qc_new"),
                                 J("qi_new"), J("temp"))
    out.update(vdiff_ta_tend=t, vdiff_ta_new=s)
    h, d, te, ne = tmx.update_energy_tendencies(dt, cfg.dissipation_factor, J("mair"), J("cvair"),
                                                J("q_snocpymlt"), J("u"), J("u_new"), J("v"), J("v_new"),
                                                J("temp"), t)
    out.update(heating=h, dissip_ke=d, energy_tend_ta=te, energy_new_ta=ne)
    return out


def run_port_stage2(fx, cfg):
    """Exercise the vertical chain with the horizontal and surface inputs in the fixture."""
    args = {name: jnp.asarray(value) for name, value in fx.items()}
    dt = float(fx["dtime"])

    def get(*names):
        return tuple(args[name] for name in names)

    def named(routine, outputs):
        return dict(zip(STAGE2_OUTPUTS[routine], outputs, strict=True))

    out = named("P3", tmx.compute_shear(args["gradient"]))
    diags = tmx.compute_column_diagnostics(cfg, *get(
        "zf", "zh", "temp", "temp_virt", "pres", "rho", "wgtfac_c", "wgtfacq_c", "wgtfacq1_c",
        "inv_dz_ic", "shear_c", "div_c", "mix_len_sq", "louis_factor", "fract_land", "fract_ice"))
    out.update({name: diags[name] for name in STAGE2_OUTPUTS["P6"]})
    out.update(named("P4", tmx.update_viscosity_diagnostics(
        cfg, diags["km_ic"], diags["kh_ic"], *get("km_sfc", "kh_sfc"))))
    horizontal_w = args["horizontal_w"] if fx["with_horizontal_w"] else None
    w_result = tmx.vdiff_vert_wind(
        dt, diags["rho_ic"], *get("inv_dz_ic", "inv_dzf"), diags["km_c"], *get("div_c", "w"),
        horizontal_w)
    out.update(named("P1", w_result))
    tend_vn = tmx.vdiff_hor_wind(cfg.solver_type, dt, *get(
        "rho_e", "inv_dzf", "inv_dz_ic", "km_ie", "w_difference", "inv_dual_edge_length",
        "flux_dn_e", "tot_tend", "u"))
    out.update(named("P2", (tend_vn,)))

    def reconstruct_uv(tend):
        return tend, args["v_reconstruction"]

    step = tmx.tmx_column_step(
        cfg, dt, **{name: args[name] for name in (
            "mair", "cvair", "inv_dzf", "evapotrans", "shfl", "ufts", "ufvs", "q_snocpymlt",
            "qr", "qs", "qg", "qv", "qc", "qi", "temp", "div_c", "w", "rho_e", "km_ie",
            "w_difference", "inv_dual_edge_length", "flux_dn_e", "tot_tend", "u", "v")},
        inv_dzh=args["inv_dz_ic"], inv_dzf_e=args["inv_dzf"], inv_dzh_e=args["inv_dz_ic"],
        kh_ic=diags["kh_ic"], km_c=diags["km_c"], ghf=diags["ghf"], rho_ic=diags["rho_ic"],
        vn=args["u"], reconstruct_uv=reconstruct_uv, horizontal_tend=horizontal_w,
        co2=get("co2", "co2flx") if fx["with_co2"] else None)
    for name, value in step.items():
        if name in ("heating", "dissip_ke"):
            out[f"step_{name}"] = value
        elif name == "vn":
            out["step_vn_tend"] = value
        else:
            out[f"step_{name}_tend"], out[f"step_{name}_new"] = value
    out.update(named("P5", tmx.update_column_energy_diagnostics(
        dt, *get("rho", "dz"), diags["ghf"], *get("qr", "qs", "qg", "temp", "qv", "qc", "qi"),
        step["temp"][1], step["qv"][1], step["qc"][1], step["qi"][1], step["dissip_ke"])))
    return out


# Each control changes one site's physics or call wiring. --mutate-stage2 uses the
# ordinary hard gate, so observing a mismatch still returns a failing status.
STAGE2_MUTANTS = {
    "P1": ("vdiff_vert_wind", "b = b.at[:, 0].add(", "b = b.at[:, 0].subtract("),
    "P2": ("vdiff_hor_wind", " - flux_dn_e[:, None]", " + flux_dn_e[:, None]"),
    "P3": ("compute_shear", "+ _SHEAR_OFF_DIAGONAL", "- _SHEAR_OFF_DIAGONAL"),
    "P4": ("update_viscosity_diagnostics", "km_ic[:, 1:-1]", "km_ic[:, :-2]"),
    "P5": ("update_column_energy_diagnostics",
           "ctgz[:, k] * rho[:, k] * dz[:, k]", "ctgz[:, k] * rho[:, k]"),
    "P6": ("compute_column_diagnostics", "brunt_vaisala(theta_v,", "brunt_vaisala(temp,"),
    "P7": ("tmx_column_step", "qv_result[1], qc_result[1], qi_result[1], temp",
           "qv, qc_result[1], qi_result[1], temp"),
}


def replace_site(fn, old, new):
    src = textwrap.dedent(inspect.getsource(getattr(tmx, fn)))
    assert src.count(old) == 1, (fn, old)
    exec(compile(src.replace(old, new), f"<control {fn}>", "exec"), vars(tmx))


# hard MIN/MAX call sites: (port function, exact call text, the same call with operands swapped)
SITES = {
    "classic_max0": ("stability_term_classic", "fmax(x, 0.0)", "fmax(0.0, x)"),
    "louis_eps": ("stability_term_louis", "fmax(mech_prod, _EPS_LOUIS)", "fmax(_EPS_LOUIS, mech_prod)"),
    "louis_min1": ("stability_term_louis", "fmin(1.0, ", "_swap_fmin(1.0, "),
    "louis_max": ("stability_term_louis", "_max(sw, 1.0", "_swap_max(sw, 1.0"),
    "mixlen_min": ("mixing_length_sq", "fmin(max_turb_scale, ", "_swap_fmin(max_turb_scale, "),
    "km_floor": ("eddy_viscosity_to_cell", "_max(_switches(cfg), ", "_swap_max(_switches(cfg), "),
}


def swap_site(name):
    """Redefine the one port function holding site ``name`` with that call's operands swapped."""
    fn, old, new = SITES[name]
    ns = vars(tmx)
    ns["_swap_fmin"] = lambda x, y: tmx.fmin(y, x)
    ns["_swap_max"] = lambda sw, x, y: tmx._max(sw, y, x)
    replace_site(fn, old, new)


def column_gap(o, p, require_finite):
    """``None`` if ``p`` is bitwise ``o`` (NaN compared by position), else per-column max
    ``|o - p|``.  ``require_finite`` (every case except the designed ``nan_*`` ones, both
    modes): any non-finite value on either side is an inf gap, never a bitwise match
    (codex rounds 11-12, V36)."""
    if require_finite and not (np.isfinite(o).all() and np.isfinite(p).all()):
        return [float("inf")] * o.shape[0]
    nan = np.isnan(o)
    if np.array_equal(nan, np.isnan(p)) and np.array_equal(o[~nan].view(np.uint64), p[~nan].view(np.uint64)):
        return None
    d = np.abs(o - p)
    return [float(x) for x in (d.reshape(d.shape[0], -1).max(axis=1) if d.ndim > 1 else d)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixdir")
    ap.add_argument("--libm", action="store_true")
    ap.add_argument("--widths", default="hard", choices=("hard", "default"))
    ap.add_argument("--mutant", action="store_true")
    ap.add_argument("--swap-site", choices=sorted(SITES))
    ap.add_argument("--gap-json")
    ap.add_argument("--stage2", action="store_true", help="compare the P1-P7 fixture suite")
    ap.add_argument("--routine", choices=STAGE2_OUTPUTS, help="report one stage 2 routine")
    ap.add_argument("--mutate-stage2", choices=STAGE2_MUTANTS, help="plant one stage 2 fault")
    a = ap.parse_args()
    assert jax.config.jax_enable_x64, "run with JAX_ENABLE_X64=1"
    stage2 = a.stage2 or a.routine or a.mutate_stage2
    if a.mutate_stage2:
        if a.widths != "hard" or a.mutant or a.swap_site:
            ap.error("--mutate-stage2 requires the hard comparison without stage 1 controls")
        if a.routine and a.routine != a.mutate_stage2:
            ap.error("--routine and --mutate-stage2 must select the same routine")
        a.routine = a.mutate_stage2
        replace_site(*STAGE2_MUTANTS[a.mutate_stage2])
    if a.libm:
        tmx._pow = glibc_pow()
    if a.mutant:
        orig = tmx.thomas_solve
        tmx.thomas_solve = lambda *x, operation_order=None: orig(*x)  # noqa: E731
    if a.swap_site:
        swap_site(a.swap_site)
        a.mutant = True
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                         cwd=pathlib.Path(__file__).parent).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} "
          f"libm={a.libm} widths={a.widths} mutant={a.mutant or a.mutate_stage2} "
          f"node {platform.node()}")
    n_bad, n_tot, gaps, n_schema = 0, 0, {}, 0
    skip = ("probe_",) if a.widths == "hard" else ("probe_", "nan_")     # nan_* cases: hard limit only
    for f in sorted(p for p in pathlib.Path(a.fixdir).glob("*.npz") if not p.name.startswith(skip)):
        z = np.load(f)
        fx = {k[3:]: z[k] for k in z.files if k.startswith("in_")}
        st = {k[4:]: z[k] for k in z.files if k.startswith("set_")}
        runner = run_port_stage2 if stage2 else run_port
        port = runner(fx, config(st, a.widths))
        gaps[f.stem] = {}
        banked = {k[4:] for k in z.files if k.startswith("out_")}
        if banked != set(port):
            print(f"{f.stem}: KEYS banked-only {sorted(banked - set(port))} port-only {sorted(set(port) - banked)}")
            n_schema += 1
        selected = banked & set(port)
        if a.routine:
            names = STAGE2_OUTPUTS[a.routine]
            if a.routine == "P7" and fx["with_co2"]:
                names += STAGE2_CO2_OUTPUTS
            selected &= set(names)
        for k in sorted(selected):
            o, p = z[f"out_{k}"], np.asarray(port[k])
            n_tot += 1
            if o.shape != p.shape or o.dtype != p.dtype:
                print(f"{f.stem}/{k}: SHAPE/DTYPE {o.shape} {o.dtype} vs {p.shape} {p.dtype}")
                n_schema += 1
                continue
            col = column_gap(o, p, not f.stem.startswith("nan_"))
            if col is None:
                print(f"{f.stem}/{k}: BITWISE")
                gaps[f.stem][k] = [0.0] * o.shape[0]
                continue
            n_bad += 1
            d = np.abs(o - p)
            rel = d / np.maximum(np.abs(o), 1e-300)
            gaps[f.stem][k] = col
            print(f"{f.stem}/{k}: DIFF max_abs {d.max():.3e} max_rel {rel.max():.3e} "
                  f"n_diff {int((d > 0).sum())}/{d.size}")
    if n_schema:       # schema mismatch fails every mode, before any gap report is written
        print(f"RESULT SCHEMA MISMATCH: {n_schema}")
        raise SystemExit(1)
    if any(not np.isfinite(v).all() for case, c in gaps.items() if not case.startswith("nan_")
           for v in c.values()):
        print("RESULT NON-FINITE GAP")       # finite fixtures: fails every mode, --mutant / --swap-site too
        raise SystemExit(1)
    if a.gap_json:
        pathlib.Path(a.gap_json).write_text(json.dumps(gaps, indent=1, allow_nan=False))
    print(f"RESULT port-vs-oracle ({a.widths}, libm={a.libm}, mutant={a.mutant}): {n_tot} arrays, "
          f"{n_tot - n_bad} BITWISE, {n_bad} differ")
    if n_tot == 0 or (a.widths == "hard" and not a.mutant and n_bad):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
