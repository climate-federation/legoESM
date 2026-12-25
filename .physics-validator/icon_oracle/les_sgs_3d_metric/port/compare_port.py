"""JAX port (physics/turbulence/icon_les_metric.py, hard form) against the banked compiled oracle.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python compare_port.py [--bank DIR] [--case NAME] [--mutant NAME|all] [--as-shipped]

One call of ``les_metric_step`` per banked case at ``ICON_LES_METRIC_HARD_LIMIT``, from the banked inputs; every array the oracle banked after each of
ICON's routines is compared, in ICON's call order, so the first line of a failure is the first diverging quantity.
Bitwise = same shape, dtype and bytes.  Arrays that differ only in the sign of a zero are counted apart (vote B11).
``ICON untouched`` items check what the port does not return: ICON left ``mech_prod``/``bruvais`` at the two outer half
levels, the level below the TKE array and (sampling off) the flux profiles as they were.
The flags switch off fused multiply-add and algebraic rewrites (the oracle is gfortran -O0 -ffp-contract=off).  Two
hooks: the one ``pow`` of the scheme runs through the C library's, which gfortran calls, and the horizontal mean of the
flux profiles adds the cells one after the other, as ICON does.  Exit 0 = no array differs, 4 = one does.
``--mutant`` changes ONE operation of the port first and runs the one case named in MUTANTS; it must exit 4
(``all``: one after the other, exit 4 only if every one is found).
``--as-shipped`` leaves the hooks out and prints the largest difference; run it without XLA_FLAGS.
"""
import argparse
import importlib.util
import inspect
import math
import os
import platform
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics.turbulence import icon_les_metric as les
from legoesm.grids.icon_grid import ICONGrid

HERE = Path(__file__).resolve().parent
BANK = HERE.parent / "banked" / "fixtures"
_spec = importlib.util.spec_from_file_location("les_sgs_3d_metric_fixtures", HERE.parent / "fixtures.py")
fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fx)      # numpy only: case table and ICON's option numbers
MISMATCH_EXIT = 4
TKE_INPUTS = dict(tke="tke_now", ddt_tke_adv="ddt_tke_adv", km_ic="km_ic", kh_ic="kh_ic")
NOT_BANKED = {"vn_ie", "vt_ie"}   # Deardorff without edge_winds: local to prognostic_tke, compared through what they enter

# name: (case it is run on, function of the port, its text, the changed text)
MUTANTS = {
    "strain_slope_sign": ("smag_implicit", "strain_rate", "- g[..., 0, 2] * dt", "+ g[..., 0, 2] * dt"),
    "strain_half_weights": ("smag_implicit", "strain_at_half_levels", "wgt * d[:, :-1] + (1.0 - wgt) * d[:, 1:]",
                            "wgt * d[:, 1:] + (1.0 - wgt) * d[:, :-1]"),
    "smag_factor_order": ("smag_implicit", "smagorinsky_viscosity",
                          "rho_ic[:, 1:-1] * rturb_prandtl(cfg) * m.mixing_length_sq[:, 1:-1]",
                          "rho_ic[:, 1:-1] * (rturb_prandtl(cfg) * m.mixing_length_sq[:, 1:-1])"),
    "vn_slope_divergence": ("smag_implicit", "_vn_horizontal", "_Z_1BY3 * (d11 + d12 + d13)", "_Z_1BY3 * (d11 + d12)"),
    "vn_explicit_level": ("smag_explicit", "_vn_vertical_explicit", "0.5 * dwi[:, 1:] * dzh[:, 1:-2]",
                          "0.5 * dwi[:, 1:] * dzh[:, 2:-1]"),
    "vn_implicit_four_thirds": ("smag_implicit", "_vn_vertical_implicit", "_Z_4BY3 * m.ddxn_z_half_e", "m.ddxn_z_half_e"),
    "w_vertex_level": ("smag_implicit", "_w_horizontal", "m.inv_ddqz_z_half_v[v2][:, :-2]", "m.inv_ddqz_z_half_v[v2][:, 1:-1]"),
    "w_explicit_factor": ("smag_explicit", "diffuse_vert_velocity", "tend = tend + 2.0 * (up", "tend = tend + (up"),
    "scalar_surface_sign": ("smag_implicit", "diffuse_scalar", ".add(sflux * ex_ic", ".add(-sflux * ex_ic"),
    "scalar_surface_exner": ("smag_high_ground", "diffuse_scalar", ".add(sflux * ex_ic[:, -1]", ".add(sflux / ex_ic[:, -1]"),
    "scalar_top_slope": ("tke_explicit", "diffuse_scalar", "(_drop(ft) * m.ddxt_z_full_c).at[:, 0].set(0.0)",
                         "(_drop(ft) * m.ddxt_z_full_c)"),
    "scalar_two_sums": ("smag_implicit", "diffuse_scalar", "_divergence_plus_mean(flux_e, metric, grid)",
                        "(op.divergence(flux_e, grid) + op.edge_to_cell(metric, grid))"),
    "profile_wind_top": ("smag_implicit", "les_metric_step", "jnp.zeros_like(x[:1])", "old[k][:1]"),
    "tke_solver_order": ("tke_implicit", "diffuse_tke", "thomas_solve(a, b, c, e * (1.0 / dt))",
                         'thomas_solve(a, b, c, e * (1.0 / dt), operation_order="icon_tdma")'),
    "tke_below_ignored": ("tke_explicit", "diffuse_tke", "tke_below[:, None]", "tke_full[:, -1:]"),
    "tke_reset": ("tke_edges", "_reset_negative", "jnp.where(new < 0.0, low, new)", "jnp.where(new < 0.0, 0.0, new)"),
    "tke_surface_cap": ("tke_implicit", "prognostic_tke", "l_grid.at[:, -1].set(fmin_gf10(l_grid[:, -1], cap))", "l_grid"),
    "tke_edge_winds": ("tke_explicit_winds", "les_metric_step", 'cfg.deardorff_edge_winds == "zero"', "True"),
    "tke_old_viscosity": ("tke_implicit", "les_metric_step", "rho_ic, st.km_ic, m, grid)", "rho_ic, st.kh_ic, m, grid)"),
}


def apply_mutant(name):
    _, fn, old, new = MUTANTS[name]
    src = inspect.getsource(getattr(les, fn))
    if src.count(old) != 1:
        raise SystemExit(f"mutant {name}: {old!r} occurs {src.count(old)} times in {fn}")
    original = getattr(les, fn)
    exec(compile(src.replace(old, new), f"<mutant {name}>", "exec"), les.__dict__)
    return lambda: setattr(les, fn, original)


def c_library_pow(x, y):
    """Concrete arrays only (the step runs eagerly here); numpy's own pow is not used (it depends on the processor)."""
    return jnp.asarray(np.frompyfunc(math.pow, 2, 1)(np.asarray(x), y).astype(np.float64))


def cell_by_cell_sum(x):
    return jnp.asarray(np.add.accumulate(np.asarray(x), axis=0)[-1])


def load(bank, case, widths=les.ICON_LES_METRIC_HARD_LIMIT):
    """``(cfg, dt, state, metrics, grid, profiles or None, inputs, oracle outputs)`` of one banked case.

    ``widths``: the fields of ``ICON_LES_METRIC_HARD_LIMIT``; the default is ICON's form."""
    g, z = np.load(bank / "grid.npz"), np.load(bank / f"{case}.npz")
    grid = ICONGrid(**{k: jnp.asarray(g[k]) if k in g.files else None for k in ICONGrid._fields})
    st = {k[4:]: z[k].item() for k in z.files if k.startswith("set_")}
    i = {k[3:]: z[k] for k in z.files if k.startswith("in_")}
    ref = {k[4:]: z[k] for k in z.files if k.startswith("out_")}
    mz = np.load(bank / f"metrics_{fx.CASES[case][0]}.npz")
    metric = {k.split("_", 1)[1]: mz[k] for k in mz.files}
    metric.update({k: v for k, v in i.items() if k in metric})          # smag_band has its own mixing length
    smag = st["inwp_turb"] == fx.SMAG
    if st.get("edge_winds"):                          # the bank's cases of the option "interpolated"
        widths = {**widths, "deardorff_edge_winds": "interpolated"}
    cfg = les.IconLesMetricConfig(
        closure="smagorinsky" if smag else "deardorff", vertical_scheme="explicit" if st["vert_scheme_type"] == fx.EXPLICIT else "implicit",
        dry=bool(st["dry"]), turb_prandtl=st["turb_prandtl"], km_min=st["km_min"], **widths)
    fields = {k: jnp.asarray(i[k][:, 0] if k.endswith("fl_s") else i[k]) for k in les.LesState._fields if k in i and k not in TKE_INPUTS}
    if not smag:
        fields.update({k: jnp.asarray(i[v]) for k, v in TKE_INPUTS.items()},
                      tke_full=jnp.asarray(i["tke_tracer"][:, :-1]), tke_below=jnp.asarray(i["tke_tracer"][:, -1]))
    m = les.LesMetrics(**{k: jnp.asarray(metric[k]) for k in les.LesMetrics._fields})
    return cfg, st["dt"], les.LesState(**fields), m, grid, jnp.asarray(i["profiles"]) if st["sampling"] else None, i, ref


def compared(out, i, ref):
    """``[(name, port or ICON's input, oracle)]`` in ICON's call order."""
    items, used = [], set()
    for k, r in ref.items():
        if k in ("mech_prod", "bruvais"):
            items += [(k, out[k], r[:, 1:-1]), (f"ICON untouched {k}", i[k][:, [0, -1]], r[:, [0, -1]])]
        elif k == "tke_tracer_new":
            items += [(k, out["tke_full_new"], r[:, :-1]), (f"ICON untouched {k}", i["tke_tracer"][:, -1:], r[:, -1:])]
            used.add("tke_full_new")
        elif k == "profiles" and "profiles" not in out:
            items.append((f"ICON untouched {k}", i[k], r))
        else:
            items.append((k, out[k], r))
        used.add(k)
    left = set(out) - used - (NOT_BANKED if "tke_new" in out else set())
    if left:
        raise SystemExit(f"arrays of the port without an oracle array: {sorted(left)}")
    return items


def verdict(a, b):
    """'' bitwise, 'zero' equal but for the sign of zeros, otherwise what differs."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return f"port {a.shape} {a.dtype}, oracle {b.shape} {b.dtype}"
    if a.tobytes() == np.ascontiguousarray(b).tobytes():
        return ""
    if np.array_equal(a, b):
        return "zero"
    ne = ~(a == b)
    at = tuple(int(x) for x in np.argwhere(ne)[0])
    with np.errstate(invalid="ignore"):
        d = np.abs(a - b)
    levels = sorted({int(x) for x in np.argwhere(ne)[:, -1]})
    return (f"{int(ne.sum())} of {a.size} differ, max abs {d.max():.3e} (largest value {np.abs(b).max():.3e}), first at {at}: "
            f"port {float(a[at]).hex()} oracle {float(b[at]).hex()}, last-axis indices {levels}")


def cases(bank):
    return [f.stem for f in sorted(Path(bank).glob("*.npz")) if f.stem != "grid" and not f.stem.startswith("metrics_")]


def compare(bank, names, label, hooks=True):
    if hooks:
        les._pow, les._cell_sum = c_library_pow, cell_by_cell_sum
    total, worst, hits = [0, 0, 0], (0.0, "none"), set()
    for case in names:
        cfg, dt, st, m, grid, profiles, i, ref = load(Path(bank), case)
        out = les.les_metric_step(cfg, dt, st, m, grid, profiles)
        items = compared(out, i, ref)
        got = {k: verdict(a, b) for k, a, b in items}
        worst = max([worst] + [(float(np.abs(np.asarray(a) - b).max() / max(np.abs(b).max(), 1e-300)), f"{case} {k}") for k, a, b in items])
        zero, bad = [k for k, v in got.items() if v == "zero"], {k: v for k, v in got.items() if v not in ("", "zero")}
        hits |= set(bad)
        for k, v in bad.items():
            print(f"  {case} {k}: DIFFERS, {v}")
        print(f"RESULT {case}: {len(got) - len(zero) - len(bad)}/{len(got)} bitwise; "
              f"sign of zero: {', '.join(zero) or 'none'}; differ: {', '.join(bad) or 'none'}")
        total = [t + n for t, n in zip(total, (len(got), len(zero), len(bad)))]
    n, zero, bad = total
    print(f"RESULT {label}: {len(names)} cases, {n - zero - bad}/{n} items bitwise, {zero} equal but for the sign of zero, {bad} differ; "
          f"largest difference {worst[0]:.1e} of the array's largest value ({worst[1]}); differing arrays: {', '.join(sorted(hits)) or 'none'}")
    return MISMATCH_EXIT if bad or not n else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default=BANK)
    ap.add_argument("--case")
    ap.add_argument("--mutant", choices=[*sorted(MUTANTS), "all"])
    ap.add_argument("--as-shipped", action="store_true")
    a = ap.parse_args()
    jax.config.update("jax_enable_x64", True)      # not at import: a test module loads this file
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__} numpy {np.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} "
          f"node {platform.node()} glibc {platform.libc_ver()[1]}")
    if a.mutant:
        codes = set()
        for name in sorted(MUTANTS) if a.mutant == "all" else [a.mutant]:
            restore = apply_mutant(name)
            codes.add(compare(a.bank, [MUTANTS[name][0]], f"mutant {name}"))
            restore()
        return MISMATCH_EXIT if codes == {MISMATCH_EXIT} else 0
    return compare(a.bank, [a.case] if a.case else cases(a.bank), "port as shipped" if a.as_shipped else "hard port", not a.as_shipped)


if __name__ == "__main__":
    sys.exit(main())
