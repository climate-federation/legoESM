"""ICON slow-physics interface port (physics/icon_slowphys_interface.py) against the banked
compiled-oracle fixtures (../run_oracle.py), fp64, hard form (ICON_SLOWPHYS_HARD_LIMIT: every
RULE 5 width 0).  The gaps of the smooth default are measured by smooth_gaps.py.

  compare_port.py FIX_DIR                  every fixture, every output array, bitwise
  compare_port.py FIX_DIR --entry NAME     only the fixtures of one oracle entry
  compare_port.py FIX_DIR --mutant NAME    control: ONE operation of the port changed (MUTANTS);
                                           runs the mutant's entry and must exit 4

Run with JAX_ENABLE_X64=1 and XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'
(no fused multiply-add, no algebraic rewrites; the oracle is gfortran -O0 -ffp-contract=off).
No libm hook: the only transcendental (EXP in the SSO limit profile) runs on the host through
math.exp, the C library's exp that gfortran calls.

Bitwise = same shape, dtype and bytes.  Cells ICON never writes hold NaN in the bank (vote
B4): the NaN set is first required to be exactly the expected one, then the written cells are
compared.  The `gwd` fixtures (non-orographic drag, gw :255-277) are NOT a port of this
scheme: they prove that the existing `ifs_wms.wms_drag` already holds these lines (vote B9).
Verdict lines start with RESULT.  Exit 0 = all bitwise, 4 = a difference was found; any
other status is a crash."""
import argparse
import importlib.util
import inspect
import json
import os
import platform
import subprocess
import sys
import textwrap
from functools import partial
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from legoesm.atmosphere.physics import icon_slowphys_interface as sp  # noqa: E402
from legoesm.atmosphere.physics.gravity_wave_drag.ifs_wms import icon_wms_config  # noqa: E402
from legoesm.core.smooth import smooth_max_c1, smooth_min_c1  # noqa: E402

from legoesm import constants  # noqa: E402

HERE = Path(__file__).resolve().parent
BANKS = HERE.parents[1]
MISMATCH_EXIT = 4
ENTRIES = ("conv_pre", "conv_post", "sso", "gwd", "cldcov")
QV, QC, QI, QR, QS = range(5)     # tracer slots of the bank (../stubs.f90: iqv..iqs = 1..5)
HARD = sp.IconSlowphysConfig(**sp.ICON_SLOWPHYS_HARD_LIMIT)
NO_CAST = dict(dtype=np.float64, casting="no")   # stacking must not hide a float32 species

# The oracle's constants (meta.json "constants") and where the port holds them.
CONSTANTS = {"grav": sp._GRAV, "alf": sp._ALF, "alv": sp._ALV, "als": sp._ALS, "cvd": sp._CVD,
             "cpd": sp._CPD, "tmelt": sp._TMELT, "rd": constants.R_d_icon, "zcldlim": sp._ZCLDLIM,
             "lfocvd": sp._LFOCVD, "lvocvd": sp._LVOCVD, "lsocvd": sp._LSOCVD,
             "cpdocvd": sp._CPDOCVD, "ticeini": sp._TICEINI}

# name: (oracle entry, kernel function, ICON's operation as the port writes it, the changed one).
# The text must occur exactly once in the function; nothing else changes.
MUTANTS = {
    "pre_sum": ("conv_pre", "icon_conv_interface_inputs",
                "ddt_temp_radsw + ddt_temp_radlw + ddt_temp_turb + ddt_temp_dyn",
                "ddt_temp_radsw + (ddt_temp_radlw + ddt_temp_turb) + ddt_temp_dyn"),
    "post_latent": ("conv_post", "icon_conv_detrained_ice_to_liquid",
                    "_LFOCVD * wfac * ddt_qi / rho", "_LFOCVD * (wfac * ddt_qi) / rho"),
    "post_max_order": ("conv_post", "_running_max", "fmax_gf10(stored, new)", "fmax_gf10(new, stored)"),
    "sso_top": ("sso", "icon_sso_interface_post", "_SSO_TOP_LAYER_FACTOR * x[:, 0]", "x[:, 0]"),
    "cld_sum": ("cldcov", "icon_cldcov_sanity_check",
                "qv + qc + qi - qc_tot - qi_tot", "qv + qc + qi - (qc_tot + qi_tot)"),
    "cld_max_order": ("cldcov", "icon_cldcov_sanity_check",
                      "fmax_gf10(qc_tot + dqc, 0.0)", "fmax_gf10(0.0, qc_tot + dqc)"),
    # no function of this scheme: the existing port is run with another top-layer factor
    "gwd_factor": ("gwd", None, "top_layer_factor = 0.125", "top_layer_factor = 0.25"),
}


def _load(relpath, name):
    spec = importlib.util.spec_from_file_location(name, BANKS / relpath)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gwd_port = _load("gwd_wms/port/compare_port.py", "gwd_wms_compare_port")   # runs wms_drag


def apply_mutant(name):
    _, fn, old, new = MUTANTS[name]
    if fn is None:
        return
    src = textwrap.dedent(inspect.getsource(getattr(sp, fn)))
    if src.count(old) != 1:
        raise SystemExit(f"mutant {name}: {old!r} occurs {src.count(old)} times in {fn}")
    exec(compile(src.replace(old, new), f"<mutant {name}>", "exec"), sp.__dict__)


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return (a.shape == b.shape and a.dtype == b.dtype
            and np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes())


def first_difference(a, b):
    """Where and by how much two arrays differ (to localise the first diverging quantity)."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.dtype != b.dtype:
        return f"port {a.shape} {a.dtype} vs oracle {b.shape} {b.dtype}"
    ne = np.ascontiguousarray(a).view(np.uint64) != np.ascontiguousarray(b).view(np.uint64)
    i = tuple(int(x) for x in np.argwhere(ne)[0])
    with np.errstate(invalid="ignore"):
        d = np.abs(a - b)[ne]
    return (f"{int(ne.sum())} of {a.size} cells, max abs {np.nanmax(d):.3e}, first at {i}: "
            f"port {float(a[i]).hex()} oracle {float(b[i]).hex()}")


def run_conv_pre(z, m, mutant):
    k = m["kstart_moist"]
    n, nlev = z["in_rho"].shape
    f = jax.jit(partial(sp.icon_conv_interface_inputs, kstart_moist=k, inwp_turb=m["inwp_turb"]))
    out = f(z["in_w"], z["in_rho"], z["in_ddt_tracer_adv"][:, :, QV],
            z["in_ddt_tracer_turb"][:, :, QV], z["in_ddt_temp_radsw"], z["in_ddt_temp_radlw"],
            z["in_ddt_temp_turb"], z["in_ddt_temp_dyn"], z["in_tracer"][:, :, QC],
            z["in_tracer"][:, :, QI], z["in_qhfl_s"], z["in_shfl_s"])
    # cells ICON never writes: z_dtdt_sv above kstart_moist, the flux profiles above the surface
    above = np.zeros((n, nlev), bool)
    above[:, :k - 1] = True
    flux = np.ones((n, nlev + 1), bool)
    flux[:, -1] = False
    unwritten = {"z_dtdt_sv": above, "z_qhfl": flux, "z_shfl": flux}
    names = ("z_omega_p", "z_dtdqv", "z_dtdt", "z_dtdt_sv", "z_plitot", "z_qhfl", "z_shfl")
    ref = {q: z[f"out_{q}"] for q in names}
    nan_ok = all(np.array_equal(np.isnan(v), unwritten.get(q, np.zeros(v.shape, bool)))
                 for q, v in ref.items())
    port = dict(out._asdict(), z_dtdt_sv=out.z_dtdt[:, k - 1:])
    ref.update(z_dtdt_sv=ref["z_dtdt_sv"][:, k - 1:], z_qhfl=ref["z_qhfl"][:, -1],
               z_shfl=ref["z_shfl"][:, -1])
    return port, ref, {"NaN cells of the bank = the cells ICON never writes": nan_ok}


def port_conv_post(z, m, cfg, wrap=jax.jit):
    f = wrap(partial(sp.icon_conv_interface_post, kstart_moist=m["kstart_moist"],
                     inwp_gscp=m["inwp_gscp"], ldetrain_conv_prec=m["ldetrain_conv_prec"],
                     lcompute_lpi=m["lcompute_lpi"], lcompute_lfd=m["lcompute_lfd"], cfg=cfg))
    t = z["in_ddt_tracer_pconv"]
    return f(z["in_z_dtdt"], z["in_z_dtdt_sv"], z["in_ddt_temp_pconv"],
            *(t[:, :, q] for q in (QV, QC, QI, QR, QS)), z["in_temp"], z["in_rho"], z["in_u"],
            z["in_v"], z["in_mtop_con"], z["in_k850"], z["in_k950"], z["in_ktype"], z["in_t_2m"],
            z["in_rain_con_rate_3d"][:, -1], z["in_snow_con_rate_3d"][:, -1], z["in_z_ddspeed"],
            z["in_lpi_con"], z["in_mlpi_con"], z["in_lfd_con"], z["in_lpi_con_max"],
            z["in_mlpi_con_max"], z["in_lfd_con_max"])


def run_conv_post(z, m, mutant):
    out = port_conv_post(z, m, HARD)
    names = ("ddt_temp_pconv", "ddt_tracer_pconv", "lpi_con_max", "mlpi_con_max", "lfd_con_max",
             "rain_con_rate", "snow_con_rate", "con_gust")
    port = dict(out._asdict(), ddt_tracer_pconv=np.stack(
        [out.ddt_qv, out.ddt_qc, out.ddt_qi, out.ddt_qr, out.ddt_qs], axis=2, **NO_CAST))
    return {q: port[q] for q in names}, {q: z[f"out_{q}"] for q in names}, {}


def port_sso(z, m, cfg, wrap=jax.jit):
    nlev = z["in_ddt_u_sso"].shape[1]
    ssolim = sp.icon_sso_tendency_limit(z["in_vct_a"], nlev, m["nshift_total"])
    f = wrap(partial(sp.icon_sso_interface_post, cfg=cfg))
    return ssolim, *f(z["in_ddt_u_sso"], z["in_ddt_v_sso"], ssolim)


def run_sso(z, m, mutant):
    ssolim, du, dv = port_sso(z, m, HARD)
    names = ("ssolim", "ddt_u_sso", "ddt_v_sso")
    return dict(zip(names, (ssolim, du, dv))), {q: z[f"out_{q}"] for q in names}, {}


def run_gwd(z, m, mutant):
    """gw :255-277 is `top_layer_factor` and `tendency_cap_m_s2` of ifs_wms.wms_drag (vote B9)."""
    over = {"top_layer_factor": 0.25} if mutant == "gwd_factor" else {}
    ref = {"ddt_u_gwd": z["out_ddt_u_gwd"], "ddt_v_gwd": z["out_ddt_v_gwd"]}
    if "source" in m:     # gwd_wms bank fixture: the existing port, end to end, on its inputs
        src = BANKS / m["source"]
        meta = json.loads((src.parent / "meta.json").read_text())
        got = gwd_port.outputs(dict(np.load(src)), dict(meta[src.stem], **meta["constants"]),
                               **over)
        ref.update(raw_u=z["in_ddt_u_gwd"], raw_v=z["in_ddt_v_gwd"])
        return dict(raw_u=got["tenu"], raw_v=got["tenv"], ddt_u_gwd=got["tenu_post"],
                    ddt_v_gwd=got["tenv_post"]), ref, {}
    # synthetic tendency (no wind / temperature input exists): the two operations wms_drag applies
    cfg = icon_wms_config(**over)

    @jax.jit
    def post(x):
        x = x.at[:, 0].set(cfg.top_layer_factor * x[:, 0])
        cap = cfg.tendency_cap_m_s2
        return smooth_max_c1(smooth_min_c1(x, cap, 0.0), -cap, 0.0)
    return {"ddt_u_gwd": post(z["in_ddt_u_gwd"]), "ddt_v_gwd": post(z["in_ddt_v_gwd"])}, ref, {}


def port_cldcov(z, m, cfg, wrap=jax.jit):
    tr, tot = z["in_tracer"], z["in_tot_cld"]
    f = wrap(partial(sp.icon_cldcov_interface_post, kstart_moist=m["kstart_moist"], cfg=cfg))
    return f(tr[:, :, QV], tr[:, :, QC], tr[:, :, QI], z["in_clc"], tot[:, :, 1], tot[:, :, 2])


def run_cldcov(z, m, mutant):
    out = port_cldcov(z, m, HARD)
    port = {"clc": out.clc, "tot_cld": np.stack([out.qv_tot, out.qc_tot, out.qi_tot], axis=2, **NO_CAST)}
    return port, {"clc": z["out_clc"], "tot_cld": z["out_tot_cld"]}, {}


RUNNERS = dict(zip(ENTRIES, (run_conv_pre, run_conv_post, run_sso, run_gwd, run_cldcov)))


def compare(fix_dir, entries=ENTRIES, mutant=None):
    fix_dir = Path(fix_dir)
    meta = json.loads((fix_dir / "meta.json").read_text())
    oracle = meta.pop("constants")
    bad_const = [k for k in oracle
                 if k not in CONSTANTS or float(CONSTANTS[k]).hex() != float(oracle[k]).hex()]
    print(f"RESULT constants: {len(oracle) - len(bad_const)}/{len(oracle)} of the oracle's values "
          f"bitwise in the port; mismatches: {', '.join(bad_const) or 'none'}")
    n, bad = 1, int(bool(bad_const))      # the constants count as one item
    tally = {e: [0, 0, 0] for e in entries}
    for name, m in meta.items():
        if m["entry"] not in entries:
            continue
        z = np.load(fix_dir / f"{name}.npz")
        port, ref, checks = RUNNERS[m["entry"]](z, m, mutant)
        wrong = [k for k in ref if not same(port[k], ref[k])]
        wrong += [k for k, ok in checks.items() if not ok]
        t, items = tally[m["entry"]], len(ref) + len(checks)
        t[0], t[1], t[2] = t[0] + 1, t[1] + items, t[2] + len(wrong)
        print(f"RESULT {name}: {items - len(wrong)}/{items} bitwise; "
              f"mismatches: {', '.join(wrong) or 'none'}")
        for k in wrong:
            if k in ref:
                print(f"  {name} {k}: NOT bitwise, {first_difference(port[k], ref[k])}")
    for e, (nfix, narr, nbad) in tally.items():
        n, bad = n + narr, bad + nbad
        print(f"RESULT entry {e}: {nfix} fixtures, {narr - nbad}/{narr} items bitwise")
        if nfix == 0:
            raise SystemExit(f"no fixture of entry {e} in {fix_dir}")
    label = "hard port"
    if mutant is not None:
        label = f"mutant {mutant} ({MUTANTS[mutant][2]} -> {MUTANTS[mutant][3]})"
    print(f"RESULT {label}: {n - bad}/{n} items bitwise "
          f"({sum(t[0] for t in tally.values())} fixtures, entries {', '.join(entries)})")
    return 0 if bad == 0 else MISMATCH_EXIT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fix_dir")
    ap.add_argument("--entry", choices=ENTRIES)
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    a = ap.parse_args()
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True,
                         text=True).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__} "
          f"XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} "
          f"x64={jnp.zeros(()).dtype == jnp.float64} node {platform.node()}")
    entries = ENTRIES if a.entry is None else (a.entry,)
    if a.mutant:
        apply_mutant(a.mutant)
        entries = (MUTANTS[a.mutant][0],)
    return compare(a.fix_dir, entries, a.mutant)


if __name__ == "__main__":
    sys.exit(main())
