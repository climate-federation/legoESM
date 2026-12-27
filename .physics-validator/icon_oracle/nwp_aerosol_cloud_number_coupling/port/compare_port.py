"""Compare the JAX ICON aerosol / cloud-droplet-number port, at the hard limit (all RULE 5 widths 0),
with the banked compiled-oracle fixtures.

    python compare_port.py FIXTURE_DIR [--libm] [--mutant NAME] [--literal-sweep]

--libm     swap the port's _exp / _log hooks for glibc's (host callbacks); run with
           XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' and x64.
--mutant   deliberately broken port (control; the comparison must exit 4):
           'pi64'    the Tegen profile's single-precision pi taken as the double pi;
           'reset0'  the reset "IF (nccn < 2*eps) nccn = 0" of the lookup removed;
           'log10f'  the CAMS width LOG10(2.24) one float32 ulp above the correctly rounded value
                     gfortran folds.  numpy's float32 log10 gives this value with AVX-512 only, so
                     the step is set here and does not depend on the processor.
--literal-sweep  after the comparison: move each of ICON's single-precision literals by one float32
           ulp, one at a time, and report which moves change a banked output (the others are
           NOT discriminated by the fixtures; RULES.md lists them).  Informational, no exit code.

Every banked output array is compared (shape, dtype, bytes), also the cells ICON leaves unwritten:
the port gets the banked pre-call buffer (in_<name>) and must return it with exactly ICON's cells
replaced.  The banked pre-call buffers are uniform (-999, or 200e6 for update_cloud_num), so this
shows which cells are written, not that arbitrary pre-call values survive: that is the port's own
test (test_cells_icon_does_not_write_keep_the_callers_values).
Index arguments of the fixtures are ICON's 1-based inclusive ones; they are converted here to the
port's 0-based, end-exclusive ones (kc_inv: minus 1).
The three routines of the same Fortran file that icon_effective_radius.py already holds
(cooper, demott, dust) are compared through its public functions at the hard limit (votes B12, D2).
aerosol_prepare_inas_dust is not ported (ICON-ART only, RULES.md): its fixtures are listed, not compared.
The glibc hook and the difference statistics are the AES graupel harness's, reused.
Verdict lines start with RESULT; bitwise = identical bytes except cells where both sides are
subnormal (XLA FTZ), which are counted and named."""
import argparse
import importlib.util
import json
import os
import platform
import subprocess
from pathlib import Path

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.atmosphere.physics.microphysics import icon_aerosol_cloud_number as acn  # noqa: E402
from legoesm.atmosphere.physics.microphysics import icon_effective_radius as ire  # noqa: E402
from legoesm.atmosphere.physics.microphysics.icon_switches import Switches  # noqa: E402

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "aes_compare_port", HERE.parents[1] / "aes_muphys" / "port" / "compare_port.py")
aes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(aes)
glibc_hook, stats = aes.glibc_hook, aes.stats
MISMATCH_EXIT = 4
NOT_PORTED = {"inas_dust": "aerosol_prepare_inas_dust (ICON-ART only, not applicable)"}
AER = ("aer_ss", "aer_so4", "aer_org", "aer_dust")
HARD = acn.ICON_AEROSOL_CLOUD_NUMBER_HARD_LIMIT
_JIT = {}   # (fixture name, widths) -> compiled kernel (the constants and tables are traced arguments)


def _jit(name, widths, fn):
    return _JIT.setdefault((name, None if widths is None else tuple(sorted(widths.items()))), jax.jit(fn))


def _cols(s):
    """ICON istart..iend (1-based, inclusive) -> iv_start, iv_end (0-based, exclusive)."""
    return dict(iv_start=s["istart"] - 1, iv_end=s["iend"])


def _tab4_out(t):
    return dict(nn4=np.array(t.ltable.shape, np.int32), x1=t.x1, x2=t.x2, x3=t.x3, x4=t.x4,
                d4=jnp.stack([t.dx1, t.dx2, t.dx3, t.dx4, t.odx1, t.odx2, t.odx3, t.odx4]), tab4=t.ltable)


def _tab2_out(t):
    return dict(nn2=np.array(t.ltable.shape, np.int32), y1=t.x1, y2=t.x2,
                d2=jnp.stack([t.dx1, t.dx2, t.odx1, t.odx2]), tab2=t.ltable)


def run_lookupcreate(n, a, s, c, tabs, widths=HARD):
    tab4, tab2 = acn.icon_lookupcreate_segalkhain(c)      # eager, as ICON's init call
    return dict(_tab4_out(tab4), **_tab2_out(tab2))


def run_create2d(n, a, s, c, tabs, widths=HARD):
    return _tab2_out(acn.icon_nccn_lookupcreate_segalkhain_2d(c, tabs[0], s["lsigs"], s["r2"]))


def run_interp4d(n, a, s, c, tabs, widths=HARD):
    f = _jit(n, widths, lambda a, c, t: acn.icon_interpol_nccn_segalkhain_4d(c, t, a["r2"], a["lsigs"], a["ncn"], a["wcb"],
                                                                              widths=widths))
    return dict(nccn=f(a, c, tabs[0]))


def run_interp2d(n, a, s, c, tabs, widths=HARD):
    tab2 = tabs[1] if s["mode"] == 0 else acn.icon_nccn_lookupcreate_segalkhain_2d(c, tabs[0], s["lsigs"], s["r2"])
    f = _jit(n, widths, lambda a, c, t: acn.icon_interpol_nccn_segalkhain_2d(c, t, a["ncn"], a["wcb"], widths=widths))
    return dict(nccn=f(a, c, tab2))


def run_specccn_simple(n, a, s, c, tabs, widths=HARD):
    f = _jit(n, widths, lambda a, c, t: acn.icon_specccn_segalkhain_simple(
        c, t, a["ncn"], a["cloud_num"], widths=widths, **_cols(s)))
    return dict(cloud_num=f(a, c, tabs[1]))


def run_specccn_cams(n, a, s, c, tabs, widths=HARD):
    f = _jit(n, widths, lambda a, c, t: acn.icon_specccn_segalkhain_cams(
        c, t, a["ncn"], a["w"], a["rho"], a["cloud_num"], k_end=s["kend"], widths=widths, **_cols(s)))
    qnc, cloud_num = f(a, c, tabs[0])
    return dict(qnc=qnc, cloud_num=cloud_num)


def run_ncn_tegen(n, a, s, c, tabs, widths=HARD):
    f = _jit(n, widths, lambda a, c: acn.icon_ncn_from_tau_aerosol_speccnconst(
        c, a["hhl"], *(a[k] for k in AER), a["ncn"], k_start=s["kstart"] - 1, k_end=s["kend"], **_cols(s)))
    return dict(ncn=f(a, c))


def run_cdnc(n, a, s, c, tabs, widths=HARD):
    f = _jit(n, widths, lambda a, c, tune: acn.icon_calc_cdnc_from_cloud_num(
        c, a["pres_sfc"], a["pres"], a["acdnc"], a["cloud_num"], a["kc_inv"] - 1, a["eis"], tune,
        widths=widths, **_cols(s)))
    return dict(acdnc=f(a, c, s["tune_sc_eis"]), cloud_num=a["cloud_num"])    # ICON never writes cloud_num here


def run_init(n, a, s, c, tabs, widths=HARD):
    # form 1 / 2: ICON's two call forms (Tegen optical depths present / CAMS mixing ratios present)
    opt = dict(ncn=a["ncn"]) if s["form"] == 2 else {k: a[k] for k in AER}
    f = _jit(n, widths, lambda a, c, t, opt: acn.icon_init_cloud_num_cdnc(
        c, t, s["icpl_aero_gscp"], s["icpl_aero_conv"], a["w"], a["rho"], a["hhl"], a["cdnc"],
        a["cloud_num"], **opt, widths=widths, **_cols(s)))
    cdnc, cloud_num = f(a, c, tabs, opt)
    return dict(cdnc=cdnc, cloud_num=cloud_num)


def run_update(n, a, s, c, tabs, widths=HARD):
    f = _jit(n, widths, lambda a, c, t: acn.icon_update_cloud_num(
        c, t, a["hhl"], *(a[k] for k in AER), a["cloud_num"], widths=widths, **_cols(s)))
    return dict(cloud_num=f(a, c, tabs[1]))


def run_calc(n, a, s, c, tabs, widths=HARD):
    f = _jit(n, widths, lambda a, c, t, tune: acn.icon_calc_cloud_num_cdnc(
        c, t, s["icpl_aero_gscp"], a["pres_sfc"], a["pres"], a["w"], a["rho"], a["kc_inv"] - 1, a["eis"],
        tune, a["cdnc"], a["cloud_num"], ncn=a["ncn"], widths=widths, **_cols(s)))
    cdnc, cloud_num = f(a, c, tabs, s["tune_sc_eis"])
    return dict(cdnc=cdnc, cloud_num=cloud_num)


def _reff_consts(widths):
    """Constants (ICON's ice call: d1_qi) and switches of the three routines icon_effective_radius.py
    holds; its widths of the same name take this port's values, its other two are not used there."""
    calc = ire.icon_init_reff_calc(1, 0, 1, has_qtot=True, reff_param=1, ncn_param=1)
    return ire.icon_reff_constants(calc), Switches(dict(ire.ICON_REFF_HARD_LIMIT, **widths))


def run_cooper(n, a, s, c, tabs, widths=HARD):
    cr, _ = _reff_consts(widths)
    return dict(znin=jax.jit(lambda t, cr: ire.icon_ice_nucleation_cooper(cr, t))(a["t"], cr))


def run_demott(n, a, s, c, tabs, widths=HARD):
    cr, sw = _reff_consts(widths)
    return dict(znin=jax.jit(lambda a, cr: ire.icon_ice_nucleation_demott(sw, cr, a["t"], a["aerncn"]))(a, cr))


def run_dust(n, a, s, c, tabs, widths=HARD):
    cr, sw = _reff_consts(widths)
    return dict(ncn_dust=jax.jit(lambda a, cr: ire.icon_ncn_from_tau_aerosol_speccnconst_dust(
        sw, cr, a["hhl"], a["hhl1"], a["aer_dust"]))(a, cr))


RUNNERS = {"lookupcreate": run_lookupcreate, "create2d": run_create2d, "interp4d": run_interp4d,
           "interp2d": run_interp2d, "specccn_simple": run_specccn_simple, "specccn_cams": run_specccn_cams,
           "ncn_tegen": run_ncn_tegen, "cdnc": run_cdnc, "init_cloud_num_cdnc": run_init,
           "update_cloud_num": run_update, "calc_cloud_num_cdnc": run_calc, "cooper": run_cooper,
           "demott": run_demott, "dust": run_dust}


def apply_mutant(name):
    if name == "pi64":
        acn._TEGEN_PI = 3.141592653589793
    elif name == "reset0":
        acn._SK_RESET_FACTOR = 0.0
    elif name == "log10f":
        acn._CAMS_LSIGS = tuple(float(np.nextafter(np.float32(x), np.float32(1))) if v == "2.24" else x
                                for v, x in zip(acn._CAMS_SIGMA, acn._CAMS_LSIGS, strict=True))
    elif name:
        raise ValueError(f"unknown mutant {name!r}")


def compare_fixture(fdir, name, m, c, tabs):
    """Per output array: the difference statistics of port vs oracle."""
    z = np.load(fdir / f"{name}.npz")
    arrays = {k[3:]: jnp.asarray(z[k]) for k in z.files if k.startswith("in_") and z[k].ndim}
    res = RUNNERS[m["entry"]](name, arrays, m["scalars"], c, tabs)
    ref = {k[4:]: z[k] for k in z.files if k.startswith("out_")}
    if set(res) != set(ref):
        raise AssertionError(f"{name}: port outputs {sorted(res)} vs oracle {sorted(ref)}")
    rec = {}
    for k in ref:
        got = np.asarray(res[k])
        if got.shape != ref[k].shape or got.dtype != ref[k].dtype:
            raise AssertionError(f"{name} {k}: port {got.shape} {got.dtype} vs oracle {ref[k].shape} {ref[k].dtype}")
        rec[k] = stats(got.astype(np.float64), ref[k].astype(np.float64))
    return rec


def _bitwise(rec):
    return all(r["n_not_bitwise"] == r["n_subnormal_only"] for r in rec.values())


def literal_sweep(fdir, meta, tabs):
    """One float32 ulp on one single-precision literal at a time: does any banked output move?"""
    up = lambda v: float(np.nextafter(np.float32(v), np.float32(np.inf)))  # noqa: E731
    cams = [n for n, m in meta.items() if m["entry"] == "specccn_cams"]
    tegen = [n for n, m in meta.items() if m["entry"] == "ncn_tegen"]
    todo = [(fam, j, cams) for fam in ("_CAMS_SULFRAC", "_CAMS_AERMPM", "_CAMS_R2", "_CAMS_LSIGS") for j in range(11)]
    todo += [("_TEGEN_PI", None, tegen), ("_TEGEN_LN2", None, tegen)]
    hit, miss = [], []
    for fam, j, names in todo:
        keep = getattr(acn, fam)
        setattr(acn, fam, up(keep) if j is None else tuple(up(v) if i == j else v for i, v in enumerate(keep)))
        c = acn.icon_aerosol_cloud_number_constants()      # the tables do not read these literals
        moved = sum(not _bitwise(compare_fixture(fdir, n, meta[n], c, tabs)) for n in names)
        setattr(acn, fam, keep)
        (hit if moved else miss).append(fam[1:].lower() + ("" if j is None else f"({j + 1})"))
    print(f"RESULT literal-sweep: {len(todo)} single-precision literals moved by 1 float32 ulp, one at a time "
          f"(CAMS: on {cams}; Tegen: on {tegen}): {len(hit)} change a banked output, {len(miss)} do not")
    print(f"RESULT literal-sweep not discriminated by the fixtures: {miss}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture_dir")
    ap.add_argument("--libm", action="store_true")
    ap.add_argument("--mutant", default="")
    ap.add_argument("--literal-sweep", action="store_true")
    a = ap.parse_args()
    if a.libm:
        acn._exp, acn._log = glibc_hook("exp", 1), glibc_hook("log", 1)
        ire._exp, ire._log, ire._pow = glibc_hook("exp", 1), glibc_hook("log", 1), glibc_hook("pow", 2)
    apply_mutant(a.mutant)
    fdir = Path(a.fixture_dir)
    meta = json.loads((fdir / "meta.json").read_text())
    if not meta:
        raise SystemExit("empty fixture set")
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} "
          f"libm={a.libm} mutant={a.mutant!r} node {platform.node()}")
    c = acn.icon_aerosol_cloud_number_constants()
    tabs = acn.icon_lookupcreate_segalkhain(c)
    n_cmp = n_arr = 0
    all_ok, skipped = True, []
    for name, m in meta.items():
        if m["entry"] in NOT_PORTED:
            skipped.append(name)
            print(f"RESULT {name}: NOT PORTED, not compared ({NOT_PORTED[m['entry']]})")
            continue
        rec = compare_fixture(fdir, name, m, c, tabs)
        ok = _bitwise(rec)
        n_sub = sum(r["n_subnormal_only"] for r in rec.values())
        n_cmp += 1
        n_arr += len(rec)
        all_ok &= ok
        bad = {k: (r["n_not_bitwise"], r["n"], r["max_ulp"], r["max_rel"]) for k, r in rec.items() if r["n_not_bitwise"]}
        print(f"RESULT {name}: " + (("BITWISE" + (f" except {n_sub} subnormal-only cells" if n_sub else "")) if ok
                                    else "DIFF (cells, of, max ulp, max rel) " + json.dumps(bad)))
    print(f"RESULT port-vs-oracle (libm={a.libm}, mutant={a.mutant!r}): {n_cmp} fixtures compared, {n_arr} output "
          f"arrays, {len(skipped)} fixtures not ported {skipped}: {'ALL BITWISE' if all_ok else 'NOT ALL BITWISE'}")
    if a.literal_sweep and all_ok:
        literal_sweep(fdir, meta, tabs)
    return 0 if all_ok else MISMATCH_EXIT


if __name__ == "__main__":
    raise SystemExit(main())
