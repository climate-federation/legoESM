"""JAX port (atmosphere/physics/icon_nwp_util_phys.py) vs the banked compiled-ICON outputs, bitwise.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \\
        python compare_port.py FIXTURE_DIR [--jit] [--mutants] [--sites] [--shipped]

Default: the hard form (ICON_NWP_UTIL_PHYS_HARD_LIMIT) with glibc ``exp`` / ``log`` (host callbacks);
one line per fixture file, exit status 4 unless every compared element has identical bytes.
--jit      the same through ``jax.jit``
--mutants  controls: seven single changes of the port (a constant, a formula, the operand order of all MAX),
           each of which must change exactly the files listed for it (else the comparison could not fail);
           exit status 4 if one is not caught.
--sites    swaps the two operands of one MAX / MIN call site of the port at a time and lists which files
           notice; a site no file notices has its operand order from the disassembly alone (RULES.md U5)
--shipped  the module as it is imported: JAX's own ``exp`` / ``log`` (run it without XLA_FLAGS); prints how far it is
           from ICON, no pass or fail
Elements ICON leaves undefined or untouched by construction are not compared: columns outside the
stored column range (the port has no column range, vote A4) and the unwritten part of temp_v.
Also printed: the measured difference of the two ICON routines that are replaced by repo helpers.
"""
import argparse
import importlib.util
import os
import pathlib
import platform
import subprocess
import sys

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm import thermo  # noqa: E402
from legoesm.atmosphere.physics import icon_nwp_util_phys as nup  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "aes_compare_port", HERE.parents[1] / "aes_muphys" / "port" / "compare_port.py")
_aes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_aes)
glibc_hook, stats = _aes.glibc_hook, _aes.stats

HARD = nup.IconNwpUtilPhysConfig(**nup.ICON_NWP_UTIL_PHYS_HARD_LIMIT)
MISMATCH_EXIT = 4
N_FILES = 33                # 28 of stage A, 5 band_* (columns inside the smoothing bands, vote B7)
GUST_NAMES = ("u_10m", "v_10m", "tcm", "u1", "v1", "u_env", "v_env", "fr_oce", "mtnmask")
ACC = nup.IconConvPrecip._fields


def setup_of(st):
    """The port's static setup from a fixture's ``set_*`` (ICON 1-based positions, 0 = absent)."""
    pos = lambda k: None if int(st[k]) == 0 else int(st[k]) - 1  # noqa: E731
    return nup.IconPhytendSetup(
        inwp_gscp=int(st["inwp_gscp"]), inwp_convection=int(st["inwp_convection"]),
        **{k: bool(st[k]) for k in ("ldetrain_conv_prec", "l2moment", "lcalc_acc_avg", "lart", "lart_conv")},
        **{k: pos(k) for k in ("iqm_max", "iqv", "iqc", "iqi", "iqr", "iqs", "iqni", "ininact", "iqnc", "iqnr",
                               "iqns")},
        iqbin=tuple(int(i) - 1 for i in st["iqbin"] if i), nconv_tracer=int(st["nconv_tracer"]))


def phytend_args(fx, st):
    """Arguments of the port on the case's own columns ``i_startidx..i_endidx``."""
    c = slice(int(st["i_startidx"]) - 1, int(st["i_endidx"]))
    a = {k: jnp.asarray(v[c]) for k, v in fx.items() if k != "group"}
    precip = nup.IconConvPrecip(*(a.pop(k) for k in ACC))
    return c, dict(a, precip=precip, pdtime=float(st["pdtime"]), zxiconv=float(st["zxiconv"]))


def run_phytend(cfg, fx, st, wrap=lambda f: f):
    c, a = phytend_args(fx, st)
    setup, k0 = setup_of(st), int(st["kstart_moist"]) - 1
    tracer, precip, conv, residual = wrap(lambda a: nup.tracer_add_phytend(cfg, setup, k_start=k0, **a))(a)
    return c, dict(precip._asdict(), tracer=tracer, conv_tracer=conv, water_residual=residual)


def port_outputs(name, fx, st, cfg=HARD, wrap=lambda f: f):
    """``{oracle key: (port array, mask or column slice of the oracle array it corresponds to)}``."""
    J = {k: jnp.asarray(v) for k, v in fx.items()}
    full, name = slice(None), name.removeprefix("band_")
    if name == "gusts":
        a = [J[k] for k in GUST_NAMES]
        out = {"ustar": wrap(lambda *x: nup.calc_ustar(cfg, *x))(*a[2:5])}
        for i, case in enumerate(st["case_names"]):
            c = cfg._replace(itune_gust_diag=int(st["itune_gust_diag"][i]),
                             tune_gust_factor=float(st["tune_gust_factor"][i]),
                             tune_gustsso_lim=float(st["tune_gustsso_lim"][i]))
            f = nup.nwp_dyn_gust if c.itune_gust_diag in (1, 2, 3, 4) else nup._dyn_gust      # 0 and 5 raise (A5)
            out[f"vgust_{case}"] = wrap(lambda *x, f=f, c=c: f(c, *x))(*a)
        return {k: (v, full) for k, v in out.items()}
    if name == "con_gust":
        return {"vgust_con": (wrap(lambda *x: nup.nwp_con_gust(cfg, *x))(*(J[k] for k in ("u_850", "u_950", "v_850",
                                                                                           "v_950"))), full)}
    if name == "swdir":
        return {"swdir_s": (wrap(nup.swdir_s)(J["albedo"], J["swdifd_s"], J["sobs"]), full)}
    if name == "humidity" and "switch" in st:
        a = (J["temp"], J["qv"], J["exner"])
        return {f"{k}_satpres1": (wrap(lambda *x, b=b: nup.rel_hum_ifs(cfg, *x, clip=b))(*a), full)
                for k, b in (("rh_ifs", False), ("rh_ifs_clip", True))}
    if name == "humidity":
        out, a = {}, (J["temp"], J["qv"], J["exner"])
        sub = np.zeros(fx["temp"].shape, dtype=bool)
        sub[int(st["sub_istart"]) - 1:int(st["sub_iend"]), int(st["sub_slev"]) - 1:int(st["sub_elev"])] = True
        for i in (1, 2):
            c = cfg._replace(itype_satpres=i)
            wmo = wrap(lambda *x, c=c: nup.rel_hum(c, *x))(*a)
            ifs, clip = (wrap(lambda *x, c=c, b=b: nup.rel_hum_ifs(c, *x, clip=b))(*a) for b in (False, True))
            for k, v, m in (("rel_hum", wmo, full), ("rh_wmo", wmo, full), ("rh_ifs", ifs, full),
                            ("rh_ifs_noclip", ifs, full), ("rh_ifs_clip", clip, full), ("rh_wmo_sub", wmo, sub),
                            ("rh_ifs_clip_sub", clip, sub)):
                out[f"{k}_satpres{i}"] = (np.asarray(v)[m], m)
        return out
    if name == "set_qn":
        return {k: (wrap(lambda x, k=k: nup.set_qn(cfg, k, x))(J["x"]), full) for k in ("qnc", "qni", "qnr", "qns")}
    if name.startswith("phytend"):
        c, out = run_phytend(cfg, fx, st, wrap)
        return {k: (v, c) for k, v in out.items()}
    if name.startswith("inversion"):
        out = {}
        for jktop in np.atleast_1d(st["jktop"]):
            r = wrap(lambda a, t=int(jktop): nup.inversion_height_index(**a, jktop=t, jkbot=int(st["jkbot"])))(J)
            pre = f"jktop{jktop}_" if np.ndim(st["jktop"]) else ""
            out.update({pre + "k_inversion": (r[0], full), pre + "k_ent_zone": (r[1], full)})
        if "partial_istart" in st:
            c = slice(int(st["partial_istart"]) - 1, int(st["partial_iend"]))
            out.update({"partial_" + k: (out[k][0][c], c) for k in ("k_inversion", "k_ent_zone")})
        return out
    raise ValueError(f"no port runner for fixture {name!r}")


def load(path):
    z = np.load(path)
    part = lambda p: {k[len(p):]: z[k] for k in z.files if k.startswith(p)}  # noqa: E731
    return part("in_"), part("set_"), part("out_")


def files(fixdir):
    out = {p.stem: load(p) for p in sorted(pathlib.Path(fixdir).glob("*.npz"))}
    if len(out) != N_FILES:
        raise SystemExit(f"{len(out)} fixture files in {fixdir}, expected {N_FILES}")
    return out


def replaced(name, fx, st, ref):
    """Largest difference of the repo helpers that replace ``virtual_temp`` and ``vap_pres`` (V8.2, V8.3)
    and of the repo's relative humidity, on the fixtures: {what: (max abs, max rel)}."""
    def d(a, b):
        e = np.abs(np.asarray(a) - b)
        return float(e.max()), float((e / np.where(b == 0.0, 1.0, np.abs(b))).max())
    if name == "virtual_temp":
        out, w = {}, st["written"]
        for case, present in zip(st["set_names"], st["present_qc_qi_qr_qs_qg_qh"]):
            here = dict(zip(("qc", "qi", "qr", "qs", "qg", "qh"), present))
            cond = 0.0
            for k in ("qc", "qr", "qi", "qs", "qg", "qh"):                              # ICON's order (U9)
                cond = cond + fx[k] if here[k] else cond
            tv = np.asarray(thermo.density_temperature(jnp.asarray(fx["temp"]), jnp.asarray(fx["qv"]), cond))
            out[f"virtual_temp({case}) [K]"] = d(tv[w], ref[f"temp_v_{case}"][w])
        return out
    if name == "humidity":
        qv, p = jnp.asarray(fx["qv"]), jnp.asarray(fx["pres"])
        pex = nup._P0REF * jnp.exp(nup._CPD_O_RD * jnp.log(jnp.asarray(fx["exner"])))
        rh = 100.0 * thermo.relative_humidity(jnp.asarray(fx["temp"]), pex, qv / (1.0 - qv))
        return {"vap_pres [Pa]": d(thermo.vapor_pressure_from_specific_humidity(qv, p), ref["vap_pres"]),
                "rel_hum, repo composition [%], information only": d(rh, ref["rel_hum_satpres1"])}
    return {}


def compare(bank, wrap=lambda f: f, only=None):
    """``{file: {array: stats}}`` of the arrays that are not bitwise, and the number compared."""
    bad, n = {}, 0
    for name, (fx, st, ref) in bank.items():
        if name == "virtual_temp" or (only and name not in only):
            continue
        res = port_outputs(name, fx, st, wrap=wrap)
        res.pop("water_residual", None)        # no ICON counterpart; its test is the closed budget
        want = set(ref) - ({"vap_pres"} if name == "humidity" else set())
        if set(res) != want:
            raise SystemExit(f"{name}: port gives {sorted(res)}, oracle banked {sorted(want)}")
        for k, (v, where) in res.items():
            a, b = np.asarray(v), ref[k][where]
            if a.shape != b.shape or a.dtype != b.dtype:
                raise SystemExit(f"{name}/{k}: port {a.dtype}{a.shape}, oracle {b.dtype}{b.shape}")
            if a.size == 0:
                raise SystemExit(f"{name}/{k}: nothing to compare")
            n += 1
            if a.tobytes() != b.tobytes():
                bad.setdefault(name, {})[k] = stats(a, b)
    return bad, n


def _swapped_max(a, b, f=nup.fmax_gf10):
    return f(b, a)


def _double_qni(f=nup.icon_2mom_constants):
    return dict(f(), qni_div=1.0e-10)


def _phytend(*cases):
    return {f"phytend_{c}" for c in cases}


def _ulp_up(name):
    return {name: float(np.nextafter(getattr(nup, name), 1.0))}


MUTANTS = {      # one operation or constant of the port -> exactly the stage A files that must notice
    "tcm floor one ulp up": (_ulp_up("_TCM_MIN"), {"gusts"}),
    "con_gust alpha one ulp up": (_ulp_up("_CON_GUST_ALPHA"), {"con_gust"}),
    "swdir_s as sobs/(1-albedo)": ({"swdir_s": lambda al, d, s: s / (1.0 - al) - d}, {"swdir"}),
    "t_i = t3-23 (one ulp)": ({"_T_I": nup._T_COLD}, {"humidity"}),
    # every case with l2moment and convection, and no other
    "set_qni divides by the double 1e-10": ({"icon_2mom_constants": _double_qni}, {"set_qn"} | _phytend(
        "twomom", "twomom_detrain_dt1", "twomom_gscp4_lwf_layout_detrain_partial", "twomom_lwf_detrain_kstart5")),
    # signed zeros: every case but the 8-column SBM one with convection
    "MAX operands swapped": ({"fmax_gf10": _swapped_max}, _phytend(
        "art1_kstart5_partial", "art_lartoff", "art_noconvtr", "gscp1", "gscp1_detrain", "gscp2_detrain",
        "gscp2_kstart5_noacc", "gscp2_twomom_layout_detrain_partial", "gscp3",
        "gscp3_twomom_layout_detrain_zxiconv2_kstart5_partial", "noconv_gscp3_kstart5_partial",
        "noconv_twomom_detrain_art", "sbm_l2moment_noconv", "twomom", "twomom_detrain_dt1",
        "twomom_gscp4_lwf_layout_detrain_partial", "twomom_lwf_detrain_kstart5")),
    "lapse limit in double": ({"_LAPSE_LIM": float(nup.constants.g_icon / nup.constants.c_pd * 2.0)},
                              {"inversion_f32edge"}),
}


def run_mutants(bank):
    bank, caught = {k: v for k, v in bank.items() if not k.startswith("band_")}, 0
    for what, (patch, expect) in MUTANTS.items():
        saved = {k: getattr(nup, k) for k in patch}
        try:
            for k, v in patch.items():
                setattr(nup, k, v)
            bad, _ = compare(bank)
        finally:
            for k, v in saved.items():
                setattr(nup, k, v)
        ok = set(bad) == expect
        caught += ok
        print(f"mutant '{what}': differs in {sorted(bad)} -> "
              f"{'caught' if ok else 'NOT AS EXPECTED: ' + str(sorted(expect))}")
    print(f"RESULT mutants {caught} of {len(MUTANTS)} caught in exactly the expected files")
    return caught == len(MUTANTS)


def run_sites(bank):
    """Operand order of every hard MAX / MIN call site (one source line of the port = one site)."""
    orig, seen, target = (nup.fmax_gf10, nup.fmin_gf10), {}, [None]

    def patched(f, what):
        def g(a, b):
            line = sys._getframe(1).f_lineno
            seen.setdefault((line, what), set())
            return f(b, a) if target[0] == (line, what) else f(a, b)
        return g
    src = pathlib.Path(nup.__file__).read_text().splitlines()
    nup.fmax_gf10, nup.fmin_gf10 = patched(orig[0], "MAX"), patched(orig[1], "MIN")
    try:
        if compare(bank)[0]:
            raise SystemExit("the unswapped port is not bitwise")
        for site in sorted(seen):
            target[0] = site
            seen[site] = set(compare(bank)[0])
    finally:
        nup.fmax_gf10, nup.fmin_gf10 = orig
    for (line, what), hit in sorted(seen.items()):
        print(f"site {what} line {line}: {f'noticed by {len(hit)} files' if hit else 'NOT OBSERVABLE'}: "
              f"{src[line - 1].strip()[:90]}")
    print(f"RESULT sites {len(seen)}, of which {sum(map(bool, seen.values()))} observable on the fixtures")


def shipped(bank, wrap):
    """Per output array over all files: elements that differ, the largest difference relative to the element and
    to the array's largest value (per tracer in the tracer arrays); level indices only count as differing elements."""
    worst, total, same = {}, 0, 0
    for name, (fx, st, ref) in bank.items():
        if name == "virtual_temp":
            continue
        for k, (v, where) in port_outputs(name, fx, st, wrap=wrap).items():
            if k == "water_residual":
                continue
            a, b = np.asarray(v), ref[k][where]
            total, same = total + 1, same + (a.tobytes() == b.tobytes())
            d = np.abs(a.astype(np.float64) - b)
            top = np.abs(b).max(axis=(0, 1) if b.ndim == 3 else None, keepdims=True)
            rel = [float((d / np.where(x == 0.0, np.inf, x)).max(initial=0.0)) for x in (np.abs(b), top)]
            zero = int(((d != 0.0) & (b == 0.0)).sum())
            w = worst.setdefault(k, [0, 0.0, 0.0, 0])
            w[:] = w[0] + int((d != 0.0).sum()), max(w[1], rel[0]), max(w[2], rel[1]), w[3] + zero
    for k, (n, elem, top, zero) in worst.items():
        if n:
            print(f"{k}: {n} elements differ, largest difference {elem:.3e} (of the element), {top:.3e} (of the "
                  f"array's largest); {zero} non-zero where ICON has 0")
    m = list(zip(*worst.values()))
    print(f"RESULT as shipped: {same} of {total} arrays BITWISE, largest relative difference {max(m[1]):.3e} of the "
          f"element, {max(m[2]):.3e} of the array's largest; {sum(m[3])} non-zero where ICON has 0")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixdir")
    ap.add_argument("--jit", action="store_true")
    ap.add_argument("--mutants", action="store_true")
    ap.add_argument("--sites", action="store_true")
    ap.add_argument("--shipped", action="store_true")
    a = ap.parse_args()
    if not a.shipped:
        nup._exp, nup._log = glibc_hook("exp", 1), glibc_hook("log", 1)
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} "
          f"glibc {platform.libc_ver()[1]} node {platform.node()} jit={a.jit}")
    bank = files(a.fixdir)
    if a.shipped:
        shipped(bank, jax.jit if a.jit else (lambda f: f))
        return 0
    if a.sites:
        run_sites(bank)
        return 0
    if a.mutants:
        return 0 if run_mutants(bank) else MISMATCH_EXIT
    for name, (fx, st, ref) in bank.items():
        for what, (dabs, drel) in replaced(name, fx, st, ref).items():
            print(f"replaced by the repo helper: {what}: max abs {dabs:.6e} max rel {drel:.6e}")
    bad, n = compare(bank, jax.jit if a.jit else (lambda f: f))
    for name in bank:
        if name != "virtual_temp":
            print(f"{name}: {'DIFF ' + str(bad[name]) if name in bad else 'BITWISE'}")
    print(f"RESULT port-vs-oracle hard, jit={a.jit}: {n} arrays of {len(bank) - 1} files, "
          f"{n - sum(map(len, bad.values()))} BITWISE, {sum(map(len, bad.values()))} differ")
    return MISMATCH_EXIT if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
