"""Compare the JAX ICON 2-moment port with the banked compiled-oracle fixtures.

    python compare_port.py FIXTURE_DIR [--libm] [--json OUT]

--libm  swap the port's ``_exp`` / ``_log`` / ``_pow`` / ``_tanh`` hooks for glibc's (host
        callbacks); run with XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'
        and JAX_ENABLE_X64=1 for the bitwise verdict.

Checks: run-time coefficients and the Segal-Khain table (host side), the stage-S2 init state
(every coefficient and table entry, ``_icon_2mom_tables``), each banked process
routine (first-divergence localisation; stage-S3 ice processes ids 11-20 and stage-S4
collection / riming / conversion / freezing ids 21-36 under jit, plus their sub-branch coverage
counts; the S2 groups include the graupel wet-growth D_min table ``s2_dmin``), and the whole two_moment_mcrph call
at dt 30 s and 60 s: warm columns (stage 1), mixed-phase columns with ice (stage S5) and the same with
ldass_lhn = .TRUE. (qrsflux arm), every output, plus sedimentation sub-branch coverage of the whole call.  Every verdict line starts with RESULT; exit 4 = completed but not bitwise.
"""
import argparse
import ctypes
import functools
import ctypes.util
import json
import sys
from pathlib import Path

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.atmosphere.physics.microphysics import _icon_2mom as m  # noqa: E402
from legoesm.atmosphere.physics.microphysics import _icon_2mom_tables as t2  # noqa: E402

MISMATCH_EXIT = 4
OUT_MCRPH = ["qv", "qc", "qnc", "qr", "qnr", "qi", "qni", "qs", "qns", "qg", "qng", "qh", "qnh",
             "ninact", "tk", "prec_r", "prec_i", "prec_s", "prec_g", "prec_h", "qrsflux"]
MCRPH_FILES = ["mcrph_dt30", "mcrph_dt60", "mcrph_ice_dt30", "mcrph_ice_dt60", "mcrph_ice_lhn_dt30",
               "mcrph_ice_lhn_dt60"]

# OUT/INOUT arguments of ICON's mo_2mom_mcrph_processes.f90, mapped to the fields
# exposed by oracle_wrapper.f90::oracle_proc/oracle_proc3. Include q/n pairs in
# INOUT particles and qv in INOUT atmo, including when a member passes through.
# Nucleation's n_inact and relaxation's atmo also carry updates in the source.
PROC_REQUIRED_OUT = {
    1: ("qc", "qnc", "qr", "qnr"),
    2: ("qc", "qnc", "qr", "qnr"),
    3: ("qv", "qr", "qnr"),
    4: ("qv", "qr", "qnr"),
    5: ("qv", "qc", "qnc"),
    6: ("qc", "qnc", "qr", "qnr"),
    7: ("vn", "vq"),
    11: ("qv", "qc", "qnc", "qi", "qni", "ninact"),
    12: ("qv", "qc", "qnc", "qi", "qni"),
    13: ("qv", "qi", "qni", "qs", "qns", "qg", "qng", "qh", "qnh",
         "dep_rate_ice", "dep_rate_snow"),
    14: ("qv", "qc", "qnc", "qr", "qnr", "qi", "qni"),
    15: ("qv", "qr", "qnr", "qs", "qns"),
    16: ("qv", "qr", "qnr", "qg", "qng"),
    17: ("qv", "qr", "qnr", "qh", "qnh"),
    18: ("qv", "qs", "qns"),
    19: ("qv", "qg", "qng"),
    20: ("qv", "qh", "qnh"),
    21: ("qv", "qi", "qni", "qs", "qns"),
    22: ("qv", "qs", "qns"),
    23: ("qv", "qi", "qni", "qs", "qns"),
    24: ("qv", "qg", "qng"),
    25: ("qv", "qi", "qni", "qg", "qng"),
    26: ("qv", "qs", "qns", "qg", "qng"),
    27: ("qv", "qc", "qnc", "qr", "qnr", "qi", "qni", "qs", "qns", "qg", "qng", "qh", "qnh"),
    28: ("qv", "qi", "qni", "qh", "qnh"),
    29: ("qv", "qs", "qns", "qh", "qnh"),
    30: ("qv", "qc", "qnc", "qr", "qnr", "qi", "qni", "qg", "qng"),
    31: ("qv", "qc", "qnc", "qr", "qnr", "qi", "qni", "qs", "qns", "qg", "qng"),
    32: ("qv", "qc", "qnc", "qr", "qnr", "qi", "qni", "qh", "qnh"),
    33: ("qv", "qr", "qnr", "qi", "qni", "qh", "qnh"),
    34: ("qv", "qc", "qnc", "qr", "qnr", "qi", "qni", "qg", "qng"),
    35: ("qv", "qr", "qnr", "qi", "qni", "qg", "qng"),
    36: ("qv", "qr", "qnr", "qi", "qni", "qs", "qns", "qg", "qng", "qh", "qnh"),
}


def glibc_hook(name, nargs):
    libm = ctypes.CDLL(ctypes.util.find_library("m"))
    fn = getattr(libm, name)
    fn.restype, fn.argtypes = ctypes.c_double, [ctypes.c_double] * nargs
    vf = np.frompyfunc(fn, nargs, 1)

    def host(*a):
        a = np.broadcast_arrays(*[np.asarray(x, dtype=np.float64) for x in a])
        return np.asarray(vf(*a), dtype=np.float64).reshape(a[0].shape)

    def hook(*x):
        x = jnp.broadcast_arrays(*[jnp.asarray(v, jnp.float64) for v in x])
        return jax.pure_callback(host, jax.ShapeDtypeStruct(x[0].shape, x[0].dtype), *x,
                                 vmap_method="expand_dims")
    return hook


def stats(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != np.float64 or b.dtype != np.float64:
        return dict(n=a.size, n_not_bitwise=max(a.size, 1), max_abs=float("inf"),
                    max_rel=float("inf"), first=f"dtype {a.dtype}/{b.dtype}")
    if a.shape != b.shape:
        return dict(n=a.size, n_not_bitwise=max(a.size, b.size, 1), max_abs=float("inf"),
                    max_rel=float("inf"), first="shape")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):   # identical NaN bits must not pass
        return dict(n=a.size, n_not_bitwise=max(a.size, 1), max_abs=float("inf"),
                    max_rel=float("inf"), first="non-finite")
    ne = a.view(np.int64) != b.view(np.int64)
    d = np.abs(a - b)
    rel = d / np.maximum(np.abs(b), 1e-300)
    return dict(n=int(a.size), n_not_bitwise=int(ne.sum()), max_abs=float(d.max() if d.size else 0),
                max_rel=float(np.nanmax(rel) if rel.size else 0),
                first=(np.argwhere(ne)[0].tolist() if ne.any() else None))


def proc_lev(c, z):
    """Per-level activation inputs for the process fixture (all levels, as oracle_proc)."""
    rho, hhl, w = z["in_rho"], z["in_hhl"], z["in_w"]
    nlev = rho.shape[1]
    kp1 = np.minimum(np.arange(nlev) + 1, nlev - 1)
    return dict(rho=rho, rho_kp1=rho[:, kp1], qc_kp1=z["in_qc"][:, kp1], w_lo=w[:, 1:],
                zh_hi=hhl[:, :-1], zh_lo=hhl[:, 1:],
                is_bottom=np.broadcast_to(np.arange(nlev) == nlev - 1, rho.shape))


def run_proc(pid, z, c):
    """One process routine of the port on the 2-D density fixture; returns OUT arrays."""
    g = {k[3:]: jnp.asarray(z[k]) for k in z.files if k.startswith("in_")}
    dt = float(z["dt"])
    o = {k: g[k] for k in ("qv", "qc", "qnc", "qr", "qnr", "vn", "vq")}
    if pid == 1:
        o["qc"], o["qnc"], o["qr"], o["qnr"] = m._autoconversion_sb(c, dt, g["rhocld"], g["qc"], g["qnc"], g["qr"], g["qnr"])
    elif pid == 2:
        o["qc"], o["qnc"], o["qr"] = m._accretion_sb(c, dt, g["qc"], g["qnc"], g["qr"])
    elif pid == 3:
        o["qnr"] = m._rain_selfcollection_sb(c, dt, g["rhocorr"], g["qr"], g["qnr"])
    elif pid == 4:
        o["qv"], o["qr"], o["qnr"] = m._rain_evaporation(c, dt, g["rhocorr"], g["tk"], g["pres"],
                                                         g["qv"], g["qc"], g["qr"], g["qnr"])
    elif pid == 5:
        lev = {k: jnp.asarray(v) for k, v in proc_lev(c, z).items()}
        # activation is per column vector; vmap over levels (axis 1)
        f = jax.vmap(lambda lv, qv, qc, nc: m._ccn_activation(c, lv, qv, qc, nc), in_axes=(1, 1, 1, 1), out_axes=1)
        o["qv"], o["qc"], o["qnc"] = f(lev, g["qv"], g["qc"], g["qnc"])
    elif pid == 6:
        o["qnc"], o["qnr"] = m._set_default_n(c, g["qc"], g["qnc"], g["qr"], g["qnr"])
    elif pid == 7:
        o["vn"], o["vq"] = m._sedi_vel_rain(c, g["qr"], g["qnr"], g["rhocorr"])
    return {k: np.asarray(v) for k, v in o.items()}


PROC3_NAMES = {11: "ice_nucleation_homhet", 12: "cloud_freeze", 13: "vapor_dep_relaxation",
               14: "ice_melting", 15: "snow_melting", 16: "graupel_melting",
               17: "hail_melting_simple", 18: "evaporation_snow", 19: "evaporation_graupel",
               20: "evaporation_hail"}


def proc3(pid, c, g, dt):
    """One stage-S3 process of the port on the density fixture (vote V57: run under jit with
    the constants dict and dt traced).  Returns the updated INOUT arrays."""
    o = dict(g)
    w_k = g["w"][:, :-1]                 # atmo%w(i,k): the half level above cell k
    if pid == 11:
        o["qv"], o["qi"], o["qni"], o["ninact"] = m._ice_nucleation_homhet(
            c, g["tk"], g["pres"], w_k, g["qv"], g["qc"], g["qi"], g["qni"], g["ninact"])
    elif pid == 12:
        o["qc"], o["qnc"], o["qi"], o["qni"] = m._cloud_freeze(c, dt, g["tk"], g["qc"], g["qnc"],
                                                               g["qi"], g["qni"])
        o["qni"] = m._ice_number_clamp(c, o["qi"], o["qni"])
    elif pid == 13:
        (o["qv"], o["qi"], o["qni"], o["qs"], o["qns"], o["qg"], o["qng"], o["qh"], o["qnh"],
         o["dep_rate_ice"], o["dep_rate_snow"]) = m._vapor_dep_relaxation(
            c, dt, g["tk"], g["pres"], g["rhocorr"], g["qv"], g["qi"], g["qni"], g["qs"], g["qns"],
            g["qg"], g["qng"], g["qh"], g["qnh"], g["dep_rate_ice"], g["dep_rate_snow"])
    elif pid == 14:
        o["qi"], o["qni"], o["qc"], o["qnc"], o["qr"], o["qnr"] = m._ice_melting(
            c, g["tk"], g["qi"], g["qni"], g["qc"], g["qnc"], g["qr"], g["qnr"])
    elif pid in (15, 16, 17):
        q, n = {15: ("qs", "qns"), 16: ("qg", "qng"), 17: ("qh", "qnh")}[pid]
        fn = {15: m._snow_melting, 16: m._graupel_melting, 17: m._hail_melting_simple}[pid]
        o[q], o[n], o["qr"], o["qnr"] = fn(c, dt, g["tk"], g["qv"], g["rhocorr"], g[q], g[n],
                                           g["qr"], g["qnr"])
    elif pid in (18, 19, 20):
        sp, q, n = {18: ("snow", "qs", "qns"), 19: ("graupel", "qg", "qng"),
                    20: ("hail", "qh", "qnh")}[pid]
        o["qv"], o[q], o[n] = m._evaporation(c, sp, dt, g["tk"], g["qv"], g["rhocorr"], g[q], g[n])
    else:
        raise ValueError(f"unknown S3 process id {pid}")
    return o


PROC4_NAMES = {21: "ice_selfcollection", 22: "snow_selfcollection", 23: "ppc_ice_snow",
               24: "graupel_selfcollection", 25: "ppc_ice_graupel", 26: "ppc_snow_graupel",
               27: "graupel_hail_conv_wet_gamlook", 28: "ppc_ice_hail", 29: "ppc_snow_hail",
               30: "ice_riming", 31: "snow_riming", 32: "particle_cloud_riming_hail",
               33: "particle_rain_riming_hail", 34: "particle_cloud_riming_graupel",
               35: "particle_rain_riming_graupel", 36: "rain_freeze_gamlook"}
_PPC = {23: ("ice", "snow", "sic", "qi", "qni", "qs"), 25: ("ice", "graupel", "gic", "qi", "qni", "qg"),
        26: ("snow", "graupel", "gsc", "qs", "qns", "qg"), 28: ("ice", "hail", "hic", "qi", "qni", "qh"),
        29: ("snow", "hail", "hsc", "qs", "qns", "qh")}
_PNUM = {"qi": "qni", "qs": "qns", "qg": "qng", "qh": "qnh"}


def proc4(pid, c, g, dt):
    """One stage-S4 process of the port on the density fixture (same mode as S3, V57)."""
    o = dict(g)
    tk, rc, rl = g["tk"], g["rhocorr"], g["rhocld"]
    if pid == 21:
        o["qi"], o["qni"], o["qs"], o["qns"] = m._ice_selfcollection(c, dt, tk, rc, g["qi"], g["qni"],
                                                                     g["qs"], g["qns"])
    elif pid == 22:
        o["qns"] = m._snow_selfcollection(c, dt, tk, rc, g["qs"], g["qns"])
    elif pid in _PPC:
        cs, ps, pair, qc_, nc_, qp_ = _PPC[pid]
        o[qc_], o[nc_], o[qp_] = m._particle_particle_collection(
            c, cs, ps, pair, dt, tk, rc, g[qc_], g[nc_], g[qp_], g[_PNUM[qp_]])
    elif pid == 24:
        o["qng"] = m._graupel_selfcollection(c, dt, tk, rc, g["qg"], g["qng"])
    elif pid == 27:
        o["qg"], o["qng"], o["qh"], o["qnh"] = m._graupel_hail_conv_wet(
            c, tk, g["pres"], g["qc"], g["qr"], g["qi"], g["qs"], g["qg"], g["qng"], g["qh"], g["qnh"])
    elif pid in (30, 31):
        sp, dr = ("ice", "dep_rate_ice") if pid == 30 else ("snow", "dep_rate_snow")
        (o["qc"], o["qnc"], o["qr"], o["qnr"], o["qi"], o["qni"], o["qs"], o["qns"], o["qg"],
         o["qng"]) = m._ice_snow_riming(c, sp, dt, tk, rl, rc, g[dr], g["qc"], g["qnc"], g["qr"],
                                        g["qnr"], g["qi"], g["qni"], g["qs"], g["qns"], g["qg"], g["qng"])
    elif pid in (32, 34):
        sp, pair, q, n = ("hail", "hcr", "qh", "qnh") if pid == 32 else ("graupel", "gcr", "qg", "qng")
        (o[q], o[n], o["qc"], o["qnc"], o["qr"], o["qnr"], o["qi"], o["qni"]) = m._particle_cloud_riming(
            c, sp, pair, dt, tk, rl, rc, g[q], g[n], g["qc"], g["qnc"], g["qr"], g["qnr"], g["qi"], g["qni"])
    elif pid in (33, 35):
        sp, pair, q, n = ("hail", "hrr", "qh", "qnh") if pid == 33 else ("graupel", "grr", "qg", "qng")
        o[q], o[n], o["qr"], o["qnr"], o["qi"], o["qni"] = m._particle_rain_riming(
            c, sp, pair, dt, tk, rc, g[q], g[n], g["qr"], g["qnr"], g["qi"], g["qni"])
    elif pid == 36:
        (o["qr"], o["qnr"], o["qi"], o["qni"], o["qg"], o["qng"], o["qh"], o["qnh"]) = m._rain_freeze(
            c, dt, tk, g["qr"], g["qnr"], g["qi"], g["qni"], g["qg"], g["qng"], g["qh"], g["qnh"])
    else:
        raise ValueError(f"unknown S4 process id {pid}")
    return o


_PROC3_JIT = jax.jit(proc3, static_argnums=0)
_PROC4_JIT = jax.jit(proc4, static_argnums=0)


def run_proc3(pid, z, c, jit=True):
    g = {k[3:]: jnp.asarray(z[k]) for k in z.files if k.startswith("in_")}
    dt = jnp.asarray(float(z["dt"]))
    if pid in PROC4_NAMES:
        o = (_PROC4_JIT if jit else proc4)(pid, c, g, dt)
    else:
        o = (_PROC3_JIT if jit else proc3)(pid, c, g, dt)
    return o


def s3_coverage(fix, c):
    """Sub-branch cell counts of the S3 processes (vote V59): the port's ``_branch`` hook
    recording during an eager run on the banked inputs."""
    counts = {}

    def rec(name, mask):
        counts[name] = counts.get(name, 0) + int(np.asarray(mask).sum())
    orig, m._branch = m._branch, rec
    try:
        for pid, name in {**PROC3_NAMES, **PROC4_NAMES}.items():
            run_proc3(pid, np.load(fix / f"proc_{pid}_{name}.npz"), c, jit=False)
    finally:
        m._branch = orig
    for k in sorted(counts):
        print(f"RESULT coverage {k}: {counts[k]} cells")
    return counts


def whole_call_coverage(fix, c):
    """Sub-branch cell counts of the whole call with ice (sedimentation, set_default_n and every
    process inside the level loop), eager with ``jax.disable_jit`` so ``lax.scan`` runs level by
    level and the recorder sees concrete masks."""
    counts = {}

    def rec(name, mask):
        counts[name] = counts.get(name, 0) + int(np.asarray(mask).sum())
    orig, m._branch = m._branch, rec
    try:
        with jax.disable_jit():
            for name in ("mcrph_ice_dt30", "mcrph_ice_dt60"):
                z = np.load(fix / f"{name}.npz")
                m.icon_2mom({k[3:]: z[k] for k in z.files if k.startswith("in_")}, c,
                            jnp.asarray(float(z["dt"])), widths=m.ICON_2MOM_HARD_LIMIT)
    finally:
        m._branch = orig
    for k in sorted(counts):
        print(f"RESULT coverage whole-call {k}: {counts[k]} cells")
    return counts


S2_FILES = ("s2_coefficients", "s2_ints", "s2_gamtab", "s2_estick", "s2_phillips", "s2_dmin")


def s2_port_values():
    """Stage-S2 host-side values of the port, keyed like the banked oracle npz files."""
    gam = {f"{t}_{k}": v for t, d in t2.GAMMA_TABLES.items() for k, v in d.items()}
    est = {f"{t}_{k}": v for t, d in t2.ESTICK_TABLES.items() for k, v in d.items()}
    return {"s2_coefficients": {k: np.float64(v) for k, v in t2.COEFFICIENTS.items()},
            "s2_ints": {k: np.int64(v) for k, v in t2.INTS.items()},
            "s2_gamtab": {k: np.asarray(v, np.float64) for k, v in gam.items()},
            "s2_estick": {k: np.asarray(v, np.float64) for k, v in est.items()},
            "s2_phillips": dict(t2.PHILLIPS),
            "s2_dmin": {k: (np.asarray(v) if isinstance(v, np.ndarray) else np.float64(v))
                        for k, v in t2.DMIN_WG_GRAUPEL.items()}}


def s2_compare(fix):
    """Every oracle key compared bit for bit (float64 as uint64, float32 as uint32, int64);
    a key missing on either side, a dtype or shape difference is a failure (vote V27)."""
    port, bad = s2_port_values(), 0
    for name in S2_FILES:
        z, p = np.load(fix / f"{name}.npz"), port[name]
        miss = sorted(set(z.files) ^ set(p))
        diff = []
        for k in sorted(set(z.files) & set(p)):
            a, b = np.asarray(p[k]), np.asarray(z[k])
            u = {np.dtype(np.float64): np.uint64, np.dtype(np.float32): np.uint32,
                 np.dtype(np.int64): np.uint64}.get(b.dtype)
            if (u is None or a.dtype != b.dtype or a.shape != b.shape
                    or not np.array_equal(a.view(u), b.view(u))):
                n = int(np.sum(a != b)) if a.shape == b.shape else -1
                diff.append(f"{k}({n})")
        print(f"RESULT {name}: {len(z.files) - len(diff)}/{len(z.files)} bitwise"
              + (f" differ {diff[:20]}" if diff else "") + (f" key sets differ {miss[:20]}" if miss else ""))
        bad += len(diff) + len(miss)
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixdir")
    ap.add_argument("--libm", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.libm:
        m._exp, m._log, m._pow, m._tanh = (glibc_hook("exp", 1), glibc_hook("log", 1),
                                           glibc_hook("pow", 2), glibc_hook("tanh", 1))
    import jaxlib
    print(f"RESULT toolchain: jax {jax.__version__} jaxlib {jaxlib.__version__} python {sys.version.split()[0]} "
          f"XLA_FLAGS={__import__('os').environ.get('XLA_FLAGS', '')!r} libm_hooks={a.libm}")
    fix = Path(a.fixdir)
    need = ["coefficients", "sk_table", *MCRPH_FILES, *S2_FILES] + [
        f"proc_{i}_{n}" for i, n in enumerate(("autoconversionSB", "accretionSB", "rain_selfcollectionSB",
                                               "rain_evaporation", "ccn_activation_sk_4d", "set_default_n",
                                               "sedi_vel_rain"), 1)] + [
        f"proc_{i}_{n}" for i, n in {**PROC3_NAMES, **PROC4_NAMES}.items()]
    missing = [n for n in need if not (fix / f"{n}.npz").exists()]
    if missing:
        print(f"RESULT port-vs-oracle: MISSING fixtures {missing}")
        return MISMATCH_EXIT
    report, bad = {}, 0
    # host-side coefficients and table
    oc = np.load(fix / "coefficients.npz")
    pc = m.icon_2mom_coefficients()
    need_c = ["rain_alfa", "rain_beta", "rain_gama", "rain_gfak", "cloud_k_au", "cloud_k_sc", "ccn_ncn0",
              "ccn_lsigs", "ccn_r2", "ccn_etas", "ccn_wcb_min", "ccn_z0", "ccn_z1e", "rain_nu", "rain_mu",
              "rain_x_min", "rain_x_max", "cloud_x_min"]
    nb = [k for k in need_c if k not in pc or k not in oc.files or oc[k].dtype != np.float64
          or oc[k].shape != () or np.asarray(pc[k]).shape != () or np.asarray(pc[k]).dtype != np.float64
          or not (np.isfinite(pc[k]) and np.isfinite(oc[k]))
          or np.asarray(pc[k]).view(np.int64) != oc[k].view(np.int64)]
    print(f"RESULT coefficients: {len(need_c) - len(nb)}/{len(need_c)} bitwise" + (f" differ {nb}" if nb else ""))
    bad += len(nb)
    ot = np.load(fix / "sk_table.npz")
    lt, grids, odx = m._SK_TABLE
    tb = {"ltable": stats(lt, ot["ltable"]), "odx": stats(np.array(odx), ot["odx"]),
          **{f"x{i + 1}": stats(g, ot[f"x{i + 1}"]) for i, g in enumerate(grids)}}
    nt = sum(s["n_not_bitwise"] != 0 for s in tb.values())
    print(f"RESULT segal-khain table: {len(tb) - nt}/{len(tb)} arrays bitwise"
          + "".join(f" {k}:{s['n_not_bitwise']} max_rel {s['max_rel']:.3g} first {s['first']}"
                    for k, s in tb.items() if s["n_not_bitwise"]))
    bad += nt
    bad += s2_compare(fix)
    c = {k: jnp.asarray(v) for k, v in m.icon_2mom_constants().items()}
    for f in sorted(fix.glob("proc_*.npz")):
        z = np.load(f)
        pid = int(f.name.split("_")[1])
        if not all(np.isfinite(z[k]).all() for k in z.files):
            print(f"RESULT proc {f.stem}: FIXTURE NON-FINITE")
            bad += 1
            continue
        fixture_out = {k[4:] for k in z.files if k.startswith("out_")}
        required = PROC_REQUIRED_OUT[pid]
        missing_fixture = [f"out_{k}" for k in required if k not in fixture_out]
        if missing_fixture:
            print(f"RESULT proc {f.stem}: missing fixture outputs {missing_fixture}")
            bad += 1
            continue
        res = run_proc3(pid, z, c) if pid in PROC3_NAMES or pid in PROC4_NAMES else run_proc(pid, z, c)
        missing_port = sorted(fixture_out - res.keys())
        if missing_port:
            print(f"RESULT proc {f.stem}: missing port outputs {missing_port}")
            bad += 1
            continue
        live = sum(int((z[f"out_{k}"] != z[f"in_{k}"]).sum()) for k in required)
        print(f"RESULT liveness {f.stem}: oracle changed {live} values")
        bad += live == 0                     # a process the fixtures never trigger proves nothing
        st = {k: stats(res[k], z[f"out_{k}"]) for k in sorted(fixture_out)}
        n = sum(s["n_not_bitwise"] for s in st.values())
        report[f.name] = st
        print(f"RESULT proc {f.stem}: {'BITWISE' if n == 0 else f'{n} cells differ'}"
              + ("" if n == 0 else " " + str({k: (s['n_not_bitwise'], s['max_rel'], s['first']) for k, s in st.items() if s['n_not_bitwise']})))
        bad += n > 0
    # the hard limit (every RULE 5 width 0) is ICON's form; the default is smooth (stage S6)
    fn = {lhn: jax.jit(functools.partial(m.icon_2mom, ldass_lhn=lhn, widths=m.ICON_2MOM_HARD_LIMIT))
          for lhn in (False, True)}
    for f in (fix / f"{n}.npz" for n in MCRPH_FILES):
        z = np.load(f)
        if (float(z["dt"]) != float(f.stem.split("_dt")[1]) or z["in_tk"].size == 0
                or not all(np.isfinite(z[k]).all() for k in z.files)):
            print(f"RESULT whole call {f.stem}: FIXTURE SCHEMA (dt {float(z['dt'])}, size {z['in_tk'].size})")
            bad += 1
            continue
        st_in = {k[3:]: z[k] for k in z.files if k.startswith("in_")}
        live = sum(int((z[f"out_{k}"] != z[f"in_{k}"]).sum()) for k in OUT_MCRPH if f"in_{k}" in z.files)
        ice, lhn = "_ice" in f.stem, "_lhn" in f.stem
        prec = {k: int((z[f"out_{k}"] != 0.0).sum()) for k in ("prec_r", "prec_i", "prec_s", "prec_g", "prec_h")}
        nq = int((z["out_qrsflux"] != 0.0).sum())
        print(f"RESULT liveness {f.stem}: oracle changed {live} values; nonzero {prec}; qrsflux nonzero {nq}")
        bad += live == 0                     # a whole call that does no microphysics proves nothing
        bad += ice and min(prec.values()) == 0    # every species must sediment out of the column
        bad += lhn != (nq > 0)               # qrsflux written only on the LHN arm
        res = fn[lhn](st_in, c, float(z["dt"]))
        st = {k: stats(np.asarray(res[k]), z[f"out_{k}"]) for k in OUT_MCRPH}
        n = sum(s["n_not_bitwise"] for s in st.values())
        report[f.name] = st
        print(f"RESULT whole call {f.stem}: {'BITWISE' if n == 0 else f'{n} cells differ'}"
              + ("" if n == 0 else " " + str({k: (s['n_not_bitwise'], s['max_rel'], s['first']) for k, s in st.items() if s['n_not_bitwise']})))
        bad += n > 0
    s3_coverage(fix, c)
    whole_call_coverage(fix, c)
    if a.json:
        Path(a.json).write_text(json.dumps(report, indent=1))
    print(f"RESULT port-vs-oracle (libm={a.libm}): {'ALL BITWISE' if bad == 0 else f'{bad} checks not bitwise'}")
    return 0 if bad == 0 else MISMATCH_EXIT


if __name__ == "__main__":
    sys.exit(main())
