"""Compare the JAX port of ICON's hail and radar diagnostics (hard form) with the banked compiled-ICON fixtures.

    python compare_port.py FIXTURE_DIR [--mutant LABEL | --sweep | --native]

Run under XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp', x64 (compute node).  glibc's exp / log
/ tanh replace the port's hooks; --native keeps XLA's.  Every banked output array is computed by the port, eager and under
jit; equal means the same bytes, shape and dtype.  The 15 arrays of the "params" files (particle table, flux coefficients,
droplet number) are host arithmetic: the same code in both runs, and not part of --native.  The reflectivity is compared on the levels ICON computes (from kstart_moist
down); above them the port must return 0.  Exit 0 = all bitwise, 4 = a completed comparison that is not.
--mutant   the same comparison (eager only) on a deliberately changed port (control, must exit 4): ONE source span of
           icon_hail_radar_diagnostics.py, which must occur exactly once, is replaced in memory.
--sweep    every mutant of MUTANTS on the calls of its routines, eager; the unchanged source runs first in the same way and must
           be bitwise.  CAUGHT = finite numbers that differ from ICON's; a crash or a NaN is an error, not a catch.  Exit 0
           = all caught.
--native   the module as it is, without glibc's functions and without a condition on XLA_FLAGS: the largest relative
           difference from ICON, which must stay below NATIVE_RTOL (the standard deviation of the hail diameters: relative to
           the largest of them, because XLA's x * (1/5) for x / 5 leaves a round-off spread between equal diameters).  Exempt
           are the N_TIES echo tops whose echo is exactly at the threshold on one of the two interpolation levels, where the
           last bit of exp and log chooses ICON's arm: each must be the result of one of the two arms.
Verdict lines start with RESULT."""
import argparse
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
import types
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from legoesm.atmosphere.physics.microphysics import (  # noqa: E402
    _icon_2mom,
    icon_hail_radar_diagnostics,
    icon_radar_reflectivity,
)
from legoesm.atmosphere.physics.microphysics import _icon_2mom_tables as tables  # noqa: E402
from legoesm.atmosphere.physics.microphysics._icon_2mom_setup_ext import setup_diag_coeffs  # noqa: E402

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("nwp_radar_reflectivity_compare_port",
                                               HERE.parents[1] / "nwp_radar_reflectivity/port/compare_port.py")
radar = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(radar)        # glibc hooks, two-moment coefficients and byte comparison of the reflectivity port

MISMATCH_EXIT = 4
N_FILES, N_CALLS, N_ARRAYS = 28, 126, 152
NATIVE_RTOL = 1.0e-12
N_TIES, TIE_RTOL = 12, 1.0e-14         # an echo "at" a threshold is within this of it, relative
TRACERS = ("qv", "qc", "qi", "qr", "qs", "qg", "qh", "qgl", "qhl", "qni", "qnr", "qns", "qng", "qnh", "qnc")   # ICON's 1-15
SPECIES = {"cloud": ("qc", "qnc"), "rain": ("qr", "qnr"), "ice": ("qi", "qni"), "snow": ("qs", "qns"),
           "graupel": ("qg", "qng"), "hail": ("qh", "qnh")}
PART_FIELDS = ("nu", "mu", "x_min", "x_max", "a_geo", "b_geo", "a_vel", "b_vel")
ECHO = ("echotop", "echotopinm")
HARD = icon_hail_radar_diagnostics.ICON_HAIL_RADAR_HARD_LIMIT     # the smooth default is not ICON

# label: (entries of meta.json that can see it, what changes, source span, replacement)
MUTANTS = {
    # water
    "sum_upwards": (("twater", "tcond_max"), "column sums from the surface up", "_fold(jnp.add, jnp.zeros_like(x[..., 0]), x)", "_fold(jnp.add, jnp.zeros_like(x[..., 0]), x[..., ::-1])"),
    "twater_start": (("twater",), "condensates from the upper of the two start levels", "max(kstart_moist, kstart)) + qv", "min(kstart_moist, kstart)) + qv"),
    "twater_list_order": (("twater",), "condensates added in reverse order", "_add(0.0, *condensates)", "_add(0.0, *condensates[::-1])"),
    "twater_product": (("twater",), "(rho q) dz -> rho (q dz)", "(rho * q * dz)[", "(rho * (q * dz))["),
    "q_sedim_start": (("q_sedim",), "one level less", "_add(qr, qs, qg, qh), kstart_moist)", "_add(qr, qs, qg, qh), kstart_moist + 1)"),
    "q_sedim_order": (("q_sedim",), "hail before graupel and snow", "_add(qr, qs, qg, qh)", "_add(qr, qh, qg, qs)"),
    "tcond_start": (("tcond_max",), "one level less", "* dz)[..., kstart_moist:]", "* dz).at[..., kstart_moist].set(0.0)[..., kstart_moist:]"),
    "tcond_order": (("tcond_max",), "snow before cloud ice", "_add(qc + qr, qi, qs, qg, qh)", "_add(qc + qr, qs, qi, qg, qh)"),
    "tcond_strict": (("tcond_max",), "T <= -> <", "<= _T_COLD", "< _T_COLD"),
    "tcond_literal": (("tcond_max",), "263.15 in double precision", "float(np.float32(263.15))", "263.15"),
    "tcond_stored": (("tcond_max",), "stored maximum ignored", "_larger(sw, tcond_max, _ordered_sum(layer))", "_ordered_sum(layer)"),
    "tcond10_stored": (("tcond_max",), "MAX -> MIN with the stored value", "_larger(sw, tcond10_max, _ordered_sum(if_(cold, layer, 0.0)))",
                       "-_larger(sw, -tcond10_max, -_ordered_sum(if_(cold, layer, 0.0)))"),
    # reflectivity and its products
    "aerosol_scheme_1": (("dbz3d",), "scheme 1 ignores icpl_aero_gscp 3", "{1: (1, 2, 3), 2", "{1: (1, 2), 2"),
    "aerosol_scheme_2": (("dbz3d",), "scheme 2 reads icpl_aero_gscp 3", "2: (1, 2), 3", "2: (1, 2, 3), 3"),
    "aerosol_scheme_3": (("dbz3d",), "scheme 3 ignores icpl_aero_gscp 3", "3: (1, 2, 3)}", "3: (1, 2)}"),
    "aerosol_3d": (("dbz3d",), "the surface number for icpl_aero_gscp 2", "igscpaer=icpl_aero_gscp", "igscpaer=1"),
    "liquid_scheme": (("dbz3d",), "liquid on graupel and hail in scheme 4, not 7", "_LIQUID_ON_ICE = 7", "_LIQUID_ON_ICE = 4"),
    "dbz3d_start": (("dbz3d",), "one level less", "return _from_level(z, kstart_moist)", "return _from_level(z, kstart_moist + 1)"),
    "dbzcmax_start": (("dbzcmax",), "one level less", "dbz3d_lin[..., kstart_moist:], -jnp", "dbz3d_lin[..., kstart_moist + 1:], -jnp"),
    "dbz850_level": (("dbz850",), "one level higher", "_at(dbz3d_lin, k850)", "_at(dbz3d_lin, jnp.maximum(k850 - 1, 0))"),
    "dbzlmx_low": (("dbzlmx",), "lower bound exclusive", "(z_agl_low <= z_agl)", "(z_agl_low < z_agl)"),
    "dbzlmx_up": (("dbzlmx",), "upper bound exclusive", "(z_agl <= z_agl_up)", "(z_agl < z_agl_up)"),
    "dbzlmx_start": (("dbzlmx",), "one level less", "dbz3d_lin, 0.0), kstart_moist)", "dbz3d_lin, 0.0), kstart_moist + 1)"),
    "dbzlmx_ground": (("dbzlmx",), "height above the second lowest half level", "z_ifc[..., -1:]", "z_ifc[..., -2:-1]"),
    "echo_start": (ECHO, "search one level lower", "max(kstart_moist, 1)", "max(kstart_moist + 1, 1)"),
    "echo_strict": (ECHO, "Z >= threshold -> >", "_at_least(sw, dbz3d_lin, threshold)", "dbz3d_lin > threshold"),
    "echo_rate_pow": (ECHO, "exp(p log Z) -> Z**p", "_exp(power * _log(z + eps))", "(z + eps) ** power"),
    "echo_threshold_exp": (ECHO, "threshold**p -> exp(p log(threshold))", "(threshold + eps) ** _RATE_EXPONENT",
                           "__import__('math').exp(_RATE_EXPONENT * __import__('math').log(threshold + eps))"),
    "echo_exponent": (ECHO, "0.66666 -> 0.666666", "_RATE_EXPONENT = 0.66666\n", "_RATE_EXPONENT = 0.666666\n"),
    "echo_low_test": (ECHO, "no second test of the lower level", " & (low >= rate)", ""),
    "echo_high_test": (ECHO, "no test of the upper level", " & (high < rate)", ""),
    "echo_else": (ECHO, "ELSE arm: the level itself, not the one above", "back(inner), x_high)", "back(inner), x_low)"),
    "echo_quotient": (ECHO, "(a / b) c -> (a c) / b", "(to(x_high) - to(x_low)) / jnp.where(divide, high - low, 1.0) * jnp.where(divide, rate - low, 0.0)",
                      "(to(x_high) - to(x_low)) * jnp.where(divide, rate - low, 0.0) / jnp.where(divide, high - low, 1.0)"),
    "echotop_linear": (("echotop",), "linear in pressure, not in its logarithm", "kstart_moist, _log, _exp)", "kstart_moist)"),
    "echotop_missing": (("echotop",), "stored value < 0 -> <= 0", "echotop_p < 0.0", "echotop_p <= 0.0"),
    "echotop_stored": (("echotop",), "MIN -> MAX with the stored value", "-_larger(sw, -echotop_p, -top)", "_larger(sw, echotop_p, top)"),
    "echotopinm_stored": (("echotopinm",), "MAX -> MIN with the stored value", "_larger(sw, echotop_z, top)", "-_larger(sw, -echotop_z, -top)"),
    # hail
    "hail_mean": (("hailstats",), "sum / 5 -> sum of fifths", "_ordered_sum(dhail) / n", "_ordered_sum(dhail / n)"),
    "hail_sample": (("hailstats",), "sample -> population deviation", "/ (n - 1))", "/ n)"),
    "dmean_start": (("dmean",), "one level less", "_mean_diameter(particle, q, n, config), kstart_moist)", "_mean_diameter(particle, q, n, config), kstart_moist + 1)"),
    "mass_min": (("dmean", "dmhail", "demaxhail"), "smallest mean mass doubled", "particle_meanmass(particle, q, n,",
                 "particle_meanmass({**particle, 'x_min': 2.0 * particle['x_min']}, q, n,"),
    "mass_max": (("dmean", "dmhail", "demaxhail"), "largest mean mass doubled", "particle_meanmass(particle, q, n,",
                 "particle_meanmass({**particle, 'x_max': 2.0 * particle['x_max']}, q, n,"),
    "dmhail_level": (("dmhail", "demaxhail"), "one level higher", "_mean_diameter(hail, q_hail[..., -1], n_hail[..., -1],", "_mean_diameter(hail, q_hail[..., -2], n_hail[..., -2],"),
    "demax_rate": (("demaxhail",), "hail rate >= -> >", "_at_least(sw, hail_gsp_rate, config.prhthresh)", "(hail_gsp_rate > config.prhthresh)"),
    "demax_number": (("demaxhail",), "number density >= -> >", "_at_least(sw, rho[..., -1] * n_hail[..., -1], config.qnhthresh)", "(rho[..., -1] * n_hail[..., -1] > config.qnhthresh)"),
    "demax_kef": (("demaxhail",), "energy flux >= -> >", "_at_least(sw, kef_hail_s, config.kefthresh)", "(kef_hail_s > config.kefthresh)"),
    "demax_density": (("demaxhail",), "number per kg, not per m^3", "rho[..., -1] * n_hail[..., -1]", "n_hail[..., -1]"),
    "kef_exponent": (("kef",), "(3 b) log x -> 3 (b log x)", "3.0 * b * log_x", "3.0 * (b * log_x)"),
    "kef_wind_level": (("kef",), "u, v one level lower", "_K_WIND = -3", "_K_WIND = -2"),
    "kef_w_level": (("kef",), "w one half level lower", "_K_W = -6", "_K_W = -5"),
    "kef_downdraught": (("kef",), "a downdraught slows the hail", "- _TUNE_V_V * down", "+ _TUNE_V_V * down"),
    "kef_updraught": (("kef",), "MIN(w, 0) -> MAX(w, 0)", "fmin_gf10(0.0, w)", "fmax_gf10(0.0, w)"),
    "kef_square": (("kef",), "((a a) c1) q -> (a (a c1)) q", "a * a * moments[\"coeff_v1_kef_hail\"]", "a * (a * moments[\"coeff_v1_kef_hail\"])"),
    "kef_cube": (("kef",), "half of the cubic term", "a * (a * a) * 0.5", "a * (a * a) * 0.25"),
}


def use_glibc(mod):
    radar.use_glibc(icon_radar_reflectivity)          # and the snow intercept and rain shape it calls
    exp, log = icon_radar_reflectivity._exp, icon_radar_reflectivity._log
    mod._exp, mod._log, _icon_2mom._exp, _icon_2mom._log = exp, log, exp, log


def particles(init):
    """The particle table of a two-moment set: ICON's defaults plus the namelist overrides."""
    return tables.init_2mom_scheme(init["gscp"], {k: float(v) for k, v in re.findall(r"cfg%(\w+)=(\S+)", init["nml"])})


def reflectivity_constants(mod, init):
    """One-moment sets: the scheme's configuration with ICON's mu_rain = 0; two-moment sets: the run's coefficients."""
    one = init["gscp"] <= 3
    return mod.icon_dbz3d_lin_constants(init["gscp"], radar.CONFIGS[init["gscp"]](tune_mu_rain=0.0) if one else radar.setup_2mom(init)[0])


def port_params(mod, init):
    if init["gscp"] <= 3:
        return dict(params__cloud_num=np.array([reflectivity_constants(mod, init)["cloud_num"]]))
    p = particles(init)
    kef = setup_diag_coeffs(p["hail"])
    return dict(params__part=np.array([[p[sp][f] for sp in SPECIES] for f in PART_FIELDS]),
                params__kef_coeff=np.array([kef[f"coeff_v{i}_kef_hail"] for i in (3, 2, 1)]))


def port_call(mod, init, call, widths=HARD):
    """The port's counterpart of one compiled call: a function of (banked input arrays, reflectivity constants) that
    returns ICON's outputs by name.  ICON's switches and 1-based level numbers are translated here."""
    config = mod.IconHailRadarConfig(**widths, **call["arg"] if call["entry"] == "demaxhail" else {})
    entry, s, arg, old = call["entry"], call["state"], call["arg"], call["old"]
    top = s["kmoist"] - 1
    have = dict(qi=s["has_qi"], qs=s["has_qs"], qg=s["graupel"], qh=s["twomom"])
    hail = particles(init)["hail"] if init["gscp"] > 3 else None

    def q(a, name):
        return a["tracer"][..., TRACERS.index(name)]

    def ice(a, *names):
        return {n: q(a, n) if have[n] else None for n in names}

    def surface_hail(a):
        return dict(q_hail=q(a, "qh"), n_hail=q(a, "qnh"))

    def tcond_max(a, c):
        got = mod.icon_compute_field_tcond_max(rho=a["rho"], dz=a["dz"], temp=a["temp"], qc=q(a, "qc"), qr=q(a, "qr"), kstart_moist=top, config=config,
                                               **ice(a, *have), **{k: a[old[k]] if arg[want] else None
                                                                   for k, want in (("tcond_max", "want"), ("tcond10_max", "want10"))})
        if [x is None for x in got] != [not arg[want] for want in ("want", "want10")]:
            raise SystemExit(f"{call['label']}: None for a wanted maximum, or a value for one that is not")
        # not wanted: the port returns None, ICON leaves the stored value
        return {k: a[old[k]] if x is None else x for k, x in zip(("tcond_max", "tcond10_max"), got)}

    def dbz3d(a, c):
        if init["gscp"] <= 3:
            fields = dict(q_cloud="qc", q_rain="qr", q_ice="qi", q_snow="qs") | (dict(q_graupel="qg") if init["gscp"] == 2 else {})
            more = dict(cloud_num=a["cloud_num"], acdnc=a["acdnc"], icpl_aero_gscp=s["icpl"])
        else:                                        # the liquid on graupel and hail is offered to every scheme: only 7 may use it
            fields = {f"{kind}_{sp}": names[i] for sp, names in SPECIES.items() for i, kind in enumerate("qn")}
            fields.update(ql_graupel="qgl", ql_hail="qhl")
            more = dict(luse_mu_dm_rain=bool(s["mu_dm"]))
        hard = icon_radar_reflectivity.IconRadarReflectivityConfig(**icon_radar_reflectivity.ICON_RADAR_REFLECTIVITY_HARD_LIMIT)
        return dict(z=mod.icon_compute_field_dbz3d_lin(c, inwp_gscp=init["gscp"], t=a["temp"], rho=a["rho"], kstart_moist=top, config=hard,
                                                       **{k: q(a, n) for k, n in fields.items()}, **more))

    if entry == "kef":
        config = config._replace(lwindeffect=bool(arg["lwindeffect"]))
    return {
        "twater": lambda a, c: dict(twater=mod.icon_compute_field_twater(
            rho=a["rho"], dz=a["dz"], qv=q(a, "qv"), condensates=[a["tracer"][..., i - 1] for i in arg["list"]],
            kstart=max(arg["slev"], 1) - 1, kstart_moist=top)),
        "q_sedim": lambda a, c: dict(q_sedim=mod.icon_compute_field_q_sedim(qr=q(a, "qr"), kstart_moist=top, **ice(a, "qs", "qg", "qh"))),
        "tcond_max": tcond_max,
        "dbz3d": dbz3d,
        "dbzcmax": lambda a, c: dict(dbz_cmax=mod.icon_compute_field_dbzcmax(a["z"], top, config)),
        "dbz850": lambda a, c: dict(dbz_850=mod.icon_compute_field_dbz850(a["z"], a["k850"] - 1)),
        "dbzlmx": lambda a, c: dict(dbzlmx=mod.icon_compute_field_dbzlmx(a["z"], a["z_mc"], a["z_ifc"], arg["z_low"], arg["z_up"], top, config)),
        "echotop": lambda a, c: dict(echotop_p=mod.icon_compute_field_echotop(
            a["z"], a["pres"], a[old["echotop_p"]], tuple(s["thresh"]), top, config)),
        "echotopinm": lambda a, c: dict(echotop_z=mod.icon_compute_field_echotopinm(
            a["z"], a["z_mc"], a[old["echotop_z"]], tuple(s["thresh"]), top, config)),
        "hailstats": lambda a, c: dict(zip(("dhail_mx", "dhail_av", "dhail_sd"), mod.icon_compute_hail_statistics(a["dhail"], config))),
        "dmean": lambda a, c: dict(dm=mod.icon_compute_field_dmean_2mom(
            particles(init)[arg["name"]], *(q(a, n) for n in SPECIES[arg["name"]]), top, config)),
        "dmhail": lambda a, c: dict(dmean=mod.icon_compute_field_dmhail_2mom_surf(hail, **surface_hail(a), config=config)),
        "demaxhail": lambda a, c: dict(demax=mod.icon_compute_field_demaxhail_2mom_surf(
            hail, **surface_hail(a), rho=a["rho"], hail_gsp_rate=a["hail_rate"], kef_hail_s=a["kef_in"], config=config)),
        "kef": lambda a, c: dict(kef=mod.icon_compute_field_kef_2mom_surf(
            hail, **surface_hail(a), u=a["u"], v=a["v"], w=a["w"], config=config)),
    }[entry]


def run_call(mod, init, call, z, jit, widths=HARD):
    """The port's outputs of one call as numpy arrays, keyed as in the bank."""
    fn = port_call(mod, init, call, widths)
    c = reflectivity_constants(mod, init) if call["entry"] == "dbz3d" else {}
    a = {k[3:]: jax.numpy.asarray(v) for k, v in z.items() if k.startswith("in_")}
    got = {f"{call['label']}__{k}": np.asarray(v) for k, v in (jax.jit(fn) if jit else fn)(a, c).items()}
    return got


def pairs(call, got, z):
    """(name, port, ICON) of one call; the reflectivity on the levels ICON computes, after the check of the others."""
    for k, x in got.items():
        ref = z[f"out_{k}"]
        if call["entry"] == "dbz3d":
            top = call["state"]["kmoist"] - 1
            if x.shape != ref.shape or x[:, :top].any():
                raise SystemExit(f"{k}: shape {x.shape} against {ref.shape}, or an echo above kstart_moist")
            x, ref = x[:, top:], ref[:, top:]
        yield k, x, ref


def load(fdir):
    """{file: (arrays, meta entry)}; files, calls and arrays must be complete."""
    meta = json.loads((fdir / "meta.json").read_text())
    if sorted(meta) != sorted(p.stem for p in fdir.glob("*.npz")):
        raise SystemExit("meta.json and the .npz files do not describe the same fixtures")
    bank = {}
    for name, m in meta.items():
        with np.load(fdir / f"{name}.npz") as f:
            bank[name] = (dict(f), m)
    size = (len(bank), sum(len(m["calls"]) for _, m in bank.values()), sum(k.startswith("out_") for z, _ in bank.values() for k in z))
    if size != (N_FILES, N_CALLS, N_ARRAYS):
        raise SystemExit(f"incomplete bank: files, calls, arrays = {size}, expected {(N_FILES, N_CALLS, N_ARRAYS)}")
    return bank


def compare_all(bank, mod, mutant):
    total = {}
    for mode in ("eager",) if mutant else ("eager", "jit"):
        n = bad = 0
        for name, (z, m) in bank.items():
            found = [(k, x, z[f"out_{k}"]) for k, x in port_params(mod, m["init"]).items()] if name.endswith("_params") else []
            for call in m["calls"]:
                found += pairs(call, run_call(mod, m["init"], call, z, mode == "jit"), z)
            if sorted(k for k, *_ in found) != sorted(k[4:] for k in z if k.startswith("out_")):
                raise SystemExit(f"{name}: the port did not compute every banked output")
            lines = [f"{k} {radar.aes.stats(x, ref) if x.shape == ref.shape else (x.shape, ref.shape)}" for k, x, ref in found if radar.differs(x, ref)]
            n, bad = n + len(found), bad + len(lines)
            print(f"RESULT {name} {mode}: {'BITWISE' if not lines else 'DIFF ' + '; '.join(lines)} ({len(found)} arrays)", flush=True)
        total[mode] = f"{n - bad}/{n}"
    ok = all(v == f"{N_ARRAYS}/{N_ARRAYS}" for v in total.values())
    print(f"RESULT port-vs-oracle (hard form, mutant={mutant!r}): {len(bank)} files, {N_CALLS} calls, arrays bitwise: "
          + ", ".join(f"{k} {v}" for k, v in total.items()) + f" -> {'ALL BITWISE' if ok else 'NOT ALL BITWISE'}")
    return 0 if ok else MISMATCH_EXIT


def tie_results(call, z):
    """(mask of the echo tops that rest on the last bit, results of the two arms there), each ``[column, threshold]``.

    ``low`` = the highest level that reaches the threshold, ``high`` = the level above.  With the echo at the threshold on
    ``low`` the interpolation ends there, on ``high`` it ends at ``high``; the ELSE arm always returns ``high``."""
    s, echo = call["state"], z["in_z"]
    pressure = call["entry"] == "echotop"
    x, (old,) = z["in_pres" if pressure else "in_z_mc"], call["old"].values()
    stored, first = z[f"in_{old}"], max(s["kmoist"] - 1, 1)
    mask, arms = np.zeros(stored.shape, bool), np.zeros((2, *stored.shape))
    for j, dbz in enumerate(s["thresh"]):
        threshold = 10.0 ** (0.1 * dbz)
        for i, column in enumerate(echo):
            reached = np.flatnonzero(column[first:] >= threshold)
            if reached.size:
                low = first + reached[0]
                near = np.abs(column[[low, low - 1]] / threshold - 1.0) <= TIE_RTOL
                mask[i, j] = near.any()
                tops = x[i, low if near[0] else low - 1], x[i, low - 1]
                arms[:, i, j] = ([t if stored[i, j] < 0.0 else min(stored[i, j], t) for t in tops] if pressure
                                 else [max(stored[i, j], t) for t in tops])
    return mask, arms


def compare_native(bank, mod):
    worst, n, ties, bad = {}, 0, 0, []
    for name, (z, m) in bank.items():
        for call in m["calls"]:
            for k, x, ref in pairs(call, run_call(mod, m["init"], call, z, True), z):
                use = np.ones(ref.shape, bool)
                if call["entry"] in ECHO:
                    mask, arms = tie_results(call, z)
                    use, ties = ~mask, ties + int(mask.sum())
                    if not np.isclose(x, arms, rtol=NATIVE_RTOL, atol=0.0).any(axis=0)[mask].all():
                        bad.append(f"{name}/{k}: a tie is neither arm")
                scale = np.abs(z[f"out_{call['label']}__dhail_mx"] if k.endswith("dhail_sd") else ref)
                off, on = np.abs(x - ref), use & (scale > 0.0)
                rel = float(np.max(off[on] / scale[on], initial=0.0))
                n += int(use.sum())
                if not (off <= NATIVE_RTOL * scale)[use].all():      # NaN fails too; where ICON has 0 the port must have 0
                    bad.append(f"{name}/{k}: {rel:.2e}")
                if rel >= worst.get(call["entry"], (0.0, ""))[0]:
                    worst[call["entry"]] = (rel, f"{name}/{k}")
    if ties != N_TIES:
        bad.append(f"{ties} ties, not {N_TIES}")
    print(f"RESULT native exp / log vs oracle: {n} numbers and {ties} ties, largest relative difference "
          + ", ".join(f"{k} {w[0]:.1e} ({w[1]})" for k, w in worst.items()) + f" -> {'WITHIN' if not bad else f'NOT WITHIN {bad}'} {NATIVE_RTOL:.0e}")
    return MISMATCH_EXIT if bad else 0


def mutate(label):
    """The port's source, with the one span of mutant ``label`` changed ("" = unchanged), as a module with glibc hooks."""
    src = Path(icon_hail_radar_diagnostics.__file__).read_text()
    if label:
        _, _, old, new = MUTANTS[label]
        if src.count(old) != 1:
            raise SystemExit(f"mutant {label}: the span occurs {src.count(old)} times, not once")
        src = src.replace(old, new)
    mod = types.ModuleType(label or "unchanged")
    exec(compile(src, f"<{label or 'unchanged'}>", "exec"), mod.__dict__)  # noqa: S102 (own source, one span changed)
    use_glibc(mod)
    return mod


def mutant_sweep(bank):
    def caught_by(mod, entries):
        hits = []
        for name, (z, m) in bank.items():
            for call in m["calls"]:
                if call["entry"] not in entries:
                    continue
                for k, x, ref in pairs(call, run_call(mod, m["init"], call, z, False), z):
                    if not np.isfinite(x).all():
                        raise SystemExit(f"{mod.__name__} on {name}/{k}: not finite, which proves nothing")
                    if radar.differs(x, ref):
                        hits.append((f"{name}/{k}", int((x != ref).sum()), ref.size))
        return hits
    base = caught_by(mutate(""), {e for m in MUTANTS.values() for e in m[0]})
    print(f"RESULT mutant control, unchanged source, eager: {'BITWISE' if not base else f'DIFF {base}'}", flush=True)
    missed = []
    for label, (entries, what, _, _) in MUTANTS.items():
        hits = caught_by(mutate(label), entries)
        missed += [] if hits else [label]
        print(f"RESULT mutant {label} ({what}): " + (f"CAUGHT in {len(hits)} arrays, e.g. {hits[0][0]}: {hits[0][1]} of {hits[0][2]} numbers"
                                                     if hits else "NOT CAUGHT"), flush=True)
    print(f"RESULT mutants: {len(MUTANTS) - len(missed)}/{len(MUTANTS)} caught; not caught: {missed or 'none'}")
    return MISMATCH_EXIT if base or missed else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fixture_dir", type=Path)
    ap.add_argument("--mutant", choices=list(MUTANTS), default="")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--native", action="store_true")
    a = ap.parse_args()
    root = HERE.parents[3]
    if root not in Path(icon_hail_radar_diagnostics.__file__).resolve().parents:
        raise SystemExit(f"the port was found outside this worktree: {icon_hail_radar_diagnostics.__file__}")
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} node {platform.node()}")
    bank = load(a.fixture_dir)
    if a.native:
        return compare_native(bank, icon_hail_radar_diagnostics)
    if a.sweep:
        return mutant_sweep(bank)
    return compare_all(bank, mutate(a.mutant), a.mutant)


if __name__ == "__main__":
    sys.exit(main())
