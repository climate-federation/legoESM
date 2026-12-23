"""RULE 4 measurement: repo helpers that could replace ICON arithmetic of the ecRad interface kernels,
run on the banked oracle inputs and compared with the banked ICON outputs.  Decides nothing: it prints
one ``RESULT reuse`` line per candidate (how many values differ, by how many ulp).

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python measure_reuse.py BANKED_DIR

Candidates (RULES.md "Search before build"):
  A  radiation/ecrad_ifs/lane.py::half_level_temperature      vs ecrad_set_thermodynamics (:253-269)
  B  NINT helpers (ifs_interface._nint, icon_turb_transfer.nint, core.smooth.smooth_round(x, 0), jnp.round)
     vs create_rdm_seed (:1187) and vs glibc lround (what gfortran's NINT calls) on tie probes
  C  microphysics/icon_effective_radius.py RRTM branch (mo_reff_main) vs reff_droplet / reff_crystal
  D  ifs_interface._weighted_band_sum, divided by cosmu0 once  vs transmissivity_in_band (:1022-1023)
  E  the Python float expression of fact_reffc                  vs the value gfortran folded
The glibc hook and the difference statistics are the AES graupel harness's, reused.
"""
import ctypes
import ctypes.util
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics.microphysics import icon_effective_radius as ire  # noqa: E402
from legoesm.atmosphere.physics.radiation.ecrad_ifs import ifs_interface as ifs  # noqa: E402
from legoesm.atmosphere.physics.radiation.ecrad_ifs import lane  # noqa: E402
from legoesm.atmosphere.physics.turbulence import icon_turb_transfer as itt  # noqa: E402
from legoesm.core.smooth import smooth_round  # noqa: E402

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "aes_compare_port", HERE.parents[1] / "aes_muphys" / "port" / "compare_port.py")
aes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(aes)
J = jnp.asarray


def report(label, got, ref):
    s = aes.stats(np.asarray(got, np.float64), np.asarray(ref, np.float64))
    print(f"RESULT reuse {label}: {s['n_not_bitwise']} of {s['n']} values differ, max {s['max_ulp']} ulp, "
          f"max rel {s['max_rel']:.3e}, nan mismatch {s['nan_mismatch']}")


def half_level_temperature(bank):
    fn = jax.jit(lane.half_level_temperature)
    for case in ("default", "reff_coupled", "thresholds"):
        z = np.load(bank / f"{case}.npz")
        hl = np.asarray(fn(J(z["in_temp"]), J(z["in_pres"]), J(z["in_pres_ifc"]), J(z["in_temp"][:, -1])))
        ref = z["out_thermodynamics_temperature_hl"]
        report(f"A lane.half_level_temperature interior [{case}]", hl[:, 1:-1], ref[:, 1:-1])
        report(f"A lane.half_level_temperature top [{case}]", hl[:, 0], ref[:, 0])


def nint(bank):
    helpers = (("ifs_interface._nint", lambda v: np.asarray(ifs._nint(J(v)), np.int64)),
               ("icon_turb_transfer.nint", lambda v: np.asarray(itt.nint(J(v))).astype(np.int64)),
               ("core.smooth.smooth_round(x, 0)", lambda v: np.asarray(smooth_round(J(v), 0)).astype(np.int64)),
               ("jnp.round", lambda v: np.asarray(jnp.round(J(v))).astype(np.int64)))
    lround = ctypes.CDLL(ctypes.util.find_library("m")).lround
    lround.restype, lround.argtypes = ctypes.c_long, [ctypes.c_double]
    half = np.nextafter(0.5, 0.0)
    probe = np.array([0.5, -0.5, 1.5, -1.5, 2.5, -2.5, half, -half, 632812.5, -632812.5, 210937.5, -210937.5,
                      0.0, 1e-300, 339292006.5, -339292007.5, 2.0 ** 30 + 0.5])
    want = np.array([lround(float(v)) for v in probe], np.int64)
    for name, fn in helpers:
        bad = probe[fn(probe) != want]
        print(f"RESULT reuse B {name} vs glibc lround on {probe.size} probes: {bad.size} differ {bad.tolist()}")
    rad2deg = 180.0 / math.pi                                  # mo_math_constants.f90:72, folded by gfortran
    for case in ("default", "reff_coupled"):
        z = np.load(bank / f"{case}.npz")
        day, hour, minute = (int(v) for v in z["set_idate"])
        x = z["in_lon"] * 108000000.0 + (z["in_lat"] * rad2deg * 100.0)
        ref = z["out_single_level_iseed"].astype(np.int64) - (hour * 60 + minute + day)
        for name, fn in helpers:
            print(f"RESULT reuse B {name} vs banked seed [{case}]: {int(np.sum(fn(x) != ref))} of {x.size} differ")


def effective_radius(bank):
    ire._exp, ire._log, ire._pow = aes.glibc_hook("exp", 1), aes.glibc_hook("log", 1), aes.glibc_hook("pow", 2)
    rd = constants.R_d_icon
    for case in ("default", "thresholds"):
        z = np.load(bank / f"{case}.npz")
        clc, pres, temp = J(z["in_clc"]), J(z["in_pres"]), J(z["in_temp"])
        w = clc > float(z["set_clc_min"])
        rho = pres / temp / rd                                   # kg m-3
        out = {}
        for h, q, rho_h in ((0, z["in_q"][..., 0], rho / jnp.where(w, clc, 1.0)), (1, z["in_q"][..., 1], rho)):
            calc = ire.icon_init_reff_calc(h, 0, 101)            # mo_reff_main RRTM parameterisation
            c = ire.icon_reff_constants(calc)
            fn = jax.jit(lambda c, w, rho_h, q, n, clc, gl, la, calc=calc: ire.icon_calculate_reff(
                calc, c, w, rho=rho_h, q=q, ncn=n, reff_in=jnp.zeros_like(q), clc=clc, fr_gl=gl, fr_land=la,
                widths=ire.ICON_REFF_HARD_LIMIT)[0])
            out[h] = np.asarray(fn(c, w, rho_h, J(q), J(z["in_acdnc"]), clc, J(z["in_land"][:, 1]),
                                   J(z["in_land"][:, 0])))
        ref = z["out_clouds_effective_radius"]
        m = np.asarray(w)
        report(f"C icon_calculate_reff RRTM liquid, cells clc > clc_min [{case}]", out[0][m], ref[..., 0][m])
        report(f"C icon_calculate_reff RRTM ice, cells clc > clc_min [{case}]", out[1][m], ref[..., 1][m])
        print(f"RESULT reuse C cells clc <= clc_min [{case}]: {int((~m).sum())}; ICON writes its lower clamps there "
              f"(liquid {np.unique(ref[..., 0][~m]).tolist()}, ice {np.unique(ref[..., 1][~m]).tolist()}); "
              "icon_calculate_reff keeps the caller's radius")


def band_sum(bank):
    for case in ("default", "thresholds"):
        z = np.load(bank / f"{case}.npz")
        mask, mu = z["in_mask"] != 0, z["in_cosmu0"]
        for j, nm in enumerate(("nir", "vis", "par")):
            nw = int(z["in_nw"][j])
            wts = (z["in_ib"][:nw, j] - 1, z["in_wgt"][:nw, j])
            s = np.asarray(ifs._weighted_band_sum(J(z["in_band"][:, :, 0].T), wts))
            got = np.divide(s, mu, out=np.zeros_like(s), where=mask)
            report(f"D _weighted_band_sum / cosmu0, trsol_{nm}_sfc, lit columns [{case}]", got[mask],
                   z[f"out_store_fluxes_trsol_{nm}_sfc"][mask])


def fact_reffc(bank):
    ref = float(np.load(bank / "default.npz")["set_fact_reffc"])
    got = (3.0e-9 / (4.0 * math.pi * 1000.0)) ** (1.0 / 3.0)     # mo_nwp_ecrad_interface.f90:202 in Python floats
    print(f"RESULT reuse E fact_reffc: Python float expression {got.hex()} banked (gfortran-folded) {ref.hex()} "
          f"equal {got == ref}")


def main():
    bank = Path(sys.argv[1])
    half_level_temperature(bank)
    nint(bank)
    band_sum(bank)
    fact_reffc(bank)
    effective_radius(bank)
    print("RESULT reuse measurement done")


if __name__ == "__main__":
    main()
