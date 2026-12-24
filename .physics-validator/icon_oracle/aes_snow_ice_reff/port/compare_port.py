"""Compare the JAX port of ICON's mo_snow_ice_reff (microphysics/icon_aes_ice_reff.py) with
the banked compiled-oracle fixtures.

    python compare_port.py FIXTURE_DIR [--libm] [--mutant NAME]

--libm     swap the port's ``_pow`` hook and the graupel port's ``_exp`` hook (ice_number)
           for glibc's (host callbacks); run with
           XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' and x64.
--mutant   a deliberately broken port, one site each (vote B10); the run must then end
           NOT ALL BITWISE with exit status 4:
           eps64   the literal 1.0e-8 as a double (ICON's is single precision, rule S1)
           premul  83.8e-6 pre-multiplied instead of (83.8 * x) * 1.0e-6 (rule S6)
           powexp  x**b as exp(b*log(x)) instead of pow (rule S4)

Compared (vote B9): ``ice_reff_moss``, ``ice_x`` and the reused helper ``ice_number`` on the
five temp / rho / q cases.  The Fu-needle and snow arrays, the cases of kind "x" and
coeff.npz belong to routines that are not ported (vote D1); they are listed, not compared.

Bitwise = identical bytes, sign of zero included, no exemption -- except in the case
``subnormal`` (vote B8): XLA's CPU backend treats subnormal numbers as zero, so a cell is
left out of the verdict iff a quantity of that routine's own chain is subnormal in IEEE
arithmetic (Moss: q, 1000 q, 1000 q rho, recomputed here in numpy; ice_x: q or the banked
ice_x).  Those cells are counted, and what the port returns there is printed.
The glibc hook and the difference statistics are the AES graupel harness's, reused.
Verdict lines start with RESULT."""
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

from legoesm.atmosphere.physics.microphysics import icon_aes_ice_reff as air  # noqa: E402
from legoesm.atmosphere.physics.microphysics.icon_switches import Switches  # noqa: E402

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "aes_compare_port", HERE.parents[1] / "aes_muphys" / "port" / "compare_port.py")
aes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(aes)
glibc_hook, stats, ag = aes.glibc_hook, aes.stats, aes.ag

MISMATCH_EXIT = 4   # a completed comparison that is not bitwise; a crash exits 1
PORTED = ("ice_reff_moss", "ice_x", "ice_number")
NOT_PORTED = ("ice_reff_funeedles", "snow_x", "snow_reff_funeedles", "snow_number", "snow_lambda")
CASES = ("grid", "random", "thresholds", "eps_observable", "subnormal")   # the temp / rho / q cases
EXEMPT_CASE = "subnormal"
MUTANTS = ("eps64", "premul", "powexp")


def subnormal(x):
    x = np.asarray(x, np.float64)
    return (x != 0.0) & (np.abs(x) < np.finfo(np.float64).tiny)


def exempt_masks(z, consts, counts):
    """Vote B8 (case ``subnormal`` only).  The counts the fixture writer banked must be
    reproduced, so the masks see the subnormals the oracle run saw."""
    q, rho = z["in_q"], z["in_rho"]
    k = consts["moss_g_per_kg"] * q
    iwc = k * rho
    seen = dict(q=int(subnormal(q).sum()), iwc_recomputed=int(subnormal(iwc).sum()),
                ice_x=int(subnormal(z["out_ice_x"]).sum()))
    want = {n: counts.get(n, 0) for n in seen}
    if seen != want or not seen["q"]:
        raise SystemExit(f"subnormal counts {seen} differ from the banked meta.json {want}")
    return dict(ice_reff_moss=subnormal(q) | subnormal(k) | subnormal(iwc),
                ice_x=subnormal(q) | subnormal(z["out_ice_x"]),
                ice_number=np.zeros(q.shape, bool))


HARD = air.IconAesSnowIceReffConfig(**air.ICON_AES_SNOW_ICE_REFF_HARD_LIMIT)


def kernel(c, temp, rho, q):
    return dict(ice_reff_moss=air.icon_aes_ice_reff_moss(c, rho, q, HARD),
                ice_x=air.icon_aes_ice_x(c, temp, rho, q, HARD),
                ice_number=ag.ice_number(Switches(air.ICON_AES_SNOW_ICE_REFF_HARD_LIMIT), c, temp, rho))


def apply_mutant(name, consts):
    if name == "eps64":
        consts["reff_eps"] = 1.0e-8
    elif name == "premul":
        consts["moss_a_um"], consts["moss_um_to_m"] = 83.8e-6, 1.0
    elif name == "powexp":
        e, lg = glibc_hook("exp", 1), glibc_hook("log", 1)
        air._pow = lambda x, y: e(y * lg(x))
    elif name:
        raise ValueError(f"unknown mutant {name!r}")


def bits_equal(a, b):
    return np.asarray(a, np.float64).view(np.int64) == np.asarray(b, np.float64).view(np.int64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture_dir")
    ap.add_argument("--libm", action="store_true")
    ap.add_argument("--mutant", default="", choices=("",) + MUTANTS)
    a = ap.parse_args()
    fdir = Path(a.fixture_dir)
    meta = json.loads((fdir / "meta.json").read_text())["cases"]
    consts = air.icon_aes_ice_reff_constants()
    # numpy masks first, before any XLA code has run in this process
    zsub = np.load(fdir / f"{EXEMPT_CASE}.npz")
    exempt = exempt_masks(zsub, consts, meta[EXEMPT_CASE]["subnormal_counts"])
    if a.libm:
        air._pow, ag._exp = glibc_hook("pow", 2), glibc_hook("exp", 1)
    apply_mutant(a.mutant, consts)
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} "
          f"libm={a.libm} mutant={a.mutant!r} node {platform.node()}")
    fn = jax.jit(kernel)
    all_ok, compared, n_arrays, n_values, n_exempt = True, [], 0, 0, 0
    for name, m in meta.items():
        if m["kind"] != "trq":
            print(f"  not compared, {name}: inputs of the Fu-needle radius functions, not ported (vote D1)")
            continue
        z = np.load(fdir / f"{name}.npz")
        if name != EXEMPT_CASE and m["subnormal_counts"]:
            raise SystemExit(f"{name}: subnormal values outside the case {EXEMPT_CASE!r}: {m['subnormal_counts']}")
        out = {k: np.asarray(v) for k, v in fn(consts, z["in_temp"], z["in_rho"], z["in_q"]).items()}
        ok, bad, notes, case_exempt = True, {}, [], 0
        for k in PORTED:
            ref = z[f"out_{k}"]
            if out[k].shape != ref.shape or out[k].dtype != ref.dtype:
                raise AssertionError(f"{name} {k}: port {out[k].shape} {out[k].dtype} vs oracle {ref.shape} {ref.dtype}")
            ex = exempt[k] if name == EXEMPT_CASE else np.zeros(ref.shape, bool)
            r = stats(out[k][~ex], ref[~ex])
            n_arrays, n_values, case_exempt = n_arrays + 1, n_values + r["n"], case_exempt + int(ex.sum())
            if r["n_not_bitwise"]:
                ok, bad[k] = False, (r["n_not_bitwise"], r["max_ulp"], r["max_rel"])
            if ex.any():
                same = bits_equal(out[k][ex], ref[ex])
                vals = sorted({float(v) for v in out[k][ex][~same]})
                notes.append(f"{k}: {int(ex.sum())} exempt cells (subnormal chain, vote B8), port == oracle in "
                             f"{int(same.sum())}; in the other {int((~same).sum())} the port returns {vals} where "
                             f"the oracle has {float(np.abs(ref[ex][~same]).min()) if (~same).any() else 0.0:.3e} "
                             f".. {float(np.abs(ref[ex][~same]).max()) if (~same).any() else 0.0:.3e}")
        compared.append(name)
        all_ok &= ok
        n_exempt += case_exempt
        n = z["in_q"].size
        tail = f", {case_exempt} of {len(PORTED) * n} values exempt (subnormal chain, vote B8)" if case_exempt else ""
        print(f"RESULT {name}: " + (f"BITWISE {len(PORTED)}/{len(PORTED)} arrays, {n} points" if ok
                                    else f"DIFF {json.dumps(bad)} (cells, max ulp, max rel) of {n} points") + tail)
        for line in notes:
            print(f"    {line}")
    if compared != list(CASES):
        raise SystemExit(f"expected the cases {CASES}, compared {compared}")
    print(f"  not compared, in those cases: {', '.join(NOT_PORTED)} (routines not ported, vote D1); coeff.npz (same)")
    print(f"RESULT port-vs-oracle (hard, libm={a.libm}, mutant={a.mutant!r}): {len(compared)} cases, {n_arrays} arrays of "
          f"ported routines, {n_values} values compared, {n_exempt} exempt (subnormal chain): "
          f"{'ALL BITWISE' if all_ok else 'NOT ALL BITWISE'}")
    return 0 if all_ok else MISMATCH_EXIT


if __name__ == "__main__":
    raise SystemExit(main())
