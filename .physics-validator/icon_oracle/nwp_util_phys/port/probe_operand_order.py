"""Operand order of every MAX / MIN of the port, measured with NaN inputs on the compiled ICON.

    python probe_operand_order.py <liboracle.so>        (XLA flags and x64 as for compare_port.py)

On ordinary numbers the order of MAX(a, b) hardly shows (compare_port.py --sites: 2 call sites).  With a NaN
it does: maxsd / minsd then return their source operand, so ``MAX(0, x)`` gives 0 or NaN depending on how gfortran
placed the operands at that site.  One input at a time is set to NaN (a few points or one column each); the hard port
must equal ICON's library in every output (NaN = NaN, all other numbers bit for bit).  Then the operands of one call
site of the port at a time are swapped, to list where the probe shows the order: 13 of 17.  At three gust sites either
order gives the same result; the last one, the MIN of the snow remainder, feeds only ``water_residual``, which ICON
does not have (RULES.md U5).  NaN is used in this probe only: ICON defines no handling of it.
"""
import ctypes
import importlib.util
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cp = _load("nwp_util_phys_compare_port", HERE / "compare_port.py")
ro = _load("nwp_util_phys_run_oracle", HERE.parent / "run_oracle.py")
fxm = ro.fxm


def one_nan(x):
    """One bit pattern for every NaN; numbers and signed zeros stay as they are."""
    x = np.asarray(x)
    return np.where(np.isnan(x), np.nan, x) if x.dtype.kind == "f" else x


def nan_bank(lib):
    bank = {}
    for name, make in (("gusts", "gust_inputs"), ("con_gust", "con_gust_inputs"), ("humidity", "humidity_inputs")):
        made = getattr(fxm, make)()
        fx = made if name == "humidity" else made[0]
        for i, k in enumerate(k for k in fx if k != "pres"):
            fx[k].reshape(-1)[200 + 50 * i:250 + 50 * i] = np.nan
        setattr(fxm, make, lambda made=made: made)
        bank[name] = ro.FILES[name](lib)
    for name in ("gscp1_detrain", "gscp3", "art1_kstart5_partial", "twomom_detrain_dt1"):
        fx, st = fxm.phytend_inputs(name)
        plants = [("ddt_tracer_pconv", (10, i)) for i in range(5)] + [("tracer", (10, i)) for i in (0, 1, 4)]
        plants += [("tracer", (10, st["iqm_max"] - 1)), ("tracer", (10, max(st["ininact"], 1) - 1))]
        plants += [("rain_con_rate", ()), ("snow_con_rate", ())]
        plants += [("conv_tracer", (10, 0)), ("conv_tracer_tend", (10, 0))]
        for c, (k, at) in enumerate(plants):
            fx[k][(st["i_startidx"] - 1 + c, *at)] = np.nan
        bank[f"phytend_{name}"] = fx, st, ro._phytend_call(lib, fx, st)
    return {k: (fx, st, {o: one_nan(v) for o, v in out.items()}) for k, (fx, st, out) in bank.items()}


def main():
    lib = ctypes.CDLL(sys.argv[1])
    ro.gate(lib.oracle_wp_ok() == 1 and lib.oracle_init_satpres(ro.I(1)) == 0, "library ready")
    ro.gate = lambda *a: None                              # the design gates of the fixtures assume finite inputs
    cp.nup._exp, cp.nup._log = cp.glibc_hook("exp", 1), cp.glibc_hook("log", 1)
    plain = cp.port_outputs
    cp.port_outputs = lambda *a, **k: {o: (one_nan(v), w) for o, (v, w) in plain(*a, **k).items()}
    bank = nan_bank(lib)
    n_nan = sum(int(np.isnan(v).sum()) for _, _, out in bank.values() for v in out.values() if v.dtype.kind == "f")
    bad, n = cp.compare(bank)
    print(f"RESULT NaN inputs: {n} arrays of {len(bank)} files, {n - sum(map(len, bad.values()))} equal to ICON, "
          f"{n_nan} NaN in ICON's outputs; different: {bad}")
    if bad:
        return cp.MISMATCH_EXIT
    cp.run_sites(bank)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
