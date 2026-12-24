"""Compare the JAX port of cloud_diag and calculate_fsd_mod with the banked compiled-oracle fixtures.

    python compare_port.py [--libm] [--mutants] [--tol T]

--libm     swap the port's _exp / _pow hooks for glibc's (host callbacks); run with
           XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'.
--mutants  control: run every one-site mutant of MUTANTS (the module's source with one
           expression replaced) instead of the port; all but UNSEEN must be NOT bitwise.
--tol T    an array passes if no cell is off by more than T times its largest assigned value
           (for JAX's own exp / pow, which are not glibc's); 0 = bitwise.

The port computes every cell it is given (vote F3), so it is called on the sub-block the
oracle call assigned and the result is pasted into the caller's INOUT / OUT buffer; the
whole buffer is compared.  The glibc hook and the statistics are the AES graupel harness's
(../../aes_muphys/port/compare_port.py).  Verdict lines start with RESULT; bitwise =
identical bytes except cells where both sides are subnormal (R16, XLA FTZ).
"""
import argparse
import importlib.util
import json
import os
import platform
import subprocess
import sys
import types
from pathlib import Path

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.atmosphere.physics.clouds import icon_cloud_diag_fsd as port  # noqa: E402

HERE = Path(__file__).resolve().parent
FIXTURES = HERE.parent / "banked"
_spec = importlib.util.spec_from_file_location(
    "aes_compare_port", HERE.parents[1] / "aes_muphys" / "port" / "compare_port.py")
aes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(aes)
MISMATCH_EXIT = 4

# name: (rule, expression in the port, replacement); the expression must occur exactly once
MUTANTS = {
    "sign": ("N4", "jnp.copysign(1.0, dq)", "jnp.sign(dq)"),
    "cube_pow": ("N2", "zqtot * (zqtot * zqtot)", "_pow(zqtot, 3.0)"),
    "zero_literal": ("N5", "clc_g * gam * dq, ql)", "jnp.where(dq > 0.0, gam * dq, 0.0), ql)"),
    "dqsdt_turb_cloud": ("N6", '(1.0 + c["vtmpc1"] * qs) * qs', "(1.0 - qs) * qs"),
    "sigma_cap": ("N11", "_min(sw, _ZSIG_MAX, rcld[:, :t.shape[1]])", "rcld[:, :t.shape[1]]"),
    "sig_test": ("port", "sig <= 0.0", "sig < 0.0"),
    "q_lower_tie": ("port", "~(q <= -q_crit)", "~(q < -q_crit)"),
    "q_upper_tie": ("port", "q >= zq_max, zq", "q > zq_max, zq"),
    "zq_max": ("port", "q_crit * (1.0 / clc_diag - 1.0)", "q_crit"),
    "rh_dq_tie": ("port", "dq > 0.0, qt", "dq >= 0.0, qt"),
    "clip_all_levels": ("F1", ">= k_start, fsd, bg)", ">= 0, fsd, bg)"),
    "sum_order": ("F2", "(qc.T, qi.T))[0]", "(qc.T[::-1], qi.T[::-1]))[0]"),
    "sum_grouping": ("F2", "s + x[0] + x[1]", "s + (x[0] + x[1])"),
    "qtot_ice_diagnosed": ("F4", "(qv + qi) * _G_PER_KG", "(qv_tot + qi_tot) * _G_PER_KG"),
    "liquid_tie": ("F5", "sw.pres(qc_tot > zcldlim", "sw.pres(qc_tot >= zcldlim"),
    "ice_tie": ("F5", "sw.pres(qi_tot > zcldlim", "sw.pres(qi_tot >= zcldlim"),
    "cloudy_tie": ("F5", "sw.pres(qcond > zcldlim", "sw.pres(qcond >= zcldlim"),
    "strato_ignored": ("F6", "jnp.where(strato, zedgefree, zfracsdc)", "zfracsdc"),
    "overcast_tie": ("F6", "sw.cgt(cc_tot > _CC_OVERCAST", "sw.cgt(cc_tot >= _CC_OVERCAST"),
    "clear_tie": ("F6", "sw.cgt(cc_tot > _CC_CLEAR", "sw.cgt(cc_tot >= _CC_CLEAR"),
}
# ties the banked fixtures cannot see (RULES.md, UNCOVERED 5): the two liquid-water arms agree to rounding at
# q = zq_max; a cell with qc_tot (qi_tot) exactly zcldlim has no other condensate, so it is not cloudy either
UNSEEN = {"q_upper_tie", "liquid_tie", "ice_tie"}


def mutant_module(name, table=MUTANTS):
    _, old, new = table[name]
    src = Path(port.__file__).read_text()
    if src.count(old) != 1:
        raise ValueError(f"mutant {name}: {old!r} occurs {src.count(old)} times in the port, expected once")
    mod = types.ModuleType(f"{port.__name__}_mutant_{name}")
    sys.modules[mod.__name__] = mod
    exec(compile(src.replace(old, new), mod.__name__, "exec"), mod.__dict__)
    return mod


def cloud_diag_call(m, z, o, **cfg_over):
    """(function of the state inputs, state inputs, region) of one banked cloud_diag call."""
    cfg = m.IconCloudDiagConfig(itype_wcld=o["itype_wcld"], itype_satpres=o["itype_satpres"],
                                clc_diag=o["clc_diag"], q_crit=o["q_crit"])._replace(**cfg_over)
    reg = (slice(o["iis"] - 1, o["iie"]), slice(o["iks"] - 1, o["ike"]))
    a = {k: jnp.asarray(z[f"in_{k}"][reg]) for k in ("t", "qv", "qc", "pp", "p0")}
    a["rcld"] = jnp.asarray(z["in_rcld"][reg[0], o["iks"] - 1:o["ike"] + 1])     # half levels: one more, not read
    a["ps"] = jnp.asarray(z["in_ps"][reg[0]])
    c = m.icon_cloud_diag_constants(cfg)
    return lambda s, c=c: m.icon_cloud_diag(**s, consts=c, cfg=cfg)._asdict(), a, c, reg


def fsd_call(m, z, o, **cfg_over):
    cfg = m.IconFsdConfig(lcalculate_ice_fsd=bool(o["lcalculate_ice_fsd"]), fsd_background=o["fsd_background"],
                          fsd_gridlen=o["fsd_gridlen"], zcldlim=o["zcldlim"])._replace(**cfg_over)
    reg = (slice(o["kidia"] - 1, o["kfdia"]), slice(None))
    a = {k: jnp.asarray(z[f"in_{k}"][reg])
         for k in ("deltaz", "qv", "qi", "cc_tot", "qv_tot", "qc_tot", "qi_tot", "qx_conv")}
    a["stratocumulus"] = jnp.asarray(z["in_stratocumulus"][reg[0]] != 0)
    c = m.icon_fsd_constants(cfg)
    return (lambda s, c=c: {"fsd": m.icon_fsd(**s, consts=c, cfg=cfg, k_start=o["kstart"] - 1)}), a, c, reg


HARD = {"cloud_diag": port.ICON_CLOUD_DIAG_HARD_LIMIT, "calculate_fsd_mod": port.ICON_FSD_HARD_LIMIT}
CALLS = {"cloud_diag": cloud_diag_call, "calculate_fsd_mod": fsd_call}


def cases(fdir=FIXTURES):
    """{name: (archive, meta)} of the banked calls."""
    meta = json.loads((Path(fdir) / "meta.json").read_text())
    return {name: (np.load(Path(fdir) / f"{name}.npz"), m) for name, m in meta.items()}


def run(m, z, meta, **cfg_over):
    """Port outputs pasted into the caller's buffers, the oracle's buffers, the assigned region."""
    f, a, c, reg = CALLS[meta["kind"]](m, z, meta["opts"], **cfg_over)
    out = jax.jit(f)(a, c)
    res = {}
    for k, v in out.items():
        buf = z[f"in_{k}"].copy()
        v = np.asarray(v)
        if v.shape != buf[reg].shape or v.dtype != buf.dtype:
            raise AssertionError(f"{k}: port {v.shape} {v.dtype} vs oracle {buf[reg].shape} {buf.dtype}")
        buf[reg] = v
        res[k] = buf
    return res, {k: z[f"out_{k}"] for k in res}, reg


def compare(m, verbose, tol=0.0):
    n_bad = n_arrays = n_sub = 0
    first = ""
    for name, (z, meta) in cases().items():
        res, ref, reg = run(m, z, meta, **HARD[meta["kind"]])
        for k in ref:
            r = aes.stats(res[k], ref[k])
            n_arrays += 1
            n_sub += r["n_subnormal_only"]
            bad = r["n_not_bitwise"] != r["n_subnormal_only"] and not (tol and r["max_abs"] <= tol * np.abs(ref[k][reg]).max())
            n_bad += bad
            if bad and not first:
                first = f"{name} {k}: {r['n_not_bitwise']} of {r['n']} cells, max ulp {r['max_ulp']}, max abs {r['max_abs']:.3g}"
            if verbose:
                print(f"RESULT {name} {k}: " + (f"DIFF {json.dumps(r)}" if bad else f"WITHIN {tol}" if tol else "BITWISE")
                      + f" ({r['n']} cells, {r['n_subnormal_only']} subnormal-only)")
    if not n_arrays:
        raise SystemExit("empty fixture set")
    return n_bad, n_arrays, n_sub, first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--libm", action="store_true")
    ap.add_argument("--mutants", action="store_true")
    ap.add_argument("--tol", type=float, default=0.0)
    a = ap.parse_args()
    hooks = dict(_exp=aes.glibc_hook("exp", 1), _pow=aes.glibc_hook("pow", 2)) if a.libm else {}
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} "
          f"libm={a.libm} node {platform.node()}")
    if a.mutants:
        survived = []
        for name, (rule, old, new) in MUTANTS.items():
            m = mutant_module(name)
            m.__dict__.update(hooks)
            n_bad, n, _, first = compare(m, False)
            print(f"RESULT mutant {name} ({rule}): " + (f"NOT BITWISE, {n_bad} of {n} arrays, first {first}"
                                                        if n_bad else "SURVIVED"))
            survived += [name] * (not n_bad)
        ok = set(survived) == UNSEEN
        print(f"RESULT mutants: {len(MUTANTS) - len(survived)} of {len(MUTANTS)} detected, survived: {survived}: "
              f"{'as recorded' if ok else f'EXPECTED {sorted(UNSEEN)}'}")
        return 0 if ok else MISMATCH_EXIT
    port.__dict__.update(hooks)
    n_bad, n, n_sub, _ = compare(port, True, a.tol)
    print(f"RESULT port-vs-oracle (hard, libm={a.libm}): {n} arrays, {n_sub} subnormal-only cells, "
          + (f"{n_bad} NOT " if n_bad else "ALL ") + (f"WITHIN {a.tol}" if a.tol else "BITWISE"))
    return MISMATCH_EXIT if n_bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
