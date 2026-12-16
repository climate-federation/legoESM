"""Compare the JAX port (legoesm ... turbulence/icon_turb_utilities.py) with the banked oracle.

    python compare_port.py BANK_DIR [--libm] [--routine pure|turbtran]

--libm swaps the port's ``_exp``/``_log`` hooks for glibc's (the AES port's glibc_hook);
run with XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'.
--mutant c4les | zbnd_cross: a deliberately wrong port (c4les +1 ULP; zbnd_val with
the depth weights crossed) that must exit 10 (sensitivity control).
--mutant akt | rim with --routine turbtran: cfg.akt or the closure's rim +1 ULP (must exit 10).
--routine turbtran compares icon_turb_transfer.turbtran with every banked turbtran call
(calls.json order) instead of the pure helpers.
Prints one RESULT line per bank; exit 0 bitwise equal, 10 any value difference, 11 an
invalid bank or comparison (turbtran: reference not finite float64, iini 1/0/-1 not all
banked, dumped selectors != icon_turb_transfer.FIXED_SELECTORS, port dtype/shape != the
reference; vote F1/F2), so a mutant reaches exit 10 only through value differences.
"""
import importlib.util
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics.turbulence import icon_turb_transfer as tt
from legoesm.atmosphere.physics.turbulence import icon_turb_utilities as it

jax.config.update("jax_enable_x64", True)

_AES = Path(__file__).resolve().parents[1] / "aes_muphys" / "port" / "compare_port.py"


def glibc_hook(name, nargs):
    spec = importlib.util.spec_from_file_location("aes_compare_port", _AES)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.glibc_hook(name, nargs)


TRAN_IN = ("l_pat", "l_hori", "hhl", "fr_land", "rlamh_fac", "gz0", "z0_waves", "sai", "t_g",
           "qv_s", "ps", "u", "v", "t", "qv", "qc", "epr", "tcm", "tch", "tvm", "tvh", "tfm",
           "tfh", "tfv", "tkr", "tkvm", "tkvh", "rcld", "tketens")


def _verdict(bad, label):
    print(f"RESULT {label}: " + ("BITWISE_EQUAL" if not bad else f"DIFFER {bad}"))
    return bad


class InvalidBankError(Exception):
    """The comparison cannot certify anything (exit 11)."""


def _diff(got, ref, name, bad):
    got = np.asarray(got)
    if ref.dtype != np.float64 or not np.all(np.isfinite(ref)):
        raise InvalidBankError(f"{name}: reference is {ref.dtype} or not finite")
    if got.dtype != np.float64 or got.shape != ref.shape:
        raise InvalidBankError(f"{name}: port {got.dtype}{got.shape} "
                               f"!= oracle {ref.dtype}{ref.shape}")
    if got.tobytes() != ref.tobytes():
        nb = int(np.sum(got.view(np.uint64) != ref.view(np.uint64)))
        dmax = np.max(np.abs(got - ref))
        print(f"{name}: {nb} elements differ, max |port - oracle| = {dmax:.3e}")
        bad.append(name)


def compare_turbtran(bank, mutant=None):
    manifest = json.loads((bank / "calls" / "calls.json").read_text())
    calls = [c for c in manifest["calls"] if c["routine"] == "turbtran"]
    if {c["iini"] for c in calls} != {1, 0, -1}:
        raise InvalidBankError(f"turbtran calls cover iini {sorted({c['iini'] for c in calls})}, "
                          "need 1, 0 and -1")
    turb = manifest["cfg"]["turb"]
    wrong = {k: turb.get(k) for k, v in tt.FIXED_SELECTORS.items() if turb.get(k) != v}
    if wrong:
        raise InvalidBankError(f"banked turbdiff_config differs from the ported path: {wrong}")
    cfg = it.IconTurbConfig()
    if mutant == "akt":
        cfg = cfg._replace(akt=float(np.nextafter(cfg.akt, np.inf)))
    elif mutant == "rim":
        closure = it.closure
        it.closure = lambda c: closure(c)._replace(rim=np.nextafter(float(closure(c).rim), np.inf))
    elif mutant is not None:
        raise ValueError(f"unknown turbtran mutant {mutant}")
    bad = []
    for c in calls:
        d = np.load(bank / "calls" / c["file"])
        a = {k: jnp.asarray(d[f"in_{k}"]) for k in TRAN_IN}
        a["tke"] = jnp.asarray(d["in_tke"])[:, :, None]
        a["l_lake"] = jnp.asarray(d["in_l_lake"] != 0)
        a["l_sice"] = jnp.asarray(d["in_l_sice"] != 0)
        fn = jax.jit(lambda a, dt: tt.turbtran(cfg, iini=c["iini"], dt_tke=dt, nprv=0, ntur=0,
                                               ltkeinp=bool(c["ltkeinp"]),
                                               igz0inp=c["igz0inp"], **a))
        out = fn(a, c["dt_tke"])._asdict()
        out["tke"] = out["tke"][:, :, 0]
        keys = sorted(k[4:] for k in d.files if k.startswith("out_"))
        if set(keys) != set(out):
            raise InvalidBankError(f"{c['file']}: bank outputs {keys} "
                                   f"!= port outputs {sorted(out)}")
        for k in keys:
            _diff(out[k], d[f"out_{k}"], f"{c['file']}:{k}", bad)
    return _verdict(bad, "turbtran")


def main():
    bank = Path(sys.argv[1])
    if "--libm" in sys.argv:
        it._exp, it._log = glibc_hook("exp", 1), glibc_hook("log", 1)
        it._pow = glibc_hook("pow", 2)
    routine = sys.argv[sys.argv.index("--routine") + 1] if "--routine" in sys.argv else "pure"
    if routine == "turbtran":
        m = sys.argv[sys.argv.index("--mutant") + 1] if "--mutant" in sys.argv else None
        try:
            bad = compare_turbtran(bank, m)
        except InvalidBankError as e:
            print(f"RESULT turbtran: INVALID {e}")
            sys.exit(11)
        sys.exit(10 if bad else 0)
    if routine != "pure":
        raise ValueError(f"unknown routine {routine}")
    if "--mutant" in sys.argv:
        m = sys.argv[sys.argv.index("--mutant") + 1]
        if m == "c4les":
            it._B4W = float(np.nextafter(it._B4W, np.inf))
        elif m == "zbnd_cross":
            it.zbnd_val = lambda v1, v2, d1, d2: (v1 * d1 + v2 * d2) / (d1 + d2)
        else:
            raise ValueError(f"unknown mutant {m}")
    d = np.load(bank / "pure.npz")
    got = {"zbnd_val": jax.jit(it.zbnd_val)(d["in_val1"], d["in_val2"], d["in_dep1"], d["in_dep2"]),
           "zexner": jax.jit(it.zexner)(d["in_pres"]),
           "zpsat_w": jax.jit(it.zpsat_w)(d["in_temp"])}
    bad = [k for k, v in got.items()
           if np.asarray(v).dtype != np.float64 or np.shape(v) != d[f"out_{k}"].shape
           or np.asarray(v).tobytes() != d[f"out_{k}"].tobytes()]
    for k, v in got.items():
        if np.shape(v) != d[f"out_{k}"].shape:
            print(f"{k}: shape {np.shape(v)} != oracle {d[f'out_{k}'].shape}")
            continue
        print(f"{k}: max |port - oracle| = {np.max(np.abs(np.asarray(v) - d[f'out_{k}'])):.3e}")
    print("RESULT pure: " + ("BITWISE_EQUAL" if not bad else f"DIFFER {bad}"))
    sys.exit(10 if bad else 0)


if __name__ == "__main__":
    main()
