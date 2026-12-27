"""Compare the JAX port (legoesm ... turbulence/icon_turb_utilities.py) with the banked oracle.

    python compare_port.py BANK_DIR [--libm] [--routine pure|turbtran|turbdiff|vertdiff|vert_smooth]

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
--routine turbdiff compares icon_turb_diffusion.turbdiff with every banked turbdiff call;
exit 11 also when a dumped turbdiff_config value differs from IconTurbConfig (with explicit --frcsmot and --imode-frcsmot overrides) or
PORTED_PATH, or iini 1/0 are not both banked (vote T2).  Banked outputs the port does not
return must equal its input (ICON left them unchanged); elements ICON leaves undefined
(run_oracle._undefined_ok sentinels) are not compared.  --mutant c_diff: cfg.c_diff +1 ULP
(must exit 10).
--routine vert_smooth compares the standalone smoother fixture arrays.
--routine vertdiff compares icon_turb_vertdiff.vertdiff with every banked vertdiff call;
exit 11 also when the banked config leaves the ported path (impl_s/impl_t, lexpcor,
lcirflx, lfreeslip, lsflcnd, ilow_def_cond, ldoexpcor/ldocirflx per call).  --mutant
impl_s: cfg.impl_s +1 ULP (must exit 10).
"""
import importlib.util
import json
import sys
from pathlib import Path

import jax
import numpy as np
import smooth_gaps as sg
from legoesm.atmosphere.physics.turbulence import icon_turb_diffusion as td
from legoesm.atmosphere.physics.turbulence import icon_turb_transfer as tt
from legoesm.atmosphere.physics.turbulence import icon_turb_utilities as it

jax.config.update("jax_enable_x64", True)

_AES = Path(__file__).resolve().parents[1] / "aes_muphys" / "port" / "compare_port.py"


def glibc_hook(name, nargs):
    spec = importlib.util.spec_from_file_location("aes_compare_port", _AES)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.glibc_hook(name, nargs)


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
    cfg = it.IconTurbConfig()._replace(**it.ICON_TURB_HARD_LIMIT)   # RULE 5 hard limit
    if mutant == "akt":
        cfg = cfg._replace(akt=float(np.nextafter(cfg.akt, np.inf)))
    elif mutant == "rim":
        closure = it.closure
        it.closure = lambda c: closure(c)._replace(rim=np.nextafter(float(closure(c).rim), np.inf))
    elif mutant is not None:
        raise ValueError(f"unknown turbtran mutant {mutant}")
    bad = []
    for c, d, a in sg.turbtran_calls(bank):
        out = jax.jit(sg.call_fn(cfg, c))(a)._asdict()
        out["tke"] = out["tke"][:, :, 0]
        keys = sorted(k[4:] for k in d.files if k.startswith("out_"))
        if set(keys) != set(out):
            raise InvalidBankError(f"{c['file']}: bank outputs {keys} "
                                   f"!= port outputs {sorted(out)}")
        for k in keys:
            _diff(out[k], d[f"out_{k}"], f"{c['file']}:{k}", bad)
    return _verdict(bad, "turbtran")


# INOUT arguments the ported path leaves unchanged (vote X4)
_PASSTHROUGH = {"u", "v", "t", "epr", "rhoh", "tfm", "tfh", "tfv", "u_tens", "v_tens",
                "t_tens", "tprn"}
def compare_turbdiff(bank, mutant=None, **smoothing):
    from oracle import SENTINEL_BITS
    from run_oracle import _undefined_ok
    manifest = json.loads((bank / "calls" / "calls.json").read_text())
    calls = [c for c in manifest["calls"] if c["routine"] == "turbdiff"]
    if {c["linit"] for c in calls} != {1, 0}:
        raise InvalidBankError("turbdiff calls must cover iini 1 and 0")
    cfg = it.IconTurbConfig()._replace(**it.ICON_TURB_HARD_LIMIT, **smoothing)
    turb = manifest["cfg"]["turb"]
    want = {**{k: float(getattr(cfg, k)) for k in cfg._fields if k not in it.WIDTH_FIELDS},
            **{k: float(v) for k, v in td.PORTED_PATH.items()},
            **{k: float(v) for k, v in tt.FIXED_SELECTORS.items()}}  # it_end, itype_sher, ...
    missing = sorted(set(want) - set(turb))   # vote X3: fail closed on a deleted key
    if missing:
        raise InvalidBankError(f"banked turbdiff_config lacks {missing}")
    wrong = {k: (turb[k], v) for k, v in want.items() if turb[k] != v}
    if wrong:
        raise InvalidBankError(f"banked turbdiff_config != port (bank, port): {wrong}")
    if mutant == "c_diff":
        cfg = cfg._replace(c_diff=float(np.nextafter(cfg.c_diff, np.inf)))
    elif mutant is not None:
        raise ValueError(f"unknown turbdiff mutant {mutant}")
    bad = []
    for c, d, kw in sg.turbdiff_calls(bank):
        a = {k[3:]: d[k] for k in d.files if k.startswith("in_")}
        lini = c["linit"] == 1
        fn = jax.jit(sg.diff_fn(cfg, c))
        full = fn(kw)._asdict()
        out = {k: v for k, v in full.items() if v is not None}
        out["tke"] = out["tke"][:, :, 0]
        # vote X5: edr/len_scale not associated changes nothing else, bitwise
        bare = fn({**kw, "edr": None, "len_scale": None})._asdict()
        if bare["edr"] is not None or bare["len_scale"] is not None:
            bad.append(f"{c['file']}:edr/len_scale returned when not associated")
        for k, v in bare.items():   # vote Y1: presence, dtype, shape and bytes
            if k in ("edr", "len_scale"):
                continue
            w = full[k]
            if (v is None) != (w is None) or v is not None and (
                    v.dtype != w.dtype or v.shape != w.shape
                    or np.asarray(v).tobytes() != np.asarray(w).tobytes()):
                bad.append(f"{c['file']}:{k} depends on edr/len_scale association")
        # vote X4: banked outputs = port outputs + the explicit passthroughs, both ways
        passthrough = _PASSTHROUGH | ({"tket_hshr"} if lini else set())
        outs = {k[4:] for k in d.files if k.startswith("out_")}
        if outs != set(out) | passthrough or set(out) & passthrough:
            raise InvalidBankError(f"{c['file']}: banked outputs {sorted(outs)} != port "
                                   f"{sorted(out)} + passthrough {sorted(passthrough)}")
        for k in sorted(outs):
            ref = d[f"out_{k}"]
            got = np.asarray(out[k] if k in out else a[k])
            skip = ((ref.view(np.uint64) == SENTINEL_BITS)
                    & _undefined_ok(f"out_{k}", ref, int(lini), set()))
            if got.shape == ref.shape:
                got, ref = np.where(skip, 0.0, got), np.where(skip, 0.0, ref)
            _diff(got, ref, f"{c['file']}:{k}", bad)
    return _verdict(bad, "turbdiff")


def compare_vert_smooth(bank):
    calls = json.loads((bank / "vert_smooth.json").read_text())
    if not calls or {c["file"] for c in calls} != {p.name for p in bank.glob("*.npz")}:
        raise InvalidBankError("vert_smooth manifest and fixture files disagree")
    bad = []
    for c in calls:
        with np.load(bank / c["file"]) as d:
            tend = d["in_cur_tend"]
            active = slice(c["i_st"] - 1, c["i_en"])
            mass = d["in_disc_mom"]
            mask = d["in_smotfac"][active] if c["has_mask"] else None
            use_mask = None if c["use_mask"] < 0 else bool(c["use_mask"])
            smooth = jax.jit(lambda t, m, mask: it.vert_smooth(
                t, m, c["factor"], k_tp=c["k_tp"], k_sf=c["k_sf"], smotfac=mask,
                luse_mask=use_mask))
            got = tend.copy()
            got[active] = np.asarray(smooth(tend[active], mass[active], mask))
            _diff(got, d["out_cur_tend"], c["file"], bad)
            if c["file"] == "full_no_optionals.npz":
                # Factor and masses are powers of two, so the fixture sums exactly.
                _diff((got * mass).sum(axis=1), (tend * mass).sum(axis=1),
                      "discretised-momentum-weighted forcing", bad)
    return _verdict(bad, "vert_smooth")


# INOUT arguments vertdiff leaves unchanged on the ported path (lsfluse = lsflcnd = T)
_VERT_PASSTHROUGH = {"u", "v", "t", "qv", "qc", "tvm", "tvh", "tkvm", "tkvh", "shfl_s",
                     "qvfl_s"}


def compare_vertdiff(bank, mutant=None):
    from oracle import SENTINEL_BITS
    from run_oracle import _undefined_ok
    manifest = json.loads((bank / "calls" / "calls.json").read_text())
    cfg = it.IconTurbConfig()._replace(**it.ICON_TURB_HARD_LIMIT)
    turb = manifest["cfg"]["turb"]
    want = {"impl_s": cfg.impl_s, "impl_t": cfg.impl_t, "lexpcor": 0.0, "lcirflx": 0.0,
            "lfreeslip": 0.0, "ilow_def_cond": 2.0}
    wrong = {k: (turb.get(k), v) for k, v in want.items() if turb.get(k) != v}
    if wrong or manifest["cfg"]["lsflcnd"] is not True or manifest["cfg"]["ilow_def_cond"] != 2:
        raise InvalidBankError(f"banked config != ported vertdiff path: {wrong}, lsflcnd "
                               f"{manifest['cfg']['lsflcnd']}, ilow_def_cond "
                               f"{manifest['cfg']['ilow_def_cond']}")
    if mutant == "impl_s":
        cfg = cfg._replace(impl_s=float(np.nextafter(cfg.impl_s, np.inf)))
    elif mutant is not None:
        raise ValueError(f"unknown vertdiff mutant {mutant}")
    bad, n = [], 0
    for c, d, a in sg.vertdiff_calls(bank):
        n += 1
        if c["ldoexpcor"] or c["ldocirflx"]:
            raise InvalidBankError(f"{c['file']}: ldoexpcor/ldocirflx set")
        out = jax.jit(sg.vert_fn(cfg, c))(a)._asdict()
        outs = {k[4:] for k in d.files if k.startswith("out_")}
        if outs != set(out) | _VERT_PASSTHROUGH or set(out) & _VERT_PASSTHROUGH:
            raise InvalidBankError(f"{c['file']}: banked outputs {sorted(outs)} != port "
                                   f"{sorted(out)} + passthrough {sorted(_VERT_PASSTHROUGH)}")
        for k in sorted(outs):
            ref = d[f"out_{k}"]
            got = np.asarray(out[k] if k in out else a[k])
            skip = (ref.view(np.uint64) == SENTINEL_BITS) & _undefined_ok(f"out_{k}", ref, 0, set())
            if got.shape == ref.shape:
                got, ref = np.where(skip, 0.0, got), np.where(skip, 0.0, ref)
            _diff(got, ref, f"{c['file']}:{k}", bad)
    if n == 0:
        raise InvalidBankError("no vertdiff call banked")
    return _verdict(bad, "vertdiff")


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
    if routine == "turbdiff":
        m = sys.argv[sys.argv.index("--mutant") + 1] if "--mutant" in sys.argv else None
        smoothing = {}
        for flag, parse in (("--frcsmot", float), ("--imode-frcsmot", int)):
            if flag in sys.argv:
                smoothing[flag[2:].replace("-", "_")] = parse(sys.argv[sys.argv.index(flag) + 1])
        try:
            bad = compare_turbdiff(bank, m, **smoothing)
        except InvalidBankError as e:
            print(f"RESULT turbdiff: INVALID {e}")
            sys.exit(11)
        sys.exit(10 if bad else 0)
    if routine == "vert_smooth":
        try:
            bad = compare_vert_smooth(bank)
        except InvalidBankError as e:
            print(f"RESULT vert_smooth: INVALID {e}")
            sys.exit(11)
        sys.exit(10 if bad else 0)
    if routine == "vertdiff":
        m = sys.argv[sys.argv.index("--mutant") + 1] if "--mutant" in sys.argv else None
        try:
            bad = compare_vertdiff(bank, m)
        except InvalidBankError as e:
            print(f"RESULT vertdiff: INVALID {e}")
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
