"""ICON 2026.10 SPPT core: compiled-oracle harness (compute node, via
scripts/cluster/icon_physics/build_run_sppt_core_oracle.sbatch; RULES.md in this directory).

  fixtures LIB OUT_DIR [BANK]  run every case and write OUT_DIR/<case>.npz; with BANK the inputs are read from there instead of generated
  compare DIR_A DIR_B          bitwise comparison of every array (exit 0 equal, 4 different, anything else = crash)
  selftest LIB DIR             the comparison must report one flipped bit; each input field must change its own outputs and no others
  census DIR                   how often the banked inputs take each arm of the taper and of the clip (a count of the fixtures, not an oracle)
  coverage GCOV...             lines and branches of the ported routines the fixtures never reach (exit 1 if one has no reason in REASONS)
  uninit LIB_A LIB_B           height tables for which ICON reads variables it never set: two builds that preset them
                               differently must disagree (exit 1 if not)

Arrays in the bank are [column, level(, field)], level 0 = model top.  Order of the last axis: ``fast`` T u v qv qc qi qr qs qg;
``conv`` qv qc qi qr qs; ``incr`` qv qc qi qr qs qg; ``tracer`` qv qc qi qr qs (qg) then two tracers that are not water.
``flushed_*`` (the *_subnormal cases) are ICON's results with the
processor set to treat subnormal numbers as zero, as XLA does.  ``set_active`` marks the columns ICON treats (the others are its lateral boundary zone).  Outputs start as NaN, so a value ICON
never writes stays NaN.  Verdict lines start with RESULT.  Bitwise = identical bytes."""
import ctypes as C
import math
import re
import sys
from pathlib import Path

import numpy as np

I, D, P = C.c_int, C.c_double, C.c_void_p
NPROMA, NBLKS = 8, 3
FIRST, LAST = np.array([4, 1, 1], np.int32), np.array([8, 8, 5], np.int32)   # Fortran numbering, per block
NCOL = NPROMA * NBLKS
ACTIVE = np.concatenate([(np.arange(1, NPROMA + 1) >= a) & (np.arange(1, NPROMA + 1) <= b) for a, b in zip(FIRST, LAST)])
H_SCAL, DELTA_T, T0SL = 10000.0, 75.0, 288.15                                # mo_sppt_config.f90:119-121
TINY, SUBNORMAL = 1e-280, 1e-305      # factor of the columns with very small numbers


def load(path):
    lib = C.CDLL(str(path))
    c = [D(), D(), D()]
    if lib.oracle_init(*map(C.byref, c)) != 0:
        raise SystemExit("wp is not c_double")
    return lib, tuple(x.value for x in c)


def flush_subnormals(on):
    """Processor mode of XLA on x86: numbers below 2.2e-308 count as zero, as operands and as results.  Set through glibc, then measured."""
    libm, env = C.CDLL("libm.so.6"), (C.c_uint32 * 8)()          # fenv_t: 28 bytes x87, then MXCSR
    libm.fegetenv(env)
    env[7] = env[7] | 0x8040 if on else env[7] & ~0x8040
    libm.fesetenv(env)
    product = np.array([3e-308, 1e-309]) * np.array([0.5, 1e9])  # a subnormal result; a subnormal operand.  Stored bits: a comparison flushes too
    if (product.view(np.int64) == 0).tolist() != [on, on]:
        raise SystemExit("the processor mode was not set")


def ptr(a):
    assert a.flags.f_contiguous and a.dtype in (np.float64, np.int32), (a.dtype, a.flags)
    return a.ctypes.data_as(P)


def blocks(a):
    """[column, level, ...] -> column-major (nproma, level, block, ...)."""
    a = np.asarray(a, np.float64)
    return np.asfortranarray(np.moveaxis(a.reshape((NBLKS, NPROMA) + a.shape[1:]), 0, min(2, a.ndim)).copy())


def columns(b):
    return np.ascontiguousarray(np.moveaxis(b, min(2, b.ndim - 1), 0).reshape((NCOL,) + b.shape[1:min(2, b.ndim - 1)] + b.shape[3:]))


# ---------------------------------------------------------------- the five ICON routines on [column, level] arrays
def taper(lib, height):
    out = np.full(height.size - 1, np.nan)
    lib.oracle_taper(I(out.size), ptr(np.array(height)), ptr(out))
    return out


def taper_rn(lib, rn, tap):
    out = np.full((NPROMA, tap.size, NBLKS), np.nan, order="F")
    lib.oracle_taper_rn(I(NPROMA), I(tap.size), I(NBLKS), ptr(FIRST), ptr(LAST), ptr(blocks(rn)), ptr(np.array(tap)), ptr(out))
    return columns(out)


def calc_tend(lib, new, now, dt):
    out = np.full((NPROMA, new.shape[1], NBLKS), np.nan, order="F")
    lib.oracle_calc_tend(I(NPROMA), I(new.shape[1]), I(NBLKS), ptr(FIRST), ptr(LAST), ptr(out), ptr(blocks(new)),
                         ptr(blocks(now)), D(dt))
    return columns(out)


def pert_tend(lib, fx):
    n = fx["rn_3d"].shape[1]
    lib.oracle_switches(I(int(fx["graupel"])), I(int(fx["detrain"])), I(1))
    ddt = [blocks(fx[k]) for k in ("ddt_temp", "ddt_u_tot", "ddt_v_tot")]
    incr = np.full((NPROMA, n, NBLKS, 6), np.nan, order="F")
    lib.oracle_pert_tend(I(NPROMA), I(n), I(NBLKS), ptr(FIRST), ptr(LAST), ptr(blocks(fx["rn_3d"])), ptr(blocks(fx["fast"])),
                         ptr(blocks(fx["conv"])), ptr(blocks(fx["rho_atm"])), *map(ptr, ddt), ptr(incr))
    return dict(zip(("ddt_temp", "ddt_u_tot", "ddt_v_tot"), map(columns, ddt)), incr=columns(incr))


def apply_tend(lib, fx):
    n, ntr = fx["tracer"].shape[1:]
    lib.oracle_switches(I(int(fx["graupel"])), I(0), I(int(fx["kstart_moist"])))
    tr = blocks(fx["tracer"])
    lib.oracle_apply_tend(I(NPROMA), I(n), I(NBLKS), I(ntr), ptr(FIRST), ptr(LAST), ptr(blocks(fx["incr"])), ptr(tr), D(float(fx["dt"])))
    return {"tracer": columns(tr)}


# ---------------------------------------------------------------- fixtures
def pressure(z, const):
    """ICON's reference pressure of a height (mo_sppt_config.f90:164-176): used to place levels, never as an oracle."""
    p0, rd, grav = const
    t00 = T0SL - DELTA_T
    return p0 * math.exp(-grav / rd * H_SCAL / t00 * math.log((math.exp(z / H_SCAL) * t00 + DELTA_T) / (t00 + DELTA_T)))


def height_next_to(p, const):
    """Two neighbouring doubles: the reference pressure of the first is above p, that of the second at or below p.  No height gives
    exactly 5000 or 10000 Pa: EXP's argument is too coarsely spaced there (``no_tie``), so ICON's ``<=`` never meets equality."""
    lo, hi = 0.0, 40000.0
    while math.nextafter(lo, hi) != hi:
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if pressure(mid, const) > p else (lo, mid)
    return lo, hi


def no_tie(p, const):
    """True if p0ref*EXP(x) differs from p for every double x around log(p/p0ref)."""
    x = math.log(p / const[0])
    near = [x]
    for to in (-math.inf, math.inf):
        y = x
        for _ in range(50):
            y = math.nextafter(y, to)
            near.append(y)
    return min(near) < x < max(near) and all(const[0] * math.exp(y) != p for y in near)


def stretched(nlev, top, d1):
    x = np.arange(nlev, -1, -1) / nlev
    return d1 * nlev * x + (top - d1 * nlev) * x * x * x


def height_tables(const):
    (lo50, hi50), (lo100, hi100) = height_next_to(5000.0, const), height_next_to(10000.0, const)
    if not (no_tie(5000.0, const) and no_tie(10000.0, const)):
        raise SystemExit("a height with a pressure of exactly 50 or 100 hPa exists after all: add it to the tables")
    low = [14000.0, 12000.0, 9000.0, 6000.0, 3000.0, 1500.0, 700.0, 200.0, 0.0]
    return {
        "taper_ch1": stretched(80, 22000.0, 20.0),              # levels and top of run/exp.mch_icon-ch1
        "taper_high_top": stretched(90, 75000.0, 20.0),
        # an interface one double away from 50 hPa and one from 100 hPa, on either side
        "taper_edge_below": np.array([24000.0, 22000.0, hi50, 19000.0, 18000.0, hi100] + low),
        "taper_edge_above": np.array([24000.0, 22000.0, lo50, 19000.0, 18000.0, lo100] + low),
        "taper_no_ramp": np.array([26000.0, 21500.0, 18000.0, 14000.0, 10000.0, 5000.0, 1000.0, 0.0]),   # k100 = k50 + 1
        "taper_all_ones": np.array([23000.0, 14000.0, 7000.0, 2000.0, 500.0, 0.0]),                      # k100 = k50 = the first level
        "taper_one_layer": np.array([30000.0, 23000.0, 14000.0, 7000.0, 2000.0, 500.0, 0.0]),            # k100 = k50
    }


def pattern(rng, nlev, tap):
    return (0.6 * np.clip(rng.standard_normal((NCOL, 1)), -1.0, 1.0)) * tap[None, :nlev]


def pert_inputs(seed, graupel, detrain, nlev=20, tiny=TINY):
    rng = np.random.default_rng(seed)
    shape = (NCOL, nlev)
    ramp = np.clip((np.arange(nlev) - 2.5) / 5.0, 0.0, 1.0)
    mag = np.array([3e-4, 1e-4, 1e-4, 1e-7, 1e-7, 3e-8, 3e-8, 3e-8, 3e-8])
    fx = {"rn_3d": pattern(rng, nlev, ramp), "fast": rng.standard_normal(shape + (9,)) * mag,
          "conv": rng.standard_normal(shape + (5,)) * 3e-8, "rho_atm": rng.uniform(0.02, 1.35, shape)}
    fx.update({k: rng.standard_normal(shape) * m for k, m in (("ddt_temp", 3e-4), ("ddt_u_tot", 1e-3), ("ddt_v_tot", 1e-3))})
    # edge columns, all inside ICON's index range
    fx["rn_3d"][8] = np.resize([0.0, -0.0, -1.0, 1.0, -0.5, 0.6, -0.6, tiny, -tiny, tiny / 8.0, 2.0**-53, -2.0**-53, -2.0, 0.8, -0.8, 3.0], nlev)
    for k in ("fast", "conv", "ddt_temp", "ddt_u_tot", "ddt_v_tot"):
        fx[k][9] = np.where(np.arange(nlev).reshape((nlev,) + (1,) * (fx[k].ndim - 2)) % 2, -0.0, 0.0)
        fx[k][10] *= tiny
        fx[k][11] *= 1e12
    fx["fast"][12] = 0.0
    fx["conv"][13] = 0.0
    fx["fast"][14, :, 3:8] = -fx["conv"][14] / fx["rho_atm"][14, :, None]      # slow and fast part cancel (to rounding)
    fx.update(graupel=np.int32(graupel), detrain=np.int32(detrain))
    return fx


def apply_inputs(seed, graupel, kstart, dt, nlev=20, tiny=TINY):
    rng = np.random.default_rng(seed)
    ntr = 5 + graupel + 2
    tr = np.abs(rng.standard_normal((NCOL, nlev, ntr))) * np.r_[3e-3, np.full(ntr - 3, 2e-5), 5e-8, 1e2]
    incr = rng.standard_normal((NCOL, nlev, 6)) * np.r_[6e-5, np.full(5, 4e-7)] * (20.0 / dt)
    tr[rng.uniform(size=tr.shape) < 0.15] = 0.0
    tr[rng.uniform(size=tr.shape) < 0.05] *= -1.0               # negative on entry, also outside the index range and above kstart
    n = 5 + graupel
    tr[8, :, :n] = -(incr[8, :, :n] * dt)                        # the sum is exactly zero
    tr[9], incr[9] = -0.0, np.where(np.arange(nlev)[:, None] % 2, -0.0, 0.0)
    tr[10], incr[10] = -np.abs(tr[10]), 0.0
    tr[11] *= tiny
    incr[11] *= tiny
    incr[12] = -np.abs(incr[12]) * 1e3                           # takes away far more than there is
    return {"tracer": tr, "incr": incr, "graupel": np.int32(graupel), "kstart_moist": np.int32(kstart), "dt": np.float64(dt)}


def calc_inputs(seed, dt, nlev=20, tiny=TINY):
    rng = np.random.default_rng(seed)
    now = rng.uniform(190.0, 310.0, (NCOL, nlev))
    now[:, ::2] = rng.uniform(0.0, 0.02, (NCOL, (nlev + 1) // 2))
    new = now * (1.0 + 1e-4 * rng.standard_normal(now.shape))
    new[8] = now[8]
    new[9], now[9] = -0.0, 0.0
    now[10] *= tiny
    new[10] *= tiny
    return {"var_new": new, "var_now": now, "dt": np.float64(dt)}


def chain_inputs(const, seed=11, nlev=30, dt=20.0, graupel=1, detrain=1, kstart=6):
    """One step in ICON's order (mo_nh_interface_nwp.f90:1495-1516, 2603, 2698) from states before and after the fast physics."""
    rng = np.random.default_rng(seed)
    height = stretched(nlev, 22000.0, 60.0)
    z = 0.5 * (height[1:] + height[:-1])
    t = np.maximum(212.0, 291.0 - 6.5e-3 * z) + rng.normal(0.0, 3.0, (NCOL, 1))
    rho = 1.2 * np.exp(-z / 8000.0) * rng.uniform(0.98, 1.02, (NCOL, 1))
    q0 = np.r_[1.2e-2, 3e-4, 1e-4, 1e-4, 1e-4, 5e-5, 4e-8, 1e2]
    env = np.exp(-z / 2500.0)[None, :, None]
    tr_old = q0 * env * rng.uniform(0.2, 1.0, (NCOL, nlev, 8))
    tr_old[..., 1:6] *= rng.uniform(size=(NCOL, nlev, 5)) < 0.6                 # clear air: the condensate is exactly zero
    tr_new = tr_old * (1.0 + 0.05 * rng.standard_normal(tr_old.shape))
    empty = rng.uniform(size=(NCOL, nlev, 5)) < 0.15
    tr_new[..., 1:6] = np.where(empty, 0.0, tr_new[..., 1:6])                   # the fast physics has used it up
    if not graupel:                                                             # no graupel among the tracers
        tr_old, tr_new = (np.delete(t_, 5, axis=-1) for t_ in (tr_old, tr_new))
    return {"height": height, "rn": 0.6 * np.clip(rng.standard_normal(NCOL), -1.0, 1.0),
            "temp_now": t, "temp": t + 0.02 * rng.standard_normal(t.shape), "tracer_now": tr_old, "tracer": tr_new,
            "ddt_u_turb": 2e-4 * rng.standard_normal(t.shape), "ddt_v_turb": 2e-4 * rng.standard_normal(t.shape),
            "ddt_temp": 1e-4 * rng.standard_normal(t.shape), "ddt_u_tot": 3e-4 * rng.standard_normal(t.shape),
            "ddt_v_tot": 3e-4 * rng.standard_normal(t.shape), "conv": 1e-7 * env * rng.standard_normal((NCOL, nlev, 5)),
            "rho_atm": rho, "graupel": np.int32(graupel), "detrain": np.int32(detrain), "kstart_moist": np.int32(kstart), "dt": np.float64(dt)}


def generate(const):
    fx = {k: {"height": v} for k, v in height_tables(const).items()}
    rng = np.random.default_rng(1)
    rn = 0.6 * np.clip(rng.standard_normal(NCOL), -1.0, 1.0)
    rn[8:12] = 0.0, -0.0, TINY, -0.6
    fx["taper_rn"] = {"rn": rn, "taper": np.r_[0.0, 0.0, rng.uniform(0.0, 1.0, 6), np.ones(12)]}
    fx["calc_tend"] = calc_inputs(2, 20.0)
    fx["calc_tend_third"] = calc_inputs(3, 1.0 / 3.0)
    for g in (0, 1):
        for d in (0, 1):
            fx[f"pert_graupel{g}_detrain{d}"] = pert_inputs(4 + 2 * g + d, g, d)
    fx["apply_graupel1_kstart1"] = apply_inputs(8, 1, 1, 20.0)
    fx["apply_graupel0_kstart7"] = apply_inputs(9, 0, 7, 90.0)
    fx["chain"] = chain_inputs(const)
    fx["chain_graupel0_detrain0"] = chain_inputs(const, seed=15, dt=1.0 / 3.0, graupel=0, detrain=0, kstart=30)   # last level only
    # numbers below 2.2e-308 are kept apart: XLA on x86 treats them as zero, so the port cannot be bitwise there
    fx["calc_tend_subnormal"] = calc_inputs(12, 20.0, tiny=SUBNORMAL)
    fx["pert_subnormal"] = pert_inputs(13, 1, 1, tiny=SUBNORMAL)
    fx["apply_subnormal"] = apply_inputs(14, 1, 1, 20.0, tiny=SUBNORMAL)
    return fx


def run_case(lib, name, fx):
    if name.startswith("taper") and "height" in fx:
        return {"taper": taper(lib, fx["height"])}
    if name == "taper_rn":
        return {"rn_3d": taper_rn(lib, fx["rn"], fx["taper"])}
    if name.startswith("calc_tend"):
        return {"ddt": calc_tend(lib, fx["var_new"], fx["var_now"], float(fx["dt"]))}
    if name.startswith("pert"):
        return pert_tend(lib, fx)
    if name.startswith("apply"):
        return apply_tend(lib, fx)
    tap = taper(lib, fx["height"])
    dt = float(fx["dt"])
    # u and v: ICON copies the turbulence tendency inside the index range only (mo_nh_interface_nwp.f90:1499-1505)
    fast = [calc_tend(lib, fx["temp"], fx["temp_now"], dt)] + [np.where(ACTIVE[:, None], fx[k], np.nan) for k in ("ddt_u_turb", "ddt_v_turb")]
    fast += [calc_tend(lib, fx["tracer"][..., n], fx["tracer_now"][..., n], dt) for n in range(5 + int(fx["graupel"]))]
    fast += [np.full_like(fast[0], np.nan)] * (9 - len(fast))                   # no graupel: ICON has no such tendency
    mid = {"taper": tap, "rn_3d": taper_rn(lib, fx["rn"], tap), "fast": np.stack(fast, axis=-1)}
    out = pert_tend(lib, {**fx, **mid})
    return {**mid, **out, **apply_tend(lib, {**fx, "incr": out["incr"]})}


SETTINGS = ("graupel", "detrain", "kstart_moist", "dt")


def read(path):
    with np.load(path) as z:
        arrs = {k: z[k] for k in z.files}
    return {k.split("_", 1)[1]: v for k, v in arrs.items() if k.startswith("in_") or k == f"set_{k[4:]}" and k[4:] in SETTINGS}


def fixtures_mode(lib_path, out_dir, bank=None):
    lib, const = load(lib_path)
    print("ICON constants p0ref %r rd %r grav %r" % const)
    cases = {p.stem: read(p) for p in sorted(Path(bank).glob("*.npz"))} if bank else generate(const)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    total = 0
    for name, fx in cases.items():
        out = run_case(lib, name, fx)
        arrs = {("set_" if k in SETTINGS else "in_") + k: v for k, v in fx.items()} | {"out_" + k: v for k, v in out.items()}
        if name != "taper_rn" and "height" in fx and "rn" not in fx:
            written = {"taper": np.ones(out["taper"].shape, bool)}
        else:
            arrs["set_active"] = ACTIVE
            written = {k: np.broadcast_to(ACTIVE.reshape((NCOL,) + (1,) * (v.ndim - 1)), v.shape).copy() for k, v in out.items() if k != "taper"}
            written |= {k: np.ones(out[k].shape, bool) for k in ("taper", "tracer", "ddt_temp", "ddt_u_tot", "ddt_v_tot") if k in out}
            for k, last in (("incr", 5), ("fast", 8)):
                if k in out and not int(fx["graupel"]):
                    written[k][..., last] = False
        flush_subnormals(True)
        flushed = run_case(lib, name, fx)
        flush_subnormals(False)
        for k, v in [*out.items(), *flushed.items()]:            # finite where ICON writes, still NaN everywhere else
            if not (np.isfinite(v) == written[k]).all() or not np.isnan(v[~written[k]]).all():
                raise SystemExit(f"case {name}: {k} is not finite, or written where ICON writes nothing")
            if k.startswith("ddt_") and not np.array_equal(v[~ACTIVE], fx[k][~ACTIVE]):
                raise SystemExit(f"case {name}: {k} changed outside the index range")
        if name.endswith("_subnormal"):
            arrs |= {"flushed_" + k: v for k, v in flushed.items()}
            left = sum(int(((v.view(np.int64) << 1 != 0) & ((v.view(np.int64) & (2**63 - 1)) < 2**52)).sum()) for v in flushed.values())
            if left or all(v.tobytes() == flushed[k].tobytes() for k, v in out.items()):
                raise SystemExit(f"case {name}: the processor mode was not on while ICON ran ({left} subnormal results)")
        elif any(v.tobytes() != flushed[k].tobytes() for k, v in out.items()):
            raise SystemExit(f"case {name}: a subnormal intermediate number matters")
        low = sum(int(((np.abs(v) < np.finfo(float).tiny) & (v != 0)).sum()) for v in arrs.values() if v.dtype == np.float64)
        if (low > 0) != name.endswith("_subnormal"):
            raise SystemExit(f"case {name}: {low} subnormal numbers")
        np.savez_compressed(out_dir / f"{name}.npz", **arrs)
        total += (out_dir / f"{name}.npz").stat().st_size
        print(f"case {name}: " + ", ".join(f"{k}{v.shape}" for k, v in out.items()) + (f"; {low} subnormal numbers" if low else ""))
    print(f"RESULT fixtures {len(cases)} cases, {total} bytes, written to {out_dir}")


def compare(a, b):
    a, b = Path(a), Path(b)
    names = sorted(p.name for p in a.glob("*.npz"))
    bad = ["<files>"] if not names or names != sorted(p.name for p in b.glob("*.npz")) else []
    n = 0
    for f in names if not bad else ():
        with np.load(a / f) as x, np.load(b / f) as y:
            if sorted(x.files) != sorted(y.files):
                bad.append(f"{f}:<keys>")
                continue
            for k in x.files:
                n += 1
                if x[k].dtype != y[k].dtype or x[k].shape != y[k].shape or x[k].tobytes() != y[k].tobytes():
                    bad.append(f"{f}:{k}")
    print(f"RESULT compare {a.name} vs {b.name}: {len(names)} files, {n} arrays, " + ("BITWISE" if not bad else f"DIFFERENT {bad}"))
    return bad


def selftest(lib_path, d):
    import shutil
    import tempfile
    lib, _ = load(lib_path)
    with tempfile.TemporaryDirectory() as t:
        shutil.copytree(d, Path(t) / "flipped")
        f = Path(t) / "flipped" / "pert_graupel1_detrain1.npz"
        with np.load(f) as z:
            arrs = {k: z[k] for k in z.files}
        x = arrs["out_incr"]
        x.view(np.int64)[8, 3, 2] ^= 1
        np.savez_compressed(f, **arrs)
        ok = compare(d, Path(t) / "flipped") == ["pert_graupel1_detrain1.npz:out_incr"]
    print("RESULT selftest one flipped bit " + ("REPORTED" if ok else "MISSED"))

    def changed(run, fx, key, j):
        """Which outputs move when one field of one input is doubled."""
        fx2 = {k: np.array(v) for k, v in fx.items()}
        fx2[key][..., j] = 2.0 * fx2[key][..., j] + 1e-9
        a, b = run(lib, fx), run(lib, fx2)
        return {(k, m) if a[k].ndim == 3 else k for k in a for m in range(a[k].shape[2] if a[k].ndim == 3 else 1)
                if (a[k][..., m] if a[k].ndim == 3 else a[k]).tobytes() != (b[k][..., m] if a[k].ndim == 3 else b[k]).tobytes()}

    wrong = []
    for g in (0, 1):
        for det in (0, 1):
            fx = pert_inputs(20, g, det)
            for j in range(9):
                want = {("ddt_temp", "ddt_u_tot", "ddt_v_tot")[j]} if j < 3 else {("incr", j - 3)} if j < 8 or g else set()
                wrong += [("fast", j, g, det)] if changed(pert_tend, fx, "fast", j) != want else []
            for j in range(5):
                want = {("incr", j)} if j < 3 or det else set()
                wrong += [("conv", j, g, det)] if changed(pert_tend, fx, "conv", j) != want else []
        fx = apply_inputs(21, g, 1, 20.0)
        for key, n in (("incr", 6), ("tracer", 7 + g)):
            for j in range(n):
                want = {("tracer", j)} if key == "tracer" or j < 5 + g else set()
                wrong += [(key, j, g)] if changed(apply_tend, fx, key, j) != want else []
    edge = {}
    for n in ("taper_edge_below", "taper_edge_above"):          # one double apart: ICON must choose another level for 50 and for 100 hPa
        with np.load(Path(d) / f"{n}.npz") as z:
            edge[n] = (int((z["out_taper"] == 0).sum()), int((z["out_taper"] < 1).sum()))
    edges = edge == {"taper_edge_below": (3, 5), "taper_edge_above": (2, 4)}
    print(f"RESULT selftest levels above (50, 100) hPa, interfaces one double below or above: {edge} {'AS DESIGNED' if edges else 'WRONG'}")
    with np.load(Path(d) / "taper_rn.npz") as z:                # the time weight in time_interpol_rn is exactly 1, so it only multiplies
        r3, rn, tap = z["out_rn_3d"][ACTIVE], z["in_rn"][ACTIVE], z["in_taper"]
    weight = r3.tobytes() == (rn[:, None] * tap).tobytes()
    print(f"RESULT selftest rn_3d = rn * taper, minus zero included: {'BITWISE' if weight else 'DIFFERENT'}")
    order = True                                                # configure_sppt keeps nothing from one call to the next
    for f in sorted(Path(d).glob("taper_*.npz"), reverse=True):
        with np.load(f) as z:
            order &= "in_height" not in z.files or taper(lib, z["in_height"]).tobytes() == z["out_taper"].tobytes()
    print(f"RESULT selftest height tables in the opposite order: {'BITWISE' if order else 'DIFFERENT'}")
    # the updates in place: with r = 0.5 and all other inputs 1, exactly the cells ICON treats must move
    n, k0 = 4, 2
    one = {"rn_3d": np.full((NCOL, n), 0.5), "fast": np.ones((NCOL, n, 9)), "conv": np.ones((NCOL, n, 5)), "rho_atm": np.ones((NCOL, n)),
           "incr": np.ones((NCOL, n, 6)), "tracer": np.ones((NCOL, n, 8)), "graupel": 1, "detrain": 1, "kstart_moist": k0 + 1, "dt": 1.0}
    one |= {k: np.ones((NCOL, n)) for k in ("ddt_temp", "ddt_u_tot", "ddt_v_tot")}
    p, t = pert_tend(lib, one), apply_tend(lib, one)["tracer"]
    cells = np.broadcast_to(ACTIVE[:, None], (NCOL, n))
    range_ok = all(((p[k] != 1.0) == cells).all() for k in ("ddt_temp", "ddt_u_tot", "ddt_v_tot")) and all(
        ((t[..., j] != 1.0) == (cells & (np.arange(n) >= k0) & (j < 6))).all() for j in range(8))
    print(f"RESULT selftest cells changed in place: {'EXACTLY THE INDEX RANGE' if range_ok else 'OTHERS'}")
    print(f"RESULT selftest wiring of 9 fast, 5 convective, 6 increment and 7 or 8 tracer fields: {'AS NAMED' if not wrong else wrong}")
    return ok and edges and weight and order and range_ok and not wrong


def census(d):
    for p in sorted(Path(d).glob("*.npz")):
        with np.load(p) as z:
            a = {k: z[k] for k in z.files}
        line = []
        if "out_taper" in a:
            t = a["out_taper"]
            line.append(f"taper: {int((t == 0).sum())} levels 0, {int(((t > 0) & (t < 1)).sum())} in the ramp, {int((t == 1).sum())} levels 1")
        if "out_incr" in a:
            r = (a["in_rn_3d"] if "in_rn_3d" in a else a["out_rn_3d"])[ACTIVE]
            line.append(f"rn: {int((r == 0).sum())} zero, {int((r < 0).sum())} negative, {int((r > 0).sum())} positive, {int((r <= -1).sum())} with 1 + rn <= 0")
        if "out_tracer" in a:
            tr, k0, n = a["in_tracer"], int(a["set_kstart_moist"]) - 1, 5 + int(a["set_graupel"])
            s = tr.copy()
            inc = (a["in_incr"] if "in_incr" in a else a["out_incr"])[..., :n] * float(a["set_dt"])
            s[ACTIVE, k0:, :n] = (inc + tr[..., :n])[ACTIVE, k0:]
            neg = s < 0
            line.append(f"clip: {int(neg.sum())} of {s.size} values negative before the clip ({int(neg[~ACTIVE].sum())} in columns outside the index range, "
                        f"{int(neg[ACTIVE][:, :k0].sum())} above kstart_moist, {int(neg[..., n:].sum())} in tracers that are not water), {int((s == 0).sum())} exactly zero; "
                        f"{int((a['out_tracer'] < 0).sum())} negative after it")
        n_low = {k[8:]: int((v.view(np.int64) != a["out_" + k[8:]].view(np.int64))[np.isfinite(v)].sum()) for k, v in a.items() if k.startswith("flushed_")}
        if n_low:
            line.append(f"values that change when subnormal numbers count as zero: {n_low}")
        print(f"census {p.stem}: " + "; ".join(line or ["no branch on a value"]))


# routines of the port: (source file, routine) -> first line in the released file
ROUTINES = {("mo_sppt_core.f90", n) for n in ("time_interpol_rn", "calc_tend", "pert_tend", "apply_tend")} | {
    ("mo_sppt_config.f90", "configure_sppt"), ("mo_fortran_tools.F90", "negative2zero_4d_dp")}
_STRIDE = "compiler-generated: the stride of an assumed-shape argument is zero (never the case); no branch of ICON"
_ALLOC = "an allocation fails, or the array is already allocated: no arithmetic"
REASONS = {     # (file, first line, last line): why no fixture reaches it
    ("mo_sppt_core.f90", 46, 47): _STRIDE, ("mo_sppt_core.f90", 152, 152): _STRIDE, ("mo_sppt_core.f90", 195, 195): _STRIDE,
    ("mo_fortran_tools.F90", 2135, 2135): _STRIDE, ("mo_sppt_config.f90", 96, 96): _STRIDE,
    ("mo_sppt_config.f90", 130, 130): "a domain without SPPT: the caller's choice, not part of the port",
    ("mo_sppt_config.f90", 151, 156): _ALLOC, ("mo_sppt_config.f90", 216, 217): _ALLOC,
    ("mo_sppt_config.f90", 253, 257): "a printed message (msg_level >= 10): no arithmetic",
    ("mo_sppt_config.f90", 263, 265): "size of the coarse grid of the random pattern: not part of the port (vote Z1)",
    ("mo_sppt_config.f90", 272, 272): "compiler-generated release of a local array at the end of the routine"}


def coverage(files):
    unexplained, seen = 0, set()
    for f in files:
        rows, src = [], Path(f).name.split(".gcov")[0]
        for line in Path(f).read_text().splitlines():
            m = re.match(r"\s*([-#=\d*]+):\s*(\d+):(.*)$", line)
            if m and m[2] != "0":
                rows.append([m[1], int(m[2]), m[3], []])
            elif line.startswith("branch") and rows:
                rows[-1][3].append(line.split(None, 2)[2])
        for s, name in sorted(ROUTINES):
            if s != src:
                continue
            seen.add((s, name))
            beg = next(i for i, r in enumerate(rows) if re.match(rf"\s*SUBROUTINE\s+{name}\s*\(", r[2], re.I))
            end = next(i for i, r in enumerate(rows) if re.match(rf"\s*END\s+SUBROUTINE\s+{name}\b", r[2], re.I))
            body = rows[beg:end + 1]
            run = [r for r in body if r[0] != "-"]
            dead = [r for r in run if r[0][0] in "#="]
            br = [(r[1], i, o, r[2]) for r in body for i, o in enumerate(r[3]) if r not in dead]
            nb = [b for b in br if b[2].startswith(("never", "taken 0"))]
            print(f"== {name} ({s}:{body[0][1]}-{body[-1][1]}): {len(run) - len(dead)} of {len(run)} lines run, "
                  f"{len(br) - len(nb)} of {len(br)} branch outcomes taken")
            for ln, what, text in [(r[1], "LINE", r[2]) for r in dead] + [(b[0], f"BRANCH {b[1]}", b[3]) for b in nb]:
                why = next((w for (s2, a, b), w in REASONS.items() if s2 == s and a <= ln <= b), None)
                unexplained += why is None
                print(f"  UNCOVERED {s}:{ln} {what}: {why or 'NO REASON GIVEN'} |{text.strip()}")
    if seen != ROUTINES:
        raise SystemExit(f"no gcov report for {sorted(ROUTINES - seen)}")
    print(f"RESULT coverage: {unexplained} unreached lines or branches without a reason")
    return unexplained


def uninit(lib_a, lib_b):
    tables = {"top at 20 km, below 50 hPa (k50, p50 never set)": stretched(60, 20000.0, 20.0),
              "top at 14 km, below 100 hPa (k50, k100, p50, p100 never set)": stretched(30, 14000.0, 60.0),
              "lowest half level at 2 km, above 870 hPa (k870 never set)": stretched(30, 20000.0, 60.0) + 2000.0}
    libs, differ = [load(p)[0] for p in (lib_a, lib_b)], []
    for what, h in tables.items():
        a, b = (taper(lib, h) for lib in libs)
        differ.append(a.tobytes() != b.tobytes())
        print(f"RESULT uninit {what}: preset 0 -> {int((a == 0).sum())} levels 0, {int((a == 1).sum())} levels 1; preset 999 -> "
              f"{int((b == 0).sum())} levels 0, {int((b == 1).sum())} levels 1; {'DIFFERENT' if differ[-1] else 'SAME'}")
    return all(differ)


if __name__ == "__main__":
    mode, args = sys.argv[1], sys.argv[2:]
    if mode == "fixtures":
        fixtures_mode(*args)
    elif mode == "compare":
        sys.exit(4 if compare(*args) else 0)
    elif mode == "selftest":
        sys.exit(0 if selftest(*args) else 1)
    elif mode == "census":
        census(*args)
    elif mode == "coverage":
        sys.exit(1 if coverage(args) else 0)
    elif mode == "uninit":
        sys.exit(0 if uninit(*args) else 1)
    else:
        raise SystemExit(f"unknown mode {mode!r}")
