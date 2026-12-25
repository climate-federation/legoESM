"""JAX port (radiation/icon_upatmo_heating.py) against the banked output of the compiled ICON routines, hard form
(``ICON_UPATMO_HEATING_HARD_LIMIT``; the distance of the smooth default to it is smooth_gaps.py's subject).

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python compare_port.py BANK [--mutants] [--measure]

Every call of every case, the port jitted, with glibc's exp / log10 / sin in the port's hooks.  BITWISE = same shape, dtype
and bytes (so -0 is not +0); a NaN must sit where ICON has one, its payload is not compared.  No tolerance.  A call with an
invalid solar option must raise ValueError; ICON's banked error codes must be those the Fortran text gives.  Not compared,
because they are inputs of the port: the distance and the seconds.  With an invalid ORBIT option ICON's tendency is
undefined and not banked: the port, which has no orbit, must only accept such a call.

One exception, counted: XLA on the CPU sets subnormal numbers to 0.  An extreme-UV value may be +0 where ICON's is not if
ICON's sum over the bands, before it is scaled to K/s, is subnormal (below 2.2e-308).  So everything runs a second time
WITHOUT XLA: the same functions of the port with numpy in place of jax.numpy (``no_xla``), and there every value of the
bank must be bitwise, without exception.

ICON's column list and column range become the mask ``sunlit`` (``column_mask``); a call without either leaves the search
for mu0 > 0 to the port.
--mutants  control: change one operation at a time (MUTANTS: the port, or the translation of the column list) and rerun
           the cases of its routine; every change must be seen.  Refused unless the unchanged port is bitwise.
--measure  no verdict: distance to ICON of the port as shipped (XLA's own functions), in float64 and in float32
Lines starting with RESULT carry the verdict.  Exit status 0 = bitwise (or all mutants seen), 4 = not, 1 = a crash or a
bank with unexpected content."""
import argparse
import contextlib
import functools
import importlib.util
import inspect
import json
import math
import os
import platform
import subprocess
import sys
import types
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from legoesm.atmosphere.physics.radiation import icon_upatmo_heating as iu  # noqa: E402

HERE = Path(__file__).resolve().parent
MISMATCH_EXIT = 4
TINY = np.finfo(np.float64).tiny


def load(name, path):
    """The file as module ``name``, which does not go into sys.modules: other schemes have files of the same names."""
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


fx = load("upatmo_rad_fixtures", HERE.parent / "fixtures.py")
glibc_hook = load("aes_muphys_compare_port", HERE.parents[1] / "aes_muphys" / "port" / "compare_port.py").glibc_hook

ACTIVITY = {1: "norm", 2: "low", 3: "high", 4: "transient"}                            # isolvar
DATA = {1: "rottman", 2: "lean"}                                                       # isolvardat
TABLES = dict(al="_EUV_WAVELENGTH", so2="_EUV_SIGMA_O2", sn2="_EUV_SIGMA_N2", so="_EUV_SIGMA_O", f74113="_EUV_F74113",
              ai="_EUV_ACTIVITY_SLOPE")
# port argument <- ICON argument
SRBC = dict(pressure="ppf", cos_zenith="prmu0", molar_mass="am", cp="cp", vmr_o2="zo2", column_o2="tto2")
EUV = dict(cos_zenith="prmu0", vmr_o2="zo2", vmr_n2="zn2", vmr_o="zo", column_o2="tto2", column_n2="ttn2",
           column_o="ttox", molar_mass="amu", cp="cp")
NO = dict(vmr_o="zo", vmr_no="zno", cp="cp", temperature="tm1", pressure="apm1", molar_mass="amu")


HARD = iu.ICON_UPATMO_HEATING_HARD_LIMIT


def config(kw, smooth=HARD):
    """The port's configuration for one ICON call; ``smooth``: its width fields and ``continuum_expm1``."""
    act = ACTIVITY.get(int(kw["solvar_type"]), "unknown")
    data = int(kw.get("solvar_data", 2))
    # ICON does not look at the data set at normal activity; the port refuses an unknown one always (vote B3)
    data = "lean" if act == "norm" and data not in DATA else DATA.get(data, f"unknown {data}")
    return iu.IconUpatmoHeatingConfig(solar_activity=act, solar_data=data,
                                      solar_cycle="day27" if int(kw.get("solcyc_type", 2)) == 2 else "std", **smooth)


def column_mask(entry, kw):
    """The columns ICON computes, or None where it searches mu0 > 0 over all columns itself."""
    if not (kw["has_idx"] or kw["has_nsun"]) and (kw["jcs"], kw["jce"]) == (1, kw["kbdim"]):
        return None
    return fx.expected_mask(entry, {**kw, "has_start": 0, "has_end": 0})[:, 0]


def _loop(f, carry, xs):
    """lax.scan without XLA; the port's band sum has no stacked output"""
    for x in zip(*xs, strict=True):
        carry, _ = f(carry, x)
    return carry, None


@contextlib.contextmanager
def no_xla():
    """The port's functions on numpy arrays: IEEE arithmetic with subnormal numbers, the C library's exp, log10 and sin."""
    def libm(f):
        return lambda x: np.asarray(np.frompyfunc(f, 1, 1)(x), np.float64)
    switches = iu.fmax_gf10.__globals__
    keep, keep_jnp = dict(vars(iu)), switches["jnp"]
    vars(iu).update(jnp=np, jax=types.SimpleNamespace(lax=types.SimpleNamespace(scan=_loop, stop_gradient=lambda x: x)), _exp=libm(math.exp),
                    _log10=libm(math.log10), _sin=libm(math.sin))
    switches["jnp"] = np
    try:
        with np.errstate(all="ignore"):
            yield
    finally:
        vars(iu).update(keep)
        switches["jnp"] = keep_jnp


def kernel(entry, kw, port, dtype=np.float64, smooth=HARD):
    """``(f, a)``: the port's function of a dict of its traced inputs, and these inputs, for one call of a heating routine"""
    asarray = iu.jnp.asarray
    static = dict(start_level=int(kw["istart"]) if kw["has_start"] else 1, end_level=int(kw["iend"]) if kw["has_end"] else None)
    if entry != "no":
        mask = column_mask(entry, kw)
        static.update(sunlit=None if mask is None else asarray(mask), config=config(kw, smooth))
    f, names = dict(srbc=(iu.icon_srbc_heating, SRBC), euv=(iu.icon_euv_heating, EUV), no=(iu.icon_no_heating, NO))[entry]
    a = {k: asarray(np.asarray(kw[v]), dtype) for k, v in names.items()}
    if entry == "euv":
        a.update({k: asarray(port[k][0], dtype) for k in ("dist_sun", "seconds")})
    return lambda a: f(**a, **static), a


def run(entry, kw, port, dtype=np.float64, smooth=HARD):
    """The port's result for one call, in the hard form unless ``smooth`` says otherwise; jitted unless the port runs without XLA."""
    jit = jax.jit if iu.jnp is jnp else lambda f: f
    if entry == "euv_flux":
        out = jit(functools.partial(iu.icon_euv_flux, config=config(kw)))(port["seconds"][0])
    elif entry == "euv_flux_sq":
        out = iu.icon_euv_flux_sq(config(kw))
    else:
        f, a = kernel(entry, kw, port, dtype, smooth)
        out = jit(f)(a)
    if iu.jnp is np and not isinstance(out, np.ndarray):
        raise SystemExit(f"{entry}: the run without XLA returned {type(out)}")
    out = np.asarray(out)
    if entry == "no":                                                                  # column range: not ported
        inside = (np.arange(1, kw["kbdim"] + 1) >= kw["jcs"]) & (np.arange(1, kw["kbdim"] + 1) <= kw["jce"])
        out = np.where(inside[:, None], out, np.zeros((), out.dtype))
    return out


def invalid_solar(entry, kw):
    """ICON rejects the solar option (srbc:147-169, euv:344-359, :428-436)."""
    act = int(kw["solvar_type"])
    return act not in (1, 2, 3) or (entry == "srbc" and act != 1 and int(kw["solvar_data"]) not in DATA)


def refused(call):
    try:
        call()
    except ValueError as e:
        if not str(e).startswith("IconUpatmoHeatingConfig"):
            raise
        return True
    return False


class Bank:
    def __init__(self, path):
        self.path, self.meta = path, json.loads((path / "meta.json").read_text())
        if sorted(self.meta) != sorted(f.stem for f in path.glob("*.npz")):
            raise SystemExit("the .npz files do not match meta.json")

    def calls(self, name):
        """(label, arguments as passed to ICON, distance and seconds, outputs) of each call of a case"""
        z, calls = np.load(self.path / f"{name}.npz"), self.meta[name]["calls"]
        kw = {k[3:]: z[k] for k in z.files if k.startswith("in_")}
        kw = {k: v.item() if v.shape == (1,) else v for k, v in kw.items()}             # scalars are banked with one element
        for i, (label, over) in enumerate((calls or {"": {}}).items()):
            part = {p: {k[len(p) + 1:]: z[k][i] if calls else z[k] for k in z.files if k.startswith(p + "_")}
                    for p in ("port", "out")}
            over = {k: np.array(v, type(v[0]) if v else int) if isinstance(v, list) else v for k, v in over.items()}
            yield label, {**kw, **over}, part["port"], part["out"]


def difference(port, icon):
    """None if bitwise, else a description."""
    port, icon = np.ascontiguousarray(port), np.ascontiguousarray(icon)
    if port.shape != icon.shape or port.dtype != icon.dtype:
        return f"{port.shape} {port.dtype} instead of {icon.shape} {icon.dtype}"
    nan = np.isnan(icon)
    bad = (port.view(np.uint64) != icon.view(np.uint64)) & ~(nan & np.isnan(port))
    if not bad.any():
        return None
    a, b = np.abs(icon[bad]), np.abs(port[bad])
    with np.errstate(invalid="ignore", divide="ignore"):
        rel = np.abs(port[bad] - icon[bad]) / a
    return (f"{int(bad.sum())} of {icon.size} values differ, largest relative difference {np.nanmax(rel, initial=0.0):.2e}, ICON's values there "
            f"{np.nanmin(a, initial=np.inf):.2e} to {np.nanmax(a, initial=0.0):.2e}, the port's {np.nanmin(b, initial=np.inf):.2e} to "
            f"{np.nanmax(b, initial=0.0):.2e}")


def set_to_zero(kw, port, got, icon):
    """The one exemption: cells of an extreme-UV call where the port is +0 and ICON's sum over the bands is subnormal, not 0
    (heating = scale sum / (amu cp))"""
    scale = config(kw).euv_efficiency * iu.constants.N_A_icon / (1.0e4 * port["dist_sun"][0] ** 2)
    subnormal = (icon != 0.0) & (np.abs(icon) < TINY * scale / (kw["amu"] * kw["cp"]))
    return subnormal & (got == 0.0) & ~np.signbit(got)


COUNTS = "{} arrays compared, {} calls refused as in ICON, {} accepted without a banked result, {} subnormal cells set to 0"


def compare(bank, name, first_only=False):
    """(the four numbers of COUNTS, {call: difference}) of one case; ``first_only``: stop at a difference"""
    entry, count, bad = bank.meta[name]["entry"], np.zeros(4, int), {}
    if entry == "tables":
        for k, icon in np.load(bank.path / "tables.npz").items():
            count[0] += 1
            if d := difference(getattr(iu, TABLES[k.removeprefix("out_")]), icon):
                bad[k] = d
        return count, bad
    routine = entry.removesuffix("_error")
    for label, kw, port, out in bank.calls(name):
        if bad and first_only:
            break
        code = out.pop("ierr", None)
        results = list(out)
        if code is not None and code[0] != fx.expected_error(entry, kw):
            bad[label] = f"ICON's banked error code is {code[0]}, not {fx.expected_error(entry, kw)}"
            continue
        call = functools.partial(run, routine, kw, port or dict(dist_sun=[1.0], seconds=[0.0]))
        if routine != "no" and invalid_solar(routine, kw):
            count[1] += 1
            if not refused(call):
                bad[label] = "an invalid solar option is accepted"
            elif any(out[k].any() for k in results):
                bad[label] = "ICON's result is not zero"
        elif not results:
            count[2] += 1
            if refused(call):
                bad[label] = "a valid solar option is refused"
        else:
            got, icon = call(), out[results[0]]
            if routine == "euv" and iu.jnp is jnp:
                lost = set_to_zero(kw, port, got, icon)
                count[3] += lost.sum()
                got = np.where(lost, icon, got)
            count[0] += 1
            if d := difference(got, icon):
                bad[label] = d
    return count, bad


# name: (cases that are rerun, function, text, replacement)
_S, _E, _N = ("srbc_edges",), ("euv_single_gas",), ("no_columns",)
MUTANTS = {
    "srbc: product order": (("srbc_layer_column",), "icon_srbc_heating", "(_ERG_G_PER_J_KG * molar_mass * cp)", "(_ERG_G_PER_J_KG * (molar_mass * cp))"),
    "srbc: sign of the third exponential": (_S, "icon_srbc_heating", "- _SRC2_WEIGHT * f2 * _exp(-s3", "+ _SRC2_WEIGHT * f2 * _exp(-s3"),
    "srbc: log10 as a ratio of logarithms": (_S, "icon_srbc_heating", "_log10(fmax_gf10(pressure, _P_EFF_LOW))", "(jnp.log(pressure) / jnp.log(10.0))"),
    "srbc: tie at 1 Pa": (_S, "icon_srbc_heating", "pressure > _P_EFF_HIGH", "pressure >= _P_EFF_HIGH"),
    "srbc: tie at 0.01 Pa": (_S, "icon_srbc_heating", "pressure > _P_EFF_LOW", "pressure >= _P_EFF_LOW"),
    "srbc: tie at n2 = 1e18": (_S, "icon_srbc_heating", "n2 > _SRB_N2", "n2 >= _SRB_N2"),
    "srbc: mu0 floor dropped": (_S, "icon_srbc_heating", "fmax_gf10(cos_zenith, _MU0_MIN)", "cos_zenith"),
    "srbc: mu0 floor only with a list": (_S, "icon_srbc_heating", "fmax_gf10(cos_zenith, _MU0_MIN)",
                                         "(cos_zenith if sunlit is None else fmax_gf10(cos_zenith, _MU0_MIN))"),
    "srbc: Rottman and Lean swapped": (("srbc_layer_column",), "icon_srbc_heating", "config.solar_data]",
                                       "{'lean': 'rottman', 'rottman': 'lean'}[config.solar_data]]"),
    "euv: O2 and N2 columns swapped": (_E, "icon_euv_heating", "o2 * column_o2 + n2 * column_n2", "o2 * column_n2 + n2 * column_o2"),
    "euv: N2 and O columns swapped": (_E, "icon_euv_heating", "n2 * column_n2 + o * column_o", "n2 * column_o + o * column_n2"),
    "euv: O2 and O mixing ratios swapped": (_E, "icon_euv_heating", "f * (o2 * vmr_o2 + n2 * vmr_n2 + o * vmr_o)",
                                            "f * (o2 * vmr_o + n2 * vmr_n2 + o * vmr_o2)"),
    "euv: sign of the exponent": (_E, "icon_euv_heating", "_exp(-(s", "_exp((s"),
    "euv: division order": (_E, "icon_euv_heating", "(s * _AIR_MASS_MAX) / root", "s * (_AIR_MASS_MAX / root)"),
    "euv: distance to the first power": (_E, "icon_euv_heating", "(dist_sun * dist_sun)", "dist_sun"),
    "euv: bands summed in reverse": (_E, "icon_euv_heating", "dtype), bands)", "dtype), bands, reverse=True)"),
    "euv: tables in double precision": (("tables",), "_single", "np.array(v, np.float32)", "np.array(v, np.float64)"),
    "flux: 27-day cycle in the mean index too": (("euv_flux",), "icon_euv_flux", "        f107 = f107 *", "        f107a = f107 = f107 *"),
    "flux: sign of the reference index": (("euv_flux",), "icon_euv_flux", "- _EUV_F107_REF", "+ _EUV_F107_REF"),
    "flux: product order": (("euv_flux",), "icon_euv_flux", "_EUV_F74113 * (_EUV_HC + p * _EUV_ACTIVITY_SLOPE) / _EUV_WAVELENGTH",
                            "_EUV_F74113 * ((_EUV_HC + p * _EUV_ACTIVITY_SLOPE) / _EUV_WAVELENGTH)"),
    "flux_sq: minimum and maximum swapped": (("euv_flux_sq",), "icon_euv_flux_sq",
                                             '"low": _FISM2_SOLAR_MIN, "high": _FISM2_SOLAR_MAX', '"low": _FISM2_SOLAR_MAX, "high": _FISM2_SOLAR_MIN'),
    "flux_sq: wrong share at normal activity": (("euv_flux_sq",), "icon_euv_flux_sq", "_FISM2_SOLAR_MAX * _FISM2_MAX_FRACTION",
                                                "_FISM2_SOLAR_MAX * 0.25"),
    "no: sign": (_N, "icon_no_heating", "-emission", "emission"),
    "no: product order": (_N, "icon_no_heating", "* _NO_A10 * n_no * n_o", "* _NO_A10 * (n_no * n_o)"),
    "no: O and NO swapped": (_N, "icon_no_heating", "number * vmr_o, number * vmr_no", "number * vmr_no, number * vmr_o"),
    "sunlit: given mask ignored": (("srbc_options",), "_computed", " if sunlit is None else sunlit", ""),
    "sunlit: horizon included": (("euv_edges",), "_computed", "cos_zenith > 0.0", "cos_zenith >= 0.0"),
    "levels: last one dropped": (("no_options",), "_levels", "k <= last", "k < last"),
    "levels: not moved into the grid": (("no_options",), "_levels", "min(max(1, k), nlev)", "k"),
    "comparison: length of the column list ignored": (("srbc_options", "euv_options"), "column_mask", '{**kw, "has', '{**kw, "nsun": 1, "has_nsun": 0, "has'),
    "comparison: last column of a range dropped": (("srbc_options", "euv_options"), "column_mask", '{**kw, "has', '{**kw, "jce": kw["jce"] - 1, "has'),
}


def plant(name):
    """Change one function in memory; returns the undo."""
    _, fn, old, new = MUTANTS[name]
    space = globals() if fn == "column_mask" else vars(iu)
    keep = {k: space[k] for k in (fn, *TABLES.values()) if k in space}
    src = inspect.getsource(space[fn])
    if src.count(old) != 1:
        raise SystemExit(f"{name}: the text to change occurs {src.count(old)} times")
    exec(compile(src.replace(old, new), f"<mutant {name}>", "exec"), space)
    if fn == "_single":                                      # evaluated at import: build the tables again
        fresh = {"__name__": "mutant"}
        exec(compile(Path(iu.__file__).read_text().replace(old, new), f"<mutant {name}>", "exec"), fresh)
        space.update({t: fresh[t] for t in TABLES.values()})
    return lambda: space.update(keep)


def run_mutants(bank):
    blind = []
    for name, (cases, *_) in MUTANTS.items():
        undo = plant(name)
        seen = [f"{c} {label}: {d}" for c in cases for label, d in compare(bank, c, first_only=True)[-1].items()]
        undo()
        print(f"  {name}: " + ("; ".join(seen) or "NOT SEEN"))
        if not seen:
            blind.append(name)
    print(f"RESULT mutants: {len(MUTANTS) - len(blind)} of {len(MUTANTS)} planted changes are seen -> "
          + ("ALL SEEN" if not blind else f"NOT SEEN {blind}"))
    return MISMATCH_EXIT if blind else 0


def measure(bank):
    """Distance to ICON over all calls with a tendency, the zero O2 column excepted: against the largest value of the same
    column (every value counts), and against the value itself where the port is finite and not 0."""
    for dtype in (np.float64, np.float32):
        for name, m in bank.meta.items():
            if m["entry"] not in ("srbc", "euv", "no") or name in fx.NOT_FINITE:
                continue
            of_max = of_self = largest_lost = 0.0
            lost = cells = nonfinite = 0
            for _, kw, port, out in bank.calls(name):
                if m["entry"] != "no" and invalid_solar(m["entry"], kw):
                    continue
                got, icon = run(m["entry"], kw, port, dtype).astype(np.float64), np.abs(out["heat"])
                d, peak = np.abs(got - out["heat"]), np.broadcast_to(icon.max(axis=1, keepdims=True), icon.shape)
                zero, ok = (icon > 0.0) & (got == 0.0), np.isfinite(got) & (got != 0.0) & (icon > 0.0)
                cells, lost, nonfinite = cells + icon.size, lost + int(zero.sum()), nonfinite + int((~np.isfinite(got)).sum())
                largest_lost = max(largest_lost, icon[zero].max(initial=0.0))
                of_max = max(of_max, (d[peak > 0.0] / peak[peak > 0.0]).max(initial=0.0))
                of_self = max(of_self, (d[ok] / icon[ok]).max(initial=0.0))
            print(f"MEASURE as shipped {dtype.__name__} {name}: largest difference {of_max:.1e} of the column's largest value, {of_self:.1e} "
                  f"of the value itself where the port is not 0; {lost} of {cells} values are 0 and ICON's are not, at most {largest_lost:.1e} K/s; "
                  f"{nonfinite} not finite")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bank", type=Path)
    ap.add_argument("--mutants", action="store_true")
    ap.add_argument("--measure", action="store_true")
    a = ap.parse_args()
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__} numpy {np.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} "
          f"glibc functions {not a.measure} node {platform.node()}")
    bank = Bank(a.bank)
    if a.measure:
        measure(bank)
        return 0
    iu._exp, iu._log10, iu._sin = (glibc_hook(k, 1) for k in ("exp", "log10", "sin"))
    print("RESULT case sun: not compared, distance and seconds are inputs of the port")
    failed = False
    for how, context in (("jitted", contextlib.nullcontext), ("without XLA", no_xla)):
        total, differences = np.zeros(4, int), 0
        for name in bank.meta:
            if name == "sun":
                continue
            with context():
                count, bad = compare(bank, name)
            for label, d in bad.items():
                print(f"  {how} {name} {label}: {d}")
            total, differences = total + count, differences + len(bad)
            print(f"RESULT {how} {name}: {COUNTS.format(*count)} -> " + ("BITWISE" if not bad else "NOT BITWISE"))
        failed |= differences > 0
        print(f"RESULT {how} port-vs-oracle: {COUNTS.format(*total)}, {differences} differences -> "
              + ("ALL BITWISE" if not differences else "NOT BITWISE"))
    if failed:
        return MISMATCH_EXIT
    return run_mutants(bank) if a.mutants else 0


if __name__ == "__main__":
    sys.exit(main())
