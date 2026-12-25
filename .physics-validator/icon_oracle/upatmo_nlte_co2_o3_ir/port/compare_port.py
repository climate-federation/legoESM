"""The JAX port (radiation/icon_upatmo_nlte.py) at its hard limit (all widths 0) against the banked compiled-ICON cases,
bitwise.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python compare_port.py BANKED_DIR [--mutants]
    JAX_ENABLE_X64=1 python compare_port.py BANKED_DIR --shipped

The port's ``_exp`` and ``_log`` are swapped for glibc's (the AES graupel harness's hook).  Bitwise = same shape, type and
bytes, except that a NaN equals a NaN whatever its sign and payload (vote B10; results: only in heat_probe; tables: the
entries ICON leaves unset).  ICON's 1-based index from intp_coeffs and its list of sunlit columns are translated here
(votes B6, B9).
--mutants   plants the one-site faults MUTANTS in a copy of the port, one at a time: each must make an array of some case
            differ.  A crash is not counted as noticed, it ends the run.
--shipped   the hard limit of the module as it is, with XLA's exp and log: prints the largest differences, no pass or fail (vote B12).
Exit status 4 = completed, not bitwise.  Decisive lines start with RESULT.
"""
import argparse
import functools
import importlib.util
import os
import pathlib
import platform
import subprocess
import sys
import types

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics.radiation import icon_upatmo_nlte as PORT

from legoesm import constants

jax.config.update("jax_enable_x64", True)
HERE = pathlib.Path(__file__).resolve().parent
MISMATCH_EXIT = 4
CASES = ("tables", "intp_lin", "intp_spl", "intp_coeffs", "set_co2", "matrix", "recurrence", "escape", "nir", "nir_bands",
         "heat_nodes", "heat_bands", "heat_tops", "heat_call_other", "heat_call_icon", "heat_call_list", "heat_call_count",
         "heat_offline", "heat_dark", "heat_gas", "heat_probe", "heat_deep")
COLUMNS = ("p", "t", "co2", "co2col", "o3", "o2", "o", "n2", "am", "cp", "prmu0")
_LIN = "y1 + (y1 - y0) / (xn[k] - xn[k - 1]) * (x - xn[k])"
# name -> (text of the port, replacement); each site occurs exactly once
MUTANTS = {
    "intp_lin: a node counts to the interval below": ("jnp.sum(xn <= x)", "jnp.sum(xn < x)"),
    "intp_lin: multiplies before it divides": (_LIN, "y1 + (y1 - y0) * (x - xn[k]) / (xn[k] - xn[k - 1])"),
    "intp_lin: jnp.interp": (_LIN, "jnp.interp(x, xn, yn)"),
    "intp_coeffs: a node counts to the interval above": ("jnp.sum(xn < x)", "jnp.sum(xn <= x)"),
    "intp_with_coeffs: from the lower node": ("(yn[k] - yn[k - 1]) * f + yn[k]", "(yn[k] - yn[k - 1]) * (1.0 + f) + yn[k - 1]"),
    "intp_spl: a node counts to the interval above": ("jnp.sum(x1 < x2)", "jnp.sum(x1 <= x2)"),
    "sign test: differing signs taken as minus": ("negative == 4]", "negative >= 1]"),
    "extra level also for a top at 16.5": ("short = x[-1] < _X_RECURRENCE_END", "short = x[-1] <= _X_RECURRENCE_END"),
    "CO2 column at 16.5 in double precision": ("float(np.float32(31.725366))", "31.725366"),
    "other level clipped one too high": ("np.maximum(_I + _OFFSETS, 0)", "np.maximum(_I + _OFFSETS, 1)"),
    "matrix grid one level too low": ("_X_TEMP[37:51]", "_X_TEMP[36:50]"),
    "Planck exponent by division": ("_exp(tinv * _CO2_PLANCK_K)", "_exp(_CO2_PLANCK_K / t)"),
    "O3 exponent by division": ("_exp(tinv * _O3_PLANCK_K)", "_exp(_O3_PLANCK_K / t)"),
    "recurrence: factors in the order of the escape formula": (
        "h * co2[1:] * (1.0 - lam[1:]) / am[1:] * _HEAT", "_HEAT / am[1:] * co2[1:] * (1.0 - lam[1:]) * h"),
    "atomic oxygen by log1p": ("_log(o + 1.0)", "jnp.log1p(o)"),
    "O2 and N2 swapped": (
        "_log_gas(o2), _log(o + 1.0), logco2, _log_gas(n2)", "_log_gas(n2), _log(o + 1.0), logco2, _log_gas(o2)"),
    "x = 16.5 by the escape formula": ("x <= _X_RECURRENCE_END, intp_lin", "x < _X_RECURRENCE_END, intp_lin"),
    "far-infrared fade-in to 10.57 in double precision": ("float(np.float32(10.57))", "10.57"),
    "weight before the heat capacity": ("hfir / (_CP_SI_TO_CGS * cp) * weight", "hfir * weight / (_CP_SI_TO_CGS * cp)"),
    "no near-infrared heating at x = 14": ("(x <= _X_NIR_END)", "(x < _X_NIR_END)"),
    "factors of the two upper levels swapped": ("[0.667, 0.333]", "[0.333, 0.667]"),
    "sunlit columns by the cosine only": ("if sunlit is None:", "if True:"),
}


def script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


glibc_hook = script("nlte_aes_compare_port", HERE.parents[1] / "aes_muphys" / "port" / "compare_port.py").glibc_hook


def load_port(mutant=None):
    """A copy of the port with glibc's exp and log; ``mutant``: with that one source site replaced."""
    src = pathlib.Path(PORT.__file__).read_text()
    if mutant is not None:
        old, new = MUTANTS[mutant]
        if src.count(old) != 1:
            raise SystemExit(f"mutant {mutant!r}: {src.count(old)} sites match, expected 1")
        src = src.replace(old, new)
    m = types.ModuleType("icon_upatmo_nlte_under_test")
    m.__file__ = PORT.__file__
    exec(compile(src, PORT.__file__, "exec", dont_inherit=True), m.__dict__)
    m._exp, m._log = glibc_hook("exp", 1), glibc_hook("log", 1)
    return m


def load(directory, name):
    """(inputs, ICON's outputs) of one case."""
    with np.load(pathlib.Path(directory) / f"{name}.npz") as z:
        return tuple({k[len(p):]: z[k] for k in z.files if k.startswith(p)} for p in ("in_", "out_"))


def tables(port, ref):
    """What the port holds of ICON's module arrays and constants, each once.  Not in the port: the tables from x = 2 up
    (*_full), of which ICON uses the part from 9.25 up, co2coltop (unused in ICON), the fixture generator's constants."""
    grids = {"xmb": port._X_TEMP[:37], "xm": port._X_MATRIX, "xma": port._X_TEMP[51:], "xco2": port._X_CO2,
             "xrf": port._X_RECURRENCE, "xnir": port._X_NIR, "ig": port._OFFSETS.astype(float)}
    numbers = {"xzerofir": port._X_FIR_START, "xonefir": port._X_FIR_FULL, "xzeronir": port._X_NIR_FADE[0],
               "xonenir": port._X_NIR_FADE[1], "one_third": port._ONE_THIRD}
    with np.load(port.ICON_NLTE_TABLE_FILE) as z:
        arrays = {k: z[k] for k in z.files}
    beyond = port._ON_TEMP_GRID[:port._N_O3] >= 45                  # ICON's so3(46:) = 0, :1532 (vote B14)
    if not (beyond.any() and np.all(arrays["ao3"][beyond] == 0.0)):
        raise SystemExit("an O3 coefficient reaches x = 11.25: the port must set the exponential to 0 there")
    return ([(k, v, ref[k]) for d in (grids, arrays) for k, v in d.items()]
            + [(k, np.float64(v), ref[f"const_{k}"]) for k, v in numbers.items()])


def sunlit_mask(z):
    """ICON's optional list (1-based) and count as the port's mask; no list: None.  A count alone is overwritten by ICON."""
    if not z["have_idx"]:
        return None
    used = z["idx"][:int(z["nsun"])] if z["nsun"] >= 0 else z["idx"]
    if len(set(used.tolist())) != used.size:                        # ICON would heat such a column twice
        raise SystemExit("a column is listed twice")
    return np.isin(np.arange(1, z["prmu0"].size + 1), used)


def run(port, name, z, config=None):
    """The port's outputs of one case under ICON's names; ``config``: default the hard limit."""
    config = port.IconNlteConfig(**port.ICON_NLTE_HARD_LIMIT) if config is None else config
    x = {k: jnp.asarray(v) for k, v in z.items() if v.dtype.kind == "f"}
    if name == "intp_lin":
        y = np.full(z["x"].size, np.nan)
        for b in range(4):                                          # bit 0: below given, bit 1: above given
            r = z["bounds"] == b
            y[r] = jax.jit(port.intp_lin)(x["x"][r], x["xn"][r], x["yn"][r], x["below"][r] if b & 1 else None,
                                          x["above"][r] if b & 2 else None)
        return {"y": y}
    if name == "intp_spl":
        return {"y": jax.jit(port.intp_spl)(x["x1"], x["y1"], x["x2"])}
    if name == "intp_coeffs":
        f, k = jax.jit(port.intp_coeffs)(x["x"], x["xn"])
        y = jax.jit(port.intp_with_coeffs)(x["x"], x["xn"], x["yn"], f, k)
        return {"f": f, "k": np.where(k > 0, k + 1, 0).astype(np.int32), "y": y}
    if name == "set_co2":
        return jax.jit(jax.vmap(functools.partial(port.nlte_set_co2, config=config)))(x["x"], x["logco2"], x["logco2col"])._asdict()
    if name == "matrix":
        t = jnp.concatenate([x["tb"], x["t"], x["ta"]], axis=1)
        return {"h": jax.jit(jax.vmap(port.nlte_matrix))(x["amat"], x["bmat"], t, x["o3"])}
    gases = ("t", "am", "o2", "o", "co2", "n2")
    if name == "recurrence":
        out = jax.jit(jax.vmap(port.nlte_recurrence))(*(x[k] for k in ("al", "hb", "xrf", *gases)))
        return dict(zip(("h", "flux"), out))
    if name == "escape":
        return {"h": jax.jit(jax.vmap(port.nlte_escape))(*(x[k] for k in ("flux", "x", *gases)))}
    if name in ("nir", "nir_bands"):
        kernel = jax.jit(jax.vmap(functools.partial(port.nlte_nir, config=config)))
        return {"hnir": kernel(*(x[k] for k in ("prmu0", "x", "logco2", "logco2col", "co2x", "co2colx", "hnir")))}
    kernel = jax.jit(port.icon_nlte_heating, static_argnames=("offline", "config"))         # compiled once per shape and setting
    out = kernel(*(x[k] for k in COLUMNS), sunlit=sunlit_mask(z), offline=bool(z["offline"] == 1), config=config)
    return {"phnlte": out.dtdt, "sclrlw": out.lw_factor}


def triples(port, directory, name):
    """[(array, port, ICON)] of one case; except for ``tables`` every array of the bank must be there."""
    z, ref = load(directory, name)
    if name == "tables":
        return tables(port, ref)
    got = run(port, name, z)
    if got.keys() != ref.keys():
        raise SystemExit(f"{name}: port gives {sorted(got)}, bank has {sorted(ref)}")
    return [(k, np.asarray(got[k]), ref[k]) for k in ref]


def different(got, ref):
    """Elements that are not bitwise equal (vote B10), or None if shape or type differ."""
    got, ref = np.asarray(got), np.asarray(ref)
    if got.shape != ref.shape or got.dtype != ref.dtype:
        return None
    if got.dtype.kind != "f":
        return got != ref
    return (got.view(np.int64) != ref.view(np.int64)) & ~(np.isnan(got) & np.isnan(ref))


def failures(port, directory, name, report=True):
    """(arrays that differ, arrays) of one case."""
    bad, rows = [], triples(port, directory, name)
    for k, got, ref in rows:
        d = different(got, ref)
        if d is None or d.any():
            bad.append(k)
            if report:
                where = tuple(map(int, np.argwhere(d)[0])) if d is not None else (np.shape(got), np.shape(ref))
                print(f"  DIFF {name}/{k}: {'shape or type' if d is None else int(d.sum())} of {np.size(ref)}, first at {where}"
                      + ("" if d is None else f": port {np.asarray(got)[where]!r} ICON {np.asarray(ref)[where]!r}"))
    return bad, len(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("banked")
    ap.add_argument("--mutants", action="store_true")
    ap.add_argument("--shipped", action="store_true")
    a = ap.parse_args()
    if constants.p_ref != 100000.0:
        raise SystemExit("constants.p_ref is not ICON's 100000 Pa")
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} node {platform.node()}")
    if a.shipped:
        for name in CASES[1:]:
            text = []
            for k, got, ref in triples(PORT, a.banked, name):
                if not np.array_equal(np.isnan(got), np.isnan(ref)):
                    raise SystemExit(f"{name}/{k}: NaN at other places")
                with np.errstate(invalid="ignore"):
                    gap = np.nanmax(np.abs(got - ref)) / np.nanmax(np.abs(ref))
                text.append(f"{k} {gap:.1e}")
            print(f"RESULT shipped {name}: {', '.join(text)}")
        print("RESULT shipped: largest difference / largest value of the array")
        return 0
    port, good, total = load_port(), 0, 0
    for name in CASES:
        bad, n = failures(port, a.banked, name)
        good, total = good + n - len(bad), total + n
        print(f"RESULT {name}: " + (f"DIFFERENT {bad}" if bad else f"BITWISE ({n} arrays)"), flush=True)
    print(f"RESULT hard port: {len(CASES)} cases, {good}/{total} arrays bitwise")
    ok = good == total
    if a.mutants and ok:
        alive = []
        for m in MUTANTS:
            port = load_port(m)
            noticed = next((f"{c} {bad}" for c in CASES if (bad := failures(port, a.banked, c, report=False)[0])), None)
            print(f"RESULT mutant {m!r}: noticed by {noticed or 'NO CASE'}", flush=True)
            alive += [] if noticed else [m]
        print(f"RESULT mutants: {len(MUTANTS) - len(alive)}/{len(MUTANTS)} noticed; not noticed: {alive or 'none'}")
        ok = not alive
    return 0 if ok else MISMATCH_EXIT


if __name__ == "__main__":
    sys.exit(main())
