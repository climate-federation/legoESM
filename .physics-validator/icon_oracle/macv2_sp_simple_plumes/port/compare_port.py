"""JAX port (radiation/icon_macv2sp.py) at the hard limit vs the banked compiled-ICON outputs.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python compare_port.py BANKED_DIR [--mutant NAME]

Every ``out_*`` array of every banked table is recomputed from the banked inputs and compared
byte for byte (dtype, shape, bytes: the sign of zero counts; vote H14).  XLA on CPU flushes
subnormal numbers to zero, so an oracle value below TINY is replaced by a zero of its sign
before the comparison and counted (vote S1); nothing else is adjusted and there is no
tolerance.  89 of the 92 arrays are ICON's; the other three are the year fractions of the AES dates,
which ICON does not return: they are compared with the harness's (``in_aes_year_fr``).  glibc's exp,
log, pow, sin and cos replace the port's hooks.  ``--mutant NAME`` changes ONE operation in the port's source text first (MUTANTS): the run must then end
"NOT ALL BITWISE" with exit status 4.
Exit status: 0 all bitwise, 4 a completed comparison with a difference, 1 a crash.
"""
import argparse
import functools
import hashlib
import importlib.util
import io
import os
import platform
import subprocess
import sys
import types
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics.radiation import icon_macv2sp as port

HERE = Path(__file__).resolve().parent
PORT = HERE.parents[3] / "packages/atmosphere/legoesm/atmosphere/physics/radiation/icon_macv2sp.py"
if Path(port.__file__).resolve() != PORT:          # the results are reported under this checkout's commit
    raise RuntimeError(f"the port imported is {port.__file__}, not {PORT}")
TABLES = ("real", "synthetic", "clamp", "switch")
MISMATCH_EXIT = 4

# name: (source text of the port that occurs exactly once, its replacement, what changes)
MUTANTS = {
    "f_order": ("(time_weight * table.ftr_weight) * gauss", "time_weight * (table.ftr_weight * gauss)",
                "T12: NWP feature factor in the AES order"),
    "pow4": ("return x2 * x2", "return (x2 * x) * x", "T3: order of the products in lfactor**4"),
    "wrap": ("_LON_WRAP_PLUME1_DEG = 260.0", "_LON_WRAP_PLUME1_DEG = 180.0", "T9: wrap threshold of plume 1"),
    "width_ge": ("east = delta_lon > 0.0", "east = delta_lon >= 0.0", "T10: side of a zero offset"),
    "sum_reverse": ("return prof, _seqsum_from(0.0, prof, 1)", "return prof, _seqsum_from(0.0, prof[:, ::-1], 1)",
                    "T15: beta_sum from the top level down"),
    "caod_bg": ("_CAOD_BG_0 = 0.02 ", "_CAOD_BG_0 = 0.0 ", "T16: start value of caod_bg"),
    "pow": ("return _pow(x, exponent)", "return _exp(exponent * _log(x))", "T1: pow as exp(y log x)"),
    "aes_doy_minus_one": ("((float(day_of_year) + ", "((float(day_of_year - 1) + ", "T7: AES day of year from 0"),
    "eta_zero_tie": ("fmax_gf10(0.0, z / _PLUME_TOP_M)", "fmax_gf10(z / _PLUME_TOP_M, 0.0)",
                     "T5: operand order of MAX in the NWP eta"),
}


def load_mutant(name):
    """The port's module with one operation changed in its source text."""
    old, new, _ = MUTANTS[name]
    text = Path(port.__file__).read_text()
    if text.count(old) != 1:
        raise RuntimeError(f"mutant {name}: {old!r} occurs {text.count(old)} times in the port, not once")
    module = types.ModuleType("icon_macv2sp_mutant")
    module.__file__ = port.__file__
    exec(compile(text.replace(old, new), port.__file__, "exec"), module.__dict__)
    return module


def use_glibc(m):
    """glibc's functions in the port's hooks (the graupel ports' host callback)."""
    spec = importlib.util.spec_from_file_location("aes_muphys_compare_port",
                                                  HERE.parents[1] / "aes_muphys" / "port" / "compare_port.py")
    cp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cp)
    for name, nargs in (("exp", 1), ("log", 1), ("pow", 2), ("sin", 1), ("cos", 1)):
        setattr(m, f"_{name}", cp.glibc_hook(name, nargs))


def cases(directory):
    """(table, its arrays) for every banked table; each file must be the one the oracle job's manifest names."""
    manifest = (Path(directory) / "manifest.txt").read_text().splitlines()
    for name in TABLES:
        raw = (Path(directory) / f"{name}.npz").read_bytes()
        if f"banked {hashlib.sha256(raw).hexdigest()}  ./{name}.npz" not in manifest:
            raise RuntimeError(f"{name}.npz is not the file named in manifest.txt")
        with np.load(io.BytesIO(raw)) as z:
            yield name, dict(z)


def parameter_table(m, z):
    def key(field):                                  # sig_lat_w is the file's sig_lat_W
        return field[:-1] + field[-1].upper() if field.startswith("sig_") else field
    return m.MACv2SPTable(**{k: jnp.asarray(z["par_" + key(k)]) for k in m.MACv2SPTable._fields})


def date(row):
    return tuple(int(v) for v in row)


def evaluate(m, z, widths):
    """{array name: port output} for every ``out_<name>`` of one table at the smoothing widths
    ``widths`` (a dict, all 0 = ICON's hard switches).  The routines on columns are jitted; the time
    weights take static dates and run eagerly."""
    table, out = parameter_table(m, z), {}

    def jitted(fn, **kw):
        return jax.jit(functools.partial(fn, config=m.MACv2SPConfig(**widths)), **kw)

    k = {n: jnp.asarray(z[f"in_{n}"]) for n in ("z", "dz", "oro", "lon", "lat", "lon_rad", "lat_rad", "zf", "dz_td")}
    host = (k["lon_rad"], k["lat_rad"], k["zf"], k["dz_td"], k["oro"])
    nwp_plume = jitted(m.nwp_sp_plume_profile_550)
    cloud_num = jitted(m.nwp_cloud_num_scaling_factor, static_argnums=(1, 2))

    def plume(row):
        return nwp_plume(table, *m.nwp_set_time_weight(table, date(row)), k["z"], k["dz"], k["oro"], k["lon"], k["lat"])

    def stacked(rows):
        return [np.stack([np.asarray(a) for a in col]) for col in zip(*rows)]

    plumes = [plume(row) for row in z["in_kernel_dates"]]
    out["nwp_dnovrn"] = np.stack([np.asarray(p[1]) for p in plumes])
    out["cloud_num_fac"] = np.stack([np.asarray(cloud_num(table, date(ref), date(loc), *host))
                                     for loc, ref in z["in_cloud_num_pairs"]])
    if "in_dates_nwp" not in z:                                  # the clamp table banks nothing else
        return out
    out["nwp_aod_550"] = np.stack([np.asarray(p[0]) for p in plumes])
    out["nwp_time_weight"], out["nwp_time_weight_bg"] = stacked(
        m.nwp_set_time_weight(table, date(d)) for d in z["in_dates_nwp"])
    lambdas = [float(v) for v in z["in_lambdas"]]
    nwp_wl = jitted(m.nwp_sp_aop_profile_wavelength)
    out["nwp_wl_aod"], out["nwp_wl_ssa"], out["nwp_wl_asy"] = stacked(
        nwp_wl(table, lam, plumes[0][0]) for lam in lambdas)

    full = date(z["in_full_date"])
    optics = [jnp.asarray(z[f"in_{n}"]) for n in ("wv1", "wv2", "bg_aod", "bg_ssa", "bg_asy")]
    out["nwp_add_aod"], out["nwp_add_ssa"], out["nwp_add_asy"] = jitted(
        m.nwp_add_bc_aeropt_splumes, static_argnums=1)(table, full, *host, *optics)

    out["aes_time_weight"], out["aes_time_weight_bg"] = stacked(
        m.aes_set_time_weight(table, y) for y in z["in_aes_year_fr"])
    f = jax.jit(m.aes_precalc_sp_aop_profile)(table, k["lon"], k["lat"])
    out.update(zip(("aes_f1", "aes_f2", "aes_f3", "aes_f4"), f))
    aes_profile = jitted(m.aes_sp_aop_profile)

    def profile(lam, row):
        weights = m.aes_set_time_weight(table, m.aes_year_fraction(date(row)))
        return aes_profile(table, lam, k["oro"], *weights, *f, k["z"], k["dz"])

    out["aes_wl_aod"], out["aes_wl_ssa"], out["aes_wl_asy"] = stacked(profile(lam, full)[1:] for lam in lambdas)
    out["aes_dnovrn"] = np.stack([np.asarray(profile(550.0, d)[0]) for d in z["in_kernel_dates"]])
    aod, ssa, asy, x_cdnc, f_rad = jitted(
        m.aes_add_bc_aeropt_splumes_opt, static_argnums=1)(table, full, *host, *optics)
    out.update(aes_add_aod=aod, aes_add_ssa=ssa, aes_add_asy=asy, aes_add_x_cdnc=x_cdnc)
    out.update(zip(("aes_add_f1", "aes_add_f2", "aes_add_f3", "aes_add_f4"), f_rad))
    return out


def flushed(ref):
    """(``ref`` with every subnormal value replaced by a zero of its sign, their number)."""
    sub = (ref != 0.0) & (np.abs(ref) < np.finfo(np.float64).tiny)
    return np.where(sub, np.copysign(0.0, ref), ref), int(sub.sum())


def difference(got, ref):
    """None if byte-identical, else a one-line description of the difference."""
    got = np.asarray(got)
    if got.shape != ref.shape or got.dtype != ref.dtype:
        return f"shape/dtype {got.shape} {got.dtype}, oracle {ref.shape} {ref.dtype}"
    if got.tobytes() == ref.tobytes():
        return None
    ne = got.view(np.int64) != ref.view(np.int64)
    d = np.where(ne, np.abs(got - ref), -1.0)
    i = np.unravel_index(int(np.argmax(d)), ref.shape)
    return (f"{int(ne.sum())} of {ref.size} values differ, largest {d[i]:.3e} at {tuple(int(v) for v in i)}: "
            f"port {float(got[i])!r} oracle {float(ref[i])!r}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("banked", type=Path)
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    a = ap.parse_args()
    m = load_mutant(a.mutant) if a.mutant else port
    use_glibc(m)
    sha = subprocess.run(["git", "-C", str(HERE), "describe", "--always", "--abbrev=40", "--exclude=*", "--dirty=-dirty"],
                         capture_output=True, text=True, check=True).stdout.strip()   # "-dirty": not the commit's own files
    print(f"provenance: git {sha} jax {jax.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} "
          f"glibc {platform.libc_ver()[1]} node {platform.node()}")
    if a.mutant:
        print(f"MUTANT {a.mutant}: {MUTANTS[a.mutant][2]}")
    n = same = nsub = 0
    for name, z in cases(a.banked):
        out = evaluate(m, z, m.ICON_MACV2SP_HARD_LIMIT)
        want = {k[4:] for k in z if k.startswith("out_")}
        if set(out) != want:
            raise RuntimeError(f"{name}: compared arrays {sorted(set(out) ^ want)} are not those of the bank")
        if "in_aes_year_fr" in z:
            fr = np.array([m.aes_year_fraction(date(d)) for d in z["in_dates_aes"]])
            out["aes_year_fr"], z["out_aes_year_fr"] = fr, z["in_aes_year_fr"]
        for key in sorted(out):
            n += 1
            ref, k = flushed(z[f"out_{key}"])
            if k:
                nsub += k
                print(f"NOTE {name}/{key}: {k} subnormal oracle values compared as zero")
            diff = difference(out[key], ref)
            same += diff is None
            if diff:
                print(f"DIFF {name}/{key}: {diff}")
        print(f"RESULT {name}: {len(out)} arrays compared")
    verdict = "ALL BITWISE" if same == n else "NOT ALL BITWISE"
    print(f"RESULT port-vs-oracle (hard, mutant={a.mutant or 'none'}): {same}/{n} arrays, "
          f"{nsub} subnormal oracle values as zero, {verdict}")
    return 0 if same == n else MISMATCH_EXIT


if __name__ == "__main__":
    sys.exit(main())
