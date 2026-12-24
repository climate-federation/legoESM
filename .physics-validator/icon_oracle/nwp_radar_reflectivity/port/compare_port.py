"""Compare the JAX radar reflectivity port (hard form) with the banked compiled-ICON fixtures.

    python compare_port.py FIXTURE_DIR [--mutant LABEL | --sweep | --native]

Run under XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp', x64 (compute node).  glibc's
exp / log / tanh replace the port's hooks (XLA's own differ from glibc in the last bit); --native keeps XLA's.

The port runs with ICON_RADAR_REFLECTIVITY_HARD_LIMIT (all smoothing widths 0) in every mode; smooth_gaps.py measures
the smooth default.  Every banked output array of every file is compared: the coefficient getters, moment_gamma, the mu-D relation, and
the reflectivity on the cells ICON computes, jit-compiled with the constants traced.  Equal means the same bytes,
shape and dtype.  57 files with 81 arrays and 20646 reflectivity cells must be there.  Exit 0 = all bitwise, 4 = a completed comparison that
is not.
--mutant   the same comparison on a deliberately changed port (control, must exit 4): ONE source span of
           icon_radar_reflectivity.py, which must occur exactly once, is replaced in memory.
--native   the reflectivity files through the module as it is, without glibc's functions and without a condition on
           XLA_FLAGS: the largest relative difference from ICON, which must stay below NATIVE_RTOL.
--sweep    every mutant of MUTANTS against the reflectivity files of its routine, not jit-compiled to keep it
           short; the unchanged source runs first in the same way and must be bitwise.  CAUGHT = finite numbers that
           differ from ICON's; a crash or a NaN is an error, not a catch.  Exit 0 = all caught.
Verdict lines start with RESULT."""
import argparse
import functools
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
import types
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from legoesm.atmosphere.physics.microphysics import (  # noqa: E402
    _icon_2mom,
    _icon_2mom_setup_ext,
    icon_effective_radius,
    icon_radar_reflectivity,
)
from legoesm.atmosphere.physics.microphysics import _icon_2mom_tables as tables  # noqa: E402
from legoesm.atmosphere.physics.microphysics.icon_cloudice import IconCloudiceConfig  # noqa: E402
from legoesm.atmosphere.physics.microphysics.icon_cloudice2mom import IconCloudice2momConfig  # noqa: E402
from legoesm.atmosphere.physics.microphysics.icon_graupel import (  # noqa: E402
    IconGraupelConfig,
    icon_1mom_coefficients,
)

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("aes_compare_port", HERE.parents[1] / "aes_muphys/port/compare_port.py")
aes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(aes)          # the glibc hook and the difference statistics of the AES graupel harness

MISMATCH_EXIT = 4
N_FILES, N_ARRAYS, N_CELLS = 57, 81, 20646
NATIVE_RTOL = 1.0e-12
CONFIGS = {1: IconCloudiceConfig, 2: IconGraupelConfig, 3: IconCloudice2momConfig}
SPECIES = ("cloud", "rain", "ice", "snow", "graupel", "hail")
SCALARS = dict(rho_w="rho_w", rho_ice="rho_ice", k_w="k_w", k_ice="k_ice", t_melt="t_melt", q_crit_radar="q_crit")
ONE = dict(q_cloud="qc", q_rain="qr", q_ice="qi", q_snow="qs")
TWO = dict(q_cloud="qc", q_rain="qr", q_ice="qi", q_snow="qs", q_graupel="qg", q_hail="qh",
           n_cloud="nc", n_rain="nr", n_ice="ni", n_snow="ns", n_graupel="ng", n_hail="nh")

# label: (routine, what changes, source span, replacement)
MUTANTS = {
    "mom_fac": ("1mom", "(6/(pi rho_w)) not squared", "mom_fac=m * m", "mom_fac=m"),
    "ice_factor_2mom": ("2mom", "(K_ice (rho_w/rho_ice)^2)/K_w -> (rho_w/rho_ice)^2 (K_ice/K_w)", "r * r * k_ice / k_w",
                        "r * r * (k_ice / k_w)"),
    "droplet_floor": ("1mom", "droplet number floor 1e7 -> 2e7", "_N_CLOUD_MIN = 1.0e7", "_N_CLOUD_MIN = 2.0e7"),
    "x_c_fix": ("1mom", "constant droplet diameter 20 -> 21 um", "_D_C_FIX = 2.0e-5", "_D_C_FIX = 2.1e-5"),
    "cloud_threshold": ("1mom", "cloud: >= -> >", "sw.pres(rho_c >= q_crit", "sw.pres(rho_c > q_crit"),
    "rain_threshold": ("1mom", "rain: >= -> >", "sw.pres(rho_r >= q_crit", "sw.pres(rho_r > q_crit"),
    "ice_threshold": ("1mom", "ice: >= -> >", "sw.pres(rho_i >= q_crit", "sw.pres(rho_i > q_crit"),
    "snow_threshold": ("1mom", "snow: >= -> >", "sw.pres(rho_s >= q_crit", "sw.pres(rho_s > q_crit"),
    "graupel_threshold": ("1mom", "graupel: >= -> >", "sw.pres(rho_g >= q_crit", "sw.pres(rho_g > q_crit"),
    "melt_1mom": ("1mom", "T < T_melt -> <=", "sw.tgt(t < c[\"t_melt\"]", "sw.tgt(t <= c[\"t_melt\"]"),
    "crystal_cap": ("1mom", "no cap on the crystal number", "_min(sw, c[\"znimax\"], c[\"cooper_a\"]",
                    "(c[\"cooper_a\"]"),
    "ice_order": ("1mom", "(melt mom_fac rho_i)(rho_i/n) -> ((melt mom_fac rho_i) rho_i)/n", "rho_i * stable_div(rho_i, sw.safe(n_i, on))",
                  "rho_i * rho_i / n_i"),
    "rain_pow": ("1mom", "exp(p log q) -> q**p", "_exp(c[\"p_r\"] * _log(sw.safe(rho_r, on)))", "rho_r ** c[\"p_r\"]"),
    "sum_before_convfac": ("1mom", "1e18 applied to the sum of cloud and rain", "if_(on, z + z_rain * _CONVFAC, z)",
                           "if_(on, (z / _CONVFAC + z_rain) * _CONVFAC, z)"),
    "rain_n0": ("1mom", "rain N0: base 0.01 -> 0.02 (mu = 0.5 only)", "_RAIN_N0_BASE = 8.0e6, 3.2, 0.01",
                "_RAIN_N0_BASE = 8.0e6, 3.2, 0.02"),
    "snow_n0_low": ("1mom", "snow N0 lower factor 0.5 -> 1 (the cloud-ice scheme's)", "_N0S_MIN = 0.5,", "_N0S_MIN = 1.0,"),
    "snow_n0_high": ("1mom", "snow N0 upper factor 100 -> 200", "0.5, 1.0e2,", "0.5, 2.0e2,"),
    "snow_n0_cap": ("1mom", "snow N0 cap 1e9 -> 2e9", "1.0e2, 1.0e9,", "1.0e2, 2.0e9,"),
    "snow_exponent": ("1mom", "exp((1-p) log N0) -> N0 exp(-p log N0)", "_exp((1.0 - c[\"p_s\"]) * _log(zn0s))",
                      "zn0s * _exp(-c[\"p_s\"] * _log(zn0s))"),
    "graupel_n0": ("1mom", "graupel N0 4e6 -> 5e6", "169.6, 3.1, 4.0e6", "169.6, 3.1, 5.0e6"),
    "surface_number": ("1mom", "igscpaer 2 takes the surface number", "if igscpaer == 2:", "if igscpaer == 3:"),
    "clip_number": ("2mom", "no MAX(n, 0)", "fmax_gf10(number, 0.0) * rho", "number * rho"),
    "capped_mean": ("2mom", "quotient replaced by a constant already from x_max / 4 on", "capped = q[sp] > 4.0 * x_max", "capped = q[sp] > 0.25 * x_max"),
    "eps2": ("2mom", "1e-20 -> 1e-19 in the mean mass", "_EPS2 = 1.0e-20", "_EPS2 = 1.0e-19"),
    "x_min": ("2mom", "no lower mean-mass limit", "_max(sw, mean, c[f\"{sp}_x_min\"])", "mean"),
    "x_max": ("2mom", "no upper mean-mass limit", "c[f\"{sp}_x_min\"]), x_max)", "c[f\"{sp}_x_min\"]), 1.0e30)"),
    "threshold_2mom": ("2mom", "q >= q_crit -> >", "sw.pres(q[sp] >= q_crit", "sw.pres(q[sp] > q_crit"),
    "rain_in_cloud": ("2mom", "rain arm: q_c > q_crit -> >=", "sw.pres(q[\"cloud\"] > q_crit", "sw.pres(q[\"cloud\"] >= q_crit"),
    "mu_order": ("2mom", "mom_fac multiplied last in the mu-D factor", "c[\"mom_fac\"] * (mu + 6.0) * (mu + 5.0) * (mu + 4.0)",
                 "(mu + 6.0) * (mu + 5.0) * (mu + 4.0) * c[\"mom_fac\"]"),
    "melt_2mom": ("2mom", "T < T_melt -> <=", "sw.tgt(t < c[\"t_melt\"]", "sw.tgt(t <= c[\"t_melt\"]"),
    "liquid": ("2mom", "liquid counted when only one is given (on graupel)", "if ql_graupel is not None and ql_hail is not None:",
               "if ql_graupel is not None:\n        ql_hail = 0.0 if ql_hail is None else ql_hail"),
}


def use_glibc(mod):
    exp, log, tanh = (aes.glibc_hook(f, 1) for f in ("exp", "log", "tanh"))
    mod._exp, mod._log = exp, log
    icon_effective_radius._exp, icon_effective_radius._log = exp, log
    _icon_2mom._tanh = tanh


def config_1mom(init):
    return CONFIGS[init["igscp"]](tune_mu_rain=init["mu_rain"])


_SETUP = {}


def setup_2mom(init):
    """(flat coefficient dict, integer dict) of a banked two-moment set: ICON's defaults plus the namelist overrides."""
    key = (init["gscp"], init["nml"])
    if key not in _SETUP:
        cfg = tables._CFG | {k: float(v) for k, v in re.findall(r"cfg%(\w+)=(\S+)", init["nml"])}
        particles = tables.init_2mom_scheme(init["gscp"], cfg)
        _SETUP[key] = tables._scheme_tables(particles, cfg, tables._CCN, tables.CLOUD_TYPE,
                                            pc=tables._particle_coeffs(particles, cfg))[:2]
    return _SETUP[key]


def run_params(z, init):
    if init["kind"] == 1:
        g = icon_1mom_coefficients(config_1mom(init), igscp=init["igscp"])
        names = ("zami", "mu_rain", "zams_ci", "zams_gr", "zbms", "znimax", "zthn", "zcnue")
        return dict(isnow=np.array([int(g["isnow_n0temp"])], np.int32), p=np.array([g[k] for k in names]),
                    mma=np.array([g[f"mma{i}"] for i in range(1, 11)]), mmb=np.array([g[f"mmb{i}"] for i in range(1, 11)]))
    co, ints = setup_2mom(init)
    part = [[co[f"{sp}_{f}"] for sp in SPECIES] for f in ("nu", "mu", "x_min", "x_max", "coeffs_c_z")]
    return dict(part=np.array(part), geo=np.array([co["rain_a_geo"], co["rain_b_geo"]]),
                cmu=np.array([co[f"rain_coeffs_cmu{i}"] for i in range(5)]),
                cmu5=np.array([ints["rain_coeffs_cmu5"]], np.int32))


def run_mue(z, init):
    co, _ = setup_2mom(init)
    c = {f"cmu{i}": co[f"rain_coeffs_cmu{i}"] for i in range(5)}
    return dict(mue=np.asarray(jax.jit(lambda c, d: _icon_2mom_setup_ext.rain_mue_dm_relation(c, d, None))(c, z["in_d"])))


def cells(z):
    """Mask of ICON's loop range in the (npr, nlev, nblks) arrays (1-based inclusive indices in the fixtures)."""
    i = {k: int(z[f"in_{k}"]) for k in ("npr", "startblk", "endblk", "jk_start", "startidx1", "endidx2")}
    mask = np.zeros(z["in_z"].shape, bool)
    for jb in range(i["startblk"], i["endblk"] + 1):
        lo = i["startidx1"] if jb == i["startblk"] else 1
        hi = i["endidx2"] if jb == i["endblk"] else i["npr"]
        mask[lo - 1:hi, i["jk_start"] - 1:, jb - 1] = True
    return mask


@functools.lru_cache(maxsize=None)
def jitted(kernel):
    return jax.jit(kernel, static_argnames=("config", "igscpaer" if "1mom" in kernel.__name__ else "luse_mu_dm_rain"))


def run_dbz(z, init, entry, mod, jit=True, config=None):
    """The kernel on [nblks, npr, nlev] arrays; back in ICON's (npr, nlev, nblks) layout.  ``config``: smoothing widths,
    by default the hard limit."""
    def cell(name):
        return np.moveaxis(z[f"in_{name}"], -1, 0).copy()
    scalars = {k: float(z[f"in_{v}"]) for k, v in SCALARS.items()}
    if entry == "dbz_1mom":
        arrays, static = {k: cell(v) for k, v in ONE.items()}, {}
        if z["in_has_qg"]:
            arrays["q_graupel"] = cell("qg")
        if z["in_has_ncs"]:
            arrays["n_cloud_s"] = cell("ncs")
        if z["in_has_nc3"]:
            arrays["n_cloud"] = cell("nc3")
        if z["in_has_aer"]:
            static["igscpaer"] = int(z["in_igscpaer"])
        c = mod.icon_dbz_1mom_constants(config_1mom(init), igscp=int(z["in_igscp"]), **scalars)
        kernel = mod.icon_compute_field_dbz_1mom
    else:
        arrays, static = {k: cell(v) for k, v in TWO.items()}, dict(luse_mu_dm_rain=bool(z["in_mu_dm"]))
        if z["in_has_lg"]:
            arrays["ql_graupel"] = cell("qlg")
        if z["in_has_lh"]:
            arrays["ql_hail"] = cell("qlh")
        c = mod.icon_dbz_2mom_constants(setup_2mom(init)[0], **scalars)
        kernel = mod.icon_compute_field_dbz_2mom
    arrays.update(t=cell("t"), rho=cell("rho"))
    if config is None:
        config = mod.IconRadarReflectivityConfig(**mod.ICON_RADAR_REFLECTIVITY_HARD_LIMIT)
    out = (jitted(kernel) if jit else kernel)(c, config=config, **static, **jax.tree.map(jax.numpy.asarray, arrays))
    return np.moveaxis(np.asarray(out), 0, -1)


def differs(got, ref):
    return got.shape != ref.shape or got.dtype != ref.dtype or got.tobytes() != ref.tobytes()


def compare_all(fdir, meta, mod, mutant):
    n_arrays, bad, n_cells = 0, 0, 0
    for name, m in meta.items():
        with np.load(fdir / f"{name}.npz") as f:
            z = dict(f)
        ref = {k[4:]: v for k, v in z.items() if k.startswith("out_")}
        if m["entry"] == "params":
            got = run_params(z, m["init"])
        elif m["entry"] == "mue":
            got = run_mue(z, m["init"])
        else:
            mask = cells(z)
            n_cells += int(mask.sum())
            got = dict(z=run_dbz(z, m["init"], m["entry"], mod)[mask])
            ref = {k: v[mask] for k, v in ref.items()}
        if set(got) != set(ref):
            raise SystemExit(f"{name}: port outputs {sorted(got)} vs banked {sorted(ref)}")
        lines = []
        for k in ref:
            n_arrays += 1
            if differs(got[k], ref[k]):
                bad += 1
                s = aes.stats(got[k], ref[k]) if got[k].shape == ref[k].shape else {}
                lines.append(f"{k} {got[k].dtype}{got[k].shape} vs {ref[k].dtype}{ref[k].shape} {s}")
        print(f"RESULT {name}: {'BITWISE' if not lines else 'DIFF ' + '; '.join(lines)}"
              f" ({', '.join(f'{k} {v.size}' for k, v in ref.items())} numbers)")
    complete = (len(meta), n_arrays, n_cells) == (N_FILES, N_ARRAYS, N_CELLS)
    print(f"RESULT port-vs-oracle (hard form, mutant={mutant!r}): {len(meta)} files, {n_arrays - bad}/{n_arrays} arrays bitwise,"
          f" {n_cells} reflectivity cells"
          f"{'' if complete else f'; INCOMPLETE BANK (want {N_FILES} files, {N_ARRAYS} arrays, {N_CELLS} cells)'} -> "
          f"{'ALL BITWISE' if complete and not bad else 'NOT ALL BITWISE'}")
    return 0 if complete and not bad else MISMATCH_EXIT


def compare_native(fdir, meta):
    worst, n = {"1mom": (0.0, ""), "2mom": (0.0, "")}, 0
    for name, m in meta.items():
        if not m["entry"].startswith("dbz_"):
            continue
        with np.load(fdir / f"{name}.npz") as f:
            z = dict(f)
        mask = cells(z)
        got, ref = run_dbz(z, m["init"], m["entry"], icon_radar_reflectivity)[mask], z["out_z"][mask]
        if not np.array_equal(got == 0.0, ref == 0.0):
            raise SystemExit(f"{name}: zero cells differ")
        on = ref != 0.0
        rel = np.max(np.abs(got - ref)[on] / np.abs(ref[on]))                # NaN stays NaN and fails below
        n += ref.size
        routine = m["entry"][4:]
        worst[routine] = max(worst[routine], (rel, name)) if rel == rel else (rel, name)
    ok = n == N_CELLS and all(w[0] <= NATIVE_RTOL for w in worst.values())
    print(f"RESULT native exp / log / tanh vs oracle: {n} cells, largest relative difference "
          + ", ".join(f"{k} {w[0]:.2e} ({w[1]})" for k, w in worst.items())
          + f" -> {'WITHIN' if ok else 'NOT WITHIN'} {NATIVE_RTOL:.0e}")
    return 0 if ok else MISMATCH_EXIT


def mutate(label):
    """The port's source, with the one span of mutant ``label`` changed ("" = unchanged), as a module with glibc hooks."""
    src = Path(icon_radar_reflectivity.__file__).read_text()
    if label:
        _, _, old, new = MUTANTS[label]
        if src.count(old) != 1:
            raise SystemExit(f"mutant {label}: the span occurs {src.count(old)} times, not once")
        src = src.replace(old, new)
    mod = types.ModuleType(label or "unchanged")
    exec(compile(src, f"<{label or 'unchanged'}>", "exec"), mod.__dict__)  # noqa: S102 (own source, one span changed)
    use_glibc(mod)
    return mod


def mutant_sweep(fdir, meta):
    bank = {}
    for name, m in meta.items():
        if m["entry"].startswith("dbz_"):
            with np.load(fdir / f"{name}.npz") as f:
                bank[name] = (dict(f), m)

    def caught_by(mod, routine):
        hits = []
        for name, (z, m) in bank.items():
            if m["entry"] != f"dbz_{routine}":
                continue
            mask = cells(z)
            got, ref = run_dbz(z, m["init"], m["entry"], mod, jit=False)[mask], z["out_z"][mask]
            if not np.isfinite(got).all():
                raise SystemExit(f"{mod.__name__} on {name}: not finite, which proves nothing")
            if differs(got, ref):
                rel = np.abs(got - ref).max() / ref.max()
                hits.append((name, int((got != ref).sum()), rel))
        return hits
    base = [h for r in ("1mom", "2mom") for h in caught_by(mutate(""), r)]
    print(f"RESULT mutant control, unchanged source, not jit-compiled: {'BITWISE' if not base else f'DIFF {base}'}"
          f" on {len(bank)} reflectivity files")
    missed = []
    for label in MUTANTS:
        routine, what, _, _ = MUTANTS[label]
        hits = caught_by(mutate(label), routine)
        if not hits:
            missed.append(label)
        print(f"RESULT mutant {label} ({routine}: {what}): " + (
            f"CAUGHT in {len(hits)} files, e.g. {hits[0][0]}: {hits[0][1]} cells, {hits[0][2]:.1e} of the largest Z"
            if hits else "NOT CAUGHT"))
    print(f"RESULT mutants: {len(MUTANTS) - len(missed)}/{len(MUTANTS)} caught; not caught: {missed or 'none'}")
    return MISMATCH_EXIT if base or missed else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fixture_dir", type=Path)
    ap.add_argument("--mutant", choices=list(MUTANTS), default="")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--native", action="store_true")
    a = ap.parse_args()
    root = HERE.parents[3]
    if root not in Path(icon_radar_reflectivity.__file__).resolve().parents:
        raise SystemExit(f"the port was found outside this worktree: {icon_radar_reflectivity.__file__}")
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} node {platform.node()}")
    meta = json.loads((a.fixture_dir / "meta.json").read_text())
    if sorted(meta) != sorted(p.stem for p in a.fixture_dir.glob("*.npz")):
        raise SystemExit("meta.json and the .npz files do not describe the same fixtures")
    if a.native:
        return compare_native(a.fixture_dir, meta)
    if a.sweep:
        return mutant_sweep(a.fixture_dir, meta)
    return compare_all(a.fixture_dir, meta, mutate(a.mutant), a.mutant)


if __name__ == "__main__":
    sys.exit(main())
