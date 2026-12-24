"""Compare the hard limit of radiation/icon_tegen_aerosol.py with the banked output of the compiled ICON routines.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python compare_port.py BANKED_DIR [--libm] [--mutants]

--libm      swap the port's _exp / _log / _sin hooks for glibc's (host callbacks); needed for BITWISE
--mutants   control: change one operation of the port at a time (MUTANTS, one source fragment replaced in memory) and
            rerun the cases of its routine; exit 0 only if every change is seen.  Refused unless the unchanged port is
            bitwise under the same settings

The port runs jitted, with all smoothing widths 0.  Bitwise = same shape, dtype and bytes; a NaN must sit where ICON has
one (payloads are not compared).  Every out_* array of every case must be compared or named in HARNESS (records of the
oracle harness).  The mapped band cases are compared with ICON's inlined matmul (out_*_inline); the distance to the
library matmul is printed.
Verdict lines start with RESULT.
"""
import argparse
import importlib.util
import os
import platform
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.atmosphere.physics.radiation import icon_tegen_aerosol as ita

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


glibc_hook = _load("aes_compare_port", HERE.parents[1] / "aes_muphys" / "port" / "compare_port.py").glibc_hook
CASES = _load("tegen_fixtures", HERE.parent / "fixtures.py").CASES
OPTICS = ("absorption", "scattering", "asymmetry")
HARNESS = {"seen", "seen_wn1_lw", "seen_wn2_lw", "seen_wn1_sw", "seen_wn2_sw", "unwritten"}
MISMATCH_EXIT = 4


def run_tables(_):
    out = ita.init_aerosol_props_tegen_rrtm()._asdict()
    for spectrum in ("lw", "sw"):
        for i, limit in enumerate(("LOWER", "UPPER"), start=1):
            out[f"wn{i}_{spectrum}"] = getattr(ita, f"ICON_RRTM_WAVENUMBER_{limit}_{spectrum.upper()}")
    for suffix, itype in (("", 1), ("_ifs", 2)):           # the constants the kernels use
        c = ita.icon_cloud_cover_constants(ita.IconCloudCoverConfig(itype_satpres=itype))
        out.update({f"const_{k}{suffix}": c[k] for k in ("c1es", "c3les", "c4les")})
        out.update(const_rdv=c["rdv"], const_o_m_rdv=c["one_m_rdv"], const_tmelt=c["tmelt"])
    out.update(const_rd=constants.R_d_icon, const_grav=constants.g_icon, const_cpd=constants.c_pd,
               const_rad2deg=ita._RAD2DEG)
    return {k: np.asarray(v, np.float64) for k, v in out.items()}


def run_bands(fx):
    if fx["l_rrtm"]:
        return ita.init_aerosol_props_tegen_ecrad(
            l_rrtm_gas_model=True, n_bands_lw=int(fx["n_bands_lw"]), n_bands_sw=int(fx["n_bands_sw"]))._asdict()
    maps = [jnp.asarray(fx[f"map_{w}"]) if fx[f"do_{w}"] else None for w in ("lw", "sw")]
    out = jax.jit(lambda lw, sw: ita.init_aerosol_props_tegen_ecrad(lw, sw, l_rrtm_gas_model=False))(*maps)
    return {f"{k}_inline": v for k, v in out._asdict().items()}


def run_tune(fx):
    cfg = ita.IconTegenAerosolConfig(tune_dust_abs=float(fx["tune_dust_abs"]))
    return {"tunefac": jax.jit(lambda lat, lon: ita.tune_dust(lat, lon, config=cfg))(fx["lat"], fx["lon"])}


def run_aod550(fx):
    return {"aod_550nm": jax.jit(ita.calc_aod550_kinne)(fx["od_sw_band10"])}


def run_vinterp(fx, widths=ita.ICON_TEGEN_AEROSOL_HARD_LIMIT, jit=jax.jit):
    cfg = ita.IconTegenAerosolConfig(**widths)
    out = jit(lambda *a: ita.vinterp_cams(*a, config=cfg))(
        *(jnp.asarray(fx[k]) for k in ("pres", "pres_sfc", "cams_pres", "cams")))
    return {"camsaermr": out}


def run_tegen(fx, widths=ita.ICON_TEGEN_AEROSOL_HARD_LIMIT, jit=jax.jit):
    cfg = ita.IconTegenAerosolConfig(**{k: int(fx[k]) for k in ("i2daero_dust", "i2daero_seas", "i2daero_anthro",
                                                               "itype_satpres")}, **widths)
    names = ("temp", "pres", "pres_ifc", "qv", "aer_mo1", "aer_mo2", "pref_aerdis", "latitude", "dpres_mc",
             "time_weight", "k850", "aerosol", "aercl")
    out = jit(lambda *a: ita.nwp_aerosol_tegen(*a, config=cfg))(*(jnp.asarray(fx[k]) for k in names))
    return {"zaeq": jnp.stack(out.zaeq, axis=-1), "aerosol": out.aerosol, "aercl": out.aercl}


RUNNERS = dict(tables=run_tables, bands=run_bands, tune=run_tune, aod550=run_aod550, vinterp=run_vinterp,
               tegen=run_tegen)

# name: (cases that must notice it, source fragment, replacement)
MUTANTS = {
    "table digit": ("tables", "0.0304, 0.0367", "0.0304, 0.0368"),
    "band factors, names": ("bands", "    scattering: jax.Array\n    asymmetry: jax.Array\n",
                            "    asymmetry: jax.Array\n    scattering: jax.Array\n"),
    "band product, order": ("bands", "_sum_from_zero(m[:, :, None] * table[rows][:, None, :])",
                            "_sum_from_zero((m[:, :, None] * table[rows][:, None, :])[::-1])"),
    "tune_dust, order": ("tune", "* (1.0 - lat_term)[:, None] * (1.0 - lon_term)[:, None]",
                         "* ((1.0 - lat_term)[:, None] * (1.0 - lon_term)[:, None])"),
    "aod550, order": ("aod550", "_sum_from_zero(od_sw_band10.T)", "_sum_from_zero(od_sw_band10.T[::-1])"),
    "vinterp, order": ("vinterp", "(pres - p1) * (c2 - c1) / (p2 - p1)", "(pres - p1) * ((c2 - c1) / (p2 - p1))"),
    "vinterp, tie": ("vinterp", "(p > scaled[:, None, :-1]) & (p <= scaled[:, None, 1:])",
                     "(p >= scaled[:, None, :-1]) & (p < scaled[:, None, 1:])"),
    "tegen, switches": ("tegen", "[config.i2daero_seas, anthro, anthro, anthro, config.i2daero_dust]",
                        "[config.i2daero_dust, anthro, anthro, anthro, config.i2daero_seas]"),
    "tegen, order": ("tegen", "zstrfac * _ZSTBGA * dpres_mc", "zstrfac * (_ZSTBGA * dpres_mc)"),
    # operand order of MIN / MAX, visible to a NaN only.  No control where no output can show it: latitude factor (a NaN
    # latitude makes every zaeq NaN), caps 1.5 and 2 (their argument is never NaN); nor for the purely geographic terms
    # (latitude ramp, tune_dust), which have no banked NaN probe
    "MAX(pref)": ("tegen", "_max(_PREF_MIN_FRAC * pres_ifc[:, -1], pref_aerdis,",
                  "_max(pref_aerdis, _PREF_MIN_FRAC * pres_ifc[:, -1],"),
    "MAX(stability)": ("tegen", "fmax_gf10(stability, 0.0)", "fmax_gf10(0.0, stability)"),
    "MIN(rh)": ("tegen", "_min(stable_div(qv * pres, (c[\"rdv\"] + c[\"one_m_rdv\"] * qv) * e_sat), 1.0,",
                "_min(1.0, stable_div(qv * pres, (c[\"rdv\"] + c[\"one_m_rdv\"] * qv) * e_sat),"),
    "MAX(stratosphere)": ("tegen", "fmax_gf10(0.0, zstrfac)", "fmax_gf10(zstrfac, 0.0)"),
    "MIN(stratosphere)": ("tegen", "_min(1.0, zstrfac,", "_min(zstrfac, 1.0,"),
    "MAX(organics)": ("tegen", "_max(background, zpblfac * per_layer(zvdaes * org),",
                      "_max(zpblfac * per_layer(zvdaes * org), background,"),
    "k850=nlev-1": ("tegen", "jnp.where(same_level, 0.0, zdtdz", "jnp.where(same_level, 0.01, zdtdz"),
}


def swap_libm():
    for hook, name in (("_exp", "exp"), ("_log", "log"), ("_sin", "sin")):
        setattr(ita, hook, glibc_hook(name, 1))


def differs(got, ref):
    """``None`` if bitwise, else what differs."""
    if got.shape != ref.shape or got.dtype != ref.dtype:
        return f"{got.shape} {got.dtype} vs {ref.shape} {ref.dtype}"
    nan = np.isnan(ref)
    if not np.array_equal(nan, np.isnan(got)):
        return f"NaN at {int(np.sum(nan != np.isnan(got)))} other places"
    a, b = got[~nan], ref[~nan]
    n = int(np.sum(a.view(np.int64) != b.view(np.int64)))
    if n:
        return f"{n} of {ref.size} values, max abs {np.max(np.abs(a - b)):.2e}, max {ulps(a, b):.0f} ulp"
    return None


def ulps(a, b):
    return float(np.max(np.abs(a - b) / np.spacing(np.maximum(np.abs(a), np.abs(b)))))


def compare(bank, name):
    """``({array: difference}, number of arrays compared, note)`` of one case."""
    with np.load(Path(bank) / f"{name}.npz") as z:
        fx = {k[3:]: z[k] for k in z.files if k.startswith("in_")}
        ref = {k[4:]: np.asarray(z[k]) for k in z.files if k.startswith("out_") and k[4:] not in HARNESS}
    got = {k: np.asarray(v) for k, v in RUNNERS[name.split("_")[0]](fx).items()}
    note = ""
    if f"{OPTICS[0]}_inline" in ref:
        library = {k: ref.pop(k) for k in OPTICS}
        note = f"; library matmul within {max(ulps(got[f'{k}_inline'], v) for k, v in library.items()):.2f} ulp"
    if set(got) != set(ref):
        raise SystemExit(f"{name}: compared arrays {sorted(got)}, banked {sorted(ref)}")
    bad = {k: d for k in ref if (d := differs(got[k], ref[k]))}
    return bad, len(ref), note


def compare_all(bank):
    if sorted(p.stem for p in Path(bank).glob("*.npz")) != sorted(CASES):
        raise SystemExit(f"{bank} does not hold the {len(CASES)} cases of fixtures.py")
    failed, total = [], 0
    for name in CASES:
        bad, n, note = compare(bank, name)
        total += n
        failed += [f"{name}/{k}" for k in bad]
        print(f"RESULT {name}: {n} arrays {f'DIFF {bad}' if bad else 'BITWISE'}{note}")
    print(f"RESULT port-vs-oracle: {len(CASES)} cases, {total} arrays, "
          + (f"NOT BITWISE: {failed}" if failed else "ALL BITWISE"))
    return not failed


def run_mutants(bank, libm):
    clean, source, missed = dict(vars(ita)), Path(ita.__file__).read_text(), []
    if libm:
        swap_libm()
    if not compare_all(bank):
        raise SystemExit("--mutants: the unchanged port is not bitwise under these settings")
    for label, (routine, old, new) in MUTANTS.items():
        if source.count(old) != 1:
            raise SystemExit(f"mutant {label}: {old!r} occurs {source.count(old)} times in the port")
        exec(compile(source.replace(old, new), ita.__file__, "exec"), vars(ita))
        if libm:
            swap_libm()
        seen = [n for n in CASES if n.split("_")[0] == routine and compare(bank, n)[0]]
        print(f"RESULT mutant {label}: {f'seen by {seen}' if seen else 'NOT SEEN'}")
        if not seen:
            missed.append(label)
        vars(ita).update(clean)
    print(f"RESULT mutants: {f'NOT SEEN: {missed}' if missed else f'ALL {len(MUTANTS)} SEEN'}")
    return not missed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bank")
    ap.add_argument("--libm", action="store_true")
    ap.add_argument("--mutants", action="store_true")
    a = ap.parse_args()
    if not jax.config.jax_enable_x64:
        raise SystemExit("run with JAX_ENABLE_X64=1")
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} libm={a.libm} "
          f"node {platform.node()}")
    if a.mutants:
        return 0 if run_mutants(a.bank, a.libm) else MISMATCH_EXIT
    if a.libm:
        swap_libm()
    return 0 if compare_all(a.bank) else MISMATCH_EXIT


if __name__ == "__main__":
    sys.exit(main())
