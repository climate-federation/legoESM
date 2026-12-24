"""Compare the JAX port of ICON's ecRad interface with the banked compiled-oracle fixtures.

    python compare_port.py BANKED_DIR [--libm] [--mutant NAME | --all-mutants]

--libm         swap the port's _exp / _log / _tanh / _cos / _pow hooks for glibc's (host callbacks); run with
               XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'.
--mutant       control: run with one operation of the port changed (MUTANTS: one source line per kernel, replaced
               in memory; HOOK_MUTANTS: x**y as exp(y log x), NINT as jnp.round); must NOT be bitwise.
--all-mutants  every mutant in turn; exit 0 only if each one is caught in the kernel it breaks and nowhere else.

The port runs jitted, at its hard limit, with its dividing constants traced.  Bitwise = identical bytes, except
(a) cells where both sides are below the smallest normal number and not both zero (rule R16: XLA CPU flushes
subnormals; the RESULT lines count them) and (b) NaN payloads: a NaN must sit where ICON has one.
Storage ICON leaves unwritten (the sentinel) must be ``None`` / absent in the port.
Glibc hook and difference statistics are the AES graupel harness's, reused.  Verdict lines start with RESULT.
"""
import argparse
import importlib.util
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.atmosphere.physics.radiation import icon_ecrad_interface as iei  # noqa: E402

HERE = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


aes = _load("aes_compare_port", HERE.parents[1] / "aes_muphys" / "port" / "compare_port.py")
fixtures = _load("ecrad_fixtures", HERE.parent / "fixtures.py")
CASES = {c[0]: list(c[1]) for c in fixtures.CASES}                             # the bank must hold exactly these
MISMATCH_EXIT = 4
HOOKS = (("_exp", "exp", 1), ("_log", "log", 1), ("_tanh", "tanh", 1), ("_cos", "cos", 1), ("_pow", "pow", 2))
# order of the banked arrays (oracle_wrapper.f90, run_oracle.py)
GAS_NAMES = ("h2o", "co2", "o3", "n2o", "co", "ch4", "o2", "cfc11", "cfc12", "hcfc22", "ccl4")
EXT = ("h2o", "o3", "co2", "o2", "cfc11", "cfc12", "n2o", "ch4")
GHG = ("co2", "ch4", "n2o", "cfc11", "cfc12")
FLUX = ("sw_dn", "sw_up", "lw_dn", "lw_up", "sw_dn_clear", "sw_up_clear", "lw_dn_clear", "lw_up_clear", "sw_dn_direct")
DIFF3D = ("fr_nir_sfc_diff", "fr_vis_sfc_diff", "fr_par_sfc_diff", "trsol_dn_sfc_diff")
UNIT_CODE = {"mass_mixing_ratio": 1, "volume_mixing_ratio": 2}                 # stubs.f90 harness codes

# kernel -> (source fragment, replacement): one operation each
MUTANTS = {
    "single_level": ("jnp.stack([albvisdir, albnirdir], axis=-1)", "jnp.stack([albnirdir, albvisdir], axis=-1)"),
    "thermodynamics": ("(t0 * p0 * (p1 - ph) + t1 * p1 * (ph - p0)) / (ph * (p1 - p0))",
                       "(t0 * p0 * (p1 - ph) + t1 * p1 * (ph - p0)) / ph / (p1 - p0)"),
    "clouds": ("_G_PER_KG / clc_in * pres / temp / consts", "_G_PER_KG * pres / clc_in / temp / consts"),
    "gas": ("(1.0 - (zx_d / zx_m) * _tanh(_log(pres / xp[1]) / xp[2])) * zx_m",
            "zx_m - zx_d * _tanh(_log(pres / xp[1]) / xp[2])"),
    "store_fluxes": ("tr_wgt = tr_wgt + stable_div(weight * tr_band[:, band], mu)",
                     "tr_wgt = tr_wgt + weight * stable_div(tr_band[:, band], mu)"),
    "add_3d": ("ccran = c + zcloud - c * zcloud", "ccran = c + (zcloud - c * zcloud)"),
    "tegen": ("ssa_sw=stable_div(tau_sca, tau_abs + tau_sca)", "ssa_sw=1.0 / (1.0 + tau_abs / tau_sca)"),
}
HOOK_MUTANTS = {"pow": "clouds", "nint": "single_level"}                       # hook replaced -> kernel it breaks


def swap_libm():
    for attr, name, nargs in HOOKS:
        setattr(iei, attr, aes.glibc_hook(name, nargs))


def apply_mutant(name):
    """Change one operation of the loaded port (its file is not touched); call it before :func:`swap_libm`
    for a source mutant (the source is executed again), after it for a hook mutant."""
    if name in MUTANTS:
        old, new = MUTANTS[name]
        src = Path(iei.__file__).read_text()
        if src.count(old) != 1:
            raise SystemExit(f"mutant {name}: {old!r} occurs {src.count(old)} times in the port")
        exec(compile(src.replace(old, new), iei.__file__, "exec"), iei.__dict__)
    elif name == "pow":
        iei._pow = lambda x, y: iei._exp(y * iei._log(x))
    elif name == "nint":
        iei.nint = jnp.round
    elif name:
        raise SystemExit(f"unknown mutant {name!r}")


def config(z, **widths):
    """The case's ICON settings; at the hard limit unless ``widths`` are given."""
    d = iei.IconEcradInterfaceConfig._field_defaults
    return iei.IconEcradInterfaceConfig()._replace(
        **{f: type(v)(z[f"set_{f}"]) for f, v in d.items() if f"set_{f}" in z.files},
        **(widths or iei.ICON_ECRAD_INTERFACE_HARD_LIMIT))


def arrays(z, *names):
    return {k: jnp.asarray(z[f"in_{k}"]) for k in names}


def run_single_level(z, cfg, _):
    a, s = arrays(z, "lon", "lat"), jnp.asarray(z["in_sfc"])
    day, hour, minute = (int(v) for v in z["set_idate"])
    names = ("cosmu0", "tsfc", "albvisdif", "albnirdif", "albvisdir", "albnirdir", "emis_rad")
    out = jax.jit(lambda a, s: iei.ecrad_set_single_level(
        cfg, day=day, hour=hour, minute=minute, **a, **{k: s[:, i] for i, k in enumerate(names)}))(a, s)
    n = s.shape[0]
    shapes = dict(cos_sza=(n,), skin_temperature=(n,), sw_albedo=(n, 2), sw_albedo_direct=(n, 2), lw_emissivity=(n, 1),
                  iseed=(n,))
    if {k: v.shape for k, v in out.items()} != shapes:
        raise AssertionError(f"single level outputs {({k: v.shape for k, v in out.items()})}")
    res = {k: out[k] for k in ("cos_sza", "skin_temperature", "iseed")}
    res["lw_emissivity"] = out["lw_emissivity"][:, 0]
    for b in (0, 1):
        res[f"sw_albedo_{b + 1}"] = out["sw_albedo"][:, b]
        res[f"sw_albedo_direct_{b + 1}"] = out["sw_albedo_direct"][:, b]
    return res


def run_thermodynamics(z, cfg, _):
    return jax.jit(iei.ecrad_set_thermodynamics)(*(jnp.asarray(z[f"in_{k}"]) for k in ("temp", "pres", "pres_ifc")))


def cloud_inputs(z):
    """Keyword arguments of ``ecrad_set_clouds``, with the pointers ICON's caller associates (rule O6)."""
    icpl = int(z["set_icpl_reff"])
    q, reff = z["in_q"], z["in_reff"]
    a = dict(qc=q[..., 0], qi=q[..., 1], clc=z["in_clc"], temp=z["in_temp"], pres=z["in_pres"], lat=z["in_lat"],
             fact_reffc=z["set_fact_reffc"], clc_min=z["set_clc_min"])
    if icpl == 0:
        a.update(acdnc=z["in_acdnc"], fr_land=z["in_land"][:, 0], fr_glac=z["in_land"][:, 1])
    else:
        a.update(reff_liq=reff[..., 0], reff_frz=reff[..., 1])
    if icpl == 2:
        a.update(qr=q[..., 2], qs=q[..., 3], reff_rain=reff[..., 2], reff_snow=reff[..., 3])
        if int(z["set_iqg_present"]):
            a.update(qg=q[..., 4], reff_graupel=reff[..., 4])
    if int(z["set_lcalculate_fsd"]):
        a.update(fsd=z["in_fsd"])
    static = dict(icpl_reff=icpl, use_general_cloud_optics=bool(z["set_use_general_cloud_optics"]),
                  hyd_list=tuple(int(i) for i in z["set_hyd"]))
    return {k: jnp.asarray(v) for k, v in a.items()}, static


def run_clouds(z, cfg, consts):
    a, static = cloud_inputs(z)
    out = jax.jit(lambda a, c: iei.ecrad_set_clouds(cfg, c, **static, **a))(a, consts)
    per_type = {f"{k}[{i}]": v for k in PER_TYPE for i, v in enumerate(out.pop(k))}
    return {**out, **per_type}                                                # every output, so that an extra one fails


def gas_inputs(z):
    a = arrays(z, "pres", "qv", "o3")
    a["ext"] = {g: jnp.asarray(z["in_ext"][..., i]) for i, g in enumerate(EXT)}
    a["ghg_mmr"] = {g: jnp.asarray(z["in_ghg"][i]) for i, g in enumerate(GHG)}
    return a


def run_gas(z, cfg, consts):
    out = jax.jit(lambda a, c: iei.ecrad_set_gas(cfg, c, **a))(gas_inputs(z), consts)
    units = iei.ecrad_gas_units(cfg)
    if set(units) != set(out) or not set(out) <= set(GAS_NAMES):
        raise AssertionError(f"units of {sorted(units)} but gases {sorted(out)}")
    res = {}
    for i, g in enumerate(GAS_NAMES):
        unit, well_mixed = units.get(g, (None, False))
        res.update({f"mixing_ratio[{i}]": out.get(g), f"units[{i}]": np.int32(UNIT_CODE.get(unit, 0)),
                    f"well_mixed[{i}]": np.int32(well_mixed), f"n_put[{i}]": np.int32(g in out)})
    return res


def check_gas_invalid(z):
    """All eight selectors hold 99: ICON's stand-in finish counted 8 calls; each one alone must raise here."""
    n = 0
    for f in (f for f in iei.IconEcradInterfaceConfig._fields if f.startswith("irad_")):
        if int(z[f"set_{f}"]) != 99:
            return False
        try:
            iei.ecrad_set_gas(iei.IconEcradInterfaceConfig()._replace(**{f: 99}),
                              iei.icon_ecrad_interface_constants(), **gas_inputs(z))
        except ValueError as e:
            n += f in str(e)
    return n == int(z["out_gas_n_finish"][0])


def flux_inputs(z):
    flux = {k: jnp.asarray(z["in_flx"][..., i]) for i, k in enumerate(FLUX)}
    flux["sw_dn_surf_band"] = jnp.asarray(z["in_band"][:, :, 0].T)
    flux["sw_dn_direct_surf_band"] = jnp.asarray(z["in_band"][:, :, 1].T)
    wts = {}
    for j, k in enumerate(("nir_weights", "vis_weights", "par_weights")):
        n = int(z["in_nw"][j])
        wts[k] = (tuple(int(b) - 1 for b in z["in_ib"][:n, j]), tuple(float(w) for w in z["in_wgt"][:n, j]))
    return flux, wts


def run_store_fluxes(z, cfg, _):
    flux, wts = flux_inputs(z)
    return jax.jit(lambda f, mu, mask, s: iei.ecrad_store_fluxes(cfg, f, cosmu0=mu, cosmu0mask=mask, zsct=s, **wts))(
        flux, jnp.asarray(z["in_cosmu0"]), jnp.asarray(z["in_mask"] != 0), jnp.asarray(z["in_zsct"]))


def diffuse_inputs(z):
    return dict(arrays(z, "clc", "pres", "temp", "cosmu0"), sw_dn=jnp.asarray(z["in_flx"][..., 0]),
                **{k: jnp.asarray(z[f"out_store_fluxes_{k}"]) for k in DIFF3D})


def run_add_3d(z, cfg, consts):
    return jax.jit(lambda a, c: iei.add_3d_diffuse_rad(cfg, c, **a))(diffuse_inputs(z), consts)


def tegen_inputs(z):
    nlw, nsw = z["out_tegen_od_lw"].shape[0], z["out_tegen_od_sw"].shape[0]
    return (tuple(jnp.asarray(z["in_zaeq"][..., i]) for i in range(5)),
            [jnp.asarray(z["in_scal"][..., i]) for i in range(3)], dict(n_bands_lw=nlw, n_bands_sw=nsw))


def run_tegen(z, cfg, _):
    zaeq, scal, bands = tegen_inputs(z)
    out = jax.jit(lambda q, s: iei.nwp_ecrad_prep_aerosol_tegen(q, *s, **bands))(zaeq, scal)
    return {k: jnp.transpose(v, (2, 1, 0)) for k, v in out.items()}           # ecRad's (band, level, column)


RUNNERS = dict(single_level=run_single_level, thermodynamics=run_thermodynamics, clouds=run_clouds, gas=run_gas,
               store_fluxes=run_store_fluxes, add_3d=run_add_3d, tegen=run_tegen)
# oracle outputs that are call counters, not arrays of a kernel; cosmu0 comes back unchanged from ICON
NOT_PORTED = {"n_calc_saturation_wrt_liquid", "n_set_overlap_param", "n_set_gas_units", "n_finish", "n_message",
              "cosmu0"}
PER_TYPE = ("mixing_ratio", "effective_radius")
PER_GAS = ("units", "well_mixed", "n_put")


def oracle(z, kern):
    ref, prefix = {}, f"out_{kern}_"
    for k in z.files:
        nm = k[len(prefix):]
        if not k.startswith(prefix) or nm in NOT_PORTED:
            continue
        v = z[k]
        if nm in PER_TYPE:
            ref.update({f"{nm}[{i}]": v[..., i] for i in range(v.shape[-1])})
        elif nm in PER_GAS:
            ref.update({f"{nm}[{i}]": v[i] for i in range(v.shape[0])})
        else:
            ref[nm] = v
    return ref


def compare(z, kern, res):
    """``{output: why it differs}`` (empty = bitwise) and the number of cells excused as subnormal."""
    ref, bad, n_sub = oracle(z, kern), {}, 0
    if set(res) != set(ref):
        return {"names": sorted(set(res) ^ set(ref))}, 0
    sentinel = float(z["set_sentinel"])
    for k, r in ref.items():
        unwritten = r.dtype.kind == "f" and bool(np.all(r == sentinel))
        if res[k] is None or unwritten:
            if not (res[k] is None and unwritten):
                bad[k] = "written on one side only"
            continue
        got = np.asarray(res[k])
        if got.shape != r.shape or got.dtype != r.dtype:
            bad[k] = f"{got.shape} {got.dtype} vs {r.shape} {r.dtype}"
        elif r.dtype.kind != "f":
            if not np.array_equal(got, r):
                bad[k] = f"{int(np.sum(got != r))} integers differ"
        else:
            both_nan = np.isnan(got) & np.isnan(r)
            s = aes.stats(np.where(both_nan, 0.0, got), np.where(both_nan, 0.0, r))
            n_sub += s["n_subnormal_only"]
            if s["n_not_bitwise"] != s["n_subnormal_only"]:
                bad[k] = (f"{s['n_not_bitwise']} of {s['n']} values, max {s['max_ulp']} ulp, rel {s['max_rel']:.2e}, "
                          f"nan mismatch {s['nan_mismatch']}")
    return bad, n_sub


def run_all(bank, quiet=False):
    """The set of kernels with a mismatch."""
    files = sorted(Path(bank).glob("*.npz"))
    if {f.stem for f in files} != set(CASES):
        diff = sorted({f.stem for f in files} ^ set(CASES))
        raise SystemExit(f"{bank} does not hold the cases of fixtures.py: {diff}")
    failed, pairs, cells = set(), 0, 0
    consts = iei.icon_ecrad_interface_constants()
    for f in files:
        z = np.load(f)
        if z["set_kernels"].tolist() != CASES[f.stem]:
            raise SystemExit(f"{f.stem} holds kernels {z['set_kernels'].tolist()}, not {CASES[f.stem]}")
        verdicts = []
        for kern in z["set_kernels"].tolist():
            pairs += 1
            if f.stem == "gas_invalid":
                bad, n_sub = ({} if check_gas_invalid(z) else {"selectors": "not every invalid value raises"}), 0
            else:
                bad, n_sub = compare(z, kern, RUNNERS[kern](z, config(z), consts))
            cells += n_sub
            if bad:
                failed.add(kern)
            verdicts.append(f"{kern} {f'DIFF {bad}' if bad else 'BITWISE'}"
                            + (f" except {n_sub} subnormal-only cells" if n_sub else ""))
        if not quiet:
            print(f"RESULT {f.stem}: " + "; ".join(verdicts))
    if not quiet:
        print(f"RESULT port-vs-oracle: {len(files)} cases, {pairs} kernel runs, {cells} subnormal-only cells, "
              + (f"NOT BITWISE in {sorted(failed)}" if failed else "ALL BITWISE"))
    return failed


def run_mutants(bank):
    clean, missed = dict(iei.__dict__), []
    for name, kernel in {**{k: k for k in MUTANTS}, **HOOK_MUTANTS}.items():
        iei.__dict__.update(clean)
        if name in MUTANTS:
            apply_mutant(name)
        swap_libm()
        if name in HOOK_MUTANTS:
            apply_mutant(name)
        failed = run_all(bank, quiet=True)
        print(f"RESULT mutant {name}: not bitwise in {sorted(failed)}")
        if failed != {kernel}:
            missed.append(name)
    print("RESULT mutants: " + (f"NOT CAUGHT AS EXPECTED: {missed}" if missed else "ALL CAUGHT"))
    return not missed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bank")
    ap.add_argument("--libm", action="store_true")
    ap.add_argument("--mutant", default="")
    ap.add_argument("--all-mutants", action="store_true")
    a = ap.parse_args()
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} libm={a.libm} "
          f"mutant={a.mutant!r} node {platform.node()}")
    if a.all_mutants:
        return 0 if run_mutants(a.bank) else MISMATCH_EXIT
    if a.mutant in MUTANTS:
        apply_mutant(a.mutant)
    if a.libm:
        swap_libm()
    if a.mutant not in MUTANTS:
        apply_mutant(a.mutant)
    return MISMATCH_EXIT if run_all(a.bank) else 0


if __name__ == "__main__":
    sys.exit(main())
