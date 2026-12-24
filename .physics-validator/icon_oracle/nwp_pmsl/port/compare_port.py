"""JAX port (atmosphere/physics/icon_pmsl.py) vs the banked compiled-ICON pressures.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python compare_port.py BANKED_DIR [--levels] [--mutant SITE] [--no-libm]

Every banked case and pressure, eager and under jit, with glibc ``exp`` / ``log`` swapped in
(``--no-libm``: XLA's own).  BITWISE means NaN at the same columns and every other value
equal bit for bit (vote B8).  ``--mutant`` changes ONE operation of the port (MUTANTS) and
must then exit 4.  Exit 0 only if everything is bitwise.  ``--levels``: instead of the pressures, the
level indices and weights (every column ICON made them for), the scan start, and the pressures of the
``icon_*`` cases computed from the port's own indices and weights.
"""
import argparse
import importlib.util
import inspect
import os
import pathlib
import platform
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics import icon_pmsl as pm

PMSL = ("pmsl_gme", "pmsl_ifs", "pmsl_ifs_corr", "pmsl_dwd", "pmsl_sai")
METHODS = {"ifs": 3, "ifs_corr": 4, "dwd": 5}       # the numbers run_oracle.py passes to ICON, not the port's names
MISMATCH_EXIT = 4
CASES = ("free_random", "icon_alt", "icon_default", "nan_probe", "smooth_bands", "thresholds")

# site -> (port function, the operation, its replacement).  *_order: another evaluation order of
# the same formula; *_tie: the other side of an exact tie; sai_clamp_operands: the MAX operands swapped
# (only a NaN tells them apart); ifs_sign: SIGN without the sign bit (only terrain -0.0 tells them apart, vote D7)
MUTANTS = {
    "gme_order": ("icon_pmsl_gme", "x * (1.0 - y * (0.5 - _THIRD * y))", "(x - x * y * (0.5 - _THIRD * y))"),
    "ifs_order": ("icon_pmsl_ifs", "t_raw - _DTDZ_STD * z_sfc", "t_raw + (-_DTDZ_STD / 3.0) * (3.0 * z_sfc)"),
    "sai_reach_tie": ("icon_pmsl_sai", "zdiff > reach", "zdiff >= reach"),
    "gradient_tie": ("_integrate", "jnp.abs(dtdz) > _DTDZ_THRESH", "jnp.abs(dtdz) >= _DTDZ_THRESH"),
    "sai_clamp_operands": ("icon_pmsl_sai", "fmax_gf10(_SAI_DTDZ_MIN, grad)", "fmax_gf10(grad, _SAI_DTDZ_MIN)"),
    "ifs_sign": ("icon_pmsl_ifs", "jnp.copysign(fmax_gf10(jnp.abs(z_sfc), _IFS_Z_MIN), z_sfc)",
                 "(jnp.where(z_sfc < 0.0, -1.0, 1.0) * fmax_gf10(jnp.abs(z_sfc), _IFS_Z_MIN))"),
}
# the same for --levels (vote L8)
LEVEL_MUTANTS = {
    "bracket_upper_tie": ("_bracket", "z[..., :-1] >= goal", "z[..., :-1] > goal"),
    "bracket_lower_tie": ("_bracket", "z[..., 1:] < goal", "z[..., 1:] <= goal"),
    "bracket_first": ("_bracket", "hit.shape[-1] - 1 - jnp.argmax(hit[..., ::-1], axis=-1)",
                      "jnp.where(jnp.any(hit, axis=-1), jnp.argmax(hit, axis=-1), hit.shape[-1] - 1)"),
    "bracket_fallback": ("_bracket", "jnp.argmax(hit[..., ::-1], axis=-1)",
                         "jnp.where(jnp.any(hit, axis=-1), jnp.argmax(hit[..., ::-1], axis=-1), 1)"),
    "ramp_order": ("icon_pmsl_ifs_levels", "* (z_sfc - _TOPO_LOW) / _TOPO_DEPTH", "* ((z_sfc - _TOPO_LOW) / _TOPO_DEPTH)"),
    "scan_tie": ("icon_pmsl_scan_start", "<= threshold", "< threshold"),
    "scan_never": ("icon_pmsl_scan_start", "near.size - 1", "near.size"),
}
LEVEL_CASES = ("levels_columns", "levels_two", "scan_start")


def glibc_hook(name):
    """The glibc hook of the AES graupel comparison (host callback, one scalar call per element)."""
    path = pathlib.Path(__file__).resolve().parents[2] / "aes_muphys" / "port" / "compare_port.py"
    spec = importlib.util.spec_from_file_location("aes_compare_port", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.glibc_hook(name, 1)


def cases(directory, names=CASES):
    """``name, inputs, settings, outputs`` of every banked case; a missing or extra file is an error."""
    paths = sorted(pathlib.Path(directory).glob("*.npz"))
    if [p.stem for p in paths] != list(names):
        raise SystemExit(f"{directory} must hold exactly {names}")
    for path in paths:
        with np.load(path) as z:
            yield path.stem, *({k[len(p):]: z[k] for k in z.files if k.startswith(p)} for p in ("in_", "set_", "out_"))


def settings(st, **widths):
    """The case's heights; ICON's hard switches unless ``widths`` says otherwise."""
    cfg = pm.IconPmslConfig(zpbl1_m=float(st["zpbl1"]), zpbl2_m=float(st["zpbl2"]),
                            z_target_m=float(st["z_target"]), extrapol_dist_m=float(st["extrapol_dist"]))
    return cfg._replace(**{**pm.ICON_PMSL_HARD_LIMIT, **widths})


def port_inputs(fx, out):
    """Positional inputs of the five calls, from a case's inputs and (icon_* cases) ICON's own
    coefficients.  ICON's level indices are 1-based, the port's 0-based (vote B3)."""
    def coef(name, tag):
        return fx[name] if name in fx else out[f"{name}_{tag}" if tag else name]

    args = {"pmsl_gme": (fx["pres"][:, -1], fx["pres_sfc"], fx["temp"][:, -1], fx["z_ifc"][:, -1])}
    for method in METHODS:
        tag = "dwd" if method == "dwd" else "ifs"          # methods 3 and 4 share one set
        args[f"pmsl_{method}"] = (fx["pres_sfc"], fx["temp"], fx["z_ifc"][:, -1], coef("kextrap", tag) - 1,
                                  coef("wfac_extrap", tag), coef("zextrap", tag))
    args["pmsl_sai"] = (fx["pres"][:, -1], fx["tempv"], fx["z_mc"][:, -1], coef("kpbl1", "") - 1,
                        coef("wfacpbl1", ""), coef("kpbl2", "") - 1, coef("wfacpbl2", ""))
    return {k: tuple(jnp.asarray(x) for x in v) for k, v in args.items()}


def kernels(cfg):
    """The five kernels as functions of their arrays only."""
    calls = {f"pmsl_{name}": (lambda *a, m=m: pm.icon_pmsl_ifs(*a, m, cfg)) for name, m in METHODS.items()}
    return dict(calls, pmsl_gme=lambda *a: pm.icon_pmsl_gme(*a, cfg), pmsl_sai=lambda *a: pm.icon_pmsl_sai(*a, cfg))


def kernels_from_heights(cfg):
    """The kernels that need a level search, with the port's own: functions of pressure, temperature, surface
    height (SAI: height of the lowest full level) and all full-level heights."""
    calls = {f"pmsl_{name}": (lambda p, t, z_sfc, z, m=m: pm.icon_pmsl_ifs(
        p, t, z_sfc, *pm.icon_pmsl_ifs_levels(z, z_sfc, m), m, cfg)) for name, m in METHODS.items()}
    return dict(calls, pmsl_sai=lambda p, t, z_low, z: pm.icon_pmsl_sai(
        p, t, z_low, *pm.icon_pmsl_sai_levels(z, cfg), cfg))


def bitwise(got, ref):
    nan = np.isnan(ref)
    return (got.shape == ref.shape and got.dtype == ref.dtype and np.array_equal(nan, np.isnan(got))
            and got[~nan].tobytes() == ref[~nan].tobytes())


def level_runs(banked):
    """``case, {array: (function, arguments)}, inputs, ICON's arrays`` of the level search: the level cases and
    the cases whose coefficients ICON made.  Port indices are 0-based, so ICON's are shifted by one."""
    levels = pathlib.Path(banked) / "levels"
    for name, fx, st, out in [*cases(banked), *cases(levels, LEVEL_CASES)]:
        if name == "scan_start":
            ref = {"start": out["start"] - 1}
            # one call per block; the slots beyond nlen are not columns of the block
            blocks = [(fx["z"][i][:n], fx["z_reference"][i][:n], fx["threshold"][i]) for i, n in enumerate(fx["nlen"])]
            yield name, {("start",): (pm.icon_pmsl_scan_start, blocks)}, fx, ref
        elif "kpbl1" in out:
            cfg = pm.IconPmslConfig(zpbl1_m=float(st["zpbl1"]), zpbl2_m=float(st["zpbl2"]))
            z, z_sfc = jnp.asarray(fx["z_mc"]), jnp.asarray(fx["z_ifc"][:, -1])
            calls = {("kpbl1", "wfacpbl1", "kpbl2", "wfacpbl2"): (lambda z, c=cfg: pm.icon_pmsl_sai_levels(z, c), [(z,)])}
            for tag, methods in (("ifs", (3, 4)), ("dwd", (5,))):          # ICON's 3 and 4 share one set
                for m in methods:
                    keys = tuple(f"{k}_{tag}" for k in ("kextrap", "wfac_extrap", "zextrap"))
                    calls[(*keys, m)] = (lambda z, s, m=m: pm.icon_pmsl_ifs_levels(z, s, m), [(z, z_sfc)])
            if "temp" in fx:
                state = port_inputs(fx, out)
                for key, f in kernels_from_heights(settings(st)).items():
                    calls[(key,)] = (lambda *a, f=f: [f(*a)], [(*state[key][:3], z)])
            yield name, calls, fx, {k: v - 1 if k.startswith("k") else v for k, v in out.items()}


def compare_levels(banked):
    """Print one line per array; returns the numbers of cases, arrays and differing arrays."""
    n_case = n_tot = n_bad = 0
    for name, calls, fx, ref in level_runs(banked):
        n_case += 1
        for keys, (fn, args) in calls.items():
            for how, f in (("eager", fn), ("jit", jax.jit(fn))):
                got = [f(*a) for a in args]
                got = [np.asarray(got)] if name == "scan_start" else [np.asarray(x) for x in got[0]]
                keys_ = [k for k in keys if isinstance(k, str)]
                tag = "".join(f" method {k}" for k in keys if not isinstance(k, str))
                for key, g in zip(keys_, got, strict=True):
                    r = ref[key]
                    same = (g.dtype.kind == "i" and np.array_equal(g, r)) if r.dtype.kind == "i" else bitwise(g, r)
                    n_tot, n_bad = n_tot + 1, n_bad + (not same)
                    cols = [] if same else np.flatnonzero(~((g == r) | ((g != g) & (r != r))))
                    print(f"{name}/{key}{tag} {how}: " + (f"BITWISE ({r.size} values)" if same else
                          f"DIFF in {len(cols)} of {r.size}; first {[str(fx['label'][i]) for i in cols[:3]]}"))
    return n_case, n_tot, n_bad


def plant(site):
    fn, old, new = {**MUTANTS, **LEVEL_MUTANTS}[site]
    src = inspect.getsource(getattr(pm, fn))
    assert src.count(old) == 1, (fn, old)
    exec(compile(src.replace(old, new), f"<mutant {site}>", "exec"), vars(pm))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("banked")
    ap.add_argument("--levels", action="store_true")
    ap.add_argument("--mutant", choices=sorted({**MUTANTS, **LEVEL_MUTANTS}))
    ap.add_argument("--no-libm", action="store_true")
    a = ap.parse_args()
    assert jax.config.jax_enable_x64, "run with JAX_ENABLE_X64=1"
    if a.mutant:
        plant(a.mutant)
    if not a.no_libm:
        pm._exp, pm._log = glibc_hook("exp"), glibc_hook("log")
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                         cwd=pathlib.Path(__file__).parent).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} "
          f"node {platform.node()}")
    if a.levels:
        n_case, n_tot, n_bad = compare_levels(a.banked)
        print(f"RESULT levels port-vs-oracle (hard, mutant={a.mutant}): {n_case} cases, {n_tot} arrays, "
              f"{n_tot - n_bad} BITWISE, {n_bad} differ")
        raise SystemExit(0 if n_tot and not n_bad else MISMATCH_EXIT)
    n_case = n_tot = n_bad = 0
    for name, fx, st, out in cases(a.banked):
        n_case += 1
        calls, args = kernels(settings(st)), port_inputs(fx, out)
        for key in PMSL:
            ref = out[key]
            for how, f in (("eager", calls[key]), ("jit", jax.jit(calls[key]))):
                got = np.asarray(f(*args[key]))
                n_tot += 1
                if bitwise(got, ref):
                    print(f"{name}/{key} {how}: BITWISE ({ref.size} columns, {int(np.isnan(ref).sum())} NaN)")
                    continue
                n_bad += 1
                differ = (got.view(np.uint64) != ref.view(np.uint64)) & ~(np.isnan(got) & np.isnan(ref))
                cols = np.flatnonzero(differ)
                print(f"{name}/{key} {how}: DIFF in {cols.size} of {ref.size} columns, max "
                      f"{np.nanmax(np.abs(got - ref)):.3e} Pa, NaN mismatch "
                      f"{int((np.isnan(got) != np.isnan(ref)).sum())}; first {[str(fx['label'][i]) for i in cols[:3]]}")
    print(f"RESULT port-vs-oracle (hard, libm={not a.no_libm}, mutant={a.mutant}): {n_case} cases, {n_tot} arrays, "
          f"{n_tot - n_bad} BITWISE, {n_bad} differ")
    raise SystemExit(0 if n_tot and not n_bad else MISMATCH_EXIT)


if __name__ == "__main__":
    main()
