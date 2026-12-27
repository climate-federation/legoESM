"""JAX port (atmosphere/physics/icon_cape_parcel.py) vs the banked outputs and traces of the compiled ICON routines.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python compare_port.py BANKED_DIR [--no-libm] [--cases CASE ...] [--mutants [SITE ...]]

Every array of every case, eager and under jit, with glibc ``exp`` / ``log`` / ``log10`` / ``pow`` swapped in
(``--no-libm``: XLA's own): the 22 outputs, and the state of the parcel after every level (``tr_*``) of the ascents
that ``icon_cape_cin_ml``, ``icon_cape_cin_mu`` and ``icon_parcel_ascent`` run.  BITWISE means NaN at the same places
and every other value equal bit for bit (vote Q17).  Exit 0 only if everything is bitwise, else 4.

``--mutants``: change ONE operation of the port at a time (MUTANTS; all of them, or the sites named), run the case that
can see it, and print which arrays stop being bitwise.  Exit 4 if every site was noticed, 5 if one was not; the unchanged
port must be bitwise on those cases first.
"""
import argparse
import importlib.util
import inspect
import os
import pathlib
import platform
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics import icon_cape_parcel as cp

MISMATCH_EXIT, SURVIVED_EXIT = 4, 5
CASES = ("alt", "eps_literal", "free_random", "function_bands", "functions", "nonconverged", "smooth_bands", "soundings",
         "thresholds")

# site -> (port function, the operation, its replacement, the case that sees it).  *_tie: the other side of an exact
# tie; *_order: the same formula evaluated in another order
MUTANTS = {
    # ascent
    "work_order": ("_ascent", "excess / tv_env * _GRAV * dz", "excess * _GRAV * dz / tv_env", "free_random"),
    "saturation_tie": ("_ascent", "qvp_start >= q_sat", "qvp_start > q_sat", "thresholds"),
    "first_guess": ("_ascent", "if_(_share(start, here), t_env, if_(_share(c.moist, moist), c.tp, t_dry))",
                    "if_(_share(c.moist, moist), c.tp, t_dry)", "soundings"),
    "lfc_at_start": ("_ascent", "buo > 0.0, buo", "buo >= 0.0, buo", "thresholds"),
    "inversion_factor": ("_ascent", "_CC_COMP * jnp.abs(c.cin_above) > c.cape", "jnp.abs(c.cin_above) > c.cape", "free_random"),
    "cin_at_start": ("_ascent", "jnp.less_equal, jnp.less)", "jnp.less_equal, jnp.less_equal)", "free_random"),
    "p500_tie": ("_ascent", "(prs <= _P_SI_STOP) &", "(prs < _P_SI_STOP) &", "thresholds"),
    # Newton iteration
    "newton_eps": ("_moist_adiabat", "residual < _NEWTON_EPS", "residual < 0.03", "eps_literal"),
    "newton_count": ("_moist_adiabat", "_NEWTON_MAX, update", "_NEWTON_MAX - 1, update", "nonconverged"),
    "newton_last_update": ("_moist_adiabat", "if_(running, new, t)", "if_(and_(running, not_(stop)), new, t)", "eps_literal"),
    # nearest level
    "nearest_tie": ("_nearest_level", "<= jnp.abs(above - target)", "< jnp.abs(above - target)", "thresholds"),
    "nearest_lowest_pair": ("_nearest_level", "(k < x.shape[-1] - 1)", "(k < x.shape[-1])", "free_random"),
    # parcels
    "ml_depth_tie": ("icon_cape_cin_ml", "prs > p_low - _ML_DEPTH", "prs >= p_low - _ML_DEPTH", "thresholds"),
    "ml_start_tie": ("icon_cape_cin_ml", "prs > p_low - 0.5 * _ML_DEPTH", "prs >= p_low - 0.5 * _ML_DEPTH", "thresholds"),
    "ml_sum_order": ("icon_cape_cin_ml", "if_(layer, x, 0.0), reverse=True)", "if_(layer, x, 0.0))", "soundings"),
    "mu_maximum": ("icon_cape_cin_mu", "nlev - 1 - from_below",
                   "kmoist + jnp.argmax(theta_e[..., kmoist:], axis=-1)", "thresholds"),
    "mu_limit_tie": ("icon_cape_cin_mu", "<= config.z_limit_m", "< config.z_limit_m", "thresholds"),
    "mu_above_limit": ("icon_cape_cin_mu", "-jnp.inf)", "jnp.inf)", "soundings"),
    "cosmo_depth_tie": ("icon_cape_cin_mu_cosmo", "prs[..., k] > limit", "prs[..., k] >= limit", "thresholds"),
    # indices
    "p850_tie": ("icon_si_sli_swiss", "prs >= _P_SI_START", "prs > _P_SI_START", "thresholds"),
    "swiss_order": ("icon_si_sli_swiss", "/ (_SW_A - x)", "* (1.0 / (_SW_A - x))", "soundings"),
    # the other columns
    "cloud_tie": ("icon_cloud_top", "clc > _CLC_TOP", "clc >= _CLC_TOP", "thresholds"),
    "wet_bulb_tie": ("icon_snowfall_limit", "wet >= wbl", "wet > wbl", "thresholds"),
    "wet_bulb_order": ("_wet_bulb_C", "(p_hpa * _DECI)", "(p / _DECI)", "soundings"),
    "snow_top_tie": ("icon_snowfall_limit", "< _Z_SNOW_TOP", "<= _Z_SNOW_TOP", "eps_literal"),
    "snow_top_none": ("icon_snowfall_limit", "< _Z_SNOW_TOP, 1)", "< _Z_SNOW_TOP, nlev)", "free_random"),
    "integral_order": ("icon_vertical_integral", "average * (zup - zlow)",
                       "total * (zup - zlow) / jnp.where(thick, depth, 1.0)", "soundings"),
    # elemental functions
    "esat_coefficients": ("icon_esat_water", "_satpres(config)", "_SATPRES[1]", "functions"),
    "fqvs_order": ("icon_fqvs", "_RDV * e / (p - _O_M_RDV * e)", "_RDV * (e / (p - _O_M_RDV * e))", "functions"),
    "fthetae_order": ("icon_fthetae", "/ (t * (1.0 - q))", "/ t / (1.0 - q)", "functions"),
    "dewpoint_tie": ("icon_dewpoint_water", "q > _DEWPOINT_Q_MIN", "q >= _DEWPOINT_Q_MIN", "functions"),
}

TRACE_REAL = ("tp", "qvp", "buo", "cape", "cin", "cin_help")
ASCENTS = {"ml": ("cape_ml", "cin_ml", "cape_3km", "lcl_ml", "lfc_ml"), "mu": ("cape_mu", "cin_mu"),
           "free": ("asc_cape", "asc_cape3km", "asc_cin", "asc_klcl", "asc_klfc", "asc_si")}


def glibc_hook(name, nargs=1):
    """The glibc hook of the AES graupel comparison (host callback, one scalar call per element)."""
    path = pathlib.Path(__file__).resolve().parents[2] / "aes_muphys" / "port" / "compare_port.py"
    spec = importlib.util.spec_from_file_location("aes_compare_port", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.glibc_hook(name, nargs)


def use_libm():
    cp._exp, cp._log, cp._log10, cp._pow = (glibc_hook(*a) for a in (("exp",), ("log",), ("log10",), ("pow", 2)))


def load(banked, name):
    """Inputs and settings, and ICON's arrays, of one case.  Every banked file must be one of CASES."""
    found = sorted(p.stem for p in pathlib.Path(banked).glob("*.npz"))
    if found != list(CASES):
        raise SystemExit(f"{banked} holds {found}, expected {CASES}")
    with np.load(pathlib.Path(banked) / f"{name}.npz") as z:
        fx = {k.split("_", 1)[1]: z[k] for k in z.files if k.startswith(("in_", "set_"))}
        ref = {k.removeprefix("out_"): z[k] for k in z.files if k.startswith(("out_", "tr_"))}
    return fx, ref


def with_profile(fn):
    """``fn``, which runs exactly one ascent, returning also the state of that ascent after every level."""
    def run(*args):
        seen, original = [], cp._ascent

        def recorder(*a, **k):
            seen.append(original(*a, **k))
            return seen[-1]

        cp._ascent = recorder
        try:
            out = fn(*args)
        finally:
            cp._ascent = original
        (_, profile), = seen
        return out, profile
    return run


def configuration(widths, **settings):
    """ICON's hard form except for the smoothing widths given."""
    return cp.IconCapeParcelConfig(**{**cp.ICON_CAPE_PARCEL_HARD_LIMIT, **widths, **settings})


def routines(fx, **widths):
    """``(output names or the tag of a traced ascent, port function of arrays only, arguments)`` for a column case."""
    cfg = configuration(widths, itype_satpres=int(fx["itype"]), z_limit_m=float(fx["z_limit"]), wbl_C=float(fx["wbl"]))
    top, top_mu, top_vi = (int(fx[k]) - 1 for k in ("kmoist", "kmoist_mu", "vi_kstart"))
    env = tuple(jnp.asarray(fx[k]) for k in ("te", "qve", "prs", "hhl"))
    te, qve, prs, hhl = env
    u, v, clc, h = (jnp.asarray(fx[k]) for k in ("u", "v", "clc", "h"))

    def integrals(hhl, f):
        rows = [cp.icon_vertical_integral(hhl, f, float(lo), float(hi), bool(agl), bool(mean), bool(rescale), top_vi)
                for lo, hi, agl, mean, rescale in fx["vi"]]
        return (jnp.stack(rows, axis=1),)

    return [
        (("snowlmt",), lambda *a: (cp.icon_snowfall_limit(*a, fx["hhlr"], cfg),), (te, prs, qve, hhl)),
        ("ml", with_profile(lambda *a: cp.icon_cape_cin_ml(*a, top, cfg)), env),
        ("mu", with_profile(lambda *a: cp.icon_cape_cin_mu(*a, top_mu, cfg)), env),
        (("cape_mu_cosmo", "cin_mu_cosmo"), lambda *a: cp.icon_cape_cin_mu_cosmo(*a, top, cfg), env),
        (("si", "sli", "swiss12", "swiss00"), lambda *a: cp.icon_si_sli_swiss(*a, top, cfg), (*env, u, v)),
        (("cloudtop",), lambda *a: (cp.icon_cloud_top(*a, top, cfg),), (clc, h)),
        ("free", with_profile(lambda *a: cp.icon_parcel_ascent(*a, top, cfg)[:len(ASCENTS["free"])]),
         (*env, jnp.asarray(fx["kstart"] - 1), jnp.asarray(fx["qvp_start"]), jnp.asarray(fx["te_start"]))),
        (("vert_integral",), integrals, (hhl, u)),
    ]


def elemental(fx, **widths):
    """``(output name, port function of arrays only, arguments)`` for a case of points."""
    t, e, p, q = (jnp.asarray(fx[k]) for k in ("t", "e", "p", "q"))
    out = [("fqvs", lambda e, p: cp.icon_fqvs(e, p, configuration(widths)), (e, p)), ("fthetae", cp.icon_fthetae, (t, p, q))]
    for tag, itype in (("dwd", 1), ("ifs", 2)):
        cfg = configuration(widths, itype_satpres=itype)
        out += [(f"esat_water_{tag}", lambda t, c=cfg: cp.icon_esat_water(t, c), (t,)),
                (f"dewpoint_water_{tag}", lambda q, p, c=cfg: cp.icon_dewpoint_water(q, p, c), (q, p))]
    return out


def trace_arrays(tag, profile, nlev):
    """The bank's form of a profile: ``(ncol, nlev)``, ICON's 1-based levels, 0 (reals) and -1 (integers) where the
    ascent was not."""
    state, visited, count = profile
    state = {k: np.asarray(x) for k, x in state._asdict().items()}
    values = {k: (state[k], 0.0) for k in TRACE_REAL}
    values.update(lcllev=(state["lcl"] + 1, -1), lfclev=(state["lfc"] + 1, -1), lfcfound=(state["second_lfc"], -1),
                  icount=(np.asarray(count), -1))
    visited = np.asarray(visited)
    out = {}
    for name, (x, fill) in values.items():
        full = np.full((visited.shape[1], nlev), fill, dtype=np.float64 if name in TRACE_REAL else np.int32)
        full[:, nlev - visited.shape[0]:] = np.where(visited, x, fill).T
        out[f"tr_{tag}_{name}"] = full
    return out


def port_arrays(fx, jit):
    """Every banked array of a case, computed by the port."""
    wrap = jax.jit if jit else (lambda f: f)
    if "te" not in fx:
        return {name: np.asarray(wrap(fn)(*args)) for name, fn, args in elemental(fx)}
    out = {}
    for names, fn, args in routines(fx):
        got = wrap(fn)(*args)
        if names in ASCENTS:
            got, profile = got
            out.update(trace_arrays(names, profile, fx["te"].shape[1]))
            names = ASCENTS[names]
        out.update({k: np.asarray(x) for k, x in zip(names, got, strict=True)})
    for k in ("asc_klcl", "asc_klfc"):                    # ICON's numbers: 1-based, 0 = none
        out[k] = (out[k] + 1).astype(np.int32)
    return out


def bitwise(got, ref):
    """Per element; NaN payloads are not compared."""
    if got.shape != ref.shape or got.dtype != ref.dtype:
        raise SystemExit(f"shape or type: {got.shape} {got.dtype} against {ref.shape} {ref.dtype}")
    if ref.dtype != np.float64:
        return got == ref
    return (got.view(np.uint64) == ref.view(np.uint64)) | (np.isnan(got) & np.isnan(ref))


def describe(key, got, ref, same, labels):
    rows = np.flatnonzero(~same.reshape(len(same), -1).all(axis=1))
    text = f"DIFF in {len(rows)} of {len(same)} rows, max {np.nanmax(np.abs(got.astype(float) - ref.astype(float))):.3e}"
    if key.startswith("tr_"):                             # the ascent runs from the last level up
        at = [int(np.flatnonzero(~same[i]).max()) + 1 for i in rows]
        text += f"; lowest differing ICON level {max(at)}"
    return text + f"; first {[str(labels[i]) for i in rows[:3]]}"


def compare(banked, cases, modes=("eager", "jit"), quiet=False):
    """Number of arrays compared, and the names of those that are not bitwise (``case/array mode``)."""
    n, bad = 0, []
    for name in cases:
        fx, ref = load(banked, name)
        labels = fx.get("label", np.arange(len(next(iter(ref.values())))))
        for mode in modes:
            start = time.time()
            got = port_arrays(fx, mode == "jit")
            if got.keys() != ref.keys():
                raise SystemExit(f"{name}: arrays {sorted(got.keys() ^ ref.keys())} are on one side only")
            wrong = {k: same for k in sorted(ref) if not (same := bitwise(got[k], ref[k])).all()}
            n += len(ref)
            bad += [f"{name}/{k} {mode}" for k in wrong]
            if not quiet:
                for k, same in wrong.items():
                    print(f"{name}/{k} {mode}: {describe(k, got[k], ref[k], same, labels)}")
                print(f"{name} {mode}: {len(ref) - len(wrong)} of {len(ref)} arrays BITWISE "
                      f"({len(labels)} rows, {sum(int(np.isnan(x).sum()) for x in ref.values() if x.dtype.kind == 'f')} NaN) "
                      f"[{time.time() - start:.0f} s]", flush=True)
    return n, bad


def run_mutant(banked, site):
    """The arrays that notice the changed operation, as ``case, names``."""
    fn, old, new, case = MUTANTS[site]
    original = getattr(cp, fn)
    src = inspect.getsource(original)
    if src.count(old) != 1:
        raise SystemExit(f"mutant {site}: {old!r} occurs {src.count(old)} times in {fn}")
    exec(compile(src.replace(old, new), f"<mutant {site}>", "exec"), vars(cp))
    try:
        return case, [k.split("/")[1].split()[0] for k in compare(banked, (case,), ("jit",), quiet=True)[1]]
    finally:
        setattr(cp, fn, original)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("banked")
    ap.add_argument("--no-libm", action="store_true")
    ap.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    ap.add_argument("--mutants", nargs="*", metavar="SITE")
    a = ap.parse_args()
    if not jax.config.jax_enable_x64:
        raise SystemExit("run with JAX_ENABLE_X64=1")
    if not a.no_libm:
        use_libm()
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                         cwd=pathlib.Path(__file__).parent).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} "
          f"node {platform.node()}")
    if a.mutants is not None:
        sites = a.mutants or list(MUTANTS)
        n, bad = compare(a.banked, sorted({MUTANTS[site][3] for site in sites}), ("jit",))
        if bad:
            raise SystemExit("the unchanged port is not bitwise: a mutant would prove nothing")
        survived = []
        for site in sites:
            case, moved = run_mutant(a.banked, site)
            survived += [] if moved else [site]
            print(f"MUTANT {site} on {case}: {'not bitwise: ' + ' '.join(moved) if moved else 'SURVIVED'}", flush=True)
        print(f"RESULT mutants: {len(sites) - len(survived)} of {len(sites)} noticed; survived {survived}")
        raise SystemExit(SURVIVED_EXIT if survived else MISMATCH_EXIT)
    n, bad = compare(a.banked, a.cases)
    print(f"RESULT port-vs-oracle (hard, libm={not a.no_libm}): {len(a.cases)} cases, {n} arrays, {n - len(bad)} BITWISE, "
          f"{len(bad)} differ")
    raise SystemExit(MISMATCH_EXIT if bad or not n else 0)


if __name__ == "__main__":
    main()
