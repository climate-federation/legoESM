"""JAX port (convection/icon_stoch_shallow.py) vs the banked compiled-ICON fixtures of this directory, fp64, hard form
(``ICON_NWP_STOCH_SHALLOW_SDE_HARD_LIMIT``: every width 0).

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python compare_port.py FIXTURE_DIR [--only PREFIX] [--mutant NAME] [--no-libm]

The scheme runs under ``jax.jit`` with glibc ``exp`` / ``log`` / ``pow`` / ``tgamma`` (host callbacks; XLA's own are not glibc's).
Every case runs twice, and what ICON does not read must not matter: with the banked uniform numbers, NaN in place of those marked
as never read and up to 5120; and with the 5120 numbers of the port's own generator for the banked seeds, NaN in place of every
shallow-only input of a cell that is not shallow.  One line per (case, array):

  BITWISE   same shape, dtype and bytes in every cell compared
  DIFF      not (largest absolute difference, number of differing cells)

Not compared, and counted in the last line: cells outside i_startidx..i_endidx (ICON skips them, the port has no range).
A cell with a subnormal number among its inputs is compared with ICON's result for the same cell with a zero of the same sign in
its place (cases *_flushed): XLA on x86 reads subnormal numbers as 0 (RULES.md T14).  A cloud flux that no operation touches comes
out as it went in; such values are counted in the last line and read as 0 too, any other subnormal output is WRONG.

--mutant NAME  control: ONE operation of the port changed (MUTANTS).
Exit status 0 = every compared array bitwise, 4 = at least one DIFF, 1 = wrong structure or constant.
"""
import argparse
import ctypes
import ctypes.util
import inspect
import json
import os
import pathlib
import platform
import subprocess

import jax
import jax.numpy as jnp
import numpy as np
from legoesm import constants
from legoesm.atmosphere.physics.convection import icon_stoch_deep as sd
from legoesm.atmosphere.physics.convection import icon_stoch_shallow as ss

TINY, UNREAD = np.finfo(np.float64).tiny, -999.0
# ICON's names -> (output of the port, axis 0: active 0, passive 1)
OUT = dict(pclnum_a=("cloud_number", 0), pclmf_a=("cloud_mass_flux", 0), pclnum_p=("cloud_number", 1), pclmf_p=("cloud_mass_flux", 1),
           mfp=("mass_flux", ...), clnum=("cell_clouds", ...))
# columns of out_x3d (extra_3d(:, 1:20, 2)); None: computed from the state in x3d()
X3D = (("birth_mean", 1), ("birth_mean", 0), None, None, ("births", 1), ("deaths", 1), ("births", 0), ("deaths", 0), None, ("mass_flux", ...),
       ("mass_flux_born", 1), ("mass_flux_died", 1), ("mass_flux_born", 0), ("mass_flux_died", 0), ("born_scale", 1), ("born_scale", 0),
       ("died_scale", 1), ("died_scale", 0), ("death_mean", 1), ("death_mean", 0))
# one-site mutants of FUNCTIONS, at least one per translation rule: (exact text, replacement, cases that must show it)
FUNCTIONS = ("_groups", "_clouds_in_order", "icon_shallow_stoch_sde")
MUTANTS = {
    "scale_reciprocal": ("scale = mavg / gam_1", "scale = mavg * (1.0 / gam_1)", "shallow_mixed"),                                      # T1
    "one_cloud_double": ("rdxy * _ONE_CLOUD", "rdxy * 0.9", "shallow_literal"),                                                       # T2
    "deep_always": ("(grayzone & (ktype == _DEEP))", "(ktype == _DEEP)", "shallow_mixed"),                                            # T3
    "bowen_no_minimum": ("s / q + _BOWEN_MIN", "s / q", "shallow_mixed"),                                                             # T4
    "zero_flux_upward": ("(x >= 0.0)", "(x > 0.0)", "shallow_fluxes"),                                                          # T4
    "buoyancy_order": ("t * (_VAPOUR_BUOYANCY * c_p)", "t * _VAPOUR_BUOYANCY * c_p", "shallow_evolve"),                                # T4
    "active_flux_floor": ("larger(_ACTIVE_FLUX_MIN,", "larger(0.5 * _ACTIVE_FLUX_MIN,", "shallow_fluxes"),                        # T4
    "birth_order": ("share * (mfb * area)", "share * mfb * area", "shallow_mixed"),                                                   # T5
    "death_tie": ("(number > eps,", "(number >= eps,", "shallow_edges"),                                                              # T6
    "death_without_flux": ("(flux > 0.0,", "(flux >= 0.0,", "shallow_edges"),                                                         # T6
    "death_limit": ("clouds / dt)", "2.0 * clouds / dt)", "shallow_edges"),                                                        # T6
    "death_order": ("beta) * alpha * gam_b\n", "beta) * (alpha * gam_b)\n", "shallow_other_params"),                                # T6
    "count_number": ("deaths = icon_poisson(death_mean, pick(_K_DEATHS)", "deaths = icon_poisson(death_mean, pick(_K_BIRTHS)", "shallow_mixed"),                                                          # T7
    "spinup_order": ("first * mavg * rdxy", "first * (mavg * rdxy)", "shallow_spinup"),                                               # T8
    "spinup_index": ("jnp.nan, idx + 1.0)", "jnp.nan, idx)", "shallow_spinup"),                                                    # T8
    "cap_offset": ("(n + idx * ", "(n + 1.02 * idx * ", "shallow_cap"),                                                               # T9
    "cap_births_elsewhere": ("cut.at[::2].multiply(shallow)", "cut", "shallow_cap"),                                                  # T9
    "cap_no_negative": ("ends[-1] + group", "ends[-1] + jnp.maximum(group, 0.0)", "shallow_large"),                                   # T9
    "first_flux": ("jnp.arange(1.0, log_u.shape[-1] + 1.0)", "jnp.arange(0.0, log_u.shape[-1])", "shallow_mixed"),                                            # T10
    "flux_order": ("kinv) * rdxy", "kinv) / (1.0 / rdxy)", "shallow_mixed"),                                                                  # T10
    "number_order": ("number + jnp.where(shallow, _float(births - deaths), -_float(deaths)) * rdxy", "number + births * rdxy - deaths * rdxy", "shallow_mixed"),  # T11
    "no_deaths_sign": ("-_float(deaths)", "_float(births - deaths)", "shallow_edges"),                                                # T11
    "max_zero_sign": ("fmax_gf10(0.0, number)", "jnp.maximum(0.0, number)", "shallow_edges"),            # T12
    "number_tie": ("number <= eps", "number < eps", "shallow_edges"),                                                                 # T12
    "rest_not_counted": ("mf_die, mf_die + flux)", "mf_die, mf_die)", "shallow_mixed"),                                               # T12
    "diag_tie": ("in_cell < _CLOUDS_DIAG_MIN", "in_cell <= _CLOUDS_DIAG_MIN", "shallow_edges"),                                         # T13
}


def glibc_hook(name, nargs=1):
    fn = getattr(ctypes.CDLL(ctypes.util.find_library("m")), name)
    fn.restype, fn.argtypes = ctypes.c_double, [ctypes.c_double] * nargs
    vf = np.frompyfunc(fn, nargs, 1)

    def host(*x):
        return np.asarray(vf(*(np.asarray(v, np.float64) for v in x)), dtype=np.float64).reshape(np.shape(x[0]))

    def hook(*x):
        x = jnp.broadcast_arrays(*(jnp.asarray(v, jnp.float64) for v in x))
        return jax.pure_callback(host, jax.ShapeDtypeStruct(x[0].shape, x[0].dtype), *x, vmap_method="expand_dims")
    return hook


def plant(name):
    """Redefine the function that holds the operation, with that one changed."""
    old, new, _ = MUTANTS[name]
    src = {f: inspect.getsource(getattr(ss, f)) for f in FUNCTIONS}
    (src,) = (s for s in src.values() if old in s)
    assert src.count(old) == 1, (old, src.count(old))
    exec(compile("from __future__ import annotations\n" + src.replace(old, new), f"<mutant {name}>", "exec"), vars(ss))


class Report:
    def __init__(self):
        self.n = self.ok = self.bad = self.wrong = 0

    def array(self, tag, o, p):
        self.n += 1
        o, p = np.asarray(o), np.asarray(p)
        if o.shape != p.shape or o.dtype != p.dtype or not o.size:
            self.wrong += 1
            print(f"{tag}: SHAPE/DTYPE {o.shape} {o.dtype} vs {p.shape} {p.dtype}")
        elif o.tobytes() == p.tobytes():
            self.ok += 1
            print(f"{tag}: BITWISE")
        else:
            self.bad += 1
            cells = np.ascontiguousarray(o).view(np.uint64) != np.ascontiguousarray(p).view(np.uint64)
            where = np.unique(np.nonzero(cells)[0])
            print(f"{tag}: DIFF max_abs {np.nanmax(np.abs(o - p)):.3e} n_diff {int(cells.sum())}/{o.size}, first cells {where[:6].tolist()}"
                  + (f", columns {(np.unique(np.nonzero(cells)[1]) + 1).tolist()}" if o.ndim == 2 else ""))

    def check(self, tag, ok):
        if not ok:
            self.wrong += 1
            print(f"{tag}: WRONG")


def subnormal(x):
    return (x != 0) & (np.abs(x) < TINY)


def zero(x):
    """A zero of the same sign in place of a subnormal number."""
    return np.where(subnormal(x), np.copysign(0.0, x), x)


def uniforms(z):
    """The banked uniform numbers, 5120 per cell, NaN where ICON reads none."""
    u = np.full((z["in_mfb"].size, sd.N_STREAMS), np.nan)
    u[:, :z["in_u"].shape[1]] = np.where(z["in_u"] == UNREAD, np.nan, z["in_u"])
    return u


def scheme(z, config, u, fill):
    """The port on one banked case; ``fill``: NaN in the inputs that only shallow cells use, where the cell is not shallow."""
    kt, base = z["in_ktype"], z["in_mbas_con"]
    n = kt.size
    phi = np.where(base > 0, z["in_pgeoh"][np.arange(n), base - 1], np.nan)
    only = [z["in_mfb"], z["in_shfl"], z["in_lhfl"], z["in_temp_s"], phi, z["in_dh"]]
    if fill:
        shallow = (kt == 2) | ((kt == 1) & (z["in_lgrayzone"] == 1))
        only = [np.where(shallow, x, np.nan) for x in only]
    state = [np.stack([z["in_" + k + "_a"], z["in_" + k + "_p"]]) for k in ("pclnum", "pclmf")]
    out = jax.jit(lambda *a: ss.icon_shallow_stoch_sde(*a, config, spinup=bool(z["in_lspinup"]), grayzone=bool(z["in_lgrayzone"])))(
        only[0], kt, z["in_cell_area"], *only[1:], *state, u, float(z["in_ptsphy"]))
    return jax.tree.map(np.asarray, out)


def x3d(out, area):
    number = out.cloud_number * area
    col = [None if f is None else getattr(out, f[0])[f[1]] for f in X3D]
    col[2], col[3], col[8] = number[1], number[0], (out.cloud_number[0] + out.cloud_number[1]) * area
    return np.stack(col, axis=1)


def run_case(name, z, params, rep, skipped, twin):
    n = z["in_mfb"].size
    inside = np.zeros(n, bool)
    inside[int(z["in_kidia"]) - 1:int(z["in_kfdia"])] = True
    tiny = np.any([subnormal(z["in_" + k]) for k in ("shfl", "lhfl", "pclnum_a", "pclmf_a", "pclnum_p", "pclmf_p", "mfb", "dh", "temp_s")], axis=0)
    skipped[:2] += [int((~inside).sum()), int(tiny.sum())]
    icon, banked = {k: z["out_" + k].copy() for k in (*OUT, "x3d")}, uniforms(z)
    if tiny.any():
        t = twin(name)
        rep.check(f"{name}/twin", all((zero(v) if v.dtype == np.float64 else v).tobytes() == t[k].tobytes()
                                      for k, v in z.items() if k.startswith("in_") and k != "in_u"))
        banked[tiny] = uniforms(t)[tiny]
        for k in icon:
            icon[k][tiny] = t["out_" + k][tiny]
    k_wei, kinv, alpha, beta, *rest = params
    rep.check(f"{name}/kinv", kinv == 1.0 / k_wei)
    config = ss.IconStochShallowConfig(k_wei, alpha, beta, *rest, **ss.ICON_NWP_STOCH_SHALLOW_SDE_HARD_LIMIT)
    own = jax.jit(lambda s: sd.icon_minstd_uniform(sd.icon_minstd_state(s))[1])(z["in_lseed"])
    for lab, u, fill in (("", banked, False), ("(own u)", own, True)):
        out = scheme(z, config, u, fill)
        mine = {k: getattr(out, f)[a] for k, (f, a) in OUT.items()} | {"x3d": x3d(out, z["in_cell_area"])}
        for k, p in mine.items():
            if subnormal(p).any():
                same_as_input = p == z.get("in_" + k, np.nan)
                rep.check(f"{name}{lab}/{k} subnormal", (same_as_input & tiny)[subnormal(p)].all())
                skipped[2] += int(subnormal(p).sum())
                p = zero(p)
            rep.array(f"{name}{lab}/{k}", icon[k][inside], p[inside])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixdir", type=pathlib.Path)
    ap.add_argument("--only", default="", help="comma-separated names of cases, or prefixes ending in *")
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    ap.add_argument("--no-libm", action="store_true", help="XLA's own functions (measurement)")
    a = ap.parse_args()
    assert jax.config.read("jax_enable_x64"), "run with JAX_ENABLE_X64=1"
    if not a.no_libm:
        sd._exp, sd._log, ss._log = glibc_hook("exp"), glibc_hook("log"), glibc_hook("log")
        ss._pow, ss._gamma = glibc_hook("pow", 2), glibc_hook("tgamma")
    if a.mutant:
        plant(a.mutant)
        a.only = a.only or MUTANTS[a.mutant][2]
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=pathlib.Path(__file__).parent).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} libm={not a.no_libm} "
          f"mutant={a.mutant} node {platform.node()}")
    meta = json.loads((a.fixdir / "meta.json").read_text())
    rep, skipped = Report(), np.zeros(3, int)
    c = ss.IconStochShallowConfig()
    mine = dict(k_wei=c.weibull_shape, kinv=1.0 / c.weibull_shape, alpha_mf=c.lifetime_factor, beta_mf=c.lifetime_exponent, m0=c.active_flux_intercept,
                C1=c.active_flux_slope, active_fraction=c.active_fraction, mavg1=c.passive_cloud_mass_flux, alv=constants.L_v_icon, cpd=constants.c_pd)
    rep.check("constants", mine == meta["constants"])
    only = a.only.split(",")
    names = [n for n in meta["cases"] if not a.only or n in only or n.startswith(tuple(o[:-1] for o in only if o.endswith("*")))]
    if sorted(meta["cases"]) != sorted(f.stem for f in a.fixdir.glob("*.npz")) or not names:
        raise SystemExit("RESULT WRONG: meta.json and the .npz files do not list the same cases, or none is selected")

    def load(name):
        return dict(np.load(a.fixdir / f"{name}.npz"))
    for name in names:
        z = load(name)
        if name == "gamma":
            rep.array("gamma", z["out_gamma"], jax.jit(ss._gamma)(z["in_x"]))
        else:
            run_case(name, z, meta["cases"][name]["params"], rep, skipped, lambda n: load(n + "_flushed"))
    print(f"RESULT port vs ICON (hard, libm={not a.no_libm}, mutant={a.mutant}, only={a.only!r}): {len(names)} cases, {rep.n} arrays compared, "
          f"{rep.ok} BITWISE, {rep.bad} differ, {rep.wrong} wrong; {skipped[0]} cells outside the range not compared, {skipped[1]} cells with "
          f"a subnormal input compared with ICON's result for a zero in its place, {skipped[2]} cloud fluxes passed through as subnormal numbers")
    raise SystemExit(1 if rep.wrong else 4 if rep.bad else 0)


if __name__ == "__main__":
    main()
