"""JAX port (convection/icon_stoch_deep.py) vs the banked compiled-ICON fixtures of this directory, fp64, hard form.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python compare_port.py FIXTURE_DIR [--only PREFIX] [--mutant NAME] [--no-libm]

The three kernels run under ``jax.jit`` with glibc ``exp`` / ``log`` (host callbacks; XLA's own are not glibc's).  Every deep
case runs twice: with the banked uniform numbers, padded with NaN to 5120 (a number that ICON does not read must not
matter), and with the 5120 numbers of the port's own generator for the banked seeds.  One line per (case, array):

  BITWISE   same shape, dtype and bytes in every cell compared
  DIFF      not (largest absolute difference, number of differing cells)

Not compared, and counted in the last line: cells outside i_startidx..i_endidx (ICON skips them, the port has no range); ``mfp`` and
``clnum`` of cells that are not deep (undefined in ICON; must be 0 in the port); cells whose banked ensemble flux is a
subnormal number (XLA on x86 reads it as 0, so the port takes ICON's branch for an empty cell).  For these the script checks
what may differ and what not: see ``subnormal_cells``.

--mutant NAME  control: ONE operation of the port changed (MUTANTS).
Exit status 0 = every compared array bitwise, 4 = at least one DIFF, 1 = wrong structure, constant or filler.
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
from legoesm.atmosphere.physics.convection import icon_stoch_deep as sd

TINY = np.finfo(np.float64).tiny
# banked column of out_x3d (ICON's extra_3d(:, 1:9, 3)) -> the port's output; number of clouds = number * area
X3D = ("birth_mean", None, "births", "deaths", "cloud_mass_flux", "mass_flux_born", "mass_flux_died", "mean_flux_per_cloud", "death_mean")
OUT = dict(pclnum="cloud_number", pclmf="cloud_mass_flux", mfp="mass_flux", clnum="cell_clouds")
# one-site mutants, at least one per translation rule: (function, exact text, replacement, cases that must show it)
_D = "icon_deep_stoch_sde"
MUTANTS = {
    "seed_order": ("icon_minstd_state", "optimization_barrier(x * poly) * _MINSTD_A0", "optimization_barrier(x * (poly * _MINSTD_A0))", "rng_"),       # T1
    "seed_nint": ("icon_minstd_state", "smooth_round(jnp.fmod(x, _MINSTD_M), 0)", "jnp.trunc(jnp.fmod(x, _MINSTD_M))", "rng_"),                    # T1
    "scale_division": ("icon_minstd_uniform", "new * _MINSTD_SCALE", "new / _MINSTD_M", "rng_"),                                                   # T2
    "all_streams": ("icon_minstd_uniform", "head = state[..., :n]", "head = state", "rng_"),                                                       # T3
    "table_start": ("_poisson_one", "c[1] < _LOG_P_START", "c[1] < 0.1 * _LOG_P_START", "poisson_"),                                                # T4, T5
    "log_order": ("_poisson_one", "_log(mean / (c[0] + 1.0))", "(_log(mean) - _log(c[0] + 1.0))", "poisson_"),                                      # T5
    "table_order": ("_poisson_one", "p * mean / (i + 1.0)", "p * (mean / (i + 1.0))", "poisson_"),                                                  # T6
    "table_end": ("_poisson_one", "p_next < _P_END", "p_next < 100.0 * _P_END", "poisson_"),                                                        # T6
    "tie": ("_poisson_one", "u < limit", "u <= limit", "poisson_"),                                                                                 # T7
    "birth_rate_order": (_D, "mfb * area / (mean_mf * tau) * dt", "mfb * area * dt / (mean_mf * tau)", "deep_mixed"),                               # T8
    "death_rate_order": (_D, "n_ens * area / tau * dt", "n_ens * area * dt / tau", "deep_mixed"),                                                   # T8
    "clouds_floor": (_D, "fmax_gf10(n_ens * area, _CLOUDS_MIN)", "fmax_gf10(n_ens * area, 2.0 * _CLOUDS_MIN)", "deep_edges"),                       # T8
    "one_cloud_double": (_D, "rdxy * _ONE_CLOUD", "rdxy * 0.9", "deep_literal"),                                                                    # T9
    "empty_by_number": (_D, "(number < eps) & (flux == 0.0)", "(number < eps)", "deep_edges"),                                                      # T10
    "empty_tie": (_D, "(number < eps) &", "(number <= eps) &", "deep_literal"),                                                                     # T10
    "cap_offset": (_D, "(n + _CAP_OFFSET) * excess", "(n + 49.0) * excess", "deep_cap"),                                                            # T11
    "cap_no_negative": (_D, "last_birth = _K_FLUX + births", "last_birth = _K_FLUX + jnp.maximum(births, 0.0)", "deep_large"),                      # T11, T12
    "first_flux": (_D, "k = jnp.arange(1.0, n_u + 1.0)", "k = jnp.arange(0.0, n_u)", "deep_mixed"),                                                 # T12
    "flux_order": (_D, "log_u * mean_m[..., None] * rdxy[..., None]", "log_u * (mean_m * rdxy)[..., None]", "deep_mixed"),                          # T12
    "number_order": (_D, "number + change", "number + births * rdxy - deaths * rdxy", "deep_mixed"),                                              # T13
    "number_tie": (_D, "number <= eps", "number < eps", "deep_literal"),                                                                            # T14
    "max_zero_sign": (_D, "number = fmax_gf10(0.0, ", "number = jnp.maximum(0.0, ", "deep_nondeep"),                                                # T14
    "diag_tie": (_D, "clouds < _CLOUDS_DIAG_MIN", "clouds <= _CLOUDS_DIAG_MIN", "deep_edges"),                                                      # T15
}


def glibc_hook(name):
    fn = getattr(ctypes.CDLL(ctypes.util.find_library("m")), name)
    fn.restype, fn.argtypes = ctypes.c_double, [ctypes.c_double]
    vf = np.frompyfunc(fn, 1, 1)

    def host(x):
        x = np.asarray(x, np.float64)
        return np.asarray(vf(x), dtype=np.float64).reshape(x.shape)

    def hook(x):
        x = jnp.asarray(x, jnp.float64)
        return jax.pure_callback(host, jax.ShapeDtypeStruct(x.shape, x.dtype), x, vmap_method="expand_dims")
    return hook


def plant(name):
    """Redefine the one port function holding the mutant site with that operation changed."""
    fn, old, new, _ = MUTANTS[name]
    src = inspect.getsource(getattr(sd, fn))
    assert src.count(old) == 1, (fn, old, src.count(old))
    exec(compile(src.replace(old, new), f"<mutant {name}>", "exec"), vars(sd))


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
            cells = (np.ascontiguousarray(o).view(np.uint64) != np.ascontiguousarray(p).view(np.uint64))
            print(f"{tag}: DIFF max_abs {np.nanmax(np.abs(o - p)):.3e} n_diff {int(cells.sum())}/{o.size}")

    def check(self, tag, ok):
        if not ok:
            self.wrong += 1
            print(f"{tag}: WRONG")


def deep(z, params, u):
    config = sd.IconStochDeepConfig(*params)
    return jax.jit(lambda *a: sd.icon_deep_stoch_sde(*a, config))(
        z["in_mfb"], z["in_ktype"], z["in_cell_area"], z["in_pclnum"], z["in_pclmf"], u, float(z["in_ptsphy"]))


def subnormal_cells(z, s, out, x3d):
    """Cells whose banked flux is subnormal: number, counts, born and dying flux and the birth mean are ICON's; the flux is
    ICON's or 0 for a subnormal result; mean flux per cloud and death mean are those of an ensemble without flux (:124-145)."""
    number, area, mfb, dt = (z[f"in_{k}"][s] if k != "ptsphy" else float(z["in_ptsphy"]) for k in ("pclnum", "cell_area", "mfb", "ptsphy"))
    m0, tau = sd.IconStochDeepConfig()
    empty = number < sd._ONE_CLOUD / area
    n_ens, f_ens = np.where(empty, mfb / m0, number), np.where(empty, mfb, 0.0)
    flux = np.where(np.abs(z["out_pclmf"][s]) < TINY, 0.0, z["out_pclmf"][s])
    want = z["out_x3d"][s].copy()
    want[:, 4], want[:, 7], want[:, 8] = flux, f_ens * area / np.maximum(n_ens * area, sd._CLOUDS_MIN), n_ens * area / tau * dt
    return (np.array_equal(out.cloud_number[s], z["out_pclnum"][s]) and np.array_equal(out.cloud_mass_flux[s], flux)
            and np.array_equal(out.mass_flux[s], flux) and np.array_equal(out.cell_clouds[s], z["out_clnum"][s]) and np.array_equal(x3d[s], want))


def run_deep(name, z, params, rep, skipped):
    n = z["in_mfb"].size
    inside = np.zeros(n, bool)
    inside[int(z["in_kidia"]) - 1:int(z["in_kfdia"])] = True
    subnormal = inside & (z["in_pclmf"] != 0) & (np.abs(z["in_pclmf"]) < TINY)
    cells = inside & ~subnormal
    is_deep = z["in_ktype"] == 1
    skipped += [int((~inside).sum()), int((cells & ~is_deep).sum()), int(subnormal.sum())]
    padded = np.full((n, sd.N_STREAMS), np.nan)
    padded[:, :z["in_u"].shape[1]] = z["in_u"]
    own = jax.jit(lambda s: sd.icon_minstd_uniform(sd.icon_minstd_state(s))[1])(z["in_lseed"])
    for lab, u in (("", padded), ("(own u)", own)):
        out = jax.tree.map(np.asarray, deep(z, params, u))
        for key, field in OUT.items():
            where = cells & is_deep if key in ("mfp", "clnum") else cells
            if where.any():
                rep.array(f"{name}{lab}/{key}", z[f"out_{key}"][where], getattr(out, field)[where])
            rep.check(f"{name}{lab}/{key} not deep", key not in ("mfp", "clnum") or not getattr(out, field)[~is_deep].any())
        x3d = np.stack([out.cloud_number * z["in_cell_area"] if f is None else getattr(out, f) for f in X3D], axis=1)
        rep.array(f"{name}{lab}/x3d", z["out_x3d"][cells], x3d[cells])
        if subnormal.any():
            rep.check(f"{name}{lab}/subnormal", subnormal_cells(z, subnormal, out, x3d))
            print(f"{name}{lab}: cells with a subnormal flux {np.flatnonzero(subnormal).tolist()}")


def run_rng(name, z, rep):
    n1, n2 = int(z["in_n1"]), int(z["in_n2"])
    if int(z["in_defaults"]):
        state0 = jax.jit(sd.icon_minstd_state)(1)                      # initialize without iseed: seed 1, all streams (:128-139)
    else:
        state0 = jax.jit(lambda s: sd.icon_minstd_state(s, int(z["in_nmaxstreams"])))(int(z["in_iseed"]))
    mask = z["in_mask"] == 1 if int(z["in_mode"]) == 3 else None
    if int(z["in_mode"]) == 1:
        state, u = state0, []
        for _ in range(n2):
            state, x = jax.jit(lambda s: sd.icon_minstd_uniform(s, n1))(state)
            u.append(x)
        u = np.stack(u, axis=-1)
    else:
        state, u = jax.jit(lambda s: sd.icon_minstd_uniform_2d(s, n1, n2, mask))(state0)
    u = np.asarray(u)
    m = u.shape[0]
    drawn = np.ones(n2, bool) if mask is None else mask
    rep.check(f"{name}/length", m == min(n1, state0.shape[-1]) and u.shape[1] == n2 and np.isnan(u[:, ~drawn]).all())
    s = state0.shape[-1]
    rep.array(f"{name}/state0", z["out_state0"][:s], state0)
    rep.array(f"{name}/state1", z["out_state1"][:s], state)
    rep.array(f"{name}/u", z["out_u"][:m][:, drawn], u[:, drawn])
    filler = [z["out_state0"][s:], z["out_state1"][s:], z["out_u"][m:], z["out_u"][:, ~drawn]]
    rep.check(f"{name}/filler", all((x == -999.0).all() for x in filler))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixdir", type=pathlib.Path)
    ap.add_argument("--only", default="", help="comma-separated prefixes of case names")
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    ap.add_argument("--no-libm", action="store_true", help="XLA's own exp / log (measurement)")
    a = ap.parse_args()
    assert jax.config.read("jax_enable_x64"), "run with JAX_ENABLE_X64=1"
    if not a.no_libm:
        sd._exp, sd._log = glibc_hook("exp"), glibc_hook("log")
    if a.mutant:
        plant(a.mutant)
        a.only = a.only or MUTANTS[a.mutant][3]
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=pathlib.Path(__file__).parent).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} libm={not a.no_libm} "
          f"mutant={a.mutant} node {platform.node()}")
    meta = json.loads((a.fixdir / "meta.json").read_text())
    rep, skipped = Report(), np.zeros(3, int)
    const, cfg = meta["constants"], sd.IconStochDeepConfig()
    mine = dict(deep_mean_mf=cfg.mean_cloud_mass_flux, deep_mean_tau=cfg.mean_cloud_lifetime_s, nmaxstreams0=sd.N_STREAMS,
                a0=sd._MINSTD_A0, a=sd._MINSTD_A, m=sd._MINSTD_M, scale=sd._MINSTD_SCALE)
    for key in sorted(const.keys() | mine.keys()):
        rep.check(f"constant {key}", const.get(key) == mine.get(key))
    names = [c for c in meta["cases"] if c.startswith(tuple(a.only.split(",")))]
    if sorted(meta["cases"]) != sorted(f.stem for f in a.fixdir.glob("*.npz")) or not names:
        raise SystemExit("RESULT WRONG: meta.json and the .npz files do not list the same cases, or none is selected")
    for name in names:
        z = np.load(a.fixdir / f"{name}.npz")
        if name.startswith("deep_"):
            run_deep(name, z, meta["cases"][name]["params"], rep, skipped)
        elif name.startswith("rng_"):
            run_rng(name, z, rep)
        else:
            rep.array(f"{name}/count", z["out_count"].astype(np.float64), jax.jit(sd.icon_poisson)(z["in_mu"], z["in_u"]))
    print(f"RESULT port vs ICON (hard, libm={not a.no_libm}, mutant={a.mutant}, only={a.only!r}): {len(names)} cases, {rep.n} arrays compared, "
          f"{rep.ok} BITWISE, {rep.bad} differ, {rep.wrong} wrong; not compared: {skipped[0]} cells outside the range, mfp and "
          f"clnum of {skipped[1]} cells that are not deep (0 in the port), {skipped[2]} cells with a subnormal flux")
    raise SystemExit(1 if rep.wrong else 4 if rep.bad else 0)


if __name__ == "__main__":
    main()
