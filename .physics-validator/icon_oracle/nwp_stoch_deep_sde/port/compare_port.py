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
subnormal number (XLA on x86 reads it as 0, so the port takes ICON's branch for an empty cell).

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
# one-site mutants: (function, exact text, replacement, cases that must show it)
MUTANTS = {
    "seed_order": ("icon_minstd_state", "optimization_barrier(x * poly) * _MINSTD_A0", "optimization_barrier(x * (poly * _MINSTD_A0))", "rng_"),
    "scale_division": ("icon_minstd_uniform", "new * _MINSTD_SCALE", "new / _MINSTD_M", "rng_"),
    "table_order": ("_poisson_one", "p * mean / (i + 1.0)", "p * (mean / (i + 1.0))", "poisson_"),
    "tie": ("_poisson_one", "u < limit", "u <= limit", "poisson_"),
    "one_cloud_double": ("icon_deep_stoch_sde", "rdxy * _ONE_CLOUD", "rdxy * 0.9", "deep_literal"),
    "flux_order": ("icon_deep_stoch_sde", "log_u * mean_m[..., None] * rdxy[..., None]", "log_u * (mean_m * rdxy)[..., None]", "deep_mixed"),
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
            size = [float(np.abs(a[subnormal] - b[subnormal]).max()) for a, b in
                    ((z["out_pclnum"], out.cloud_number), (z["out_pclmf"], out.cloud_mass_flux), *zip(z["out_x3d"].T, x3d.T))]
            print(f"{name}{lab}: {int(subnormal.sum())} cells with a subnormal flux, largest difference of number, flux and the nine diagnostics {size}")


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
    ap.add_argument("--only", default="")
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
    names = [c for c in meta["cases"] if c.startswith(a.only)]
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
