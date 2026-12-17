"""ICON sub-grid orography port (icon_sso.icon_sso_drag) vs the banked compiled-oracle
fixtures (run_oracle.py), fp64.

  compare_port.py FIX_DIR                      A: hard form (every width 0), bitwise per array,
                                               glibc atan/sin/cos (host callback)
  compare_port.py FIX_DIR --mutant NAME        C: a deliberately wrong port; exit 4 when not
                                               bitwise (the control must fail)
  compare_port.py FIX_DIR --gaps OUT.json      E: RULE 5 gaps per fixture column, each width
                                               at its default (others 0) and all at default,
                                               default XLA path (no hooks)

Run A/C with XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'
(no FMA contraction, no algebraic rewrites; the oracle is gfortran -O0 -ffp-contract=off).
Exit 4 = not bitwise."""
import argparse
import ctypes
import ctypes.util
import json
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from legoesm.atmosphere.physics.gravity_wave_drag import icon_sso as isso  # noqa: E402
from legoesm.grids.topography import SSOFields  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_oracle import (  # noqa: E402  generator's sets (K2, AA1, BB1, CC1)
    FIXTURES, check_fixture, check_inputs, check_lat_mask)

MISMATCH_EXIT = 4
WIDTHS = {k: getattr(isso.IconSSOConfig(), k) for k in isso.WIDTH_FIELDS}
HARD = dict(isso.ICON_SSO_HARD_LIMIT)
ARRAYS = ("dudt", "dvdt", "taux_sfc", "tauy_sfc")
MUTANTS = {"phillips": ("_PB1", 0.19), "frcrith": ("_FR_CRITH", 1.4)}


def glibc_hooks():
    libm = ctypes.CDLL(ctypes.util.find_library("m"))
    hooks = {}
    for name in ("atan", "sin", "cos"):
        f = getattr(libm, name)
        f.restype, f.argtypes = ctypes.c_double, [ctypes.c_double]
        vf = np.frompyfunc(f, 1, 1)

        def host(a, vf=vf):
            a = np.asarray(a, dtype=np.float64)
            return np.asarray(vf(a), dtype=np.float64).reshape(a.shape)

        def hook(x, host=host):
            return jax.pure_callback(host, jax.ShapeDtypeStruct(x.shape, x.dtype), x,
                                     vmap_method="expand_dims")
        hooks[name] = hook
    return hooks


def install_glibc():
    h = glibc_hooks()
    isso._atan, isso._sin, isso._cos = h["atan"], h["sin"], h["cos"]


def cases(fix_dir):
    fix_dir = Path(fix_dir)
    meta = json.loads((fix_dir / "meta.json").read_text())
    names = sorted(k for k in meta if k != "constants")
    if names != sorted(f[0] for f in FIXTURES):
        raise ValueError(f"meta.json fixtures {names} != generator {[f[0] for f in FIXTURES]}")
    for name in names:
        f = fix_dir / f"{name}.npz"
        if not f.exists():
            raise FileNotFoundError(f"fixture {f} listed in meta.json is missing")
        z = dict(np.load(f))
        check_fixture(name, z, meta[name]["columns"])
        lat = np.load(fix_dir / "lat_mask.npz")
        check_lat_mask(lat)
        check_inputs(name, z, meta, lat)
        yield name, z, meta[name], meta["constants"]


def run(z, m, c, widths):
    """Port outputs keyed like the oracle's, jitted, on fixture ``z``."""
    cfg = isso.IconSSOConfig(**m["params"], **widths)
    a = {k: jnp.asarray(z[f"in_{k}"]) for k in (
        "p_full", "p_half", "geo_full", "T", "u", "v", "geo_sfc", "std", "gamma", "theta",
        "sigma", "lat_mask", "sfcfric_fac")}

    @jax.jit
    def f(a):
        return isso.icon_sso_drag(
            a["p_full"], a["p_half"], a["geo_full"], a["T"], a["u"], a["v"],
            SSOFields(a["std"], a["gamma"], a["theta"], a["sigma"]), geo_sfc=a["geo_sfc"],
            lat_mask=a["lat_mask"], sfcfric_fac=a["sfcfric_fac"], dt=m["dt"], cfg=cfg,
            g=c["g"], R_d=c["R_d"], c_pd=c["c_pd"])
    out = f(a)
    return {k: np.asarray(getattr(out, k)) for k in ARRAYS + ("k_envelope",)}


def same(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


def compare(fix_dir, mutant=None):
    n = bad = 0
    lm = np.load(Path(fix_dir) / "lat_mask.npz")
    check_lat_mask(lm)
    got = isso.icon_sso_lat_mask(lm["in_lat"])
    n += 1
    if not same(np.ascontiguousarray(got), np.ascontiguousarray(lm["out_mask"])):
        bad += 1
        print(f"  lat_mask: NOT bitwise ({got} vs {lm['out_mask']})")
    no = bo = 0                       # oracle-side checks (not port outputs)
    for name, z, m, c in cases(fix_dir):
        no += 1
        if not same(np.maximum(z["in_gamma"], isso._GTSEC), z["out_gamma_after"]):
            bo += 1
            print(f"  {name} gamma floor: not ICON's in-place MAX(gamma, Gtsec)")
        no += 1
        if z["out_pvdis"].shape != z["in_T"].shape[:1] or not np.all(z["out_pvdis"] == 0.0):
            bo += 1
            print(f"  {name} pvdis: not identically 0")
        got = run(z, m, c, HARD)
        for k, v in got.items():
            n += 1
            ref = z[f"out_{k}"]
            v = np.ascontiguousarray(v)          # no cast: dtype is part of the match (vote N3)
            if not same(v, np.ascontiguousarray(ref)):
                bad += 1
                d = np.abs(v.astype(np.float64) - ref)
                cols = np.unique(np.nonzero(d)[0]).tolist()
                print(f"  {name} {k}: NOT bitwise (max abs {d.max():.3e}, rel "
                      f"{d.max() / max(np.abs(ref).max(), 1e-300):.3e}, columns "
                      f"{[m['columns'][i] for i in cols]})")
    tag = "" if mutant is None else " mutant " + mutant
    print(f"RESULT port{tag}: {n - bad}/{n} port outputs bitwise; "
          f"oracle-side checks {no - bo}/{no}")
    return 0 if bad == 0 and bo == 0 else MISMATCH_EXIT


def column_gaps(fix_dir, widths):
    """Per fixture, per column: max over the four arrays and levels of |smooth - hard| /
    max|hard| (that array, that column; 1e-300 floor)."""
    out = {}
    for name, z, m, c in cases(fix_dir):
        h, s = run(z, m, c, HARD), run(z, m, c, widths)
        col = np.zeros(z["in_T"].shape[0])
        for k in ARRAYS:
            hk, sk = h[k].reshape(col.size, -1), s[k].reshape(col.size, -1)
            col = np.maximum(col, np.abs(sk - hk).max(1) / np.maximum(np.abs(hk).max(1), 1e-300))
        out[name] = col.tolist()
    return out


def gaps(fix_dir):
    g = {k: column_gaps(fix_dir, dict(HARD, **{k: v})) for k, v in WIDTHS.items()}
    g["all_default"] = column_gaps(fix_dir, WIDTHS)
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fix_dir")
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    ap.add_argument("--gaps")
    a = ap.parse_args()
    if a.gaps:
        g = gaps(a.fix_dir)
        if not all(np.isfinite(c).all() for v in g.values() for c in v.values()):
            print("RESULT gap: NON-FINITE gaps, nothing written")       # vote O1
            return MISMATCH_EXIT
        Path(a.gaps).write_text(json.dumps(g, indent=1))
        for k, v in g.items():
            print(f"RESULT gap {k}: max {max(max(c) for c in v.values()):.3e} over "
                  f"{sum(len(c) for c in v.values())} columns")
        return 0
    install_glibc()
    if a.mutant:
        attr, val = MUTANTS[a.mutant]
        setattr(isso, attr, val)
    return compare(a.fix_dir, a.mutant)


if __name__ == "__main__":
    sys.exit(main())
