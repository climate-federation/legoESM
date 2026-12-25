"""JAX port (atmosphere/physics/icon_sppt.py) vs the banked compiled-ICON fixtures, hard form.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' python compare_port.py BANK/fixtures [--mutant NAME]

Every case is run under ``jax.jit`` and compared by its bytes, signs of zero included, in shape and type.  The perturbed
tendencies are compared in the columns ICON treats (``set_active``; it writes nothing in the others), the tracers, the taper
and all results of ``icon_sppt_step`` everywhere.
The ``*_subnormal`` cases are compared with ICON's results in XLA's processor mode (``flushed_*``, RULES.md vote B1).  The
chain is run twice: function by function from the port's own results, and with ``icon_sppt_step``.

--mutant NAME  control: one operation of the port changed (MUTANTS).
Exit 0 = everything bitwise, 4 = at least one DIFF, 1 = crash, shape, type or non-finite error."""
import argparse
import inspect
import os
import pathlib
import platform
import subprocess

import jax
import numpy as np
from legoesm.atmosphere.physics import icon_sppt as sp

MISMATCH_EXIT = 4
# one-site mutants: (function, exact text, replacement)
MUTANTS = {
    "taper_mean": ("icon_sppt_taper", "constants.p0ref_icon * 0.5 * (sigma[:-1] + sigma[1:])", "0.5 * (p_top + p_bottom)"),
    "taper_last_one": ("icon_sppt_taper", "taper[:k_zero + 1] = 0.0", "taper[:k_zero] = 0.0"),
    "fast_reciprocal": ("icon_sppt_fast_tendency", "(new - old) / dt", "(new - old) * (1.0 / dt)"),
    "slow_factored": ("icon_sppt_perturb", "(1.0 + r) * slow[k] + fast[k] * r", "slow[k] + r * (slow[k] + fast[k])"),
    "conv_no_density": ("icon_sppt_perturb", "conv[k] / rho + fast[k]", "conv[k] + fast[k]"),
    "detrain_ignored": ("icon_sppt_perturb", "if config.detrain_conv_prec", "if True"),
    "clip_maximum": ("icon_sppt_apply", "(jnp.abs(q) + q) * 0.5", "jnp.where(q < 0.0, 0.0, q)"),
    "start_level": ("icon_sppt_apply", ">= start_level - 1", ">= start_level"),
    "step_active_ignored": ("icon_sppt_step", "jnp.where(active[..., None], r, 0.0)", "r"),
    "active_ignored": ("icon_sppt_apply", "treated & active[..., None]", "treated"),
}
WATER = ("qv", "qc", "qi", "qr", "qs", "qg")
FAST = ("t", "u", "v") + WATER


def plant(name):
    """Redefine the one port function holding the mutant site with that operation changed."""
    fn, old, new = MUTANTS[name]
    src = inspect.getsource(getattr(sp, fn))
    assert src.count(old) == 1, (fn, old, src.count(old))
    exec(compile(src.replace(old, new), f"<mutant {name}>", "exec"), vars(sp))


def fields(a, names):
    return {k: a[..., i] for i, k in enumerate(names)}


def run_case(name, z):
    """The port's results under the bank's names, each field of the last axis by itself."""
    if name == "taper_rn":
        return {"rn_3d": jax.jit(lambda rn, tap: rn[..., None] * tap)(z["in_rn"], z["in_taper"])}
    if name.startswith("taper"):
        return {"taper": sp.icon_sppt_taper(z["in_height"])}
    if name.startswith("calc_tend"):
        return {"ddt": jax.jit(sp.icon_sppt_fast_tendency)(z["in_var_new"], z["in_var_now"], z["set_dt"])}
    graupel = bool(z["set_graupel"])
    water = WATER if graupel else WATER[:5]
    config = sp.IconSpptConfig(detrain_conv_prec=bool(z["set_detrain"])) if "set_detrain" in z else None
    slow = {k: z[f"in_{n}"] for k, n in (("t", "ddt_temp"), ("u", "ddt_u_tot"), ("v", "ddt_v_tot")) if f"in_{n}" in z}
    names = water + ("other_1", "other_2")
    out = {}

    def perturb(r, fast):
        s, w = jax.jit(sp.icon_sppt_perturb, static_argnums=5)(r, z["in_rho_atm"], slow, fast, fields(z["in_conv"], WATER), config)
        out.update({"ddt_temp": s["t"], "ddt_u_tot": s["u"], "ddt_v_tot": s["v"]}, **{f"incr.{k}": v for k, v in w.items()})
        return w

    def apply(w):
        run = jax.jit(lambda q, w, dt: sp.icon_sppt_apply(q, w, dt, start_level=int(z["set_kstart_moist"]), active=z["set_active"]))
        new, added = run(fields(z["in_tracer"], names), w, z["set_dt"])
        out.update({f"tracer.{k}": v for k, v in new.items()}, **{f"added.{k}": v for k, v in added.items()})

    if name.startswith("pert"):
        perturb(z["in_rn_3d"], fields(z["in_fast"], FAST[:3] + water))
    elif name.startswith("apply"):
        apply(fields(z["in_incr"], water))
    else:
        taper = sp.icon_sppt_taper(z["in_height"])
        r = z["in_rn"][:, None] * taper
        now, new = fields(z["in_tracer_now"], names), fields(z["in_tracer"], names)
        tendency = jax.jit(sp.icon_sppt_fast_tendency)
        wind = {"u": z["in_ddt_u_turb"], "v": z["in_ddt_v_turb"]}
        fast = {"t": tendency(z["in_temp"], z["in_temp_now"], z["set_dt"]), **wind,
                **{k: tendency(new[k], now[k], z["set_dt"]) for k in water}}
        out.update({"taper": taper, "rn_3d": r}, **{f"fast.{k}": v for k, v in fast.items()})
        apply(perturb(r, fast))
        step = jax.jit(lambda *a: sp.icon_sppt_step(*a, start_level=int(z["set_kstart_moist"]), active=z["set_active"], config=config))
        s, q, added = step(z["in_rn"], taper, z["in_rho_atm"], z["set_dt"], z["in_temp_now"], z["in_temp"], now, new, slow, wind,
                           fields(z["in_conv"], WATER))
        out.update({"step:ddt_temp": s["t"], "step:ddt_u_tot": s["u"], "step:ddt_v_tot": s["v"]},
                   **{f"step:tracer.{k}": v for k, v in q.items()}, **{f"step:added.{k}": v for k, v in added.items()})
    return out


def expected(name, z, key):
    """ICON's array for one result of the port."""
    key = key.removeprefix("step:")
    prefix = "flushed_" if name.endswith("_subnormal") else "out_"
    base, _, field = key.partition(".")
    if not field:
        return z[prefix + base]
    ntr = z["in_tracer"].shape[-1] if "in_tracer" in z else 0
    order = {"fast": FAST, "incr": WATER, "tracer": WATER[:ntr - 2] + ("other_1", "other_2")}[base]
    return z[prefix + base][..., order.index(field)]


def compare(name, z):
    n_bad, n_schema, seen, total = 0, 0, set(), 0
    for key, port in run_case(name, z).items():
        port = np.asarray(port)
        if key.removeprefix("step:").startswith("added"):
            continue                                           # not an ICON result; tested in tests/atmosphere/test_icon_sppt_oracle.py
        icon = expected(name, z, key)
        seen.add(key)
        if icon.shape != port.shape or icon.dtype != port.dtype:
            n_schema += 1
            print(f"{name}/{key}: SHAPE/DTYPE {icon.shape} {icon.dtype} vs {port.shape} {port.dtype}")
            continue
        if "set_active" in z and not key.startswith(("step:", "tracer", "taper")):
            icon, port = icon[z["set_active"]], port[z["set_active"]]
        total += icon.size
        if not (np.isfinite(icon).all() and np.isfinite(port).all()):
            n_schema += 1
            print(f"{name}/{key}: NON-FINITE")
            continue
        same = icon.view(np.int64) == port.view(np.int64)
        n_bad += not same.all()
        print(f"{name}/{key}: " + (f"BITWISE {icon.size}" if same.all() else f"DIFF {int((~same).sum())}/{icon.size} max_abs "
                                   f"{np.abs(icon - port).max():.3e} max|icon| {np.abs(icon).max():.3e}"))
    # every array of the bank must have been compared
    missing = {k.removeprefix("out_") for k in z if k.startswith("out_")} - {k.partition(".")[0] for k in seen}
    if missing:
        n_schema += 1
        print(f"{name}: NOT COMPARED {sorted(missing)}")
    return len(seen), total, n_bad, n_schema


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixdir", type=pathlib.Path)
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    a = ap.parse_args()
    assert jax.config.jax_enable_x64, "run with JAX_ENABLE_X64=1"
    if a.mutant:
        plant(a.mutant)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=pathlib.Path(__file__).parent)
    print(f"provenance: git {sha.stdout.strip()} jax {jax.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} "
          f"libm={platform.libc_ver()} mutant={a.mutant} node {platform.node()}")
    totals, paths = np.zeros(4, int), sorted(a.fixdir.glob("*.npz"))
    for path in paths:
        with np.load(path) as f:
            totals += compare(path.stem, {k: f[k] for k in f.files})
    arrays, values, bad, schema = totals.tolist()
    if schema or not paths:
        print(f"RESULT SCHEMA ERROR: {schema} errors in {len(paths)} cases")
        raise SystemExit(1)
    print(f"RESULT port-vs-oracle (hard, mutant={a.mutant}): {len(paths)} cases, {arrays} arrays, {values} values, "
          f"{arrays - bad} arrays BITWISE, {bad} differ")
    if bad:
        raise SystemExit(MISMATCH_EXIT)


if __name__ == "__main__":
    main()
