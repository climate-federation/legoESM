"""JAX port (atmosphere/physics/icon_sppt.py) vs the banked compiled-ICON fixtures, hard form.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' python compare_port.py BANK/fixtures [--mutant NAME]

Every case is run under ``jax.jit`` (the taper, set-up work, on the host) and compared by its bytes, signs of zero included,
in shape and type.  Every field of every banked result must have been compared.  The pattern, the fast tendencies and the
perturbations of water are compared in the columns ICON treats (``set_active``; it writes nothing in the others), all else in
all columns.  The ``*_subnormal`` cases are compared with ICON's results in XLA's processor mode (``flushed_*``,
RULES.md vote B1).  The chain is run twice: function by function from the port's own results, and with ``icon_sppt_step`` (``step:``).
``added``, what the clip adds, is not an ICON result: it is compared with the negative part of the banked tracer after the
banked increment, computed here with numpy.

--mutant NAME  control: one operation of the port changed (MUTANTS).
Exit 0 = everything bitwise, 4 = at least one DIFF, 1 = crash, incomplete bank, shape, type or non-finite error."""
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
N_CASES = 21
# one-site mutants: (function, exact text, replacement)
MUTANTS = {
    "taper_mean": ("icon_sppt_taper", "constants.p0ref_icon * 0.5 * (sigma[:-1] + sigma[1:])", "0.5 * (p_top + p_bottom)"),
    "taper_last_zero": ("icon_sppt_taper", "taper[:k_zero + 1] = 0.0", "taper[:k_zero] = 0.0"),
    "pattern_ramp": ("icon_sppt_tapered_pattern", "* taper", "* (taper * taper)"),
    "fast_reciprocal": ("icon_sppt_fast_tendency", "(new - old) / dt", "(new - old) * (1.0 / dt)"),
    "slow_factored": ("icon_sppt_perturb", "(1.0 + r) * slow[k] + fast[k] * r", "slow[k] + r * (slow[k] + fast[k])"),
    "conv_no_density": ("icon_sppt_perturb", "conv[k] / rho + fast[k]", "conv[k] + fast[k]"),
    "detrain_ignored": ("icon_sppt_perturb", "if config.detrain_conv_prec", "if True"),
    "perturb_active_ignored": ("icon_sppt_perturb", "if active is None", "if True"),
    "clip_maximum": ("icon_sppt_apply", "(jnp.abs(q) + q) * 0.5", "jnp.where(q < 0.0, 0.0, q)"),
    "start_level": ("icon_sppt_apply", ">= start_level - 1", ">= start_level"),
    "apply_active_ignored": ("icon_sppt_apply", "treated & active[..., None]", "treated"),
    "added_sign": ("icon_sppt_apply", "new[k] - unclipped[k]", "unclipped[k] - new[k]"),
}
WATER = ("qv", "qc", "qi", "qr", "qs", "qg")
FAST = ("t", "u", "v", *WATER)
SLOW = {"t": "ddt_temp", "u": "ddt_u_tot", "v": "ddt_v_tot"}
OTHER = ("other_1", "other_2")                  # the bank's two tracers that are not water


def plant(name):
    """Redefine the one port function holding the mutant site with that operation changed."""
    fn, old, new = MUTANTS[name]
    src = inspect.getsource(getattr(sp, fn))
    assert src.count(old) == 1, (fn, old, src.count(old))
    exec(compile(src.replace(old, new), f"<mutant {name}>", "exec"), vars(sp))


def fields(a, names):
    assert a.shape[-1] == len(names), (a.shape, names)
    return {k: a[..., i] for i, k in enumerate(names)}


def water_of(z):
    return WATER if "set_graupel" in z and z["set_graupel"] else WATER[:5]


def run_case(name, z, smooth=sp.ICON_SPPT_HARD_LIMIT):
    """The port's results as {bank name or bank name.field: array}; ``smooth``: the width of the clip, ICON's 0 unless given."""
    if name == "taper_rn":
        return {"rn_3d": jax.jit(sp.icon_sppt_tapered_pattern)(z["in_rn"], z["in_taper"])}
    if name.startswith("taper"):
        return {"taper": sp.icon_sppt_taper(z["in_height"])}
    if name.startswith("calc_tend"):
        return {"ddt": jax.jit(sp.icon_sppt_fast_tendency)(z["in_var_new"], z["in_var_now"], z["set_dt"])}
    water, active, out = water_of(z), z["set_active"], {}
    names, config = water + OTHER, sp.IconSpptConfig(detrain_conv_prec=bool(z.get("set_detrain", False)), **smooth)

    def put(prefix, slow=None, incr=None, tracer=None, added=None):
        out.update({prefix + SLOW[k]: v for k, v in (slow or {}).items()})
        for what, d in (("incr", incr), ("tracer", tracer), ("added", added)):
            out.update({f"{prefix}{what}.{k}": v for k, v in (d or {}).items()})

    def perturb(r, fast):
        s, w = jax.jit(lambda *a: sp.icon_sppt_perturb(*a, active=active, config=config))(
            r, z["in_rho_atm"], {k: z["in_" + v] for k, v in SLOW.items()}, fast, fields(z["in_conv"], WATER[:5]))
        put("", slow=s, incr=w)
        return w

    def apply(w):
        q, added = jax.jit(lambda *a: sp.icon_sppt_apply(*a, start_level=int(z["set_kstart_moist"]), active=active, config=config))(
            fields(z["in_tracer"], names), w, z["set_dt"])
        put("", tracer=q, added=added)

    if name.startswith("pert"):
        perturb(z["in_rn_3d"], fields(z["in_fast"][..., :3 + len(water)], FAST[:3] + water))     # the bank keeps a column for graupel
    elif name.startswith(("apply", "probe")):       # probe: port/smooth_gaps.py
        apply(fields(z["in_incr"][..., :len(water)], water))
    else:
        taper = sp.icon_sppt_taper(z["in_height"])
        r = jax.jit(sp.icon_sppt_tapered_pattern)(z["in_rn"], taper)
        now, new = fields(z["in_tracer_now"], names), fields(z["in_tracer"], names)
        tendency, wind = jax.jit(sp.icon_sppt_fast_tendency), {"u": z["in_ddt_u_turb"], "v": z["in_ddt_v_turb"]}
        fast = {"t": tendency(z["in_temp"], z["in_temp_now"], z["set_dt"]), **wind, **{k: tendency(new[k], now[k], z["set_dt"]) for k in water}}
        out.update({"taper": taper, "rn_3d": r}, **{f"fast.{k}": v for k, v in fast.items()})
        apply(perturb(r, fast))
        s, q, added = jax.jit(lambda *a: sp.icon_sppt_step(*a, start_level=int(z["set_kstart_moist"]), active=active, config=config))(
            z["in_rn"], taper, z["in_rho_atm"], z["set_dt"], z["in_temp_now"], z["in_temp"], now, new,
            {k: z["in_" + v] for k, v in SLOW.items()}, wind, fields(z["in_conv"], WATER[:5]))
        put("step:", slow=s, tracer=q, added=added)
    return out


def flush(x):
    """Numbers below the smallest normal one as zeros of their sign, as XLA treats them."""
    return np.where(np.abs(x) < np.finfo(float).tiny, np.copysign(0.0, x), x)


def expected(name, z):
    """{bank name or bank name.field: ICON's array}, every field ICON wrote, and the reference for ``added``."""
    prefix, water, want = "flushed_" if name.endswith("_subnormal") else "out_", water_of(z), {}
    order = {"fast": FAST[:3] + water, "incr": water, "tracer": water + OTHER}
    for key in (k.removeprefix("out_") for k in z if k.startswith("out_")):
        icon = z[prefix + key]
        if key in ("fast", "incr") and len(water) == 5:         # no graupel: ICON wrote nothing there
            assert np.isnan(icon[..., -1]).all()
            icon = icon[..., :-1]
        want |= {f"{key}.{k}": v for k, v in fields(icon, order[key]).items()} if key in order else {key: icon}
    if "out_tracer" in z:
        incr = z["in_incr"] if "in_incr" in z else z["out_incr"]
        treated = z["set_active"][:, None] & (np.arange(incr.shape[1]) >= int(z["set_kstart_moist"]) - 1)
        for i, k in enumerate(order["tracer"]):
            q = flush(z["in_tracer"][..., i])
            if k in water:
                q = np.where(treated, flush(flush(flush(incr[..., i]) * z["set_dt"]) + q), q)
            want[f"added.{k}"] = np.where(q < 0.0, -q, 0.0)
    if name.startswith("chain"):
        want |= {"step:" + k: v for k, v in want.items() if k.startswith(("ddt_", "tracer.", "added."))}
    return want


def compare(name, z):
    """(arrays, values, arrays that differ, other errors)"""
    got, want = run_case(name, z), expected(name, z)
    n_bad, n_schema, total = 0, 0, 0
    if set(got) != set(want):
        n_schema += 1
        print(f"{name}: NOT COMPARED {sorted(set(got) ^ set(want))}")
    for key in sorted(set(got) & set(want)):
        icon, port = want[key], np.asarray(got[key])
        if icon.shape != port.shape or icon.dtype != port.dtype or not icon.size:
            n_schema += 1
            print(f"{name}/{key}: SHAPE/DTYPE {icon.shape} {icon.dtype} vs {port.shape} {port.dtype}")
            continue
        if key.startswith(("rn_3d", "ddt", "fast", "incr")) and key not in SLOW.values():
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
    return len(want), total, n_bad, n_schema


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
    if schema or len(paths) != N_CASES:
        print(f"RESULT SCHEMA ERROR: {schema} errors in {len(paths)} cases, {N_CASES} expected")
        raise SystemExit(1)
    print(f"RESULT port-vs-oracle (hard, mutant={a.mutant}): {len(paths)} cases, {arrays} arrays, {values} values, "
          f"{arrays - bad} arrays BITWISE, {bad} differ")
    if bad:
        raise SystemExit(MISMATCH_EXIT)


if __name__ == "__main__":
    main()
