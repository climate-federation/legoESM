"""RULE 5 gaps of the AES ice-radius port (microphysics/icon_aes_ice_reff.py): how far the
differentiable default is from ICON's hard form on the banked fixtures (vote P7).

Per width field (that field at its default, the others 0; ``all_default``: all of them), per
temp / rho / q case, per output and per fixture point:

    gap = |smooth - hard| / max(|hard|, floor)

with the floor 1e-8 m (ICON's no-ice radius) for ``ice_reff_moss`` and none for ``ice_x``,
where a cell with hard = 0 must have smooth = 0 (the script stops otherwise).  ``hard`` is the
port with all widths 0 and its own jnp.power / jnp.exp: within 3 ulp of the compiled oracle
(bitwise with glibc's, compare_port.py), except in the 142 subnormal values that script
exempts.  There the gap is the distance to the hard port, not to ICON (the hard port's own
distance to ICON is the KNOWN DIFFERENCE of RULES.md).  Only
non-zero gaps are written: {field: {case: {output: {point: gap}}}}.

    XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' JAX_ENABLE_X64=1 \\
        python smooth_gaps.py FIXTURE_DIR --write GAPS_JSON
"""
import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.atmosphere.physics.microphysics import icon_aes_ice_reff as air  # noqa: E402

HARD = air.IconAesSnowIceReffConfig(**air.ICON_AES_SNOW_ICE_REFF_HARD_LIMIT)
DEFAULT = air.IconAesSnowIceReffConfig()
CONFIGS = dict({f: HARD._replace(**{f: getattr(DEFAULT, f)}) for f in HARD._fields}, all_default=DEFAULT)
CONSTS = air.icon_aes_ice_reff_constants()
FLOOR = {"ice_reff_moss": CONSTS["reff_eps"], "ice_x": 0.0}


def load_cases(fdir):
    meta = json.loads((Path(fdir) / "meta.json").read_text())["cases"]
    return {name: {k: np.load(Path(fdir) / f"{name}.npz")[f"in_{k}"] for k in ("temp", "rho", "q")}
            for name, m in meta.items() if m["kind"] == "trq"}


def run(z, config):
    temp, rho, q = (jnp.asarray(z[k]) for k in ("temp", "rho", "q"))
    out = dict(ice_reff_moss=jax.jit(partial(air.icon_aes_ice_reff_moss, config=config))(CONSTS, rho, q),
               ice_x=jax.jit(partial(air.icon_aes_ice_x, config=config))(CONSTS, temp, rho, q))
    return {k: np.asarray(v) for k, v in out.items()}


def gap(soft, hard, floor):
    if not (np.isfinite(soft).all() and np.isfinite(hard).all()):
        raise FloatingPointError("non-finite output")
    scale, diff = np.maximum(np.abs(hard), floor), np.abs(soft - hard)
    if diff[scale == 0.0].any():
        raise AssertionError("smooth form not 0 where ICON's is 0")
    return diff / np.where(scale == 0.0, 1.0, scale)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture_dir")
    ap.add_argument("--write", required=True)
    a = ap.parse_args()
    table, cases = {}, load_cases(a.fixture_dir)
    hard = {name: run(z, HARD) for name, z in cases.items()}
    for field, config in CONFIGS.items():
        table[field] = {}
        for name, z in cases.items():
            soft = run(z, config)
            table[field][name] = {}
            for k, h in hard[name].items():
                g = gap(soft[k], h, FLOOR[k])
                idx = np.flatnonzero(g)
                table[field][name][k] = {str(i): float(g[i]) for i in idx}
                if idx.size:
                    i, d = int(np.argmax(g)), np.abs(soft[k] - h)
                    j = int(np.argmax(d))
                    print(f"RESULT {field} {name} {k}: {idx.size} of {g.size} points, largest gap {g[i]:.4e} at "
                          f"T {z['temp'][i]:.6f} K rho {z['rho'][i]:.4g} q {z['q'][i]:.4g} (hard {h[i]:.4e}, "
                          f"default {soft[k][i]:.4e}); largest absolute {d[j]:.4e} at "
                          f"rho*q {z['rho'][j] * z['q'][j]:.4g} (hard {h[j]:.4e})")
    Path(a.write).write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")
    print(f"RESULT gap table: {sum(len(p) for f in table.values() for c in f.values() for p in c.values())} non-zero gaps")


if __name__ == "__main__":
    main()
