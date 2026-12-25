"""RULE 5 gaps of the stochastic shallow convection port: smooth default against ICON's hard form, per banked cell.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' python smooth_gaps.py FIXTURE_DIR [JSON]

|smooth - hard limit| of ``OUTPUTS`` in every banked shallow case (but the ``*_flushed`` twins), with each width field alone at its default (the others 0) and
with all at their defaults (``all``).  The hard limit is the compiled ICON bit for bit under glibc's exp, log, pow, tgamma and
fixed XLA flags (compare_port.py); here both forms use XLA's own functions.  All 5120 uniform numbers come from the port's generator
with the banked seeds: ICON's stream.  Entries above ``FLOOR`` are stored with ten digits: ``{arm: {case: {output: {cell: gap}}}}``;
``_a`` active, ``_p`` passive clouds.
"""
import json
import pathlib
import sys

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics.convection import icon_stoch_deep as sd
from legoesm.atmosphere.physics.convection import icon_stoch_shallow as ss

FLOOR = 1.0e-12
HARD = ss.ICON_NWP_STOCH_SHALLOW_SDE_HARD_LIMIT
DEFAULT = {k: getattr(ss.IconStochShallowConfig(), k) for k in HARD}
ARMS = {**{k: {**HARD, k: v} for k, v in DEFAULT.items()}, "all": DEFAULT}
OUTPUTS = ("clouds_a", "clouds_p", "flux_a", "flux_p", "cell_clouds", "births_a", "births_p", "deaths_a", "deaths_p", "born_scale_a",
           "died_scale_a", "died_scale_p", "death_mean_a", "death_mean_p")
INPUTS = ("mfb", "ktype", "cell_area", "shfl", "lhfl", "temp_s", "phi", "dh", "pclnum", "pclmf", "ptsphy")


def load(directory):
    """``{case: (inputs INPUTS of the port, constants, (spinup, grayzone), uniform numbers)}``; state arrays [2, cell]."""
    meta = json.loads((pathlib.Path(directory) / "meta.json").read_text())
    names = [k for k in meta["cases"] if k.startswith("shallow_") and not k.endswith("_flushed")]
    z = {k: {a[3:]: v for a, v in np.load(pathlib.Path(directory) / f"{k}.npz").items() if a.startswith("in_")} for k in names}
    u = jax.jit(lambda s: sd.icon_minstd_uniform(sd.icon_minstd_state(s))[1])(np.concatenate([z[k]["lseed"] for k in names]))
    out, start = {}, 0
    for k in names:
        x, n = z[k], z[k]["mfb"].size
        base = x["mbas_con"]
        x["phi"] = np.where(base > 0, x["pgeoh"][np.arange(n), base - 1], 0.0)
        x |= {s: np.stack([x[s + "_a"], x[s + "_p"]]) for s in ("pclnum", "pclmf")} | {"ptsphy": np.full(n, float(x["ptsphy"]))}
        k_wei, _, *rest = meta["cases"][k]["params"]
        out[k] = ({a: x[a] for a in INPUTS}, (k_wei, *rest), (bool(x["lspinup"]), bool(x["lgrayzone"])), np.asarray(u[start:start + n]))
        start += n
    return out


def groups(cases):
    """The cases with the same constants and switches behind one another, for one call (one compilation) each: ``(names, their
    first cells, constants, switches, inputs, uniform numbers)``."""
    for key in dict.fromkeys(c[1:3] for c in cases.values()):
        names = [k for k, c in cases.items() if c[1:3] == key]
        first = np.cumsum([0] + [cases[k][3].shape[0] for k in names])
        yield (names, first, *key, {a: np.concatenate([cases[k][0][a] for k in names], axis=-1) for a in INPUTS},
               np.concatenate([cases[k][3] for k in names]))


def step(x, u, params, switches, widths):
    """The port for the inputs ``x`` (INPUTS)."""
    return ss.icon_shallow_stoch_sde(*(x[a] for a in INPUTS[:-1]), u, x["ptsphy"], ss.IconStochShallowConfig(*params, **widths),
                                     spinup=switches[0], grayzone=switches[1])


def outputs(cases, widths):
    """``{case: {output: cells}}``: clouds per cell, fluxes in units of a mean passive cloud (``params[6]``, or ``params[6]`` / area)."""
    out = {}
    for names, first, params, switches, x, u in groups(cases):
        o = jax.jit(lambda x, u, p=params, s=switches: step(x, u, p, s, widths))(x, u)
        area, one = x["cell_area"], params[6]
        both = [*(o.cloud_number * area), *(o.cloud_mass_flux * area / one), o.cell_clouds, *o.births, *o.deaths, o.born_scale[0] / one,
                *(o.died_scale / one), *o.death_mean]
        both = np.asarray(jnp.stack(both))
        out |= {k: dict(zip(OUTPUTS, both[:, first[i]:first[i + 1]], strict=True)) for i, k in enumerate(names)}
    return {k: out[k] for k in cases}


def gaps(directory):
    cases, table = load(directory), {}
    hard = outputs(cases, HARD)
    for arm, widths in ARMS.items():
        soft, table[arm] = outputs(cases, widths), {}
        for name in cases:
            gap = {k: np.abs(soft[name][k] - hard[name][k]) for k in OUTPUTS}
            assert all(np.isfinite(g).all() for g in gap.values()), (arm, name)
            table[arm][name] = {k: {str(i): float(f"{g[i]:.9e}") for i in np.flatnonzero(g > FLOOR)} for k, g in gap.items() if (g > FLOOR).any()}
    return table


def main():
    assert jax.config.jax_enable_x64, "run with JAX_ENABLE_X64=1"
    table = gaps(sys.argv[1])
    for arm, cases in table.items():
        for name, outs in cases.items():
            for k, g in outs.items():
                i = max(g, key=g.get)
                print(f"{arm} {name} {k}: {len(g)} cells, largest {g[i]:.4e} in cell {i}")
    if len(sys.argv) > 2:
        arms = [f' "{arm}": {{\n' + ",\n".join(f'  "{name}": {json.dumps(outs, allow_nan=False)}' for name, outs in cases.items())
                + "\n }" for arm, cases in table.items()]
        pathlib.Path(sys.argv[2]).write_text("{\n" + ",\n".join(arms) + "\n}\n")


if __name__ == "__main__":
    main()
