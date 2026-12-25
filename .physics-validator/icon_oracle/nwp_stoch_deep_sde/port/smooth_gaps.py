"""RULE 5 gaps of the stochastic deep convection port: smooth default against ICON's hard form, per banked cell.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' python smooth_gaps.py FIXTURE_DIR [JSON]

|smooth - hard limit| of ``OUTPUTS`` in every banked deep case, with each width field alone at its default (the others 0) and with
all at their defaults (``all``).  The hard limit is the compiled ICON bit for bit (compare_port.py); here both forms use XLA's own
exp and log.  All 5120 uniform numbers come from the port's generator with the banked seeds: ICON's stream.  Entries above ``FLOOR``
are stored: ``{arm: {case: {output: {cell: gap}}}}``.
"""
import json
import pathlib
import sys

import jax
import numpy as np
from legoesm.atmosphere.physics.convection import icon_stoch_deep as sd

FLOOR = 1.0e-12
HARD = sd.ICON_NWP_STOCH_DEEP_SDE_HARD_LIMIT
DEFAULT = {k: getattr(sd.IconStochDeepConfig(), k) for k in HARD}
ARMS = {**{k: {**HARD, k: v} for k, v in DEFAULT.items()}, "all": DEFAULT}
OUTPUTS = ("clouds", "flux", "cell_clouds", "births", "deaths", "mean_flux")


def load(directory):
    """``{case: (fixture, the two closure constants, uniform numbers)}`` of the deep cases."""
    meta = json.loads((pathlib.Path(directory) / "meta.json").read_text())
    names = [k for k in meta["cases"] if k.startswith("deep_")]
    z = {k: dict(np.load(pathlib.Path(directory) / f"{k}.npz")) for k in names}
    u = jax.jit(lambda s: sd.icon_minstd_uniform(sd.icon_minstd_state(s))[1])(np.concatenate([z[k]["in_lseed"] for k in names]))
    parts = np.split(np.asarray(u), np.cumsum([z[k]["in_lseed"].size for k in names])[:-1])
    return {k: (z[k], tuple(meta["cases"][k]["params"]), part) for k, part in zip(names, parts, strict=True)}


INPUTS = ("in_mfb", "in_ktype", "in_cell_area", "in_pclnum", "in_pclmf", "in_ptsphy")


def groups(cases):
    """The cases with the same closure constants behind one another, for one call (one compilation) each: ``(names, number of
    cells, constants, arrays INPUTS, uniform numbers)``."""
    for params in dict.fromkeys(c[1] for c in cases.values()):
        names = [k for k, c in cases.items() if c[1] == params]
        size = [cases[k][0]["in_mfb"].size for k in names]
        z = [np.concatenate([np.broadcast_to(cases[k][0][key], n) for k, n in zip(names, size, strict=True)]) for key in INPUTS]
        yield names, size, params, z, np.concatenate([cases[k][2] for k in names])


def outputs(cases, widths):
    """``{case: {output: cells}}``: state and diagnostics in clouds per cell and in units of a mean new cloud (mass flux
    ``params[0]``, or ``params[0]`` / area)."""
    out = {}
    for names, size, params, (bulk, ktype, area, number, flux, dt), u in groups(cases):
        config = sd.IconStochDeepConfig(*params, **widths)
        o = jax.jit(lambda *a, c=config: sd.icon_deep_stoch_sde(*a, c))(bulk, ktype, area, number, flux, u, dt)
        o = jax.tree.map(np.asarray, o)
        both = (o.cloud_number * area, o.cloud_mass_flux * area / params[0], o.cell_clouds, o.births, o.deaths, o.mean_flux_per_cloud / params[0])
        parts = [np.split(x, np.cumsum(size)[:-1]) for x in both]
        out.update({k: {key: x[i] for key, x in zip(OUTPUTS, parts, strict=True)} for i, k in enumerate(names)})
    return {k: out[k] for k in cases}


def gaps(directory):
    cases, table = load(directory), {}
    hard = outputs(cases, HARD)
    for arm, widths in ARMS.items():
        soft, table[arm] = outputs(cases, widths), {}
        for name in cases:
            gap = {k: np.abs(soft[name][k] - hard[name][k]) for k in OUTPUTS}
            assert all(np.isfinite(g).all() for g in gap.values()), (arm, name)
            table[arm][name] = {k: {str(i): float(g[i]) for i in np.flatnonzero(g > FLOOR)} for k, g in gap.items() if (g > FLOOR).any()}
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
