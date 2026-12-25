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


def outputs(z, params, u, widths):
    """State and diagnostics in clouds per cell and in units of a mean new cloud (flux ``params[0]`` / area, ``params[0]``)."""
    config = sd.IconStochDeepConfig(*params, **widths)
    o = jax.jit(lambda *a: sd.icon_deep_stoch_sde(*a, config))(
        z["in_mfb"], z["in_ktype"], z["in_cell_area"], z["in_pclnum"], z["in_pclmf"], u, z["in_ptsphy"])
    o, area = jax.tree.map(np.asarray, o), z["in_cell_area"]
    return dict(zip(OUTPUTS, (o.cloud_number * area, o.cloud_mass_flux * area / params[0], o.cell_clouds, o.births, o.deaths,
                              o.mean_flux_per_cloud / params[0]), strict=True))


def all_outputs(cases, widths):
    """``{case: outputs}``; the cases with the same closure constants go through one call (one compilation)."""
    out = {}
    for params in dict.fromkeys(p for _, p, _ in cases.values()):
        names = [k for k, c in cases.items() if c[1] == params]
        size = [cases[k][0]["in_mfb"].size for k in names]
        z = {key: np.concatenate([np.broadcast_to(cases[k][0][key], n) for k, n in zip(names, size, strict=True)])
             for key in ("in_mfb", "in_ktype", "in_cell_area", "in_pclnum", "in_pclmf", "in_ptsphy")}
        o = outputs(z, params, np.concatenate([cases[k][2] for k in names]), widths)
        split = {key: np.split(x, np.cumsum(size)[:-1]) for key, x in o.items()}
        out.update({k: {key: split[key][i] for key in OUTPUTS} for i, k in enumerate(names)})
    return {k: out[k] for k in cases}


def gaps(directory):
    cases, table = load(directory), {}
    hard = all_outputs(cases, HARD)
    for arm, widths in ARMS.items():
        soft, table[arm] = all_outputs(cases, widths), {}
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
