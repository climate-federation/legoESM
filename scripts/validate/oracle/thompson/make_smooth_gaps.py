"""Gap of the smooth default of the aerosol-aware Thompson step to WRF, per fixture column.

CLAUDE.md RULE 5: the smooth form is the default, the difference to the reference is
recorded.  Reads the results of the compiled WRF v4.8.0 scheme (``mp_physics=28``) in
``thompson_wrf_aerosol.npz``, runs ``thompson_wrf_step`` with the default
``ThompsonSmoothing`` on the same columns and writes, for every column,

* ``max``: the largest ``|smooth - WRF|`` over the levels of each state variable and
  ``|smooth - WRF|`` of the four precipitation amounts [kg/m^2];
* ``wrf``, ``smooth``: ice number [1/m^2], cloud water [kg/m^2] and surface
  precipitation [kg/m^2] of the column.

One step for every set, and the 60 steps of the set ``seq`` (after 20, 40 and 60).

Usage (SLURM; JAX_ENABLE_X64=1): ``python make_smooth_gaps.py [--out FILE]``.  Run it
again, and say why in the pull request, whenever a form or a default width changes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
FIXTURES = ROOT / "tests/atmosphere/microphysics/oracle_fixtures"
OUT = FIXTURES / "thompson_wrf_aerosol_smooth_gaps.json"
SETS = ("dt300", "dt60", "guess", "points", "points_guess")
FIN = ("T", "p", "dz", "w", "qv", "qc", "qi", "qr", "qs", "qg", "ni", "nr")
AERO = ("nc", "nwfa", "nifa", "nwfa2d", "nifa2d")
STATE = ("T", "qv", "qc", "qi", "qr", "qs", "qg", "ni", "nr", "nc", "nwfa", "nifa")
PPT = ("pptrain", "pptsnow", "pptgraul", "pptice")
SUMS = ("ice_number", "cloud_water", "precipitation")


def load():
    return dict(np.load(FIXTURES / "thompson_wrf_aerosol.npz"))


def inputs(fx, tag):
    return ({v: jnp.asarray(fx[f"{tag}_{v}"]) for v in FIN + AERO}, float(fx[f"{tag}_dt"]),
            int(fx[f"{tag}_aer_init_opt"]))


def step(a, dt, opt, **kw):
    """One step of the port, with the options the oracle ran with."""
    from legoesm.atmosphere.physics.microphysics.config import ThompsonConfig
    from legoesm.atmosphere.physics.microphysics.thompson_wrf import thompson_wrf_step
    return thompson_wrf_step(*(a[v] for v in FIN), dt, n_sed_max=ThompsonConfig().sed_substeps_max,
                             aer_init_opt=opt, **{v: a[v] for v in AERO},
                             **dict({"cloud_sed_to_rain": False}, **kw))


def sequence(a, heat, dt, opt, nstep, every=1, **kw):
    """``nstep`` steps with the heating ``heat`` [K per step] before each; returns state
    and accumulated precipitation after every ``every`` steps, stacked."""
    def one(c, _):
        state, ppt = c
        o = step(dict(a, **dict(state, T=state["T"] + heat)), dt, opt, **kw)
        return ({v: getattr(o, v) for v in STATE},
                {v: ppt[v] + getattr(o, v) for v in PPT}), None

    def block(c, _):
        c, _ = jax.lax.scan(jax.checkpoint(one), c, None, length=every)
        return c, c

    zero = jnp.zeros_like(a["T"][:, 0])
    start = ({v: a[v] for v in STATE}, {v: zero for v in PPT})
    return jax.lax.scan(block, start, None, length=nstep // every)[1]


def column_sums(a, state, ppt):
    """Ice number [1/m^2], cloud water [kg/m^2], surface precipitation [kg/m^2]."""
    from legoesm.atmosphere.physics.microphysics.thompson_wrf import thompson_air_density
    mass = thompson_air_density(a["T"], a["p"], a["qv"]) * a["dz"]
    return {"ice_number": jnp.sum(state["ni"] * mass, -1),
            "cloud_water": jnp.sum(state["qc"] * mass, -1),
            "precipitation": sum(ppt[v] for v in PPT)}


def _compare(a, state, ppt, wrf_state, wrf_ppt, names):
    mine, wrf = column_sums(a, state, ppt), column_sums(a, wrf_state, wrf_ppt)
    out = {}
    for i, name in enumerate(names):
        gap = {v: float(np.max(np.abs(np.asarray(state[v][i]) - np.asarray(wrf_state[v][i]))))
               for v in STATE}
        gap |= {v: float(abs(ppt[v][i] - wrf_ppt[v][i])) for v in PPT}
        out[str(name)] = {"max": gap, "wrf": {k: float(wrf[k][i]) for k in SUMS},
                          "smooth": {k: float(mine[k][i]) for k in SUMS}}
    return out


def gaps():
    """{set: {column: {"max": ..., "wrf": ..., "smooth": ...}}}"""
    fx, out = load(), {}
    for tag in SETS:
        a, dt, opt = inputs(fx, tag)
        o = jax.jit(lambda b, dt=dt, opt=opt: step(b, dt, opt))(a)._asdict()
        out[tag] = _compare(a, o, o, {v: jnp.asarray(fx[f"{tag}_out_{v}"]) for v in STATE},
                            {v: jnp.asarray(fx[f"{tag}_{v}"]) for v in PPT}, fx[f"{tag}_names"])
    a, dt, opt = inputs(fx, "seq")
    steps = [int(s) for s in fx["seq_steps"]]
    heat = jnp.asarray(fx["seq_dTdt"]) * dt
    state, ppt = jax.jit(lambda b: sequence(b, heat, dt, opt, steps[-1], steps[0]))(a)
    for j, n in enumerate(steps):
        assert n == (j + 1) * steps[0]
        out[f"seq_{n}"] = _compare(
            a, {v: x[j] for v, x in state.items()}, {v: x[j] for v, x in ppt.items()},
            {v: jnp.asarray(fx[f"seq_out_{v}"][j]) for v in STATE},
            {v: jnp.asarray(fx[f"seq_{v}"][j]) for v in PPT}, fx["seq_names"])
    return out


def summary(table):
    """Sum over the columns of a set, smooth over WRF, and the middle and worst column."""
    lines = []
    for tag, cols in table.items():
        for k in SUMS:
            s, w = (np.array([c[who][k] for c in cols.values()]) for who in ("smooth", "wrf"))
            on = w > 1e-12 * max(w.max(), 1e-300)
            if not on.any():
                continue
            r = s[on] / w[on]
            j = int(np.argmax(np.abs(np.log(np.maximum(r, 1e-300)))))
            lines.append(f"{tag:13s} {k:14s} all columns {s.sum() / w.sum():7.3f}  middle column "
                         f"{np.median(r):7.3f}  worst {r[j]:9.3g} ({np.array(list(cols))[on][j]}: "
                         f"{s[on][j]:.3g} for {w[on][j]:.3g})")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    jax.config.update("jax_enable_x64", True)
    table = gaps()
    args.out.write_text(json.dumps(table, indent=0, sort_keys=True) + "\n")
    print(summary(table))


if __name__ == "__main__":
    main()
