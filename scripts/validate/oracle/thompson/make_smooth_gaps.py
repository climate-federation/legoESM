"""Gap of the smooth default of the two Thompson steps to WRF, per fixture column.

CLAUDE.md RULE 5: the smooth form is the default, the difference to the reference is
recorded.  Reads the results of the compiled WRF v4.8.0 scheme (``mp_physics=28``) in
``thompson_wrf_aerosol.npz``, runs ``thompson_wrf_step`` with the default
``ThompsonSmoothing`` on the same columns and writes for every set and column

* ``gap``: the largest ``|smooth - WRF|`` over the levels of each state variable, and
  ``|smooth - WRF|`` of the four precipitation amounts [kg/m^2];
* ``wrf``, ``smooth``: ice number [1/m^2], cloud water [kg/m^2] and surface
  precipitation [kg/m^2] of the column.

One step for every set; a set of many steps (``seq``) after each of its stored times.
The same for ``mp_physics=8`` (no aerosols) and its own fixture ``thompson_wrf.npz``.

Usage (SLURM; JAX_ENABLE_X64=1): ``python make_smooth_gaps.py [--out FILE] [--out8 FILE]``.  Run it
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
OUT8 = FIXTURES / "thompson_wrf_smooth_gaps.json"
SETS8 = (("cols", 300), ("cols", 60), ("snow", 300), ("ice", 300))   # mp_physics=8: set, step [s]
FIN = ("T", "p", "dz", "w", "qv", "qc", "qi", "qr", "qs", "qg", "ni", "nr")
AERO = ("nc", "nwfa", "nifa", "nwfa2d", "nifa2d")
STATE = ("T", "qv", "qc", "qi", "qr", "qs", "qg", "ni", "nr", "nc", "nwfa", "nifa")
STATE8 = STATE[:9]                    # without aerosols: no nc, nwfa, nifa
PPT = ("pptrain", "pptsnow", "pptgraul", "pptice")
SUMS = ("ice_number", "cloud_water", "precipitation")


def load():
    return dict(np.load(FIXTURES / "thompson_wrf_aerosol.npz"))


def sets(fx):
    """(sets of one step, sets of many steps) of the fixture."""
    tags = sorted(k[:-len("_names")] for k in fx if k.endswith("_names"))
    return [t for t in tags if f"{t}_steps" not in fx], [t for t in tags if f"{t}_steps" in fx]


def inputs(fx, tag):
    return ({v: jnp.asarray(fx[f"{tag}_{v}"]) for v in FIN + AERO}, float(fx[f"{tag}_dt"]),
            int(fx[f"{tag}_aer_init_opt"]))


def step(a, dt, opt, **kw):
    """One step of the port, with the options the oracle ran with."""
    from legoesm.atmosphere.physics.microphysics.config import ThompsonConfig
    from legoesm.atmosphere.physics.microphysics.thompson_wrf import thompson_wrf_step
    return thompson_wrf_step(*(a[v] for v in FIN), dt, n_sed_max=ThompsonConfig().sed_substeps_max,
                             aer_init_opt=opt, **{v: a[v] for v in AERO if v in a},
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


def _record(a, mine, wrf, names, state=STATE):
    """Per column, as lists in the order of ``names``; nine digits."""
    def digits(x):
        return [float(f"{v:.9g}") for v in np.asarray(x)]

    return {"names": [str(n) for n in names],
            "gap": {v: digits(jnp.max(jnp.abs(mine[v] - wrf[v]).reshape(len(names), -1), -1))
                    for v in state + PPT},
            "wrf": {k: digits(x) for k, x in column_sums(a, wrf, wrf).items()},
            "smooth": {k: digits(x) for k, x in column_sums(a, mine, mine).items()}}


def gaps():
    """{set: record}; a set of many steps gives one record per stored time."""
    fx, out = load(), {}
    one, many = sets(fx)

    def wrf(tag, j=...):
        return ({v: jnp.asarray(fx[f"{tag}_out_{v}"][j]) for v in STATE}
                | {v: jnp.asarray(fx[f"{tag}_{v}"][j]) for v in PPT})

    for tag in one:
        a, dt, opt = inputs(fx, tag)
        mine = jax.jit(lambda b, dt=dt, opt=opt: step(b, dt, opt))(a)._asdict()
        out[tag] = _record(a, mine, wrf(tag), fx[f"{tag}_names"])
    for tag in many:
        a, dt, opt = inputs(fx, tag)
        at = [int(s) for s in fx[f"{tag}_steps"]]
        assert at == [(j + 1) * at[0] for j in range(len(at))]
        heat = jnp.asarray(fx[f"{tag}_dTdt"]) * dt
        state, ppt = jax.jit(lambda b, h, dt=dt, opt=opt, at=at: sequence(
            b, h, dt, opt, at[-1], at[0]))(a, heat)
        for j, n in enumerate(at):
            mine = {v: x[j] for v, x in (state | ppt).items()}
            out[f"{tag}_{n}"] = _record(a, mine, wrf(tag, j), fx[f"{tag}_names"])
    return out


def fixture8():
    """``{set_dt: (inputs, dt, WRF's results, column names)}`` of ``mp_physics=8``; WRF gives
    the total, the snow with the cloud ice, and the graupel [kg/m^2]."""
    fx, out = dict(np.load(FIXTURES / "thompson_wrf.npz")), {}
    names = json.loads(str(fx["meta"]))["sets"]
    for tag, dt in SETS8:
        key = f"{tag}_dt{dt}"
        total, snow, graupel = (jnp.asarray(fx[f"{key}_ppt_{v}"])
                                for v in ("rainncv", "snowncv", "graupelncv"))
        out[key] = ({v: jnp.asarray(fx[f"{tag}_in_{v}"]) for v in FIN}, float(dt),
                    {v: jnp.asarray(fx[f"{key}_out_{v}"]) for v in STATE8}
                    | {"pptrain": total - snow - graupel, "pptsnow": snow, "pptgraul": graupel,
                       "pptice": jnp.zeros_like(total)}, names[tag]["columns"])
    return out


def gaps8():
    """As :func:`gaps` for ``mp_physics=8``."""
    out = {}
    for key, (a, dt, wrf, names) in fixture8().items():
        mine = jax.jit(lambda b, dt=dt: step(b, dt, 1))(a)._asdict()
        mine |= {"pptsnow": mine["pptsnow"] + mine["pptice"], "pptice": 0.0 * mine["pptice"]}
        out[key] = _record(a, mine, wrf, names, STATE8)
    return out


def summary(table):
    """Smooth over WRF per set: sum of all columns, middle column, worst column."""
    lines = []
    for tag, rec in table.items():
        for k in SUMS:
            s, w = np.array(rec["smooth"][k]), np.array(rec["wrf"][k])
            on = w > 1e-9 * w.max()
            if not on.any():
                continue
            r = s[on] / w[on]
            j = int(np.argmax(np.abs(np.log(np.maximum(r, 1e-300)))))
            lines.append(f"{tag:13s} {k:14s} all columns {s.sum() / w.sum():7.4f}  middle column "
                         f"{np.median(r):7.4f}  worst {r[j]:8.3g} ({np.array(rec['names'])[on][j]}: "
                         f"{s[on][j]:.4g} for {w[on][j]:.4g})")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--out8", type=Path, default=OUT8)
    args = ap.parse_args(argv)
    jax.config.update("jax_enable_x64", True)
    for path, table in ((args.out, gaps()), (args.out8, gaps8())):
        path.write_text(json.dumps(table, sort_keys=True).replace("}, ", "},\n") + "\n")
        print(summary(table))


if __name__ == "__main__":
    main()
