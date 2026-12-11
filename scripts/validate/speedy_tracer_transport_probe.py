"""SPEEDY tracer transport probe (docs/speedy_dycore.md): Held-Suarez T30L8
with a humidity-like tracer, a q = 1 tracer and a 0/1 band; every 5 days the
air- and tracer-mass changes, max |q_one - 1|, min q_v, the band's range and
the largest air-export fraction per sub-step.  Writes
<out>/speedy_tracer_transport.json (git SHA + flags)."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from legoesm.atmosphere.dynamics.gcm import gaussian_fv_transport as fv  # noqa: E402
from legoesm.atmosphere.dynamics.gcm import speedy_pe as sp  # noqa: E402
from legoesm.atmosphere.dynamics.gcm.spectral_pe import (  # noqa: E402
    isothermal_rest_state_spectral)
from legoesm.atmosphere.forcing.idealized.held_suarez import (  # noqa: E402
    held_suarez_forcing_spectral)


def run(days: int, n_sub: int, every: int = 5):
    g = sp.create_speedy_grid(30)
    s8 = sp.speedy_sigma_coordinate(8)
    s = sp.speedy_rest_state(g, s8)
    nz = isothermal_rest_state_spectral(g, s8, T_init=0.0)
    s = s._replace(T_hat=s.T_hat.replace(data=s.T_hat.data + nz.T_hat.data))
    lat = np.asarray(g.lat2d)[..., None]
    q = jnp.asarray(0.015 * np.cos(lat) ** 2 * np.asarray(s8.sigma_full) ** 3
                    * np.ones((1, 1, 8)))
    band = jnp.asarray((np.abs(np.degrees(lat) - 40) < 10) * np.ones((1, 1, 8)), float)
    s = s._replace(tracers={"q_v": q, "one": jnp.ones_like(q), "band": band})
    m = sp.SpeedyPrimitiveEquationModel(g, s8, sp.SpeedyDycoreConfig(tracer_substeps=n_sub))
    area = np.asarray(g.grid_area)

    def tmass(st, k):
        return float((np.asarray(sp.speedy_tracer_mass(st, g, m.ops.dhs)[k]).sum(-1)
                      * area).sum())
    q0 = {k: tmass(s, k) for k in s.tracers}
    m0 = float(sp.speedy_global_mass(s, g))
    rows = []
    for i in range(1, 36 * days + 1):
        s = m.step(s, sp.SPEEDY_T30_DT, physics_fn=held_suarez_forcing_spectral)
        if i % (36 * every) == 0:
            c = m.carry
            ds = m.ops.dhs
            ps0 = sp._surface_pressure(c.prev, g)
            ps1 = sp._surface_pressure(c.curr, g)
            u0, v0 = sp._grid_winds(c.prev, g)
            u1, v1 = sp._grid_winds(c.curr, g)
            uf, vf = fv.face_winds(0.5 * (u0 + u1), 0.5 * (v0 + v1))
            psm = 0.5 * (ps0 + ps1)
            ps_u = 0.5 * (psm + jnp.roll(psm, 1, axis=1))
            ps_v = jnp.concatenate([psm[:1], 0.5 * (psm[1:] + psm[:-1]), psm[-1:]], 0)
            air = fv.consistent_air_fluxes(m.ops.fv, uf, vf, ps_u, ps_v, ds,
                                           (ps1 - ps0)[..., None] * ds / sp.SPEEDY_T30_DT)
            rows.append(dict(
                day=i // 36,
                air_rel=float(sp.speedy_global_mass(s, g)) / m0 - 1,
                tracer_rel={k: tmass(s, k) / q0[k] - 1 for k in q0},
                # diagnosed surface reservoir and the budget it closes
                reservoir_rel={k: float((np.asarray(c.reservoir[k]) * area).sum())
                               / q0[k] for k in q0},
                budget_rel={k: (tmass(s, k) + float((np.asarray(c.reservoir[k])
                                                     * area).sum())) / q0[k] - 1
                            for k in q0},
                one_err=float(np.abs(np.asarray(s.tracers["one"]) - 1).max()),
                qv_min=float(np.asarray(s.tracers["q_v"]).min()),
                band_min=float(np.asarray(s.tracers["band"]).min()),
                band_max=float(np.asarray(s.tracers["band"]).max()),
                # approximate: rebuilt from the filtered level n without the
                # physics air source; substeps_needed is the model's own number
                max_export=float(fv.max_air_outflow_fraction(
                    ps0[..., None] * ds, air, m.ops.fv, sp.SPEEDY_T30_DT, n_sub)),
                substeps_needed=float(c.tracer_substeps_needed)))
            print(json.dumps(rows[-1]), flush=True)
    return rows


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--days", type=int, required=True)
    p.add_argument("--substeps", type=int, default=8)
    p.add_argument("--every", type=int, default=5)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    res = dict(rows=run(a.days, a.substeps, a.every),
               argv=dict(days=a.days, substeps=a.substeps, out=str(a.out)))
    try:
        res["git_sha"] = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                 text=True).strip()
    except Exception:  # noqa: BLE001
        res["git_sha"] = "unknown"
    (a.out / "speedy_tracer_transport.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
