"""Heat of rain, snow and evaporation at the air-sea interface of a coupled run
whose atmosphere owns the open-water fluxes (#3157).  Numbers only.

  python scripts/validate/coupled_water_heat_budget.py --deck config/cmip/cmip_ocean_3D.yaml \
      --days 5 --out DIR/label.npz <paths for run_coupled>

Every coupling window books, per ocean cell [W/m2, + into the ocean]:

  evap, rain, snow_sensible, fusion   heat of the water the ocean received
  ocean   what the model added to the ocean's heat flux for that water
  atm     what the model handed the atmosphere for it [+ up], on its own grid;
          the column takes it up during the next window (that it does is
          tests/unit/test_coupled_water_heat.py's to show, not this probe's)

The atmosphere counts liquid water at zero enthalpy and snow at -L_f, so the
fusion heat is the one part it has given up already and the interface balance is
``ocean + atm - fusion = 0``.  Runs on a tree without the exchange, too
(``ocean = atm = 0``).
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

TERMS = ("evap", "rain", "snow_sensible", "fusion", "ocean")


def water_heat_terms(rain, snow, evap, sst_C, air_C):
    """The four parts of ``surface_water_heat_flux`` [W/m2, + into ocean].  Pure."""
    from legoesm import constants
    from legoesm.ocean.freshwater import surface_water_heat_flux
    z = np.zeros_like(rain)
    q = lambda r, s, e: np.asarray(surface_water_heat_flux(  # noqa: E731
        r, s, e, sst_C, air_C, array_namespace=np))
    fusion = -constants.L_f * snow  # latent-ok: reference energy definition
    return {"evap": q(z, z, evap), "rain": q(rain, z, z),
            "snow_sensible": q(z, snow, z) - fusion, "fusion": fusion}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--deck", required=True)
    ap.add_argument("--days", type=int, default=5)
    ap.add_argument("--out", required=True)
    args, deck_argv = ap.parse_known_args(argv)

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from legoesm import constants
    from scripts.run.run_coupled import main as run_coupled_main
    d = run_coupled_main(["--config", args.deck, "--days", str(args.days),
                          "--output", tempfile.mkdtemp(), *deck_argv], build_only=True)
    d.setup()
    if not (d.coupled_cfg.atm_owns_surface and d._is_dynamic_ocean):
        raise SystemExit("needs an atmosphere-owned surface over a 3-D ocean")

    seen, rows, maps = {}, [], {t: 0.0 for t in TERMS}
    area = np.asarray(d._ocean_area_w, np.float64)
    wet = (np.ones_like(area) if d._ocean_land_mask is None
           else np.asarray(d._ocean_land_mask, np.float64))
    assemble, step_ocean = d._assemble_owned_ocean_forcing, d._step_ocean

    def rec_assemble():
        seen["sf"], seen["fw"] = assemble()
        return seen["sf"], seen["fw"]

    def rec_step(forcing, dt, q_flux=None):
        seen["sst_C"] = np.asarray(d._ocean_surface_KuvC()[0]) - constants.T_freeze
        seen["air_C"] = np.asarray(forcing.T_lowest) - constants.T_freeze
        return step_ocean(forcing, dt, q_flux=q_flux)
    d._assemble_owned_ocean_forcing, d._step_ocean = rec_assemble, rec_step
    if hasattr(d, "_add_water_heat"):
        add = d._add_water_heat

        def rec_add(sf, fw, forcing):
            out = add(sf, fw, forcing)
            seen["ocean"] = np.asarray(out.q_net, np.float64) - np.asarray(sf.q_net, np.float64)
            return out
        d._add_water_heat = rec_add

    def mean(x, a, w=1.0):
        """Integral of ``x`` over the ocean area: ocean mean [W/m2]."""
        return float(np.sum(np.asarray(x, np.float64) * a * w) / np.sum(area * wet))

    def sample(driver, day, dt_seg):
        aux, fw = d._atm._carry_aux, seen["fw"]
        P = np.asarray(fw.precip, np.float64)
        S = np.asarray(d._owned_exports_to_ocean(
            aux["seg_precip_frozen_ow"] + aux["seg_precip_frozen_ice"]), np.float64)
        t = water_heat_terms(P - S, S, np.asarray(fw.evap, np.float64),
                             seen["sst_C"], seen["air_C"])
        t["ocean"] = seen.get("ocean", np.zeros_like(P))
        for k in TERMS:
            maps[k] = maps[k] + t[k] * wet
        row = {k: mean(t[k], area, wet) for k in TERMS}
        # the charge lives on the atmosphere grid: its own areas, no ocean mask
        up = getattr(d._surface_handback, "water_heat", None)
        row["atm"] = 0.0 if up is None else mean(up, np.asarray(d._atm.grid.grid_area))
        row["balance"] = row["ocean"] + row["atm"] - row["fusion"]
        row.update(day=day, sst_C=mean(d._ocean_surface_KuvC()[0] - constants.T_freeze, area, wet),
                   q_net=mean(seen["sf"].q_net, area, wet) + row["ocean"],
                   precip_mm_day=mean(P, area, wet) * 86400.0,
                   evap_mm_day=mean(fw.evap, area, wet) * 86400.0)
        rows.append(row)

    status = d.run(segment_callback=sample)
    print("status", status, "windows", len(rows))
    keys = list(rows[0])
    table = {k: np.array([r[k] for r in rows]) for k in keys}
    if not all(np.all(np.isfinite(v)) for v in table.values()):
        raise SystemExit("non-finite budget term")
    for k in keys:
        print(f"MEAN {k:14s} {table[k].mean(): .6e}   last {table[k][-1]: .6e}")
    print(f"MAX |balance| {np.abs(table['balance']).max():.3e} W/m2")
    sst = np.asarray(d._ocean_surface_KuvC()[0]) - constants.T_freeze
    np.savez(args.out, area=area, wet=wet, sst_final=sst,
             lat=np.asarray(d._ocean_grid.grid_lat), lon=np.asarray(d._ocean_grid.grid_lon),
             **{f"map_{k}": v / len(rows) for k, v in maps.items()},
             **{f"ts_{k}": v for k, v in table.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
