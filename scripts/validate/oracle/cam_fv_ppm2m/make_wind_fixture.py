"""Write the wind part (iv = -1) of the CAM-FV ppm2m oracle:
tests/grids/oracle_fixtures/cam_fv_ppm2m_wind.npz, read by
tests/grids/test_vertical_ppm.py.

Columns: zonal and meridional wind and the day's mean pressure velocity of an
unmodified CESM 2.1 run (CAM6, 0.9x1.25, 32 levels, 1 January 1979) at every
sixteenth of its 124 recorded columns, and the first one again with its eight
lowest layers halved (40 levels: CAM treats the top layer of a deep grid apart).

Per case, all through the unmodified map1_ppm with kord 4, iv -1:
  * ``sub``: means over the thirds of every layer (fixes the parabola);
  * ``day``: the wind after one day of te_map's cycle at DT: the layers move
    with the mass flux F (edges ``e + F DT``) and are mapped back to ``e``.

usage: python make_wind_fixture.py <map1_ppm_oracle> <h4 file> <h5 file> <out npz>
"""
import json
import sys

import netCDF4
import numpy as np
from make_fixture import oracle

DT = 900.0            # dtime 1800 s, fv_nspltvrm 2


def main(binary, h4, h5, out):
    def read(d, name, *i):
        return np.ma.filled(d[name][i].astype(float), np.nan)

    d4, d5 = netCDF4.Dataset(h4), netCDF4.Dataset(h5)
    fx, cases = {"dt": np.array(DT)}, []

    def add(col, name, e, q, F):
        j, km = len(cases), q.size
        dp = np.diff(e)
        assert (np.diff(e + F * DT) > 0).all()
        sub = np.sort(np.concatenate([e, e[:-1] + dp / 3.0, e[:-1] + 2.0 * dp / 3.0]))
        day = q
        for _ in range(int(86400 / DT)):
            day = oracle(binary, e + F * DT, e, day, -1, 4)
        fx.update({f"case{j}_edges": e, f"case{j}_F": F, f"case{j}_q": q,
                   f"case{j}_sub": oracle(binary, e, sub, q, -1, 4), f"case{j}_day": day})
        other = oracle(binary, e, sub, q, 1, 4) - fx[f"case{j}_sub"]
        cases.append(dict(column=col, wind=name, levels=km,
                          top_rule=bool(np.abs(other[:3]).max() > 1e-9),
                          bottom_rule=bool(np.abs(other[-3:]).max() > 1e-9)))

    p_top = read(d4, "hyai", 0) * float(d4["P0"][...])
    for col in range(0, d4["STG_U"].shape[-1], 16):
        dp = read(d4, "STG_PDEL", 0, 0, slice(None), col)
        e = p_top + np.concatenate([[0.0], np.cumsum(dp)])
        om = read(d5, "OMEGA", slice(None), slice(None), col).mean(0)
        F = np.zeros(e.size)
        F[1:-1] = 0.5 * (om[1:] + om[:-1])
        for name in ("U", "V"):
            add(col, name, e, read(d4, f"STG_{name}", 0, 0, slice(None), col), F)
    e, q, F = (fx[f"case0_{k}"] for k in ("edges", "q", "F"))
    e40 = np.sort(np.concatenate([e, 0.5 * (e[-9:-1] + e[-8:])]))
    mid = lambda x: 0.5 * (x[1:] + x[:-1])  # noqa: E731
    add(0, "U", e40, np.interp(mid(e40), mid(e), q), np.interp(e40, e, F))
    fx["meta"] = np.array(json.dumps(dict(
        generator="scripts/validate/oracle/cam_fv_ppm2m/make_wind_fixture.py",
        cam_tag="cam_cesm2_1_rel_60", routine="mapz_module.F90 map1_ppm, kord 4, iv -1",
        cases=cases)))
    np.savez_compressed(out, **fx)
    for c in cases:
        print(c)


if __name__ == "__main__":
    main(*sys.argv[1:])
