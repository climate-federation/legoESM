"""Open-sea columns of the original CAM6 for the test of the coupler's air.

Reads the stage recordings of an unchanged CESM 2.1 run (cam_cesm2_1_rel_60, 0.9 x
1.25 degrees, 32 levels): the lowest layer after the radiation of step n (``STG_*``,
stage 15), the air the coupler computes the sea fluxes from, and the fluxes the next
step's CLUBB received (``SFI_*``: up into the air; the stresses act on the air).  Also
the lowest layer entering that step's first CLUBB call (stage 6), which the fluxes are
NOT computed from.  Keeps, for four steps of the day and six latitude bands, the ice-free
all-sea column with the strongest wind.

    python make_fixture.py OUT.npz CASE_RUN_DIR [CASE_RUN_DIR ...]
"""
import glob
import sys

import netCDF4 as nc
import numpy as np

BANDS = ((-90, -45), (-45, -15), (-15, 0), (0, 15), (15, 35), (35, 91))
STEPS = (5, 17, 29, 41)
RADIATION, ENTERS_CLUBB = 14, 5      # stages 15 and 6, counted from 0


def columns(run_dir):
    h4, h5 = (nc.Dataset(sorted(glob.glob(f"{run_dir}/*.cam.h{t}.*.nc"))[0]) for t in (4, 5))
    lat = np.asarray(h4["lat"][:], float)
    b = {"hyai": float(h4["hyai"][-2]) * float(h4["P0"][:]), "hybi": float(h4["hybi"][-2])}

    def low(name, step, stage):
        return np.asarray(h4["STG_" + name][step, stage, -1], float)

    out = []
    for n in STEPS:
        used = {k: np.asarray(h4["SFI_" + v][n + 1], float) for k, v in (
            ("shflx", "SHF"), ("lhflx", "LHF"), ("evap", "QFLX"), ("taux", "TAUX"), ("tauy", "TAUY"),
            ("T_sea", "TS"))}
        sea = (np.asarray(h4["SFI_OCNF"][n + 1]) == 1.0) & (np.asarray(h4["SFI_ICEF"][n + 1]) == 0.0)
        for south, north in BANDS:
            inside = np.where(sea & (lat >= south) & (lat < north))[0]
            if inside.size == 0:
                continue
            c = inside[int(np.argmax(np.hypot(used["taux"], used["tauy"])[inside]))]
            row = {k: v[c] for k, v in used.items()}
            for tag, step, stage in (("held", n, RADIATION), ("now", n + 1, ENTERS_CLUBB)):
                row.update({f"{k}_{tag}": low(v, step, stage)[c] for k, v in (
                    ("u", "U"), ("v", "V"), ("T", "T"), ("q_v", "Q"))})
                row[f"p_s_{tag}"] = float(h5["PS"][step, c])
            out.append(dict(row, lat=lat[c], p_top_a=b["hyai"], p_top_b=b["hybi"]))
    return out


if __name__ == "__main__":
    cols = [c for d in sys.argv[2:] for c in columns(d)]
    np.savez_compressed(sys.argv[1], **{k: np.array([c[k] for c in cols]) for k in cols[0]})
    print("wrote", sys.argv[1], len(cols), "columns")
