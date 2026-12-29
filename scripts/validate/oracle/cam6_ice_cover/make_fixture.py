"""Columns of the original CAM6 for the test of the ice stratus cover.

Reads the stage recordings of an unchanged CESM 2.1 run (cam_cesm2_1_rel_60, 0.9 x
1.25 degrees, 32 levels): the state before and after the first CLUBB call of a physics
step (``STG_*``, stages 6 and 7), and the ice cover and saturation factor CLUBB's
interface then left in the physics buffer (``PBM_AIST``, ``PBM_QSATFAC``).  Keeps, for
steps 12 and 36 of the day and six latitude bands, the column with the most ice cover
between 100 and 350 hPa.

    python make_fixture.py OUT.npz CASE_RUN_DIR [CASE_RUN_DIR ...]
"""
import glob
import sys

import netCDF4 as nc
import numpy as np

BANDS = ((-90, -60), (-60, -30), (-30, 0), (0, 30), (30, 60), (60, 91))
STEPS = (12, 36)
BEFORE, AFTER = 5, 6      # stages 6 and 7, counted from 0


def columns(run_dir):
    h4, h5 = (nc.Dataset(sorted(glob.glob(f"{run_dir}/*.cam.h{t}.*.nc"))[0]) for t in (4, 5))
    lat = np.asarray(h4["lat"][:], float)
    p_edge = (np.asarray(h4["hyai"][:], float)[:, None] * float(h4["P0"][:])
              + np.asarray(h4["hybi"][:], float)[:, None] * np.asarray(h5["PS"][:], float)[:, None, :])
    out = []
    for step in STEPS:
        half = p_edge[step]
        full = 0.5 * (half[1:] + half[:-1])
        aist = np.asarray(h4["PBM_AIST"][step, 0], float)
        for south, north in BANDS:
            inside = np.where((lat >= south) & (lat < north))[0]
            if inside.size == 0:
                continue
            high = np.where((full > 1.0e4) & (full < 3.5e4), aist, 0.0)[:, inside].sum(axis=0)
            c = inside[int(np.argmax(high))]
            out.append(dict(
                lat=lat[c], p_half=half[:, c], p_full=full[:, c], aist=aist[:, c],
                qsatfac=np.asarray(h4["PBM_QSATFAC"][step, 0, :, c], float),
                T_before=np.asarray(h4["STG_T"][step, BEFORE, :, c], float),
                T=np.asarray(h4["STG_T"][step, AFTER, :, c], float),
                q_v=np.asarray(h4["STG_Q"][step, AFTER, :, c], float),
                q_i=np.asarray(h4["STG_CLDICE"][step, AFTER, :, c], float)))
    return out


if __name__ == "__main__":
    cols = [c for d in sys.argv[2:] for c in columns(d)]
    np.savez_compressed(sys.argv[1], **{k: np.array([c[k] for c in cols]) for k in cols[0]})
    print("wrote", sys.argv[1], len(cols), "columns")
