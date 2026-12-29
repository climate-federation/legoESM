"""prep.py: once, before the probes: latitude and longitude of production's mesh; the tower files (ICOS, FLUXNET format, half-hourly, local standard time) as one npz per tower with 2000 to 2005."""
import concurrent.futures as cf, pathlib, sys, zipfile  # noqa: E401
from lib import *  # noqa: F401,F403
import pandas as pd  # noqa: E402
Z, I = pathlib.Path(D) / "towers", pathlib.Path(D) / "towers_in"
MET, OBS = ["TA_F", "VPD_F", "PA_F", "WS_F", "SW_IN_F", "LW_IN_F", "P_F"], ["NETRAD", "G_F_MDS", "H_F_MDS", "LE_F_MDS", "H_CORR", "LE_CORR"]


def one(z):
    with zipfile.ZipFile(z) as f, f.open(f.namelist()[0]) as h:
        head = h.readline().decode().strip().split(",")
    lay = [c for c in head if c.startswith(("TS_F_MDS_", "SWC_F_MDS_"))]; qc = [c for c in ("G_F_MDS_QC", "H_F_MDS_QC", "LE_F_MDS_QC") if c in head]  # noqa: E702
    parts = []
    for d in pd.read_csv(z, usecols=["TIMESTAMP_START"] + [c for c in MET + OBS + lay + qc if c in head], chunksize=100_000):
        y = d.TIMESTAMP_START // 10**8; parts.append(d[(y >= 2000) & (y <= 2005)])  # noqa: E702
        if y.iloc[0] > 2005: break  # noqa: E701
    d = pd.concat(parts).replace(-9999, np.nan); np.savez(I / f"{z.stem}.npz", **{c: d[c].values for c in d})  # noqa: E702
    y5 = d[d.TIMESTAMP_START // 10**8 == 2005]; has = {c: round(float(y5[c].notna().mean()), 2) for c in y5 if c not in MET and "QC" not in c and c != "TIMESTAMP_START"}  # noqa: E702
    good = {c: round(float((y5[c + "_QC"] <= 1).mean()), 2) for c in ("G_F_MDS", "TS_F_MDS_1", "H_F_MDS", "LE_F_MDS") if c + "_QC" in y5}
    return f"{z.stem} from {int(d.TIMESTAMP_START.iloc[0])} steps in 2005 {len(y5)} | weather missing {({c: round(float(y5[c].isna().mean()), 3) for c in MET if c in y5 and y5[c].isna().any()})} absent {[c for c in MET if c not in y5]} | have {has} | measured or well filled {good} | mean air {y5.TA_F.mean():.1f} C"


if __name__ == "__main__":
    if not pathlib.Path(D, "mesh6_latlon.npz").exists():
        from legoesm.grids.voronoi import create_voronoi_mesh
        m = create_voronoi_mesh(6); np.savez(D + "/mesh6_latlon.npz", lat=np.asarray(m.latCell, float).reshape(-1), lon=np.asarray(m.lonCell, float).reshape(-1)); print("mesh", m.latCell.shape, flush=True)  # noqa: E702
    import multiprocessing as mp
    with cf.ProcessPoolExecutor(int(sys.argv[1]), mp_context=mp.get_context("spawn")) as ex:
        for r in ex.map(one, sorted(Z.glob("*.zip"))): print(r, flush=True)  # noqa: E701
    print("PREP_DONE")
