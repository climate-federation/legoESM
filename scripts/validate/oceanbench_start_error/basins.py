"""Faces of the 1-degree model that join basins which ORAS5's own 0.25-degree mask keeps apart at that depth (README.txt)."""
import json, sys
import numpy as np
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"; WB = "/work/bb1596/b309178/diffESM/ocean_wb"; ROW = np.array([.5, 1, 1, 1, .5])


def basins(wet, lat, lon, ny=180, nx=360):
    """Main basin (label > 0, separate per level) of every 1-degree cell and level, and the share of its native points that belong to it. ``wet`` (lev, lat, lon) at quarter degrees, cell i centred at longitude i."""
    from scipy.ndimage import label
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    lon = np.asarray(lon) % 360; o = np.argsort(lon); wet = np.asarray(wet, bool)[:, :, o]; lon = lon[o]; r = np.array([[np.argmin(np.abs(lat - (-90 + (j + .5) * 180 / ny + d))) for d in (-.5, -.25, 0, .25, .5)] for j in range(ny)]); ok = np.array([np.allclose(lat[r[j]], -90 + (j + .5) * 180 / ny + np.array([-.5, -.25, 0, .25, .5])) for j in range(ny)])
    c = np.array([[np.flatnonzero(np.isclose(lon, (i + d) % 360))[0] for d in (-.5, -.25, 0, .25, .5)] for i in range(nx)]); w = np.outer(ROW, ROW).ravel(); out, share = np.zeros((ny, nx, len(wet)), int), np.ones((ny, nx, len(wet)))
    for k, m in enumerate(wet):
        lab, n = label(m); a, b = lab[:, 0], lab[:, -1]; e = (a > 0) & (b > 0); lab = np.r_[0, 1 + connected_components(coo_matrix((np.ones(e.sum()), (a[e] - 1, b[e] - 1)), (n, n)), directed=False)[1]][lab]
        q = lab[r[:, None, :, None], c[None, :, None, :]].reshape(ny, nx, 25); q[~ok] = 0; first = q.max(-1); out[..., k] = first; mixed = np.argwhere(((q != first[..., None]) & (q > 0)).any(-1))
        for j, i in mixed: v = q[j, i]; s = np.bincount(v, w); s[0] = 0; out[j, i, k] = s.argmax(); share[j, i, k] = s.max() / s.sum()
    return out, share


def cut(bas, fu, fv, nx=360):
    """The walls with every face closed from the first level down at which its two cells belong to different basins."""
    d = lambda a, b: np.where((x := (a != b) & (a > 0) & (b > 0)).any(-1), x.argmax(-1), 10 ** 6); gu, gv = np.array(fu), np.array(fv); u = d(np.roll(bas, 1, 1), bas); gu[:, :nx] = np.minimum(gu[:, :nx], u); gu[:, nx] = gu[:, 0]; gv[1:-1] = np.minimum(gv[1:-1], d(bas[:-1], bas[1:])); return gu, gv


def demo():                                            # a closed ring of land around 20 x 20 degrees from level 2 down: the faces along it close there, all others stay open
    lat, lon = np.arange(-90, 90.01, .25), np.arange(0, 360, .25); wet = np.ones((4, lat.size, lon.size), bool); y, x = np.meshgrid(lat, lon, indexing="ij"); ring = (np.maximum(np.abs(y - 20.13), np.abs(x - 100.13)) <= 10.2) & (np.maximum(np.abs(y - 20.13), np.abs(x - 100.13)) > 9.9); wet[2:, ring] = False; b, share = basins(wet, lat, lon); fu, fv = np.full((180, 361), 4), np.full((181, 360), 4); gu, gv = cut(b, fu, fv)
    assert set(np.unique(gu)) == {2, 4} and set(np.unique(gv)) == {2, 4}; assert (gu == 2).sum() >= 38 and (gv == 2).sum() >= 38, ((gu == 2).sum(), (gv == 2).sum()); assert (gu[:90] == 4).all() and (gu[:, 0] == gu[:, 360]).all(); wet[:] = True; g = cut(basins(wet, lat, lon)[0], fu, fv); assert (g[0] == 4).all() and (g[1] == 4).all(); print("DEMO PASS: ring closes", int((gu == 2).sum()), "+", int((gv == 2).sum()), "faces; open ocean closes none")


if __name__ == "__main__":
    demo()
    import xarray as xr
    nat = xr.open_dataset(f"{WB}/oras5_native_mask/thetao_oras_1993-01-01.nc")["thetao_oras"].isel(time=0).transpose("depth", "latitude", "longitude"); wet = np.isfinite(nat.values); b, share = basins(wet, nat.latitude.values, nat.longitude.values); w = np.load(f"{P}/hot/oras5_face_walls.npz"); zb = np.r_[0, np.cumsum(np.loadtxt(f"{P}/hot/dz.txt"))]
    s = np.load(f"{P}/floor_etopo/as_scored_2018-01-05.npz"); ou, ov = (s["u1"] != 0).sum(-1), (s["v1"] != 0).sum(-1); gu, gv = cut(b, w["face_nlev_u"], w["face_nlev_v"]); np.savez(f"{P}/basin_walls.npz", face_nlev_u=gu, face_nlev_v=gv, basin=b.astype(np.int32), share=share.astype(np.float32))
    print("open faces cut:", int((gu[:, :360] < ou[:, :360]).sum()), "u,", int((gv < ov).sum()), "v; face levels", int(np.maximum(ou[:, :360] - gu[:, :360], 0).sum() + np.maximum(ov - gv, 0).sum()), "of", int(ou[:, :360].sum() + ov.sum()), "| cells holding water of two basins:", int((share < 1).any(-1).sum()))
    raw = np.load(f"{WB}/oras5_l75_cons/1993-05-31.npy", mmap_mode="r"); T, S = (np.moveaxis(np.asarray(raw[z:z + 75], float), 0, -1) for z in (0, 75)); rho = lambda t, q: -.15 * (t - 10) - .005 * (t - 10) ** 2 + .78 * (q - 35); out = []          # rough density, for ranking only
    for n, g, f in (("u", gu[:, :360], ou[:, :360]), ("v", gv, ov)):
        for a, i in np.argwhere(g < f):
            A, B = ((a, (i - 1) % 360), (a, i)) if n == "u" else ((a - 1, i), (a, i)); k = slice(g[a, i], f[a, i]); q = np.nan_to_num(np.abs(rho(T[A][k], S[A][k]) - rho(T[B][k], S[B][k]))); m = int(q.argmax()); out.append(dict(face=n, lat=a - 89.5 if n == "u" else a - 90., lon=i - .5 if n == "u" else float(i), open_m=round(float(zb[f[a, i]])), closed_below_m=round(float(zb[g[a, i]])), drho=round(float(q[m]), 2), at_m=round(float(zb[g[a, i] + m + 1])), T=[round(float(T[c][k][m]), 1) for c in (A, B)]))
    out.sort(key=lambda r: -r["drho"] * (r["open_m"] - r["closed_below_m"])); json.dump(out, open(f"{P}/basins.json", "w"), default=float); [print(r) for r in out[:45]]; print("BASINS_DONE")
