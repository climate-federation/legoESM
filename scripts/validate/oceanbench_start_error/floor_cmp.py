"""The model's sea floor against ORAS5's own, and the start's depth-mean flow across the depth contours of both (README.txt). Also writes ORAS5's 1-degree floor."""
import numpy as np, xarray as xr, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"; sys.argv = ["x"]; g = np.deg2rad
m = xr.open_dataset("/pool/data/ICDC/ocean_syntheses/oras5/ORCA025/mesh/mesh_mask.nc", decode_times=False)
q = lambda k: m[k].values[0].astype(float); wet = (q("tmaskutil") > 0) & (q("mbathy") > 0); H, a, la, lo = q("hdepw"), q("e1t") * q("e2t"), q("gphit"), q("glamt")
j, i = np.clip(np.floor(la + 90).astype(int), 0, 179), np.floor((lo + .5) % 360).astype(int) % 360; idx = (j * 360 + i)[wet]
s = lambda x: np.bincount(idx, x[wet], 64800).reshape(180, 360); n = s(np.ones_like(H)); Ho = np.divide(s(a * H), s(a), out=np.zeros((180, 360)), where=n > 0); sd = np.sqrt(np.maximum(np.divide(s(a * H ** 2), s(a), out=np.zeros_like(Ho), where=n > 0) - Ho ** 2, 0))
print("check of the native depth: hdepw max", H[wet].max(), "bathy_meter agrees (rms m):", float(np.sqrt(np.mean((xr.open_dataset(m.encoding["source"].replace("mesh_mask", "bathy_meter")).Bathymetry.values[wet] - H[wet]) ** 2))))
np.save(f"{P}/oras5_floor_1deg.npy", Ho)
z = np.load(f"{P}/model_oldparams_s8/fields_2018-01-05.npz"); lat = np.linspace(-89.5, 89.5, 180); latf = np.linspace(-90, 90, 181); cu, cv = np.cos(g(lat))[:, None], np.maximum(np.cos(g(latf)), 1e-12)[:, None]
h = z["w_T"].astype(float) / cu[..., None]; Hm = h.sum(-1); ok = (Hm > 0) & (Ho > 0); A = np.broadcast_to(cu, ok.shape)[ok]; d = Hm[ok] - Ho[ok]; mean = lambda x: float((A * x).sum() / A.sum())
print(f"model-wet cells {int((Hm > 0).sum())}, with an ORAS5 depth {int(ok.sum())} | mean depth model {mean(Hm[ok]):.0f} m, ORAS5 {mean(Ho[ok]):.0f} m | difference: mean {mean(d):.0f} m, rms {mean(d ** 2) ** .5:.0f} m, median size {np.median(abs(d)):.0f} m; more than 500 m off in {100 * mean(abs(d) > 500):.0f} % of the area, more than 20 % off in {100 * mean(abs(d) > .2 * Ho[ok]):.0f} %")
print(f"spread of ORAS5's own depth inside a cell: rms {mean(sd[ok] ** 2) ** .5:.0f} m")
E = xr.open_dataset("/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/data/bathymetry/etopo_1deg.nc"); e = -E.altitude.values.astype(float); ela, elo = E.latitude.values, E.longitude.values % 360
jj = np.round(la).astype(int) + 90; from scipy.spatial import cKDTree
xyz = lambda p, l: np.stack([np.cos(g(p)) * np.cos(g(l)), np.cos(g(p)) * np.sin(g(l)), np.sin(g(p))], -1); t = cKDTree(xyz(la[wet], lo[wet])); LA, LO = np.meshgrid(ela[1:-1], elo[:-1], indexing="ij"); D, k = t.query(xyz(LA, LO).reshape(-1, 3)); k = k.reshape(LA.shape); near = D.reshape(LA.shape) < g(.15); e_ = e[1:-1, :-1]; use = near & (e_ > 200); r = e_[use] - H[wet][k][use]; W = np.cos(g(LA))[use]
print(f"single ETOPO1 spots against the nearest 0.25-degree ORAS5 depth: rms {np.sqrt((W * r ** 2).sum() / W.sum()):.0f} m, correlation {np.corrcoef(e_[use], H[wet][k][use])[0, 1]:.3f} ({int(use.sum())} spots)")
# flow across contours of f / H: vorticity change (1/s per day) that the depth-mean start flow, made free of divergence on either floor, would undergo without any pressure force
sys.path.insert(0, P); import importlib.util as iu
src = open(f"{P}/split.py").read().split("mean = lambda x, w")[0]; ns = {}; exec(compile(src, "split_head", "exec"), ns)
f = 2 * 7.292e-5 * np.sin(g(lat))[:, None]; ff = 2 * 7.292e-5 * np.sin(g(latf))[:, None]; dy = 6.371e6 * g(1.); dxu, dxv = dy * cu, dy * cv  # const-ok: offline probe, the value that ran
for date in ("2018-01-05", "2019-05-17"):
    z = np.load(f"{P}/model_oldparams_s8/fields_{date}.npz"); w = {c: z[f"w_{c}"].astype(float) for c in "uv"}; st = {c: np.where(w[c] > 0, z[f"start_{c}"], 0.).astype(float) for c in "uv"}
    um = {c: np.divide((w[c] * st[c]).sum(-1), w[c].sum(-1), out=np.zeros(w[c].shape[:2]), where=w[c].sum(-1) > 0) for c in "uv"}
    for name, dep in (("model floor", Hm), ("ORAS5 floor", np.where(Ho > 0, Ho, Hm))):
        hu, hv = np.minimum(dep, np.roll(dep, 1, 1)), np.zeros((181, 360)); hv[1:-1] = np.minimum(dep[1:], dep[:-1]); hu, hv = hu * (w["u"][:, :360].sum(-1) > 0), hv * (w["v"].sum(-1) > 0)
        F = ns["Flow"](np.concatenate([hu, hu[:, :1]], 1)[..., None] * cu[..., None], hv[..., None] * cv[..., None]); u2, v2 = F.project(np.concatenate([um["u"][:, :360], um["u"][:, :1]], 1)[..., None], um["v"][..., None]); u2, v2 = u2[:, :360, 0], v2[..., 0]
        divfu = (f * (np.roll(u2, -1, 1) - u2) * dy + ff[1:] * v2[1:] * dxv[1:] - ff[:-1] * v2[:-1] * dxv[:-1]) / (dxu * dy); beta = (.5 * (v2[1:] + v2[:-1])) * (ff[1:] - ff[:-1]) / dy
        o = (hu > 0) & (np.roll(hu, -1, 1) > 0) & (hv[1:] > 0) & (hv[:-1] > 0) & (abs(lat)[:, None] < 70) & (abs(lat)[:, None] > 5); B_ = np.broadcast_to(cu, o.shape); rms = lambda x: float(np.sqrt((B_ * x ** 2)[o].sum() / B_[o].sum()))
        zeta = ((v2 - np.roll(v2, 1, 1)) / np.maximum(dxv, 1.))[1:-1] - (u2[1:] * cu[1:] - u2[:-1] * cu[:-1]) / dy / cv[1:-1]
        print(f"{date} {name}: spin-up by crossing contours {86400 * rms(divfu):.2e} 1/s per day (planetary part {86400 * rms(beta):.1e}); the flow's own spin rms {float(np.sqrt(np.mean(zeta[20:160] ** 2))):.2e} 1/s; correction that frees it of divergence rms {100 * np.sqrt(np.mean((u2 - um['u'][:, :360])[hu > 0] ** 2)):.2f} cm/s")
fig, ax = plt.subplots(1, 2, figsize=(15, 4.6), layout="constrained"); x = np.arange(-180, 181) - .5; y = np.linspace(-90, 90, 181); R = lambda v: np.ma.masked_where(~np.roll(ok, 180, 1), np.roll(v, 180, 1))
c = ax[0].pcolormesh(x, y, R(Hm - Ho), cmap="PuOr", vmin=-1500, vmax=1500); fig.colorbar(c, ax=ax[0], label="model minus ORAS5 (m), purple: model too deep", extend="both"); ax[0].set_title("Sea floor of the model minus ORAS5's own (1-degree means)"); ax[0].set_facecolor("0.85"); ax[0].set_xlabel("longitude"); ax[0].set_ylabel("latitude")
row = int(np.argmin(abs(lat + 50.5))); xx = np.arange(360); ax[1].plot(xx, np.where(ok[row], -Ho[row], np.nan), color="#0072B2", lw=2, label="ORAS5, cell mean"); ax[1].plot(xx, np.where(ok[row], -Hm[row], np.nan), color="#D55E00", lw=1.6, label="model"); ax[1].set_xlabel("longitude (deg E)"); ax[1].set_ylabel("depth (m)"); ax[1].set_title("Section along 50.5 S"); ax[1].legend(frameon=False, loc="lower right"); ax[1].grid(alpha=.3)
fig.savefig(f"{P}/floor_cmp.png", dpi=110); print("FLOOR_CMP_DONE")
