"""plate.py ARM: heat conducted through the soil at the depth of a heat flux plate, from the stored temperatures and heat of a tower run (out/towers/ARM.p*.npz), against the measured flux; and the soil temperature by season.
The water of a layer follows from its stored heat (linear in the water at a given temperature); conductivity and the coupling of two layers are the model's own.  Writes out/plate.ARM.json."""
import json, os, sys  # noqa: E401
D = os.path.dirname(os.path.abspath(__file__)); ARM = sys.argv[1]; sys.argv = ["towers.py", ARM, "0/1", "/tmp"]; exec(open(D + "/towers.py").read().split("\nB = 240")[0])  # sites, cfg, grid of all towers  # noqa: E702
from legoesm.land.soil_thermal import compute_thermal_conductivity, soil_layer_enthalpy  # noqa: E402
F = [np.load(f) for f in sorted(glob.glob(f"{D}/out/towers/{ARM}.p*.npz"))]; names = [str(s) for f in F for s in f["sites"]]; o = [names.index(s) for s in sites]  # noqa: E702
g = lambda k: np.concatenate([f[k] for f in F], 1)[:, o].astype(float)  # noqa: E731
grid, hy, th = make_soil_grid(cfg.soil_grid), cfg.hydraulics, cfg.thermal; dz, zi = np.asarray(grid.dz), np.cumsum(np.asarray(grid.dz)); T, H = g("T"), g("heat")  # noqa: E702


@jax.jit
def water(x):
    T, H = x; e = lambda w: soil_layer_enthalpy(T, jnp.full_like(T, w), grid.dz, hy, th)  # noqa: E731,E702
    return (H - e(0.)) / (e(1.) - e(0.)), abs(e(1.) - e(0.)) / grid.dz > 2e6  # in frozen soil near -8 C the heat of a layer does not depend on its water


@jax.jit
def conducted(x):
    T, H, w = x
    k = compute_thermal_conductivity(w, hy, th, T)
    c = 2. / (grid.dz[:-1] / k[:, :-1] + grid.dz[1:] / k[:, 1:]) if th.scheme == "clm5" else 2. * k[:, :-1] * k[:, 1:] / (k[:, :-1] + k[:, 1:] + 1e-20) / grid.dz_interface
    return c * (T[:, :-1] - T[:, 1:]), w, abs(soil_layer_enthalpy(T, w, grid.dz, hy, th) - H).max()


w, ok = (np.asarray(a) for a in jax.lax.map(water, (jnp.asarray(T), jnp.asarray(H)))); last = np.maximum.accumulate(np.where(ok, np.arange(len(w))[:, None, None], 0), 0); print("water taken from the half hour before", (~ok).mean(), "longest", (np.arange(len(w))[:, None, None] - last).max() / 48, "days")  # noqa: E702
q, w, miss = (np.asarray(a) for a in jax.lax.map(conducted, (jnp.asarray(T), jnp.asarray(H), jnp.asarray(np.take_along_axis(w, last, 0))))); print("layer faces [m]", zi[:5].round(3), "water", w.min().round(3), w.max().round(3), "heat not reproduced, J/m2", miss.max(), flush=True)  # noqa: E702
sim = {"surface": g("rn") - g("h") - g("le"), **{f"{zi[i]:.3f} m": q[:, :, i] for i in range(4)}}
day = lambda x, need: np.where(np.isfinite(x.reshape(365, 48)).sum(1) >= need, np.nanmean(x.reshape(365, 48), 1), np.nan)  # noqa: E731
m = np.repeat(np.arange(12), [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]); S = {"year": m >= 0, "Dec-Feb": np.isin(m, (11, 0, 1)), "Mar-May": np.isin(m, (2, 3, 4)), "Jun-Aug": np.isin(m, (5, 6, 7)), "Sep-Nov": np.isin(m, (8, 9, 10))}; F = [np.load(f) for f in sorted(glob.glob(f"{D}/out/towers/A.p*.npz"))]; names = [str(s) for f in F for s in f["sites"]]; swe = np.concatenate([f["swe"] for f in F], 1)[:, [names.index(s) for s in sites]].astype(float)  # days with snow: production's, the same days for every arm  # noqa: E702
ww = np.array([np.interp(.05, np.asarray(grid.z_node), e) for e in np.eye(dz.size)]); R = {}  # noqa: E702
for j, s in enumerate(sites):
    z = np.load(f"{D}/towers_in/{s}.npz"); ok = z["TIMESTAMP_START"] // 10**8 == 2005; snow = day(swe[:, j], 47) > 5.; R[s] = {"snowdays": int(snow.sum())}  # noqa: E702
    for v, c, xs in (("G", "G_F_MDS", sim), ("T5", "TS_F_MDS_1", {"0.05 m": T[:, j:j + 1] @ ww - 273.15})):
        if c not in z.files: continue  # noqa: E701
        y = day(z[c][ok].astype(float), 40)
        for d, x in xs.items():
            e = day(x[:, j] if x.shape[1] > 1 else x[:, 0], 47) - y
            for k, a in (*S.items(), ("snow", snow), ("no snow", ~snow)):
                n = int(np.isfinite(e[a]).sum())
                if n >= 20: R[s][f"{v} {d} {k}"] = dict(rmse=float(np.sqrt(np.nanmean(e[a]**2))), bias=float(np.nanmean(e[a])), mae=float(np.nanmean(abs(e[a]))), days=n, measured=float(np.nanmean(y[a])))  # noqa: E701
json.dump(R, open(f"{D}/out/plate.{ARM}.json", "w")); print("PLATE_DONE", ARM, flush=True)  # noqa: E702
