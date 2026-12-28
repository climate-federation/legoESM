"""Size of the extra term of the present vertical form, u' x horizontal divergence, in saved forecasts (README.txt). Layer-thickness differences between neighbours are ignored."""
import numpy as np, glob
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"; R = 6.371e6; lat = np.linspace(-89.5, 89.5, 180); lv = np.linspace(-90, 90, 181); dy = np.deg2rad(1) * R; cc, cv = np.cos(np.deg2rad(lat))[:, None, None], np.cos(np.deg2rad(lv))[:, None, None]; dz = np.loadtxt(f"{P}/hot/dz.txt"); area = (cc * dy * dy)[..., 0]  # const-ok: diagnostic script, spherical grid


def terms(u, v, wet):
    """Growth rate D (1/s) and source u'D (m/s2) at cell centres; energy put in per cell (W) with rho 1026."""
    D = ((u[:, 1:] - u[:, :-1]) / (cc * dy) + (v[1:] * cv[1:] - v[:-1] * cv[:-1]) / (cc * dy)) * wet; h = dz * wet; H = np.maximum(h.sum(-1, keepdims=True), 1); uc, vc = (u[:, 1:] + u[:, :-1]) / 2, (v[1:] + v[:-1]) / 2; up, vp = ((q - (q * h).sum(-1, keepdims=True) / H) * wet for q in (uc, vc)); return D, np.hypot(up, vp) * np.abs(D), 1026 * (up ** 2 + vp ** 2) * D * h * area[..., None]


files = sorted(glob.glob(f"{P}/model_oldparams_s8/fields_*.npz")); print(len(files), "dates"); near = np.abs(lat) <= 5; mean = 0
for f in files[:4]:
    z = np.load(f)
    for day in ("start", "model1", "model3", "model6", "oras1"):
        if f"{day}_u" not in z.files: continue
        u, v = (np.nan_to_num(z[f"{day}_{c}"].astype(float)) for c in "uv"); wet = z["w_T"] > 0; D, s, e = terms(u, v, wet); A = (area * wet[..., 0]).sum(); An = (area * wet[..., 0])[near].sum(); top = dz.cumsum() <= 50; g = (D * dz * wet)[..., top].sum(-1) / 50
        if day == "model1": mean = mean + g
        print(f[-14:-4], day, "energy put in by the extra term, mW/m2: world", round(1e3 * e.sum() / A, 3), "within 5 deg", round(1e3 * e[near].sum() / An, 3), "| absolute, world", round(1e3 * np.abs(e).sum() / A, 2), "| growth rate per day, top 50 m, within 5 deg: mean", round(86400 * g[near][wet[near][..., 0]].mean(), 3), "95 %", round(86400 * np.quantile(g[near][wet[near][..., 0]], .95), 2), "largest", round(86400 * g[near].max(), 2), "| elsewhere 95 %", round(86400 * np.quantile(g[~near][wet[~near][..., 0]], .95), 3))
m = 86400 * mean / len(files[:4]); m = np.roll(np.where(wet[..., 0], m, np.nan), 180, 1); fig, ax = plt.subplots(figsize=(13, 5), layout="constrained"); p = ax.pcolormesh(np.arange(-180, 181) - .5, np.linspace(-90, 90, 181), m, cmap="PuOr_r", vmin=-.3, vmax=.3); fig.colorbar(p, ax=ax, extend="both", label="false growth rate of the currents (per day)"); ax.set(xlabel="longitude", ylabel="latitude", title=f"Extra term of the present vertical form: horizontal divergence, top 50 m, forecast day 1, mean of {len(files[:4])} start dates"); ax.plot(130.5, .5, "o", mfc="none", mec="#0072B2", ms=14, mew=2.5); ax.annotate("runs away here", (130.5, .5), (60, 35), arrowprops=dict(arrowstyle="->", color="#0072B2"), color="#0072B2", fontsize=12); fig.savefig(f"{P}/extra.png", dpi=110); print("EXTRA_DONE")
