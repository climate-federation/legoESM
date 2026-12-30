"""OceanBench snapshots: day-6 maps and error by day against ORAS5, untrained against trained parameters in the same model (adapted from snap27/snap.py)."""
import glob, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
STORE = "/work/bb1596/b309178/diffESM/ocean_wb/oras5_l75_cons"
DATES, DAY, lon = ("2019-07-06", "2020-12-29"), 6, np.arange(360.0)
ST = dict(untrained=("#0072B2", "o-", "untrained (model defaults)"), start=("#E69F00", "s-", "start of this training (older training)"), trained=("#009E73", "^-", "trained, 8 epochs"))
ARMS = [a for a in ST if all(os.path.exists(f"{a}_{d}/ens_{d}_m00.npz") for d in DATES)]; BEST = ARMS[-1]; assert ARMS == ["untrained", "start", "trained"]
raw = {a: {d: np.load(f"{a}_{d}/ens_{d}_m00.npz") for d in DATES} for a in ARMS}
r0 = raw["untrained"][DATES[0]]
for a in ARMS:
    for d in DATES:
        assert len(raw[a][d]["T0"]) == 10 and all(np.array_equal(raw[a][d][k], r0[k]) for k in ("wet0", "wet100", "um0", "vm0", "k100"))
for a in ARMS: print(a, str(raw[a][DATES[0]]["params"])); assert str(raw[a][DATES[0]]["params"]) == str(raw[a][DATES[1]]["params"])
assert len({str(raw[a][DATES[0]]["params"]) for a in ARMS}) == 3
lat, k100, wet, um, vm = r0["lat"], int(r0["k100"]), r0["wet0"] > 0, r0["um0"] > 0, r0["vm0"] > 0
w = np.cos(np.deg2rad(lat))[:, None] * np.ones(360)
centre = lambda u, v: (.5 * (u[:, :-1] + u[:, 1:]), .5 * (v[:-1] + v[1:]))   # faces -> centres, the same for model and ORAS5


def oras(date, k):
    a = np.load(f"{STORE}/{np.datetime64(date) + k}.npy", mmap_mode="r")
    u, v = (np.nan_to_num(np.asarray(a[i], float)) for i in (150, 225))
    uf = .5 * (np.roll(u, 1, 1) + u); uf = np.concatenate([uf, uf[:, :1]], 1) * um
    vf = np.concatenate([v[:1] * 0, .5 * (v[:-1] + v[1:]), v[:1] * 0]) * vm
    return dict(T=np.asarray(a[0], float), T100=np.asarray(a[k100], float), eta=np.asarray(a[300], float), uv=centre(uf, vf))


def model(z, k):
    return dict(T=z["T0"][k - 1].astype(float), T100=z["T100"][k - 1].astype(float), eta=z["eta"][k - 1].astype(float), uv=centre(z["u0"][k - 1].astype(float), z["v0"][k - 1].astype(float)))


def diff(m, o):
    """model - ORAS5; NaN off the common wet cells; sea level [cm] without its area mean, currents [cm/s]."""
    out = {}
    for f in ("T", "T100", "eta"):
        ok = (wet if f != "T100" else r0["wet100"] > 0) & np.isfinite(o[f]); x = np.where(ok, m[f] - o[f], np.nan)
        out[f] = 100 * (x - np.nansum(x * w) / np.sum(w * ok)) if f == "eta" else x
    ok = wet & np.isfinite(o["T"]); out["du"], out["dv"] = (100 * np.where(ok, p - q, np.nan) for p, q in zip(m["uv"], o["uv"]))
    return out


size = lambda d: dict(T=np.abs(d["T"]), T100=np.abs(d["T100"]), eta=np.abs(d["eta"]), uv=np.hypot(d["du"], d["dv"]))
rmse = lambda d: {q: float(np.sqrt(np.nansum(x ** 2 * w) / np.sum(w * np.isfinite(x)))) for q, x in size(d).items()}
res = {}
for d in DATES:
    start = oras(d, 0)
    for k in range(1, 11):
        o = oras(d, k); assert max(rmse(diff(o, o)).values()) == 0
        res[d, "kept", k] = rmse(diff(start, o))
        for a in ARMS: res[d, a, k] = rmse(diff(model(raw[a][d], k), o))
    for k in (1, DAY, 10):
        for a in ("kept", *ARMS): print(d, "day", k, a, {q: round(v, 4) for q, v in res[d, a, k].items()})
        for a in ARMS[1:]: print(d, "day", k, a, "against untrained [%]", {q: round(100 * (res[d, a, k][q] / res[d, "untrained", k][q] - 1), 2) for q in res[d, a, k]})

z100 = abs(float(r0["z100"]))
for d in DATES:
    o = oras(d, DAY); n, b = model(raw[BEST][d], DAY), model(raw["untrained"][d], DAY); en, eb = diff(n, o), diff(b, o); sn, sb = size(en), size(eb)
    ok = wet & np.isfinite(o["T"]); m = lambda x, k=ok: np.where(k, x, np.nan); ok1 = (r0["wet100"] > 0) & np.isfinite(o["T100"])
    ctr = lambda f: 100 * (f["eta"] - np.nansum(np.where(ok, f["eta"], 0) * w) / np.sum(w * ok)); sp = lambda f: 100 * np.hypot(*f["uv"])
    rows = [("Surface temperature [°C]", m(o["T"]), eb["T"], en["T"], sn["T"] - sb["T"], (-2, 32, "cividis"), 1.5, .5),
            (f"Temperature at {z100:.0f} m [°C]", m(o["T100"], ok1), eb["T100"], en["T100"], sn["T100"] - sb["T100"], (-2, 28, "cividis"), 1.5, .5),
            ("Sea level, mean removed [cm]", m(ctr(o)), eb["eta"], en["eta"], sn["eta"] - sb["eta"], (-150, 150, "PuOr_r"), 15, 3),
            ("Surface current speed [cm/s]", m(sp(o)), m(sp(b) - sp(o)), m(sp(n) - sp(o)), sn["uv"] - sb["uv"], (0, 80, "cividis"), 30, 10)]
    fig, ax = plt.subplots(4, 4, figsize=(21, 12.6), layout="constrained")
    for i, (name, A, F, E, G, (lo, hi, cm), e, g) in enumerate(rows):
        for j, (x, t) in enumerate(((A, "ORAS5"), (F, "untrained minus ORAS5"), (E, "trained minus ORAS5"), (G, "change of the error's size (purple: better)"))):
            p = ax[i, j]; p.set_facecolor("0.75"); l = (lo, hi) if j == 0 else (-e, e) if j < 3 else (-g, g)
            c = p.pcolormesh(lon, lat, x, cmap=cm if j == 0 else "PuOr_r", vmin=l[0], vmax=l[1], shading="nearest")
            q = ("T", "T100", "eta", "uv")[i]; r = res[d, BEST, DAY][q]
            p.set_title(t + ("" if j == 0 else f"\n(RMS {np.sqrt(np.nansum(x ** 2 * w) / np.sum(w * np.isfinite(x))):.3g})" if j < 3 else f"\n(RMS error {res[d, 'untrained', DAY][q]:.3g} to {r:.3g}, {100 * (r / res[d, 'untrained', DAY][q] - 1):+.1f} %)"), fontsize=12)
            if j == 0: p.set_ylabel(name + "\nlatitude [°]")
            if i == 3: p.set_xlabel("longitude [°E]")
            if j != 1: fig.colorbar(c, ax=ax[i, 1:3] if j == 2 else p, extend="both", shrink=.9, pad=.01)
    fig.suptitle(f"OceanBench held-out forecast started {d}, day {DAY} (valid {np.datetime64(d) + DAY}), same model, one run each", fontsize=15)
    fig.savefig(f"snap_{d}.png", dpi=95); plt.close(fig)

Q = (("T", "surface temperature [K]"), ("T100", f"temperature at {z100:.0f} m [K]"), ("eta", "sea level [cm]"), ("uv", "surface current [cm/s]"))
fig, ax = plt.subplots(2, 4, figsize=(18, 8), sharex=True, layout="constrained"); ks = range(1, 11)
for i, d in enumerate(DATES):
    for j, (q, lab) in enumerate(Q):
        p = ax[i, j]; p.plot(ks, [res[d, "kept", k][q] for k in ks], ":", color="black", lw=2, label="start-day field kept")
        for a in ARMS: p.plot(ks, [res[d, a, k][q] for k in ks], ST[a][1], color=ST[a][0], lw=2, ms=6, label=ST[a][2])
        p.text(.97, .05, "\n".join(f"day {k}: {100 * (res[d, BEST, k][q] / res[d, 'untrained', k][q] - 1):+.1f} %" for k in (DAY, 10)), transform=p.transAxes, ha="right", fontsize=10)
        p.set(title=f"{lab}, start {d}"); p.set_ylim(0); p.grid(alpha=.3)
        if j == 0: p.set_ylabel("RMS error against ORAS5")
        if i: p.set_xlabel("forecast day")
ax[0, 0].legend(fontsize=9)
fig.suptitle(f"OceanBench held-out forecasts, global error by day (two start dates, one run each); numbers: trained against untrained")
fig.savefig("lead.png", dpi=110); print("SNAP_DONE")
