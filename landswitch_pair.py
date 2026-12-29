"""pair.py FOLDER [OUT.png]: the ten January days, five snow layers (new) against one store (old): counts, budgets, means over snow, figure."""
import glob, json, sys  # noqa: E401
import numpy as np
F = sys.argv[1]; M = np.load(__file__.replace("pair.py", "mesh6_latlon.npz")); R = {}  # noqa: E702


def load(a):
    P = []
    for r in sorted({f.split("rec.r")[1][:2] for f in glob.glob(f"{F}/{a}/rec/rec.r*.npz")}):
        Z = [np.load(f) for f in sorted(glob.glob(f"{F}/{a}/rec/rec.r{r}.d*.npz"))]; o = Z[0]["owned"]; P.append({k: np.concatenate([z[k] for z in Z])[:, o] for k in Z[0].files if k not in ("cell", "owned")} | {"cell": Z[0]["cell"][o]})  # noqa: E702
    n = min(p["le"].shape[0] for p in P); x = {k: np.concatenate([p[k][:n] if k != "cell" else p[k] for p in P], -1) for k in P[0]}; i = np.argsort(x["cell"]); return {k: v[..., i] for k, v in x.items()}  # noqa: E702


def turns(d, x): return (d[1:] * d[:-1] < 0) & (np.minimum(abs(d[1:]), abs(d[:-1])) > x)  # noqa: E302,E704


A, B = load("old"), load("new"); assert (A["cell"] == B["cell"]).all(); n = min(len(A["le"]), len(B["le"])); X = {"old": A, "new": B}  # noqa: E702
for x in X.values():
    for k in x:
        if k != "cell": x[k] = x[k][:n]  # noqa: E701
    x["T5cm"] = .5 * (x["T3"] + x["T4"])  # layer centres 3.2 and 6.7 cm
print("half hours", n, "land columns", A["cell"].size); lat = np.degrees(M["lat"][A["cell"]]); w = M["area"][A["cell"]] if "area" in M.files else np.ones(lat.size); days = n // 48  # noqa: E702
assert all((abs(x["top0"][1:] - x["T0"][:-1]) < 1e-3).all() for x in X.values()), "steps out of order"
snow = (A["swe"] > 10).all(0) & (B["swe"] > 10).all(0); G = {"seasonal snow north of 45 N": snow & (lat > 45) & (A["swe"].max(0) < 1000), "ice sheets": snow & (A["swe"].max(0) >= 1000), "no snow": (A["swe"] < .1).all(0) & (B["swe"] < .1).all(0)}  # noqa: E702
dday = lambda v: v[:days * 48].reshape(days, 48, -1)  # noqa: E731
for a, x in X.items():
    d = x["T0"] - x["top0"]; s = np.diff(x["skin"], axis=0); r = R[a] = {}  # noqa: E702
    r["counts"] = {"top > 10 K": abs(d) > 10, "surface > 5 K": abs(s) > 5, **{f"turns > {q} K": turns(d, q) for q in (.3, 1, 2)}, "skin turns > 1 K": turns(s, 1), "rejected": x["rejected"] > 0, "unsolved": x["fallback"] > 0, "held": x["held"] > 0}
    r["counts"] = {k: {"all": int(v.sum()), "snow": int(v[:, snow].sum()), "bare": int(v[:, G["no snow"]].sum())} for k, v in r["counts"].items()}
    r["budget"] = {"water, largest step [kg/m2]": float(abs(x["open_water"]).max()), "water, ten days, largest column": float(abs(x["open_water"].astype(float).sum(0)).max()), "surface, largest [W/m2]": float(abs(x["open_surface"]).max()),
                   "heat, largest step [J/m2]": float(abs(x["open_heat"]).max()), "heat, mean over land [W/m2]": float(np.average(x["open_heat"].mean(0), weights=w) / 1800), "heat, mean size by column [W/m2]": float(np.average(abs(x["open_heat"].mean(0)), weights=w) / 1800)}
    for g, m in G.items():
        r[g] = {"columns": int(m.sum()), **{k: float(np.average(np.nanmean(x[k][:, m], 0), weights=w[m])) for k in ("skin", "t2m", "tair", "swe", "g", "rn", "h", "le", "T0", "T5cm", "T5")}, "swe change": float(np.average((x["swe"][-1] - x["swe"][0])[m], weights=w[m])), "range of the day": float(np.average((dday(x["skin"]).max(1) - dday(x["skin"]).min(1)).mean(0)[m], weights=w[m]))}
print(json.dumps(R, indent=1)); json.dump(R, open(F + "/pair.json", "w"))
ok = B["held"] < .5; print("surface balance without the held steps", abs(B["open_surface"][ok]).max())
for i, c in zip(*np.nonzero(B["held"] > .5)):
    print("held: half hour", i, "lat %.1f lon %.1f" % (lat[c], np.degrees(M["lon"][A["cell"][c]]) % 360), {k: (np.round(A[k][i - 2:i + 3, c], 1).tolist(), np.round(B[k][i - 2:i + 3, c], 1).tolist()) for k in ("skin", "T0", "tair", "h", "le", "sw", "swe")}, "10^6 x rain", (1e6 * B["rain"][i - 2:i + 3, c]).round(1))
for g, m in G.items():
    print(g, {k: round(R["new"][g][k] - R["old"][g][k], 3) for k in R["new"][g]}, "| spread of the ten-day difference over columns:", {k: round(float(np.nanstd((B[k] - A[k]).mean(0)[m])), 2) for k in ("skin", "t2m", "swe", "g")})
import netCDF4  # noqa: E402  # the weather that happened: ERA5, daily means on 1 degree, nearest point; its own snow has one layer
E = {}; m = G["seasonal snow north of 45 N"]; O = {}  # noqa: E702
for k, v in (("t2m", 167), ("skin", 235), ("soil 0-7 cm", 139)):
    d = netCDF4.Dataset(__file__.replace("pair.py", f"era5/{v}.nc")); q = next(d[x] for x in d.variables if d[x].ndim >= 3); la, lo = d["lat"][:], d["lon"][:]; j = [int(np.abs(la - y).argmin()) for y in lat]; i = np.round(np.degrees(M["lon"][A["cell"]]) % 360).astype(int) % 360; E[k] = np.asarray(q[:days]).reshape(days, la.size, lo.size)[:, j, i]  # noqa: E702
for a, x in X.items():
    y = {"t2m": np.nanmean(dday(x["t2m"]), 1), "skin": dday(x["skin"]).mean(1), "soil 0-7 cm": (dday(x["T0"]).mean(1) * .042 + dday(x["T1"]).mean(1) * .084 + dday(x["T2"]).mean(1) * .167 + dday(x["T3"]).mean(1) * .334 + dday(x["T4"]).mean(1) * .373)}
    for k in y: O[a, k] = y[k] - E[k]; print(a, "minus ERA5,", k, "bias day by day", (y[k] - E[k])[:, m].mean(1).round(1), "| rms over columns", np.sqrt(((y[k] - E[k])[:, m] ** 2).mean(1)).round(1), flush=True)  # noqa: E701,E702
    warm = m & (lat < 65); print("   45 to 65 N, 2 m:", O[a, "t2m"][:, warm].mean(1).round(1), "| no snow, 2 m:", O[a, "t2m"][:, G["no snow"]].mean(1).round(1))  # noqa: E702
if len(sys.argv) > 2:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E401,E702
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}); C = {"old": "#7f7f7f", "new": "#0072B2"}; N = {"old": "today: one store of snow", "new": "five snow layers"}  # noqa: E702
    f, ax = plt.subplots(2, 4, figsize=(17, 8.2), layout="constrained"); m = G["seasonal snow north of 45 N"]; t = np.arange(days) + .5  # noqa: E702
    for q, (k, name) in zip(ax.flat, (("skin", "Surface temperature, K"), ("t2m", "2 m temperature, K"), ("T5cm", "Soil temperature at 5 cm, K"), ("g", "Heat flux into the ground, W/m²"), ("swe", "Snow water, kg/m²"))):
        e = {"skin": "skin", "t2m": "t2m", "T5cm": "soil 0-7 cm"}.get(k)
        if e: q.plot(t, E[e][:, m].mean(1), color="#E69F00", lw=2, ls="--", label="ERA5 (soil: 0 to 7 cm)")  # noqa: E701
        for a, x in X.items(): q.plot(t, np.average(np.nanmean(dday(x[k]), 1)[:, m], axis=1, weights=w[m]), color=C[a], lw=2, marker="os"[a == "new"], label=N[a])  # noqa: E701
        q.set(title=name, xlabel="day of January 1979"); q.grid(alpha=.3, axis="y")  # noqa: E702
    ax[0, 0].legend(frameon=False, fontsize=9)
    q = ax[1, 1]; h = (np.arange(48) + .5) / 2; lon = np.degrees(M["lon"][A["cell"]]) % 360  # noqa: E702
    for a, x in X.items():
        c = dday(x["skin"]).mean(0); c = c - c.mean(0); loc = np.stack([np.roll(c[:, i], int(round(lon[i] / 7.5))) for i in np.flatnonzero(m)], 1); q.plot(h, np.average(loc, axis=1, weights=w[m]), color=C[a], lw=2)  # noqa: E702
    q.set(title="Mean day of the surface temperature, K", xlabel="local solar hour"); q.grid(alpha=.3, axis="y")  # noqa: E702
    for q, keys, name in ((ax[1, 2], ("surface > 5 K", "turns > 1 K", "turns > 2 K"), "Jumps and back-and-forth steps, all land"), (ax[1, 3], ("unsolved", "rejected"), "Canopy unsolved, rejected (log)")):
        for i, a in enumerate(X):
            v = [R[a]["counts"][k]["all"] for k in keys]; p = q.bar(np.arange(len(keys)) + (i - .5) * .38, v, .36, color=C[a]); q.bar_label(p, [f"{z:,}" for z in v], fontsize=9, padding=2)  # noqa: E702
        q.set_xticks(range(len(keys)), [k.replace("turns", "back and\nforth").replace("surface", "surface\njumps") for k in keys]); q.set_title(name)  # noqa: E702
    ax[1, 3].set_yscale("symlog"); ax[1, 3].set_ylim(0, 2e5); ax[1, 2].margins(y=.08); f.suptitle(f"Production coupled to the atmosphere, 1 to {days} January 1979 from ERA5, 120 km: lines are means over {m.sum()} land columns with seasonal snow north of 45° N\n(one pair of ten days: regional weather differs by chance)", ha="left", x=.01); f.savefig(sys.argv[2], dpi=130)  # noqa: E702
