"""range.py: daily range of the surface temperature of the pair against hourly ERA5 (full hours of the model, max - min of a UTC day)."""
import sys
sys.argv = ["pair.py", "/work/bb1596/b381103/diffESM/landswitch_jan10/a"]
src = open(__file__.replace("range.py", "pair.py")).read(); exec(src[:src.index("def turns")].replace("__file__", repr(__file__.replace("range.py", "pair.py"))))  # noqa: S102,E702
import netCDF4  # noqa: E402
A, B = load("old"), load("new"); assert (A["cell"] == B["cell"]).all()  # noqa: E702
lat, lon = np.degrees(M["lat"][A["cell"]]), np.degrees(M["lon"][A["cell"]]) % 360
d = netCDF4.Dataset(__file__.replace("range.py", "era5/range235.nc")); q = next(d[x] for x in d.variables if d[x].ndim >= 3); la, lo = d["lat"][:], d["lon"][:]  # noqa: E702
E = np.asarray(q[:10]).reshape(10, la.size, lo.size)[:, [int(np.abs(la - y).argmin()) for y in lat], np.round(lon).astype(int) % 360]
R = {k: np.ptp(x["skin"][1::2].reshape(10, 24, -1), axis=1) for k, x in (("today", A), ("layers", B))}
snow = (A["swe"] > 10).all(0) & (B["swe"] > 10).all(0); ice = A["swe"].max(0) >= 1000  # noqa: E702
for n, m in {"seasonal snow north of 45 N": snow & (lat > 45) & ~ice, "ice sheets": snow & ice, "ice, south": snow & ice & (lat < 0), "ice, north": snow & ice & (lat > 0)}.items():
    print(n, int(m.sum()), "ERA5 %.2f" % E[:, m].mean(), {k: "%.2f, rms of ten-day means over columns %.2f, correlation %.2f" % (r[:, m].mean(), np.sqrt(((r - E)[:, m].mean(0) ** 2).mean()), np.corrcoef(r[:, m].mean(0), E[:, m].mean(0))[0, 1]) for k, r in R.items()})
ns = (A["swe"] < .1).all(0) & (B["swe"] < .1).all(0)
for k, x in (("today", A), ("layers", B)): print(k, "largest open water of one step", abs(x["open_water"]).max(), "| no snow: unsolved", int(x["fallback"][:, ns].sum()), "2 m %.3f h %.2f le %.2f rn %.2f" % tuple(np.nanmean(x[v][:, ns]) for v in ("t2m", "h", "le", "rn")))  # noqa: E701
