"""towers.py ARM I/N OUT: production's land at flux towers under the measured half-hourly weather of 2005, after the years 2000 to 2004 (a year without data: the first one with data).
Soil and leaf area from production's two surface files at the tower, all of it covered by the tower's plant type; every half hour of 2005 is kept."""
import csv, time  # noqa: E401
from lib import *  # noqa: F401,F403
import pandas as pd  # noqa: E402
from legoesm.land import global_surface_data as gs  # noqa: E402
from legoesm.land.forcing import landbench as lb  # noqa: E402
arm, part, OUT = sys.argv[1:4]; ci, cn = (int(x) for x in part.split("/")); os.makedirs(OUT, exist_ok=True); t0 = time.time()  # noqa: E702
TYPE = {"FI-Hyy": 2, "DE-Tha": 1, "DE-Hai": 7, "BE-Vie": 7, "CH-Dav": 2, "RU-Fyo": 1, "DK-Sor": 7, "CZ-BK1": 1, "NL-Loo": 1, "BE-Bra": 7, "DE-Gri": 13, "IT-MBo": 13, "CH-Cha": 13, "DE-Geb": 15}  # table of run_ec_site.py
WX = {"TA": "TA_F", "VPD": "VPD_F", "PA": "PA_F", "WS": "WS_F", "SW_IN": "SW_IN_F", "LW_IN": "LW_IN_F", "P": "P_F"}
sites = [s for s in TYPE if os.path.exists(f"{D}/towers_in/{s}.npz")]; sites = sites[ci::cn]; n = len(sites)  # noqa: E702
row = {r["site"]: r for r in csv.DictReader(l for l in open(RP + "/docs/landbench/tower_sites.csv") if not l.startswith("#"))}
la, lo, off = (np.array([float(row[s][k]) for s in sites]) for k in ("lat", "lon", "utc_offset_h"))


def weather(slot):
    """17520 half hours of the year ``slot`` (29 February dropped) as the model's forcing, through the repo's own reader of tower weather."""
    x = {v: [] for v in WX}; used = []  # noqa: E702
    for s in sites:
        z = np.load(f"{D}/towers_in/{s}.npz"); ts = z["TIMESTAMP_START"]; ok = (ts // 10**4) % 10**4 != 229; y = ts // 10**8  # noqa: E702
        full = [k for k in range(2000, 2006) if ((y == k) & ok).sum() == 17520 and all(np.isfinite(z[c][(y == k) & ok]).all() for c in WX.values())]
        k = slot if slot in full else min(full); used.append(k); assert slot != 2005 or k == 2005, s  # noqa: E702
        for v, c in WX.items(): x[v].append(z[c][(y == k) & ok].astype(float))  # noqa: E701
    y0 = slot if slot % 4 else slot + 1

    class A:
        def __init__(self, x, units=None): self.x, self.attrs = np.asarray(x), {"units": units}
        def __getitem__(self, k): return self.x[k]

    class G(dict):
        attrs = {"time_convention": lb.TIME_CONVENTION}
    store = G(site=A(sites), lat=A(la), lon=A(lo), utc_offset_h=A(off), time=A(30 * np.arange(17520), f"minutes since {y0}-01-01"), **{v: A(np.maximum(np.stack(a), 0.) if v in ("P", "SW_IN", "WS", "VPD") else np.stack(a), lb.UNITS[v]) for v, a in x.items()})
    lb.zarr = types.SimpleNamespace(open_group=lambda *a, **k: store)
    f, t = lb.tower_forcing("towers", sites, f"{y0}-01-01", 17520, lb.read_co2(RP + "/docs/landbench/co2_global_monthly.csv")); print("weather of", slot, "years used", used, flush=True)  # noqa: E702
    day = jnp.asarray(lb.model_day(t)); return f, jnp.floor(day) + 1., day  # noqa: E702


one = np.eye(17)[[TYPE[s] for s in sites]]; lc, lg = csm.load_clm_surface, gs.load_global_surface_data  # noqa: E702
csm.load_clm_surface = lambda *a, **k: {**lc(*a, **k), "pft_fractions": jnp.asarray(one), "glacier_frac": jnp.zeros(n)}


def covered(*a, **k):
    g = lg(*a, **k); f = jnp.ones_like(g.f_land)  # noqa: E702
    return g._replace(pft_frac=jnp.asarray(np.broadcast_to(one, np.shape(g.pft_frac)), g.pft_frac.dtype), f_land=f, f_lake=0 * f, f_glacier=0 * f)


gs.load_global_surface_data = covered
c, t, own = tile(arm, np.deg2rad(la), np.deg2rad(lo % 360)); cfg = t["cfg"]; run = make_day(1979.5, cfg.soil_grid)  # noqa: E702
print(sites, "leaf area, largest month", np.asarray(own[0].lai_monthly).max(0).round(1), "canopy height", np.asarray(own[0].htop_monthly).max(0).round(1), "roots", None if t["params"].root_depth is None else np.asarray(t["params"].root_depth).round(2), flush=True)
B = 240
f = weather(2000); s = init_multilayer_land_state(n, cfg); s = s._replace(T_soil=jnp.broadcast_to(f[0].T_lowest.mean(0)[:, None], s.T_soil.shape)); s = seed_snow_layers(s, cfg) if cfg.snow_scheme == "layered" else s  # noqa: E702
keep = []
for y in range(2000, 2006):
    f = f if y == 2000 else weather(y)
    for b in range(0, int(os.environ.get("STEPS", 17520)), B):
        s, (o, T, H) = run(s, jax.tree.map(lambda a: a[b:b + B], f), own); assert np.isfinite(np.asarray(o["top"])).all(), (y, b)  # noqa: E702
        if y == 2005: keep.append({**{k: np.asarray(v, np.float32) for k, v in o.items()}, "T": np.asarray(T, np.float32), "heat": np.asarray(H)})  # noqa: E701
    print(f"{y} done {time.time() - t0:.0f} s; snow {np.asarray(s.snow_depth).round(1)}, top soil {np.asarray(s.T_soil[:, 0]).round(1)}", flush=True)
grid = make_soil_grid(cfg.soil_grid)
np.savez(f"{OUT}/{arm}.p{ci:02d}.npz", sites=sites, dz=np.asarray(grid.dz), z=np.asarray(grid.z_node), q_geo=float(cfg.thermal.Q_geothermal), rain=np.asarray(f[0].precip_total, np.float32), sw=np.asarray(f[0].sw_down, np.float32), **{k: np.concatenate([x[k] for x in keep]) for k in keep[0]})
print(f"TOWERS_DONE {time.time() - t0:.0f} s", flush=True)
