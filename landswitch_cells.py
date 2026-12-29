"""cells.py ARM I/N OUT: global stability test. 1000 pure land cells of production's mesh under CAM6's own hourly weather of 1979: from production's start file on 1 January
30 days of spin-up, then 10 days recorded; from arm A's state on 1 June 30 days, then 1 to 10 July recorded.  JUNE=folder with arm A's June state (arm A itself runs through and writes it)."""
import time  # noqa: E401
from lib import *  # noqa: F401,F403
from legoesm.core.coupling_fields import AtmToSurface  # noqa: E402
from legoesm.core.solar import cos_zenith_angle  # noqa: E402
from legoesm.driver.orbit import experiment_orbit  # noqa: E402
from legoesm.land.restart import HYDRAULICS_SOURCE_CLM_MAP, convert_ic_soil_water, load_land_restart, merge_land_restart_into_template, soil_hydraulics_stamp  # noqa: E402
from legoesm.thermo import moist_air_density  # noqa: E402
arm, part, OUT = sys.argv[1:4]; ci, cn = (int(x) for x in part.split("/")); os.makedirs(OUT, exist_ok=True); PT = f".p{ci:02d}.npz"; t0 = time.time()  # noqa: E702
FO, MONTHS, START_DAY = "/scratch/b/b381103/landyear_forc/", ("01", "02", "03", "04", "05", "06", "07"), np.cumsum([0, 31, 28, 31, 30, 31, 30])
z = np.load(FO + "cells.npz"); mesh = np.load(D + "/mesh6_latlon.npz"); q = np.flatnonzero(z["pure"]); q = q[np.linspace(0, q.size - 1, 1000).round().astype(int)][ci::cn]; idx, pt = z["cell"][q], z["point"][q]; nc = idx.size  # noqa: E702
la, lo = mesh["lat"][idx], mesh["lon"][idx]
c, t, own = tile(arm, la, lo); cfg = t["cfg"]; orb = experiment_orbit(c); run = make_day(1979.5, cfg.soil_grid)  # noqa: E702
print("cells", nc, "of", int(z["pure"].sum()), f"built in {time.time() - t0:.0f} s", flush=True)


def january():
    template = init_multilayer_land_state(nc, cfg); dz = make_soil_grid(cfg.soil_grid).dz  # noqa: E702
    ic, meta = load_land_restart(IC, expected_land_mode="multilayer", expected_ncol=mesh["lat"].size, expected_n_layers=cfg.soil_grid.n_layers, expected_soil_dz=dz, require_soil_dz=True)
    ic, sig = gather_land_columns(ic, jnp.asarray(idx), mesh["lat"].size), meta.get("soil_hydraulics_column_sig")
    s = merge_land_restart_into_template(ic, template); s = seed_snow_layers(s, cfg) if cfg.snow_scheme == "layered" else s  # noqa: E702
    s, conv = convert_ic_soil_water(s, meta, cfg.hydraulics, soil_hydraulics_stamp(cfg.hydraulics.retention_curve, HYDRAULICS_SOURCE_CLM_MAP, t["surfdata_file"]), dz, land_mask=np.ones(nc, bool), file_column_sig=None if sig is None else np.asarray(sig)[idx], path=IC)
    print("start file:", None if conv is None else {k: conv[k] for k in ("converted_columns", "dry_layers", "wet_layers", "pond_columns")}, flush=True); return jax.tree.map(lambda a: jnp.asarray(a, jnp.float64) if hasattr(a, "dtype") and jnp.issubdtype(a.dtype, jnp.floating) else a, s)  # noqa: E702


def weather(day):
    """The 48 half hours of a day of 1979 (0 = 1 January); hourly means moved to the middle of the half hours, rain and radiation held for the hour."""
    m = int(np.searchsorted(START_DAY, day, side="right") - 1); h0 = 24 * (day - START_DAY[m])  # noqa: E702
    get = lambda k, a, b: np.load(f"{FO}1979-{MONTHS[m]}/{k}.npy", mmap_mode="r")[a:b][:, pt].astype(float)  # noqa: E731

    def g(k):
        w = get(k, max(h0 - 1, 0), h0 + 25)
        if h0 == 0: w = np.concatenate([w[:1] if m == 0 else np.load(f"{FO}1979-{MONTHS[m - 1]}/{k}.npy", mmap_mode="r")[-1:][:, pt].astype(float), w])  # noqa: E701
        if w.shape[0] == 25: w = np.concatenate([w, w[-1:]])  # noqa: E701
        return np.stack([.25 * w[:-2] + .75 * w[1:-1], .75 * w[1:-1] + .25 * w[2:]], 1).reshape(48, nc)
    H = lambda k: np.repeat(get(k, h0, h0 + 24), 2, 0)  # noqa: E731
    T, Q, ps = g("TBOT"), g("QBOT"), g("PS"); pl = float(z["hyam"]) * 1e5 + float(z["hybm"]) * ps; o = np.ones_like(T); tm = (np.arange(48) + .5) / 2  # noqa: E702
    mu = np.stack([np.asarray(cos_zenith_angle(jnp.asarray(la), jnp.asarray(lo), day + 1, x, orbit=orb)) for x in tm]).clip(0)
    a = AtmToSurface(z_lowest=constants.R_d * T / constants.g * np.log(ps / pl), sw_down=H("FSDS"), lw_down=H("FLDS"), precip_total=1e3 * H("PRECT"), precip_snow=1e3 * (H("PRECSC") + H("PRECSL")), T_lowest=T, q_lowest=Q, u_lowest=g("UBOT"), v_lowest=g("VBOT"),
                     p_lowest=pl, p_surface=ps, rho_lowest=np.asarray(moist_air_density(jnp.asarray(T), jnp.asarray(pl), jnp.asarray(Q))), cos_zenith=mu, co2_ppmv=o * float(c.co2_ppmv), has_radiation=o, has_precipitation=o)
    return jax.tree.map(jnp.asarray, a), jnp.full(48, float(day + 1)), jnp.asarray(day + tm / 24)


def store(s):
    x = numpy_state(s); w = lambda k: np.zeros(nc) if k not in x else x[k]  # noqa: E731,E702
    return (x["theta_soil"] * np.asarray(make_soil_grid(cfg.soil_grid).dz)).sum(1) * constants.rho_water + w("surface_water") * constants.rho_water + x["snow_depth"] + w("W_canopy") + w("W_canopy_snow")


def go(s, first, last, record=None):
    """Days first .. last - 1; RECORD: name of the window whose steps are kept."""
    keep, mean, wet, w0 = [], [], 0.0, store(s)
    for d in range(first, last):
        x = weather(d); s, (o, _, _) = run(s, x, own); o = {k: np.asarray(v) for k, v in o.items()}  # noqa: E702
        assert np.isfinite(o["top"]).all(); wet = wet + (np.asarray(x[0].precip_total) - o["evap"] - o["runoff"]).sum(0) * 1800.; mean.append({k: v.mean(0) for k, v in o.items()})  # noqa: E702
        if record: keep.append({k: v.astype(np.float32) for k, v in o.items()})  # noqa: E701
        if d == first or d % 10 == 9: print(f"   day {d + 1} {time.time() - t0:.0f} s, H {o['h'].mean():.1f} LE {o['le'].mean():.1f} snow {o['swe'][-1].mean():.1f} fallback {o['fallback'].mean():.1e} held {o['held'].sum():.0f}", flush=True)  # noqa: E701
    rest = np.abs(store(s) - w0 - wet).max(); print(f"days {first + 1} to {last}: water that does not close, largest column {rest:.1e} kg/m2", flush=True)  # noqa: E702
    if record: np.savez(f"{OUT}/{arm}.{record}{PT}", cell=idx, lat=la, lon=lo, water_rest=rest, T0=T0, T_end=np.asarray(s.T_soil), z=np.asarray(make_soil_grid(cfg.soil_grid).z_node), **{k: np.concatenate([x[k] for x in keep]) for k in keep[0]}, **{"spin_" + k: np.stack([x[k] for x in mean]) for k in mean[0]})  # noqa: E701
    return s


s = january()
if "SMOKE" in os.environ: T0 = np.asarray(s.T_soil); go(s, 0, 2, "smoke"); print("CELLS_DONE smoke"); sys.exit()  # noqa: E701,E702
T0 = np.asarray(s.T_soil); s = go(s, 0, 30); s = go(s, 30, 40, "jan"); JUNE = os.environ["JUNE"]; f = f"{JUNE}/june{PT}"  # noqa: E702
if arm == os.environ.get("JUNE_ARM", "A"):
    s = go(s, 40, 151); np.savez(f + ".tmp.npz", cell=idx, **numpy_state(s)); os.replace(f + ".tmp.npz", f)  # noqa: E702
else:
    while not os.path.exists(f): time.sleep(5)  # noqa: E701
    j = np.load(f); assert np.array_equal(j["cell"], idx); s = graft(init_multilayer_land_state(nc, cfg), cfg, {k: j[k] for k in j.files})  # noqa: E702
T0 = np.asarray(s.T_soil); s = go(s, 151, 181); s = go(s, 181, 191, "jul"); print(f"CELLS_DONE {time.time() - t0:.0f} s", flush=True)  # noqa: E702
