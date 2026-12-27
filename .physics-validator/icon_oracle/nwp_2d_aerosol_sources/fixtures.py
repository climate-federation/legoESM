"""Synthetic inputs for the ICON 2-D aerosol source oracle, and an arm census (numpy only).

``make(name, c)`` returns the inputs of one case; ``c`` holds ICON's constants (from the oracle library).  One row per
column (or point, or mesh cell), level 0 = model top.  Species order of ``aerosol``: sea salt, organics, black
carbon, sulphate, dust.  Everything is synthetic and seeded; no data file.

``mirror(name, fx, c, census)`` repeats the arithmetic in numpy.  It is NOT an oracle: it counts how many values
fall on either side of each MIN / MAX / MERGE comparison (gcov cannot see them), and its result must agree with the
compiled one to 1e-12 of the largest value of each output, NaN where ICON has NaN (vote Q8).
"""
import numpy as np

NAN = float("nan")
GLC2000 = (11, 12, 13, 19, 14)       # evergreen shrub, shrub, grass, bare soil, sparse (mo_ext_data_init.f90:589-593)
GLOBCOVER = (12, 13, 14, 20, 15)     # mo_ext_data_init.f90:620-624
DZSOIL1 = 0.01                       # m, upper soil layer (mo_lnd_nwp_nml: zml_soil(1) = 0.005 m)
# time step [s] and convective area fraction of the driver cases: two pairs, so that neither can be hidden in a port
STEP = {"anthro_fire1": (150.0, 0.2), "dust2d_edges": (900.0, 0.17), "seas_edges": (900.0, 0.17)}
SEASONS = {"": (2023, 3, 1, 0, 0, 0, 0), "dec": (2024, 12, 20, 18, 30, 0, 0)}
CASES = ("tables", "dust_random", "dust_edges", "ssa_random", "ssa_edges", "so4_random", "so4_onelevel", "so4_edges",
         "scalars", "rel_hum", "time_weights", "anthro_fire0", "anthro_fire1", "anthro_fire2", "anthro_fire2dec", "anthro_off",
         "anthro_edges", "anthro_nan_probe", "dust2d_random", "dust2d_edges", "dust2d_nan_probe", "seas_random", "seas_edges",
         "seas_nan_probe", "diffusion_111", "diffusion_100", "diffusion_010", "diffusion_001", "diffusion_000",
         "diffusion_nan_probe", "diffusion_nan_probe_010", "diffusion_memory")


def step(name):
    dtime, rcucov = STEP.get(name, (360.0, 0.05))
    return dict(dtime=np.float64(dtime), rcucov=np.float64(rcucov))


def seed(name):
    return np.random.default_rng(1000 + CASES.index(name))


# ---------------------------------------------------------------- points
def land_points(rng, n):
    """One land tile per row: soil, snow, cover, wind.  Three quarters of the points can emit dust."""
    emits = rng.random(n) < 0.75
    return dict(
        soiltyp=np.where(emits, rng.integers(3, 8, n), rng.integers(0, 10, n)).astype(np.int32),
        lc_class=np.where(emits, rng.choice([13, 15, 20], n), rng.integers(1, 24, n)).astype(np.int32),
        w_so=np.minimum(4e-3, 2e-4 * rng.lognormal(0.0, 1.0, n)),
        w_so_ice=np.where(rng.random(n) < 0.2, 1e-4 * rng.random(n), 0.0),
        h_snow=np.where(rng.random(n) < 0.3, rng.uniform(0.0, 0.08, n), 0.0),
        plcov=np.where(rng.random(n) < 0.3, rng.uniform(0.0, 0.9, n), rng.uniform(0.0, 0.1, n)),
        tcm=1.5e-3 * rng.lognormal(0.0, 0.8, n))


def dust_random():
    rng = seed("dust_random")
    n = 512
    fx = land_points(rng, n)
    fx.update(dzsoil=np.full(n, DZSOIL1), rho_a=rng.uniform(0.7, 1.4, n), u=rng.normal(0.0, 10.0, n), v=rng.normal(0.0, 10.0, n),
              i_lc=np.array(GLOBCOVER, dtype=np.int32))
    return fx


def threshold(point, c):
    """ustart of one loam, bare-soil point, from the mirror."""
    return float(Mirror(c, {}).dust({k: np.float64(v) for k, v in point.items()}, 1.0, 0.125)["ustart"])


def dust_edges(c):
    base = dict(soiltyp=5, lc_class=20, w_so=2e-4, w_so_ice=0.0, h_snow=0.0, plcov=0.05, tcm=2e-3, dzsoil=DZSOIL1, rho_a=1.2,
                u=12.0, v=5.0)
    wgravt = 14.0 * 0.125 * 0.125 + 17.0 * 0.125                       # loam, in percent
    plan = [("base", {})]
    plan += [(f"soiltyp {s}", dict(soiltyp=s)) for s in range(10)]
    plan += [(f"lc_class {k}", dict(lc_class=k)) for k in (1, 12, 13, 14, 15, 20, 21, 23)]
    plan += [("dry", dict(w_so=0.0)), ("wgrav = wgravt", dict(w_so=wgravt * DZSOIL1 / 150.0)),
             ("wgrav just above", dict(w_so=wgravt * DZSOIL1 / 150.0 * (1 + 1e-9))), ("saturated", dict(w_so=4e-3)),
             ("frozen", dict(w_so=1e-3, w_so_ice=1e-3)), ("thick layer", dict(dzsoil=0.05)),
             ("snow 1 cm", dict(h_snow=0.01)), ("snow 5 cm", dict(h_snow=0.05)), ("snow 4.9999 cm", dict(h_snow=0.049999)),
             ("snow 1 m", dict(h_snow=1.0)),
             ("no plants", dict(plcov=0.0)), ("plcov 0.9", dict(plcov=0.9, u=60.0))]
    plan += [(f"plcov {p}", dict(plcov=p)) for p in (0.995, 0.9966, 0.9967, 0.9968, 1.0, 1.01)]
    plan += [("plcov 0.9967 calm", dict(plcov=0.9967, u=0.0, v=0.0)),
             ("calm", dict(u=0.0, v=0.0)), ("tcm 0", dict(tcm=0.0)), ("tcm at floor", dict(tcm=5e-4, u=20.0)),
             ("tcm below floor", dict(tcm=4e-4, u=20.0)), ("tcm above floor", dict(tcm=6e-4, u=20.0)),
             ("storm", dict(u=45.0, v=30.0, tcm=5e-3)), ("thin air", dict(rho_a=0.5)), ("dense air", dict(rho_a=1.6))]
    # wind one part in 1e9 below and above the threshold: ustar = sqrt(tcm) |u| = ustart of the base column with v = 0
    ustart = threshold(base, c)
    plan += [(f"ustar = ustart (1{d:+.0e})", dict(v=0.0, u=ustart / np.sqrt(base["tcm"]) * (1.0 + d))) for d in (-1e-9, 1e-9)]
    plan += [(f"nan:{k}", {k: NAN}) for k in ("w_so", "w_so_ice", "h_snow", "plcov", "tcm", "rho_a", "u", "v")]
    fx = {k: np.array([o.get(k, b) for _, o in plan], dtype=np.int32 if k in ("soiltyp", "lc_class") else np.float64)
          for k, b in base.items()}
    fx.update(i_lc=np.array(GLOBCOVER, dtype=np.int32), label=np.array([s for s, _ in plan]))
    return fx


def ssa(name):
    rng = seed(name)
    if name == "ssa_random":
        return dict(sst=rng.uniform(271.0, 306.0, 256), sp_10m=rng.weibull(2.0, 256) * 9.0)
    sst, wind = np.meshgrid([271.35, 273.15, 288.15, 303.15, 313.15], [0.0, 1e-3, 1.0, 10.0, 60.0])
    sst, wind = np.append(sst.ravel(), [NAN, 290.0]), np.append(wind.ravel(), [10.0, NAN])
    return dict(sst=sst, sp_10m=wind)


def so4(name):
    rng = seed(name)
    if name == "so4_edges":
        plan = [("base", {})] + [(f"aod {a!r}", dict(aod=a)) for a in (0.0, 0.5, 0.5 + 1e-9, 0.5 - 1e-9, 0.7, 1.0, 1.2, 1.5, 3.0, -0.01)]
        plan += [("T 243 K, saturated", dict(t=243.0, rh=1.0)), ("warm, dry", dict(t=310.0, rh=0.0)),
                 ("T 200 K", dict(t=200.0, rh=1.0)), ("night", dict(mu=-1e-9)), ("mu 0", dict(mu=0.0)), ("mu 1", dict(mu=1.0)),
                 ("mu -0.5", dict(mu=-0.5)), ("nan:aod", dict(aod=NAN)), ("nan:temp(first)", dict(first=NAN)),
                 ("nan:temp(last)", dict(last=NAN)), ("nan:relhum", dict(rh=NAN)), ("nan:cosmu0", dict(mu=NAN)),
                 ("nan:temp(first), aod -0.01", dict(first=NAN, aod=-0.01))]
        get = lambda k, d: np.array([o.get(k, d) for _, o in plan], dtype=np.float64)  # noqa: E731
        temp = get("t", 250.0)[:, None] + np.array([-9.0, 0.5, 0.0, 1.0, 9.0])
        temp[:, 1] += get("first", 0.0)
        temp[:, 3] += get("last", 0.0)
        return dict(temp=temp, relhum=np.repeat(get("rh", 0.8)[:, None], 5, axis=1), cosmu0=get("mu", 0.8), aod_so4=get("aod", 0.05),
                    kstart=np.int32(2), kend=np.int32(4), label=np.array([s for s, _ in plan]))
    n, nlev = (128, 20) if name == "so4_random" else (32, 8)
    k = (14, 18) if name == "so4_random" else (6, 6)
    t0 = rng.uniform(210.0, 300.0, n)
    return dict(temp=t0[:, None] + 6.0 * np.arange(nlev) / nlev + rng.normal(0.0, 2.0, (n, nlev)),
                relhum=rng.uniform(0.02, 1.1, (n, nlev)), cosmu0=np.where(rng.random(n) < 0.2, -1e-9, rng.uniform(0.05, 1.0, n)),
                aod_so4=rng.choice([0.05, 0.2, 0.5, 1.0], n) * rng.lognormal(0.0, 0.5, n), kstart=np.int32(k[0]), kend=np.int32(k[1]))


def scalars():
    rng = seed("scalars")
    v = 1e-11 * rng.lognormal(0.0, 1.5, (3, 64))
    x = rng.uniform(-0.52, 0.52, 64)
    x[:3], v[:, 3] = (0.0, -0.5, 0.5), 0.0
    return dict(x=x, val_pre=v[0], val_cur=v[1], val_post=v[2], scale_fac=rng.choice([3.0e4, 2.0e3], 64))


def rel_hum():
    rng = seed("rel_hum")
    p = rng.uniform(2e4, 1.05e5, 64)
    qv = 10.0 ** rng.uniform(-6.0, -1.7, 64)
    qv[0] = 0.0
    return dict(temp=rng.uniform(200.0, 315.0, 64), qv=qv, exner=(p / 1e5) ** 0.2857)


# ---------------------------------------------------------------- dates (vote Q3)
def month_lengths(calendar, year):
    if calendar == 3:
        return [30] * 12
    leap = calendar == 1 and (year % 4 == 0 and year % 100 != 0 or year % 400 == 0)
    return [31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def time_weights():
    """mtime calendars 1 = Gregorian, 2 = 365 days, 3 = 360 days: every day at 00:00, and instants around midnight of
    the 14th to 16th of the four mid-season months, of the season changes and of the turn of the year."""
    rows = []
    for calendar, year in ((1, 2023), (1, 2024), (1, 1900), (2, 2024), (3, 2024)):
        lengths = month_lengths(calendar, year)
        if year != 1900:
            rows += [(calendar, year, m, d, 0, 0, 0, 0) for m in range(1, 13) for d in range(1, lengths[m - 1] + 1)]
        clocks = ((0, 0, 0, 1), (0, 0, 1, 0), (12, 0, 0, 0), (23, 59, 59, 999))
        days = [(m, d) for m in (1, 4, 7, 10) for d in (14, 15, 16)]
        days += [(m, d) for m in (3, 6, 9, 12) for d in (1, lengths[m - 1])] + [(2, lengths[1]), (1, 1)]
        rows += [(calendar, year, m, d, *t) for m, d in days for t in clocks]
    a = np.array(rows, dtype=np.int32)
    return dict(calendar=a[:, 0], date=a[:, 1:])


# ---------------------------------------------------------------- the three drivers
def rain(rng, n):
    r = np.where(rng.random((4, n)) < 0.5, 0.0, 3e-4 * rng.lognormal(0.0, 1.5, (4, n)))
    r[:, :4] = 0.0
    r[0, 4:10] = 0.02                                  # washes out more than there is: the floor decides
    return dict(zip(("rr_gsp", "sr_gsp", "rr_con", "sr_con"), r))


def anthro(name, c):
    rng = seed(name)
    fire = {"anthro_fire0": 0, "anthro_fire1": 1, "anthro_fire2": 2, "anthro_fire2dec": 2, "anthro_off": 1, "anthro_edges": 2,
            "anthro_nan_probe": 2}[name]
    fields = ("aercl_or", "aercl_bc", "aercl_su", "emi_bc", "emi_oc", "emi_so2", "emi_nh3", "emi_nox", "bcfire", "ocfire", "so2fire")
    n, nlev = {"anthro_edges": 12, "anthro_nan_probe": 26, "anthro_off": 16}.get(name, 96), 20
    x = (np.arange(nlev) + 0.5) / nlev
    p = (3e3 + (rng.uniform(6e4, 1.03e5, n)[:, None] - 3e3) * x)
    temp = np.maximum(200.0, rng.uniform(225.0, 310.0, n)[:, None] * (p / p[:, -1:]) ** 0.19)
    fx = dict(temp=temp, exner=(p / c["p0ref"]) ** (c["rd"] / c["cpd"]), qv=10.0 ** rng.uniform(-6.0, -1.8, (n, nlev)),
              cosmu0=np.where(rng.random(n) < 0.3, -1e-9, rng.uniform(0.05, 1.0, n)), **rain(rng, n))
    scale = dict(aercl_or=0.1, aercl_bc=0.02, aercl_su=0.1, emi_bc=2e-12, emi_oc=3e-11, emi_so2=5e-11, emi_nh3=5e-11, emi_nox=5e-11,
                 bcfire=1e-12, ocfire=1e-11, so2fire=1e-12)
    for k in fields:
        fx[k] = scale[k] * rng.lognormal(0.0, 1.2, n)
        if k.startswith(("emi", "bcf", "ocf", "so2")):
            fx[k][rng.random(n) < 0.2] = 0.0
    for k in ("bcfire", "ocfire", "so2fire"):
        fx[f"{k}_clim"] = scale[k] * rng.lognormal(0.0, 1.5, (n, 4))
    aerosol = np.array([0.05, 0.1, 0.02, 0.1, 0.2]) * rng.lognormal(0.0, 1.0, (n, 5))
    fx.update(llsm=rng.random(n) < 0.6, aerosol=aerosol, **step(name),
              i2daero_anthro=np.int32(name != "anthro_off"), i2daero_fire=np.int32(fire), calendar=np.int32(1),
              date=np.array(SEASONS["dec" if name.endswith("dec") else ""], dtype=np.int32), kstart=np.int32(13 if name == "anthro_fire1" else 15),
              kend=np.int32(17 if name == "anthro_fire1" else 18))
    if name == "anthro_edges":
        fx["label"] = np.array(["land mask off", "zero aerosol", "zero climatology", "emi at the caps", "emi zero", "fire climatology constant",
                                "fire climatology negative", "aerosol negative", "so4 0.5", "so4 1.2", "floor: no aerosol, no source",
                                "long washout"])
        for k in fields[3:]:
            fx[k][:] = 0.0
        for k in ("bcfire_clim", "ocfire_clim", "so2fire_clim"):
            fx[k][:] = 0.0
        fx["llsm"][:] = True
        fx["cosmu0"][:] = 0.3
        fx["llsm"][0] = False
        fx["aerosol"][1] = 0.0
        for k in ("aercl_or", "aercl_bc", "aercl_su"):
            fx[k][2] = 0.0
        fx["emi_bc"][3], fx["emi_oc"][3] = 1e-9, 5e-11
        for k in ("emi_so2", "emi_nh3", "emi_nox"):
            fx[k][3] = 1e-10
        for k in ("bcfire_clim", "ocfire_clim", "so2fire_clim"):
            fx[k][5] = 1e-11
            fx[k][6] = (0.0, 0.0, 9e-11, 0.0)            # 1 March: x = -46/90 between seasons 1, 2, 3
        fx["aerosol"][7] = -0.01
        fx["aerosol"][8, 3], fx["aerosol"][9, 3] = 0.5, 1.2
        fx["aerosol"][10], fx["llsm"][10], fx["cosmu0"][10] = 0.0, False, 0.0
        for k in ("rr_gsp", "sr_gsp", "rr_con", "sr_con"):
            fx[k][:] = 0.0
            fx[k][11] = 0.05
    if name == "anthro_nan_probe":
        label = ["base"]
        for i, k in enumerate(("exner(first)", "exner(last)", "temp(first)", "qv(last)", "temp(above)", "cosmu0", "rr_gsp", "sr_gsp", "rr_con",
                               "sr_con") + fields[:8] + ("bcfire", "bcfire_clim(pre)", "ocfire_clim(cur)", "so2fire_clim(post)",
                                                          "aerosol(organics)", "aerosol(bc)", "aerosol(so4)"), start=1):
            key, where = (k.rstrip(")").split("(") + [None])[:2]
            slot = {None: (), "first": (14,), "last": (17,), "above": (13,), "pre": (0,), "cur": (1,), "post": (2,), "organics": (1,), "bc": (2,),
                    "so4": (3,)}[where]
            fx[key][(i, *slot)] = NAN
            if key.startswith("aercl"):                    # a sea point: ICON multiplies the climatology by 0 there
                fx["llsm"][i] = False
            label.append(f"nan:{k}")
        fx["label"] = np.array(label)
    return fx


def dust2d(name, c):
    rng = seed(name)
    n, nt = {"dust2d_edges": 8, "dust2d_nan_probe": 9}.get(name, 96), 3
    tiles = [land_points(rng, n) for _ in range(nt)]
    fx = {f"{k}_t": np.stack([t[k] for t in tiles], axis=1) for k in ("lc_class", "w_so", "w_so_ice", "h_snow", "plcov", "tcm")}
    fx.update(soiltype=tiles[0]["soiltyp"], rho=rng.uniform(0.8, 1.35, n), u=rng.normal(0.0, 12.0, n), v=rng.normal(0.0, 12.0, n),
              aercl_du=0.1 * rng.lognormal(0.0, 1.2, n), aerosol=np.array([0.05, 0.1, 0.02, 0.1, 0.2]) * rng.lognormal(0.0, 1.2, (n, 5)),
              **step(name), dzsoil=np.float64(DZSOIL1), i_lc=np.array(GLOBCOVER, dtype=np.int32), **rain(rng, n))
    land = np.where(rng.random(n) < 0.3, 0.0, np.where(rng.random(n) < 0.5, 1.0, rng.random(n)))
    share = rng.dirichlet(np.ones(nt), n)
    has = rng.random((n, nt)) < 0.7
    share = np.where(has, share, 0.0) / np.maximum(1e-300, np.where(has, share, 0.0).sum(axis=1, keepdims=True))
    fx.update(tile_mask=has & (land[:, None] > 0.0), frac_t=share * land[:, None])
    if name != "dust2d_random":                           # tile 3 empty everywhere: ICON skips it
        for k in ("lc_class_t", "w_so_t", "w_so_ice_t", "h_snow_t", "plcov_t", "tcm_t"):
            fx[k][:, :2] = {"lc_class_t": 20, "w_so_t": 1e-4, "w_so_ice_t": 0.0, "h_snow_t": 0.0, "plcov_t": 0.02, "tcm_t": 2e-3}[k]
        fx.update(soiltype=np.full(n, 5, dtype=np.int32), u=np.full(n, 14.0), v=np.zeros(n), rho=np.full(n, 1.2), frac_t=np.tile([0.6, 0.4, 0.0], (n, 1)),
                  tile_mask=np.tile([True, True, False], (n, 1)), aerosol=np.full((n, 5), 0.2), aercl_du=np.full(n, 0.1))
        for k in ("rr_gsp", "sr_gsp", "rr_con", "sr_con"):
            fx[k] = np.full(n, 1e-4)
    if name == "dust2d_edges":
        fx.update(i_lc=np.array(GLC2000, dtype=np.int32), dzsoil=np.float64(0.02))
        fx["lc_class_t"][:, :2] = GLC2000[3]
        fx["label"] = np.array(["base", "no land tile", "one tile", "zero aerosol, calm", "aerosol negative", "all washed out", "plcov 0.9968 on tile 2",
                                "aerosol on the floor"])
        fx["tile_mask"][1] = False
        fx["tile_mask"][2, 0] = False
        fx["aerosol"][3], fx["u"][3] = 0.0, 0.0
        fx["aerosol"][4] = -0.3
        fx["rr_gsp"][5] = 0.1
        fx["plcov_t"][6, 1] = 0.9968
        fx["aerosol"][7], fx["u"][7] = 0.0025, 0.0
        for k in ("rr_gsp", "sr_gsp", "rr_con", "sr_con"):
            fx[k][7] = 0.0
    if name == "dust2d_nan_probe":
        fx["label"] = np.array(["base", "nan:aerosol(dust)", "nan:rr_gsp", "nan:aercl_du", "nan:frac_t(tile 1)", "nan:w_so_t(tile 1)", "nan:u", "nan:rho",
                                "nan:aerosol(sea salt)"])
        fx["aerosol"][1, 4] = fx["rr_gsp"][2] = fx["aercl_du"][3] = fx["frac_t"][4, 0] = fx["w_so_t"][5, 0] = NAN
        fx["u"][6] = fx["rho"][7] = fx["aerosol"][8, 0] = NAN
    return fx


def seas(name):
    rng = seed(name)
    n = {"seas_edges": 8, "seas_nan_probe": 8}.get(name, 96)
    water = np.where(rng.random(n) < 0.3, 0.0, np.where(rng.random(n) < 0.6, 1.0, rng.random(n)))
    fx = dict(sp_10m=rng.weibull(2.0, n) * 9.0, t_seasfc=rng.uniform(271.0, 306.0, n), aercl_ss=0.05 * rng.lognormal(0.0, 1.0, n), frac_water=water,
              open_water=water > 0.0, llsm=water < 0.5, aerosol=np.array([0.05, 0.1, 0.02, 0.1, 0.2]) * rng.lognormal(0.0, 1.2, (n, 5)),
              **step(name), **rain(rng, n))
    if name == "seas_random":
        return fx
    fx.update(sp_10m=np.full(n, 12.0), t_seasfc=np.full(n, 290.0), aercl_ss=np.full(n, 0.06), frac_water=np.ones(n), open_water=np.ones(n, dtype=bool),
              llsm=np.zeros(n, dtype=bool), aerosol=np.full((n, 5), 0.05))
    for k in ("rr_gsp", "sr_gsp", "rr_con", "sr_con"):
        fx[k] = np.full(n, 1e-4)
    if name == "seas_edges":
        fx["label"] = np.array(["base", "land", "coast: land mask and open water", "sea without open water", "calm", "zero aerosol", "all washed out",
                                "aerosol negative"])
        fx["open_water"][[1, 3]], fx["frac_water"][[1, 3]], fx["llsm"][[1, 2]], fx["frac_water"][2] = False, 0.0, True, 0.3
        fx["sp_10m"][4], fx["aerosol"][5], fx["rr_gsp"][6], fx["aerosol"][7] = 0.0, 0.0, 0.1, -0.2
    else:
        fx["label"] = np.array(["base", "nan:aerosol(sea salt)", "nan:sr_con", "nan:aercl_ss", "nan:sp_10m", "nan:t_seasfc", "nan:frac_water",
                                "nan:aerosol(dust)"])
        fx["aerosol"][1, 0] = fx["sr_con"][2] = fx["aercl_ss"][3] = fx["sp_10m"][4] = fx["t_seasfc"][5] = NAN
        fx["frac_water"][6] = fx["aerosol"][7, 4] = NAN
    return fx


# ---------------------------------------------------------------- diffusion on a doubly periodic mesh of triangles
def mesh(rng, nx=8, ny=6):
    """nx x ny parallelograms of two triangles.  Row of geofac_n2s = ICON's (centre, three neighbours): sqrt(3)/area on
    an equilateral mesh, here perturbed by +-20 %; every 12th cell gets 30 times that, so that the clip at zero acts."""
    cell = lambda i, j, s: 2 * ((j % ny) * nx + i % nx) + s  # noqa: E731
    nb = np.empty((2 * nx * ny, 3), dtype=np.int32)
    for j in range(ny):
        for i in range(nx):
            nb[cell(i, j, 0)] = cell(i, j, 1), cell(i - 1, j, 1), cell(i, j - 1, 1)
            nb[cell(i, j, 1)] = cell(i, j, 0), cell(i + 1, j, 0), cell(i, j + 1, 0)
    n = nb.shape[0]
    area = 1e8 * rng.uniform(0.8, 1.2, n)
    w = np.sqrt(3.0) / area[:, None] * rng.uniform(0.8, 1.2, (n, 3))
    w[::12] *= 30.0
    return dict(neighbor=nb, area=area, geofac_n2s=np.column_stack([-(w[:, 0] + w[:, 1] + w[:, 2]), w]))


def diffusion(name):
    rng = seed("diffusion_111" if name == "diffusion_memory" else name)
    fx = mesh(rng)
    n = fx["area"].size
    fx["aerosol"] = np.array([0.05, 0.1, 0.02, 0.1, 0.2]) * rng.lognormal(0.0, 1.2, (n, 5))
    fx["aerosol"][5] = -0.001                              # negative and zero input; MAX(0, ...) also acts with the switch off
    fx["aerosol"][7] = 0.0
    on = {"nan_probe": "111", "memory": "000"}.get(name.split("_", 1)[1], name[-3:])     # ICON multiplies by 0 what is off
    fx.update({f"i2daero_{s}": np.int32(on[i]) for i, s in enumerate(("dust", "seas", "anthro"))})
    if "nan_probe" in name:
        fx["aerosol"][20, 0] = fx["aerosol"][40, 4] = fx["geofac_n2s"][60, 2] = fx["area"][80] = NAN
    return fx


def make(name, c):
    if name == "tables":
        return dict(i_lc_glc2000=np.array(GLC2000, dtype=np.int32), i_lc_globcover=np.array(GLOBCOVER, dtype=np.int32))
    if name in ("dust_random", "scalars", "rel_hum", "time_weights"):
        return globals()[name]()
    if name == "dust_edges":
        return dust_edges(c)
    family = name.split("_")[0]
    return {"ssa": ssa, "so4": so4, "seas": seas, "diffusion": diffusion}[family](name) if family in ("ssa", "so4", "seas", "diffusion") else \
        {"anthro": anthro, "dust2d": dust2d}[family](name, c)


# ---------------------------------------------------------------- numpy mirror and arm census
SITES = ("dust wgrav vs wgravt", "dust snow factor vs 0", "dust tcm vs 5e-4", "dust flux vs 0 (emitting soil and cover)",
         "so4 ccrit vs minimum above", "so4 (2a-1)^2 vs 1", "so4 ccrit factor vs 1", "so4 target vs aod",
         "anthro land mask", "anthro emi_oc vs cap", "anthro emi_so2 vs cap", "anthro emi_nh3 vs cap", "anthro emi_nox vs cap",
         "anthro fire climatology bc vs 0", "anthro fire climatology oc vs 0", "anthro fire climatology so2 vs 0",
         "anthro organics vs floor", "anthro bc vs floor", "anthro so4 vs floor", "dust driver tile mask", "dust driver aod vs floor",
         "seas land mask", "seas open water", "seas aod vs floor", "diffusion sea salt vs 0", "diffusion organics vs 0",
         "diffusion bc vs 0", "diffusion so4 vs 0", "diffusion dust vs 0")
UNREACHABLE = ("so4 (2a-1)^2 vs 0", "so4 ccrit factor vs 0")   # below 0 only by round-off / never (vote Q8)


def missing(census):
    """Sites one side of which no finite fixture value reaches."""
    return [s for s in SITES if min(census.get(s, (0, 0, 0))[::2]) == 0]


def fmax(a, b):
    """The machine's maxsd: a if a > b, else b; so b if either is NaN.  Which Fortran argument is a and which is b differs
    per call site in the -O0 objects (RULES.md, rule S2; banked/minmax_sites.txt); the calls below follow the objects."""
    return np.where(np.greater(a, b), a, b)


def fmin(a, b):
    return np.where(np.less(a, b), a, b)


class Mirror:
    def __init__(self, c, census):
        self.c, self.census = c, census

    def side(self, site, a, b, where=True):
        assert site in SITES + UNREACHABLE, site
        n = self.census.setdefault(site, [0, 0, 0])
        for i, m in enumerate((np.less(a, b), np.equal(a, b), np.greater(a, b))):
            n[i] += int(np.count_nonzero(m & where))

    def dust(self, f, f_bare, f_clay, where=True):
        c = self.c
        wgrav = 150.0 * ((f["w_so"] + 9.0 * f["w_so_ice"]) / f["dzsoil"])
        wgravt = 14.0 * f_clay * f_clay + 17.0 * f_clay
        self.side("dust wgrav vs wgravt", wgrav, wgravt, where)
        snow = -20.0 * f["h_snow"] + 1.0
        self.side("dust snow factor vs 0", snow, 0.0, where)
        snow = fmax(0.0, snow)
        f_eta = np.sqrt(1.0 + 1.21 * fmax(wgrav - wgravt, 0.0) ** 0.68)
        lam = -0.35 * np.log(1.0 - f["plcov"])
        f_z0 = np.sqrt((1.0 - 0.5 * lam) * (1.0 + 45.0 * lam))
        self.side("dust tcm vs 5e-4", f["tcm"], 5e-4, where)
        ustar = np.sqrt(fmax(f["tcm"], 5e-4) * (f["u"] ** 2 + f["v"] ** 2))
        ustart = f_eta * f_z0 * np.sqrt(0.0123 * (2650.0 * c["grav"] * 75e-6 + 3e-4 / 75e-6) / f["rho_a"])
        ust = ustart * np.sqrt(f["rho_a"] / 1.225)
        frac = (ust - 0.16) / 0.16
        flux = 3.9e-5 * np.exp(-2.3 * frac) * f_bare * f_clay * f["rho_a"] * (ustar ** 2 - ustart ** 2) / ust * (ustar / ustart) ** (1.7 * frac)
        self.side("dust flux vs 0 (emitting soil and cover)", flux, 0.0, where & (f_bare * f_clay > 0.0))
        mflux = fmax(0.0, flux)
        out = dict(wgrav=wgrav, h_snow_fac=snow, f_eta=f_eta, f_z0=f_z0, ustar=ustar, ustart=ustart, mflux=mflux, aod_mflux=225.0 * mflux,
                   dust_flux=mflux * snow)
        out["aod_flux"] = out["aod_flux_alone"] = 225.0 * out["dust_flux"]
        return out

    def ssa(self, sst, wind):
        t = sst - self.c["tmelt"]
        weight = 0.3 + 0.1 * t - 0.0076 * t ** 2 + 0.00021 * t ** 3
        aod = 1.0438704354309787e-10 * wind ** 3.5 + 6.225149737200363e-13 * wind ** 3
        return dict(aod_flux=1.75 * weight * aod, temp_wgt=weight, ssa_aod=aod)

    def so4(self, temp, relhum, mu, aod, kstart, kend):
        ccrit = 0.16 * np.exp(0.1 * temp - 3.5 * relhum - 27.7)
        ref = 0.16 * np.exp(0.1 * 243.0 - 3.5 - 27.7)
        low = ccrit[:, kstart - 1]
        for k in range(kstart, kend):
            self.side("so4 ccrit vs minimum above", ccrit[:, k], low)
            low = fmin(ccrit[:, k], low)
        poly = 4.0 * aod * (aod - 1.0) + 1.0
        self.side("so4 (2a-1)^2 vs 0", poly, 0.0)
        self.side("so4 (2a-1)^2 vs 1", poly, 1.0)
        fac = 2.0 * ref / (ref + low)
        self.side("so4 ccrit factor vs 0", fac, 0.0)
        self.side("so4 ccrit factor vs 1", fac, 1.0)
        target = 1.5 * fmin(1.0, fmax(0.0, poly)) * fmin(1.0, fmax(fac, 0.0)) * mu ** 4
        self.side("so4 target vs aod", target, aod)
        return fmax(target, aod), ccrit


def season_weights(calendar, date):
    """get_time_weights: (previous, current, next) season and days since mid-season / 90, whole days towards zero.

    ICON takes the day count from mtime's timedelta (months + days) of the difference.  mtime makes the months with one
    month length and turns them back into days with another (mtime_timedelta.c:642-880, 390-560), so beyond one month
    the count is off by the difference of the two: before mid-season it takes the length of the base month and
    returns that of the month before it; after mid-season, in the 365- and 360-day calendars only, the reverse."""
    y, m, d, *clock = (int(v) for v in date)
    cur, start = m // 3 + 1, (m // 3) * 3 + 1
    y0 = y
    if start > 12:
        start, cur, y0 = 1, 1, y + 1
    day = lambda yy, mm, dd: sum(sum(month_lengths(calendar, k)) for k in range(1899, yy)) + sum(month_lengths(calendar, yy)[:mm - 1]) + dd  # noqa: E731
    ms = ((clock[0] * 60 + clock[1]) * 60 + clock[2]) * 1000 + clock[3]
    diff = (day(y, m, d) - day(y0, start, 15)) * 86400000 + ms
    whole, base = abs(diff) // 86400000, month_lengths(calendar, y0)[start - 1]
    prior = month_lengths(calendar, y0 - (start == 1))[start - 2]
    if diff < 0 and whole >= base:
        whole += prior - base
    if diff > 0 and calendar != 1 and whole >= prior:
        whole += base - prior
    return (4 if cur == 1 else cur - 1, cur, 1 if cur == 4 else cur + 1), (whole if diff >= 0 else -whole) / 90.0


def mirror(name, fx, c, census):
    m, family = Mirror(c, census), name.split("_")[0]
    aerosol = np.array(fx["aerosol"]) if "aerosol" in fx else None
    if name == "tables":
        out = {}
        for key in ("glc2000", "globcover"):
            bare = np.zeros(23)
            _, shrub, _, soil, sparse = fx[f"i_lc_{key}"]
            bare[shrub - 1], bare[soil - 1], bare[sparse - 1] = 0.25, 1.0, 0.5
            out[f"f_bare_{key}"] = bare
        out["f_clay"] = np.array([0.0, 0.0, 0.0, 0.075, 0.10, 0.125, 0.275, 0.40, 0.0, 0.0])
        return out
    bare, _, clay = mirror("tables", {f"i_lc_{k}": fx.get("i_lc", np.array(GLOBCOVER)) for k in ("glc2000", "globcover")}, c, {}).values()
    if family == "dust":
        return m.dust(fx, bare[fx["lc_class"] - 1], clay[fx["soiltyp"]])
    if family == "ssa":
        return m.ssa(fx["sst"], fx["sp_10m"])
    if family == "so4":
        aod, ccrit = m.so4(fx["temp"], fx["relhum"], fx["cosmu0"], fx["aod_so4"], int(fx["kstart"]), int(fx["kend"]))
        return dict(aod_so4=aod, ccrit=ccrit)
    if name == "scalars":
        a, b = (fx["val_pre"] - 2.0 * fx["val_cur"] + fx["val_post"]) / 2.0, (fx["val_post"] - fx["val_pre"]) / 2.0
        return dict(val_now=a * fx["x"] ** 2 + b * fx["x"] + fx["val_cur"], aod_flux=fx["val_cur"] * fx["scale_fac"])
    if name == "time_weights":
        rows = [season_weights(int(k), d) for k, d in zip(fx["calendar"], fx["date"])]
        return dict(idx=np.array([r[0] for r in rows], dtype=np.int32), time_weight=np.array([r[1] for r in rows]))
    humidity = lambda t, qv, ex: 100.0 * (c["p0ref"] * ex ** (c["cpd"] / c["rd"]) * qv / (c["rdv"] + c["o_m_rdv"] * qv)) / (  # noqa: E731
        c["c1es"] * np.exp(c["c3les"] * (t - c["tmelt"]) / (t - c["c4les"])))
    if name == "rel_hum":
        return dict(rel_hum=humidity(fx["temp"], fx["qv"], fx["exner"]))
    if family == "diffusion":
        a = fx["aerosol"]
        lap = a * fx["geofac_n2s"][:, :1] + sum(a[fx["neighbor"][:, j]] * fx["geofac_n2s"][:, j + 1:j + 2] for j in range(3))
        dust, sea, ant = (1 if name == "diffusion_memory" else int(fx[f"i2daero_{s}"]) for s in ("dust", "seas", "anthro"))
        new = a + np.array([0.1 * sea, 0.1 * ant, 0.05 * ant, 0.05 * ant, 0.05 * dust]) * fx["area"][:, None] * lap
        for i, s in enumerate(("sea salt", "organics", "bc", "so4", "dust")):
            m.side(f"diffusion {s} vs 0", new[:, i], 0.0)
        return dict(nabla2=lap, aerosol=fmax(0.0, new))

    dt = float(fx["dtime"])
    wash = lambda a: a - dt * 0.2 * (fx["rr_gsp"] + fx["sr_gsp"] + fx["rcucov"] * (fx["rr_con"] + fx["sr_con"])) * a  # noqa: E731

    def finish(i, clim, site):
        a = wash(aerosol[:, i])
        m.side(site, a, 0.025 * clim)
        aerosol[:, i] = fmax(0.025 * clim, a)

    if family == "dust2d":
        a = aerosol[:, 4] - dt / (12 * 86400.0) * aerosol[:, 4]
        mask = fx["tile_mask"]
        m.side("dust driver tile mask", mask.astype(int), 0.5)
        for t in range(mask.shape[1]):
            f = {k: fx[f"{k}_t"][:, t] for k in ("w_so", "w_so_ice", "h_snow", "plcov", "tcm")}
            f.update(u=fx["u"], v=fx["v"], rho_a=fx["rho"], dzsoil=fx["dzsoil"])
            flux = m.dust(f, bare[fx["lc_class_t"][:, t] - 1], clay[fx["soiltype"]], mask[:, t])["aod_flux"]
            a = np.where(mask[:, t], a + flux * fx["frac_t"][:, t] * dt, a)
        aerosol[:, 4] = a
        finish(4, fx["aercl_du"], "dust driver aod vs floor")
        return dict(aerosol=aerosol)
    if family == "seas":
        m.side("seas land mask", fx["llsm"].astype(int), 0.5)
        m.side("seas open water", fx["open_water"].astype(int), 0.5)
        a = aerosol[:, 0]
        a = a - dt * np.where(fx["llsm"], 1 / 86400.0, 1 / (5 * 86400.0)) * a
        b = a + dt / (5 * 86400.0) * (fx["aercl_ss"] - a)
        aerosol[:, 0] = np.where(fx["open_water"], b + m.ssa(fx["t_seasfc"], fx["sp_10m"])["aod_flux"] * fx["frac_water"] * dt, a)
        finish(0, fx["aercl_ss"], "seas aod vs floor")
        return dict(aerosol=aerosol)
    assert family == "anthro"
    out = {}
    if fx["i2daero_fire"] == 2:
        idx, x = season_weights(int(fx["calendar"]), fx["date"])
        out.update(idx=np.array(idx, dtype=np.int32), time_weight=np.float64(x))
    if not fx["i2daero_anthro"]:
        return dict(out, aerosol=aerosol)
    m.side("anthro land mask", fx["llsm"].astype(int), 0.5)
    for i, k in ((1, "aercl_or"), (2, "aercl_bc"), (3, "aercl_su")):
        aerosol[:, i] += dt / (5 * 86400.0) * (fx["llsm"] * 1.0 * fx[k] - aerosol[:, i])
    aerosol[:, 2] += dt * 3e4 * fx["emi_bc"]
    for k, i, cap, scale in (("emi_oc", 1, 5e-11, 3e4), ("emi_so2", 3, 1e-10, 2e3), ("emi_nh3", 3, 1e-10, 2e3), ("emi_nox", 3, 1e-10, 2e3)):
        m.side(f"anthro {k} vs cap", fx[k], cap)
        aerosol[:, i] += dt * scale * fmin(fx[k], cap)
    for k, i, scale, short in (("bcfire", 2, 3e4, "bc"), ("ocfire", 1, 3e4, "oc"), ("so2fire", 3, 2e3, "so2")):
        if fx["i2daero_fire"] == 1:
            aerosol[:, i] += dt * scale * fx[k]
        if fx["i2daero_fire"] == 2:
            pre, cur, post = (fx[f"{k}_clim"][:, j - 1] for j in idx)
            now = (pre - 2.0 * cur + post) / 2.0 * x ** 2 + (post - pre) / 2.0 * x + cur
            m.side(f"anthro fire climatology {short} vs 0", now, 0.0)
            aerosol[:, i] += fmax(0.0, dt * scale * now)
    rh = humidity(fx["temp"], fx["qv"], fx["exner"]) / 100.0
    aerosol[:, 3], _ = m.so4(fx["temp"], rh, fx["cosmu0"], aerosol[:, 3], int(fx["kstart"]), int(fx["kend"]))
    finish(2, fx["aercl_bc"], "anthro bc vs floor")
    finish(1, fx["aercl_or"], "anthro organics vs floor")
    finish(3, fx["aercl_su"], "anthro so4 vs floor")
    return dict(out, aerosol=aerosol)
