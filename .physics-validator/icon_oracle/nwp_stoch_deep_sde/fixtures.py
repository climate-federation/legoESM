"""Synthetic inputs of the ICON stochastic deep convection oracle (design: RULES.md "Fixtures", votes A3 to A12).

numpy only, seeded.  ``DEEP`` maps a case name to a function that returns the keyword arguments of one call of
deep_stoch_sde, one entry per column (columns are independent).  Units as in ICON: mass flux kg/m2/s, cloud number
per m2, cell area m2, time s.  ``evolve`` is a time sequence and is run step by step by run_oracle.py."""
import numpy as np

SENT = -999.0                        # filler of output elements that ICON leaves undefined (mfp, clnum where ktype /= 1)
DT = 600.0
MF, TAU = 2.0e7, 2700.0              # deep_mean_mf, deep_mean_tau; only to place inputs, ICON sets its own values
OTHER_PARAMS = (1.3e7, 3600.0)       # overwrite both module variables in the case other_params
EPS_SP = float(np.float32(0.9))      # the unsuffixed .9 of mo_stoch_deep.f90:113, :191
AREA2 = 2.0 ** 31                    # m2 (46 km cell); a power of two, so that number * area is exact
BIG = 2 ** 31 - 1


def near(x):
    return [float(np.nextafter(x, -np.inf)), x, float(np.nextafter(x, np.inf))]


def host_seed(rng, n, minutes=0, member=0):
    """The seed formula of mo_nwp_conv_interface.f90:398-401 for random cell centres on day 15 at 06:00 + minutes."""
    lon, lat = rng.uniform(-np.pi, np.pi, n), np.arcsin(rng.uniform(-1.0, 1.0, n))
    x = lon * 108000000.0 + np.degrees(lat) * 100.0
    place = np.trunc(x + np.copysign(0.5, x)).astype(np.int64)                                   # NINT
    return (6 * 60 + minutes + 15 + place + member * 10000).astype(np.int32)


def _call(mfb, ktype, lseed, area, num, mf, dt=DT, **over):
    """num: clouds per cell (converted to per m2 as ICON stores it), mf: ensemble flux in kg/m2/s."""
    n = len(mfb)
    full = lambda x, t=np.float64: np.broadcast_to(np.asarray(x, dtype=t), (n,)).copy()  # noqa: E731
    area = full(area)
    return dict(dict(kidia=1, kfdia=n, ptsphy=dt, mfb=full(mfb), ktype=full(ktype, np.int32),
                     lseed=full(lseed, np.int32), cell_area=area, pclnum=full(num) * (1.0 / area), pclmf=full(mf)), **over)


def mixed(n=48, seed=101, **over):
    rng = np.random.default_rng(seed)
    area = 10.0 ** rng.uniform(np.log10(4e8), np.log10(2.6e10), n)          # about R2B7 (20 km) to R2B4 (160 km)
    mfb = 10.0 ** rng.uniform(-3.0, np.log10(0.2), n)
    num = np.rint(mfb * area / MF * rng.uniform(0.3, 2.0, n))
    num[rng.random(n) < 0.25] = 0.0
    ktype = np.where(np.arange(n) % 4 < 3, 1, rng.integers(0, 4, n))
    return _call(mfb, ktype, host_seed(rng, n), area, num, num * MF * rng.uniform(0.5, 1.5, n) / area, **over)


def subrange():
    return mixed(n=24, seed=102, kidia=5, kfdia=19)


def other_params():
    return mixed(n=32, seed=103, dt=900.0)


def _table(numbers, fluxes, bulk, ktypes, dt):
    """Every combination of the four lists, on the exact area; four seeds in turn."""
    g = np.meshgrid(numbers, fluxes, bulk, ktypes, indexing="ij")
    num, mf, mfb, kt = (x.ravel() for x in g)
    return _call(mfb, kt, np.array([7, 20261224, -1234567, 99999999])[np.arange(num.size) % 4], AREA2, num, mf, dt=dt)


def edges():
    """dt = 1 s: almost no births or deaths, so the numbers meet the tests of :124, :256, :266 as given."""
    num = [0.0, -0.0, -0.5, *near(1e-10), *near(0.1), 0.5, near(EPS_SP)[0], near(0.9)[2], 1.0]
    return _table(num, [0.0, -0.0, 5e-324, 1e-30, 0.01, -1e-3], [0.0, 0.01], [1], dt=1.0)


def literal():
    """Cloud numbers from .9 (single, the exact tie of "<" and "<=") to .9 (double): the branch taken depends on the
    kind of ICON's literal."""
    return _table([EPS_SP, near(EPS_SP)[2], 0.89999999, *near(0.9)[:2]], [0.0, 0.01], [0.01], [1, 2], dt=1.0)


def nondeep():
    num = [0.0, -0.0, -0.5, 0.5, near(EPS_SP)[0], EPS_SP, near(0.9)[2], 5.0]
    return _table(num, [0.0, 0.01, -1e-3], [0.01], [0, 2, 3], dt=DT)


def bands():
    """0.3 and 0.7 of the way into the bands in which the smooth default of the port leaves ICON (RULES.md, switch table)."""
    c = MF / AREA2                                                                                # flux of one mean cloud
    return _table([0.003, 0.007, 0.093, 0.097, 0.3, 0.7, 0.903, 0.907, 1.0, 0.997e-10, 1.003e-10], [0.0, 0.003 * c, 0.007 * c, 0.01],
                  [0.0, 0.01, 0.997e-10 * c, 1.003e-10 * c], [1, 2], dt=1.0)


def dt0():
    return mixed(n=8, seed=108, dt=0.0)


# expected births, expected deaths in the step: log start of the Poisson table (>= 300), the cap at 5120 numbers.
LARGE = [(299.0, 1.0), (300.5, 301.0), (2000.0, 2000.0), (2600.0, 2600.0), (5500.0, 400.0), (3.0, 5500.0), (0.0, 5300.0),
         (7000.0, 7000.0), (12000.0, 100.0), (100.0, 12000.0), (900.0, 40.0)]
CAP = [(2510, 2510), (2511, 2510), (4971, 50), (50, 4971), (5070, 5070)]      # drawn counts: 5120, 5121 (3 x), 10240 numbers
# Capped births with few deaths: ICON reads uniforms it has not generated for this cell (RULES.md, G4).  Behind a cell with
# the same seed that generated enough of them they are this cell's own stream, and the result is defined.
PRIMER, FEW_DEATHS = (2600.0, 2600.0), (5500.0, 0.1)


def ensemble(births, deaths, lseed, area=1.0e13):
    """Cells whose expected births and deaths in one step of DT are the given numbers."""
    num = np.asarray(deaths, float) * TAU / DT
    return _call(np.asarray(births, float) * TAU / DT * MF / area, 1, lseed, area, num, num * MF * 1.1 / area)


def large():
    births, deaths = np.array(LARGE).T
    return ensemble(births, deaths, host_seed(np.random.default_rng(104), births.size))


def few_deaths():
    cells = [PRIMER, FEW_DEATHS, PRIMER, (5200.0, 20.0), PRIMER, (9000.0, 1.0)]
    return ensemble(*np.array(cells).T, np.repeat(host_seed(np.random.default_rng(110), 3), 2))


def cap(stream, count):
    """Cells whose DRAWN counts are exactly CAP.  stream(seeds, nu) and count(mu, u) are ICON's compiled routines: for the
    uniform of each seed the mean is the middle one of those on a grid around the target that give the target."""
    lseed = host_seed(np.random.default_rng(109), len(CAP))
    u = stream(lseed, 50)
    mean = np.empty((len(CAP), 2))
    for j, target in enumerate(CAP):
        for m, (want, v) in enumerate(zip(target, (u[j, 0], u[j, 49]))):
            grid = want + np.linspace(-6.0, 6.0, 2401) * np.sqrt(want)
            hit = grid[count(grid, np.full((1, grid.size), v))[0] == want]
            mean[j, m] = hit[hit.size // 2]
    return ensemble(*mean.T, lseed)


def seeds():
    s = [0, 1, -1, 2, BIG, -BIG, 2 ** 24 + 1, -(2 ** 24) - 1, 123456789, 339292006, -339292006, 16807]
    return _call(np.full(len(s), 0.03), 1, s, 6.4e9, 12.0, 12.0 * MF / 6.4e9)


DEEP = dict(mixed=mixed, subrange=subrange, other_params=other_params, edges=edges, literal=literal, nondeep=nondeep,
            dt0=dt0, large=large, few_deaths=few_deaths, seeds=seeds, bands=bands)      # and cap, evolve: see run_oracle.py
SP = dict(literal=("pclmf", "mfp", "x3d"))      # outputs that must change when .9 becomes a double


# ---- evolve: 16 cells, 30 steps of 600 s, the ensemble fed back, bulk flux and type from a random walk ------------
EVOLVE = (16, 30)


def evolve_forcing():
    n, steps = EVOLVE
    rng = np.random.default_rng(105)
    area = 10.0 ** rng.uniform(np.log10(1.6e9), np.log10(2.6e10), n)
    base = host_seed(rng, n)
    walk = np.cumsum(rng.normal(0.0, 0.4, (steps, n)), axis=0) + rng.uniform(np.log(0.003), np.log(0.1), n)
    kt = np.empty((steps, n), np.int32)
    kt[0] = 1
    for s in range(1, steps):
        kt[s] = np.where(rng.random(n) < 0.8, kt[s - 1], rng.integers(0, 4, n))
    return [_call(np.exp(walk[s]), kt[s], base + 10 * s, area, 0.0, 0.0) for s in range(steps)]


# ---- generator: name -> mode, defaults, iseed, nmaxstreams, n1, n2, mask -------------------------------------------
def rng_cases():
    out = {}
    for s in (0, 1, -1, 7, BIG, -BIG, 2 ** 24 + 1, 123456789, 339292006, -20261224):
        out[f"1d_seed{s}"] = dict(mode=1, defaults=0, iseed=s, nmaxstreams=100, n1=100, n2=3)
    for s in (20261224, -BIG, 3):
        out[f"1d_full{s}"] = dict(mode=1, defaults=0, iseed=s, nmaxstreams=5120, n1=5120, n2=1)
    out["1d_defaults"] = dict(mode=1, defaults=1, iseed=SENT, nmaxstreams=SENT, n1=5120, n2=1)
    for lab, mode in (("1d", 1), ("2d", 2), ("masked", 3)):
        out[f"{lab}_fewer_streams"] = dict(mode=mode, defaults=0, iseed=42, nmaxstreams=48, n1=64, n2=5)
        out[f"{lab}_more_streams"] = dict(mode=mode, defaults=0, iseed=42, nmaxstreams=80, n1=64, n2=5)
    for kw in out.values():
        kw["mask"] = np.array([1, 0, 0, 1, 1][:kw["n2"]], np.int32)
    return {k: {a: (int(b) if np.isscalar(b) else b) for a, b in v.items()} for k, v in out.items()}


# ---- Poisson --------------------------------------------------------------------------------------------------------
MEANS = [0.0, 5e-324, 1e-300, 1e-17, 1e-8, 1e-3, 0.1, 0.5, 1.0, 2.5, 7.0, 20.0, 60.0, 150.0, *near(300.0), 301.0, 500.0,
         1000.0, 3000.0, 6000.0, 12000.0, -0.1, -0.95]
TIE_MEANS = [1e-3, 0.5, 2.5, 20.0, 299.0, 301.0, 1000.0]


def poisson_grid():
    rng = np.random.default_rng(106)
    u = rng.random((64, len(MEANS)))
    u[0], u[1], u[2], u[3] = 0.0, 5e-324, 1.0 - 2.0 ** -53, 1.0 - 1e-15
    return dict(mu=np.array(MEANS), u=u)


def poisson_sweep():
    rng = np.random.default_rng(107)
    return dict(mu=10.0 ** rng.uniform(-6.0, np.log10(12000.0), 2000), u=rng.random(2000))
