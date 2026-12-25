"""Synthetic inputs of the ICON stochastic shallow convection oracle (design: RULES.md "Fixtures", votes A3 to A11).

numpy only, seeded.  ``CASES`` maps a case name to a function that returns the arguments of one call of
shallow_stoch_sde, one entry per cell (cells are independent, but see ``pairs``).  Units as in ICON: mass flux
kg/m2/s, cloud number per m2, cell area m2, surface fluxes W/m2 (negative = into the atmosphere), geopotential
m2/s2, time s.  ``evolve`` is a time sequence and is run step by step by run_oracle.py."""
import math

import numpy as np

SENT = -999.0                        # filler: outputs outside the range of cells, uniforms that are never read
DT = 300.0
# Only to place inputs; ICON computes its own values: flux of a typical active and passive cloud (kg/s), life-time law.
ACT, PAS = 3.0e-5 * 51200.0 ** 2, 5.0e4
ALPHA, BETA = 0.33, 0.8
BIRTHS_PER_KG = 3.45e-9              # expected births, active + passive, per kg of bulk flux x area x time
# k_wei, kinv, alpha_mf, beta_mf, m0, C1, active_fraction, mavg1 of the case other_params
OTHER_PARAMS = (0.7, 1.0 / 0.7, 0.4, 1.1, 4.0e-5, 0.2, 0.5, 4.0e4)
EPS_SP = float(np.float32(0.9))      # the unsuffixed .9 of mo_stoch_sde.f90:167, :346
AREA2 = 2.0 ** 27                    # m2 (11.6 km cell); a power of two, so that number * area is exact
BIG = 2 ** 31 - 1
PHI = np.array([1.2e5, 6.0e4, 3.2e4, 2.0e4, 1.4e4, 9.0e3, 5.0e3, 2.0e3, 0.0])      # half levels of klev = 8 layers
STATE = ("pclnum_a", "pclmf_a", "pclnum_p", "pclmf_p")


def near(x):
    return [float(np.nextafter(x, -np.inf)), x, float(np.nextafter(x, np.inf))]


def host_seed(rng, n):
    """The seed formula of mo_nwp_conv_interface.f90:398-401 for random cell centres on day 15 at 06:00, member 0."""
    lon, lat = rng.uniform(-np.pi, np.pi, n), np.arcsin(rng.uniform(-1.0, 1.0, n))
    x = lon * 108000000.0 + np.degrees(lat) * 100.0
    return (6 * 60 + 15 + np.trunc(x + np.copysign(0.5, x)).astype(np.int64)).astype(np.int32)           # NINT


def _call(mfb, ktype, lseed, area, clouds, *, shfl=-20.0, lhfl=-150.0, temp_s=295.0, dh=1.0e4, base=6, stretch=1.0, dt=DT,
          spinup=0, gray=0, **over):
    """clouds: active number, active flux, passive number, passive flux; numbers per cell (converted to per m2 as ICON
    stores them), fluxes in kg/m2/s.  Where there is no convection the cloud-base level, the bulk flux and the excess dh
    are 0, as in ICON (mo_cumaster.f90:700): the scheme must not use them there."""
    n = len(lseed)
    full = lambda x, t=np.float64: np.broadcast_to(np.asarray(x, dtype=t), (n,)).copy()  # noqa: E731
    area, ktype = full(area), full(ktype, np.int32)
    num_a, mf_a, num_p, mf_p = (full(x) for x in clouds)
    off = lambda x: np.where(ktype == 0, 0.0, full(x))  # noqa: E731
    kw = dict(kidia=1, kfdia=n, klev=PHI.size - 1, lspinup=spinup, lgrayzone=gray, ptsphy=float(dt),
              pgeoh=np.multiply.outer(full(stretch), PHI), mbas_con=np.where(ktype == 0, 0, full(base, np.int32)).astype(np.int32),
              mfb=off(mfb), shfl=full(shfl), lhfl=full(lhfl), temp_s=full(temp_s), dh=off(dh), ktype=ktype,
              lseed=full(lseed, np.int32), cell_area=area, pclnum_a=num_a * (1.0 / area), pclmf_a=mf_a,
              pclnum_p=num_p * (1.0 / area), pclmf_p=mf_p)
    return {**kw, **over}


def weather(rng, n):
    """Surface fluxes, low-level temperature, moist static energy excess, cloud base."""
    shfl, lhfl = -rng.uniform(2.0, 60.0, n), -rng.uniform(20.0, 250.0, n)
    r = rng.random(n)
    shfl, lhfl = np.where(r < 0.1, 10.0, shfl), np.where((r > 0.05) & (r < 0.15), 5.0, lhfl)
    return dict(shfl=shfl, lhfl=lhfl, temp_s=rng.uniform(278.0, 303.0, n), dh=10.0 ** rng.uniform(2.0, np.log10(5.0e4), n),
                base=rng.integers(5, 8, n), stretch=rng.uniform(0.8, 1.2, n))


def bulk(rng, n, cells=(1.0e6, 4.0e8)):                                      # 1 km to 20 km cells
    return 10.0 ** rng.uniform(np.log10(2e-3), np.log10(0.15), n), 10.0 ** rng.uniform(*np.log10(cells), n)


def mixed(n=48, seed=201, ktype=None, cells=(1.0e6, 4.0e8), **over):
    rng = np.random.default_rng(seed)
    mfb, area = bulk(rng, n, cells)
    num = np.rint(np.outer((0.6 / ACT, 0.4 / PAS), mfb * area) * rng.uniform(0.3, 2.0, (2, n)))
    num[:, rng.random(n) < 0.25] = 0.0
    mf = num * np.array([[ACT], [PAS]]) * rng.uniform(0.5, 1.5, (2, n)) / area
    if ktype is None:
        ktype = np.where(np.arange(n) % 4 < 3, 2, rng.integers(0, 4, n))
    return _call(mfb, ktype, host_seed(rng, n), area, (num[0], mf[0], num[1], mf[1]), **weather(rng, n), **over)


def subrange():
    return mixed(n=24, seed=202, kidia=5, kfdia=19)


def other_params():
    return mixed(n=32, seed=203, cells=(1.0e9, 1.0e10), dt=450.0)      # large cells: with these parameters few clouds are born


def dt0():
    return mixed(n=8, seed=204, dt=0.0)


def grayzone():
    return mixed(n=24, seed=205, ktype=np.arange(24) % 4, gray=1)


def _state_table(numbers, fluxes, extra=()):
    """Every (number, flux) pair for the active clouds, and again for the passive ones in another order (so both kinds
    meet all of them), then the extra (active number, passive number) without flux; for shallow and for no convection."""
    a = [(x, f) for x in numbers for f in fluxes]
    p = a[7:] + a[:7]
    rows = [(*x, *y) for x, y in zip(a, p)] + [(x, 0.01, y, 0.01) for x, y in extra]
    cells = np.array(rows * 2).T
    kt = np.repeat([2, 0], len(rows))
    return _call(0.01, kt, np.array([7, 20261224, -1234567, 99999999])[np.arange(kt.size) % 4], AREA2, cells, dt=1.0)


def edges():
    """dt = 1 s: almost no births and deaths, so the numbers meet the tests of :219, :258, :362, :474, :494, :579 as given."""
    num = [0.0, -0.0, -0.5, 0.5, near(EPS_SP)[0], EPS_SP, near(0.9)[2], 1.0, 5.0]
    return _state_table(num, [0.0, -0.0, 5e-324, 1e-30, 0.01, -1e-3], [(x, 0.0) for x in near(0.1)] + [(0.0, 0.1), (0.05, 0.05)])


def literal():
    """Cloud numbers from the double after .9 (single) to .9 (double): the branch depends on the kind of ICON's literal."""
    return _state_table([near(EPS_SP)[2], 0.89999999, *near(0.9)[:2]], [0.0, 0.01])


FLUXES = [0.0, -0.0, 5.0, -5e-324, -1e-10, -20.0, -200.0]
DH = [9.81e-5, 118.0, 3.0e4]                     # about the smallest value mo_cumaster.f90:1204, :1260 can give, a small, a large excess


def fluxes():
    """Surface fluxes at and around the sign tests of :181, :198; a negative dh (never passed by ICON) reaches the floor :202."""
    with np.errstate(all="ignore"):
        pairs = [(s, q) for s in FLUXES for q in FLUXES if not (s < 0 and q < 0 and np.isinf(np.float64(s) / q))]
    rows = [(*x, d) for x in pairs for d in DH] + [(s, q, -50.0) for s, q in pairs if s < 0 and q < 0]
    s, q, d = np.array(rows).T
    lseed = host_seed(np.random.default_rng(206), s.size)
    return _call(0.05, 2, lseed, 1.0e8, (12.0, 12.0 * ACT / 1.0e8, 20.0, 20.0 * PAS / 1.0e8), shfl=s, lhfl=q, dh=d)


def _join(*calls):
    """Several calls with the same scalars as one."""
    kw = {k: np.concatenate([c[k] for c in calls]) if isinstance(v, np.ndarray) else v for k, v in calls[0].items()}
    assert all(c[k] == v for c in calls for k, v in kw.items() if not isinstance(v, np.ndarray) and k != "kfdia")
    return kw | {"kfdia": len(kw["mfb"])}


def bands():
    """0.3 and 0.7 of the way into the bands of the port's smooth default (stage C), dt = 1 s, so that its hard limit meets ICON
    there: parts of clouds below 1, 0.9 and 0.1, small fluxes per cloud, small upward surface fluxes; then 0.3 % on either side of
    the floor 1e4 kg/s of the active flux (with a negative dh, never passed by ICON) and of "every cloud is due to die"."""
    one = PAS / AREA2                                                        # kg/m2/s, flux of one mean passive cloud
    state = _state_table([0.003, 0.007, 0.093, 0.097, 0.3, 0.7, 0.903, 0.907, 1.0],
                         [0.0, 0.00003 * one, 0.00007 * one, 0.003 * one, 0.007 * one, one],
                         [(0.093, 0.0), (0.0, 0.097), (0.046, 0.047)])
    s, q = np.array([(-0.3, -150.0), (-0.7, -150.0), (-150.0, -0.3), (-150.0, -0.7), (-0.3, -0.7)]).T
    few = (5.0, 5.0 * one, 5.0, 5.0 * one)
    seeds5 = [20261224, 7, 99999999, -1234567, 11]
    surface = _call(0.05, 2, seeds5, AREA2, few, shfl=s, lhfl=q, dt=1.0)
    bowen, t, c_pd, l_v = 20.0 / 150.0, 295.0, 1004.64, 2500800.0            # what _call passes; :185-187 solved for dh
    rise = (bowen / (bowen + 1.0) + t * 0.608 * c_pd / (bowen * l_v + l_v)) * 0.13 * PHI[5] * 0.5 / (t * c_pd) * 170.0
    floor = _call(0.05, 2, seeds5[:2], AREA2, few, dh=rise / (np.array([0.997, 1.003]) * 1.0e4 / 51200.0 ** 2 - 3.0e-5), dt=1.0)
    life = np.array([0.997, 1.003, 0.997, 1.003])                            # s, mean lifetime
    per_cloud = (life / ALPHA) ** (1.0 / BETA) * math.gamma(3.25)            # kg/s
    due = _call(0.05, [2, 2, 0, 0], seeds5[:4], AREA2, (5.0, 5.0 * per_cloud / AREA2, 5.0, 5.0 * per_cloud / AREA2), dt=1.0)
    return _join(state, surface, floor, due)


def spinup_bands():
    """Less than one cloud where lspinup is set: ICON does not spin up, the smooth default does so in part."""
    a, p = np.array([(0.3, 0.0), (0.7, 0.0), (0.0, 0.3), (0.3, 0.7), (1e-3, 0.0)]).T
    return _call(0.05, 2, [20261224, 7, 99999999, -1234567, 11], AREA2, (a, a * ACT / AREA2, p, p * PAS / AREA2), spinup=1, dt=1.0)


def seeds():
    s = [0, 1, -1, 2, BIG, -BIG, 2 ** 24 + 1, -(2 ** 24) - 1, 123456789, 339292006, -339292006, 16807]
    return _call(0.05, 2, s, 4.0e8, (40.0, 40.0 * ACT / 4.0e8, 60.0, 60.0 * PAS / 4.0e8))


# ---- many clouds: log start of the Poisson table (mean >= 300), the cap at 5120 numbers ---------------------------------
def ensemble(cells, lseed, area=1.0e11, **kw):
    """cells: (type, expected births active + passive, expected active deaths, expected passive deaths) in one step."""
    kt, births, dead_a, dead_p = np.array(cells, float).T
    life = [ALPHA * (m / math.gamma(3.25)) ** BETA for m in (ACT, PAS)]
    num_a, num_p = dead_a * life[0] / DT, dead_p * life[1] / DT
    return _call(births / BIRTHS_PER_KG / DT / area, kt, lseed, area, (num_a, num_a * ACT / area, num_p, num_p * PAS / area), **kw)


LARGE = [(2, 650.0, 10.0, 305.0), (2, 900.0, 300.0, 299.0), (2, 4000.0, 900.0, 1200.0), (2, 20.0, 2500.0, 3500.0),
         (2, 6000.0, 1500.0, 1800.0), (2, 9000.0, 4000.0, 4000.0), (0, 0.0, 310.0, 20.0), (0, 500.0, 2500.0, 3500.0),
         (3, 0.0, 200.0, 7000.0), (1, 0.0, 6000.0, 6000.0), (2, 0.0, 3500.0, 3500.0)]


def large():
    return ensemble(LARGE, host_seed(np.random.default_rng(207), len(LARGE)))


CAP = [(2, 4920), (2, 4921), (2, 10040), (2, 12000), (0, 4920), (0, 4921), (0, 10040), (0, 12000)]      # type, all drawn counts


def cap(o):
    """Cells whose DRAWN counts add up to CAP, i.e. 5120, 5121, 10240 and 12200 numbers.  o runs ICON's compiled routines:
    the passive clouds are so small that all of them are due to die (:247, :282), and their number is the middle one of
    those on a grid that give the wanted count of deaths."""
    lseed = host_seed(np.random.default_rng(208), len(CAP))
    kw = ensemble([(t, 2500.0, 900.0 if t == 2 else 2400.0, 1.0) for t, _ in CAP], lseed)
    u, drawn = o.stream(lseed, 150), o.drawn(kw)
    for j, (_, total) in enumerate(CAP):
        want = total - drawn[j, :3].sum()
        grid = want + np.linspace(-6.0, 6.0, 2401) * np.sqrt(want)
        hit = grid[o.poisson(grid, np.full(grid.size, u[j, 149])) == want]
        kw["pclnum_p"][j] = hit[hit.size // 2] / kw["cell_area"][j]
    kw["pclmf_p"] = kw["pclnum_p"] * 1.0                                      # 1 kg/s per cloud
    return kw


# ---- cells that read numbers ICON has not generated for them (RULES.md G3, G4): only behind a cell with the same seed
# ---- that generated enough of them, so that the left-over numbers are the cell's own stream and the result is defined
PRIMER = (2, 2300.0, 1000.0, 1400.0)              # about 4900 numbers
FEW = [(2, 8000.0, 0.0, 0.0), (2, 7000.0, 300.0, 1.0), (2, 200.0, 7000.0, 0.5), (0, 0.0, 7000.0, 0.0)]


def few_deaths():
    cells = [c for few in FEW for c in (PRIMER, few)]
    return ensemble(cells, np.repeat(host_seed(np.random.default_rng(209), len(FEW)), 2))


def spinup(pairs=20):
    """A cell with clouds and many births, then a cell without clouds and the same seed; then cells with lspinup that do
    not spin up; last a spin-up behind which births hit the cap."""
    rng = np.random.default_rng(210)
    n = 2 * pairs + 10
    second = (np.arange(n) % 2 == 1) & (np.arange(n) < 2 * pairs)
    mfb, area = bulk(rng, n)
    mfb, area = np.where(second, mfb, 0.1), np.where(second, area, 4.0e8)
    clouds = np.where(second, 0.0, np.array([40.0, 0.06, 50.0, 0.04])[:, None] * np.ones(n))
    clouds[0, 1:2 * pairs:4] = -0.0
    kt = np.full(n, 2)
    kt[2 * pairs:] = [2, 0, 2, 3, 2, 1, 2, 0, 2, 2]
    clouds[:, [2 * pairs + 1, 2 * pairs + 3]] = 0.0                          # no clouds, not shallow
    clouds[:2, 2 * pairs + 2] = 0.0                                          # passive clouds only
    clouds[2:, 2 * pairs + 4] = 0.0                                          # active clouds only
    lseed = host_seed(rng, n)
    lseed[second] = lseed[np.flatnonzero(second) - 1]
    kw = _call(mfb, kt, lseed, area, clouds, spinup=1, **weather(rng, n))
    last = ensemble([PRIMER, (2, 8000.0, 0.0, 0.0)], np.repeat(host_seed(rng, 1), 2), spinup=1)
    return {k: np.concatenate([v, last[k]]) if isinstance(v, np.ndarray) else v for k, v in kw.items()} | {"kfdia": n + 2}


def gray_ensemble():
    """Type 1 with lgrayzone = .TRUE.: a spin-up, a spin-up with capped births (each behind its primer), and a capped cell."""
    first = (1, *PRIMER[1:])
    lseed = host_seed(np.random.default_rng(212), 3)[[0, 0, 1, 1, 2]]
    return ensemble([first, (1, 2000.0, 0.0, 0.0), first, (1, 8000.0, 0.0, 0.0), (1, 4000.0, 900.0, 1200.0)], lseed, gray=1, spinup=1)


def flushed(kw):
    """The same call with a zero of the same sign in place of each subnormal number, as XLA on x86 reads it (RULES.md T14)."""
    zero = lambda v: np.where(np.abs(v) < np.finfo(np.float64).tiny, np.copysign(0.0, v), v)  # noqa: E731
    return {k: zero(v) if isinstance(v, np.ndarray) and v.dtype == np.float64 else v for k, v in kw.items()}


CASES = dict(mixed=mixed, subrange=subrange, other_params=other_params, dt0=dt0, grayzone=grayzone, edges=edges, literal=literal,
             fluxes=fluxes, seeds=seeds, large=large, few_deaths=few_deaths, spinup=spinup,
             gray_ensemble=gray_ensemble, bands=bands, spinup_bands=spinup_bands, edges_flushed=lambda: flushed(edges()),
             fluxes_flushed=lambda: flushed(fluxes()))            # and cap, evolve: run_oracle.py
SP = dict(literal=("pclmf_a", "pclmf_p", "mfp", "x3d"))      # outputs that must change when .9 becomes a double


# ---- evolve: 16 cells, 30 steps of 300 s, the ensemble fed back, bulk flux, surface fluxes and type changing ---------
EVOLVE = (16, 30)


def evolve_forcing():
    n, steps = EVOLVE
    rng = np.random.default_rng(211)
    _, area = bulk(rng, n)
    base = host_seed(rng, n)
    walk = np.cumsum(rng.normal(0.0, 0.3, (steps, n)), axis=0) + rng.uniform(np.log(0.01), np.log(0.1), n)
    kt = np.empty((steps, n), np.int32)
    kt[0] = 2
    for s in range(1, steps):
        kt[s] = np.where(rng.random(n) < 0.8, kt[s - 1], rng.integers(0, 4, n))
    return [_call(np.exp(walk[s]), kt[s], base + 5 * s, area, (0.0, 0.0, 0.0, 0.0), **weather(rng, n)) for s in range(steps)]


# ---- arguments of ICON's GAMMA calls ------------------------------------------------------------------------------------
def gamma_args(params):
    """1.+kinv (:145), 1.+(beta_mf+1)*kinv (:212), 1.+beta_mf*kinv (:221), beta_mf*kinv+1. (:228) for each parameter set,
    then both neighbours of each."""
    x = [a for _, kinv, _, beta, *_ in params for a in (1.0 + kinv, 1.0 + (beta + 1) * kinv, 1.0 + beta * kinv, beta * kinv + 1.0)]
    return np.array(x + [v for a in x for v in near(a)[::2]])
