"""Synthetic inputs for the compiled ICON non-LTE CO2 / O3 infrared oracle (numpy only, no data file).

``make(name, K)`` returns the inputs of one case; ``K`` holds ICON's constants, read from the compiled
library.  Column cases have one row per column.  ``heat_*`` cases are in ICON order (level index 0 = model
top); all other profiles are in "x order", x = log(1000 hPa / p), from the bottom up.
"""
import math

import numpy as np

HEAT = ("heat_deep", "heat_tops", "heat_nodes", "heat_gas", "heat_dark", "heat_call_icon", "heat_call_list",
        "heat_call_count", "heat_call_other", "heat_offline", "heat_probe", "heat_bands")
CASES = ("tables", "intp_lin", "intp_spl", "intp_coeffs", "set_co2", "matrix", "recurrence", "escape", "nir", "nir_bands") + HEAT

# grids of the scheme (mo_upatmo_phy_nlte.f90:81-196); run_oracle.py compares them with the compiled arrays
XMB = 0.25 * np.arange(37)
XM = 9.25 + 0.25 * np.arange(14)
XMA = 12.75 + 0.25 * np.arange(6)
XRF = 12.5 + 0.25 * np.arange(17)
XCO2 = 9.25 + 0.25 * np.arange(30)
# thresholds on x: start of the far-infrared part, full far-infrared weight, end of the matrix range, end of the
# recurrence range, start and end of the near-infrared range, start and end of its ramp
THRESHOLDS = {"xm(1)": 9.25, "xonefir": float(np.float32(10.57)), "xm(klm)": 12.5, "xrf(klrf)": 16.5,
              "xnir(1)": 2.0, "xnir(knir)": 14.0, "xzeronir": 2.75, "xonenir": 3.5}
# x of a level inside each smoothing band of the port's default (IconNlteConfig, 1 % wide): the fade-ins at a weight of
# 0.005 and 0.997, half a band outside the near-infrared range; the model top half a band below 16.5
BANDS = {"far-infrared start": 9.2566, "far-infrared full": 10.566, "near-infrared start": 2.75375,
         "near-infrared full": 3.49775, "near-infrared end": 14.005, "near-infrared begin": 1.995}
BAND_TOP, BAND_COSINE = 16.495, 5e-4


def seed(name):
    return np.random.default_rng([ord(c) for c in name])


def pressure(x, exact=()):
    """p [Pa] with log(100000/p) = x to rounding; for the indices in ``exact`` the logarithm (glibc's) is x bit for bit."""
    p = 100000.0 * np.exp(-np.asarray(x, dtype=np.float64))
    for i in exact:
        up = down = float(p[i])
        for _ in range(200):
            hit = [q for q in (up, down) if math.log(100000.0 / q) == x[i]]
            if hit:
                p[i] = hit[0]
                break
            up, down = math.nextafter(up, math.inf), math.nextafter(down, 0.0)
        else:
            raise SystemExit(f"no pressure gives x = {float(x[i])!r}")
    return p


def column(rng, x, K, exact=(), co2=None):
    """One smooth column on the levels ``x`` (bottom up): dictionary of the arguments of nlte_heating."""
    p = pressure(x, exact)
    knots = [0.0, 1.7, 3.0, 6.9, 9.5, 12.5, 14.5, 17.0, 22.0]
    t = np.interp(x, knots, np.array([288, 212, 215, 268, 215, 175, 230, 500, 900.0]) + rng.normal(0, 7, 9))
    t = t + rng.uniform(0, 6) * np.sin(x * rng.uniform(1.5, 4.0) + rng.uniform(0, 6))
    c0 = rng.uniform(200e-6, 700e-6) if co2 is None else co2
    vco2 = c0 / (1.0 + np.exp((x - rng.uniform(13.5, 15.5)) / rng.uniform(0.7, 1.3)))
    vo3 = (rng.uniform(5e-6, 9e-6) * np.exp(-((x - 5.0) / 2.0) ** 2) + rng.uniform(3e-7, 2e-6)
           * np.exp(-((x - 13.2) / 0.9) ** 2) + 2e-8)
    vo = rng.uniform(0.5, 1.0) * np.exp(np.minimum(x - 19.5, 0.0) * rng.uniform(1.0, 1.4))
    vo2 = 0.2095 / (1.0 + np.exp((x - 17.0) / 1.5))
    vn2 = np.maximum(1.0 - vo2 - vo - vco2 - vo3, 0.05)
    total = vn2 + vo2 + vo + vco2 + vo3
    vn2, vo2, vo, vco2, vo3 = (v / total for v in (vn2, vo2, vo, vco2, vo3))
    am = 28.0134 * vn2 + 31.9988 * vo2 + 15.9994 * vo + K["amco2"] * vco2 + 47.9982 * vo3
    cp = 1000.0 * K["argas"] / am * (3.5 * (vn2 + vo2 + vco2 + vo3) + 2.5 * vo)
    # CO2 column [molecules/cm2] above and in each layer, summed from the top as in mo_upatmo_phy_diag.f90:542-561
    half = np.sqrt(p[1:] * p[:-1])
    dp = np.concatenate([[p[0] * 1.01], half]) - np.concatenate([half, [p[-1] * (p[-1] / p[-2]) ** 0.5]])
    layer = vco2 * dp / (K["grav"] * am) * K["avo"] * 0.1
    return dict(p=p, t=t, co2=vco2, co2col=np.cumsum(layer[::-1])[::-1], o3=vo3, o2=vo2, o=vo, n2=vn2, am=am, cp=cp)


def levels(rng, n, top, bottom=0.02):
    """n strictly increasing levels from ``bottom`` to exactly ``top``."""
    s = np.linspace(0.0, 1.0, n) ** rng.uniform(1.0, 1.25)
    x = bottom + (top - bottom) * s
    x[1:-1] += (top - bottom) / n * rng.uniform(-0.15, 0.15, n - 2)
    x[-1] = top
    assert np.all(np.diff(x) > 0.0)
    return x


def block(columns, mu0, **extra):
    """Stack columns into the arguments of nlte_heating, top level first."""
    out = {k: np.stack([c[k][::-1] for c in columns]) for k in columns[0]}
    return dict(out, prmu0=np.asarray(mu0, dtype=np.float64), have_idx=np.int32(0), idx=np.zeros(0, np.int32),
                nsun=np.int32(-1), offline=np.int32(-1), **extra)


def nir_block(rng, columns, mu0):
    """Arguments of nlte_nir, which leaves levels outside x = 2 to 14 as they come in (its caller passes 0)."""
    x = np.stack([[math.log(100000.0 / q) for q in c["p"]] for c in columns])
    return dict(prmu0=mu0, x=x, hnir=rng.uniform(-1e-4, 1e-4, x.shape), logco2=np.log(np.stack([c["co2"] for c in columns])),
                logco2col=np.log(np.stack([c["co2col"] for c in columns])))


def with_level(x, at):
    """The levels ``x`` with the nearest one moved to ``at``."""
    x = x.copy()
    x[np.argmin(np.abs(x - at))] = at
    return x


def tops():
    """Model tops at, one unit in the last place beside, and between all thresholds."""
    v = [0.5, 1.7, 2.3, 3.1, 5.0, 7.7, 9.1, 9.4, 10.0, 11.3, 12.4, 12.6, 13.2, 14.6, 16.4, 16.6, 18.0, 20.5]
    for c in THRESHOLDS.values():
        v += [math.nextafter(c, 0.0), c, math.nextafter(c, 99.0)]
    return sorted(v)


def make(name, K):
    rng = seed(name)
    if name == "tables":
        return {}
    if name in ("intp_lin", "intp_coeffs", "intp_spl"):
        return interpolation(name, rng)
    if name == "set_co2":
        return set_co2(rng, K)
    if name in ("matrix", "recurrence", "escape"):
        return grid_profiles(name, rng, K)
    if name == "nir":
        cols = [column(rng, levels(rng, 60, rng.uniform(8.0, 18.0)), K, co2=c)
                for c in [100e-6, 1500e-6] + [None] * 22]
        mu0 = np.concatenate([[1.0, 0.5, 1e-3, 1e-12, 0.0, -0.3], rng.uniform(0.01, 1.0, 18)])
        return nir_block(rng, cols, mu0)
    if name == "nir_bands":
        cols = [column(rng, with_level(levels(rng, 60, 18.0), BANDS[k]), K) for k in ("near-infrared begin", "near-infrared end")]
        return nir_block(rng, cols, np.array([0.6, 0.6]))
    if name == "heat_bands":                                  # one column per smoothing band of the port's default
        label = list(BANDS)[:-1] + ["model top", "cosine"]    # below x = 2.75 the full scheme has weight 0
        cols = [column(rng, with_level(levels(rng, 60, 18.0), BANDS[k]), K) for k in label[:-2]]
        cols += [column(rng, levels(rng, 60, t), K) for t in (BAND_TOP, 18.0)]
        return block(cols, [0.6] * (len(cols) - 1) + [BAND_COSINE], label=np.array(label))
    if name == "heat_deep":                                   # 90 levels to 125-160 km: all regimes in one column
        n = 20
        cols = [column(rng, levels(rng, 90, t), K) for t in rng.uniform(17.0, 21.0, n)]
        return block(cols, np.concatenate([[1.0, 0.0, -0.0, 1e-9, -1e-9, -0.5], rng.uniform(-0.2, 1.0, n - 6)]))
    if name == "heat_tops":                                   # 48 levels, one column per model top
        cols = [column(rng, levels(rng, 48, t), K, exact=(47,)) for t in tops()]
        return block(cols, np.full(len(cols), 0.6), label=np.array([repr(t) for t in tops()]))
    if name == "heat_nodes":                                  # levels on every grid node and beside every threshold
        nodes, bits = 0.25 * np.arange(72), range(8, 72)      # below x = 2 the logarithm cannot hit every node exactly
        cols, label = [column(rng, nodes, K, exact=bits) for _ in range(4)], ["every node"] * 4
        for side, d in (("one unit below", 0.0), ("one unit above", 99.0)):
            x = nodes.copy()
            for c in THRESHOLDS.values():
                x[np.argmin(np.abs(nodes - c))] = math.nextafter(c, d)
            cols += [column(rng, x, K, exact=bits) for _ in range(2)]
            label += [side + " each threshold"] * 2
        x = nodes.copy()
        x[np.argmin(np.abs(nodes - THRESHOLDS["xonefir"]))] = THRESHOLDS["xonefir"]
        cols, label = cols + [column(rng, x, K, exact=bits)], label + ["x = xonefir"]
        x = np.concatenate([np.arange(0.1, 9.0, 0.25), [8.9999, 9.2499, 10.9, 12.51, 16.49, 16.51], np.linspace(17, 19, 30)])
        cols, label = cols + [column(rng, x, K)], label + ["one level in the matrix range, two in the recurrence range"]
        return block(cols, np.full(len(cols), 0.7), label=np.array(label))
    if name == "heat_gas":
        return gas_columns(rng, K)
    if name == "heat_dark":
        cols = [column(rng, levels(rng, 40, t), K) for t in (13.0, 18.0, 19.0)]
        return block(cols, [-0.4, 0.0, -1e-300])
    if name == "heat_probe":
        return probe_columns(rng, K)
    # the four ways to pass the optional arguments; 40 levels, 8 columns, the same kind of columns
    cols = [column(rng, levels(rng, 40, t), K) for t in (4.0, 8.0, 11.0, 13.0, 15.0, 17.0, 18.0, 19.0)]
    fx = block(cols, rng.uniform(-0.6, 0.9, 8))
    sunlit = np.flatnonzero(fx["prmu0"] > 0.0) + 1
    if name == "heat_call_icon":                              # mo_nwp_upatmo_interface.f90:694-714: list of length nproma
        fx.update(have_idx=np.int32(1), idx=np.concatenate([sunlit, np.zeros(8 - sunlit.size, int)]).astype(np.int32),
                  nsun=np.int32(sunlit.size), offline=np.int32(0))
    elif name == "heat_call_list":                            # the list alone; not in ascending order
        fx.update(have_idx=np.int32(1), idx=sunlit[::-1].astype(np.int32))
    elif name == "heat_call_count":                           # a count alone: ICON overwrites it and builds its own list
        fx.update(nsun=np.int32(1))
    elif name == "heat_call_other":                           # ICON follows list and count, not the cosine
        fx.update(prmu0=np.array([0.0, 0.5, -0.4, 0.7, 0.3, -0.2, 0.6, 0.8]), have_idx=np.int32(1),
                  idx=np.array([3, 1, 7, 5], np.int32), nsun=np.int32(3))
    elif name == "heat_offline":
        fx.update(have_idx=np.int32(1), idx=np.concatenate([sunlit, np.zeros(8 - sunlit.size, int)]).astype(np.int32),
                  nsun=np.int32(sunlit.size), offline=np.int32(1))
    else:
        raise KeyError(name)
    return fx


# ---------------------------------------------------------------- the interpolation functions
def interpolation(name, rng):
    n = 4 if name == "intp_spl" else 6
    xn, x = [], []
    for _ in range(30 if name == "intp_spl" else 12):
        g = np.cumsum(rng.uniform(0.05, 2.0, n)) + rng.uniform(-30.0, 10.0)
        pts = [g[0] - 3.0, *np.nextafter(g, -99.0), *g, *np.nextafter(g, 99.0), g[-1] + 2.0, *(0.5 * (g[1:] + g[:-1]))]
        xn += [g] * len(pts)
        x += pts
    m = len(x)
    xn, x = np.array(xn), np.array(x)
    yn = rng.normal(0, 1, (m, n)) * 10.0 ** rng.integers(-6, 7, (m, 1))
    if name == "intp_spl":
        return dict(x1=xn, y1=yn, x2=x)
    if name == "intp_lin":
        return dict(x=x, xn=xn, yn=yn, bounds=(np.arange(m) % 4).astype(np.int32), below=rng.normal(0, 1, m),
                    above=rng.normal(0, 1, m))
    return dict(x=x, xn=xn, yn=yn)


# ---------------------------------------------------------------- CO2 coefficients
def set_co2(rng, K):
    cols, label = [], []

    def add(text, top, exact=(), scale=1.0, **kw):
        c = column(rng, levels(rng, 60, top), K, exact, **kw)
        x = np.array([math.log(100000.0 / q) for q in c["p"]])
        cols.append((x, np.log(c["co2"]), np.log(c["co2col"] * scale)))
        label.append(text)
    for c in (100e-6, 150e-6, 250e-6, 360e-6, 450e-6, 540e-6, 650e-6, 720e-6, 1000e-6, 3000e-6):
        add(f"CO2 {c:g}", 18.0, co2=c)
    for top in (6.0, 9.25, 12.0, math.nextafter(16.5, 0.0), 16.5, math.nextafter(16.5, 99.0), 21.0):
        add(f"top x = {top!r}", top, exact=(59,))
    for s in (1e-3, 0.3, 0.7, 2.0, 30.0):                     # columns outside the tabulated range at both ends
        add(f"column x {s:g}", 18.0, scale=s)
    for _ in range(6):
        add("random", rng.uniform(13.0, 20.0))
    # CO2 at the four basis mixing ratios, to the rounding of exp(log(.)): the diagonal terms interpolate in the mixing ratio
    x = np.linspace(0.0, 18.0, 60)
    for b in (150e-6, 360e-6, 540e-6, 720e-6):
        c = column(rng, x, K)
        cols.append((np.array([math.log(100000.0 / q) for q in c["p"]]),
                     np.full(60, math.log(float(np.float32(b)))), np.log(c["co2col"])))
        label.append(f"uniform CO2 {b:g}")
    return dict(x=np.stack([c[0] for c in cols]), logco2=np.stack([c[1] for c in cols]),
                logco2col=np.stack([c[2] for c in cols]), label=np.array(label))


def grid_profiles(name, rng, K):
    """Profiles on the scheme's own grids; the module arrays amat, bmat, al are filled in by run_oracle.py."""
    n = 24
    fx = {k: np.zeros((n, 60)) for k in ("x", "logco2", "logco2col")}
    grids = {"matrix": np.concatenate([XMB, XM, XMA]), "recurrence": XRF, "escape": None}
    rows = []
    for i in range(n):
        x = levels(rng, 60, rng.uniform(17.0, 20.0))
        state = rng.bit_generator.state
        c = column(rng, x, K)
        fx["x"][i], fx["logco2"][i], fx["logco2col"][i] = x, np.log(c["co2"]), np.log(c["co2col"])
        rng.bit_generator.state = state                       # matrix, recurrence: the same column on the scheme's grid
        g = 16.5 + np.cumsum(rng.uniform(0.05, 0.5, 12)) if name == "escape" else grids[name]
        rows.append(dict(column(rng, g, K), g=g))
    stack = {k: np.stack([r[k] for r in rows]) for k in ("g", "t", "am", "o2", "o", "co2", "n2", "o3")}
    if name == "matrix":
        t = stack["t"]
        return dict(fx, tb=t[:, :37], t=t[:, 37:51], ta=t[:, 51:], o3=stack["o3"][:, 37:51])
    out = {k: stack[k] for k in ("t", "am", "o2", "o", "co2", "n2")}
    if name == "recurrence":
        return dict(fx, hb=rng.uniform(-5e4, 1e4, n), xrf=stack["g"], **out)
    return dict(x=stack["g"], flux=rng.uniform(1e-4, 5e-2, n), **out)


# ---------------------------------------------------------------- unusual but defined columns
def gas_columns(rng, K):
    cols, label = [], []

    def add(text, top=18.5, n=60, edit=None, **kw):
        c = column(rng, levels(rng, n, top), K, **kw)
        if edit:
            edit(c, np.log(100000.0 / c["p"]))
        cols.append(c)
        label.append(text)

    def zero(key, where):
        def edit(c, x):
            c[key] = np.where(where(x), 0.0, c[key])
        return edit

    def scale(key, factor):
        def edit(c, x):
            c[key] = c[key] * factor
        return edit

    def isothermal(c, x):
        c["t"] = np.full_like(c["t"], 240.0)

    def cold_mesopause(c, x):
        c["t"] = np.where(np.abs(x - 12.5) < 1.5, 110.0, c["t"])

    def hot_top(c, x):
        c["t"] = np.where(x > 15.0, 1500.0, c["t"])
    add("plain")
    for c in (100e-6, 150e-6, 1000e-6, 3000e-6):
        add(f"CO2 {c:g}", co2=c)
    add("O3 zero below x = 8", edit=zero("o3", lambda x: x < 8.0))
    add("O3 zero above x = 11.5", edit=zero("o3", lambda x: x > 11.5))
    add("no atomic oxygen", edit=zero("o", lambda x: x > -1.0))
    add("O2 zero below x = 11.5", edit=zero("o2", lambda x: x < 11.5))
    add("CO2 column x 0.001", edit=scale("co2col", 1e-3))
    add("CO2 column x 100", edit=scale("co2col", 100.0))
    add("isothermal 240 K", edit=isothermal)
    add("mesopause at 110 K", edit=cold_mesopause)
    add("thermosphere at 1500 K", edit=hot_top)
    mu0 = np.concatenate([[0.6, 1.0, 0.3, 0.05, 1e-3, 1e-12], np.full(len(cols) - 6, 0.5)])
    return block(cols, mu0, label=np.array(label))


def probe_columns(rng, K):
    """Zero gases and NaN: what ICON's arithmetic gives where it is defined (no comparison picks an index from a NaN)."""
    x = levels(rng, 60, 18.5)
    base = column(rng, x, K)
    cols, label = [base], ["control"]
    for key, text in (("o3", "zero:o3"), ("o2", "zero:o2"), ("n2", "zero:n2")):
        cols.append(dict(base, **{key: np.zeros(60)}))
        label.append(text)
    k = int(np.argmin(np.abs(x - 9.9)))                       # a matrix level that also uses O3
    for key in ("t", "o3", "cp"):
        v = base[key].copy()
        v[k] = np.nan
        cols.append(dict(base, **{key: v}))
        label.append(f"nan:{key}")
    k = int(np.argmin(np.abs(x - 15.1)))
    for key in ("t", "o2", "o", "n2", "am"):
        v = base[key].copy()
        v[k] = np.nan
        cols.append(dict(base, **{key: v}))
        label.append(f"nan above:{key}")
    cols.append(base)
    label.append("nan:prmu0")
    return block(cols, [0.6] * (len(cols) - 1) + [np.nan], label=np.array(label))
