"""Synthetic inputs of the ICON upper-atmosphere heating oracle (design: RULES.md, vote A8).

``cases(info)`` yields ``(name, entry, kwargs, sp, calls)``.  ``calls`` is None for one compiled call, or a dict
``{label: overrides}``: then ICON is called once per label with ``{**kwargs, **overrides}`` and the outputs are
stacked along a new first axis.  ``sp`` names the outputs that depend on ICON's single-precision literals (the
EUV band tables), the only ones the plain ``-fdefault-real-8`` control may and must change.
``info`` holds what the compiled library reported (constants and option numbers).

Arrays are (column, level), level 0 = model top; index arguments are 1-based and inclusive, as in ICON.
Random inputs are rounded to 7 significant digits, so that the last bit of numpy's own functions, which depends on
the processor, never reaches the bank; edge values are exact."""
import numpy as np

FILL = -999.0                      # pre-call content of every output: ICON must overwrite all of it
NO_ERR = -999                      # pre-call content of the error code
# (exp + exp - exp) / n2 of srbc_heating: rounding error of either sign at less than some ten molecules per cm2; 0/0 at n2 = 0
MAY_BE_NEGATIVE = ("srbc_zero_column", "srbc_edges")
NOT_FINITE = ("srbc_zero_column",)
GASES = ("o2", "n2", "o")
MOL_MASS = dict(o2=32.0, n2=28.0, o=16.0)       # [g/mol], rounded: synthetic air only
DATE = (2016, 6, 21, 12, 0, 0, 0)
KEPLER = dict(cecc=0.016715, cobld=23.441, clonp=282.7)    # defaults of mo_upatmo_nml.f90:283-285
P_BREAKS, N2_BREAK, MU0_MIN = (1.0, 1.0e-2), 1.0e18, 1.0e-10     # srbc_heating: used only to place inputs


def near(x):
    return [np.nextafter(x, -np.inf), x, np.nextafter(x, np.inf)]


def r7(a):
    a = np.asarray(a, dtype=np.float64)
    return np.array([float(f"{v:.6e}") for v in a.ravel()]).reshape(a.shape)


def logistic(x):
    return 1.0 / (1.0 + np.exp(-x))


def atmosphere(info, seed, ncol=24, nlev=40):
    """Columns from 1e-6 Pa to 100 Pa (about 420 to 48 km); profiles are smooth functions of s = -log10(p / Pa)."""
    rng = np.random.default_rng(seed)

    def u(lo, hi):
        return rng.uniform(lo, hi, (ncol, 1))
    half = 10.0 ** (np.linspace(-6.0, 2.0, nlev + 1)[None, :] + u(-0.15, 0.15))
    dp, p = np.diff(half, axis=1), np.sqrt(half[:, 1:] * half[:, :-1])
    s = -np.log10(p)
    t = 190.0 + u(-20.0, 20.0) + 75.0 * np.exp(-(((s + 2.0) / 1.1) ** 2)) + u(300.0, 1100.0) * (
        1.0 - np.exp(-np.maximum(0.0, s - 2.2)))
    shift = u(-0.3, 0.3)
    v = dict(o=0.9 * logistic((s - 3.6 + shift) / 0.7), o2=0.21 * (1.0 - 0.97 * logistic((s - 3.2 + shift) / 0.7)))
    v["n2"] = 1.0 - v["o"] - v["o2"]
    v["no"] = 1.0e-8 + u(0.1, 1.0) * 1.0e-4 * np.exp(-(((s - 2.8) / 0.9) ** 2))
    am = sum(MOL_MASS[g] * v[g] for g in GASES)
    cp = info["argas"] * 1.0e3 / am * (3.5 * (v["o2"] + v["n2"]) + 2.5 * v["o"])
    air = info["avo"] * dp / (9.5 * am * 1.0e-3) * 1.0e-4                       # molecules/cm2 in a layer, g = 9.5
    layer = {g: v[g] * air for g in GASES}
    mu0 = rng.uniform(-0.3, 1.0, ncol)
    mu0[0], mu0[1] = 1.0, 0.0
    a = dict(p=p, t=t, am=am, cp=cp, mu0=mu0, **{"v_" + g: x for g, x in v.items()},
             **{"layer_" + g: x for g, x in layer.items()},
             **{"above_" + g: np.cumsum(x, axis=1) for g, x in layer.items()})
    return {k: r7(x) for k, x in a.items()}


# calls that walk through the optional arguments, on 8 columns x 10 levels; every one is checked against the masked
# result of "all_absent" by run_oracle.py
LEVELS = {
    "levels_3_7": dict(has_start=1, istart=3, has_end=1, iend=7),
    "levels_from_4": dict(has_start=1, istart=4),
    "levels_to_5": dict(has_end=1, iend=5),
    "levels_clamped": dict(has_start=1, istart=-4, has_end=1, iend=99),
    "levels_above_klev": dict(has_start=1, istart=99, has_end=1, iend=99),
    "levels_below_1": dict(has_start=1, istart=-4, has_end=1, iend=-4),
    "levels_empty": dict(has_start=1, istart=7, has_end=1, iend=3),
    "columns_3_6": dict(jcs=3, jce=6),                      # both end columns are dark
    "columns_2_7": dict(jcs=2, jce=7),                      # both end columns are sunlit
}
OPT_MU0 = np.array([0.9, 0.25, -0.1, 1.0, 0.05, 0.0, 0.6, 0.001])        # columns 3 and 6 are dark


def sunlit_calls():
    def ix(*v):
        return dict(has_idx=1, nidx=len(v), idx=np.array(v, dtype=np.int32))
    return {
        "idx_all_columns": ix(*range(1, 9)),                              # the unmasked result
        "idx": ix(2, 5, 7),                                               # the length is SIZE(idx)
        "idx_unordered_with_length": dict(ix(7, 2, 5, 0, 0, 0, 0, 0), has_nsun=1, nsun=3),    # what ICON's caller passes
        "idx_truncated": dict(ix(8, 1, 4, 5, 7), has_nsun=1, nsun=2),     # valid entries beyond the length are ignored
        "idx_with_dark_columns": ix(1, 3, 6),                             # the list wins over prmu0 <= 0
        "idx_ignores_column_range": dict(ix(1, 8), jcs=3, jce=6),
        "length_without_idx": dict(has_nsun=1, nsun=1),                   # ICON searches itself: nsun is overwritten
        "no_sunlit_column": dict(has_nsun=1, nsun=0),
        "idx_length_zero": dict(ix(1, 2), has_nsun=1, nsun=0),
        "idx_empty": ix(),
        "all_dark": dict(prmu0=np.array([-0.5, 0.0, -0.0, -1.0, -1e-300, -0.2, 0.0, -0.9])),
        "with_error_code": dict(has_err=1),
    }


def _srbc(info, a, tto2, **over):
    n, k = a["p"].shape
    return {**dict(kbdim=n, klev=k, jcs=1, jce=n, nidx=0, has_idx=0, has_nsun=0, nsun=0, has_start=0, istart=0, has_end=0,
                   iend=0, has_err=1, solvar_type=info["norm"], solvar_data=info["lean"], ppf=a["p"], prmu0=a["mu0"],
                   am=a["am"], cp=a["cp"], zo2=a["v_o2"], tto2=tto2, idx=np.zeros(0, dtype=np.int32)), **over}


def _euv(info, a, **over):
    n, k = a["p"].shape
    return {**dict(kbdim=n, klev=k, jcs=1, jce=n, nidx=0, has_idx=0, has_nsun=0, nsun=0, has_start=0, istart=0, has_end=0,
                   iend=0, has_err=1, orbit_type=info["vsop87"], solvar_type=info["norm"], solcyc_type=info["day27"],
                   lyr_perp=0, yr_perp=-99999, **KEPLER, idate=np.array(DATE, dtype=np.int32), prmu0=a["mu0"],
                   zo2=a["v_o2"], zn2=a["v_n2"], zo=a["v_o"], tto2=a["above_o2"], ttn2=a["above_n2"], ttox=a["above_o"],
                   amu=a["am"], cp=a["cp"], idx=np.zeros(0, dtype=np.int32)), **over}


def _no(a, **over):
    n, k = a["p"].shape
    return {**dict(kbdim=n, klev=k, jcs=1, jce=n, has_start=0, istart=0, has_end=0, iend=0, zo=a["v_o"], zno=a["v_no"],
                   cp=a["cp"], tm1=a["t"], apm1=a["p"], amu=a["am"]), **over}


def small(info):
    a = atmosphere(info, 11, ncol=8, nlev=10)
    return {**a, "mu0": OPT_MU0}


def _grid(mu0, *axes):
    """One column per mu0; the levels run through all combinations of the axes (last axis fastest)."""
    g = [x.ravel() for x in np.meshgrid(*axes, indexing="ij")]
    return [np.broadcast_to(x, (len(mu0), x.size)).copy() for x in g]


OWN_SEARCH = dict(has_idx=0, nidx=0, idx=np.zeros(0, dtype=np.int32))        # ICON picks the columns with prmu0 > 0
ALL_MU0 = np.array([1.0, 0.5, 0.0123, 1.0e-3, *near(MU0_MIN), 1.0e-300, 0.0, -0.0, -0.25])


def _varied_air(seed, shape):
    rng = np.random.default_rng(seed)
    return dict(am=r7(rng.uniform(16.0, 32.0, shape)), cp=r7(rng.uniform(900.0, 1500.0, shape)))


def srbc_edges(info):
    p, n2 = _grid(ALL_MU0, [*near(P_BREAKS[0]), *near(P_BREAKS[1]), 100.0, 3.0, 0.5, 0.05, 1.0e-3, 1.0e-6],
                  [*near(N2_BREAK), 0.1, 1e3, 1e8, 1e12, 1e15, 1e17, 5e17, 2e18, 1e19, 1e20, 1e21, 1e22, 1e23, 1e25, 1e30])
    a = dict(p=p, mu0=ALL_MU0, v_o2=np.full(p.shape, 0.21), **_varied_air(3, p.shape))
    n = len(ALL_MU0)
    return _srbc(info, a, n2, has_idx=1, nidx=n, idx=np.arange(1, n + 1, dtype=np.int32))


def srbc_cases(info):
    a = atmosphere(info, 1)
    acts = dict(norm=(info["norm"], info["lean"]), low_rottman=(info["low"], info["rottman"]),
                low_lean=(info["low"], info["lean"]), high_rottman=(info["high"], info["rottman"]),
                high_lean=(info["high"], info["lean"]))
    calls = {k: dict(solvar_type=t, solvar_data=d) for k, (t, d) in acts.items()}
    yield "srbc_layer_column", "srbc", _srbc(info, a, a["layer_o2"]), (), calls        # what ICON's caller passes
    yield "srbc_column_above", "srbc", _srbc(info, a, a["above_o2"]), (), calls
    yield "srbc_edges", "srbc", srbc_edges(info), (), {**calls, "norm_own_search": OWN_SEARCH}
    b = small(info)
    bad = {"error_transient": dict(solvar_type=info["transient"], has_err=1),
           "error_data_low": dict(solvar_type=info["low"], solvar_data=3, has_err=1),
           "error_data_high": dict(solvar_type=info["high"], solvar_data=0, has_err=1),
           "norm_ignores_data": dict(solvar_type=info["norm"], solvar_data=3, has_err=1),
           "invalid_without_error_code": dict(solvar_type=info["transient"])}
    yield ("srbc_options", "srbc", _srbc(info, b, b["layer_o2"], has_err=0), (),
           {"all_absent": {}, **LEVELS, **sunlit_calls(), **bad})
    z = dict(p=np.array([[1.0e-5, 1.0e-1, 10.0]] * 2), mu0=np.array([1.0, 0.3]), am=np.full((2, 3), 29.0),
             cp=np.full((2, 3), 1004.0), v_o2=np.array([[0.0] * 3, [0.21] * 3]))
    yield "srbc_zero_column", "srbc", _srbc(info, z, np.zeros((2, 3))), (), calls                     # 0/0, hard form only


def euv_edges(info):
    """All three columns over many decades (with the range where exp() leaves the normal numbers), zero mixing ratios."""
    col = np.array([0.0, 1.0, 1e10, 1e14, 1e16, 1e17, 3e17, 1e18, 1e19, 4e19, 7.2e19, 1e20, 3e20, 7.2e20, 1e22, 1e30])
    rng = np.random.default_rng(5)
    v = r7(rng.dirichlet([1.0, 1.0, 1.0], 3 * col.size))
    v[::7, 0], v[3::7, 1], v[5::7, 2], v[-1] = 0.0, 0.0, 0.0, 0.0
    f = np.array([[1.0, 1.0, 1.0], [0.2, 0.7, 0.1], [0.05, 0.3, 0.9]])
    n = len(ALL_MU0)
    lev = np.concatenate([col[:, None] * w for w in f])
    a = dict(p=np.zeros((n, lev.shape[0])), mu0=ALL_MU0, **_varied_air(6, (n, lev.shape[0])))
    for j, g in enumerate(GASES):
        a["v_" + g], a["above_" + g] = (np.broadcast_to(x[:, j], (n, lev.shape[0])).copy() for x in (v, r7(lev)))
    return _euv(info, a, has_idx=1, nidx=n, idx=np.arange(1, n + 1, dtype=np.int32))


def euv_single(info):
    """Only one gas emits heat and only one gas absorbs (every pair): a mismatch names its own term."""
    a = atmosphere(info, 7, ncol=4, nlev=9)
    a["mu0"] = np.array([1.0, 0.4, 0.05, 0.75])
    for k, (heats, absorbs) in enumerate((h, b) for h in GASES for b in GASES):
        for g in GASES:
            a["v_" + g][:, k] = [0.3, 0.6, 0.9, 1.0] if g == heats else 0.0
            a["above_" + g][:, k] = [1e16, 3e17, 2e17, 1e18] if g == absorbs else 0.0
    return _euv(info, a)


DATES = [(1990, 1, 1, 0, 0, 0, 0), (1990, 1, 7, 18, 0, 0, 0), (1990, 1, 14, 12, 0, 0, 0), (1990, 1, 21, 6, 0, 0, 0),
         (1990, 1, 28, 0, 0, 0, 0), (1989, 12, 25, 3, 0, 0, 0), (1850, 1, 1, 0, 0, 0, 0), (2000, 2, 29, 23, 59, 59, 999),
         (2016, 6, 21, 12, 0, 0, 0), (2016, 12, 31, 23, 59, 59, 500), (2026, 12, 24, 17, 45, 10, 0), (2100, 7, 4, 6, 1, 2, 3)]


def euv_cases(info):
    lo, no, hi = info["low"], info["norm"], info["high"]
    std, d27, kep = info["std"], info["day27"], info["kepler"]

    def date(*v):
        return np.array(v, dtype=np.int32)
    a = atmosphere(info, 2)
    runs = {
        "default": {},                                                                       # mo_upatmo_nml.f90:278-287
        "low_std_perihelion": dict(solvar_type=lo, solcyc_type=std, idate=date(2000, 1, 3, 5, 0, 0, 0)),
        "low_day27": dict(solvar_type=lo, idate=date(1990, 1, 21, 6, 0, 0, 0)),              # negative phase
        "high_day27": dict(solvar_type=hi, idate=date(1990, 1, 7, 18, 0, 0, 0)),             # largest flux
        "high_std": dict(solvar_type=hi, solcyc_type=std),
        "norm_std": dict(solcyc_type=std),
        "kepler": dict(orbit_type=kep, idate=date(2026, 12, 24, 17, 45, 10, 0)),
        "kepler_eccentric": dict(orbit_type=kep, solvar_type=hi, solcyc_type=std, cecc=0.3, clonp=100.0),
        "perpetual_1992": dict(solvar_type=lo, lyr_perp=1, yr_perp=1992, idate=date(2004, 10, 7, 3, 0, 0, 0)),
    }
    sp = ("heat",)
    yield "euv_columns", "euv", _euv(info, a), sp, runs
    yield "euv_single_gas", "euv", euv_single(info), sp, None
    yield "euv_edges", "euv", euv_edges(info), sp, {"list": {}, "own_search": OWN_SEARCH}
    b = small(info)
    yield ("euv_options", "euv", _euv(info, b, has_err=0), sp,
           {"all_absent": {}, **LEVELS, **sunlit_calls(), "other_cycle_number_is_std": dict(solcyc_type=0),
            "cycle_std": dict(solcyc_type=std)})
    # invalid options: ICON goes on with an unset flux index or distance, so only the error code is defined
    yield "euv_errors", "euv_error", _euv(info, b), (), {
        "solvar": dict(solvar_type=info["transient"]), "orbit": dict(orbit_type=3),
        "both": dict(solvar_type=info["transient"], orbit_type=0), "none": {},
        "solvar_without_code": dict(solvar_type=info["transient"], has_err=0), "orbit_without_code": dict(orbit_type=3, has_err=0)}
    yield ("euv_flux", "euv_flux", dict(solvar_type=no, solcyc_type=d27, idate=date(*DATE)), ("flux",),
           {f"solvar{s}_cycle{c}_date{k}": dict(solvar_type=s, solcyc_type=c, idate=date(*d))
            for s in (no, lo, hi) for c in (std, d27) for k, d in enumerate(DATES) if c == d27 or k == 0})
    yield ("euv_flux_sq", "euv_flux_sq", dict(solvar_type=no, has_err=1), (),
           {"norm": {}, "low": dict(solvar_type=lo), "high": dict(solvar_type=hi)})
    yield ("euv_flux_sq_error", "euv_flux_sq_error", dict(solvar_type=info["transient"], has_err=1), (),
           {"with_code": {}, "without_code": dict(has_err=0)})
    yield ("sun", "sun", dict(idate=date(*DATE), orbit_type=info["vsop87"], lyr_perp=0, yr_perp=-99999, **KEPLER), (),
           {f"{o}_date{k}": dict(orbit_type=info[o], idate=date(*d)) for o in ("vsop87", "kepler") for k, d in enumerate(DATES)})


def no_edges():
    """NO cooling cell by cell: both regimes of k10 [O] against a10 = 13.3 1/s, cold and hot, zero O, zero NO."""
    t = np.array([50.0, 130.0, 200.0, 288.15, 700.0, 1500.0, 3000.0])
    p, vo, vno = _grid(t, [1e-8, 1e-5, 1e-3, 0.03, 1.0, 100.0, 1e5], [0.0, 1e-12, 1e-4, 0.02, 0.4, 1.0], [0.0, 1e-9, 3e-6, 1e-3])
    a = dict(p=p, v_o=vo, v_no=vno, t=np.broadcast_to(t[:, None], p.shape).copy(), **_varied_air(9, p.shape))
    return _no(a)


def no_cases(info):
    yield "no_columns", "no", _no(atmosphere(info, 4)), (), None
    yield "no_edges", "no", no_edges(), (), None
    yield "no_options", "no", _no(small(info)), (), {"all_absent": {}, **LEVELS}


def cases(info):
    yield from srbc_cases(info)
    yield from euv_cases(info)
    yield from no_cases(info)


def expected_mask(entry, kw):
    """Which cells ICON's loops compute (0 elsewhere), written down from the Fortran text: srbc:75-145, euv:215-264."""
    n, k = kw["kbdim"], kw["klev"]
    lev = np.zeros(k, bool)
    s = min(max(1, kw["istart"]), k) if kw["has_start"] else 1
    e = min(max(1, kw["iend"]), k) if kw["has_end"] else k
    lev[s - 1:e] = True
    col = np.zeros(n, bool)
    if entry == "no":
        col[kw["jcs"] - 1:kw["jce"]] = True
    elif not (kw["has_nsun"] and kw["nsun"] < 1):
        if kw["has_idx"]:
            col[kw["idx"][:kw["nsun"] if kw["has_nsun"] else None] - 1] = True
        else:
            col[kw["jcs"] - 1:kw["jce"]] = kw["prmu0"][kw["jcs"] - 1:kw["jce"]] > 0.0
    return col[:, None] & lev[None, :]


def expected_error(entry, kw):
    """The error code ICON leaves behind, written down from the Fortran text (srbc:69, :147-169; euv:262-277, :358, :435)."""
    if not kw["has_err"]:
        return NO_ERR
    ok = kw["solvar_type"] in (1, 2, 3)
    if entry.startswith("euv_flux_sq"):
        return NO_ERR if ok else 2                           # INTENT(INOUT), set only on failure
    if not expected_mask(entry, kw).any():
        return 0                                             # returns before it looks at the options
    if entry == "srbc":
        return 0 if ok and (kw["solvar_type"] == 1 or kw["solvar_data"] in (1, 2)) else 1
    return 1 if kw["orbit_type"] not in (1, 2) else 0 if ok else 2


def reach(entry, kw):
    """Census lines 'site: below / at / above' of the switches on model state, over the computed cells."""
    def count(label, x, x0, m):
        x = np.broadcast_to(x, m.shape)[m]
        return f"{label}: {int((x < x0).sum())} / {int((x == x0).sum())} / {int((x > x0).sum())}"
    if entry not in ("srbc", "euv"):
        return []
    m, mu = expected_mask(entry, kw), kw["prmu0"][:, None]
    out = [count("prmu0 against 0", mu, 0.0, m)]
    if entry == "srbc":
        n2 = kw["tto2"] * (1.0 / np.maximum(MU0_MIN, mu))
        out += [count("prmu0 against 1e-10", mu, MU0_MIN, m), count("ppf against 1 Pa", kw["ppf"], P_BREAKS[0], m),
                count("ppf against 1e-2 Pa", kw["ppf"], P_BREAKS[1], m), count("n2 against 1e18", n2, N2_BREAK, m)]
    return out
