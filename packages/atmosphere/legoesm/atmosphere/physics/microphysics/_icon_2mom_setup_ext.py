"""ICON 2026.10 two-moment particle helpers and coefficient setup.

The four state helpers accept JAX arrays. Coefficient routines are host
float64 setup, not traced. See the rem_b/RULES_setup.md audit for source
locations, oracle fixtures, and the hard-limit recipe.
The rain shape switch is C1 by construction, not smoothed.

KNOWN DIFFERENCES (default widths, against compiled ICON):
* Normalized diameter replaces ICON's lower and upper hard clamps with C1
  forms. The maximum absolute gaps on the fixtures are 0.004766458547146621
  for the lower clamp and 0.002499999999999947 for the upper clamp.
  Set `positive_part_rel_width` and `limiter_rel_width` to zero for ICON.
* Liquid water fraction replaces ICON's upper and lower hard clamps with C1
  forms. The maximum absolute gaps are 0.002499999999999947 (upper) and
  0.00128 (lower). Set `limiter_rel_width` and `positive_part_rel_width`
  to zero for ICON.
"""

from __future__ import annotations

import math

import jax.numpy as jnp

from legoesm.core.smooth import stable_div

from . import _icon_2mom as kernel
from . import _icon_2mom_tables as tables
from .icon_switches import fmax, if_

__physics_contract__ = {
    "summary": "ICON particle geometry and liquid fraction with host-side size-distribution setup",
    "inputs": {"D": "m", "D_m": "m", "q": "kg/m^3", "l": "kg/m^3", "i": "1", "j": "1"},
    "outputs": {
        "mass": "kg",
        "dnorm": "1",
        "lwf": "1",
        "mue": "1",
        "coefficients": "field dependent",
    },
    "sign_convention": "Positive diameters and masses, fractions dimensionless",
    "conserves": ["none"],
    "differentiable": True,
    "reference": "ICON 7de853356c, mo_2mom_mcrph_setup.f90",
    "idealized_test": "Hard helpers match ICON bitwise and smooth switches pass gradient checks",
}

_gamma = tables._gamma
_log10 = jnp.log10
_LWF_EPS = 1e-20  # ICON particle_lwf_idx denominator regularization
_MEANMASS_EPS = {"mm_eps": 1e-20}  # ICON particle_meanmass, added to the number
_RAIN_LEFT_SCALE = 4.0  # ICON rain_mue_dm_relation, left-arm tanh argument
_DIAG_KINETIC_FACTOR = 0.5  # coeff-ok: ICON hail kinetic energy factor
# mo_2mom_mcrph_setup.f90:61–62
_CLOUD_TYPE_DEFAULT_GSCP4 = 2600
_CCN_TYPE_GSCP4 = 7
_CLOUD_TYPE_DEFAULT_GSCP5 = 2600
_CCN_TYPE_GSCP5 = 8
_CCN_CASES = {
    1: dict(ncn0=200.0e6, nmin=10.0e6, lsigs=0.0, r2=0.0, etas=0.0),
    6: dict(ncn0=100.0e6, etas=0.9),
    8: dict(ncn0=1700.0e6, lsigs=0.2, etas=0.7),
    9: dict(ncn0=3200.0e6, lsigs=0.2, etas=0.7),
}


def particle_mass(p, diameter):
    """Mass from diameter using the inverse power law.

    Requires D > 0. ICON's shedding callers floor D at the configured
    shedding diameter. D = 0 gives a NaN gradient because LOG(0) is -inf
    in the source expression.
    """
    return kernel._exp((1.0 / p["b_geo"]) * kernel._log(diameter / p["a_geo"]))


def particle_meanmass(p, q, n, sw):
    """Mean particle mass q / (n + 1e-20), limited to [x_min, x_max] of the particle.

    ICON does not cut off negative numbers: for q > 0 its result jumps from x_max to x_min where n falls below -1e-20 (for
    q < 0 from x_min to x_max).  ``limiter_rel_width`` = w > 0 makes the two limits C1 and spreads this jump over
    -w |q| / x_max < n + 1e-20 < 0; no n >= 0 is affected by the latter.  Recorded gaps: ``icon_hail_radar_diagnostics``."""
    if sw.w["limiter_rel_width"] == 0:
        return kernel._meanmass(_MEANMASS_EPS, q, n, p["x_min"], p["x_max"], sw)
    number, few = n + _MEANMASS_EPS["mm_eps"], jnp.abs(q) / p["x_max"]
    # Quotient at most 4 x_max in size, where the limits give exactly x_max or x_min at every legal width: this bound never
    # reaches the result.  Without it the derivative by a tiny number overflows in float32.
    least = jnp.where(few > 0.0, few / 4.0, 1.0)
    divisor = jnp.where(jnp.abs(number) <= few / 4.0, jnp.where(number < 0.0, -least, least), number)
    x = sw.min(sw.max(stable_div(q, divisor), p["x_min"]), p["x_max"])
    at_zero = jnp.where(q > 0.0, p["x_max"], p["x_min"])
    return jnp.where(number < 0.0, if_(sw.le("limiter_rel_width", number >= 0.0, -number, few), at_zero, x), x)


def particle_diameter(p, x):
    """Diameter from mass, a_geo x^b_geo. Requires x > 0."""
    return kernel._diameter({"p_a_geo": p["a_geo"], "p_b_geo": p["b_geo"]}, "p", x)


def particle_normdiameter(p, diameter, sw):
    """Normalize diameter using the particle's liquid-water fit.

    Requires D > 0. ICON callers pass diameters of clamped mean masses.
    D = 0 gives a NaN gradient because ICON's LOG10(0) is -inf.
    """
    log_d = _log10(diameter * p["lwf_cnorm1"])
    offset = p["lwf_cnorm2"]
    factor = p["lwf_cnorm3"]
    dnorm = (log_d + offset) * factor
    lower = sw.pos(fmax(dnorm, 0.0), dnorm, (jnp.abs(log_d) + jnp.abs(offset)) * jnp.abs(factor))
    return sw.min(lower, 1.0)


def particle_lwf_idx(liquid, q, i, j, sw):
    """Liquid water fraction at zero-based array indices `i, j`.

    Assumes 0 <= liquid <= q. Outside this domain the unclamped quotient's
    derivative with respect to q, -liquid/(q + 1e-20)^2, can be large.
    """
    lwf = liquid[i, j] / (q[i, j] + _LWF_EPS)
    upper = sw.min(lwf, 1.0)
    return sw.pos(fmax(upper, 0.0), upper, 1.0)


def rain_mue_dm_relation(c, diameter, sw):
    """Shape parameter for the rain size distribution at mean diameter D_m.

    Both ICON arms equal cmu4 with zero slope at D_m = cmu3. The exact
    switch retains the unused `sw` argument for callers.
    """
    threshold = c["cmu3"]
    delta = c["cmu2"] * (diameter - threshold)
    scaled_delta = _RAIN_LEFT_SCALE * delta
    left = c["cmu0"] * kernel._tanh(scaled_delta * scaled_delta) + c["cmu4"]
    right = c["cmu1"] * kernel._tanh(delta * delta) + c["cmu4"]
    return jnp.where(diameter <= threshold, left, right)


def _g_ratio(p):
    g1, g2 = tables._g12(p)
    return g1 / g2


def fracmoment_gamma(p, fexp):
    g1, g2 = tables._g12(p)
    return _gamma((fexp + p["nu"] + 1.0) / p["mu"]) / g1 * (g1 / g2) ** float(fexp)


def fracmoment_gamma_explog(p, fexp):
    g1, g2 = tables._g12(p)
    factor = math.exp(fexp * math.log(g1 / g2))
    return _gamma((fexp + p["nu"] + 1.0) / p["mu"]) / g1 * factor


def lambda_gamma(p, x):
    return (_g_ratio(p) * x) ** (-p["mu"])


def _moment_g(p, order):
    return _gamma((p["nu"] + order + 1.0) / p["mu"])


def coll_delta_aa_pm_fix(pa, pb, n, m):
    return _g_ratio(pa) ** (2.0 * pa["b_geo"]) / (_moment_g(pa, n) * _moment_g(pb, m))


def coll_delta_ab_pm_fix(pa, pb, n, m):
    return (
        2.0
        * _g_ratio(pa) ** pa["b_geo"]
        * _g_ratio(pb) ** pb["b_geo"]
        / (_moment_g(pa, n) * _moment_g(pb, m))
    )


def coll_theta_aa_pm_fix(pa):
    return _g_ratio(pa) ** (2.0 * pa["b_vel"])


def coll_theta_ab_pm_fix(pa, pb):
    return 2.0 * _g_ratio(pa) ** pa["b_vel"] * _g_ratio(pb) ** pb["b_vel"]


def coll_delta_aa_pm_bfull_fix(pa, pb, n, m):
    return _g_ratio(pa) ** (2.0 * pa["b_geo"]) / _moment_g(pa, n)


def coll_delta_bb_pm_bfull_fix(pa, pb, n, m):
    return coll_delta_aa_pm_fix(pa, pb, n, m) * _gamma(
        (pb["nu"] + 2.0 * pb["b_geo"] + m + 1.0) / pb["mu"]
    )


def coll_delta_ab_pm_bfull_fix(pa, pb, n, m):
    return coll_delta_ab_pm_fix(pa, pb, n, m) * _gamma(
        (pb["nu"] + pb["b_geo"] + m + 1.0) / pb["mu"]
    )


def coll_theta_aa_pm_bfull_fix(pa):
    return coll_theta_aa_pm_fix(pa)


def coll_theta_bb_pm_bfull_fix(pb, m):
    nu, b_geo, b_vel, mu = (pb[k] for k in ("nu", "b_geo", "b_vel", "mu"))
    return (
        coll_theta_aa_pm_fix(pb)
        * _gamma((nu + 2.0 * b_geo + 2.0 * b_vel + m + 1.0) / mu)
        / _gamma((nu + 2.0 * b_geo + m + 1.0) / mu)
    )


def coll_theta_ab_pm_bfull_fix(pa, pb, m):
    nu, b_geo, b_vel, mu = (pb[k] for k in ("nu", "b_geo", "b_vel", "mu"))
    return (
        coll_theta_ab_pm_fix(pa, pb)
        * _gamma((nu + 2.0 * b_geo + b_vel + m + 1.0) / mu)
        / _gamma((nu + 2.0 * b_geo + m + 1.0) / mu)
    )


def momarg_coll(p, n, c1, c2, c3, c4):
    return (c1 * p["nu"] + c2 * p["b_geo"] + c3 * p["b_vel"] + c4 * n + 1.0) / p["mu"]


def momargs_coll_gam(p, n):
    return tuple(
        momarg_coll(p, n, 1.0, geo, vel, 1.0)
        for geo, vel in ((0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (2.0, 1.0), (2.0, 2.0))
    )


def D_average_factor(p):  # noqa: N802 — ICON routine name
    return fracmoment_gamma(p, p["b_geo"])


def setup_cloud_autoconversion_sb(cloud, cloud_coeffs):
    """Return k_au and k_sc, reading the incoming c_z in the generalized arm."""
    nu, mu, x_max = (cloud[k] for k in ("nu", "mu", "x_max"))
    kc = tables._KC_AUTOCON
    if mu == 1.0:
        nu1 = nu + 1.0
        k_au = kc / x_max * tables._AU_TWENTIETH * (nu + 2.0) * (nu + 4.0) / (nu1 * nu1)
        k_sc = kc * (nu + 2.0) / nu1
    else:
        g1, g2 = tables._g12(cloud)
        g3 = _gamma((nu + 3.0) / mu)
        g4 = _gamma((nu + 4.0) / mu)
        k_au = (
            kc
            / x_max
            * tables._AU_TWENTIETH
            * (2.0 * g4 * g2 * (g1 * g1) - 1.0 * (g3 * g3) * (g1 * g1))
            / ((g2 * g2) * (g2 * g2))
        )
        k_sc = kc * cloud_coeffs["c_z"]
    return dict(k_au=k_au, k_sc=k_sc)


def _setup_particle_coll_pm(pa, pb, bfull):
    # Matrix rows and columns keep ICON's moment indices (0, 1).
    moma = tuple(momargs_coll_gam(pa, n) for n in range(2))
    momb = tuple(momargs_coll_gam(pb, m) for m in range(2))
    if bfull:
        delta_aa_fn = coll_delta_aa_pm_bfull_fix
        delta_bb_fn = coll_delta_bb_pm_bfull_fix
        delta_ab_fn = coll_delta_ab_pm_bfull_fix
        theta_aa_value = coll_theta_aa_pm_bfull_fix(pa)
        theta_bb_row = tuple(coll_theta_bb_pm_bfull_fix(pb, m) for m in range(2))
        theta_ab_row = tuple(coll_theta_ab_pm_bfull_fix(pa, pb, m) for m in range(2))
    else:
        delta_aa_fn = coll_delta_aa_pm_fix
        delta_ab_fn = coll_delta_ab_pm_fix

        def delta_bb_fn(a, b, n, m):
            return coll_delta_aa_pm_fix(b, a, m, n)

        theta_aa_value = coll_theta_aa_pm_fix(pa)
        theta_bb_row = (coll_theta_aa_pm_fix(pb),) * 2
        theta_ab_row = (coll_theta_ab_pm_fix(pa, pb),) * 2

    def matrix(fn):
        return tuple(tuple(fn(pa, pb, n, m) for m in range(2)) for n in range(2))

    return dict(
        moma=moma,
        momb=momb,
        delta_aa=matrix(delta_aa_fn),
        delta_bb=matrix(delta_bb_fn),
        delta_ab=matrix(delta_ab_fn),
        theta_aa=((theta_aa_value,) * 2,) * 2,
        theta_bb=(theta_bb_row,) * 2,
        theta_ab=(theta_ab_row,) * 2,
        lamfakt_a=(_gamma(moma[1][0]) / _gamma(moma[0][0])) ** pa["mu"],
        lamfakt_b=(_gamma(momb[1][0]) / _gamma(momb[0][0])) ** pb["mu"],
    )


def setup_particle_coll_pm_type1(pa, pb):
    """Partial moments for both collision partners."""
    return _setup_particle_coll_pm(pa, pb, bfull=False)


def setup_particle_coll_pm_type1_bfull(pa, pb):
    """Partial moments for the first partner and full moments for the second."""
    return _setup_particle_coll_pm(pa, pb, bfull=True)


def set_ccn_cloud_type(*, ccn_type=None, n_cn0=None, wcb_min):
    """Return ICON's CCN type, cloud type and CCN coefficients.

    n_cn0 selects the gscp5 defaults by presence. An explicit positive
    ccn_type overrides that choice. wcb_min comes from ICON's module config.
    """
    if n_cn0 is not None:
        selected_ccn_type = _CCN_TYPE_GSCP5
        cloud_type_base = _CLOUD_TYPE_DEFAULT_GSCP5
    else:
        selected_ccn_type = _CCN_TYPE_GSCP4
        cloud_type_base = _CLOUD_TYPE_DEFAULT_GSCP4
    if ccn_type is not None and ccn_type > 0:
        selected_ccn_type = ccn_type
    if selected_ccn_type != 7 and selected_ccn_type not in _CCN_CASES:
        raise ValueError("Invalid value for ccn_type")
    coeffs = dict(tables._CCN)
    if selected_ccn_type != 7:
        coeffs.update(_CCN_CASES[selected_ccn_type])
    coeffs["wcb_min"] = wcb_min
    return selected_ccn_type, cloud_type_base + 10 * selected_ccn_type, coeffs


def setup_diag_coeffs(hail):
    a_vel, b_vel = hail["a_vel"], hail["b_vel"]
    square = a_vel * a_vel
    return dict(
        coeff_v3_kef_hail=(a_vel * square)
        * _DIAG_KINETIC_FACTOR
        * fracmoment_gamma_explog(hail, 3.0 * b_vel + 1.0),
        coeff_v2_kef_hail=3.0
        * square
        * _DIAG_KINETIC_FACTOR
        * fracmoment_gamma_explog(hail, 2.0 * b_vel + 1.0),
        coeff_v1_kef_hail=3.0
        * a_vel
        * _DIAG_KINETIC_FACTOR
        * fracmoment_gamma_explog(hail, b_vel + 1.0),
    )


def init_2mom_scheme_once(inwp_gscp, cfg, cloud_type, ccn_coeffs):
    """Build ICON's run-start tables from the first domain's host configuration."""
    particles = tables.init_2mom_scheme(inwp_gscp, cfg)
    pc = tables._particle_coeffs(particles, cfg)
    coeffs, ints, gamma, estick = tables._scheme_tables(particles, cfg, ccn_coeffs, cloud_type, pc=pc)
    shedding_coeffs, shedding_gamma = {}, {}
    for collector, letter in (("graupel", "g"), ("hail", "h")):
        for collected, suffix in (("cloud", "c"), ("rain", "r")):
            prefix = f"{letter}shed{suffix}"
            pair = setup_particle_coll_pm_type1_bfull(particles[collector], particles[collected])
            shedding_coeffs[prefix] = pair
            for term, index in ((f"d{letter}{letter}", 3), (f"d{letter}r", 2), ("drr", 1),
                                (f"t{letter}{letter}", 5), (f"t{letter}{letter}", 3),
                                (f"t{letter}r", 4)):
                shedding_gamma[f"{prefix}_ltab_{term}_{index:02d}"] = (
                    tables.incgfct_lower_lookupcreate(pair["moma"][0][index - 1]))
    segal_khain = None
    if ints["nuc_c_typ"] > 5:
        lut, axes, spacing = kernel._SK_TABLE
        segal_khain = lut.copy(), tuple(axis.copy() for axis in axes), spacing
    return dict(particles=particles, coefficients=coeffs, ints=ints, gamma=gamma, estick=estick,
                shedding_coefficients=shedding_coeffs, shedding_gamma=shedding_gamma,
                diagnostics=setup_diag_coeffs(particles["hail"]), segal_khain=segal_khain)


# in_coeffs N0 [1/m3], z0 [m], z1e [m] (mo_2mom_mcrph_driver.f90, two_moment_mcrph_init)
_IN_PROFILE = (200.0e6, 3000.0, 1000.0)
# t_cfg_2mom fields (mo_2mom_mcrph_config.f90) the run-start setup does not read.
_CFG_NOT_READ = ("i2mom_solver", "iicephase", "itype_shedding_gh", "llim_gr_prod_rain_riming",
                 "lturb_enhc", "luse_mu_dm_rain", "turb_len")


def two_moment_mcrph_init(inwp_gscp, *, table_directory, cfg_2mom=None):
    """Host initialization for the NWP gscp 4, 5 and 7 call patterns.

    The gscp=5 caller requests both aerosol profiles. This setup builds the
    lookup tables regardless of the later riming shedding switch.
    """
    from ._icon_2mom_dmin_wetgrowth import init_dmin_wg_gr_ltab_equi

    if inwp_gscp not in (4, 5, 7):
        raise ValueError(f"Unknown scheme inwp_gscp={inwp_gscp!r}: the 2-moment setup covers 4, 5 and 7")
    supplied = {name.lower(): value for name, value in (cfg_2mom or {}).items()}  # Fortran names ignore case
    defaults = tables._CFG | dict(ccn_type=-1, ccn_ncn0=tables.CFG_UNSET, iwarmrain=3)
    overrides = {name for fields in tables._PARTICLE_OVERRIDES.values() for name in fields.values()}
    unknown = supplied.keys() - defaults.keys() - overrides - set(_CFG_NOT_READ)
    if unknown:
        raise ValueError(f"Unknown twomom_mcrph_nml names: {sorted(unknown)}")
    cfg = defaults | supplied
    ccn_type, cloud_type, ccn = set_ccn_cloud_type(
        ccn_type=cfg["ccn_type"], n_cn0=0.0 if inwp_gscp == 5 else None, wcb_min=cfg["ccn_wcb_min"])
    cloud_type += cfg["iwarmrain"]
    if cfg["ccn_ncn0"] > tables.CFG_SET_ABOVE:
        ccn["ncn0"] = cfg["ccn_ncn0"]
    setup = init_2mom_scheme_once(inwp_gscp, cfg, cloud_type, ccn)
    setup["ints"].update(ccn_type=ccn_type, cloud_type=cloud_type)
    setup["dmin"] = {sp: init_dmin_wg_gr_ltab_equi(sp, setup["particles"][sp], table_directory)
                     for sp in ("graupel", "hail")}
    setup["aerosol_profiles"] = ((ccn["ncn0"], ccn["z0"], ccn["z1e"], *_IN_PROFILE)
                                 if inwp_gscp == 5 else ())
    return setup
