"""ICON's stochastic closure for shallow convection: an ensemble of active and passive clouds.

ORACLE. ICON release-2026.10-public (7de853356c), compiled with gfortran 10.2 ``-O0
-ffp-contract=off`` (``.physics-validator/icon_oracle/nwp_stoch_shallow_sde``):
``src/atm_phy_schemes/mo_stoch_sde.f90`` ``shallow_stoch_sde``. Line numbers below are in that file;
T1 to T14 and G1 to G6 are the translation rules and guards of ``RULES.md`` in that directory. The
random numbers and the Poisson draw are those of ``icon_stoch_deep``.

WHAT IT DOES. The bulk closure gives one shallow cloud-base mass flux per cell. This scheme replaces
it by the flux of a random ensemble of clouds of two kinds, active (buoyant) and passive. The number
per m2 and the mass flux per m2 of each kind are carried from step to step. In every step

* births: Poisson draws. 60 % of the bulk flux goes to active, 40 % to passive clouds. The mean flux
  of an active cloud follows from the surface fluxes, the cloud-base height and the moist static
  energy excess, passive clouds have 5e4 kg/s. The flux of each new cloud is a Weibull draw;
* deaths: Poisson draws with mean number * dt / lifetime, the lifetime being 0.33 s * (0.39 * flux
  per cloud)**0.8. Each dying cloud takes a Weibull draw away.

Where convection is not shallow no cloud is born, and the ensemble goes on losing clouds.

THE DEFAULT IS DIFFERENTIABLE, in the way of ``icon_stoch_deep``: a Poisson count n + r rises
smoothly from n to n + 1 around ICON's jump, and n + r clouds stand for the mean of ICON's results
for n clouds (weight 1 - r) and for n + 1 clouds (weight r). This holds for the births, the deaths
and the clouds that are in the cell (at the same flux per cloud), of both kinds, and for the first
clouds of a spin-up. ICON's tests on numbers of clouds ("not above 0.9 is none", "no cloud: spin
up", the cap at 5120 random numbers, counts below zero) are therefore only made at whole numbers.
From whole numbers of clouds (not below 0) and with ``count_width`` alone, one step averaged over
the random numbers that decide the counts is ICON's expected step, and so is its derivative with
respect to the bulk flux, as long as the cap is not reached (behind it ICON uses these numbers a
second time, for fluxes of clouds).

KNOWN DIFFERENCES from ICON at the default widths (RULE 5).
``config._replace(**ICON_NWP_STOCH_SHALLOW_SDE_HARD_LIMIT)`` is ICON, see HARD FORM. Largest
differences on the banked cells (tests/atmosphere/icon_stoch_shallow_smooth_gaps.json) of each width
alone:

* ``count_width`` = 1. One draw from whole numbers of clouds, below the cap: births and deaths up to
  0.5 clouds from ICON's, the number of clouds of a kind up to 0.97, the flux up to 16 times that of
  a mean passive cloud (a cell with 40 active and 50 passive clouds); in a spin-up 0.7 clouds and a
  flux of 1.5; behind the cap 0.94 births, 1.24 deaths and 1.5 clouds in the cell. With the state
  fed back (0.3, 2, 8 and 32 expected active clouds per cell at a bulk flux of 0.05 kg/m2/s, 4000
  cells, steps 201 to 1000 of 300 s) the mean flux is 2.5, 8.4, 2.4 and 0.4 % below ICON's, its
  standard deviation 7 to 14 % lower and the mean number of clouds within 2 %. The mean flux is
  lower because the lifetime depends on the flux per cloud, of which a mean of two cells keeps only
  one. 0.1 keeps it within about 1 % of ICON's, but the derivative of the fed-back state is then
  much noisier: after 40 steps the mean over 32000 cells of 2.5 or 5 km is lost in it.
* Cells hold parts of clouds, which ICON's cannot. If ICON is given such a cell, it lets none of
  less than 0.9 clouds die, removes their flux and does not count less than 0.1; the default lets
  them die, keeps and counts them, and with ``spinup`` a cell with less than one cloud of each kind
  spins up in part. Largest, ``count_width`` alone: 1.76 deaths where ICON has none (0.9 clouds of
  each kind given, the active ones nearly without flux; ``comparison_rel_width`` lets these live), a
  kept flux of 27 mean passive clouds (all that was given), and in a spin-up 78 clouds, the active
  ones with the flux of 84 mean passive clouds, where ICON has none (0.001 clouds given).
* At a whole number of clouds the result is continuous, but its derivative with respect to the
  cloud number is the slope towards the next or the previous cloud (round-off decides).
* ``comparison_rel_width`` = 0.01. ICON uses the formula for the flux of an active cloud where both
  surface fluxes are upward, else 78643 kg/s, and the two do not meet; here they are blended over
  the first 1 W/m2 of upward flux. Largest: the Weibull scale of new active clouds differs by 1.07
  times the flux of a mean passive cloud at 0.3 W/m2, by 1.9e8 times where 1e-10 W/m2 and the
  smallest ``mse_excess`` make ICON's formula huge; the births by 88 where 1e-10 W/m2 and a negative
  ``mse_excess`` put it on its floor. In ICON clouds without flux live on and those with little flux
  all die in the step; here the change is spread over 0 to 5 kg/s per cloud. Largest: 8652 expected
  deaths fewer of 9656 passive clouds with 1 kg/s each and, after the cap, 8273 of 24831 clouds in
  that cell. The flux of less than 0.01 clouds fades to 0 with their number. With ``count_width`` 0
  ICON's tests at 0.9 and 0.1 clouds are steps from 0.9 to 0.91 and from 0.09 to 0.1: up to the
  whole flux of the cell (27 mean passive clouds) and 0.1 clouds.
* ``limiter_rel_width`` = 0.01: expected deaths 0.25 % lower where their number equals that of the
  clouds; active flux 25 kg/s higher at the floor of 1e4 kg/s (which upward surface fluxes and a
  positive ``mse_excess`` never reach). Largest on the banked cells: 0.0061 of 5 deaths, 12 kg/s.
* ``positive_part_rel_width`` = 0.01: a flux below 0.01 of a mean passive cloud's is up to 0.0015 of
  it lower. With ``count_width`` 0 also a number below 0.01 clouds, by up to 0.0015; ``cell_clouds``
  is then 0 in place of 0.1 where that takes the sum below ICON's threshold of 0.1.

The derivative with respect to an expected count has the mean 1, but it comes from the draws that
fall into a step: at an expected count of 3 from 78 % of them (rms 1.4; at ``count_width`` 0.1 from
8 %, rms 4.5).

HARD FORM. With every width 0 this is ICON's arithmetic and evaluation order, bitwise equal to the
compiled routine on the banked fixtures when ``exp`` / ``log`` / ``pow`` / ``tgamma`` are glibc's
and XLA runs with ``--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp``. One exception: XLA
on x86 reads subnormal numbers as 0, so a cloud flux below 2.2e-308 counts as none, and a surface
flux that small as not upward (T14). The counts are then constants for the gradient. An undefined
(NaN) surface flux of a shallow cell gives NaN at every width; ICON would go on with 78643 kg/s
where the other flux is not upward.

RANDOM NUMBERS. The scheme takes its uniform numbers ``u`` in [0, 1) as an input array, ``u[..., k
- 1]`` = ICON's ``rn_u(k)``: k = 1, 50, 100, 150 decide the active births, active deaths, passive
births and passive deaths, k = 200, 201 the clouds of a spin-up, and one number per cloud follows
from k = 201 on (202 in a spin-up): active born, active dying, passive born, passive dying. Every
element must hold a number, also those that are not used; they are constants for the gradient.
ICON's own stream for an integer seed per cell is
``icon_minstd_uniform(icon_minstd_state(seed))[1]``; any other source of uniform numbers can be
used.

DOUBLE PRECISION. The scheme computes in float64 and refuses to run without ``jax_enable_x64``.
"""
from __future__ import annotations

import itertools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gamma as _gamma
from legoesm import constants
from legoesm.atmosphere.physics.convection.icon_stoch_deep import N_STREAMS, icon_poisson
from legoesm.atmosphere.physics.microphysics.icon_switches import (
    Switches,
    and_,
    as_weight,
    fmax_gf10,
    fmin_gf10,
    if_,
    nonzero,
    not_,
)
from legoesm.core.smooth import max_rel, min_rel, stable_div, validate_smoothing_width

__physics_contract__ = {
    "summary": (
        "ICON's stochastic closure for shallow convection (cloud ensemble, SDE form): random "
        "births, deaths and mass fluxes of single active and passive clouds perturb the bulk "
        "cloud-base mass flux"
    ),
    "inputs": {
        "mass_flux_bulk": "kg/m^2/s", "ktype": "1 (convection type, 2 = shallow)",
        "cell_area": "m^2", "sensible_heat_flux": "W/m^2", "latent_heat_flux": "W/m^2",
        "temperature": "K", "geopotential_base": "m^2/s^2", "mse_excess": "m/s^2 J/kg",
        "cloud_number": "1/m^2", "cloud_mass_flux": "kg/m^2/s",
        "u": "1 (uniform random numbers in [0, 1))", "dt": "s",
    },
    "outputs": {
        "cloud_number": "1/m^2", "cloud_mass_flux": "kg/m^2/s", "mass_flux": "kg/m^2/s",
        "cell_clouds": "1", "birth_mean": "1", "births": "1", "deaths": "1",
        "mass_flux_born": "kg/m^2/s", "mass_flux_died": "kg/m^2/s", "born_scale": "kg/s",
        "died_scale": "kg/s", "death_mean": "1",
    },
    "sign_convention": (
        "mass fluxes positive upward; surface heat fluxes NEGATIVE into the atmosphere (ICON); "
        "mass_flux_born and mass_flux_died both >= 0; new flux = old flux + born - died, larger "
        "where the clip at 0 acts; not counted: the first clouds of a spin-up, and in the smooth "
        "form a given flux without a cloud, what fades with the last part of a cloud (below 0.01 "
        "clouds at the default comparison_rel_width) and what the smooth clip takes away (up to "
        "0.0015 passive clouds' flux at the default positive_part_rel_width)"
    ),
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "ICON release-2026.10-public 7de853356c mo_stoch_sde.f90; Sakradzija et al. (2015, 2016); "
        "Sakradzija and Hohenegger (2017); Sakradzija and Klocke (2018); Machulskaya and Seifert "
        "(2019)"
    ),
    "idealized_test": (
        "from whole numbers of clouds, count_width alone, without the cap: one step averaged over "
        "the numbers that decide the counts is ICON's expected step "
        "(tests/atmosphere/test_icon_stoch_shallow_smooth.py); every width 0: bitwise ICON on the "
        "banked cells under glibc's exp, log, pow, tgamma and fixed XLA flags "
        "(test_icon_stoch_shallow_oracle.py)"
    ),
}

__param_spec__ = {
    "IconStochShallowConfig": {
        "scheme_key": "atm.conv.IconStochShallowConfig",
        "excluded": {
            "weibull_shape": "ICON closure constant (k_wei); tiers/bounds pending",
            "lifetime_factor": "ICON closure constant (alpha_mf); tiers/bounds pending",
            "lifetime_exponent": "ICON closure constant (beta_mf); tiers/bounds pending",
            "active_flux_intercept": "ICON closure constant (m0); tiers/bounds pending",
            "active_flux_slope": "ICON closure constant (C1); tiers/bounds pending",
            "active_fraction": "ICON closure constant (active_fraction); tiers/bounds pending",
            "passive_cloud_mass_flux": "ICON closure constant (mavg1); tiers/bounds pending",
            "count_width": "numerics: RULE 5 smoothing width, 0 = ICON's whole counts",
            "comparison_rel_width": "numerics: RULE 5 smoothing width, 0 = ICON's hard switch",
            "limiter_rel_width": "numerics: RULE 5 smoothing width, 0 = ICON's hard switch",
            "positive_part_rel_width": "numerics: RULE 5 smoothing width, 0 = ICON's hard switch",
        },
        "params": {},
    },
}

_log = jnp.log   # hooks, as _gamma: the oracle comparison swaps in glibc's functions
_pow = jnp.power

# --- random numbers (:299-331, :376-380) ---
_K_BIRTHS, _K_DEATHS = (1, 100), (50, 150)   # rn_u(k) of the counts, active and passive
_K_SPINUP = (200, 201)                 # rn_u(k) of the first active and passive clouds
_K_MIN = 201                           # shortest u: the last number with a fixed place
_INT4_LIMIT = 2.0 ** 31                # first number a 4-byte integer cannot hold (G6)
_CAP_SHARE, _CAP_SHARE_DECAY = 0.25, 0.5   # share of idx per group in the cap (:407, :531)
# --- mean flux of an active cloud (:185-202), Sakradzija and Hohenegger (2017), eq. 12 ---
_BOWEN_MIN = 1.0e-13                   # [-] keeps the Bowen ratio from 0
_VAPOUR_BUOYANCY = 0.608               # [-] R_v/R_d - 1
_LES_LENGTH = 51200.0                  # [m] side of the LES domain behind the two coefficients
_ACTIVE_FLUX_MIN = 1.0e4               # [kg/s]
_SURFACE_FLUX = 100.0                  # [W/m2] smooth form: what comparison_rel_width is a part of
_WEIGHT_MIN = 1.0e-100                 # [-] smooth form: with less weight the formula changes no
#                                        result, but 1 / q^3 in its derivative would overflow
# --- clouds ---
_ONE_CLOUD = float(np.float32(0.9))    # [-] ICON's .9 is a single-precision literal (:167, :346)
_RATE_MIN = 1.0e-10                    # floor of two denominators (:221, :228)
_LITTLE_FLUX = 0.01                    # [-] smooth form: clouds are nearly without flux below
#                                        comparison_rel_width * this * (flux of a passive cloud)
_CLOUDS_DIAG_MIN = 0.1                 # [-] smaller diagnosed cloud numbers are set to 0 (:494)
_DEEP, _SHALLOW = 1, 2                 # ktype


class IconStochShallowConfig(NamedTuple):
    """The constants of the closure (mo_cuparameters.f90:1482-1490; ICON's ``kinv`` is
    1 / ``weibull_shape``) and the widths of the smooth form."""

    weibull_shape: float = 0.8             # [-] of the flux distribution of the clouds (k_wei)
    lifetime_factor: float = 0.33          # [s (kg/s)**-lifetime_exponent] (alpha_mf)
    lifetime_exponent: float = 0.8         # [-] lifetime = factor * flux**exponent (beta_mf)
    active_flux_intercept: float = 3.0e-5  # [kg/m2/s] mean flux of an active cloud (m0) ...
    active_flux_slope: float = 0.13        # [-] ... and its slope with the surface fluxes (C1)
    active_fraction: float = 0.6           # [-] share of the bulk flux of the active clouds
    passive_cloud_mass_flux: float = 5.0e4   # [kg/s] mean flux of a passive cloud (mavg1)
    # --- RULE 5 smoothing widths, 0 = ICON's hard switch ---
    count_width: float = 1.0               # step of a Poisson count from n to n + 1, as a part of
    #                                        the smaller of P(n), P(n + 1); at most 1
    comparison_rel_width: float = 0.01     # C1 steps: upward surface fluxes over width * 100 W/m2,
    #                                        clouds without flux over width * 0.01 * (flux of a
    #                                        passive cloud), no cloud left and 0.1 clouds over width
    #                                        clouds
    limiter_rel_width: float = 0.01        # floor of the active flux, all clouds due to die, two
    #                                        floors 1e-10: C1 band width*(|a| + |b|)
    positive_part_rel_width: float = 0.01  # number, flux >= 0: C1 band of width clouds,
    #                                        width * (flux of a passive cloud)


STOCH_SHALLOW_WIDTH_FIELDS = ("count_width", "comparison_rel_width", "limiter_rel_width",
                              "positive_part_rel_width")
ICON_NWP_STOCH_SHALLOW_SDE_HARD_LIMIT = dict.fromkeys(STOCH_SHALLOW_WIDTH_FIELDS, 0.0)     # ICON


class IconStochShallowOutput(NamedTuple):
    """New state, the two results, and ICON's extra diagnostics (extra_3d).  ``[2, ...]``: axis 0 is
    (active, passive)."""

    cloud_number: jax.Array       # [2, ...] [1/m2] new state (pclnum_a, pclnum_p)
    cloud_mass_flux: jax.Array    # [2, ...] [kg/m2/s] new state (pclmf_a, pclmf_p)
    mass_flux: jax.Array          # [...] [kg/m2/s] perturbed cloud-base mass flux (mfp)
    cell_clouds: jax.Array        # [...] [-] clouds in the cell (clnum); with whole counts 0 below
    #                               0.1
    birth_mean: jax.Array         # [2, ...] [-] expected births in the step
    births: jax.Array             # [2, ...] [-] births after the cap: drawn (whole) or smooth
    deaths: jax.Array             # [2, ...] [-] deaths after the cap, likewise
    mass_flux_born: jax.Array     # [2, ...] [kg/m2/s] added by the new clouds
    mass_flux_died: jax.Array     # [2, ...] [kg/m2/s] removed with the dying clouds
    born_scale: jax.Array         # [2, ...] [kg/s] Weibull scale of new clouds, 0 if not shallow
    died_scale: jax.Array         # [2, ...] [kg/s] Weibull scale of the dying clouds
    death_mean: jax.Array         # [2, ...] [-] expected deaths in the step


def _float(n):
    """Fortran ``FLOAT`` of an integer: single precision, exact up to 2**24."""
    return n.astype(jnp.float32).astype(jnp.float64)


def _groups(n, idx, shallow, n_u):
    """Whole counts ``n`` = (active born, active dying, passive born, passive dying) and ``idx``
    numbers of ``u`` that are used up: the ends ``[5, ...]`` of the four groups of clouds in ``u``,
    after the cap (:395-412, :526-534; T9), by which counts can become negative.  NaN where ICON's
    4-byte integers overflow (G6)."""
    total = idx + n.sum(0)
    # the barrier keeps XLA from dividing by a product with 1/n_u: the ceiling turns that rounding
    # into a whole cloud
    excess = total / jax.lax.optimization_barrier(jnp.float64(n_u)) - 1.0
    cut = jnp.ceil((n + idx * jnp.where(shallow, _CAP_SHARE, _CAP_SHARE_DECAY)) * excess)
    cut = cut.at[::2].multiply(shallow)                                 # no births to cut elsewhere
    fits = (cut.max(0) < _INT4_LIMIT) & (total - cut.sum(0) >= -_INT4_LIMIT)          # G6
    n = jnp.where(total <= n_u, n, jnp.where(fits, n - cut, jnp.nan))   # a NaN spreads to the cell
    ends = [idx]
    for group in n:                                                     # G5: ICON reads rn_u(5121)
        ends.append(jnp.minimum(ends[-1] + group, n_u))
    return jnp.stack(ends)


def _clouds_in_order(ends, log_u, flux, born_power, died_power, kinv, rdxy):
    """Whole counts: ``(flux, flux born, flux died)``, cloud by cloud in ICON's order (:419-459,
    :541-566; T10)."""

    def one_cloud(c, x):
        f, f_new, f_die = c
        k, log_u = x
        inside = (k > ends[:-1]) & (k <= ends[1:])
        born, died = inside[::2], inside[1::2]
        cloud = _pow(-(log_u * jnp.where(born, born_power, died_power)), kinv) * rdxy
        f = jnp.where(born, f + cloud, jnp.where(died, f - cloud, f))
        f_new = jnp.where(born, f_new + cloud, f_new)
        return (f, f_new, jnp.where(died, f_die + cloud, f_die)), None

    zero = jnp.zeros_like(flux)
    numbers = jnp.arange(1.0, log_u.shape[-1] + 1.0), jnp.moveaxis(log_u, -1, 0)
    return jax.lax.scan(one_cloud, (flux, zero, zero), numbers)[0]


def _whole_neighbours(x, upper):
    """``(n, weight)``, each ``[2, *x.shape]``: x between whole numbers is the mean of the lower one
    and of ``upper(x)`` with these weights."""
    low = jnp.floor(x)
    return jnp.stack([low, upper(x)]), jnp.stack([1.0 - (x - low), x - low])


def icon_shallow_stoch_sde(
        mass_flux_bulk, ktype, cell_area, sensible_heat_flux, latent_heat_flux, temperature,
        geopotential_base, mse_excess, cloud_number, cloud_mass_flux, u, dt,
        config: IconStochShallowConfig = IconStochShallowConfig(), *, spinup: bool = False,
        grayzone: bool = False) -> IconStochShallowOutput:
    """``shallow_stoch_sde`` (:62): one step of the cloud ensemble.

    ``[...]`` or scalar: ``mass_flux_bulk`` [kg/m2/s] cloud-base mass flux of the bulk closure,
    ``ktype`` convection type (2 = shallow; with ``grayzone`` also 1), ``cell_area`` [m2],
    ``sensible_heat_flux`` and ``latent_heat_flux`` [W/m2] at the surface, NEGATIVE into the
    atmosphere, ``temperature`` [K] of the lowest level, ``geopotential_base`` [m2/s2] at cloud base
    above the ground (ICON's ``pgeoh(mbas_con)``), ``mse_excess`` [m/s2 J/kg] moist static energy
    of the updraft minus environment at cloud base times g (``dh``); all but type and area matter in
    shallow cells only. ``[2, ...]``, axis 0 = (active, passive): ``cloud_number`` [1/m2] and
    ``cloud_mass_flux`` [kg/m2/s], the state. ``u[..., K]`` uniform numbers, K = 5120 in ICON (201
    to 5120 are accepted); ``dt`` [s].  Mass fluxes are positive upward.

    ``spinup`` (lspinup): shallow cells without clouds start with an ensemble that carries the bulk
    flux on average. Clouds are reduced to those that find a number in ``u`` (T9), so a shorter
    ``u`` changes the result only in cells that would need more. A cell with millions of clouds,
    where ICON's 4-byte integers overflow (G6), gives NaN, at ``count_width`` > 0 also one that is
    not more than one cloud away from that.  The widths of ``config`` are static numbers, its other
    fields may be traced.  With ``limiter_rel_width`` 0 reverse-mode derivatives need ``dt`` > 0
    (ICON divides by it)."""
    u = jax.lax.stop_gradient(jnp.asarray(u, jnp.float64))
    n_u, cells = (u.shape[-1], u.shape[:-1]) if u.ndim else (0, ())
    if not _K_MIN <= n_u <= N_STREAMS:
        raise ValueError(f"u needs {_K_MIN} to {N_STREAMS} numbers per cell, got {n_u}")
    for name, x in (("cloud_number", cloud_number), ("cloud_mass_flux", cloud_mass_flux)):
        if jnp.shape(x) != (2, *cells):
            raise ValueError(f"{name} needs the shape {(2, *cells)}, axis 0 = (active, passive), "
                             f"got {jnp.shape(x)}")
    for k in STOCH_SHALLOW_WIDTH_FIELDS:
        validate_smoothing_width(k, getattr(config, k))
    if config.limiter_rel_width >= 2.0:       # above 2 the C1 minimum of 0 and a number > 0 is < 0
        raise ValueError(f"limiter_rel_width must be < 2, got {config.limiter_rel_width!r}")
    dtype = jnp.result_type(cloud_number, cloud_mass_flux, 0.0)         # float64 for integers
    w, w_limit = config.count_width, config.limiter_rel_width
    sw = Switches({k: getattr(config, k) for k in STOCH_SHALLOW_WIDTH_FIELDS[1:]})

    def step_up(hard, x, scale):
        return sw.gt("comparison_rel_width", hard, x, scale)

    def larger(a, b):
        return fmax_gf10(a, b) if w_limit == 0 else max_rel(a, b, w_limit)

    def f64(x):
        return jnp.broadcast_to(jnp.asarray(x, jnp.float64), cells)

    def kinds(active, passive):
        return jnp.stack([f64(active), f64(passive)])

    def pick(k):
        return jnp.stack([u[..., i - 1] for i in k])

    dt = jnp.asarray(dt, jnp.float64)
    k_wei, alpha, beta, m0, c1, active, mavg1 = (
        jnp.asarray(x, jnp.float64) for x in config[:-len(STOCH_SHALLOW_WIDTH_FIELDS)])
    area = f64(cell_area)
    number, flux = (jnp.asarray(x, jnp.float64) for x in (cloud_number, cloud_mass_flux))
    ktype = jnp.broadcast_to(jnp.asarray(ktype), cells)
    shallow = (ktype == _SHALLOW) | (grayzone & (ktype == _DEEP))        # T3
    shfl, lhfl = (jnp.where(shallow, f64(x), 1.0) for x in (sensible_heat_flux, latent_heat_flux))
    mfb = jnp.where(shallow, f64(mass_flux_bulk), 0.0)
    rdxy = 1.0 / area
    eps = rdxy * _ONE_CLOUD                                             # T2
    kinv, b1 = 1.0 / k_wei, beta + 1.0
    gam_1, gam_b, gam_b1 = _gamma(kinv + 1.0), _gamma(beta * kinv + 1.0), _gamma(b1 * kinv + 1.0)

    # mean flux per cloud and Weibull scale of the new clouds (:145, :181-206; T1, T4)
    upward = and_(*(step_up(~(x >= 0.0), -x, _SURFACE_FLUX) for x in (shfl, lhfl)))
    formula = as_weight(upward, jnp.float64) > _WEIGHT_MIN      # elsewhere q may be 0 (G2)
    upward = and_(upward, formula)
    s, q, t, phi, dh = (jnp.where(formula, f64(x), 1.0) for x in
                        (shfl, lhfl, temperature, geopotential_base, mse_excess))
    bowen = s / q + _BOWEN_MIN
    c_p, l_v = constants.c_pd, constants.L_v_icon
    mavg = ((bowen / (bowen + 1.0) + t * (_VAPOUR_BUOYANCY * c_p) / (bowen * l_v + l_v)) * c1 * phi
            * 0.5 / (t * c_p) * (-s - q) / dh + m0)
    mavg = if_(upward, larger(_ACTIVE_FLUX_MIN, mavg * _LES_LENGTH * _LES_LENGTH),
               m0 * _LES_LENGTH * _LES_LENGTH)
    mavg = jnp.where(jnp.isnan(shfl + lhfl), jnp.nan, mavg)             # a smooth step hides a NaN
    mavg = kinds(mavg, mavg1)
    scale = mavg / gam_1

    # expected births and deaths (:211-286; T5, T6)
    share = kinds(active, 1.0 - active)
    birth_rate = share * (mfb * area) / (_pow(scale, b1) * alpha * gam_b1)
    birth_mean = jnp.where(shallow, birth_rate * dt, 0.0)
    births = icon_poisson(birth_mean, pick(_K_BIRTHS), w)               # :317-330; T7

    def dying(number, flux):
        """Weibull scale of the dying clouds and expected deaths."""
        clouds = number * area
        alive = and_(step_up(number > eps, number - eps, rdxy),
                     step_up(flux > 0.0, flux, number * mavg1 * _LITTLE_FLUX))
        m = flux * area * gam_b / larger(clouds * gam_b1, _RATE_MIN)
        life = _pow(jnp.where(nonzero(alive), m, 1.0), beta) * alpha * gam_b
        rate = clouds / larger(life, _RATE_MIN)
        mean = (fmin_gf10(rate, clouds / dt) * dt if w_limit == 0 else
                min_rel(rate * dt, clouds, w_limit))                    # dt = 0 stays finite
        return if_(alive, m, 0.0), if_(alive, mean, 0.0)

    def updated(number, flux, births, deaths, mf_die):
        """The new state (:463-487, :569-592; T11, T12); gfortran's MAX(x, 0) keeps -0.0, and so
        does subtracting no deaths where there are no births."""
        number = number + jnp.where(shallow, _float(births - deaths), -_float(deaths)) * rdxy
        number = sw.pos(fmax_gf10(0.0, number), number, rdxy)
        flux = sw.pos(fmax_gf10(0.0, flux), flux, mavg1 * rdxy)
        left = step_up(~(number <= eps), number - eps, rdxy)
        return number, if_(left, flux, 0.0), if_(left, mf_die, mf_die + flux)

    def first_clouds(empty):
        """Clouds of a spin-up (:376-380; T8)."""
        return icon_poisson(jnp.where(empty, share * mfb / mavg * area, 0.0), pick(_K_SPINUP), w)

    # counts, spin-up (:362-388), cap, flux of each cloud, new state.  idx: numbers of u used up
    log_u = _log(1.0 - u)
    idx = jnp.full(cells, float(_K_SPINUP[0]))
    if w == 0:
        m, death_mean = dying(number, flux)
        deaths = icon_poisson(death_mean, pick(_K_DEATHS), w)
        if spinup:
            empty = shallow & (number[0] + number[1] == 0.0)
            first = first_clouds(empty)
            flux = jnp.where(empty, first * mavg * rdxy, flux)
            number = jnp.where(empty, _float(first) * rdxy, number)
            # an undefined count of the first clouds makes the cell NaN, as one of the others does
            idx = jnp.where(empty, jnp.where(jnp.isnan(first).any(0), jnp.nan, idx + 1.0), idx)
        ends = _groups(jnp.stack([births[0], deaths[0], births[1], deaths[1]]), idx, shallow, n_u)
        births, deaths = (ends[1:] - ends[:-1])[::2], (ends[1:] - ends[:-1])[1::2]
        flux, mf_new, mf_die = _clouds_in_order(ends, log_u, flux, _pow(scale, k_wei),
                                                _pow(m, k_wei), kinv, rdxy)
        number, flux, mf_die = updated(number, flux, births, deaths, mf_die)
        births, deaths = _float(births), _float(deaths)
    else:
        # sums of the clouds' fluxes in units of their Weibull scale
        total = jnp.cumsum(_pow(-log_u, kinv), axis=-1)
        total = jnp.concatenate([jnp.zeros_like(total[..., :1]), total], axis=-1)
        born, weight_b = _whole_neighbours(births, jnp.ceil)            # a whole count has none

        @jax.vmap                                                       # over the groups of clouds
        def up_to(k):
            k = jnp.clip(k, 0.0, n_u).astype(jnp.int32)
            return jnp.take_along_axis(total, k[..., None], axis=-1)[..., 0]

        def step(clouds, per_cloud, first):
            """ICON's step for the whole numbers of clouds next to ``clouds``, each with the flux
            ``per_cloud`` [kg/s], and for the whole counts next to the smooth ones: their mean, the
            scale and the expected number of the dying clouds, the weight left for a spin-up.
            ``first``: the clouds of a spin-up (none of them dies)."""
            there, weight_t = _whole_neighbours(clouds, lambda x: jnp.floor(x) + 1.0)
            number, flux = (_float(there) if first else there) * rdxy, there * per_cloud * rdxy
            m, death_mean = (jnp.zeros_like(flux),) * 2 if first else dying(number, flux)
            dead, weight_d = _whole_neighbours(icon_poisson(death_mean, pick(_K_DEATHS), w),
                                               jnp.ceil)
            # the 64 choices of a neighbour: clouds there, born, dying, for both kinds
            ta, tp, ba, bp, da, dp = np.array(list(itertools.product((0, 1), repeat=6))).T
            n = jnp.stack([born[ba, 0], dead[da, ta, 0], born[bp, 1], dead[dp, tp, 1]], axis=1)
            weight = (weight_t[ta, 0] * weight_t[tp, 1] * weight_b[ba, 0] * weight_b[bp, 1]
                      * weight_d[da, ta, 0] * weight_d[dp, tp, 1])
            number_t, flux_t, m_t = (jnp.stack([x[ta, 0], x[tp, 1]], axis=1)
                                     for x in (number, flux, m))
            empty = shallow & (number_t.sum(1) == 0.0) & (spinup and not first)
            none, weight = jnp.where(empty, weight, 0.0).sum(0), jnp.where(empty, 0.0, weight)

            def one(n, number, flux, m):
                ends = _groups(n, idx + first, shallow, n_u)
                births, deaths = (ends[1:] - ends[:-1])[::2], (ends[1:] - ends[:-1])[1::2]
                sums = up_to(jnp.maximum(ends[1:], ends[:-1])) - up_to(ends[:-1])
                mf_new, mf_die = sums[::2] * scale * rdxy, sums[1::2] * m * rdxy
                new = updated(number, flux + mf_new - mf_die, births, deaths, mf_die)
                return jnp.stack([*new, _float(births), _float(deaths), mf_new])

            mean = (weight[:, None, None] * jax.vmap(one)(n, number_t, flux_t, m_t)).sum(0)
            return mean, (weight_t * m).sum(0), (weight_t * death_mean).sum(0), none

        clouds = number * area
        some = step_up(clouds > 0.0, clouds, 1.0)
        per_cloud = stable_div(if_(some, flux, 0.0) * area, jnp.where(clouds > 0.0, clouds, 1.0))
        mean, m, death_mean, none = step(clouds, per_cloud, False)
        if spinup:
            mean = mean + none * step(first_clouds(none > 0.0), mavg, True)[0]
        number, flux, mf_die, births, deaths, mf_new = mean

    flux, mf_new, mf_die = (jnp.where(jnp.isnan(number), jnp.nan, x)
                            for x in (flux, mf_new, mf_die))
    in_cell = (number[0] + number[1]) * area                            # T13; none is below 0.1
    if w == 0:
        few = step_up(in_cell < _CLOUDS_DIAG_MIN, _CLOUDS_DIAG_MIN - in_cell, 1.0)
        in_cell = if_(not_(few), in_cell, 0.0)
    out = IconStochShallowOutput(
        cloud_number=number, cloud_mass_flux=flux, mass_flux=flux[0] + flux[1],
        cell_clouds=in_cell, birth_mean=birth_mean, births=births, deaths=deaths,
        mass_flux_born=mf_new, mass_flux_died=mf_die, born_scale=jnp.where(shallow, scale, 0.0),
        died_scale=m, death_mean=death_mean)
    return jax.tree.map(lambda x: x.astype(dtype), out)
