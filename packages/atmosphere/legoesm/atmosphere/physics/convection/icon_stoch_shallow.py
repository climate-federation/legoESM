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
* deaths: Poisson draws with mean number * dt / lifetime, the lifetime being 0.33 s * (flux per
  cloud)**0.8. Each dying cloud takes a Weibull draw away.

Where convection is not shallow no cloud is born, and the ensemble goes on losing clouds.

HARD FORM ONLY. This is ICON's arithmetic and evaluation order, bitwise equal to the compiled
routine on the banked fixtures when ``exp`` / ``log`` / ``pow`` / ``tgamma`` are glibc's and XLA
runs with ``--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp``. One exception: XLA on x86
reads subnormal numbers as 0, so a cloud flux below 2.2e-308 counts as none, and a surface flux that
small as not upward (T14). The counts are constants for the gradient.

RANDOM NUMBERS. The scheme takes its uniform numbers ``u`` in [0, 1) as an input array, ``u[..., k
- 1]`` = ICON's ``rn_u(k)``: k = 1, 50, 100, 150 decide the active births, active deaths, passive
births and passive deaths, k = 200, 201 the clouds of a spin-up, and one number per cloud follows
from k = 201 on (202 in a spin-up): active born, active dying, passive born, passive dying. Every
element must hold a number, also those that are not used. ICON's own stream for an integer seed per
cell is ``icon_minstd_uniform(icon_minstd_state(seed))[1]``; any other source of uniform numbers can
be used.

DOUBLE PRECISION. The scheme computes in float64 and refuses to run without ``jax_enable_x64``.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import gamma as _gamma
from legoesm import constants
from legoesm.atmosphere.physics.convection.icon_stoch_deep import N_STREAMS, icon_poisson
from legoesm.atmosphere.physics.microphysics.icon_switches import fmax_gf10, fmin_gf10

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
# --- clouds ---
_ONE_CLOUD = float(np.float32(0.9))    # [-] ICON's .9 is a single-precision literal (:167, :346)
_RATE_MIN = 1.0e-10                    # floor of two denominators (:221, :228)
_CLOUDS_DIAG_MIN = 0.1                 # [-] smaller diagnosed cloud numbers are set to 0 (:494)
_DEEP, _SHALLOW = 1, 2                 # ktype


class IconStochShallowConfig(NamedTuple):
    """The constants of the closure (mo_cuparameters.f90:1482-1490); ICON's ``kinv`` is
    1 / ``weibull_shape``."""

    weibull_shape: float = 0.8             # [-] of the flux distribution of the clouds (k_wei)
    lifetime_factor: float = 0.33          # [s (kg/s)**-lifetime_exponent] (alpha_mf)
    lifetime_exponent: float = 0.8         # [-] lifetime = factor * flux**exponent (beta_mf)
    active_flux_intercept: float = 3.0e-5  # [kg/m2/s] mean flux of an active cloud (m0) ...
    active_flux_slope: float = 0.13        # [-] ... and its slope with the surface fluxes (C1)
    active_fraction: float = 0.6           # [-] share of the bulk flux of the active clouds
    passive_cloud_mass_flux: float = 5.0e4   # [kg/s] mean flux of a passive cloud (mavg1)


class IconStochShallowOutput(NamedTuple):
    """New state, the two results, and ICON's extra diagnostics (extra_3d).  ``[2, ...]``: axis 0 is
    (active, passive)."""

    cloud_number: jax.Array       # [2, ...] [1/m2] new state (pclnum_a, pclnum_p)
    cloud_mass_flux: jax.Array    # [2, ...] [kg/m2/s] new state (pclmf_a, pclmf_p)
    mass_flux: jax.Array          # [...] [kg/m2/s] perturbed cloud-base mass flux (mfp)
    cell_clouds: jax.Array        # [...] [-] clouds in the cell (clnum), 0 below 0.1
    birth_mean: jax.Array         # [2, ...] [-] expected births in the step
    births: jax.Array             # [2, ...] [-] drawn births after the cap
    deaths: jax.Array             # [2, ...] [-] drawn deaths after the cap
    mass_flux_born: jax.Array     # [2, ...] [kg/m2/s] added by the new clouds
    mass_flux_died: jax.Array     # [2, ...] [kg/m2/s] removed with the dying clouds
    born_scale: jax.Array         # [2, ...] [kg/s] Weibull scale of new clouds, 0 if not shallow
    died_scale: jax.Array         # [2, ...] [kg/s] Weibull scale of the dying clouds
    death_mean: jax.Array         # [2, ...] [-] expected deaths in the step


def _float(n):
    """Fortran ``FLOAT`` of an integer: single precision, exact up to 2**24."""
    return n.astype(jnp.float32).astype(jnp.float64)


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
    to 5120 are accepted); ``dt`` [s], above 0 for reverse-mode derivatives (ICON divides by it).
    Mass fluxes are positive upward.

    ``spinup`` (lspinup): shallow cells without clouds start with an ensemble that carries the bulk
    flux on average. Clouds are reduced to those that find a number in ``u`` (T9), so a shorter
    ``u`` changes the result only in cells that would need more. A cell with millions of clouds,
    where ICON's 4-byte integers overflow (G6), gives NaN."""
    u = jnp.asarray(u, jnp.float64)
    n_u, cells = (u.shape[-1], u.shape[:-1]) if u.ndim else (0, ())
    if not _K_MIN <= n_u <= N_STREAMS:
        raise ValueError(f"u needs {_K_MIN} to {N_STREAMS} numbers per cell, got {n_u}")
    for name, x in (("cloud_number", cloud_number), ("cloud_mass_flux", cloud_mass_flux)):
        if jnp.shape(x) != (2, *cells):
            raise ValueError(f"{name} needs the shape {(2, *cells)}, axis 0 = (active, passive), "
                             f"got {jnp.shape(x)}")
    dtype = jnp.result_type(cloud_number, cloud_mass_flux, 0.0)         # float64 for integers

    def f64(x):
        return jnp.broadcast_to(jnp.asarray(x, jnp.float64), cells)

    def kinds(active, passive):
        return jnp.stack([f64(active), f64(passive)])

    def pick(k):
        return jnp.stack([u[..., i - 1] for i in k])

    dt = jnp.asarray(dt, jnp.float64)
    k_wei, alpha, beta, m0, c1, active, mavg1 = (jnp.asarray(x, jnp.float64) for x in config)
    mfb, area, shfl, lhfl = (f64(x) for x in (mass_flux_bulk, cell_area, sensible_heat_flux,
                                              latent_heat_flux))
    number, flux = (jnp.asarray(x, jnp.float64) for x in (cloud_number, cloud_mass_flux))
    ktype = jnp.broadcast_to(jnp.asarray(ktype), cells)
    shallow = (ktype == _SHALLOW) | (grayzone & (ktype == _DEEP))        # T3
    rdxy = 1.0 / area
    eps = rdxy * _ONE_CLOUD                                             # T2
    kinv, b1 = 1.0 / k_wei, beta + 1.0
    gam_1, gam_b, gam_b1 = _gamma(kinv + 1.0), _gamma(beta * kinv + 1.0), _gamma(b1 * kinv + 1.0)

    # mean flux per cloud and Weibull scale of the new clouds (:145, :181-206; T1, T4)
    downward = (shfl >= 0.0) | (lhfl >= 0.0)
    formula = shallow & ~downward                       # elsewhere the arguments may be 0 (G2)
    s, q, t, phi, dh = (jnp.where(formula, f64(x), 1.0) for x in
                        (shfl, lhfl, temperature, geopotential_base, mse_excess))
    bowen = s / q + _BOWEN_MIN
    c_p, l_v = constants.c_pd, constants.L_v_icon
    mavg = ((bowen / (bowen + 1.0) + t * (_VAPOUR_BUOYANCY * c_p) / (bowen * l_v + l_v)) * c1 * phi
            * 0.5 / (t * c_p) * (-s - q) / dh + m0)
    mavg = jnp.where(downward, m0 * _LES_LENGTH * _LES_LENGTH,
                     fmax_gf10(_ACTIVE_FLUX_MIN, mavg * _LES_LENGTH * _LES_LENGTH))
    mavg = kinds(mavg, mavg1)
    scale = mavg / gam_1

    # expected births and deaths, and the draws (:211-286, :317-330; T5, T6, T7)
    share = kinds(active, 1.0 - active)
    birth_rate = share * (mfb * area) / (_pow(scale, b1) * alpha * gam_b1)
    birth_mean = jnp.where(shallow, birth_rate * dt, 0.0)
    alive = (number > eps) & (flux > 0.0)
    clouds = number * area
    m = jnp.where(alive, flux * area * gam_b / fmax_gf10(clouds * gam_b1, _RATE_MIN), 0.0)
    rate = fmin_gf10(clouds / fmax_gf10(_pow(m, beta) * alpha * gam_b, _RATE_MIN), clouds / dt)
    death_mean = jnp.where(alive, rate, 0.0) * dt
    births = icon_poisson(birth_mean, pick(_K_BIRTHS))
    deaths = icon_poisson(death_mean, pick(_K_DEATHS))

    # spin-up (:362-388; T8); idx: numbers of u that are used up
    idx = jnp.full(cells, float(_K_SPINUP[0]))
    if spinup:
        empty = shallow & (number[0] + number[1] == 0.0)
        first = icon_poisson(jnp.where(empty, share * mfb / mavg * area, 0.0), pick(_K_SPINUP))
        flux = jnp.where(empty, first * mavg * rdxy, flux)
        number = jnp.where(empty, _float(first) * rdxy, number)
        # an undefined count of the first clouds makes the cell NaN, as one of the four others does
        idx = jnp.where(empty, jnp.where(jnp.isnan(first).any(0), jnp.nan, idx + 1.0), idx)

    # cap (:395-412, :526-534; T9): the counts can become negative.  Groups in the order of u.
    n = jnp.stack([births[0], deaths[0], births[1], deaths[1]])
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
    ends = jnp.stack(ends)
    births, deaths = (ends[1:] - ends[:-1])[::2], (ends[1:] - ends[:-1])[1::2]

    # flux of each cloud, summed in ICON's order (:419-459, :541-566; T10)
    born_power, died_power = _pow(scale, k_wei), _pow(m, k_wei)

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
    numbers = (jnp.arange(1.0, n_u + 1.0), jnp.moveaxis(_log(1.0 - u), -1, 0))
    (flux, mf_new, mf_die), _ = jax.lax.scan(one_cloud, (flux, zero, zero), numbers)

    # new state (:463-487, :569-592; T11, T12); gfortran's MAX(x, 0) keeps -0.0, and so does
    # subtracting no deaths where there are no births
    number = number + jnp.where(shallow, _float(births - deaths), -_float(deaths)) * rdxy
    number, flux = fmax_gf10(0.0, number), fmax_gf10(0.0, flux)
    gone = number <= eps
    mf_die = jnp.where(gone, mf_die + flux, mf_die)
    flux = jnp.where(gone, 0.0, flux)
    flux, mf_new, mf_die = (jnp.where(jnp.isnan(number), jnp.nan, x)
                            for x in (flux, mf_new, mf_die))
    in_cell = (number[0] + number[1]) * area                            # T13
    out = IconStochShallowOutput(
        cloud_number=number, cloud_mass_flux=flux, mass_flux=flux[0] + flux[1],
        cell_clouds=jnp.where(in_cell < _CLOUDS_DIAG_MIN, 0.0, in_cell), birth_mean=birth_mean,
        births=_float(births), deaths=_float(deaths), mass_flux_born=mf_new, mass_flux_died=mf_die,
        born_scale=jnp.where(shallow, scale, 0.0), died_scale=m, death_mean=death_mean)
    return jax.tree.map(lambda x: x.astype(dtype), out)
