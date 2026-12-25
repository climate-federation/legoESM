"""ICON's stochastic closure for deep convection: a Plant-Craig cloud ensemble.

ORACLE. ICON release-2026.10-public (7de853356c), compiled with gfortran 10.2 ``-O0
-ffp-contract=off`` (``.physics-validator/icon_oracle/nwp_stoch_deep_sde``):
``src/atm_phy_schemes/mo_stoch_deep.f90`` ``deep_stoch_sde``, the MINSTD generator of
``src/atm_phy_schemes/cloud_random_numbers.f90`` and the two Poisson routines of
``src/shared/mo_random_util.f90``. Line numbers below are in those files. T1 to T15 and G1 to G5
are the translation rules and guards of ``RULES.md`` in that directory.

WHAT IT DOES. The bulk closure gives one deep cloud-base mass flux per cell. This scheme replaces
it by the flux of a random ensemble of clouds, of which two numbers per cell are carried from step
to step: the cloud number per m2 and the ensemble mass flux. In every step

* the number of new clouds is a Poisson draw with mean (bulk flux * area) / (m0 * tau) * dt, the
  number of dying clouds one with mean (clouds in the cell) / tau * dt; m0 = 2e7 kg/s, tau = 2700
  s;
* every new cloud adds an exponentially distributed mass flux with mean m0, every dying cloud
  removes one with the mean flux per cloud of the ensemble.

Cells that are not deep keep their ensemble unchanged (apart from the clips), although ICON's
comment promises a decay.

HARD FORM ONLY. This is ICON's arithmetic and evaluation order, bitwise equal to the compiled
routines on the banked fixtures when ``exp`` / ``log`` are glibc's and XLA runs with
``--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp``. One exception: XLA on x86 reads
subnormal numbers as 0, so in a cell with less than 0.9 clouds a flux below 2.2e-308 counts as "no
clouds yet", which changes the expected (and possibly the drawn) deaths. The counts are constants
for the gradient.

RANDOM NUMBERS. The scheme takes its uniform numbers ``u`` in [0, 1) as an input array, ``u[..., k
- 1]`` = ICON's ``rn_u(k)``: k = 1 decides the births, k = 50 the deaths, k = 101, 102, ... are
the mass fluxes of the new clouds, then of the dying ones (after the cap the number of births can
be negative; the dying clouds then start before 101, as in ICON). Every element must hold a
number, also those that are not used. ICON's own stream for an integer seed per cell is
``icon_minstd_uniform(icon_minstd_state(seed))[1]``; any other source of uniform numbers can be
used.

DOUBLE PRECISION. The generator needs integers up to 1e14 and the Poisson table starts at
exp(-300), so both, and the scheme, compute in float64 and refuse to run without
``jax_enable_x64``.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics.microphysics.icon_switches import fmax_gf10
from legoesm.core.smooth import smooth_round

_exp = jnp.exp   # hooks: the oracle comparison swaps in glibc exp / log (XLA's are not glibc's)
_log = jnp.log

# --- MINSTD generator (cloud_random_numbers.f90:67-74, :142) ---
N_STREAMS = 5120                       # NMaxStreams0, the longest sequence of one seed
_MINSTD_A0 = 16807.0
_MINSTD_A = 48271.0
_MINSTD_M = 2147483647.0               # 2**31 - 1
_MINSTD_SCALE = 1.0 / _MINSTD_M        # ICON multiplies by this stored reciprocal
_STREAM_POLY = (0.05, 0.005)           # spreads the streams: 1 - 0.05 j + 0.005 j**2
# --- Poisson draw (mo_random_util.f90:219, :244, :272) ---
_TABLE_FACTOR = 20.0                   # ICON's table has INT(20 (mean + 1)) elements
_INT4_LIMIT = 2.0 ** 31                # first number a 4-byte integer cannot hold (G1, G5)
_LOG_P_START = -300.0                  # the table starts at the first count with log(p) >= -300
_P_END = 1.0e-16                       # and ends behind the maximum where p is below this
# --- ensemble (mo_stoch_deep.f90) ---
_K_BIRTHS, _K_DEATHS, _K_FLUX = 1, 50, 100   # rn_u(1), rn_u(50), fluxes from rn_u(101) (:170-178)
_CAP_OFFSET = 50.0                     # [-] idx*.5 of the cap (:215-216)
_K_MIN = 626                           # the cap leaves < K - 100 + 625/K births: K > 625 suffices
_ONE_CLOUD = float(np.float32(0.9))    # [-] ICON's .9 is a single-precision literal (:113, :191)
_CLOUDS_MIN = 1.0e-10                  # [-] floor of the number in the mean flux per cloud (:141)
_CLOUDS_DIAG_MIN = 0.1                 # [-] smaller diagnosed cloud numbers are set to 0 (:267)
_DEEP = 1                              # ktype of deep convection


class IconStochDeepConfig(NamedTuple):
    """The two constants of the closure (mo_cuparameters.f90:1499-1500)."""

    mean_cloud_mass_flux: float = 2.0e7    # [kg/s] mean mass flux of a new cloud (deep_mean_mf)
    mean_cloud_lifetime_s: float = 2700.0  # [s] mean cloud lifetime (deep_mean_tau)


class IconStochDeepOutput(NamedTuple):
    """New state, the two results, and ICON's extra diagnostics (extra_3d).  ``mfp`` and ``clnum``
    are undefined in ICON where convection is not deep."""

    cloud_number: jax.Array       # [1/m2] new state (pclnum_d)
    cloud_mass_flux: jax.Array    # [kg/m2/s] new state (pclmf_d)
    mass_flux: jax.Array          # [kg/m2/s] perturbed cloud-base mass flux (mfp); 0 where not deep
    cell_clouds: jax.Array        # [-] clouds in the cell (clnum), 0 below 0.1 and where not deep
    birth_mean: jax.Array         # [-] expected births in the step
    births: jax.Array             # [-] drawn births after the cap
    deaths: jax.Array             # [-] drawn deaths after the cap
    mass_flux_born: jax.Array     # [kg/m2/s] added by the new clouds
    mass_flux_died: jax.Array     # [kg/m2/s] removed by the dying clouds, before the clips
    mean_flux_per_cloud: jax.Array  # [kg/s] mean mass flux per cloud of the ensemble that is dying
    death_mean: jax.Array         # [-] expected deaths in the step


def _require_x64(name):
    if not jax.config.jax_enable_x64:
        raise ValueError(f"{name} computes in float64 and needs jax_enable_x64")


def _float(n):
    """Fortran ``FLOAT`` of an integer: single precision, exact up to 2**24."""
    return n.astype(jnp.float32).astype(jnp.float64)


def icon_minstd_state(seed, n_streams: int = N_STREAMS):
    """``initialize`` (:110) with ``IRngMinstdVector``: state ``[..., n_streams]`` for integer
    seeds ``[...]`` (T1, T3)."""
    _require_x64("icon_minstd_state")
    if not 1 <= n_streams <= N_STREAMS:
        raise ValueError(f"n_streams must be in 1..{N_STREAMS}, got {n_streams}")
    j = np.arange(1.0, n_streams + 1.0)
    poly = 1.0 - j * _STREAM_POLY[0] + j * j * _STREAM_POLY[1]
    r = jnp.abs(jnp.asarray(seed, jnp.float64))[..., None]
    # The product passes 2**53, so its rounding decides the number: the barriers keep XLA from
    # regrouping the constants.
    x = jax.lax.optimization_barrier(j * r)
    x = jax.lax.optimization_barrier(x * poly) * _MINSTD_A0
    s0 = smooth_round(jnp.fmod(x, _MINSTD_M), 0)                              # NINT
    return jnp.fmod(s0 * _MINSTD_A, _MINSTD_M)


def icon_minstd_uniform(state, n: int | None = None, mask=True):
    """``uniform_distribution_1d`` (:167): ``(state, u)`` with the next number of the first ``n``
    streams, ``u[..., min(n, n_streams)]`` (T2, T3).

    ``mask`` False (one block of ``uniform_distribution_2d_masked``): state kept, ``u`` NaN."""
    _require_x64("icon_minstd_uniform")
    state = jnp.asarray(state, jnp.float64)
    head = state[..., :n]
    new = jnp.where(mask, jnp.fmod(head * _MINSTD_A, _MINSTD_M), head)
    state = jnp.concatenate([new, state[..., head.shape[-1]:]], -1)
    return state, jnp.where(mask, new * _MINSTD_SCALE, jnp.nan)


def icon_minstd_uniform_2d(state, n: int, n_blocks: int, mask=None):
    """``uniform_distribution_2d`` / ``_2d_masked`` (:197, :231): ``(state, u)``,
    ``u[..., min(n, n_streams), n_blocks]`` filled block by block."""
    _require_x64("icon_minstd_uniform_2d")
    state = jnp.asarray(state, jnp.float64)
    mask = jnp.ones(n_blocks, bool) if mask is None else jnp.asarray(mask, bool)
    state, u = jax.lax.scan(lambda s, m: icon_minstd_uniform(s, n, m), state, mask, n_blocks)
    return state, jnp.moveaxis(u, 0, -1)


def _poisson_one(mean, u):
    """One draw.  ICON builds the table of the distribution function and bisects it; it never
    decreases, so walking up to the first element above ``u`` gives the same count."""
    i, log_p = jax.lax.while_loop(                                 # T4, T5: 0 steps for mean <= 300
        lambda c: c[1] < _LOG_P_START,
        lambda c: (c[0] + 1.0, _log(mean / (c[0] + 1.0)) + c[1]), (0.0, -mean))

    def step(c):
        i, p, limit, _ = c
        p_next, limit = p * mean / (i + 1.0), limit + p            # T6
        stop = (u < limit) | ((p_next < p) & (p_next < _P_END))    # T7
        return jnp.where(stop, i, i + 1.0), p_next, limit, stop

    return jax.lax.while_loop(lambda c: ~c[3], step, (i, _exp(log_p), 0.0, False))[0]


def icon_poisson(mean, u):
    """``poisson_distr`` (:199, :310): Poisson counts (as float64) for uniform numbers ``u``.

    NaN where ICON's table size is undefined: a mean that is not finite, below -0.95 or above
    2**31/20 - 1 = 1.0737e8 (G1).  Constant for the gradient."""
    _require_x64("icon_poisson")
    mean, u = (jax.lax.stop_gradient(jnp.asarray(x, jnp.float64)) for x in (mean, u))
    size = _TABLE_FACTOR * (mean + 1.0)
    valid = (size >= 1.0) & (size < _INT4_LIMIT)
    return jnp.where(valid, jnp.vectorize(_poisson_one)(jnp.where(valid, mean, 0.0), u), jnp.nan)


def icon_deep_stoch_sde(mass_flux_bulk, ktype, cell_area, cloud_number, cloud_mass_flux, u, dt,
                        config: IconStochDeepConfig = IconStochDeepConfig()) -> IconStochDeepOutput:
    """``deep_stoch_sde`` (:48): one step of the cloud ensemble.

    ``mass_flux_bulk`` [kg/m2/s] cloud-base mass flux of the bulk closure, ``ktype`` convection
    type (1 = deep), ``cell_area`` [m2], ``cloud_number`` [1/m2] and ``cloud_mass_flux`` [kg/m2/s]
    the state, all ``[...]`` or scalar; ``u[..., K]`` uniform numbers, K = 5120 in ICON (626 to
    5120 are accepted); ``dt`` [s].  Fluxes are positive upward.  Births and deaths are reduced to
    at most K - 100 clouds in all (T11), so a shorter ``u`` changes the result only in cells that
    would need more.  A cell with millions of clouds, where the 4-byte integers of ICON's cap
    overflow (G5), gives NaN."""
    _require_x64("icon_deep_stoch_sde")
    n_u = jnp.shape(u)[-1] if jnp.ndim(u) else 0
    if not _K_MIN <= n_u <= N_STREAMS:
        raise ValueError(f"u needs {_K_MIN} to {N_STREAMS} numbers per cell, got {n_u}")
    dtype = jnp.result_type(cloud_number, cloud_mass_flux, 0.0)         # float64 for integers
    u, dt = (jnp.asarray(x, jnp.float64) for x in (u, dt))
    mean_mf = jnp.asarray(config.mean_cloud_mass_flux, jnp.float64)
    tau = jnp.asarray(config.mean_cloud_lifetime_s, jnp.float64)
    mfb, area, number, flux = (jnp.broadcast_to(jnp.asarray(x, jnp.float64), u.shape[:-1])
                               for x in (mass_flux_bulk, cell_area, cloud_number, cloud_mass_flux))
    deep = jnp.asarray(ktype) == _DEEP
    rdxy = 1.0 / area
    eps = rdxy * _ONE_CLOUD                                             # T9

    # rates (:109-146; T8, T10); without clouds the deaths are drawn from the ensemble the bulk flux
    # would have
    empty = (number < eps) & (flux == 0.0)
    n_ens, f_ens = jnp.where(empty, mfb / mean_mf, number), jnp.where(empty, mfb, flux)
    mean_m = jnp.where(deep, f_ens * area / fmax_gf10(n_ens * area, _CLOUDS_MIN), 0.0)
    birth_mean = jnp.where(deep, mfb * area / (mean_mf * tau) * dt, 0.0)
    death_mean = jnp.where(deep, n_ens * area / tau * dt, 0.0)

    # counts (:171-178), reduced if they need more than n_u uniform numbers (:207-219; T11): they
    # can become negative
    births = icon_poisson(birth_mean, u[..., _K_BIRTHS - 1])
    deaths = icon_poisson(death_mean, u[..., _K_DEATHS - 1])
    total = births + deaths + _K_FLUX
    # the barrier keeps XLA from dividing by a product with 1/n_u: the ceiling turns that rounding
    # into a whole cloud
    excess = total / jax.lax.optimization_barrier(jnp.float64(n_u)) - 1.0
    cut_b, cut_d = (jnp.ceil((n + _CAP_OFFSET) * excess) for n in (births, deaths))
    fits = ((jnp.maximum(cut_b, cut_d) < _INT4_LIMIT)                   # G5
            & (births + deaths - cut_b - cut_d >= -_INT4_LIMIT))
    births, deaths = (jnp.where(total > n_u, jnp.where(fits, n - cut, jnp.nan), n)
                      for n, cut in ((births, cut_b), (deaths, cut_d)))

    # flux of each cloud, summed in ICON's order (:226-245; T12): log(1 - u) <= 0, so births add and
    # deaths remove flux
    k = jnp.arange(1.0, n_u + 1.0)
    last_birth = _K_FLUX + births[..., None]
    born = (k > _K_FLUX) & (k <= last_birth)
    died = (k > last_birth) & (k <= last_birth + deaths[..., None])
    log_u = _log(1.0 - u)
    f_born = log_u * mean_mf * rdxy[..., None]
    f_died = log_u * mean_m[..., None] * rdxy[..., None]

    def one_cloud(c, x):
        f, f_new, f_die = c
        b, d, fb, fd = x
        f = jnp.where(b, f - fb, jnp.where(d, f + fd, f))
        return (f, jnp.where(b, f_new - fb, f_new), jnp.where(d, f_die - fd, f_die)), None

    zero = jnp.zeros_like(flux)
    clouds = tuple(jnp.moveaxis(x, -1, 0) for x in (born, died, f_born, f_died))
    (flux, mf_new, mf_die), _ = jax.lax.scan(one_cloud, (flux, zero, zero), clouds)

    # new state (:249-260, :314-321; T13, T14); gfortran's MAX(x, 0) keeps -0.0
    change = _float(births - deaths) * rdxy
    number = fmax_gf10(0.0, jnp.where(deep, number + change, number))
    flux = jnp.where(number <= eps, 0.0, fmax_gf10(0.0, flux))
    flux = jnp.where(jnp.isnan(number), jnp.nan, flux)
    in_cell = number * area
    out = IconStochDeepOutput(
        cloud_number=number, cloud_mass_flux=flux, mass_flux=jnp.where(deep, flux, 0.0),
        cell_clouds=jnp.where(deep & ~(in_cell < _CLOUDS_DIAG_MIN), in_cell, 0.0),      # T15
        birth_mean=birth_mean, births=_float(births), deaths=_float(deaths),
        mass_flux_born=mf_new, mass_flux_died=mf_die, mean_flux_per_cloud=mean_m,
        death_mean=death_mean)
    return jax.tree.map(lambda x: x.astype(dtype), out)
