"""ICON's stochastic closure for deep convection: a Plant-Craig cloud ensemble.

ORACLE. ICON release-2026.10-public (7de853356c), compiled with gfortran 10.2 ``-O0
-ffp-contract=off`` (``.physics-validator/icon_oracle/nwp_stoch_deep_sde``):
``src/atm_phy_schemes/mo_stoch_deep.f90`` ``deep_stoch_sde``, the MINSTD generator of
``src/atm_phy_schemes/cloud_random_numbers.f90`` and the two Poisson routines of
``src/shared/mo_random_util.f90``. Line numbers below are in those files. T1 to T16 and G1 to G5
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

THE DEFAULT IS DIFFERENTIABLE. ICON draws whole numbers of clouds, so in one draw nothing depends
smoothly on the expected number. Here a count n + r rises smoothly from n to n + 1 around ICON's
jump (:func:`icon_poisson`), and n + r clouds stand for the mean of ICON's results for n clouds
(weight 1 - r) and for n + 1 clouds (weight r). This holds for the births, for the deaths and for
the clouds that are in the cell, at the same flux per cloud. ICON's tests on numbers of clouds
("fewer than 0.9 is none", the cap at 5120 random numbers, counts below zero) are therefore only
made at whole numbers. From a whole number of clouds (without a flux if there is none) and with a
bulk flux above 0, one step averaged over the two random numbers that decide the counts is ICON's
expected step, and its derivative with respect to the bulk flux is that of ICON's expected step: for
every ``count_width``, and up to the smooth clip of the flux.

KNOWN DIFFERENCES from ICON at the default widths (RULE 5).
``config._replace(**ICON_NWP_STOCH_DEEP_SDE_HARD_LIMIT)`` is ICON, see HARD FORM. Largest
differences on the banked cells (tests/atmosphere/icon_stoch_deep_smooth_gaps.json):

* ``count_width`` = 1. One draw: births and deaths up to 0.5 clouds from ICON's, the cloud number
  up to 0.933, the flux up to 2.8 times that of a mean cloud; above the cap 1.45 clouds. The variance
  of a count is lower, by 11 % for expected counts far below 1 and by 0.1 % at 100. With the state
  fed back (0.1, 0.4, 1 and 2.5 expected clouds per cell at a bulk flux of 0.02 kg/m2/s, 4000
  cells, steps 201 to 1000 of 600 s) the mean cloud number and the mean flux are within 0.6 % of
  ICON's and the standard deviation of the flux is 8 to 10 % lower.
* Cells hold parts of clouds, which ICON's cannot. If ICON is given such a cell, it removes the
  flux of less than 0.9 clouds and does not count less than 0.1; the default keeps and counts them.
  A cell with x < 1 clouds is an empty one with the weight 1 - x, whose deaths are drawn from the
  bulk flux. Given 0.45 clouds and a bulk flux for 24750 in 1e13 m2 (a banked cell), 3270 births,
  524 deaths and 2738 clouds from ICON's.
* At a whole number of clouds the result is continuous, but its derivative with respect to the
  cloud number is the slope towards the next or the previous cloud (round-off decides).
* ``comparison_rel_width`` = 0.01: the flux of less than 0.01 clouds fades to 0 with their number.
* ``positive_part_rel_width`` = 0.01: a flux below 0.01 of a mean cloud's is up to 0.0015 of it
  lower, a number below 0.01 clouds in a cell that is not deep up to 0.0015 lower.
* ``limiter_rel_width`` = 0.01: mean flux per cloud 0.25 % lower where the expected ensemble has
  1e-10 clouds.

The derivative with respect to an expected count has the mean 1, but it comes from the draws that
fall into a step: at an expected count of 0.01 from one draw in 100 (rms 12), at 3 from 78 % (rms
1.4). Without a bulk flux it is 0 in every draw.

HARD FORM. With every width 0 this is ICON's arithmetic and evaluation order, bitwise equal to the
compiled routines on the banked fixtures when ``exp`` / ``log`` are glibc's and XLA runs with
``--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp``. One exception: XLA on x86 reads
subnormal numbers as 0, so in a cell with less than 0.9 clouds a flux below 2.2e-308 counts as "no
clouds yet", which changes the expected (and possibly the drawn) deaths. The counts are then
constants for the gradient.

RANDOM NUMBERS. The scheme takes its uniform numbers ``u`` in [0, 1) as an input array, ``u[..., k
- 1]`` = ICON's ``rn_u(k)``: k = 1 decides the births, k = 50 the deaths, k = 101, 102, ... are the
mass fluxes of the new clouds, then of the dying ones (after the cap the number of births can be
negative; the dying clouds then start before 101, as in ICON). Every element must hold a number,
also those that are not used; they are constants for the gradient. ICON's own stream for an integer
seed per cell is ``icon_minstd_uniform(icon_minstd_state(seed))[1]``; any other source of uniform
numbers can be used.

DOUBLE PRECISION. The generator needs integers up to 1e14 and the Poisson table starts at
exp(-300), so both, and the scheme, compute in float64 and refuse to run without
``jax_enable_x64``.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics.microphysics.icon_switches import (
    Switches,
    fmax_gf10,
    if_,
    not_,
)
from legoesm.core.smooth import (
    blend_integer_index,
    min_rel,
    smooth_round,
    smoothstep_quintic,
    stable_div,
    validate_smoothing_width,
)

__physics_contract__ = {
    "summary": (
        "ICON's stochastic closure for deep convection (Plant-Craig cloud ensemble, SDE form): "
        "random births, deaths and mass fluxes of single clouds perturb the bulk cloud-base mass "
        "flux; with ICON's MINSTD random numbers and Poisson draw"
    ),
    "inputs": {
        "mass_flux_bulk": "kg/m^2/s", "ktype": "1 (convection type, 1 = deep)", "cell_area": "m^2",
        "cloud_number": "1/m^2", "cloud_mass_flux": "kg/m^2/s",
        "u": "1 (uniform random numbers in [0, 1))", "dt": "s", "seed": "1 (integer)",
        "mean": "1 (expected count)",
    },
    "outputs": {
        "cloud_number": "1/m^2", "cloud_mass_flux": "kg/m^2/s", "mass_flux": "kg/m^2/s",
        "cell_clouds": "1", "birth_mean": "1", "births": "1", "deaths": "1",
        "mass_flux_born": "kg/m^2/s", "mass_flux_died": "kg/m^2/s", "mean_flux_per_cloud": "kg/s",
        "death_mean": "1",
    },
    "sign_convention": (
        "mass fluxes positive upward; new state = old state + born - died, mass_flux_born and "
        "mass_flux_died both >= 0"
    ),
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "ICON release-2026.10-public 7de853356c mo_stoch_deep.f90, cloud_random_numbers.f90, "
        "mo_random_util.f90; Plant and Craig (2008); Machulskaya and Seifert (2019)"
    ),
    "idealized_test": (
        "averaged over the uniform numbers the count has the mean of its Poisson distribution and "
        "a derivative of 1 with respect to it (tests/atmosphere/test_icon_stoch_deep_smooth.py); "
        "every width 0: bitwise ICON on the banked cells (test_icon_stoch_deep_oracle.py)"
    ),
}

__param_spec__ = {
    "IconStochDeepConfig": {
        "scheme_key": "atm.conv.IconStochDeepConfig",
        "excluded": {
            "mean_cloud_mass_flux": "ICON closure constant (deep_mean_mf); tiers/bounds pending",
            "mean_cloud_lifetime_s": "ICON closure constant (deep_mean_tau); tiers/bounds pending",
            "count_width": "numerics: RULE 5 smoothing width, 0 = ICON's whole counts",
            "comparison_rel_width": "numerics: RULE 5 smoothing width, 0 = ICON's hard switch",
            "limiter_rel_width": "numerics: RULE 5 smoothing width, 0 = ICON's hard switch",
            "positive_part_rel_width": "numerics: RULE 5 smoothing width, 0 = ICON's hard switch",
        },
        "params": {},
    },
}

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
_STEP_MIN_REL_WIDTH = 0.01             # [-] smooth form: rounds min(P(n), P(n+1)) near equality
# --- ensemble (mo_stoch_deep.f90) ---
_K_BIRTHS, _K_DEATHS, _K_FLUX = 1, 50, 100   # rn_u(1), rn_u(50), fluxes from rn_u(101) (:170-178)
_CAP_OFFSET = 50.0                     # [-] idx*.5 of the cap (:215-216)
_K_MIN = 626                           # the cap leaves < K - 100 + 625/K births: K > 625 suffices
_ONE_CLOUD = float(np.float32(0.9))    # [-] ICON's .9 is a single-precision literal (:113, :191)
_CLOUDS_MIN = 1.0e-10                  # [-] floor of the number in the mean flux per cloud (:141)
_CLOUDS_DIAG_MIN = 0.1                 # [-] smaller diagnosed cloud numbers are set to 0 (:267)
_DEEP = 1                              # ktype of deep convection


class IconStochDeepConfig(NamedTuple):
    """The two constants of the closure (mo_cuparameters.f90:1499-1500) and the widths of the smooth
    form."""

    mean_cloud_mass_flux: float = 2.0e7    # [kg/s] mean mass flux of a new cloud (deep_mean_mf)
    mean_cloud_lifetime_s: float = 2700.0  # [s] mean cloud lifetime (deep_mean_tau)
    # --- RULE 5 smoothing widths, 0 = ICON's hard switch ---
    count_width: float = 1.0               # step of a Poisson count from n to n + 1, as a part of
    #                                        the smaller of P(n), P(n + 1); at most 1
    comparison_rel_width: float = 0.01     # flux removed where no cloud is left: C1 step from 0 to
    #                                        width clouds; with whole counts from ICON's 0.9 on, and
    #                                        for its cut below 0.1 diagnosed clouds
    limiter_rel_width: float = 0.01        # floor of the clouds in the mean flux per cloud: C1 band
    #                                        width*(|a| + |b|)
    positive_part_rel_width: float = 0.01  # number, flux >= 0: C1 band of width clouds, width*(mean
    #                                        flux of a new cloud)


STOCH_DEEP_WIDTH_FIELDS = ("count_width", "comparison_rel_width", "limiter_rel_width",
                           "positive_part_rel_width")
ICON_NWP_STOCH_DEEP_SDE_HARD_LIMIT = dict.fromkeys(STOCH_DEEP_WIDTH_FIELDS, 0.0)   # ICON


class IconStochDeepOutput(NamedTuple):
    """New state, the two results, and ICON's extra diagnostics (extra_3d).  ``mfp`` and ``clnum``
    are undefined in ICON where convection is not deep."""

    cloud_number: jax.Array       # [1/m2] new state (pclnum_d)
    cloud_mass_flux: jax.Array    # [kg/m2/s] new state (pclmf_d)
    mass_flux: jax.Array          # [kg/m2/s] perturbed cloud-base mass flux (mfp); 0 where not deep
    cell_clouds: jax.Array        # [-] clouds in the cell (clnum), 0 where not deep; ICON's
    #                               cut below 0.1 clouds is applied with whole counts only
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


def _require_count_width(width):
    validate_smoothing_width("count_width", width)
    if width > 1.0:
        raise ValueError(f"count_width must be 0 or in (0, 1], got {width!r}")


def _switches(config):
    """The widths of ``config`` (static numbers), validated; those of the thresholds as a
    :class:`Switches`."""
    for k in STOCH_DEEP_WIDTH_FIELDS:
        validate_smoothing_width(k, getattr(config, k))
    return Switches({k: getattr(config, k) for k in STOCH_DEEP_WIDTH_FIELDS[1:]})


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
    """One draw: count n, P(N < n), P(N = n), and for the derivative the first count of ICON's table
    and the probability of the one below it, which P(N < n) leaves out.  ICON builds the table of
    the distribution function and bisects it; it never decreases, so walking up to the first element
    above ``u`` gives the same count."""
    first, log_p = jax.lax.while_loop(                             # T4, T5: 0 steps for mean <= 300
        lambda c: c[1] < _LOG_P_START,
        lambda c: (c[0] + 1.0, _log(mean / (c[0] + 1.0)) + c[1]), (0.0, -mean))
    p_first = _exp(log_p)

    def step(c):
        i, p, limit, _ = c
        p_next, limit_next = p * mean / (i + 1.0), limit + p       # T6
        stop = (u < limit_next) | ((p_next < p) & (p_next < _P_END))    # T7
        here, up = (i, p, limit), (i + 1.0, p_next, limit_next)
        return (*(jnp.where(stop, a, b) for a, b in zip(here, up, strict=True)), stop)

    i, p, limit, _ = jax.lax.while_loop(lambda c: ~c[3], step, (first, p_first, 0.0, False))
    return i, limit, p, first, _p_below(mean, first, p_first)


def _p_below(mean, i, p):
    """P(N = i - 1) from p = P(N = i)."""
    return jnp.where(i > 0.0, p * i / jnp.where(i > 0.0, mean, 1.0), 0.0)


@jax.custom_jvp
def _count_and_table(mean, u):
    return _poisson_one(mean, u)


@_count_and_table.defjvp
def _count_and_table_jvp(primals, tangents):
    """At a fixed count i: d P(i) / d mean = P(i - 1) - P(i); the sum of P from the first count of
    the table to i - 1 has the derivative P(first - 1) - P(i - 1)."""
    mean, d_mean = primals[0], tangents[0]
    i, limit, p, first, cut = _count_and_table(*primals)
    below, below_cut = _p_below(mean, i, p), _p_below(mean, first - 1.0, cut)
    slopes = 0.0 * i, cut - below, below - p, 0.0 * i, below_cut - cut
    return (i, limit, p, first, cut), tuple(x * d_mean for x in slopes)


def _smooth_count(mean, u, width):
    """The staircase of ICON's count over ``u`` with C2 steps of the width ``w = width * min(P(n),
    P(n + 1))``, each centred on the jump from n to n + 1: neighbours do not overlap, and what a
    step adds below the jump it takes away above it.  No step at the two ends of ICON's table."""
    i, limit, p, _, _ = _count_and_table(mean, u)

    def step(x, p_a, p_b):                                         # 0 to 1 for x = -w/2 to w/2
        w = width * min_rel(p_a, p_b, _STEP_MIN_REL_WIDTH)         # 0, or above width * exp(-301)
        t = stable_div(x, jnp.where(w > 0.0, w, 1.0)) + 0.5
        return jnp.where(w > 0.0, smoothstep_quintic(t), 0.0)

    p_next = p * mean / (i + 1.0)
    p_next = jnp.where((p_next < p) & (p_next < _P_END), 0.0, p_next)     # T6: i is the last count
    up = step(u - (limit + p), p, p_next)
    return i + up - step(limit - u, jnp.where(limit > 0.0, _p_below(mean, i, p), 0.0), p)


def icon_poisson(mean, u, width: float = 0.0):
    """``poisson_distr`` (:199, :310): Poisson counts (as float64) for uniform numbers ``u``.

    ``width = 0``: ICON's whole numbers, constant for the gradient.  ``width`` in (0, 1]: n + r
    clouds, r the smooth step from n to n + 1 around ICON's jump.  Averaged over ``u``, the count is
    ``mean`` and its derivative is 1 for every width; the variance is lower than ``mean``, by
    0.108 ``width`` times the sum of min(P(n), P(n + 1)) over n, a sum below min(``mean``, 1).  That
    is so in real numbers: with ICON's generator, whose largest number is 1 - 4.7e-10, every draw
    and its derivative are 0 for a mean below 3.1e-10 (any ``u``: below 1e-16, where ICON's table
    ends at 0).  ``u = 0`` with a mean above 300 gives ICON's count, the start of its table, with
    the derivative 0.

    NaN where ICON's table size is undefined: a mean that is not finite, below -0.95 or above
    2**31/20 - 1 = 1.0737e8 (G1).  ``u`` is constant for the gradient."""
    _require_x64("icon_poisson")
    _require_count_width(width)
    mean, u = jnp.asarray(mean, jnp.float64), jax.lax.stop_gradient(jnp.asarray(u, jnp.float64))
    if width == 0:
        mean = jax.lax.stop_gradient(mean)
    size = _TABLE_FACTOR * (mean + 1.0)
    valid = (size >= 1.0) & (size < _INT4_LIMIT)

    def draw(mean, u):
        return _poisson_one(mean, u)[0] if width == 0 else _smooth_count(mean, u, width)

    return jnp.where(valid, jnp.vectorize(draw)(jnp.where(valid, mean, 0.0), u), jnp.nan)


def _capped(births, deaths, n_u):
    """Whole counts reduced if they need more than ``n_u`` uniform numbers (:207-219; T11): they can
    become negative.  NaN where ICON's 4-byte integers overflow (G5)."""
    total = births + deaths + _K_FLUX
    # the barrier keeps XLA from dividing by a product with 1/n_u: the ceiling turns that rounding
    # into a whole cloud
    excess = total / jax.lax.optimization_barrier(jnp.float64(n_u)) - 1.0
    cut_b, cut_d = (jnp.ceil((n + _CAP_OFFSET) * excess) for n in (births, deaths))
    fits = ((jnp.maximum(cut_b, cut_d) < _INT4_LIMIT)                   # G5
            & (births + deaths - cut_b - cut_d >= -_INT4_LIMIT))
    return tuple(jnp.where(total > n_u, jnp.where(fits, n - cut, jnp.nan), n)
                 for n, cut in ((births, cut_b), (deaths, cut_d)))


def _clouds_in_order(births, deaths, log_u, flux, mean_mf, mean_m, rdxy):
    """Whole counts: ``(flux, born flux, dying flux)``, cloud by cloud in ICON's order (:226-245;
    T12); log(1 - u) <= 0, so births add and deaths remove flux."""
    k = jnp.arange(1.0, log_u.shape[-1] + 1.0)
    last_birth = _K_FLUX + births[..., None]
    born = (k > _K_FLUX) & (k <= last_birth)
    died = (k > last_birth) & (k <= last_birth + deaths[..., None])
    f_born = log_u * mean_mf * rdxy[..., None]
    f_died = log_u * mean_m[..., None] * rdxy[..., None]

    def one_cloud(c, x):
        f, f_new, f_die = c
        b, d, fb, fd = x
        f = jnp.where(b, f - fb, jnp.where(d, f + fd, f))
        return (f, jnp.where(b, f_new - fb, f_new), jnp.where(d, f_die - fd, f_die)), None

    zero = jnp.zeros_like(flux)
    clouds = tuple(jnp.moveaxis(x, -1, 0) for x in (born, died, f_born, f_died))
    return jax.lax.scan(one_cloud, (flux, zero, zero), clouds)[0]


def _between_whole_counts(births, deaths, log_u, result):
    """Births and deaths between whole numbers: the mean of ICON's results for n and for n + 1
    clouds with the weights 1 - r and r.  ``result(births, deaths, born, died)`` gets whole counts
    after the cap and the sums of -log(1 - u) over the born and over the dying clouds, and returns
    the quantities to be averaged; they come back stacked on the last axis."""
    n_u = log_u.shape[-1]
    total = jnp.concatenate([jnp.zeros_like(log_u[..., :1]), jnp.cumsum(-log_u, axis=-1)], axis=-1)

    def up_to(k):
        k = jnp.clip(k, 0.0, n_u).astype(jnp.int32)
        return jnp.take_along_axis(total, k[..., None], axis=-1)[..., 0]

    def whole(b, d):
        # a whole count has no upper neighbour: it could be beyond G5
        b, d = (jnp.minimum(k, jnp.ceil(n)) for k, n in ((b, births), (d, deaths)))
        b, d = _capped(b, d, n_u)
        last_birth = _K_FLUX + b
        born = up_to(jnp.maximum(last_birth, _K_FLUX)) - total[..., _K_FLUX]
        died = up_to(last_birth + jnp.maximum(d, 0.0)) - up_to(last_birth)
        return jnp.stack(result(b, d, born, died), axis=-1)

    return blend_integer_index(births, lambda b: blend_integer_index(deaths, lambda d: whole(b, d)))


def icon_deep_stoch_sde(mass_flux_bulk, ktype, cell_area, cloud_number, cloud_mass_flux, u, dt,
                        config: IconStochDeepConfig = IconStochDeepConfig()) -> IconStochDeepOutput:
    """``deep_stoch_sde`` (:48): one step of the cloud ensemble.

    ``mass_flux_bulk`` [kg/m2/s] cloud-base mass flux of the bulk closure, ``ktype`` convection
    type (1 = deep), ``cell_area`` [m2], ``cloud_number`` [1/m2] and ``cloud_mass_flux`` [kg/m2/s]
    the state, all ``[...]`` or scalar; ``u[..., K]`` uniform numbers, K = 5120 in ICON (626 to
    5120 are accepted); ``dt`` [s].  Fluxes are positive upward.  Births and deaths are reduced to
    at most K - 100 clouds in all (T11), so a shorter ``u`` changes the result only in cells that
    would need more.  A cell with millions of clouds, where the 4-byte integers of ICON's cap
    overflow (G5), gives NaN; at ``count_width`` > 0 also one with 2**31 - 1 clouds or more, and one
    less than one cloud below these bounds.  The widths of ``config`` are static numbers; its two
    closure constants may be traced."""
    _require_x64("icon_deep_stoch_sde")
    n_u = jnp.shape(u)[-1] if jnp.ndim(u) else 0
    if not _K_MIN <= n_u <= N_STREAMS:
        raise ValueError(f"u needs {_K_MIN} to {N_STREAMS} numbers per cell, got {n_u}")
    sw = _switches(config)
    dtype = jnp.result_type(cloud_number, cloud_mass_flux, 0.0)         # float64 for integers
    u, dt = (jnp.asarray(x, jnp.float64) for x in (u, dt))
    u = jax.lax.stop_gradient(u)
    mean_mf = jnp.asarray(config.mean_cloud_mass_flux, jnp.float64)
    tau = jnp.asarray(config.mean_cloud_lifetime_s, jnp.float64)
    mfb, area, number, flux = (jnp.broadcast_to(jnp.asarray(x, jnp.float64), u.shape[:-1])
                               for x in (mass_flux_bulk, cell_area, cloud_number, cloud_mass_flux))
    deep = jnp.asarray(ktype) == _DEEP
    rdxy = 1.0 / area
    eps = rdxy * _ONE_CLOUD                                             # T9
    one_flux = mean_mf * rdxy                                           # flux of a mean new cloud
    w = config.count_width

    def dying(number, flux):
        """Expected deaths and mean flux per cloud (:122-146; T8, T10); without clouds those of the
        ensemble the bulk flux would have."""
        empty = (number < eps) & (flux == 0.0)       # default: m = 0, whatever the flux is
        n_ens, f_ens = jnp.where(empty, mfb / mean_mf, number), jnp.where(empty, mfb, flux)
        mean_m = f_ens * area / sw.max(n_ens * area, _CLOUDS_MIN)
        return tuple(jnp.where(deep, x, 0.0) for x in (n_ens * area / tau * dt, mean_m))

    def clipped(number, flux, none):
        """The clips and the removal of the flux where no cloud is left (:250-260, :314-321; T14);
        gfortran's MAX(x, 0) is 0 > x ? 0 : x and keeps -0.0."""
        number = sw.pos(fmax_gf10(0.0, number), number, rdxy)
        some = sw.gt("comparison_rel_width", ~(number <= none), number - none, rdxy)
        return number, if_(some, sw.pos(fmax_gf10(0.0, flux), flux, one_flux), 0.0)

    # births (:119-121, :171), deaths (:177), cap (:207-219), flux of each cloud (:226-245), number
    # of clouds (:249; T13)
    birth_mean = jnp.where(deep, mfb * area / (mean_mf * tau) * dt, 0.0)
    births = icon_poisson(birth_mean, u[..., _K_BIRTHS - 1], w)
    log_u = _log(1.0 - u)
    if w == 0:
        death_mean, mean_m = dying(number, flux)
        deaths = icon_poisson(death_mean, u[..., _K_DEATHS - 1], w)
        births, deaths = _capped(births, deaths, n_u)
        flux, mf_new, mf_die = _clouds_in_order(births, deaths, log_u, flux, mean_mf, mean_m, rdxy)
        change = _float(births - deaths) * rdxy
        births, deaths = _float(births), _float(deaths)
        number, flux = clipped(jnp.where(deep, number + change, number), flux, eps)
    else:
        # A cell between m and m + 1 clouds is the mean of the two, at the same flux per cloud
        clouds = number * area
        clouds = jnp.where(jnp.abs(clouds) < _INT4_LIMIT - 1.0, clouds, jnp.nan)    # m + 1 is int32
        some = sw.gt("comparison_rel_width", clouds > 0.0, clouds, 1.0)
        per_cloud = stable_div(if_(some, flux, 0.0), jnp.where(clouds > 0.0, clouds, 1.0))

        def step(m):
            number, flux = m * rdxy, m * per_cloud
            death_mean, mean_m = dying(number, flux)

            def result(b, d, born, died):
                mf_new, mf_die = born * one_flux, died * mean_m * rdxy
                new = clipped(number + _float(b - d) * rdxy, flux + mf_new - mf_die, 0.0)
                return (_float(b), _float(d), mf_new, mf_die, death_mean, mean_m, *new)

            deaths = icon_poisson(death_mean, u[..., _K_DEATHS - 1], w)
            return _between_whole_counts(births, deaths, log_u, result)

        births, deaths, mf_new, mf_die, death_mean, mean_m, *new = jnp.moveaxis(
            blend_integer_index(clouds, step), -1, 0)
        kept = clipped(number, flux, 0.0)
        number, flux = (jnp.where(deep, a, b) for a, b in zip(new, kept, strict=True))
    flux = jnp.where(jnp.isnan(number), jnp.nan, flux)
    in_cell = number * area                                             # T15; none is below 0.1
    if w == 0:
        few = sw.gt("comparison_rel_width", in_cell < _CLOUDS_DIAG_MIN,
                    _CLOUDS_DIAG_MIN - in_cell, 1.0)
        in_cell = if_(not_(few), in_cell, 0.0)
    out = IconStochDeepOutput(
        cloud_number=number, cloud_mass_flux=flux, mass_flux=jnp.where(deep, flux, 0.0),
        cell_clouds=jnp.where(deep, in_cell, 0.0), birth_mean=birth_mean, births=births,
        deaths=deaths, mass_flux_born=mf_new, mass_flux_died=mf_die, mean_flux_per_cloud=mean_m,
        death_mean=death_mean)
    return jax.tree.map(lambda x: x.astype(dtype), out)
