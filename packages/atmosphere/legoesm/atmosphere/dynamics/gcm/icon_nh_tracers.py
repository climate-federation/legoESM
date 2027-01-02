# Derived from ICON4Py (https://github.com/C2SM/icon4py)
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss. All rights reserved.
# Used under the BSD-3-Clause license; the full notice, conditions and
# disclaimer are in ICON4PY_LICENSE in this directory.
"""ICON tracer transport (pure JAX port of icon4py ``tracer_advection``).

ICON ``mo_advection_stepping`` with the configuration icon4py implements:

* horizontal: 2nd-order Miura (``ihadv_tracer = 2``) -- linear least-squares
  reconstruction (SVD pseudo-inverse over the 3 edge neighbours,
  ``lsq_wgt_exp = 2``) evaluated at the barycentre of the backward trajectory
  of the edge, times the substep-averaged dycore mass flux ``mass_flx_me``;
  positive-definite flux limiter (``itype_hlimit = 4``);
* vertical: PPM (``ivadv_tracer = 3``, "ppm4gpu" form: integer + fractional
  Courant number, up to 4 fully swept cells) with the semi-monotonic limiter
  (``itype_vlimit = 1``) and no-flux top / bottom;
* Godunov (Marchuk) splitting whose order alternates every step; the
  intermediate air mass is built from the same dycore fluxes
  (``apply_density_increment``), so ``airmass_new = rho_new * dz`` closes the
  continuity equation and a constant mixing ratio is kept to round-off.  A
  non-positive intermediate mass fails the step (strict path,
  :func:`advect_tracers`; icon4py has no guard).

Positivity (legoESM addition, ``vertical_positivity``): each cell's PPM
parabola is scaled about its mean (Zhang & Shu 2010) so it is non-negative
on the cell, at every RULE 5 width; the smoothed semi-monotone limiter alone
let q go negative (q = [1, 0, 1e-4], downward transfer 0.1: -2.34e-6).
Identity wherever ICON's parabola is already non-negative (outside the band).

Tracer mass ``sum(area * q * rho dz)`` is conserved to round-off (flux form,
antisymmetric ``geofac_div * area``, zero boundary fluxes).

RULE 5 (traced switches): the upwind side of the reconstruction and of the
limiter's outflow selection use the dycore's ``upwind_width``; the limiter's
``min(1, .)`` and the PPM slope / parabola limiters use ``limiter_width``
(0 = reference).  The Courant-number integer split (``floor``) is kept exact:
the swept flux is continuous across integer Courant numbers, and it is a
static-shape selection.  KNOWN DIFFERENCES: the semi-monotonicity of PPM
holds at width 0; at the smooth default the semi-monotone limiter alone can
undershoot, and the positivity scaling (``vertical_positivity``, not in ICON)
keeps q >= 0 at every width; it changes ICON's parabola only where that
parabola dips below zero on the cell, or within the band (see
``docs/icon_nh.md``).
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.core import operators_icon as op
from legoesm.core import positive_definite as pd
from legoesm.core.smooth import smooth_min_c1, smoothstep_cubic, validate_smoothing_width

#: ICON lsq_lin_set (mo_interpol_config): linear fit, 3 neighbours, weights 1/d^2
LSQ_WGT_EXP = 2
#: icon4py ppm4gpu handles at most 4 fully swept cells and silently truncates
#: beyond (the air-mass update keeps the full flux, so q is no longer kept);
#: legoESM sweeps the whole column instead (identical for Courant < 5).
def _max_sweep(nlev: int) -> int:
    return max(1, nlev - 1)
_WP_EPS = float(np.finfo(np.float64).eps)

#: Working precision of the tracer transport (ICON ``wp``): ICON runs
#: ``mo_advection_*`` in double even in its mixed-precision (``vp`` = single)
#: builds.  Fixed, not the precision policy's accumulate role, whose fp32
#: default would keep the float32 cancellations of the vertical PPM flux
#: (codex r6-r10: a nearly drained layer's q -> -8, a constant tracer -> -0.5).
#: The transport promotes its inputs to this dtype and casts q back to the
#: storage dtype once (:func:`advect_tracers`); needs ``jax_enable_x64``.
TRANSPORT_DTYPE = jnp.float64


#: Drained-layer refusal (user decision 2026-12-13; threshold voted, see
#: docs/icon_nh.md): the step is refused when a layer the sweeps divide by
#: keeps less than this fraction of its column's mean layer air mass.  The
#: vertical PPM flux (icon4py ``_compute_numerical_flux`` /
#: ``_compute_ppm4gpu_integer_flux``) cancels to O(ulp) of the donor masses
#: there, an O(1) relative error in q (fp64: q -> -0.125 at 2^-52, codex r11).
#: A refusal, never a fixer: an admissible step is untouched.
DRAINED_LAYER_RTOL = 1e-12


def _wp(x):
    return jnp.asarray(x).astype(TRANSPORT_DTYPE)


class ICONTracerConfig(NamedTuple):
    """Tracer transport options (ICON defaults, the set icon4py implements)."""

    horizontal: str = "miura"            # ihadv_tracer = 2
    horizontal_limiter: str = "positive_definite"   # itype_hlimit = 4
    vertical: str = "ppm"                # ivadv_tracer = 3
    vertical_limiter: str = "semi_monotonic"        # itype_vlimit = 1
    # legoESM addition (vote 2026-12-02, codex B / author B): Zhang-Shu
    # positivity-preserving scaling of each cell's PPM parabola after the
    # semi-monotone limiter (cell mean kept; identity where the parabola is
    # already >= 0).  "none" = ICON.  See ``_positive_parabola``.
    vertical_positivity: str = "parabola_scaling"
    # ICON itype_vlimit = 3 (IFLUXL_VPD, vflx_limiter_pd, exact min) applied
    # after the PPM flux, via the shared legoesm.core.positive_definite (same
    # switch name for every dycore's tracer config).  Default off = ICON's
    # namelist default itype_vlimit = 1 (vote r13 A/A/A).
    positive_definite_limiter: bool = False
    upwind_width: float = 1e-3           # [m/s] RULE 5 (same as the dycore)
    limiter_width: float = 1e-3          # [-]   RULE 5 (ratios / mixing-ratio units)


def validate_tracer_config(cfg: ICONTracerConfig) -> None:
    if cfg.horizontal != "miura":
        raise ValueError(f"horizontal tracer scheme {cfg.horizontal!r}: only 'miura'")
    if cfg.horizontal_limiter not in ("positive_definite", "none"):
        raise ValueError(f"horizontal_limiter {cfg.horizontal_limiter!r}")
    if cfg.vertical != "ppm":
        raise ValueError(f"vertical tracer scheme {cfg.vertical!r}: only 'ppm'")
    if cfg.vertical_limiter not in ("semi_monotonic", "none"):
        raise ValueError(f"vertical_limiter {cfg.vertical_limiter!r}")
    if cfg.vertical_positivity not in ("parabola_scaling", "none"):
        raise ValueError(f"vertical_positivity {cfg.vertical_positivity!r}")
    if not isinstance(cfg.positive_definite_limiter, bool):
        raise ValueError(f"positive_definite_limiter {cfg.positive_definite_limiter!r}: bool")
    validate_smoothing_width("upwind_width", cfg.upwind_width)
    validate_smoothing_width("limiter_width", cfg.limiter_width)
    if cfg.limiter_width > 1.0:
        # smooth_min_c1(r, 1, w) of a ratio r >= 0 stays >= 0 only for w <= 2
        # (above, the band reaches r = 0 and the multiplier goes negative,
        # reversing an empty donor's outflow; codex r4); a ratio width > 1 is
        # also no longer a smoothing of ICON's limiter
        raise ValueError(f"limiter_width {cfg.limiter_width!r}: at most 1 (a ratio band)")


def lsq_pseudoinverse(grid) -> jnp.ndarray:
    """icon4py ``compute_lsq_coeffs`` (icosahedron): ``(nCells, 2, 3)``
    weighted SVD pseudo-inverse of the gnomonic neighbour distances."""
    from legoesm.grids.icon_grid import gnomonic_projection

    lat = np.asarray(grid.cell_lat)
    lon = np.asarray(grid.cell_lon)
    c2e2c = np.asarray(grid.c2e2c)
    d = np.zeros((grid.n_cells, 3, 2))
    for j in range(3):
        d[:, j, 0], d[:, j, 1] = gnomonic_projection(lon, lat, lon[c2e2c[:, j]],
                                                     lat[c2e2c[:, j]], grid.radius)
    w = 1.0 / np.sqrt(np.sum(d ** 2, axis=2)) ** LSQ_WGT_EXP
    w = w / np.max(w, axis=1, keepdims=True)
    mat = w[:, :, None] * d                                  # (nC, 3, 2)
    u, s, vt = np.linalg.svd(mat, full_matrices=False)       # u (3,2), s (2), vt (2,2)
    pinv = np.einsum("nji,nj,nkj->nik", vt, 1.0 / s, u)      # V S^-1 U^T: (nC, 2, 3)
    return jnp.asarray(pinv * w[:, None, :])


@jax.custom_jvp
def _qdiv(a, s):
    """``a / s`` whose derivative is the STABLE quotient rule ``(da - (a/s)
    ds) / s``: JAX's ``-a ds / s**2`` overflows in float32 for column scales
    near 1e-20 (``s**2`` < tiny) and turns an admissible step's gradient NaN
    (codex 2026-12-13).  Same value; same derivative in exact arithmetic."""
    return a / s


@_qdiv.defjvp
def _qdiv_jvp(primals, tangents):
    a, s = primals
    ta, ts = tangents
    r = a / s
    return r, (ta - r * ts) / s


def _step(x, width, strict=False):
    """C1 Heaviside; width 0 = the reference ``x >= 0`` (``x > 0`` if strict)."""
    if width == 0:
        return ((x > 0) if strict else (x >= 0)).astype(x.dtype)
    return smoothstep_cubic(x / width + 0.5)


def _min_nonneg(a, b, width):
    """min(a, b) of NON-NEGATIVE arguments, band relative to ``a + b``.

    At positive width, C1 for ``a + b > 0`` but NOT differentiable at the
    origin, where the computational derivative is zero. Along the positive
    axes the value is zero, but along ``a = b = t > 0`` it is ``t * (1 - width/4)``.
    Roundoff near that origin can therefore change the propagated derivative
    on a constant tracer between compilations (issue 2982).

    Exactly 0 when both are 0 (the free-stream property), at most
    ``width/8 (a + b)`` below the min inside the band, exact outside;
    width 0 is ``jnp.minimum``. No near-origin surrogate derivative is used.
    """
    if width == 0:
        return jnp.minimum(a, b)
    s = a + b
    safe = jnp.where(s > 0, s, 1.0)
    return jnp.where(s > 0, smooth_min_c1(_qdiv(a, safe), _qdiv(b, safe), width) * s, 0.0)


_ORIG_MIN_NONNEG = _min_nonneg


def _col(x, f):
    return x.reshape((-1,) + (1,) * (f.ndim - 1)).astype(f.dtype)


# --------------------------------------------------------------------------- #
# horizontal: Miura 2nd order + positive-definite limiter
# --------------------------------------------------------------------------- #

def _horizontal_traj_plan(vn_traj, dt, grid, upwind_width):
    """Tracer-independent Miura backward-trajectory weights and upwind selector."""
    vt = op.tangential_wind(vn_traj, grid)
    half = 0.5 * dt
    weights = []
    for side in (0, 1):
        d1 = -(vn_traj * half + _col(grid.pos_on_tplane_e_x[:, side], vn_traj))
        d2 = -(vt * half + _col(grid.pos_on_tplane_e_y[:, side], vn_traj))
        b1 = d1 * _col(grid.primal_normal_cell_x[:, side], vn_traj) + d2 * _col(
            grid.dual_normal_cell_x[:, side], vn_traj)
        b2 = d1 * _col(grid.primal_normal_cell_y[:, side], vn_traj) + d2 * _col(
            grid.dual_normal_cell_y[:, side], vn_traj)
        weights.append((b1, b2))
    s = _step(vn_traj, upwind_width)              # 1: upwind cell is e2c[0]
    return weights[0][0], weights[0][1], weights[1][0], weights[1][1], s


def horizontal_tracer_flux(q, vn_traj, mass_flx_me, rhodz_now, dt, grid, pinv,
                           cfg: ICONTracerConfig, *, _hplan=None):
    """Edge tracer mass flux ``(nE, nlev[, ntr])`` [kg m-1 s-1 (x q)]."""
    batched = (q.ndim == 3)
    if _hplan is None:
        b1_0, b2_0, b1_1, b2_1, s = _horizontal_traj_plan(
            vn_traj, dt, grid, cfg.upwind_width)
    else:
        b1_0, b2_0, b1_1, b2_1, s = _hplan
    c2e2c = grid.c2e2c
    dq0 = q[c2e2c[:, 0]] - q
    dq1 = q[c2e2c[:, 1]] - q
    dq2 = q[c2e2c[:, 2]] - q
    p0 = pinv[:, 0]
    p1 = pinv[:, 1]
    if batched:
        gx = p0[:, 0:1, None] * dq0 + p0[:, 1:2, None] * dq1 + p0[:, 2:3, None] * dq2
        gy = p1[:, 0:1, None] * dq0 + p1[:, 1:2, None] * dq1 + p1[:, 2:3, None] * dq2
        b1_0_b, b2_0_b = b1_0[..., None], b2_0[..., None]
        b1_1_b, b2_1_b = b1_1[..., None], b2_1[..., None]
        s_b = s[..., None]
        mfl_b = mass_flx_me[..., None]
        rhodz_b = rhodz_now[..., None]
    else:
        gx = p0[:, 0:1] * dq0 + p0[:, 1:2] * dq1 + p0[:, 2:3] * dq2
        gy = p1[:, 0:1] * dq0 + p1[:, 1:2] * dq1 + p1[:, 2:3] * dq2
        b1_0_b, b2_0_b = b1_0, b2_0
        b1_1_b, b2_1_b = b1_1, b2_1
        s_b = s
        mfl_b = mass_flx_me
        rhodz_b = rhodz_now
    c0, c1 = grid.e2c[:, 0], grid.e2c[:, 1]
    val0 = q[c0] + b1_0_b * gx[c0] + b2_0_b * gy[c0]
    val1 = q[c1] + b1_1_b * gx[c1] + b2_1_b * gy[c1]
    flux = (s_b * val0 + (1.0 - s_b) * val1) * mfl_b
    if cfg.horizontal_limiter == "positive_definite":
        # icon4py compute/apply_positive_definite_horizontal_multiplicative_flux_factor:
        # outflow = positive part of the SIGNED tracer flux leaving the cell; the
        # factor of the donor identified by the tracer flux's sign.  max(0, .)
        # and the sign selection are kept exact (continuous; the flux is zero
        # where the selection switches); min(1, ratio) is the RULE 5 switch.
        c2e = grid.c2e
        gd = grid.geofac_div
        gd0 = gd[:, 0:1, None] if batched else gd[:, 0:1]
        gd1 = gd[:, 1:2, None] if batched else gd[:, 1:2]
        gd2 = gd[:, 2:3, None] if batched else gd[:, 2:3]
        p_m = (jnp.maximum(0.0, flux[c2e[:, 0]] * gd0 * dt)
               + jnp.maximum(0.0, flux[c2e[:, 1]] * gd1 * dt)
               + jnp.maximum(0.0, flux[c2e[:, 2]] * gd2 * dt))
        ratio = q * rhodz_b / (p_m + _WP_EPS)
        r_m = smooth_min_c1(ratio, 1.0, cfg.limiter_width)
        flux = jnp.where(flux >= 0.0, flux * r_m[c0], flux * r_m[c1])
    return flux


# --------------------------------------------------------------------------- #
# vertical: PPM (ppm4gpu) + semi-monotonic limiter
# --------------------------------------------------------------------------- #

def _shift_down(x, j, fill=0.0):
    """y[:, k] = x[:, k + j] (zero-filled past the bottom)."""
    if j == 0:
        return x
    pad = jnp.full(x.shape[:1] + (j,) + x.shape[2:], fill, x.dtype)
    return jnp.concatenate([x[:, j:], pad], axis=1)


def _shift_up(x, j, fill=0.0):
    """y[:, k] = x[:, k - j] (zero-filled above the top)."""
    if j == 0:
        return x
    pad = jnp.full(x.shape[:1] + (j,) + x.shape[2:], fill, x.dtype)
    return jnp.concatenate([pad, x[:, :-j]], axis=1)


def _positive_parabola(q, f_up, f_low, qscale, width):
    """Zhang & Shu (2010) positivity-preserving scaling of a cell's PPM
    parabola: ``theta`` in [0, 1] with ``q + theta (p - q) >= 0`` on the whole
    cell for ``q >= 0``, applied to the parabola's deviation from its mean (so
    the cell mean is unchanged: conservative, not a fixer).

    ``p(x) = f_low + x (D + a6 (1 - x))`` on ``x`` in [0, 1] (``D = f_up -
    f_low``, ``a6 = 6 (q - (f_up + f_low)/2)``); its exact minimum over the
    cell is the smallest of the two faces and the value at the clipped
    vertex (the clip is exact: the minimum over a closed interval is a
    continuous function of the coefficients).  ``theta = min(1, q / (q -
    p_min))``; the RULE 5 forms (``smooth_min_c1``, width ``width``,
    relative) never exceed the hard ``min``, so positivity holds at every
    width; width 0 is the hard switch.  ``theta = 1`` (identity) wherever the
    parabola is already non-negative, outside the band."""
    D = f_up - f_low
    a6 = 6.0 * (q - 0.5 * (f_up + f_low))
    safe = jnp.where(a6 != 0.0, a6, 1.0)
    xs = jnp.where(a6 != 0.0, jnp.clip(_qdiv(D + a6, 2.0 * safe), 0.0, 1.0), 0.0)
    p_vert = f_low + xs * (D + a6 * (1.0 - xs))
    sm = lambda a, b: smooth_min_c1(_qdiv(a, qscale), _qdiv(b, qscale), width) * qscale  # noqa: E731
    # CONTINUOUS bound (codex r5): the smooth min of the two faces, lowered by
    # how far a CONVEX parabola's vertex dips below the lower face.  g >= 0,
    # and g = 0 exactly when the clipped vertex sits on a face (convex with
    # the vertex outside the cell) or the parabola is concave (its stationary
    # point is a maximum), so nothing switches at a6 = 0 (the former smooth
    # min over {faces, clipped vertex} counted a different face twice on the
    # two sides of zero curvature and jumped).  p_min <= the exact minimum
    # (smooth min <= hard min), so positivity holds at every width; width 0
    # is the exact minimum.
    g = jnp.where(a6 < 0.0, jnp.maximum(jnp.minimum(f_up, f_low) - p_vert, 0.0), 0.0)
    p_min = sm(f_up, f_low) - g
    den = q - p_min
    pos = den > 0.0
    ratio = jnp.where(pos, _qdiv(jnp.maximum(q, 0.0), jnp.where(pos, den, 1.0)), 2.0)
    return smooth_min_c1(ratio, 1.0, width)


def _courant_counts(z_mass, m_pad):
    """Exact integer swept-cell counts ``(cb_i, ca_i)`` (non-differentiated).

    Computes j=0 in O(1) and only runs a compact ``lax.scan`` over
    ``1 .. max_sweep-1`` when at least one interface has ``|CFL_v| >= 1``."""
    nlev = m_pad.shape[1] - 1
    max_sweep = _max_sweep(nlev)
    kk = jnp.arange(nlev + 1, dtype=jnp.int32)
    pos = z_mass >= 0.0
    neg = ~pos

    def _mb(j):
        return m_pad[:, jnp.minimum(kk + j, nlev)]

    def _ma(j):
        return m_pad[:, jnp.where(kk - 1 - j >= 0, kk - 1 - j, nlev)]

    mb0 = _mb(0)
    hit_b0 = pos & (kk <= nlev - 1) & (z_mass >= mb0)
    zm_b0 = z_mass - jnp.where(hit_b0, mb0, 0.0)
    cb0 = hit_b0.astype(jnp.int32)
    if max_sweep > 1:
        def _count_b(carry):
            def _step(st, j):
                zm, cb, flag = st
                mb_j = _mb(j)
                hit = flag & pos & (kk <= nlev - 1 - j) & (zm >= mb_j)
                return (zm - jnp.where(hit, mb_j, 0.0), cb + hit.astype(jnp.int32), hit), None
            (_, cb, _), _ = jax.lax.scan(_step, carry, jnp.arange(1, max_sweep, dtype=jnp.int32))
            return cb
        cb_i = jax.lax.cond(jnp.any(hit_b0), _count_b, lambda st: st[1], (zm_b0, cb0, hit_b0))
    else:
        cb_i = cb0

    ma0 = _ma(0)
    hit_a0 = neg & (kk >= 2) & (jnp.abs(z_mass) >= ma0)
    zm_a0 = z_mass + jnp.where(hit_a0, ma0, 0.0)
    ca0 = hit_a0.astype(jnp.int32)
    if max_sweep > 1:
        def _count_a(carry):
            def _step(st, j):
                zm, ca, flag = st
                ma_j = _ma(j)
                hit = flag & neg & (kk >= 2 + j) & (jnp.abs(zm) >= ma_j)
                return (zm + jnp.where(hit, ma_j, 0.0), ca + hit.astype(jnp.int32), hit), None
            (_, ca, _), _ = jax.lax.scan(_step, carry, jnp.arange(1, max_sweep, dtype=jnp.int32))
            return ca
        ca_i = jax.lax.cond(jnp.any(hit_a0), _count_a, lambda st: st[1], (zm_a0, ca0, hit_a0))
    else:
        ca_i = ca0
    return cb_i, ca_i


def _courant_sweeps(z_mass, m_pad):
    """Exact upward & downward multi-cell Courant sweeps with O(nC * nlev)
    bounded reverse-mode memory, deterministic injective-per-step GPU adjoints,
    local-sum numerical stability, and full higher-order AD (JVP/VJP/HVP).

    Step 1 determines integer donor counts ``(cb_i, ca_i)`` under
    ``stop_gradient`` (zero AD tape).  Step 2 evaluates ``(zm_b, jks_mass_b,
    zm_a, jks_mass_a)`` directly for ``|CFL| < 1`` (O(1)) or via a purely
    additive ``@jax.checkpoint`` local scan over ``j`` when ``|CFL| >= 1``
    (zero carry history saved across ``j``, injective on real cells ``0..nlev-1``
    at every step, exact local floating-point accumulation order)."""
    nlev = m_pad.shape[1] - 1
    max_sweep = _max_sweep(nlev)
    kk = jnp.arange(nlev + 1, dtype=jnp.int32)
    c_dtype = z_mass.dtype
    z0 = jnp.zeros((), dtype=c_dtype)

    cb_i, ca_i = jax.lax.stop_gradient(_courant_counts(z_mass, m_pad))
    cfl_b = cb_i.astype(c_dtype)
    cfl_a = jnp.zeros_like(z_mass) - ca_i.astype(c_dtype)

    def _mb(j):
        return m_pad[:, jnp.minimum(kk + j, nlev)]

    def _ma(j):
        return m_pad[:, jnp.where(kk - 1 - j >= 0, kk - 1 - j, nlev)]

    def _eval_b_fast(args):
        zm_in, mp_in = args
        return zm_in, mp_in[:, jnp.minimum(kk, nlev)]

    def _eval_b_multi(args):
        zm_in, mp_in = args

        @jax.checkpoint
        def _step_b(acc, j):
            zm_acc, jks_acc = acc
            mb_j = mp_in[:, jnp.minimum(kk + j, nlev)]
            mb_jp1 = mp_in[:, jnp.minimum(kk + j + 1, nlev)]
            zm_acc = zm_acc - jnp.where(j < cb_i, mb_j, z0)
            jks_acc = jks_acc + jnp.where(cb_i == j + 1, mb_jp1, z0)
            return (zm_acc, jks_acc), None

        jks_init = jnp.where(cb_i == 0, mp_in[:, jnp.minimum(kk, nlev)], z0)
        (zm_out, jks_out), _ = jax.lax.scan(
            _step_b, (zm_in, jks_init), jnp.arange(max_sweep, dtype=jnp.int32))
        return zm_out, jks_out

    zm_b, jks_mass_b = jax.lax.cond(
        jnp.any(cb_i > 0), _eval_b_multi, _eval_b_fast, (z_mass, m_pad))

    def _eval_a_fast(args):
        zm_in, mp_in = args
        return zm_in, mp_in[:, jnp.where(kk - 1 >= 0, kk - 1, nlev)]

    def _eval_a_multi(args):
        zm_in, mp_in = args

        @jax.checkpoint
        def _step_a(acc, j):
            zm_acc, jks_acc = acc
            ma_j = mp_in[:, jnp.where(kk - 1 - j >= 0, kk - 1 - j, nlev)]
            ma_jp1 = mp_in[:, jnp.where(kk - 2 - j >= 0, kk - 2 - j, nlev)]
            zm_acc = zm_acc + jnp.where(j < ca_i, ma_j, z0)
            jks_acc = jks_acc + jnp.where(ca_i == j + 1, ma_jp1, z0)
            return (zm_acc, jks_acc), None

        jks_init = jnp.where(
            ca_i == 0, mp_in[:, jnp.where(kk - 1 >= 0, kk - 1, nlev)], z0)
        (zm_out, jks_out), _ = jax.lax.scan(
            _step_a, (zm_in, jks_init), jnp.arange(max_sweep, dtype=jnp.int32))
        return zm_out, jks_out

    zm_a, jks_mass_a = jax.lax.cond(
        jnp.any(ca_i > 0), _eval_a_multi, _eval_a_fast, (z_mass, m_pad))

    return zm_b, cfl_b, jks_mass_b, zm_a, cfl_a, jks_mass_a


def _vertical_courant_plan(mass_flx_ic, rhodz_now, dt, q_dtype):
    """Tracer-independent vertical PPM Courant numbers and donor indices.

    Preserves the promoted air-mass precision (matching the original
    ``concatenate([_shift_down(rhodz_now, j), zeros(..., q.dtype)])``) so
    FP32 tracers paired with FP64 air masses never lose donor-selection
    precision."""
    nC, nlev = rhodz_now.shape
    z_mass = dt * mass_flx_ic                                   # (nC, nlev+1)
    m_dtype = jnp.result_type(rhodz_now, z_mass, q_dtype)
    z_mass_m = z_mass.astype(m_dtype)
    kk = jnp.arange(nlev + 1, dtype=jnp.int32)
    z1 = jnp.zeros((nC, 1), m_dtype)
    m_pad = jnp.concatenate([jnp.asarray(rhodz_now, dtype=m_dtype), z1], axis=1)

    zm_b, cfl_b, jks_mass_b, zm_a, cfl_a, jks_mass_a = _courant_sweeps(z_mass_m, m_pad)
    pos = z_mass_m >= 0.0
    neg = ~pos

    frac_b = jnp.where(pos, _qdiv(zm_b, jnp.where(pos & (jks_mass_b > 0), jks_mass_b, 1.0)), 0.0)
    cnt_b, frc_b = cfl_b.astype(q_dtype), jnp.where(frac_b < 1.0, frac_b, 1.0 - _WP_EPS)
    frac_a = jnp.where(neg, _qdiv(zm_a, jnp.where(neg & (jks_mass_a > 0), jks_mass_a, 1.0)), 0.0)
    cnt_a, frc_a = cfl_a.astype(q_dtype), jnp.where(jnp.abs(frac_a) < 1.0, frac_a, _WP_EPS - 1.0)
    inner = (kk >= 1) & (kk <= nlev - 1)

    wsign = jnp.where(pos, 1.0, -1.0)
    js = jnp.where(inner, jnp.where(pos, cnt_b, -cnt_a), 0.0)
    cfrac = jnp.where(inner, jnp.where(pos, frc_b, -frc_a), 0.0)
    in_slev = jnp.where(pos, True, kk.astype(q_dtype) - 1.0 - js >= 0.0)
    jsi = js - 1.0
    in_slev_i = jnp.where(pos, True, kk.astype(q_dtype) - 1.0 - jsi >= 0.0)
    has_swept = jnp.any(js > 0.0)
    return (pos, wsign, js, jsi, cfrac, in_slev, in_slev_i,
            inner, m_pad, has_swept)


def _gather_donors(q_pad, dq_pad, a1_pad, pos, js, has_swept):
    """Deterministic donor gather for ``(q_pad, dq_pad, a1_pad)`` with exact
    signed-zero normalization (``+ 0.0``), bounded O(nC * nlev) reverse-mode
    memory, and deterministic GPU VJP.

    - Fast path (``|CFL_v| < 1``, ``has_swept == False``): O(1) direct shift
      select with zero gather/scatter-add.
    - Multi-cell path (``has_swept == True``): purely additive
      ``@jax.checkpoint`` ascending-``j`` ``lax.scan`` (recomputes ``js == j``
      masks during transposition instead of retaining an O(nC * nlev^2) mask
      tape, and uses injective-per-step real-cell indexing)."""
    batched = (q_pad.ndim == 3)
    nC, nlev_p1 = q_pad.shape[:2]
    nlev = nlev_p1 - 1
    max_sweep = _max_sweep(nlev)
    kk = jnp.arange(nlev_p1, dtype=jnp.int32)
    m1 = pos[..., None] if batched else pos
    m2 = (~pos)[..., None] if batched else (~pos)
    js_b = js[..., None] if batched else js
    z0 = jnp.zeros((), dtype=q_pad.dtype)
    z1 = jnp.zeros((nC, 1) + q_pad.shape[2:], q_pad.dtype)

    def _fast(args):
        qp, dqp, a1p = args
        # j=0: upward donor is cell kk (f_pad), downward donor is cell kk-1
        return (
            jnp.where(m1, qp, jnp.concatenate([z1, qp[:, :-1]], axis=1)) + z0,
            jnp.where(m1, dqp, jnp.concatenate([z1, dqp[:, :-1]], axis=1)) + z0,
            jnp.where(m1, a1p, jnp.concatenate([z1, a1p[:, :-1]], axis=1)) + z0,
        )

    def _multi(args):
        qp, dqp, a1p = args

        @jax.checkpoint
        def _gstep(acc, j):
            eq = (js_b == j)
            sel_b = m1 & eq
            sel_a = m2 & eq
            ib = jnp.minimum(kk + j, nlev)
            ia = jnp.where(kk - 1 - j >= 0, kk - 1 - j, nlev)
            c0, c1, c2 = acc
            c0 = c0 + jnp.where(sel_b, qp[:, ib], z0) + jnp.where(sel_a, qp[:, ia], z0)
            c1 = c1 + jnp.where(sel_b, dqp[:, ib], z0) + jnp.where(sel_a, dqp[:, ia], z0)
            c2 = c2 + jnp.where(sel_b, a1p[:, ib], z0) + jnp.where(sel_a, a1p[:, ia], z0)
            return (c0, c1, c2), None

        z_out = jnp.zeros_like(qp)
        out, _ = jax.lax.scan(
            _gstep, (z_out, z_out, z_out),
            jnp.arange(max_sweep + 1, dtype=jnp.int32))
        return out

    return jax.lax.cond(has_swept, _multi, _fast, (q_pad, dq_pad, a1_pad))


def _ppm_reconstruct_and_qint(q, dz, cfg: ICONTracerConfig, vplan, *,
                              gather_donors: bool = True):
    """PPM reconstruction for a single tracer ``(nC, nlev)`` or native batch
    ``(nC, nlev, ntr)``.  When ``gather_donors=False`` (used by ``_v_step_batch``
    so ``lax.cond(has_swept, ...)`` stays outside any ``vmap``), returns
    ``(q_pad, dq_pad, a1_pad)``; otherwise returns ``(q_pad, q_int)``."""
    batched = (q.ndim == 3)
    nC, nlev = q.shape[:2]
    w = cfg.limiter_width
    dz_b = dz[..., None] if batched else dz
    qscale = jnp.max(jnp.abs(q), axis=1, keepdims=True)
    qscale = jnp.where(qscale > 0, qscale, 1.0)
    # ---- slope (k = 1..nlev-1; bottom uses the one-sided form)
    hm1 = _shift_up(dz_b, 1, 1.0)
    hp1 = _shift_down(dz_b, 1, 1.0)
    qm1, qp1 = _shift_up(q, 1), _shift_down(q, 1)
    zfac_m1 = (q - qm1) / (dz_b + hm1)
    zfac = (qp1 - q) / (hp1 + dz_b)
    slope_a = dz_b / (hm1 + dz_b + hp1) * ((2 * hm1 + dz_b) * zfac + (dz_b + 2 * hp1) * zfac_m1)
    slope_b = dz_b / (hm1 + dz_b + dz_b) * (dz_b + 2 * dz_b) * zfac_m1
    k = jnp.arange(nlev)[None, :, None] if batched else jnp.arange(nlev)[None, :]
    slope = jnp.where(k == nlev - 1, slope_b, slope_a)
    slope = jnp.where(k == 0, 0.0, slope)
    if cfg.vertical_limiter == "semi_monotonic":
        cmin_last = jnp.minimum(qm1, q)
        cmin = jnp.where(k == nlev - 1, cmin_last, jnp.minimum(cmin_last, qp1))
        sl = _min_nonneg(jnp.abs(slope), 2.0 * (q - cmin), w)
        sl = jnp.where(k == 0, slope, jnp.where(slope >= 0.0, sl, -sl))
        slope = sl
    # ---- face values at half levels (0..nlev)
    face = jnp.zeros((nC, nlev + 1) + q.shape[2:], q.dtype)
    face = face.at[:, 0].set(q[:, 0]).at[:, nlev].set(q[:, nlev - 1])

    def quad(kh):    # face kh between cells kh-1 (m1) and kh
        h, h_m1 = dz_b[:, kh], dz_b[:, kh - 1]
        c, c_m1 = q[:, kh], q[:, kh - 1]
        return c * (1.0 - h / h_m1) + h / (h_m1 + h) * (h / h_m1 * c + c_m1)
    face = face.at[:, 1].set(quad(1)).at[:, nlev - 1].set(quad(nlev - 1))
    kh = np.arange(2, nlev - 1)
    if kh.size:
        hm2, hm1_, h, hp1_ = dz_b[:, kh - 2], dz_b[:, kh - 1], dz_b[:, kh], dz_b[:, kh + 1]
        cm1, c = q[:, kh - 1], q[:, kh]
        s_above, s_below = slope[:, kh - 1], slope[:, kh]
        g1 = hm1_ / (hm1_ + h)
        g2 = 1.0 / (hm2 + hm1_ + h + hp1_)
        g3 = (hm2 + hm1_) / (2.0 * hm1_ + h)
        g4 = (hp1_ + h) / (2.0 * h + hm1_)
        f = cm1 + g1 * (c - cm1) + g2 * ((2.0 * h * g1) * (g3 - g4) * (c - cm1)
                                         - g3 * hm1_ * s_below + g4 * h * s_above)
        face = face.at[:, kh].set(f)
    f_up, f_low = face[:, :-1], face[:, 1:]
    if cfg.vertical_limiter == "semi_monotonic":
        delta = f_up - f_low
        a6 = 6.0 * (q - 0.5 * (f_up + f_low))
        lim = _step(_qdiv(-a6 - jnp.abs(delta), qscale), w, True)
        under = _step(_qdiv(jnp.minimum(f_up, f_low) - q, qscale), w, True)
        upper = _step(_qdiv(f_up - f_low, qscale), w, True)
        lu_a, ll_a = q, q
        lu_b, ll_b = 3.0 * q - 2.0 * f_low, f_low
        lu_c, ll_c = f_up, 3.0 * q - 2.0 * f_up
        lu = under * lu_a + (1 - under) * (upper * lu_b + (1 - upper) * lu_c)
        ll = under * ll_a + (1 - under) * (upper * ll_b + (1 - upper) * ll_c)
        f_up = lim * lu + (1 - lim) * f_up
        f_low = lim * ll + (1 - lim) * f_low
    dq = 0.5 * (f_up - f_low)
    a1 = q - 0.5 * (f_up + f_low)
    if cfg.vertical_positivity == "parabola_scaling":
        theta = _positive_parabola(q, f_up, f_low, qscale, w)
        dq, a1 = theta * dq, theta * a1

    z1 = jnp.zeros((nC, 1) + q.shape[2:], q.dtype)
    q_pad = jnp.concatenate([q, z1], axis=1)
    dq_pad = jnp.concatenate([dq, z1], axis=1)
    a1_pad = jnp.concatenate([a1, z1], axis=1)
    if not gather_donors:
        return q_pad, dq_pad, a1_pad
    (pos, wsign, js, _, cfrac, _, _, _, _, has_swept) = vplan
    cc_j, dq_j, a1_j = _gather_donors(q_pad, dq_pad, a1_pad, pos, js, has_swept)
    wsign_b = wsign[..., None] if batched else wsign
    cfrac_b = cfrac[..., None] if batched else cfrac
    q_int = cc_j + wsign_b * (dq_j * (1.0 - cfrac_b)) - a1_j * (1.0 - 3.0 * cfrac_b
                                                                 + 2.0 * cfrac_b * cfrac_b)
    return q_pad, q_int


def _swept_dev_op(q_pad, q_int, m_pad, pos, js, has_swept):
    """Multi-cell integer-flux deviation ``dev`` with O(nC * nlev * ntr)
    bounded reverse-mode memory, local accumulation (no prefix-sum cancellation),
    deterministic injective-per-step GPU VJP, and exact higher-order AD."""
    batched = (q_pad.ndim == 3)
    nlev = q_pad.shape[1] - 1
    max_sweep = _max_sweep(nlev)
    kk = jnp.arange(nlev + 1, dtype=jnp.int32)
    m1 = pos[..., None] if batched else pos
    m2 = (~pos)[..., None] if batched else (~pos)
    jsi_b = (js - 1.0)[..., None] if batched else (js - 1.0)
    m_pad_b = m_pad[..., None] if batched else m_pad
    out_dtype = jnp.result_type(q_pad, q_int, m_pad)
    z0 = jnp.zeros((), dtype=out_dtype)

    def _fwd(args):
        q_p, q_i, m_p = args

        @jax.checkpoint
        def _dev_step(acc, j):
            sel = jsi_b >= j
            ib = jnp.minimum(kk + j, nlev)
            ia = jnp.where(kk - 1 - j >= 0, kk - 1 - j, nlev)
            term_b = jnp.where(m1 & sel, (q_p[:, ib] - q_i) * m_p[:, ib], z0)
            term_a = jnp.where(m2 & sel, (q_p[:, ia] - q_i) * m_p[:, ia], z0)
            return acc + term_b + term_a, None

        dev_out, _ = jax.lax.scan(
            _dev_step,
            jnp.zeros(q_i.shape, out_dtype),
            jnp.arange(max_sweep + 1, dtype=jnp.int32),
        )
        return dev_out

    return jax.lax.cond(
        has_swept,
        _fwd,
        lambda args: jnp.zeros(args[1].shape, out_dtype),
        (q_pad, q_int, m_pad_b),
    )


def _assemble_vertical_flux(q_pad, q_int, mass_flx_ic, dt, nlev: int, vplan):
    """Assemble upward PPM tracer flux from ``(q_pad, q_int)`` for either a
    single tracer ``(nC, nlev+1)`` or a batch ``(nC, nlev+1, ntr)``, keeping
    ``lax.cond(has_swept, ...)`` OUTSIDE any ``vmap``."""
    batched = (q_pad.ndim == 3)
    (pos, wsign, js, _, _, in_slev, in_slev_i,
     inner, m_pad, has_swept) = vplan
    wsign_b = wsign[..., None] if batched else wsign
    mflx_b = mass_flx_ic[..., None] if batched else mass_flx_ic
    in_slev_b = in_slev[..., None] if batched else in_slev
    in_slev_i_b = in_slev_i[..., None] if batched else in_slev_i
    inner_b = inner[None, :, None] if batched else inner[None, :]

    dev = _swept_dev_op(q_pad, q_int, m_pad, pos, js, has_swept)
    upflux = (jnp.where(in_slev_b, q_int * mflx_b, 0.0)
              + jnp.where(in_slev_i_b, wsign_b * dev / dt, 0.0))
    return jnp.where(inner_b, upflux, 0.0)


def vertical_tracer_flux(q, mass_flx_ic, rhodz_now, dt, dz, cfg: ICONTracerConfig,
                         *, _vplan=None):
    """Upward tracer mass flux at half levels ``(nC, nlev+1)`` (icon4py
    ``PiecewiseParabolicMethod._compute_numerical_flux``)."""
    _, nlev = q.shape
    vplan = (_vertical_courant_plan(mass_flx_ic, rhodz_now, dt, q.dtype)
             if _vplan is None else _vplan)
    q_pad, q_int = _ppm_reconstruct_and_qint(q, dz, cfg, vplan)
    return _assemble_vertical_flux(q_pad, q_int, mass_flx_ic, dt, nlev, vplan)


# --------------------------------------------------------------------------- #
# 3-D step (Godunov / Marchuk splitting)
# --------------------------------------------------------------------------- #

def intermediate_airmass(mass_flx_ic, airmass_now, airmass_new, dt):
    """icon4py ``apply_density_increment``: the Marchuk intermediate air mass,
    ``(vertical-first, horizontal-first)`` = ``(m_now + dt dF_v,
    max(0.1 m_new, m_new) - dt dF_v)``."""
    vinc = dt * (mass_flx_ic[:, 1:] - mass_flx_ic[:, :-1])    # bottom minus top
    return airmass_now + vinc, jnp.maximum(0.1 * airmass_new, airmass_new) - vinc


def vertical_step(q, mass_flx_ic, m_now, m_new, dt, dz, cfg: ICONTracerConfig,
                  *, _vplan=None):
    """Vertical PPM half step: ``(q m_now + dt dF_tracer) / m_new``."""
    fl = vertical_tracer_flux(q, mass_flx_ic, m_now, dt, dz, cfg, _vplan=_vplan)
    if cfg.positive_definite_limiter:
        # ICON's exact min(1, .) (no RULE 5 band; user decision, codex r13)
        fl = pd.limit_column_fluxes(q * m_now, fl, dt)
    return _qdiv(q * m_now + dt * (fl[:, 1:] - fl[:, :-1]), m_new)


def advect_tracer(q, vn_traj, mass_flx_me, mass_flx_ic, airmass_now, airmass_new, dt,
                  even, grid, dz, pinv, cfg: ICONTracerConfig,
                  *, _hplan=None, _vplan=None, _m_inter=None):
    """One tracer step (icon4py ``GodunovSplittingAdvection._advect``).
    ``even`` (traced 0/1): vertical first when 1, horizontal first when 0.
    The intermediate air mass must be positive (checked by
    :func:`advect_tracers`)."""
    if _m_inter is None:
        m_vfirst, m_hfirst = intermediate_airmass(mass_flx_ic, airmass_now, airmass_new, dt)
    else:
        m_vfirst, m_hfirst = _m_inter
    div_h = lambda f: op.divergence(f, grid)                  # noqa: E731

    def h_step(qq, m_now, m_new):
        fl = horizontal_tracer_flux(
            qq, vn_traj, mass_flx_me, m_now, dt, grid, pinv, cfg, _hplan=_hplan)
        return _qdiv(qq * m_now - dt * div_h(fl), m_new)

    def v_step(qq, m_now, m_new):
        return vertical_step(qq, mass_flx_ic, m_now, m_new, dt, dz, cfg, _vplan=_vplan)

    def vert_first(_):
        return h_step(v_step(q, airmass_now, m_vfirst), m_vfirst, airmass_new)

    def horiz_first(_):
        return v_step(h_step(q, airmass_now, m_hfirst), m_hfirst, airmass_new)

    return jax.lax.cond(even > 0.5, vert_first, horiz_first, None)


def _v_step_batch(qs, mass_flx_ic, m_now, m_new, dt, dz, cfg: ICONTracerConfig, vplan):
    """Vertical PPM half step natively over ``(nC, nlev, ntr)`` (zero vmap transpose),
    falling back to per-tracer vmap when ``_min_nonneg`` is monkeypatched, while
    always keeping ``_gather_donors`` and ``_swept_dev_op`` ``lax.cond`` outside
    ``vmap``."""
    nlev = qs.shape[1]
    if _min_nonneg is _ORIG_MIN_NONNEG:
        q_pad_all, q_int_all = _ppm_reconstruct_and_qint(qs, dz, cfg, vplan)
    else:
        q_pad_all, dq_pad_all, a1_pad_all = jax.vmap(
            lambda qq: _ppm_reconstruct_and_qint(
                qq, dz, cfg, vplan, gather_donors=False),
            in_axes=2, out_axes=2)(qs)
        (pos, wsign, js, _, cfrac, _, _, _, _, has_swept) = vplan
        cc_j, dq_j, a1_j = _gather_donors(
            q_pad_all, dq_pad_all, a1_pad_all, pos, js, has_swept)
        wsign_b, cfrac_b = wsign[..., None], cfrac[..., None]
        q_int_all = (cc_j + wsign_b * (dq_j * (1.0 - cfrac_b))
                     - a1_j * (1.0 - 3.0 * cfrac_b + 2.0 * cfrac_b * cfrac_b))
    fl = _assemble_vertical_flux(q_pad_all, q_int_all, mass_flx_ic, dt, nlev, vplan)
    if cfg.positive_definite_limiter:
        fl = jax.vmap(
            lambda qq, fl_i: pd.limit_column_fluxes(qq * m_now, fl_i, dt),
            in_axes=2, out_axes=2)(qs, fl)
    return _qdiv(qs * m_now[:, :, None] + dt * (fl[:, 1:, :] - fl[:, :-1, :]),
                 m_new[:, :, None])


def _h_step_batch(qs, vn_traj, mass_flx_me, m_now, m_new, dt, grid, pinv,
                  cfg: ICONTracerConfig, hplan):
    """Horizontal Miura half step natively over ``(nC, nlev, ntr)`` (zero vmap transpose)."""
    fl = horizontal_tracer_flux(
        qs, vn_traj, mass_flx_me, m_now, dt, grid, pinv, cfg, _hplan=hplan)
    return _qdiv(qs * m_now[:, :, None] - dt * op.divergence(fl, grid), m_new[:, :, None])


def advect_tracers(tracers, prep, airmass_now, airmass_new, dt, even, grid, metrics, pinv,
                   cfg: ICONTracerConfig, *, _guard: bool = True):
    """All tracers ``(nC, nlev, ntr)`` (vmapped over the tracer axis, with
    Marchuk order ``lax.cond`` and vertical-sweep ``lax.cond`` hoisted outside
    ``vmap`` so only the active splitting order and active sweep branch execute).

    STRICT PATH (vote 2026-12-02, codex A / author A; horizontal part codex
    review r1): positive air masses
    before and after the step do not make the Marchuk intermediate mass of
    the selected order positive (a vertical mass-flux Courant number >= 1
    against the horizontal increment).  icon4py has no guard; here a
    non-positive intermediate mass of the order actually taken fails the
    step (``equinox.error_if`` + a NaN poison on the tracers, the repo's
    Kessler / Morrison strict pattern: ``error_if`` sits outside AD, so the
    poison keeps ``jit(grad(.))`` from returning a finite gradient of an
    invalid step) instead of dividing by it."""
    if not jax.config.read("jax_enable_x64"):
        raise ValueError("ICON tracer transport runs in float64 (ICON wp = double, "
                         "TRANSPORT_DTYPE): enable JAX x64")
    store = tracers.dtype
    w_prep = jax.tree.map(_wp, prep)
    w_now, w_new, w_dt = _wp(airmass_now), _wp(airmass_new), _wp(dt)
    w_tr = _wp(tracers)
    w_dz = _wp(metrics.ddqz_z_full)
    # Precompute tracer-independent trajectory weights and vertical Courant plan
    # ONCE for all tracers, and keep lax.cond(even > 0.5, ...) OUTSIDE vmap!
    m_vfirst, m_hfirst = intermediate_airmass(w_prep.mass_flx_ic, w_now, w_new, w_dt)
    hplan = _horizontal_traj_plan(w_prep.vn_traj, w_dt, grid, cfg.upwind_width)
    m_v_in = jnp.where(even > 0.5, w_now, m_hfirst)
    vplan = _vertical_courant_plan(w_prep.mass_flx_ic, m_v_in, w_dt, TRANSPORT_DTYPE)

    def _vert_first(qs):
        q1 = _v_step_batch(qs, w_prep.mass_flx_ic, w_now, m_vfirst, w_dt, w_dz, cfg, vplan)
        return _h_step_batch(q1, w_prep.vn_traj, w_prep.mass_flx_me, m_vfirst, w_new,
                             w_dt, grid, pinv, cfg, hplan)

    def _horiz_first(qs):
        q1 = _h_step_batch(qs, w_prep.vn_traj, w_prep.mass_flx_me, w_now, m_hfirst,
                             w_dt, grid, pinv, cfg, hplan)
        return _v_step_batch(q1, w_prep.mass_flx_ic, m_hfirst, w_new, w_dt, w_dz, cfg, vplan)

    out = jax.lax.cond(even > 0.5, _vert_first, _horiz_first, w_tr).astype(store)
    if not _guard:
        return out
    return guard_inadmissible(
        out,
        inadmissible_transport_step(prep, airmass_now, airmass_new, dt, even, grid, cfg),
        inputs=(tracers, prep, airmass_now, airmass_new, even, dt))


def inadmissible_transport_step(prep, airmass_now, airmass_new, dt, even, grid,
                                cfg: ICONTracerConfig):
    """Traced bool: the tracer step of these fluxes is inadmissible (see
    :func:`advect_tracers`), judged at the transport's working precision."""
    prep, airmass_now, airmass_new, dt = (
        jax.tree.map(_wp, x) for x in (prep, airmass_now, airmass_new, dt))
    m_v, m_h = intermediate_airmass(prep.mass_flx_ic, airmass_now, airmass_new, dt)
    vfirst = even > 0.5
    # every air mass a sweep divides by: the selected intermediate one and the
    # endpoints (codex r2: positive intermediates with a zero final mass)
    # ``~(x > 0)`` also rejects NaN; a non-positive or non-finite step length
    # divides PPM's Courant numbers by zero (codex r4)
    m_sel = jnp.where(vfirst, m_v, m_h)
    bad_mid = (jnp.any(~(m_sel > 0.0)) | ~jnp.all(jnp.isfinite(m_sel)) | jnp.any(~(airmass_new > 0.0))
               | jnp.any(~(airmass_now > 0.0)) | ~(jnp.asarray(dt) > 0.0)
               | ~jnp.isfinite(jnp.asarray(dt)) | ~jnp.all(jnp.isfinite(airmass_new))
               | ~jnp.all(jnp.isfinite(airmass_now)))
    # drained layers (see DRAINED_LAYER_RTOL): start-of-step (a divisor of the
    # PPM Courant fractions; vote r13 A/A/A), selected intermediate and final
    # (the intermediate of the order not taken divides nothing)
    floor = DRAINED_LAYER_RTOL * jnp.mean(airmass_now, axis=1, keepdims=True)
    bad_mid = (bad_mid | jnp.any(airmass_now < floor) | jnp.any(m_sel < floor)
               | jnp.any(airmass_new < floor))
    # non-finite transport fluxes (codex r11: a NaN horizontal mass flux made
    # the outflow test below false, so the guard stayed off)
    bad_mid = bad_mid | ~jnp.all(jnp.array(
        [jnp.all(jnp.isfinite(x)) for x in (prep.vn_traj, prep.mass_flx_me, prep.mass_flx_ic)]))
    # horizontal admissibility (codex merge review r1): Miura is a one-cell
    # scheme, so the AIR leaving a cell through its edges in the step must be
    # less than the air mass the horizontal sweep starts from (m_now when
    # horizontal-first, the vertical-first intermediate mass otherwise);
    # beyond it the positive-definite limiter caps the tracer outflow below
    # the air outflow and a constant mixing ratio is no longer kept
    # ... with the limiter's smooth band (codex r2): the free stream needs
    # m / out >= 1 + limiter_width / 2, where smooth_min_c1(ratio, 1) is
    # exactly 1 (at width 0: m > out)
    out_h = dt * jnp.sum(jnp.maximum(
        0.0, prep.mass_flx_me[grid.c2e] * grid.geofac_div[:, :, None]), axis=1)
    m_h_in = jnp.where(vfirst, m_v, airmass_now)
    if cfg.horizontal_limiter == "positive_definite":
        bad_h = jnp.any(out_h * (1.0 + 0.5 * cfg.limiter_width) >= m_h_in)
    else:
        bad_h = jnp.any(out_h >= m_h_in)
    return bad_mid | bad_h


def guard_inadmissible(tree, bad, inputs=()):
    """Fail (``equinox.error_if``) and NaN-poison EVERY floating leaf of
    ``tree`` when ``bad``: whatever part of the step a caller keeps depends on
    the check, so jit cannot drop it (codex review 2026-12-13: a guard on the
    tracers alone is dead code for a caller that keeps only the dynamics).
    The poison's DERIVATIVE also carries ``where(bad, nan, 0)`` times the
    tangent of every floating leaf of ``inputs`` (the step's inputs), so a
    ``jit(grad(.))`` of any kept output with respect to any input is NaN on
    a rejected step, even where the output does not depend on that input
    (codex r2).  Admissible step: values bitwise, derivatives exact."""
    import equinox as eqx
    tree = eqx.error_if(
        tree, bad,
        "ICON tracer transport: inadmissible step -- the Marchuk intermediate "
        "air mass of the selected splitting order is non-positive (vertical "
        "mass-flux Courant number >= 1 against the horizontal mass increment), "
        "or a final air mass is non-positive, or a cell's horizontal air "
        "outflow reaches the air mass the horizontal sweep starts from (less "
        "the limiter's smoothing band: horizontal Courant number >= 1), or a "
        "layer's start-of-step, selected intermediate or final air mass is "
        "below DRAINED_LAYER_RTOL of its column's mean layer mass (drained "
        "layer), or dt, an air mass, a trajectory wind or a mass flux is "
        "non-finite; shorten the step")
    floating = lambda x: (x is not None and  # noqa: E731
                          jnp.issubdtype(jnp.result_type(x), jnp.floating))
    anchor = [jnp.asarray(x) for x in jax.tree.leaves(inputs) if floating(x)]
    return jax.tree.map(lambda x: _poison(x, bad, anchor) if floating(x) else x, tree)


@jax.custom_jvp
def _poison(x, bad, anchor):
    return x * jnp.where(bad, jnp.nan, 1.0).astype(jnp.result_type(x))


@_poison.defjvp
def _poison_jvp(primals, tangents):
    x, bad, anchor = primals
    tx, _, ta = tangents
    dt_ = jnp.result_type(x)
    nan0 = jnp.where(bad, jnp.nan, 0.0).astype(dt_)
    # masked BEFORE the reduction: an admissible step sums exact zeros (no
    # overflow of large finite tangents into inf * 0 = NaN; codex r3)
    t = sum((jnp.sum(jnp.where(bad, b, 0.0)).astype(dt_) for b in ta), jnp.zeros((), dt_))
    return _poison(x, bad, anchor), tx * jnp.where(bad, jnp.nan, 1.0).astype(dt_) + nan0 * t
