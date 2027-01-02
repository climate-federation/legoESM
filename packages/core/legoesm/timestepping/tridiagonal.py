"""Thomas algorithm for tridiagonal systems, JIT-friendly.

Solves the tridiagonal system:

    a[k] * x[k-1] + b[k] * x[k] + c[k] * x[k+1] = d[k]

for k = 0, ..., n-1, where a[0] = 0 and c[n-1] = 0.

Uses jax.lax.scan for the forward/backward sweeps, enabling
efficient JIT compilation and automatic differentiation.

Used by the semi-implicit acoustic substeps in the compressible
Euler equations to solve for vertical velocity w implicitly.

References
----------
- Thomas, L. H. (1949). Elliptic problems in linear difference equations
  over a network. Watson Sci. Comput. Lab. Report, Columbia University.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from legoesm.core.source_rounding import nemo_source_round

_TINY = float(jnp.finfo(jnp.float32).tiny)  # Smallest normal float32 (~1.18e-38)

# The ``matvec`` of every ``custom_linear_solve`` below is rematerialised: its
# shifted, cast or broadcast copies of the bands and of ``x`` are recomputed in
# the backward pass instead of being saved, so reverse mode keeps the residuals
# the former custom VJPs kept (bands and ``x``).  Without it, the gradient of
# a scan of 8 solves (10242 x 32, float64, CPU) needed 85 MB of temporaries
# instead of 47 MB; with it, 45 MB.
_recompute = partial(jax.checkpoint, policy=jax.checkpoint_policies.nothing_saveable)


def thomas_solve(
    a: jax.Array,
    b: jax.Array,
    c: jax.Array,
    d: jax.Array,
    operation_order: str = "normalised",
) -> jax.Array:
    """Solve a tridiagonal system via the Thomas algorithm.

    Parameters
    ----------
    a : jax.Array, shape (..., n)
        Sub-diagonal coefficients. ``a[..., 0]`` is unused (set to 0).
    b : jax.Array, shape (..., n)
        Main diagonal coefficients (must be nonzero).
    c : jax.Array, shape (..., n)
        Super-diagonal coefficients. ``c[..., -1]`` is unused (set to 0).
    d : jax.Array, shape (..., n)
        Right-hand side vector.

    Returns
    -------
    x : jax.Array, shape (..., n)
        Solution vector.

    Notes
    -----
    The leading dimensions ``...`` are batched over (column-parallel).
    The last dimension is the tridiagonal system size.

    Differentiability: the sweep runs inside ``jax.lax.custom_linear_solve``
    (``solve`` = this sweep, ``transpose_solve`` = the same sweep on the
    transposed bands, ``matvec`` = the tridiagonal product), so JAX
    differentiates the *linear solve*, not the algorithm, in every mode:
    forward ``ẋ = A⁻¹(ḋ − Ȧ x)``, reverse ``d̄ = λ = A⁻ᵀ x̄`` and
    ``Ā = −λ xᵀ`` on the three bands.  The derivative of the raw Thomas
    recursion divides by ``denom**2`` per pivot, so a pivot clamped to
    ``_TINY`` (a near-singular system — e.g. an implicit soil-thermal matrix
    whose heat capacity collapses) makes the *forward* finite but the
    *derivative* overflow to NaN.  Here every derivative is a further solve
    with the SAME stable sweep — no ``1/denom**2`` term ever appears, and the
    forward values are bit-identical to the sweep.

    ``operation_order``:
      * ``"normalised"`` (default) divides by ``b + _TINY`` / ``denom +
        _TINY``, i.e. every pivot carries the clamp described above.
      * ``"nemo_unnormalised"`` transcribes NEMO's own forward elimination and
        has NO pivot clamp: it divides by the running diagonal exactly as the
        Fortran does, because adding a clamp would change the arithmetic this
        arm exists to reproduce. That is safe here because its only caller,
        the sea-ice vertical heat solve (``ice/bitz_lipscomb.py``), builds a
        diagonally dominant matrix, whose pivots stay bounded away from zero.
        A new caller must establish the same property before selecting it.
      * ``"e3sm_vd_lu"`` transcribes E3SM ``vd_lu_decomp``/``vd_lu_solve``
        (bottom-up elimination with reciprocal pivots, top-down back
        substitution), keeping the ``_TINY`` pivot clamp.  Caller: the E3SM
        gravity-wave eddy diffusion (``e3sm_cam.gw_diff_tend``).
      * ``"icon_tdma"`` transcribes ICON libiconmath ``tdma_impl_dp``
        (reciprocal pivot ``m = 1/(b - c'a)`` multiplied in, no pivot clamp).
        Caller: ICON TMX vertical diffusion (``turbulence/icon_tmx.py``),
        whose matrix ``1/dt + diffusion`` is diagonally dominant.
      * ``"icon_tkesv"`` transcribes ICON ``mo_turb_tkesv.f90`` ``tridiag``:
        ``"icon_tdma"`` except that the last row divides by its pivot.
        Caller: ``turbulence/icon_tkesv.py`` (matrix ``1 + diffusion``,
        diagonally dominant).
      * ``"lapack_dgtsv"`` transcribes reference LAPACK ``dgtsv``: Gaussian
        elimination with partial pivoting between adjacent rows, no pivot
        clamp.  Caller: CLUBB (``tridiag_solve_method = lapack``).
      * ``"pcr"`` (opt-in GPU/TPU pure-XLA backend) runs Parallel Cyclic
        Reduction (:func:`_pcr_solve_batched_impl`), an ``O(log n)`` pure-XLA
        parallel reduction with zero sequential scan loops — recommended on
        TPU and on GPU column batches where PCR outperforms cuSPARSE.  Zeroes
        unused endpoints ``a[..., 0]`` and ``c[..., -1]`` and inherits exact
        forward, reverse, and second-order AD from
        ``jax.lax.custom_linear_solve``.
      * ``"jax_linalg"`` (opt-in CPU LAPACK / CUDA cuSPARSE backend) delegates
        the primal and transpose solves to ``jax.lax.linalg.tridiagonal_solve``
        (LAPACK ``gtsv`` on CPU, cuSPARSE ``gtsv2`` on CUDA for ``n >= 3``)
        via :func:`_ffi_tridiagonal_solve`, zeroing unused endpoints
        ``a[..., 0]`` and ``c[..., -1]`` and promoting fp16/bf16 to float32
        before the FFI call.  No ``_TINY`` pivot clamp (singular systems return
        NaN/Inf rather than clamping); on TPU JAX has no native kernel and
        falls back to an unpivoted sequential Thomas sweep (use ``"pcr"`` on
        TPU).  Inherits exact forward, reverse, and second-order AD from
        ``jax.lax.custom_linear_solve``.

    Limitations (by design, not bugs):
      * The derivative is that of the IDEAL solve ``A⁻¹d``.  Where the forward
        clamps a (near-singular) pivot to ``_TINY`` it is a surrogate, not the
        exact derivative of the clamped map — that is the whole point (the exact
        derivative is the NaN we are avoiding), and on a well-conditioned system
        it equals the raw element-wise autodiff to machine precision.
      * All modes come from that one rule: ``jax.jvp``/``jacfwd``, ``jax.grad``,
        forward-over-reverse (``da/curvature.py``'s ``hvp``,
        ``gauss_newton_hvp`` and ``dense_hessian``) and reverse-over-reverse.
        A higher-order derivative is again a solve with the sweep, never a
        derivative of it, so a second derivative at a near-singular pivot
        (1e-30, where the raw sweep's ``1/denom**2`` overflows float32) stays
        finite in float32 too (the #1736 forward-over-reverse differentiated
        the raw sweep there and gave NaN).  Pinned by
        ``test_thomas_solve_custom_vjp.py`` and
        ``tests/timestepping/test_linear_solves_forward_mode.py``.
      * A second derivative is still a solve of a solve: at a pivot near
        1e-25 its intermediates reach ~1/pivot**2 (1e50) and
        overflow float32 even where the Hessian-vector product itself is
        O(1) (measured; float64 is exact there).  The first-order derivative
        in either mode stays finite.
    """
    shape = jnp.broadcast_shapes(*(jnp.shape(v) for v in (a, b, c, d)))
    rhs = jnp.broadcast_to(jnp.asarray(d, jnp.result_type(a, b, c, d)), shape)

    def solve(_matvec, r):
        return _thomas_solve_impl(a, b, c, r, operation_order)

    def transpose_solve(_vecmat, r):
        a_t, c_t = _transposed_bands(a, c, shape)
        return _thomas_solve_impl(a_t, jnp.broadcast_to(b, shape), c_t, r,
                                  operation_order)

    x = jax.lax.custom_linear_solve(partial(_tridiag_matvec, a, b, c), rhs,
                                    solve, transpose_solve)
    return jax.lax.convert_element_type(x, d.dtype)


@_recompute
def _tridiag_matvec(a, b, c, x):
    """``A x`` for the bands of :func:`thomas_solve` (system on the last axis;
    ``a[..., 0]`` and ``c[..., -1]`` multiply nothing).  ``custom_linear_solve``
    only differentiates it in the bands (``Ȧ x``) and transposes it (``Aᵀ``)."""
    a, b, c = (jnp.broadcast_to(jnp.asarray(v, x.dtype), x.shape) for v in (a, b, c))
    lead = [(0, 0)] * (x.ndim - 1)
    return (b * x
            + jnp.pad(a[..., 1:] * x[..., :-1], lead + [(1, 0)])
            + jnp.pad(c[..., :-1] * x[..., 1:], lead + [(0, 1)]))


def _transposed_bands(a, c, shape):
    """Sub- and super-diagonal of ``Aᵀ`` (same main diagonal):
    ``aᵀ[k] = c[k-1]``, ``cᵀ[k] = a[k+1]``, on the full system axis."""
    a, c = jnp.broadcast_to(a, shape), jnp.broadcast_to(c, shape)
    return (jnp.concatenate([jnp.zeros_like(c[..., :1]), c[..., :-1]], axis=-1),
            jnp.concatenate([a[..., 1:], jnp.zeros_like(a[..., :1])], axis=-1))


def _thomas_solve_impl(
    a: jax.Array,
    b: jax.Array,
    c: jax.Array,
    d: jax.Array,
    operation_order: str = "normalised",
) -> jax.Array:
    """Raw Thomas forward sweep (the primal computation; see ``thomas_solve``)."""
    n = b.shape[-1]

    # Promote a/b/c/d to a common working dtype before solving. Under x64 the
    # implicit-diffusion coefficients (a,b,c built from f64 K_v/dz/dt) are f64
    # while the RHS d (the f32-storage tracer field) is f32; the per-row updates
    # then promote to f64 and scatter into the f32 c_star/d_star/x buffers -> an
    # implicit f64->f32 downcast FutureWarning (a future JAX error). Solve in the
    # higher precision, then return the solution in the RHS dtype so callers'
    # state stores stay dtype-stable. (The prior mixed-precision path downcast the
    # d-derived terms to f32 anyway, so this is strictly more accurate.)
    out_dtype = d.dtype
    work_dtype = jnp.result_type(a, b, c, d)
    a = jnp.asarray(a, work_dtype)
    b = jnp.asarray(b, work_dtype)
    c = jnp.asarray(c, work_dtype)
    d = jnp.asarray(d, work_dtype)

    if operation_order in ("nemo_unnormalised", "nemo_unnormalised_unrounded"):
        # Materialize every intermediate of NEMO's statements so XLA cannot
        # contract or reassociate them: `b - (a * c) / prev` forward
        # (`icethd_zdf_bl99.f90:537-538`), `(r - c * x) / diag` backward (`:548-567`).
        round_prod = (
            nemo_source_round
            if operation_order == "nemo_unnormalised"
            else (lambda x: x)
        )
        # Rows are unrolled (n is static): a loop over them launched several GPU
        # kernels per row.  In both orders b and d are rounded on entry (a no-op
        # under nemo_fast): the loop buffer used to keep a caller's products, and
        # the adjoint's cotangent, out of the first subtractions.
        a, b, c, d = jnp.broadcast_arrays(a, b, c, d)
        n = b.shape[-1]
        diagonal = [nemo_source_round(b[..., k]) for k in range(n)]
        rhs = [nemo_source_round(d[..., k]) for k in range(n)]
        for k in range(1, n):
            previous = diagonal[k - 1]
            diagonal[k] = diagonal[k] - round_prod(
                round_prod(a[..., k] * c[..., k - 1]) / previous)
            rhs[k] = rhs[k] - round_prod(
                round_prod(a[..., k] * rhs[k - 1]) / previous)
        solution = [None] * (n - 1) + [rhs[-1] / diagonal[-1]]
        for k in range(n - 2, -1, -1):  # NEMO's back substitution
            solution[k] = round_prod(
                rhs[k] - round_prod(c[..., k] * solution[k + 1])) / diagonal[k]
        return jax.lax.convert_element_type(
            jnp.stack(solution, axis=-1), out_dtype)

    if operation_order == "e3sm_vd_lu":
        # E3SM vdiff_lu_solver.F90 (v3.0.1) vd_lu_decomp + vd_lu_solve: the
        # elimination runs BOTTOM-UP with reciprocal pivots
        #   dnom(k) = 1/(1 + ca + cc - ca*ze(k+1)),  ze(k) = cc*dnom(k),
        #   zf(k) = (q(k) + ca*zf(k+1))*dnom(k)
        # and the back substitution top-down, q(k) = zf(k) + ze(k)*q(k-1),
        # with ca = -c (super-diagonal), cc = -a (sub-diagonal) and
        # b = 1 + ca + cc.  The pivot keeps the ``+ _TINY`` clamp of the
        # default order (the caller e3sm_cam gw_diff_tend had it before):
        # for an O(1) implicit-diffusion pivot it rounds away exactly, so
        # the arithmetic is the Fortran's.
        ca, cc_, b_, d_ = (jnp.moveaxis(v, -1, 0)
                           for v in jnp.broadcast_arrays(-c, -a, b, d))

        def lu_up(carry, row):
            ze_next, zf_next = carry
            ca_k, cc_k, b_k, d_k = row
            dnom = 1.0 / ((b_k - ca_k * ze_next) + _TINY)
            ze_k = cc_k * dnom
            zf_k = (d_k + ca_k * zf_next) * dnom
            return (ze_k, zf_k), (ze_k, zf_k)

        zero = jnp.zeros_like(d_[0])
        _, (ze, zf) = jax.lax.scan(lu_up, (zero, zero), (ca, cc_, b_, d_),
                                   reverse=True)

        def lu_down(x_prev, row):
            ze_k, zf_k = row
            x_k = zf_k + ze_k * x_prev
            return x_k, x_k

        _, x = jax.lax.scan(lu_down, zero, (ze, zf))
        x = jnp.moveaxis(x, 0, -1)
        return jax.lax.convert_element_type(x, out_dtype)

    if operation_order in ("icon_tdma", "icon_tkesv"):
        # ICON libiconmath a66ba16b mo_math_utilities.F90 tdma_impl_dp (:158-216):
        #   c'(1) = c/b, d'(1) = d/b; m = 1/(b - c'(k-1) a); c' = c m;
        #   d' = (d - d'(k-1) a) m; x(n) = d'(n); x = d' - c' x(k+1).
        # No pivot clamp, as the Fortran.  Caller: ICON TMX vertical diffusion
        # (physics/turbulence/icon_tmx.py), whose b = 1/dt + diffusion is
        # diagonally dominant.
        a_, b_, c_, d_ = (jnp.moveaxis(v, -1, 0)
                          for v in jnp.broadcast_arrays(a, b, c, d))
        cp0, dp0 = c_[0] / b_[0], d_[0] / b_[0]
        if a_.shape[0] == 1:          # length of the BROADCAST system, not of b
            return jax.lax.convert_element_type(jnp.moveaxis(dp0[None], 0, -1), out_dtype)

        def fwd(carry, row):
            cp, dp = carry
            a_k, b_k, c_k, d_k = row
            m = 1.0 / (b_k - cp * a_k)
            cp_k = c_k * m
            dp_k = (d_k - dp * a_k) * m
            return (cp_k, dp_k), (cp_k, dp_k)

        _, (cps, dps) = jax.lax.scan(fwd, (cp0, dp0), (a_[1:], b_[1:], c_[1:], d_[1:]))
        cps = jnp.concatenate([cp0[None], cps], axis=0)
        dps = jnp.concatenate([dp0[None], dps], axis=0)
        if operation_order == "icon_tkesv":      # mo_turb_tkesv.f90:4859
            dps = dps.at[-1].set((d_[-1] - dps[-2] * a_[-1]) / (b_[-1] - cps[-2] * a_[-1]))

        def back(x_next, row):
            cp_k, dp_k = row
            x_k = dp_k - cp_k * x_next
            return x_k, x_k

        _, xs = jax.lax.scan(back, dps[-1], (cps[:-1], dps[:-1]), reverse=True)
        x = jnp.concatenate([xs, dps[-1:]], axis=0)
        return jax.lax.convert_element_type(jnp.moveaxis(x, 0, -1), out_dtype)

    if operation_order == "lapack_dgtsv":
        # Reference LAPACK dgtsv (v3.x, NRHS=1): elimination with partial
        # pivoting between rows i and i+1 (DL = a[1:], D = b, DU = c[:-1]),
        # second super-diagonal fill in DL, then the back solve dividing by D.
        # No pivot clamp: dgtsv returns INFO>0 on a zero pivot instead.
        a_, b_, c_, d_ = (jnp.moveaxis(v, -1, 0)
                          for v in jnp.broadcast_arrays(a, b, c, d))
        if n == 1:
            return jax.lax.convert_element_type(
                jnp.moveaxis(d_[:1] / b_[:1], 0, -1), out_dtype)

        def eliminate(carry, row):
            di, dui, bi = carry
            dli, d1, du1, b1 = row
            keep = jnp.abs(di) >= jnp.abs(dli)
            f_keep = dli / jnp.where(keep, di, 1.0)
            f_swap = di / jnp.where(keep, 1.0, dli)
            d_next = jnp.where(keep, d1 - f_keep * dui, dui - f_swap * d1)
            du_next = jnp.where(keep, du1, -f_swap * du1)
            b_next = jnp.where(keep, b1 - f_keep * bi, bi - f_swap * b1)
            out = (jnp.where(keep, di, dli), jnp.where(keep, dui, d1),
                   jnp.where(keep, 0.0, du1), jnp.where(keep, bi, b1))
            return (d_next, du_next, b_next), out

        du_up = jnp.concatenate([c_[1:n - 1], jnp.zeros_like(c_[:1])], axis=0)
        (d_last, _, b_last), (dd, du, dl, bb) = jax.lax.scan(
            eliminate, (b_[0], c_[0], d_[0]), (a_[1:], b_[1:], du_up, d_[1:]))
        x_last = b_last / d_last
        x_nm2 = (bb[-1] - du[-1] * x_last) / dd[-1]

        def back(carry, row):
            x1, x2 = carry
            di, dui, dli, bi = row
            xi = (bi - dui * x1 - dli * x2) / di
            return (xi, x1), xi

        if n == 2:
            x = jnp.stack([x_nm2, x_last])
        else:
            _, xs = jax.lax.scan(back, (x_nm2, x_last),
                                 (dd[:-1], du[:-1], dl[:-1], bb[:-1]), reverse=True)
            x = jnp.concatenate([xs, x_nm2[None], x_last[None]], axis=0)
        x = jnp.moveaxis(x, 0, -1)
        return jax.lax.convert_element_type(x, out_dtype)

    if operation_order == "pcr":
        # Opt-in O(log n) pure-XLA Parallel Cyclic Reduction (GPU & TPU).
        a, b, c, d = jnp.broadcast_arrays(a, b, c, d)
        n_sys = b.shape[-1]
        if n_sys == 0:
            return jax.lax.convert_element_type(d, out_dtype)
        if n_sys == 1:
            return jax.lax.convert_element_type(d / (b + _TINY), out_dtype)
        a = a.at[..., 0].set(jnp.zeros((), dtype=work_dtype))
        c = c.at[..., -1].set(jnp.zeros((), dtype=work_dtype))
        x = _pcr_solve_batched_impl(a, b, c, d)
        return jax.lax.convert_element_type(x, out_dtype)

    if operation_order == "jax_linalg":
        # Opt-in CPU LAPACK gtsv / CUDA cuSPARSE gtsv2 backend via
        # _ffi_tridiagonal_solve (on TPU JAX falls back to unpivoted Thomas;
        # use operation_order='pcr' on TPU).  Check n_sys AFTER broadcasting
        # and promote sub-32-bit floats to float32 for LAPACK/cuSPARSE.
        a, b, c, d = jnp.broadcast_arrays(a, b, c, d)
        n_sys = b.shape[-1]
        if n_sys == 0:
            return jax.lax.convert_element_type(d, out_dtype)
        ffi_dtype = (
            jnp.float32
            if work_dtype in (jnp.float16, jnp.bfloat16)
            else work_dtype
        )
        a = jnp.asarray(a, ffi_dtype).at[..., 0].set(jnp.zeros((), dtype=ffi_dtype))
        b = jnp.asarray(b, ffi_dtype)
        c = jnp.asarray(c, ffi_dtype).at[..., -1].set(jnp.zeros((), dtype=ffi_dtype))
        d = jnp.asarray(d, ffi_dtype)
        x = _ffi_tridiagonal_solve(a, b, c, d)
        return jax.lax.convert_element_type(x, out_dtype)

    if operation_order != "normalised":
        raise ValueError(f"unknown Thomas operation order {operation_order!r}")

    # Sweep over the system axis moved to the FRONT, so every level is one
    # contiguous (batch,) slice.  Updating ``[..., k]`` of a (batch, n) array
    # in a fori_loop touched a strided column per level and was 4-7x slower
    # on CPU (2026-09-25, 32 Milan cores, (35972, 40) f64: 63 -> 16 ms); the
    # per-element arithmetic is unchanged (bit-identical to the loop on the
    # CPU XLA build measured; a compiler that contracts to FMA differently
    # may move the last bit).  Operands are broadcast first so the output is
    # the full broadcast shape by construction.
    a, b, c, d = (jnp.moveaxis(v, -1, 0)
                  for v in jnp.broadcast_arrays(a, b, c, d))
    # n == 1: no sweep (lax.scan refuses zero-length scans without jit)
    x = (d[:1] / (b[:1] + _TINY) if n == 1 else
         _sweep_levels_first(b[0], c[0], d, (a[1:], b[1:], c[1:]), lambda abc: abc))
    x = jnp.moveaxis(x, 0, -1)
    return jax.lax.convert_element_type(x, out_dtype)


def _sweep_levels_first(b0, c0, rhs, xs, bands):
    """Normalised Thomas sweep over a LEADING level axis, with the bands of
    level k (k >= 1) computed inside the scan by ``bands(xs_k)``.  Same
    operations and clamps as ``_thomas_solve_impl``."""
    c_s0 = c0 / (b0 + _TINY)
    d_s0 = rhs[0] / (b0 + _TINY)

    def forward_body(carry, xk):
        c_prev, d_prev = carry
        ak, bk, ck = bands(xk[:-1])
        denom = bk - ak * c_prev
        denom = jnp.where(jnp.abs(denom) < _TINY, _TINY, denom)
        c_s = ck / denom
        d_s = (xk[-1] - ak * d_prev) / denom
        return (c_s, d_s), (c_s, d_s)

    _, (c_s, d_s) = jax.lax.scan(forward_body, (c_s0, d_s0), (*xs, rhs[1:]))
    c_s = jnp.concatenate([c_s0[None], c_s])
    d_s = jnp.concatenate([d_s0[None], d_s])

    def backward_body(x_next, xk):
        c_k, d_k = xk
        x_k = d_k - c_k * x_next
        return x_k, x_k

    _, x = jax.lax.scan(backward_body, d_s[-1], (c_s[:-1], d_s[:-1]),
                        reverse=True)
    return jnp.concatenate([x, d_s[-1:]])


def _sweep_levels_first_shared(b0, c0, rhs_stack, xs, bands):
    """Shared-factor levels-first Thomas sweep for ``rhs_stack`` of shape
    ``(n_rhs, nlev, *trail)`` sharing ONE matrix ``(b0, c0, bands)``.

    Computes ``c_s`` and ``denom`` ONCE per level and applies them across all
    right-hand sides (e.g. T and S sharing the same vertical diffusivity)."""
    b0_safe = b0 + _TINY
    c_s0 = c0 / b0_safe
    d_s0 = rhs_stack[:, 0] / b0_safe[None]

    def forward_body(carry, xk):
        c_prev, d_prev = carry
        ak, bk, ck = bands(xk[:-1])
        denom = bk - ak * c_prev
        denom = jnp.where(jnp.abs(denom) < _TINY, _TINY, denom)
        c_s = ck / denom
        d_s = (xk[-1] - ak[None] * d_prev) / denom[None]
        return (c_s, d_s), (c_s, d_s)

    # Scan along level axis (axis 1 of rhs_stack -> move to axis 0).
    rhs_rest = jnp.moveaxis(rhs_stack[:, 1:], 1, 0)  # (nlev-1, n_rhs, *trail)
    _, (c_s, d_s) = jax.lax.scan(forward_body, (c_s0, d_s0), (*xs, rhs_rest))
    c_s = jnp.concatenate([c_s0[None], c_s], axis=0)          # (nlev, *trail)
    d_s = jnp.concatenate([d_s0[None], d_s], axis=0)          # (nlev, n_rhs, *trail)

    def backward_body(x_next, xk):
        c_k, d_k = xk
        x_k = d_k - c_k[None] * x_next
        return x_k, x_k

    _, x = jax.lax.scan(backward_body, d_s[-1], (c_s[:-1], d_s[:-1]),
                        reverse=True)
    return jnp.moveaxis(jnp.concatenate([x, d_s[-1:]], axis=0), 0, 1)


def diffusion_thomas_solve_shared(dtf, inv, extra, rhs_tuple):
    """Levels-first shared-factor backward-Euler diffusion solve for multiple RHSs.

    Shares ONE coefficient build and ONE forward elimination across all RHSs in
    ``rhs_tuple`` (each shaped ``(nlev, *trail)`` with identical shape and dtype),
    avoiding both materialising ``(a, b, c)`` and duplicating the Thomas sweep.
    Differentiated via ``jax.lax.custom_linear_solve`` in every AD mode.
    """
    rhs_tuple = tuple(rhs_tuple)
    if not rhs_tuple:
        return ()
    if len(rhs_tuple) == 1:
        return (diffusion_thomas_solve(dtf, inv, extra, rhs_tuple[0]),)
    if any(r.shape != rhs_tuple[0].shape or r.dtype != rhs_tuple[0].dtype
           for r in rhs_tuple[1:]):
        return tuple(diffusion_thomas_solve(dtf, inv, extra, r) for r in rhs_tuple)
    if rhs_tuple[0].shape[0] < 2:
        raise ValueError(f"need at least 2 levels, got {rhs_tuple[0].shape[0]}")
    if jnp.ndim(extra) and jnp.shape(extra) != rhs_tuple[0].shape:
        raise ValueError(f"extra must be a scalar or shaped like rhs {rhs_tuple[0].shape}, "
                         f"got {jnp.shape(extra)}")
    extra = jnp.asarray(extra)
    n_rhs = len(rhs_tuple)
    nlev = rhs_tuple[0].shape[0]
    trail = jnp.broadcast_shapes(jnp.shape(dtf)[1:], jnp.shape(inv)[1:], rhs_tuple[0].shape[1:])
    # Preserve axis 0 (levels) when broadcasting lower-rank coefficients by
    # inserting all missing singleton batch dimensions immediately after axis 0.
    def _bcast_leading(arr, lead_n):
        arr = jnp.asarray(arr)
        if arr.shape[0] != lead_n:
            raise ValueError(
                f"expected leading level dimension {lead_n}, got shape {arr.shape}"
            )
        pad = len(trail) - (arr.ndim - 1)
        if pad > 0:
            arr = arr.reshape((lead_n,) + (1,) * pad + arr.shape[1:])
        return jnp.broadcast_to(arr, (lead_n,) + trail)

    dtf = _bcast_leading(dtf, nlev - 1)
    inv = _bcast_leading(inv, nlev)
    if extra.ndim:
        extra = _bcast_leading(extra, nlev)
    rhs_stack = jnp.stack([_bcast_leading(r, nlev) for r in rhs_tuple], axis=0)

    @_recompute
    def _matvec_shared(xs_stack):
        return jax.vmap(lambda x: _diffusion_matvec(dtf, inv, extra, x))(xs_stack)

    def _solve(_mv, rs):
        w = rs.dtype
        xs, _ = _diffusion_xs(dtf, inv, extra)

        def bands(xk):
            dtf_top, dtf_bot, inv_k = xk[:3]
            e = xk[3] if extra.ndim else extra
            alpha = dtf_top * inv_k
            beta = dtf_bot * inv_k
            return ((-alpha).astype(w), (1.0 + alpha + beta + e).astype(w),
                    (-beta).astype(w))

        beta0 = dtf[0] * inv[0]
        b0 = (1.0 + beta0 + (extra[0] if extra.ndim else extra)).astype(w)
        return _sweep_levels_first_shared(b0, (-beta0).astype(w), rs, xs, bands)

    def _tsolve(_vm, rs):
        w = rs.dtype
        xs, dtf_bot = _diffusion_xs(dtf, inv, extra)
        inv_next = jnp.concatenate([inv[2:], inv[-1:]])

        def bands_t(xk):
            dtf_top, dtf_b, inv_k, inv_prev, inv_nxt = xk[:5]
            e = xk[5] if extra.ndim else extra
            alpha = dtf_top * inv_k
            beta = dtf_b * inv_k
            return ((-(dtf_top * inv_prev)).astype(w),
                    (1.0 + alpha + beta + e).astype(w),
                    (-(dtf_b * inv_nxt)).astype(w))

        xs_t = (dtf, dtf_bot, inv[1:], inv[:-1], inv_next) + xs[3:]
        b0 = (1.0 + dtf[0] * inv[0] + (extra[0] if extra.ndim else extra)).astype(w)
        return _sweep_levels_first_shared(b0, (-(dtf[0] * inv[1])).astype(w), rs, xs_t, bands_t)

    xs_out = jax.lax.custom_linear_solve(_matvec_shared, rhs_stack, _solve, _tsolve)
    return tuple(xs_out[i] for i in range(n_rhs))


def _diffusion_xs(dtf, inv, extra):
    """Scan inputs for levels 1..n-1: flux above, flux below (zero below the
    bottom level), inverse thickness and, if per-level, the extra diagonal."""
    dtf_bot = jnp.concatenate([dtf[1:], jnp.zeros_like(dtf[:1])])
    xs = (dtf, dtf_bot, inv[1:])
    return xs + ((extra[1:],) if extra.ndim else ()), dtf_bot


def diffusion_thomas_solve(dtf, inv, extra, rhs):
    """Backward-Euler diffusion solve ``(1 - dt d/dz K d/dz + extra) x = rhs``
    with the LEVEL axis FIRST and the matrix built inside the sweep.

    ``dtf`` (n-1, ...) is ``dt * K / dz_half`` at the interior interfaces,
    ``inv`` (n, ...) is ``1 / dz``, ``extra`` is a scalar or an (n, ...) array
    added to the diagonal, ``rhs`` is (n, ...).  Zero flux through the top and
    bottom.  The bands are those of ``implicit_solver._build_implicit_tridiag``
    (``alpha_k = dtf[k-1]*inv[k]``, ``beta_k = dtf[k]*inv[k]``,
    ``a=-alpha, b=1+alpha+beta+extra, c=-beta``); results agree with
    ``thomas_solve`` on those bands to rounding.

    Building the bands per level inside the scan avoids materialising and
    transposing four (columns, n) band arrays.  Differentiated as
    :func:`thomas_solve` is (``jax.lax.custom_linear_solve``, every mode): the
    transposed solve ``Aᵀ λ = x̄`` runs the same sweep with the bands rebuilt
    the same way.
    """
    if rhs.shape[0] < 2:
        raise ValueError(f"need at least 2 levels, got {rhs.shape[0]}")
    if jnp.ndim(extra) and jnp.shape(extra) != rhs.shape:
        raise ValueError(f"extra must be a scalar or shaped like rhs {rhs.shape}, "
                         f"got {jnp.shape(extra)}")
    extra = jnp.asarray(extra)
    trail = jnp.broadcast_shapes(jnp.shape(dtf)[1:], jnp.shape(inv)[1:], rhs.shape[1:])
    return jax.lax.custom_linear_solve(
        partial(_diffusion_matvec, dtf, inv, extra),
        jnp.broadcast_to(rhs, rhs.shape[:1] + trail),
        lambda _matvec, r: _diffusion_solve_impl(dtf, inv, extra, r),
        lambda _vecmat, r: _diffusion_solve_transposed(dtf, inv, extra, r))


def _diffusion_solve_impl(dtf, inv, extra, rhs):
    # Bands are rounded in the coefficients' own dtype, then promoted to the
    # RHS (work) dtype -- as thomas_solve promotes prebuilt bands.
    extra = jnp.asarray(extra)
    w = rhs.dtype
    xs, _ = _diffusion_xs(dtf, inv, extra)

    def bands(xk):
        dtf_top, dtf_bot, inv_k = xk[:3]
        e = xk[3] if extra.ndim else extra
        alpha = dtf_top * inv_k
        beta = dtf_bot * inv_k
        return ((-alpha).astype(w), (1.0 + alpha + beta + e).astype(w),
                (-beta).astype(w))

    beta0 = dtf[0] * inv[0]
    b0 = (1.0 + beta0 + (extra[0] if extra.ndim else extra)).astype(w)
    return _sweep_levels_first(b0, (-beta0).astype(w), rhs, xs, bands)


def _diffusion_solve_transposed(dtf, inv, extra, rhs):
    """``Aᵀ λ = rhs`` for the matrix of ``_diffusion_solve_impl``, its bands
    rebuilt per level inside the same sweep."""
    w = rhs.dtype
    xs, dtf_bot = _diffusion_xs(dtf, inv, extra)
    inv_next = jnp.concatenate([inv[2:], inv[-1:]])   # multiplied by dtf_bot = 0 at the bottom

    # A^T at level k: sub = c[k-1] = -beta[k-1], diag = b[k], super = a[k+1] = -alpha[k+1].
    def bands_t(xk):
        dtf_top, dtf_b, inv_k, inv_prev, inv_nxt = xk[:5]
        e = xk[5] if extra.ndim else extra
        alpha = dtf_top * inv_k
        beta = dtf_b * inv_k
        return ((-(dtf_top * inv_prev)).astype(w),
                (1.0 + alpha + beta + e).astype(w),
                (-(dtf_b * inv_nxt)).astype(w))

    xs_t = (dtf, dtf_bot, inv[1:], inv[:-1], inv_next) + xs[3:]
    b0 = (1.0 + dtf[0] * inv[0] + (extra[0] if extra.ndim else extra)).astype(w)
    return _sweep_levels_first(b0, (-(dtf[0] * inv[1])).astype(w), rhs, xs_t, bands_t)


@_recompute
def _diffusion_matvec(dtf, inv, extra, x):
    """``A x`` for the matrix of :func:`diffusion_thomas_solve` (levels first),
    with the bands ``_diffusion_solve_impl`` builds.  Coefficients broadcast
    against ``x`` as they do per level inside the sweep."""
    w = x.dtype

    def per_level(v):              # (n, *t) -> (n, 1.., *t): right-align t on x[k]
        return v.reshape(v.shape[:1] + (1,) * (x.ndim - v.ndim) + v.shape[1:])

    def pad_levels(v, top, bottom):
        return jnp.pad(v, [(top, bottom)] + [(0, 0)] * (v.ndim - 1))

    dtf, inv = per_level(jnp.asarray(dtf)), per_level(jnp.asarray(inv))
    alpha = dtf * inv[1:]          # level k >= 1:     dtf[k-1] * inv[k]
    beta = dtf * inv[:-1]          # level k <= n - 2: dtf[k] * inv[k]
    extra = per_level(extra) if extra.ndim else extra
    diag = 1.0 + pad_levels(alpha, 1, 0) + pad_levels(beta, 0, 1) + extra
    return (diag.astype(w) * x
            + pad_levels((-alpha).astype(w) * x[:-1], 1, 0)
            + pad_levels((-beta).astype(w) * x[1:], 0, 1))


def pcr_solve_batched(
    a: jax.Array,
    b: jax.Array,
    c: jax.Array,
    d: jax.Array,
) -> jax.Array:
    """Parallel cyclic reduction for batched tridiagonal systems.

    Pure-JAX. Unlike :func:`thomas_solve_batched` which calls cuSPARSE
    via a custom_call (fusion barrier), PCR is a sequence of elementwise
    ops that XLA can fuse into surrounding compute. For the small
    nlev (~30) used in the SI acoustic substep this is comparable in
    raw speed to cuSPARSE but enables single-kernel substep bodies.

    Algorithm: at level k (stride = 2^k), each row eliminates its
    sub/super-diagonal contributions from the row stride positions
    away. After log2(n_pad) levels, every row is decoupled and
    ``x = d / b`` solves the system trivially.

    Shape ``(..., n)`` for a/b/c/d (n is the tridiag system size, last
    axis); leading axes are batched over. n need not be a power of 2 —
    the system is padded to the next power of 2 with identity rows
    (``b=1, a=c=d=0``) which decouple from the original system.

    Stability assumption
    --------------------
    PCR is pivot-free; roundoff growth depends on diagonal dominance.
    The SI acoustic system has ``b ~ 1 + alpha`` (alpha > 0), so b is
    bounded away from zero — PCR is stable in this regime. Empirically
    (iter-73 sweep at dt=2s, dx=2km, plane CRM):
    - n_substeps=2 (acoustic CFL ≈ 0.17): **NaN** within 30 steps
    - n_substeps=3 (CFL ≈ 0.113): stable
    The practical stability bound under default off-centering
    (``beta=0``) is between CFL=0.113 and 0.17 — narrower than the
    canonical 0.7 acoustic CFL because of off-centering + buoyancy +
    advection coupling. For weakly-diagonal-dominant systems or to
    A/B-validate, fall back via ``LEGOESM_TRIDIAG=legacy`` or
    ``=cusparse``.

    AD memory cost
    --------------
    Differentiated as :func:`thomas_solve` is (``jax.lax.custom_linear_solve``,
    every mode, the transposed solve ``Aᵀ λ = x̄`` by the same PCR), so
    reverse-mode AD saves only ``(a, b, c, x)`` (4 arrays per substep instead
    of ~60 per-level intermediates), and ``jax.jvp``/``jacfwd`` and
    forward-over-reverse HVP (``jax.jvp(jax.grad(f))``) work.

    Division-in-graph caveat
    ------------------------
    ``jnp.where`` does NOT short-circuit. ``alpha = jnp.where(has_above,
    -a / b_up, 0.0)`` evaluates the division at all rows including those
    masked out. ``b_up`` is set to 1.0 at masked rows via constant-pad,
    so the division is safe. If a future caller introduces a real row
    with b==0, the graph will propagate NaN even where masked.

    Compile-time
    ------------
    The Python for-loop unrolls log2(n_pad) levels at trace time. Each
    level adds ~12 elementwise ops to the traced graph. For n=29
    (5 levels) × 6 substeps × 3 RK3 stages × outer jit = ~5s compile
    in practice. Acceptable for JIT-once workloads.
    """
    if a.shape != b.shape or a.shape != c.shape or a.shape != d.shape:
        raise ValueError(
            f"pcr_solve_batched expects matching shapes; got a={a.shape}, "
            f"b={b.shape}, c={c.shape}, d={d.shape}"
        )
    if a.ndim < 1:
        raise ValueError(
            f"pcr_solve_batched requires at least 1 axis (the tridiag "
            f"system axis as the last dim); got shape {a.shape}"
        )
    if a.shape[-1] < 2:
        raise ValueError(
            f"pcr_solve_batched requires n>=2 on trailing axis; got {a.shape[-1]}"
        )
    # Only the right-hand side is promoted up front (the sweep promotes it at
    # its first level anyway, exactly); the bands keep their dtypes so the
    # sweep's arithmetic is the same as before with mixed-dtype bands.
    rhs = jnp.asarray(d, jnp.result_type(a, b, c, d))

    def transpose_solve(_vecmat, r):
        a_t, c_t = _transposed_bands(a, c, a.shape)
        return _pcr_solve_batched_impl(a_t, b, c_t, r)

    return jax.lax.custom_linear_solve(
        partial(_tridiag_matvec, a, b, c), rhs,
        lambda _matvec, r: _pcr_solve_batched_impl(a, b, c, r), transpose_solve)


def _pcr_solve_batched_impl(
    a: jax.Array,
    b: jax.Array,
    c: jax.Array,
    d: jax.Array,
) -> jax.Array:
    import math
    n = a.shape[-1]
    pad_axes = ((0, 0),) * (a.ndim - 1)
    n_pad = 1 << max(1, (n - 1).bit_length())
    pad_n = n_pad - n

    if pad_n > 0:
        a = jnp.pad(a, (*pad_axes, (0, pad_n)))
        b = jnp.pad(b, (*pad_axes, (0, pad_n)), constant_values=1.0)
        c = jnp.pad(c, (*pad_axes, (0, pad_n)))
        d = jnp.pad(d, (*pad_axes, (0, pad_n)))

    idx = jnp.arange(n_pad)
    n_levels = int(math.log2(n_pad))

    for k in range(n_levels):
        stride = 1 << k
        has_above = idx >= stride
        has_below = idx < n_pad - stride

        a_up = jnp.pad(a[..., :-stride], (*pad_axes, (stride, 0)))
        b_up = jnp.pad(
            b[..., :-stride], (*pad_axes, (stride, 0)), constant_values=1.0,
        )
        c_up = jnp.pad(c[..., :-stride], (*pad_axes, (stride, 0)))
        d_up = jnp.pad(d[..., :-stride], (*pad_axes, (stride, 0)))

        a_dn = jnp.pad(a[..., stride:], (*pad_axes, (0, stride)))
        b_dn = jnp.pad(
            b[..., stride:], (*pad_axes, (0, stride)), constant_values=1.0,
        )
        c_dn = jnp.pad(c[..., stride:], (*pad_axes, (0, stride)))
        d_dn = jnp.pad(d[..., stride:], (*pad_axes, (0, stride)))

        alpha = jnp.where(has_above, -a / b_up, 0.0)
        beta = jnp.where(has_below, -c / b_dn, 0.0)

        a = alpha * a_up
        c = beta * c_dn
        b_new = b + alpha * c_up + beta * a_dn
        d = d + alpha * d_up + beta * d_dn
        b = b_new

    x = d / b
    if pad_n > 0:
        x = x[..., :n]
    return x


def thomas_solve_shared(
    a: jax.Array,
    b: jax.Array,
    c: jax.Array,
    ds: "tuple[jax.Array, ...]",
) -> "tuple[jax.Array, ...]":
    """Thomas solve with ONE factorization and SEVERAL right-hand sides.

    All ``ds`` share the same tridiagonal matrix ``(a, b, c)`` — the
    forward-elimination factors (``denom``, ``c_star``) are computed
    ONCE and reused for every RHS, instead of once per
    :func:`thomas_solve` call.  The arithmetic per RHS is kept
    operation-for-operation identical to :func:`thomas_solve` (same
    ``_TINY`` clamps, same loop order, same dtype promotion when all
    RHS share a dtype), so each returned solution is BIT-IDENTICAL to
    the corresponding single-RHS call.  Use case: the ocean implicit
    vertical mixing solves T and S against the same diffusivity matrix
    (vmix is memory-bandwidth-bound — building/sweeping the
    coefficients once is the saving; jobs 8458934/8459136).

    Differentiability: as :func:`thomas_solve` (``jax.lax.custom_linear_solve``,
    every mode), every derivative solve shares one factorization across the
    right-hand sides: ``Aᵀ λ_k = x̄_k`` in reverse, ``A ẋ_k = ḋ_k − Ȧ x_k``
    in forward mode, never forming ``1/denom**2`` (so clamped near-singular
    pivots stay finite in float32).

    Falls back to per-RHS :func:`thomas_solve` when the RHS dtypes
    differ (a shared work dtype would change the promotion of the
    narrower field and break bit-faithfulness).

    Parameters
    ----------
    a, b, c : jax.Array, shape (..., n)
        Shared tridiagonal coefficients (conventions of
        :func:`thomas_solve`).
    ds : tuple of jax.Array, each shape (..., n)
        Right-hand sides.

    Returns
    -------
    tuple of jax.Array — solutions, in input order, each in its RHS
    dtype.
    """
    ds = tuple(ds)
    if not ds:
        return ()
    if len(ds) == 1 or len({d.dtype for d in ds}) != 1:
        return tuple(thomas_solve(a, b, c, d) for d in ds)
    shape = jnp.broadcast_shapes(*(jnp.shape(v) for v in (a, b, c, *ds)))
    work = jnp.result_type(a, b, c, ds[0])
    # One leaf keeps a fixed RHS's symbolic zero out of custom_linear_solve's
    # JVP. Stack first so the bands still broadcast over (..., n).
    rhs = jnp.stack([jnp.broadcast_to(jnp.asarray(d, work), shape) for d in ds])

    def solve(_matvec, rs):
        return jnp.stack(_thomas_solve_shared_impl(a, b, c, tuple(rs)))

    def transpose_solve(_vecmat, rs):
        a_t, c_t = _transposed_bands(a, c, shape)
        return jnp.stack(_thomas_solve_shared_impl(
            a_t, jnp.broadcast_to(b, shape), c_t, tuple(rs)))

    xs = jax.lax.custom_linear_solve(
        partial(_tridiag_matvec, a, b, c), rhs, solve, transpose_solve)
    return tuple(jax.lax.convert_element_type(x, ds[0].dtype) for x in xs)


def _thomas_solve_shared_impl(
    a: jax.Array,
    b: jax.Array,
    c: jax.Array,
    ds: "tuple[jax.Array, ...]",
) -> "tuple[jax.Array, ...]":
    n = b.shape[-1]
    out_dtype = ds[0].dtype
    work_dtype = jnp.result_type(a, b, c, ds[0])
    a = jnp.asarray(a, work_dtype)
    b = jnp.asarray(b, work_dtype)
    c = jnp.asarray(c, work_dtype)
    ds = tuple(jnp.asarray(d, work_dtype) for d in ds)

    # Same scan form as _thomas_solve_impl (see the note there on why not
    # fori_loop + .at[k].set).
    c0_star = c[..., 0] / (b[..., 0] + _TINY)
    d0_stars = tuple(d[..., 0] / (b[..., 0] + _TINY) for d in ds)
    if n == 1:
        return tuple(
            jax.lax.convert_element_type(d0[..., None], out_dtype)
            for d0 in d0_stars
        )
    am, bm, cm = (jnp.moveaxis(v, -1, 0) for v in (a, b, c))
    dms = tuple(jnp.moveaxis(d, -1, 0) for d in ds)

    def forward_body(carry, k_inputs):
        c_prev, d_prevs = carry
        ak, bk, ck, dks = k_inputs
        denom = bk - ak * c_prev
        denom = jnp.where(jnp.abs(denom) < _TINY, _TINY, denom)
        c_star_k = ck / denom
        d_star_ks = tuple(
            (dk - ak * d_prev) / denom for dk, d_prev in zip(dks, d_prevs)
        )
        return (c_star_k, d_star_ks), (c_star_k, d_star_ks)

    _, (c_rest, d_rests) = jax.lax.scan(
        forward_body, (c0_star, d0_stars),
        (am[1:], bm[1:], cm[1:], tuple(dm[1:] for dm in dms)),
    )
    c_star = jnp.concatenate([c0_star[None], c_rest], axis=0)
    d_stars = tuple(
        jnp.concatenate([d0[None], dr], axis=0)
        for d0, dr in zip(d0_stars, d_rests)
    )

    def backward_body(x_nexts, k_inputs):
        c_star_k, d_star_ks = k_inputs
        x_ks = tuple(
            d_star_k - c_star_k * x_next
            for d_star_k, x_next in zip(d_star_ks, x_nexts)
        )
        return x_ks, x_ks

    x_lasts = tuple(ds_[-1] for ds_ in d_stars)
    _, x_rests = jax.lax.scan(
        backward_body, x_lasts,
        (c_star[:-1], tuple(ds_[:-1] for ds_ in d_stars)), reverse=True,
    )
    xs = tuple(
        jnp.moveaxis(jnp.concatenate([xr, xl[None]], axis=0), 0, -1)
        for xr, xl in zip(x_rests, x_lasts)
    )
    return tuple(
        jax.lax.convert_element_type(x, out_dtype) for x in xs
    )


def thomas_solve_batched(
    a: jax.Array,
    b: jax.Array,
    c: jax.Array,
    d: jax.Array,
) -> jax.Array:
    """Batched Thomas solve over columns.

    On GPU (CUDA): wraps cuSPARSE's batched tridiagonal solver via
    ``jax.lax.linalg.tridiagonal_solve``. On other backends (CPU/Metal/TPU)
    where the GPU primitive may be missing/slow: falls back to the legacy
    fori_loop Thomas.

    Verified correctness (iter-39/40 PR #320):
    - fp64 max residual 9.99e-16 (machine precision)
    - fp32 max residual ~5e-7 (machine precision)
    - AD via `jax.grad` works; gradients finite with mean ~1.0 for
      sum-of-output test
    - 6 acoustic-substep tests PASS

    Vertical axis convention: ``a, b, c, d`` MUST have the tridiagonal
    system as the LAST axis. Leading axes are batched over.

    Parameters
    ----------
    a : jax.Array, shape (..., n_sys)
        Sub-diagonal coefficients. ``a[..., 0]`` is unused (set to 0).
    b : jax.Array, shape (..., n_sys)
        Main diagonal coefficients (must be nonzero).
    c : jax.Array, shape (..., n_sys)
        Super-diagonal coefficients. ``c[..., -1]`` is unused (set to 0).
    d : jax.Array, shape (..., n_sys)
        Right-hand side.

    Returns
    -------
    x : jax.Array, shape (..., n_sys)
    """
    # Stronger argument validation per codex iter-57 review:
    if a.shape != b.shape or a.shape != c.shape or a.shape != d.shape:
        raise ValueError(
            f"thomas_solve_batched expects a/b/c/d to share shape; "
            f"got a={a.shape}, b={b.shape}, c={c.shape}, d={d.shape}"
        )
    if a.dtype != b.dtype or a.dtype != c.dtype or a.dtype != d.dtype:
        raise ValueError(
            f"thomas_solve_batched expects a/b/c/d to share dtype; "
            f"got a={a.dtype}, b={b.dtype}, c={c.dtype}, d={d.dtype}"
        )
    if a.ndim < 1:
        raise ValueError(
            f"thomas_solve_batched requires at least 1 axis (the tridiag "
            f"system axis as the last dim); got shape {a.shape}"
        )
    if a.shape[-1] < 2:
        raise ValueError(
            f"thomas_solve_batched requires n_sys >= 2 on the trailing "
            f"axis; got n_sys={a.shape[-1]}"
        )

    # Backend selection priority (post iter-72):
    #   1. env LEGOESM_TRIDIAG=pcr      -> pure-JAX PCR (default on GPU)
    #   2. env LEGOESM_TRIDIAG=cusparse -> jax.lax.linalg.tridiagonal_solve (custom_call)
    #   3. env LEGOESM_TRIDIAG=lapack   -> jax.lax.linalg.tridiagonal_solve on ANY
    #                                       backend (CPU LAPACK ``gtsv`` / GPU
    #                                       cuSPARSE); the CPU win over the
    #                                       fori_loop legacy (~2000x). Opt-in
    #                                       (scaling review 2026-06-13 lever #8).
    #   4. env LEGOESM_TRIDIAG=legacy   -> fori_loop Thomas (debug)
    #   5. CUDA backend                  -> PCR (new default; +51% throughput
    #                                       over cuSPARSE at peak via XLA fusion)
    #   6. Else                          -> legacy fori_loop
    #
    # The FFI primitive is AD-safe: jax registers a JVP + transpose +
    # batching rule for ``tridiagonal_solve_p`` (reverse-mode differentiable,
    # vmap-able).  Kept OPT-IN (not the CPU default) because the CPU LAPACK
    # ``gtsv_ffi`` lowering requires a recent jaxlib (>= 0.4.35); the
    # fori_loop legacy stays the universal, version-independent default so a
    # contributor on an older jax is never broken by a missing lowering.
    #
    # NOTE: the env var is read at JIT trace time and baked into the
    # compiled graph; changing the env var after JIT compile has no
    # effect on a cached compilation. Set it BEFORE importing legoesm
    # in your driver script.
    import os
    forced = os.environ.get("LEGOESM_TRIDIAG", "").lower()
    if forced == "pcr":
        return pcr_solve_batched(a, b, c, d)
    if forced == "lapack":
        return _ffi_tridiagonal_solve(a, b, c, d)
    if forced == "cusparse":
        try:
            from jax.lax.linalg import tridiagonal_solve  # noqa: F401
            on_gpu = jax.default_backend() in ("gpu", "cuda")
        except (ImportError, AttributeError):
            on_gpu = False
        if on_gpu:
            return _ffi_tridiagonal_solve(a, b, c, d)
        return _thomas_solve_batched_legacy(a, b, c, d)
    if forced == "legacy":
        return _thomas_solve_batched_legacy(a, b, c, d)

    # No env override: prefer PCR on GPU and TPU (O(log2 n) fusible elementwise
    # ops), legacy on CPU/Metal (on CPU the simpler Thomas is competitive).
    try:
        on_accel = jax.default_backend() in ("gpu", "cuda", "tpu")
    except AttributeError:
        on_accel = False
    if on_accel:
        return pcr_solve_batched(a, b, c, d)
    return _thomas_solve_batched_legacy(a, b, c, d)


def _ffi_tridiagonal_solve(
    a: jax.Array,
    b: jax.Array,
    c: jax.Array,
    d: jax.Array,
) -> jax.Array:
    """Batched tridiagonal solve via ``jax.lax.linalg.tridiagonal_solve``.

    Backend-agnostic FFI primitive: lowers to LAPACK ``gtsv`` on CPU and to
    cuSPARSE ``gtsv2`` on CUDA — both single, natively-batched invocations.
    Same numerical behavior as :func:`pcr_solve_batched` and
    :func:`_thomas_solve_batched_legacy` to machine epsilon (LAPACK ``gtsv``
    uses partial pivoting, so it is at least as stable as the plain Thomas
    sweep for well-conditioned vertical operators).

    AD-safe: ``tridiagonal_solve_p`` carries a JVP + transpose rule, so this
    is reverse-mode differentiable (``jax.grad``) and vmap-able.

    Diagonal convention (matches :func:`thomas_solve_batched`): ``a`` is the
    sub-diagonal (``a[...,0]`` unused), ``b`` the main diagonal, ``c`` the
    super-diagonal (``c[...,-1]`` unused), ``d`` the RHS — passed as
    ``tridiagonal_solve(dl=a, d=b, du=c, b=d)``.
    """
    from jax.lax.linalg import tridiagonal_solve
    import math

    orig_shape = a.shape
    spatial_shape = orig_shape[:-1]
    n_sys = orig_shape[-1]
    # ``math.prod(())`` is 1 (the scalar-leading 1D case reshapes to
    # (1, n_sys)); a zero-size leading batch must stay 0, NOT be clamped to
    # 1 — ``max(1, ...)`` tried to reshape a size-0 array into (1, n_sys)
    # and crashed, unlike the legacy path (codex 2026-06-13 MED).
    n_cols = math.prod(spatial_shape)

    a_flat = a.reshape(n_cols, n_sys)
    b_flat = b.reshape(n_cols, n_sys)
    c_flat = c.reshape(n_cols, n_sys)
    d_flat = d.reshape(n_cols, n_sys)

    x_flat = tridiagonal_solve(
        a_flat, b_flat, c_flat, d_flat[..., None],
    )[..., 0]
    return x_flat.reshape(orig_shape)


def _thomas_solve_batched_legacy(
    a: jax.Array,
    b: jax.Array,
    c: jax.Array,
    d: jax.Array,
) -> jax.Array:
    """Legacy fori_loop-based batched Thomas. Kept for CPU fallback /
    regression testing. ~2000× slower than the cuSPARSE-backed default."""
    orig_shape = a.shape
    spatial_shape = orig_shape[:-1]
    n_sys = orig_shape[-1]
    n_cols = 1
    for s in spatial_shape:
        n_cols *= s

    a_flat = a.reshape(n_cols, n_sys)
    b_flat = b.reshape(n_cols, n_sys)
    c_flat = c.reshape(n_cols, n_sys)
    d_flat = d.reshape(n_cols, n_sys)
    x_flat = jax.vmap(thomas_solve)(a_flat, b_flat, c_flat, d_flat)
    return x_flat.reshape(orig_shape)


def cyclic_thomas_batched(
    a: jax.Array,
    b: jax.Array,
    c: jax.Array,
    d: jax.Array,
) -> jax.Array:
    """Batched PERIODIC (cyclic) tridiagonal solve via Sherman–Morrison.

    Solves ``C x = d`` where ``C`` is tridiagonal with periodic wrap
    terms: row ``0`` couples ``x[n-1]`` with coefficient ``a[..., 0]``
    (the wrapped sub-diagonal) and row ``n-1`` couples ``x[0]`` with
    coefficient ``c[..., -1]`` (the wrapped super-diagonal) — the
    natural convention for a zonally periodic stencil where ``a[i]``
    multiplies ``x[i-1 mod n]`` and ``c[i]`` multiplies ``x[i+1 mod n]``.

    Standard Sherman–Morrison rank-1 reduction (Numerical Recipes §2.7):
    two :func:`thomas_solve_batched` solves of the same modified
    tridiagonal system plus a rank-1 correction.  Pure ``jnp`` ops —
    JIT/scan/vmap/AD-safe; cost = 2 Thomas solves per call.

    Parameters mirror :func:`thomas_solve_batched` (system on the LAST
    axis, leading axes batched), except ``a[..., 0]`` and ``c[..., -1]``
    are USED (the periodic wrap coefficients).  Requires ``n_sys >= 3``.
    Diagonal dominance of the underlying operator keeps the modified
    system (``b[...,0] - gamma``, ``b[...,-1] - a0*c_last/gamma`` with
    ``gamma = -b[...,0]``) safely factorizable for the Helmholtz-class
    matrices this serves (diag > 0, off-diag <= 0).
    """
    if a.shape != b.shape or a.shape != c.shape or a.shape != d.shape:
        raise ValueError(
            f"cyclic_thomas_batched expects a/b/c/d to share shape; got "
            f"a={a.shape}, b={b.shape}, c={c.shape}, d={d.shape}"
        )
    if a.shape[-1] < 3:
        raise ValueError(
            f"cyclic_thomas_batched requires n_sys >= 3 on the trailing "
            f"axis; got n_sys={a.shape[-1]}"
        )
    alpha = c[..., -1]            # row n-1 -> col 0 (wrapped super-diag)
    beta = a[..., 0]              # row 0 -> col n-1 (wrapped sub-diag)
    gamma = -b[..., 0]            # NR convention (avoids zero pivot)

    b_mod = b.at[..., 0].add(-gamma)
    b_mod = b_mod.at[..., -1].add(-alpha * beta / gamma)
    # Zero the (unused-by-Thomas but validated) wrap entries.
    a_mod = a.at[..., 0].set(0.0)
    c_mod = c.at[..., -1].set(0.0)

    y = thomas_solve_batched(a_mod, b_mod, c_mod, d)
    u = jnp.zeros_like(d)
    u = u.at[..., 0].set(gamma)
    u = u.at[..., -1].set(alpha)
    z = thomas_solve_batched(a_mod, b_mod, c_mod, u)

    vy = y[..., 0] + beta * y[..., -1] / gamma
    vz = z[..., 0] + beta * z[..., -1] / gamma
    factor = vy / (1.0 + vz)
    return y - z * factor[..., None]
