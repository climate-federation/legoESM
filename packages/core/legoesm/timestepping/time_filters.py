"""Leapfrog time filters shared by every leapfrog dycore.

One home for the computational-mode filters of the three-time-level schemes
(docs/dycore_shared_numerics_audit.md, "time filters"). Three reference forms,
kept as separate functions because they differ by reference, not by accident:

* :func:`asselin_filter` -- plain Robert-Asselin, ``x_n + g (x_{n-1} - 2 x_n +
  x_{n+1})`` (Asselin 1972; NEMO ``dynatf`` / ``tra_atf`` ``rn_atfp``). Only
  level n is corrected.
* :func:`robert_asselin_filter` -- RAW (Williams 2009), SIMULTANEOUS form: both
  corrections use the same unfiltered second difference, coefficient ``g/2``
  (spectral PE).
* :func:`raw_filter_sequential` -- RAW in SPEEDY's SEQUENTIAL form
  (speedy.f90 ``step_field_2d``): the n+1 correction re-reads the already
  filtered level n, coefficient ``rob`` (not ``rob/2``).

Each body is its consumers' pre-consolidation expression, term for term, so the
migrated dycores are bit-identical. All are pytree-generic.
"""

from __future__ import annotations

import jax


def asselin_filter(x_nm1, x_n, x_np1, gamma):
    """Plain Robert-Asselin filter of level n (Asselin 1972)::

        x_n' = x_n + gamma (x_{n-1} - 2 x_n + x_{n+1})

    NEMO's ``rn_atfp`` convention (``dynatf_qco.F90``, ``traatf_qco.F90``).
    Equal in exact arithmetic to :func:`robert_asselin_filter` at
    ``alpha = 1`` with its ``gamma`` doubled. Pytree-generic."""
    return jax.tree.map(
        lambda xm, xn, xp: xn + gamma * (xm - 2.0 * xn + xp),
        x_nm1, x_n, x_np1)


def robert_asselin_filter(state_nm1, state_n, state_np1, gamma, alpha=0.53):
    """Robert-Asselin-Williams (RAW) time filter for leapfrog.

    The standard Robert-Asselin filter damps the computational mode
    (2·dt oscillation) that leapfrog permits, but introduces a
    first-order phase error.  The Williams (2009) modification splits
    the correction between the current and next time levels with
    OPPOSITE signs, restoring second-order accuracy while preserving
    the damping AND (at α = 0.5) conserving the three-time-level mean:

        d_n = (γ/2) · (X^{n-1} − 2·X^n + X^{n+1})
        X^n_filtered    = X^n    + α     · d_n
        X^{n+1}_filtered = X^{n+1} − (1 − α) · d_n

    With α = 0.5 the corrections cancel in the n + (n+1) sum (the
    "neutral" property), but Williams shows this choice is
    unconditionally unstable for the leapfrog amplitude factor;
    α ≈ 0.53 is the practical conditionally-stable choice and is
    used as the default here.  With α = 1 only X^n is modified and
    the original Robert-Asselin filter (3rd-order phase error) is
    recovered.

    NOTE — iter-54 fix: a prior implementation had both filter
    increments with the SAME sign and with α/(1−α) swapped:
        X^n_filtered    = X^n + (1 − α)·d_n
        X^{n+1}_filtered = X^{n+1} + α·d_n
    This does NOT preserve the three-time-level sum (sum changes by
    +d_n every step) and produces a slow climate-relevant drift
    toward the centered value at γ = 0.05.

    Parameters
    ----------
    state_nm1 : pytree
        State at time n-1 (already filtered from previous step).
    state_n : pytree
        State at time n (unfiltered).
    state_np1 : pytree
        State at time n+1 (just computed, unfiltered).
    gamma : float
        Filter coefficient (typically 0.05-0.2 — Williams 2009 uses
        γ ≈ 0.1 for most tests).
    alpha : float
        Williams parameter.  0.53 (default) is conditionally stable
        and gives near-optimal RAW behaviour for typical climate
        runs.  0.5 conserves the three-time-level mean exactly but is
        unconditionally unstable per Williams 2009 §3b.  1.0 recovers
        the original Robert-Asselin filter (no modification on n+1).

    Returns
    -------
    state_n_filtered, state_np1_filtered : tuple of pytrees
        Filtered states at time n and n+1.

    References
    ----------
    - Robert, A. J. (1966). The integration of a low order spectral form of
      the primitive meteorological equations. J. Met. Soc. Japan, 44, 237-245.
    - Asselin, R. (1972). Frequency filter for time integrations.
      Mon. Wea. Rev., 100, 487-490.
    - Williams, P. D. (2009). A proposed modification to the
      Robert-Asselin time filter.  Mon. Wea. Rev., 137, 2538-2546
      (eqs. 8-9 of the published paper give the canonical RAW form).
    """
    coeff = gamma / 2.0
    d_n = jax.tree.map(
        lambda xm, xn, xp: coeff * (xm - 2.0 * xn + xp),
        state_nm1, state_n, state_np1,
    )
    state_n_filtered = jax.tree.map(
        lambda xn, dn: xn + alpha * dn,
        state_n, d_n,
    )
    state_np1_filtered = jax.tree.map(
        lambda xp, dn: xp - (1.0 - alpha) * dn,
        state_np1, d_n,
    )
    return state_n_filtered, state_np1_filtered


def raw_filter_sequential(f_nm1, f_n, f_np1, rob: float, wil: float):
    """SPEEDY's Robert-Asselin-Williams filter, in its sequential form
    (speedy.f90 ``step_field_2d``: the level-n field is filtered IN PLACE
    before the n+1 correction reads it)::

        F(n)'   = F(n)   + wil rob (F(n-1) - 2 F(n) + F(n+1))
        F(n+1)' = F(n+1) - (1 - wil) rob (F(n)' - 2 F(n) + F(n+1))

    The second difference reuses the filtered ``F(n)'``; the simultaneous RAW
    (:func:`robert_asselin_filter`, Williams 2009) uses the unfiltered
    ``F(n-1) - 2 F(n) + F(n+1)`` in both corrections, so the two differ in
    ``F(n+1)'`` by ``-(1 - wil) rob (F(n)' - F(n-1))``. Kept as SPEEDY runs
    it (vote 2026-12-01, docs/speedy_dycore.md). Its second bracket is a first,
    not a second, difference: at ``wil = 0.53`` slow motions run at 0.988
    (``rob = 0.05``) or 0.956 (``rob = 0.2``) of their speed, and a shorter
    step does not cure it; at ``wil = 1`` the bracket drops out.
    Pytree-generic: returns
    ``(F(n)', F(n+1)')`` with the input structure."""
    fn_f = jax.tree.map(
        lambda fm, fn, fp: fn + wil * rob * (fm - 2.0 * fn + fp),
        f_nm1, f_n, f_np1)
    fp_f = jax.tree.map(
        lambda fnf, fn, fp: fp - (1.0 - wil) * rob * (fnf - 2.0 * fn + fp),
        fn_f, f_n, f_np1)
    return fn_f, fp_f
