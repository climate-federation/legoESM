"""Column-conserving tracer positivity clamp.

Motivation is a MEASUREMENT, not a theory: on the MPAS AMIP century the
floors stage clamped every water tracer with a plain ``maximum(q, 0.0)``
while the tracer transport carries no limiter.  Horizontal advection alone
left enough undershoot that the clamp invented +0.0822 kg/m2/day
(+30 kg/m2/yr) of water — 96% of it from ``q_i``/``q_c`` — which compounded
into column water 23->42 kg/m2, OLR 199->109 W/m2 and +10 K/yr of warming.

The invariant under test: clipping must not create mass.
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm.core import conservation
from legoesm.core.conservation import conservative_positive_clip


def _col(n=8, seed=0, base=1.0, under=0.3):
    """A REALISTIC tracer column: positive nearly everywhere with small
    transport undershoots, which is what water tracers actually look like.

    Purely random (mean-zero) data would make whole columns net-negative,
    where the fixer deliberately zeroes rather than conserves — see
    ``TestNetNegativeColumn``.  Testing conservation on that regime would be
    testing a case the fixer does not claim to handle.
    """
    rng = np.random.default_rng(seed)
    q = rng.uniform(0.0, base, size=(5, n))
    idx = rng.integers(0, n, size=5)
    q[np.arange(5), idx] = -under * rng.uniform(0.2, 1.0, size=5)
    return jnp.asarray(q), jnp.asarray(rng.uniform(0.5, 1.5, size=n))


class TestConservation:
    def test_weighted_integral_is_unchanged(self):
        q, w = _col()
        out, _ = conservative_positive_clip(q, w, axis=-1)
        np.testing.assert_allclose(
            np.asarray(jnp.sum(out * w, axis=-1)),
            np.asarray(jnp.sum(q * w, axis=-1)), rtol=1e-12, atol=1e-14)

    def test_naive_clip_would_have_created_mass(self):
        """Non-vacuity: the defect this exists to prevent must be real for
        this input, or the test above proves nothing."""
        q, w = _col()
        naive = jnp.sum(jnp.maximum(q, 0.0) * w, axis=-1)
        exact = jnp.sum(q * w, axis=-1)
        assert float(jnp.max(naive - exact)) > 1e-3, (
            "test input has no undershoot — it cannot detect the defect")

    def test_conserves_across_undershoot_magnitudes(self):
        for under in (1e-6, 1e-3, 0.1, 0.5):
            q, w = _col(seed=7, under=under)
            out, _ = conservative_positive_clip(q, w, axis=-1)
            np.testing.assert_allclose(
                np.asarray(jnp.sum(out * w, axis=-1)),
                np.asarray(jnp.sum(q * w, axis=-1)), rtol=1e-12, atol=1e-14)

    def test_created_diagnostic_matches_the_naive_excess(self):
        q, w = _col()
        _, created = conservative_positive_clip(q, w, axis=-1)
        excess = jnp.sum((jnp.maximum(q, 0.0) - q) * w)
        np.testing.assert_allclose(float(created), float(excess), rtol=1e-12)

    def test_monotone_input_is_a_no_op(self):
        """A field with no negatives must come through untouched (a monotone
        transport scheme must not be perturbed by the fixer)."""
        q = jnp.asarray(np.random.default_rng(1).uniform(0.1, 2.0, (4, 6)))
        w = jnp.ones(6)
        out, created = conservative_positive_clip(q, w, axis=-1)
        np.testing.assert_allclose(np.asarray(out), np.asarray(q), rtol=1e-12)
        assert float(created) == 0.0


class TestOutputSanity:
    def test_output_is_non_negative(self):
        q, w = _col()
        out, _ = conservative_positive_clip(q, w, axis=-1)
        assert float(jnp.min(out)) >= 0.0

    def test_all_negative_column_goes_to_zero_not_nan(self):
        """Nothing to borrow from: the column must zero out cleanly."""
        q = jnp.full((2, 4), -1e-9)
        out, _ = conservative_positive_clip(q, jnp.ones(4), axis=-1)
        assert np.isfinite(np.asarray(out)).all()
        np.testing.assert_allclose(np.asarray(out), 0.0)


class TestNetNegativeColumn:
    """DOCUMENTED LIMITATION, asserted so it cannot change silently.

    When a column's weighted integral is itself NEGATIVE there is nothing to
    borrow from, and the fixer zeroes the column — which does raise the
    integral (0 > negative).  Conservation is therefore claimed only for
    columns with a positive integral, which is every physical water column;
    a net-negative water column is already unphysical.  Making this loud
    matters because the whole point of the fixer is not creating mass.
    """

    def test_net_negative_column_is_zeroed_not_conserved(self):
        q = jnp.asarray([[-1.0, 0.2, -0.5, 0.1]])
        w = jnp.ones(4)
        assert float(jnp.sum(q * w)) < 0.0
        out, _ = conservative_positive_clip(q, w, axis=-1)
        np.testing.assert_allclose(np.asarray(out), 0.0)

    def test_positive_columns_unaffected_by_a_negative_neighbour(self):
        q = jnp.asarray([[-1.0, 0.2, -0.5, 0.1],
                         [1.0, -0.1, 0.5, 0.3]])
        w = jnp.ones(4)
        out, _ = conservative_positive_clip(q, w, axis=-1)
        np.testing.assert_allclose(float(jnp.sum(out[1] * w)),
                                   float(jnp.sum(q[1] * w)), rtol=1e-12)

    def test_all_zero_column_is_stable(self):
        out, created = conservative_positive_clip(
            jnp.zeros((2, 4)), jnp.ones(4), axis=-1)
        assert np.isfinite(np.asarray(out)).all()
        assert float(created) == 0.0

    def test_columns_are_independent(self):
        """Borrowing is LOCAL: perturbing one column must not move another —
        this is what makes the fixer identical serial / sharded / under MPI."""
        q, w = _col()
        out_a, _ = conservative_positive_clip(q, w, axis=-1)
        q2 = q.at[0].set(q[0] * 3.0)
        out_b, _ = conservative_positive_clip(q2, w, axis=-1)
        np.testing.assert_allclose(np.asarray(out_a[1:]),
                                   np.asarray(out_b[1:]), rtol=1e-12)


class TestJaxContracts:
    def test_jit_and_grad_are_finite(self):
        q, w = _col()

        def loss(x):
            return jnp.sum(conservative_positive_clip(x, w, axis=-1)[0] ** 2)

        g = jax.jit(jax.grad(loss))(q)
        assert np.isfinite(np.asarray(g)).all(), "NaN in the clamp gradient"

    def test_grad_finite_on_an_all_negative_column(self):
        """The 0/0 guard: an empty column must not poison the backward pass."""
        q = jnp.full((2, 4), -1e-9)

        def loss(x):
            return jnp.sum(
                conservative_positive_clip(x, jnp.ones(4), axis=-1)[0] ** 2)

        assert np.isfinite(np.asarray(jax.grad(loss)(q))).all()

    def test_dtype_preserved(self):
        q = jnp.ones((2, 3), dtype=jnp.float32) - 2.0
        out, _ = conservative_positive_clip(q, jnp.ones(3, jnp.float64))
        assert out.dtype == q.dtype


def test_repeated_application_does_not_drift():
    """The century failure was COMPOUNDING: 1152 steps/day.  Applying the
    fixer many times must not accumulate mass the way the naive clamp did."""
    q, w = _col(seed=3)
    total0 = float(jnp.sum(q * w))
    x = q
    for _ in range(200):
        x, _ = conservative_positive_clip(x, w, axis=-1)
    assert abs(float(jnp.sum(x * w)) - total0) < 1e-10 * max(abs(total0), 1.0)


def test_mpas_config_flag_defaults_on_and_is_wired():
    """Conserving form is the default (owner decision 2026-08-16); the flag
    must reach the step (the default-value assert lives in
    ``test_mpas_conserving_clamp_is_the_default_now``)."""
    import inspect

    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
        MPASPrimitiveEquationConfig, MPASPrimitiveEquationModel,
    )
    assert MPASPrimitiveEquationConfig().conservative_tracer_clamp is True
    # The floors stage lives in ``_step_jit`` (``step`` delegates to it) — the
    # method actually executed by the MPAS lane.  Asserting against ``step``
    # silently passed nothing, the same wrong-target mistake that once had a
    # clamp blamed in ``_run_per_step`` while the century ran ``_run_column``.
    src = inspect.getsource(MPASPrimitiveEquationModel._step_jit)
    assert "conservative_tracer_clamp" in src
    # #1354/#1515: the borrow now lives in the shared positivity stage; the
    # step must ROUTE the flag into it (a dropped route is the defect guarded).
    assert "apply_water_positivity" in src
    from legoesm.core.conservation import apply_water_positivity
    hsrc = inspect.getsource(apply_water_positivity)
    assert "conservative_positive_clip_global" in hsrc
    assert "jnp.maximum" in hsrc, (
        "the flag-off path must still be the plain clamp so existing MPAS "
        "results stay bit-identical")


def test_cli_round_trip_and_factory_wiring():
    """#691 rule: a new user-tunable field needs a CLI flag AND must reach the
    dycore.  A flag that stops at DycoreConfig is the silently-inert-wiring
    defect this campaign hit four times."""
    from scripts.run.run_amip import (
        _postprocess_args, build_arg_parser, build_config_from_args,
    )
    parser = build_arg_parser()
    # Conserving form is the DEFAULT (owner decision 2026-08-16); the
    # legacy mass-creating clamp is the explicit opt-out for
    # bit-comparison against older runs.
    # The default (cubed-sphere) lane has no convection default (user decision
    # 2026-11-06): name main's former default, tiedtke (vote 2026-12-09, 3-0).
    on = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--convection", "tiedtke"]), parser))
    assert on.dycore.mpas_conservative_tracer_clamp is True
    on.validate_strict()

    off = build_config_from_args(_postprocess_args(parser.parse_args(
        ["--dataset", "analytical", "--convection", "tiedtke",
         "--no-mpas-conservative-tracer-clamp"]),
        parser))
    assert off.dycore.mpas_conservative_tracer_clamp is False


def test_factory_forwards_the_flag_to_the_dycore_config():
    """The DycoreConfig value must land on MPASPrimitiveEquationConfig."""
    import inspect

    from legoesm.driver import component_factory
    src = inspect.getsource(component_factory)
    assert "conservative_tracer_clamp=dc.mpas_conservative_tracer_clamp" in src


class TestAllTracersBorrowed:
    """EVERY tracer — numbers included — gets the conserving borrow.

    REVERSAL of the 2026-07-26 number exclusion, by measurement: the naive
    clip on N_* INVENTED number at every advection undershoot (28k cells and
    6.8e-4 of the field per step on century3 day 40 = x2.2/day compound
    growth; N_i reached 1e193 and overflowed into NaN at day 803).  The old
    reasoning conflated PROCESS-level number non-conservation (microphysics
    may create/destroy number) with TRANSPORT-level conservation: advection
    conserves every mass-weighted mixing ratio, number included.
    """

    def test_step_borrows_per_mass_tracers(self):
        """Source pin on the REAL hot-loop method: the borrow must run
        through the explicit per-mass eligibility rule (codex 2026-07-28),
        never the old water-only gate that invented N_i x2.2/day."""
        import inspect

        from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
            MPASPrimitiveEquationModel,
        )
        src = inspect.getsource(MPASPrimitiveEquationModel._step_jit)
        assert "apply_water_positivity" in src
        from legoesm.core.conservation import apply_water_positivity
        hsrc = inspect.getsource(apply_water_positivity)
        assert "conservative_positive_clip_global" in hsrc
        assert "is_borrow_eligible_tracer" in hsrc
        assert "_is_water_mass_tracer" not in hsrc, (
            "the number exclusion reappeared — it invents number x2.2/day")

    def test_eligibility_rule(self):
        """Every water species is borrowable: since 2026-08-14 ALL numbers
        are stored per MASS [#/kg], so the dsigma-weighted column integral is
        the conserved quantity for each of them.  (N_c/N_r were per-volume and
        excluded until then — codex 2026-07-28.)  Non-water tracers stay out."""
        from legoesm.core.conservation import is_borrow_eligible_tracer
        for k in ("q_v", "q_c", "q_r", "q_i", "q_s", "q_g",
                  "N_c", "N_r", "N_i", "N_s", "N_g", "trc_N_i", "trc_N_r"):
            assert is_borrow_eligible_tracer(k), k
        for k in ("aerosol_number", "ozone"):
            assert not is_borrow_eligible_tracer(k), k

    def test_net_negative_number_column_with_positive_ice_mass(self):
        """Codex 2026-07-28: the net-negative fallback zeroes N_i while
        q_i>0 remains — Morrison's LAMI clamp handles N_i=0 without NaN,
        but the PSD coupling is degraded there.  Pin the behaviour so the
        fallback stays LOUD in review rather than drifting silently."""
        n = jnp.asarray([[-2.0e4, 0.5e4, -1.0e4, 0.4e4]])  # net negative
        w = jnp.ones(4)
        assert float(jnp.sum(n * w)) < 0.0
        out, _ = conservative_positive_clip(n, w)
        np.testing.assert_allclose(np.asarray(out), 0.0)  # zeroed, finite

    def test_mpi_lane_borrows_every_tracer(self):
        import inspect

        from legoesm.parallel import voronoi_mpi
        src = inspect.getsource(voronoi_mpi.make_voronoi_mpi_step)
        assert "apply_water_positivity" in src
        from legoesm.core.conservation import apply_water_positivity
        hsrc = inspect.getsource(apply_water_positivity)
        assert "is_borrow_eligible_tracer" in hsrc
        assert "_is_water_mass_tracer" not in hsrc, (
            "the MPI floors reintroduced the number exclusion")

    def test_naive_clip_invents_number_borrow_does_not(self):
        """The mechanism regression: on a field with advection-style
        undershoot, the naive clip INCREASES the weighted integral (invention)
        while the borrow preserves it exactly."""
        w = jnp.asarray([1.0, 1.0, 1.0, 1.0])
        n = jnp.asarray([[4.0e4, -1.0e4, 3.0e4, 2.0e4]])  # one undershoot
        total_before = float((n * w).sum())
        naive = jnp.maximum(n, 0.0)
        assert float((naive * w).sum()) > total_before  # invention
        borrowed, _ = conservative_positive_clip(n, w)
        np.testing.assert_allclose(
            float((borrowed * w).sum()), total_before, rtol=1e-12)
        assert float(borrowed.min()) >= 0.0


class TestCodexFindings:
    """Regression tests for the codex 2026-07-26 FIX-FIRST findings."""

    def test_tiny_positive_column_is_preserved_not_zeroed(self):
        """Finding 1: a finite positive column below eps must keep its values
        (plain clip), never be zeroed."""
        q = jnp.asarray([[5e-31, 3e-31]])
        out, _ = conservative_positive_clip(q, jnp.ones(2))
        np.testing.assert_allclose(np.asarray(out), np.asarray(q))

    def test_monotone_tiny_column_is_an_exact_no_op(self):
        q = jnp.asarray([[1e-25, 2e-25, 5e-26]])
        out, created = conservative_positive_clip(q, jnp.ones(3))
        np.testing.assert_array_equal(np.asarray(out), np.asarray(q))
        assert float(created) == 0.0

    def test_non_trailing_axis_raises(self):
        """Finding 1: weight broadcasts on the trailing dim; a non-trailing
        axis would silently mis-conserve, so it must refuse."""
        q = jnp.ones((2, 3))
        with pytest.raises(ValueError, match="TRAILING"):
            conservative_positive_clip(q, jnp.ones(2), axis=0)

    def test_float32_gradient_finite_near_threshold(self):
        """Finding 3: with eps=1e-30 raw, a float32 column just above
        threshold has after**2 ~ 1e-60 -> underflow -> Inf in the quotient
        VJP.  The dtype-aware eps_eff = sqrt(tiny) must keep it finite."""
        q32 = jnp.asarray([[2e-30, -5e-31]], dtype=jnp.float32)
        w32 = jnp.ones(2, dtype=jnp.float32)

        def loss(x):
            return jnp.sum(conservative_positive_clip(x, w32)[0] ** 2)

        g = jax.grad(loss)(q32)
        assert np.isfinite(np.asarray(g)).all(), (
            "float32 VJP emitted non-finite gradients near the eps threshold")

    def test_float32_conserves_above_its_effective_threshold(self):
        q32 = jnp.asarray([[1e-3, -2e-4, 5e-4]], dtype=jnp.float32)
        w32 = jnp.ones(3, dtype=jnp.float32)
        out, _ = conservative_positive_clip(q32, w32)
        np.testing.assert_allclose(float(jnp.sum(out * w32)),
                                   float(jnp.sum(q32 * w32)), rtol=2e-6)

    def test_mpi_floors_thread_the_flag(self):
        """Finding 6: distributed MPAS runs ``make_voronoi_mpi_step``'s OWN
        floors block, not ``_step_jit``.  It previously hard-coded the plain
        clamp, silently ignoring ``conservative_tracer_clamp`` — the repo's
        recurring dropped-flag defect.  Both branches must exist there."""
        import inspect

        from legoesm.parallel import voronoi_mpi
        src = inspect.getsource(voronoi_mpi.make_voronoi_mpi_step)
        assert "conservative_tracer_clamp" in src
        assert "apply_water_positivity" in src
        from legoesm.core.conservation import apply_water_positivity
        hsrc = inspect.getsource(apply_water_positivity)
        assert "conservative_positive_clip" in hsrc
        # 2026-07-28 reversal: the borrow now covers EVERY tracer (the
        # number exclusion invented number x2.2/day — see
        # TestAllTracersBorrowed).
        assert "_is_water_mass_tracer" not in hsrc


class TestRound2Findings:
    """Codex round-2 (review-2.md): the two remaining blockers."""

    def test_float16_is_refused(self):
        """sqrt(tiny_f16) = 7.8e-3 is a LARGE mixing ratio: the degenerate
        branch could invent ~10 kg/m2 per column.  Must refuse, not corrupt."""
        q = jnp.asarray([[5e-3, -1e-3]], dtype=jnp.float16)
        with pytest.raises(ValueError, match="too coarse"):
            conservative_positive_clip(q, jnp.ones(2, jnp.float16))

    def test_bfloat16_is_accepted(self):
        """bf16 shares float32's exponent range — sqrt(tiny) ~ 1e-19, fine."""
        q = jnp.asarray([[5e-3, -1e-3]], dtype=jnp.bfloat16)
        out, _ = conservative_positive_clip(q, jnp.ones(2, jnp.bfloat16))
        assert out.dtype == jnp.bfloat16

    def test_mass_fixer_runs_before_the_floors_serial(self):
        """Finding 5: the p_s fix must precede the tracer clamp so end-of-step
        column water sum(q*p_s*dsigma)/g is conserved exactly.  Order in the
        SOURCE of the method that runs (_step_jit)."""
        import inspect

        from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
            MPASPrimitiveEquationModel,
        )
        src = inspect.getsource(MPASPrimitiveEquationModel._step_jit)
        assert (src.index("_fix_mass_mpas_hydro")
                < src.index("conservative_tracer_clamp")), (
            "p_s mass fix must run BEFORE the tracer floors")

    def test_mass_fixer_runs_before_the_floors_mpi(self):
        import inspect

        from legoesm.parallel import voronoi_mpi
        src = inspect.getsource(voronoi_mpi.make_voronoi_mpi_step)
        assert src.index("_fix_mass_mpi(") < src.index(
            "conservative_tracer_clamp"), (
            "MPI p_s mass fix must run BEFORE the tracer floors")

    def test_mpi_factory_rejects_mismatched_sigma_coord(self):
        """Finding 6 nit: a direct caller passing a foreign vertical
        coordinate must fail at build, not silently mis-conserve."""
        import inspect

        from legoesm.parallel import voronoi_mpi
        src = inspect.getsource(voronoi_mpi.make_voronoi_mpi_step)
        assert "differs from" in src and "model.sigma_coord.dsigma" in src


def test_hybrid_dp_weight_conserves_the_physical_integral():
    """Codex 2026-07-28 round-2 blocker: with per-column dp weights (the
    hybrid-correct layer mass) the DP-integral is conserved; the old flat
    dsigma weight would conserve the WRONG integral there (non-vacuity:
    the two integrals genuinely differ on this input)."""
    rng = np.random.default_rng(11)
    ncol, nlev = 4, 8
    q = jnp.asarray(rng.uniform(0.0, 1.0, (ncol, nlev)))
    q = q.at[:, 3].set(-0.2)
    # hybrid-like dp: per-column variation (A-part flat + B-part scaled)
    p_s = jnp.asarray(rng.uniform(6.0e4, 1.03e5, (ncol, 1)))
    a_part = jnp.linspace(2000.0, 500.0, nlev)[None, :]
    b_part = jnp.linspace(0.002, 0.2, nlev)[None, :] * p_s
    dp = a_part + b_part
    dsig = jnp.asarray(np.full(nlev, 1.0 / nlev))
    out, _ = conservative_positive_clip(q, dp, axis=-1)
    np.testing.assert_allclose(
        np.asarray(jnp.sum(out * dp, axis=-1)),
        np.asarray(jnp.sum(q * dp, axis=-1)), rtol=1e-12)
    # non-vacuity: the dsigma integral of the SAME output is NOT conserved
    ds_in = np.asarray(jnp.sum(q * dsig, axis=-1))
    ds_out = np.asarray(jnp.sum(out * dsig, axis=-1))
    assert np.max(np.abs(ds_out - ds_in)) > 1e-6


def test_flag_on_step_executes_with_number_tracers():
    """Lane-level regression (codex 2026-07-28 round 3): the flag-ON floors
    must actually EXECUTE — round 3 caught ``pressure_at_half(Field)``
    raising TypeError at the call site while every helper-level test stayed
    green.  One real step with mixed per-mass/per-volume tracers, clamp on."""
    import jax

    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
        MPASPrimitiveEquationConfig, MPASPrimitiveEquationModel,
    )
    from legoesm.atmosphere.forcing.idealized.held_suarez import (
        held_suarez_init_mpas,
    )
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.grids.vertical import create_sigma_coordinate

    mesh = create_voronoi_mesh(2)
    sigma = create_sigma_coordinate(6)
    cfg = MPASPrimitiveEquationConfig(conservative_tracer_clamp=True)
    model = MPASPrimitiveEquationModel(mesh, sigma, cfg)
    state = held_suarez_init_mpas(mesh, sigma)
    ncell, nlev = state.T.data.shape
    rng = np.random.default_rng(5)
    tr = {}
    for k in ("q_v", "q_i", "N_i", "N_r"):
        data = jnp.asarray(rng.uniform(0.0, 1e-3, (ncell, nlev)))
        data = data.at[:, 2].add(-2e-4)  # guarantee undershoot for the clamp
        tr[k] = state.p_s.replace(data=data)
    state = state._replace(tracers=tr)
    out = model.step(state, 75.0)
    for k in ("q_v", "q_i", "N_i", "N_r"):
        arr = np.asarray(out.tracers[k].data)
        assert np.isfinite(arr).all(), k
        assert arr.min() >= 0.0, k


class TestGlobalResidualRedistribution:
    """century4 residual engine (2026-07-28): net-negative COLUMNS are common
    on spiky number fields (868/10242 per step measured) and column-local
    zeroing alone re-created x2.74/day growth.  The _global variant must
    conserve the TOTAL exactly whenever the global integral is non-negative."""

    def _spiky(self, seed=0):
        rng = np.random.default_rng(seed)
        q = rng.uniform(0.0, 1.0, (40, 8))
        q[rng.integers(0, 40, 6), :] = -0.05      # whole columns net-negative
        q[rng.integers(0, 40, 3), 2] = 1e4        # spikes (number-field shape)
        return jnp.asarray(q), jnp.asarray(rng.uniform(0.5, 1.5, 8))

    def test_total_conserved_with_net_negative_columns(self):
        from legoesm.core.conservation import (
            conservative_positive_clip, conservative_positive_clip_global,
        )
        q, w = self._spiky()
        col_only, _ = conservative_positive_clip(q, w)
        out, _ = conservative_positive_clip_global(q, w)
        t_in = float(jnp.sum(q * w))
        # non-vacuity: the column-only fixer INVENTS here
        assert float(jnp.sum(col_only * w)) > t_in * (1 + 1e-12)
        np.testing.assert_allclose(float(jnp.sum(out * w)), t_in, rtol=1e-12)
        assert float(out.min()) >= 0.0

    def test_area_weighted_total_conserved_on_non_equal_area_grid(self):
        """Lat-lon-like cell areas (cos lat, 40 rows): the global residual must
        be conserved in the AREA-weighted total, i.e. the physical mass."""
        from legoesm.core.conservation import apply_water_positivity
        q, w = self._spiky(seed=1)
        area = jnp.cos(jnp.linspace(-1.5, 1.5, q.shape[0]))
        out, _ = apply_water_positivity(
            {"q_v": q}, None, w, conservative=True, energy_consistent=False,
            area=area)
        t_in = float(jnp.sum(q * w * area[:, None]))
        t_out = float(jnp.sum(out["q_v"] * w * area[:, None]))
        np.testing.assert_allclose(t_out, t_in, rtol=1e-12)
        assert float(out["q_v"].min()) >= 0.0

    @pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
    def test_non_finite_cell_does_not_delete_the_rest_of_the_field(self, bad):
        """Budget: with a non-finite global total nothing is rescaled, so
        every other column leaves exactly as the column borrow left it (its
        column integrals conserved).  The old factor was 0 here: the whole
        finite field was deleted (measured 2026-12-01)."""
        from legoesm.core.conservation import (
            conservative_positive_clip, conservative_positive_clip_global,
        )
        q, w = self._spiky(seed=3)
        q = q.at[5, 2].set(bad)
        col, _ = conservative_positive_clip(q, w)
        out, _ = conservative_positive_clip_global(q, w)
        keep = np.arange(q.shape[0]) != 5
        assert float(np.asarray(col)[keep].sum()) > 0.0
        np.testing.assert_array_equal(np.asarray(out)[keep],
                                      np.asarray(col)[keep])
        # the bad cell itself stays visible to the finite guard (-inf too)
        assert not np.isfinite(float(out[5, 2]))
        # and a finite field is returned exactly as before the change
        q0, _ = self._spiky(seed=3)
        ref = conservative_positive_clip_global(q0, w)[0]
        resid = jnp.maximum(jnp.sum(conservative_positive_clip(q0, w)[0] * w)
                            - jnp.sum(q0 * w), 0.0)
        assert float(resid) > 0.0 and float(jnp.sum(ref * w)) == pytest.approx(
            float(jnp.sum(q0 * w)), rel=1e-12)

    def test_identical_to_column_variant_when_no_negative_columns(self):
        from legoesm.core.conservation import (
            conservative_positive_clip, conservative_positive_clip_global,
        )
        q, w = _col(seed=2)
        a, _ = conservative_positive_clip(q, w)
        b, _ = conservative_positive_clip_global(q, w)
        np.testing.assert_allclose(np.asarray(b), np.asarray(a), rtol=1e-12)

    def test_iterated_total_is_stable(self):
        from legoesm.core.conservation import (
            conservative_positive_clip_global,
        )
        q, w = self._spiky(seed=4)
        t0 = float(jnp.sum(q * w))
        x = q
        for _ in range(200):
            x, _ = conservative_positive_clip_global(x, w)
        assert abs(float(jnp.sum(x * w)) - t0) < 1e-9 * max(abs(t0), 1.0)

    def test_grad_finite_with_negative_columns(self):
        from legoesm.core.conservation import (
            conservative_positive_clip_global,
        )
        q, w = self._spiky(seed=6)

        def loss(x):
            return jnp.sum(conservative_positive_clip_global(x, w)[0] ** 2)

        assert np.isfinite(np.asarray(jax.grad(loss)(q))).all()

    def test_floors_use_the_global_variant(self):
        import inspect

        from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
            MPASPrimitiveEquationModel,
        )
        from legoesm.parallel import voronoi_mpi
        for src in (
            inspect.getsource(MPASPrimitiveEquationModel._step_jit),
            inspect.getsource(voronoi_mpi.make_voronoi_mpi_step),
        ):
            assert "apply_water_positivity" in src
        from legoesm.core.conservation import apply_water_positivity
        assert "conservative_positive_clip_global" in inspect.getsource(
            apply_water_positivity)


def test_global_variant_keeps_tiny_positive_field():
    """Codex 2026-07-28: a degenerate-but-positive global total must KEEP the
    column result (float32 q=[[5e-20]] was zeroed by the first cut)."""
    from legoesm.core.conservation import conservative_positive_clip_global
    q = jnp.asarray([[5e-20]], dtype=jnp.float32)
    out, _ = conservative_positive_clip_global(q, jnp.ones(1))
    np.testing.assert_allclose(np.asarray(out), np.asarray(q))


def test_mpi_floor_iterates_tracers_sorted():
    """Collectives inside the tracer loop must pair identically on every
    rank: the iteration must be over sorted keys, never dict order."""
    import inspect

    from legoesm.parallel import voronoi_mpi
    src = inspect.getsource(voronoi_mpi.make_voronoi_mpi_step)
    assert "apply_water_positivity" in src
    # the sorted per-tracer iteration (so every rank pairs the collectives)
    # now lives in the shared stage.
    from legoesm.core.conservation import apply_water_positivity
    assert "sorted(tracers)" in inspect.getsource(apply_water_positivity)


def test_mpas_conserving_clamp_is_the_default_now():
    """Owner decision 2026-08-16: conserving form always — the MPAS floors
    default flips ON (the OFF assertions live in the CLI test above, via
    --no-mpas-conservative-tracer-clamp)."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
        MPASPrimitiveEquationConfig,
    )
    from legoesm.driver.config import DycoreConfig

    assert MPASPrimitiveEquationConfig().conservative_tracer_clamp is True
    assert DycoreConfig().mpas_conservative_tracer_clamp is True


class TestConservingFormAlways:
    """Extension of the owner decision to the paths codex round 2 named:
    the DEFAULT AMIP route (compiled segments, both the single-rank and the
    MPI owned-face bodies) and the per-step hyperdiffusion floors."""

    @staticmethod
    def _raw_columns():
        """Two columns x 5 levels; every species has undershoots but a
        POSITIVE weighted column total (the borrow's conserving regime)."""
        from legoesm.driver.compiled_segments import MOIST_FIELDS
        rng = np.random.default_rng(7)
        raw = {}
        for i, name in enumerate(MOIST_FIELDS):
            scale = 1.0e6 if name.startswith("N_") else 1.0e-3
            base = rng.uniform(0.2, 1.0, size=(2, 5)) * scale
            base[:, 1 + i % 3] = -0.1 * scale       # one undershoot per column
            raw[name] = jnp.asarray(base)
        dsigma = jnp.array([0.05, 0.1, 0.2, 0.3, 0.35])
        p_s = jnp.array([1.0e5, 9.0e4])
        T = jnp.full((2, 5), 280.0)
        return raw, T, p_s, dsigma

    @pytest.mark.parametrize("energy_consistent", [False, True])
    def test_compiled_segment_floors_are_conserving(self, energy_consistent):
        """Behavioural pin on the floor block BOTH compiled bodies (single-
        rank and MPI owned-face) run: every species ends >= 0, each species'
        column mass sum(q * p_s * dsigma) is unchanged and p_s does not move.
        A plain max(q, 0) floor fails all three (it creates the clipped
        water and p_s rises by it)."""
        from legoesm.driver.compiled_segments import (
            MOIST_FIELDS, floor_moist_with_mass,
        )
        raw, T, p_s, dsigma = self._raw_columns()
        out, T_out, p_s_out = floor_moist_with_mass(
            raw, T, p_s, dsigma, energy_consistent, width_rel=0.0)
        np.testing.assert_allclose(p_s_out, p_s, rtol=0, atol=1e-9)
        for name in MOIST_FIELDS:
            assert bool((out[name] >= 0.0).all()), name
            before = jnp.sum(raw[name] * dsigma, axis=-1) * p_s
            after = jnp.sum(out[name] * dsigma, axis=-1) * p_s_out
            np.testing.assert_allclose(after, before, rtol=1e-12,
                                       err_msg=name)
        from legoesm import constants
        mse_in = constants.c_pd * T + constants.L_v * raw["q_v"]
        mse_out = constants.c_pd * T_out + constants.L_v * out["q_v"]
        if energy_consistent:
            # per-cell c_pd*T + L_v*q_v unchanged (to roundoff)
            np.testing.assert_allclose(mse_out, mse_in, rtol=1e-13)
        else:
            assert bool((T_out == T).all())

    def test_positive_floor_matches_tendency_path(self):
        from legoesm.driver.compiled_segments import (
            WATER_MASS_SPECIES, floor_moist_with_mass, moist_change_with_mass,
        )
        raw, T, p_s, dsigma = self._raw_columns()
        raw = {k: jnp.abs(v) for k, v in raw.items()}
        ref, ps_ref = moist_change_with_mass(raw, raw, p_s, dsigma, 300.0)

        def vapour_mass(q_v):
            out, temp, ps = floor_moist_with_mass(
                {**raw, "q_v": q_v}, T, p_s, dsigma, True, width_rel=0.0)
            return jnp.sum(out["q_v"] * ps[:, None] * dsigma), (out, temp, ps)

        grad, (out, T_out, ps_out) = jax.grad(vapour_mass, has_aux=True)(raw["q_v"])
        tol = 8 * np.finfo(np.float64).eps
        np.testing.assert_allclose(grad, p_s[:, None] * dsigma, rtol=tol)
        np.testing.assert_allclose(ps_out, ps_ref, rtol=tol)
        np.testing.assert_allclose(T_out, T, rtol=tol)
        for k in raw:
            np.testing.assert_allclose(out[k], ref[k], rtol=tol, err_msg=k)
        water_in = p_s * jnp.sum(dsigma * sum(raw[k] for k in WATER_MASS_SPECIES if k in raw), axis=-1)
        water_out = ps_out * jnp.sum(dsigma * sum(out[k] for k in WATER_MASS_SPECIES if k in out), axis=-1)
        np.testing.assert_allclose(water_out, water_in, rtol=tol)
        np.testing.assert_allclose(ps_out - water_out, p_s - water_in, rtol=tol)

    def _net_negative_columns(self):
        raw, T, p_s, dsigma = self._raw_columns()
        # Mixed-sign, net-negative vapour column; a net-negative NUMBER column
        # too (numbers are not water: zeroing them must not move p_s).
        raw = {**raw,
               "q_v": raw["q_v"].at[0].set(
                   jnp.array([-2.0e-3, 1.0e-4, -1.0e-3, 2.0e-4, -5.0e-4])),
               "N_c": raw["N_c"].at[0].set(
                   jnp.array([-2.0e6, 1.0e5, -1.0e6, 2.0e5, -5.0e5]))}
        assert float(jnp.sum(raw["q_v"][0] * dsigma)) < 0.0
        assert float(jnp.sum(raw["N_c"][0] * dsigma)) < 0.0
        return raw, T, p_s, dsigma

    def test_per_step_net_negative_column_is_exactly_zero(self):
        from types import SimpleNamespace

        from legoesm.core.conservation import SigmaLayers, WATER_MASS_SPECIES
        from legoesm.driver.model_driver import ModelDriver

        raw, T, p_s, dsigma = self._net_negative_columns()
        out = {}
        driver = SimpleNamespace(
            sigma=SigmaLayers(dsigma), state=SimpleNamespace(p_s=SimpleNamespace(data=p_s)),
            config=SimpleNamespace(energy_consistent_moisture_clip=True),
            grid=None, _qv_smooth_coeff=0.0,
            _water_mass_names=lambda: WATER_MASS_SPECIES,
            _per_step_moist=lambda: raw,
            _set_per_step_moist=lambda moist, ps: out.update(moist, p_s=ps),
        )
        physics = SimpleNamespace(**{f"d{k}_dt": jnp.zeros_like(v) for k, v in raw.items()})
        ModelDriver._per_step_moisture_update(
            driver, physics, T, 300.0, dsigma, sat_adjust=False,
            hyperdiffusion_3d=lambda q, grid, coeff: jnp.zeros_like(q))
        assert bool((out["q_v"][0] == 0.0).all())
        assert bool((out["N_c"][0] == 0.0).all())
        created = -p_s[0] * jnp.sum(raw["q_v"][0] * dsigma)
        np.testing.assert_allclose(out["p_s"], p_s.at[0].add(created), rtol=1e-12)

    @pytest.mark.parametrize("rh_width", [0.0, 1.0 / 300.0])   # hard, default
    def test_per_step_saturation_adjustment_closes_energy_and_water(self, rh_width):
        """Condensing the excess keeps c_pd*T + L_v*q_v of every cell (constant
        L_v, the energy the driver budgets) while the rain is still in it.  The
        rain then leaves with its mass: the column loses exactly that water and,
        p_s being lower, c_pd times its mean temperature per kg of rain."""
        from types import SimpleNamespace

        from legoesm import constants
        from legoesm.core.conservation import WATER_MASS_SPECIES
        from legoesm.driver.model_driver import ModelDriver
        from legoesm.grids.vertical import create_sigma_coordinate

        raw, T, p_s, _ = self._raw_columns()
        sigma = create_sigma_coordinate(5)
        raw = {k: jnp.abs(v) for k, v in raw.items()}
        T, dt = jnp.full_like(T, 235.0), 300.0
        out = {}
        driver = SimpleNamespace(
            sigma=sigma, state=SimpleNamespace(p_s=SimpleNamespace(data=p_s)),
            config=SimpleNamespace(energy_consistent_moisture_clip=True,
                                   sat_adjust_rh_width=rh_width),
            grid=None, _qv_smooth_coeff=0.0,
            _water_mass_names=lambda: WATER_MASS_SPECIES,
            _per_step_moist=lambda: raw,
            _set_per_step_moist=lambda moist, ps: out.update(moist, p_s=ps),
        )
        physics = SimpleNamespace(**{f"d{k}_dt": jnp.zeros_like(v) for k, v in raw.items()})
        T_out, rain = ModelDriver._per_step_moisture_update(
            driver, physics, T, dt, sigma.dsigma, sat_adjust=True,
            hyperdiffusion_3d=lambda q, grid, coeff: jnp.zeros_like(q))
        assert float(jnp.min(rain)) > 0.0
        q_left = out["q_v"] * (out["p_s"] / p_s)[:, None]      # per old layer mass
        np.testing.assert_allclose(
            constants.c_pd * T_out + constants.L_v * q_left,
            constants.c_pd * T + constants.L_v * raw["q_v"], rtol=1e-13)
        np.testing.assert_allclose(p_s - out["p_s"], rain * constants.g * dt, rtol=1e-10)

        def energy(temp, q_v, ps):      # column total on its own layer mass [J/m2]
            return jnp.sum((constants.c_pd * temp + constants.L_v * q_v)
                           * sigma.dsigma, axis=-1) * ps / constants.g

        with_rain = rain * dt * constants.c_pd * jnp.sum(T_out * sigma.dsigma, axis=-1)
        before = energy(T, raw["q_v"], p_s)
        assert float(jnp.min(with_rain / before)) > 1e-6      # a sink the check can see
        np.testing.assert_allclose(
            energy(T_out, out["q_v"], out["p_s"]) + with_rain, before, rtol=1e-13)

    @pytest.mark.parametrize("energy_consistent", [False, True])
    def test_net_negative_column_mass_goes_to_p_s(self, energy_consistent):
        """A net-negative vapour column has nothing to borrow from: it is
        zeroed, the water that creates moves p_s by exactly that mass, and
        with the opt-in floor every cell's c_pd*T + L_v*q_v still holds."""
        from legoesm import constants
        from legoesm.driver.compiled_segments import floor_moist_with_mass
        raw, T, p_s, dsigma = self._net_negative_columns()
        out, T_out, p_s_out = floor_moist_with_mass(
            raw, T, p_s, dsigma, energy_consistent, width_rel=0.0)
        assert bool((out["q_v"][0] == 0.0).all())
        assert bool((out["N_c"][0] == 0.0).all())
        created = -float(jnp.sum(raw["q_v"][0] * dsigma)) * float(p_s[0])
        # p_s' (1 - sum dsigma*Q') ... dry mass held: p_s rises by the water
        dry_in = p_s * (1.0 - sum(jnp.sum(raw[k] * dsigma, axis=-1)
                                  for k in ("q_v", "q_c", "q_r", "q_i",
                                            "q_s", "q_g")))
        dry_out = p_s_out * (1.0 - sum(jnp.sum(out[k] * dsigma, axis=-1)
                                       for k in ("q_v", "q_c", "q_r", "q_i",
                                                 "q_s", "q_g")))
        np.testing.assert_allclose(dry_out, dry_in, rtol=1e-12)
        assert float(p_s_out[0] - p_s[0]) == pytest.approx(created, rel=1e-6)
        np.testing.assert_allclose(p_s_out[1], p_s[1], rtol=0, atol=1e-9)
        if energy_consistent:
            np.testing.assert_allclose(
                constants.c_pd * T_out + constants.L_v * out["q_v"],
                constants.c_pd * T + constants.L_v * raw["q_v"], rtol=1e-13)

    def test_both_compiled_bodies_route_through_the_floor_helper(self):
        """The single-rank body (split_physics_single_rank, also run by the
        lat-lon band SPMD and tiled cube steps) and the MPI owned-face body
        (inside build_segment_fn) must both floor through
        floor_moist_with_mass, which the behavioural tests above pin; an
        inlined copy in either body would escape them."""
        import inspect

        from legoesm.driver import compiled_segments as cs
        for fn in (cs.split_physics_single_rank, cs.build_segment_fn):
            src = inspect.getsource(fn)
            assert src.count("floor_moist_with_mass(") == 1, fn.__name__
            assert "conservative_positive_clip(" not in src, fn.__name__
            assert "energy_consistent_moisture_floor(" not in src, fn.__name__


class TestNonConservingFormsWarn:
    """Owner decision 2026-08-16 addendum: any selectable NON-conserving
    form must announce itself when invoked. Warnings fire at build/validate
    time (static Python), never inside traced code."""

    def test_mpas_legacy_clamp_warns_at_model_build(self, caplog):
        import logging

        from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
            MPASPrimitiveEquationConfig, MPASPrimitiveEquationModel,
        )
        from legoesm.grids.voronoi import create_voronoi_mesh

        mesh = create_voronoi_mesh(0, lloyd_iterations=1)
        from legoesm.grids.vertical import create_sigma_coordinate
        sigma = create_sigma_coordinate(3)
        with caplog.at_level(logging.WARNING):
            MPASPrimitiveEquationModel(
                mesh, sigma,
                MPASPrimitiveEquationConfig(conservative_tracer_clamp=False))
        assert any("NON-CONSERVING" in r.message for r in caplog.records)
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            MPASPrimitiveEquationModel(mesh, sigma)
        assert not any("NON-CONSERVING" in r.message for r in caplog.records)

    def test_validate_strict_warns_on_legacy_clamp_only(self, caplog):
        """validate_strict announces the legacy plain tracer clamp; the
        vapour floor flag alone is not announced there (the factory does it
        where the water-creating hard floor actually runs)."""
        import logging

        from legoesm.driver.config import ExperimentConfig

        base = ExperimentConfig()
        with caplog.at_level(logging.WARNING):
            base._replace(
                dycore=base.dycore._replace(
                    mpas_conservative_tracer_clamp=False),
                energy_consistent_moisture_clip=True,
            ).validate_strict()
        msgs = [r.message for r in caplog.records
                if "NON-CONSERVING" in r.message]
        assert len(msgs) == 1
        assert "mpas_conservative_tracer_clamp" in msgs[0]
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            base._replace(energy_consistent_moisture_clip=True).validate_strict()
            base.validate_strict()
        assert not any("NON-CONSERVING" in r.message
                       for r in caplog.records)

    @pytest.mark.parametrize("flag,clamp,solver,warns", [
        # production: MPAS, flag on, conserving clamp -> borrow, silent
        (True, True, "mpas_primitive_equations", False),
        (True, False, "mpas_primitive_equations", True),
        (True, False, "latlon_cgrid_primitive_equations", True),
        # spectral passes energy_consistent=False: the flag's floor never runs
        (True, False, "spectral_primitive_equations", False),
        (False, False, "mpas_primitive_equations", False),
    ])
    def test_vapour_floor_warning_only_where_hard_floor_runs(
            self, caplog, flag, clamp, solver, warns):
        import logging

        from legoesm.driver.component_factory import (
            warn_if_vapour_floor_creates_water,
        )
        from legoesm.driver.config import ExperimentConfig

        base = ExperimentConfig()
        cfg = base._replace(
            dycore=base.dycore._replace(mpas_conservative_tracer_clamp=clamp),
            energy_consistent_moisture_clip=flag)
        with caplog.at_level(logging.WARNING):
            warn_if_vapour_floor_creates_water(cfg, solver)
        msgs = [r.getMessage() for r in caplog.records
                if "NON-CONSERVING" in r.getMessage()]
        assert len(msgs) == (1 if warns else 0)
        if warns:
            assert "energy_consistent_moisture_clip" in msgs[0]
            assert solver in msgs[0]


def test_area_weight_is_scale_safe_for_fp32_number_tracers():
    """codex 2026-10-02 P1, re-pinned on the merged ``area=`` API: with x64
    OFF (the driver default) the global residual's sums are fp32, and an
    Earth-scale raw ``dp*area`` total on a per-mass number field puts
    ``total**2`` past fp32's range inside the quotient VJP, silently
    zeroing the residual's gradient term.  ``area`` enters as a ratio to
    its mean, so the fp32 gradient matches fp64; ``area_ref=1.0`` (the raw
    dimensional area) is the control that loses it."""
    from legoesm.core.conservation import conservative_positive_clip_global

    N = np.asarray([[4e4, 3e4, 2e4, 1e4], [-1e4, -1e4, -1e4, -1e4]])
    dp = np.full((2, 4), 1e4)
    area = np.asarray([1e12, 2e12])

    def grad(dtype, area_ref=None):
        def total(q):
            return jnp.sum(conservative_positive_clip_global(
                q, jnp.asarray(dp, dtype), area=jnp.asarray(area, dtype),
                area_ref=area_ref)[0])
        return np.asarray(jax.grad(total)(jnp.asarray(N, dtype)),
                          dtype=np.float64)

    g64 = grad(jnp.float64)
    with jax.enable_x64(False):
        g32 = grad(jnp.float32)
        g_raw = grad(jnp.float32, area_ref=1.0)
    assert np.isfinite(g32).all()
    np.testing.assert_allclose(g32, g64, rtol=1e-4, atol=1e-6)
    assert np.max(np.abs(g_raw - g64)) > 0.05          # raw area loses it


def test_area_ref_is_a_pure_scale_and_must_be_partition_independent():
    """A uniform ``area_ref`` cancels in the redistribution factor (same
    output for the mean, the raw area and an arbitrary scale), so the only
    requirement is that every rank use the SAME one: emulating a per-rank
    local mean (each half of the cells normalised by its own mean inside
    one global residual) changes the answer."""
    from legoesm.core.conservation import conservative_positive_clip_global

    rng = np.random.default_rng(3)
    q = rng.uniform(0.0, 1.0, (40, 8))
    q[[2, 7, 30], :] = -0.05                     # net-negative columns
    q, w = jnp.asarray(q), jnp.asarray(rng.uniform(0.5, 1.5, 8))
    area = jnp.asarray(np.linspace(1.0, 4.0, 40))     # asymmetric halves
    full = np.asarray(conservative_positive_clip_global(q, w, area=area)[0])
    for ref in (1.0, 3.7e10, float(area.mean())):
        np.testing.assert_allclose(
            np.asarray(conservative_positive_clip_global(
                q, w, area=area, area_ref=ref)[0]), full, rtol=1e-12)
    a0, a1 = area[:20], area[20:]
    assert float(a1.mean()) > 1.5 * float(a0.mean())  # the ranks' means differ
    per_rank = jnp.concatenate([a0 / a0.mean(), a1 / a1.mean()])
    wrong = np.asarray(conservative_positive_clip_global(
        q, w, area=per_rank, area_ref=1.0)[0])
    assert not np.allclose(wrong, full, rtol=1e-9)


class TestSmoothClipFn:
    """``clip_fn``: a smooth positive part (the sfno_full clip) that returns
    LESS than q inside its band; the column factor may then exceed 1, and the
    column integral is still exact."""

    @staticmethod
    def _smooth(q):
        from legoesm.grids.neural_conservation import clip_humidity
        return clip_humidity(q, width_kg_kg=1e-3)

    def test_column_integral_exact_with_band_values(self):
        # positive column with values inside the band and no negatives: the
        # smooth clip alone loses mass; the rescale must restore it (factor>1)
        q = jnp.array([[5e-4, 2e-4, 3e-3, 1e-2]])
        w = jnp.array([0.1, 0.2, 0.3, 0.4])
        out, _ = conservative_positive_clip(q, w, clip_fn=self._smooth)
        assert float(jnp.sum(self._smooth(q) * w)) < float(jnp.sum(q * w))
        np.testing.assert_allclose(float(jnp.sum(out * w)),
                                   float(jnp.sum(q * w)), rtol=1e-13)
        assert float(out.min()) >= 0.0

    def test_with_negatives(self):
        q = jnp.array([[-2e-4, 5e-4, 3e-3, 1e-2], [1e-3, -1e-4, 2e-3, 4e-3]])
        w = jnp.array([0.1, 0.2, 0.3, 0.4])
        out, _ = conservative_positive_clip(q, w, clip_fn=self._smooth)
        np.testing.assert_allclose(np.asarray(jnp.sum(out * w, axis=-1)),
                                   np.asarray(jnp.sum(q * w, axis=-1)),
                                   rtol=1e-13)
        assert float(out.min()) >= 0.0

    def test_default_is_the_hard_clip_unchanged(self):
        q = jnp.array([[-2e-4, 5e-4, 3e-3, 1e-2]])
        w = jnp.array([0.1, 0.2, 0.3, 0.4])
        a, _ = conservative_positive_clip(q, w)
        b, _ = conservative_positive_clip(q, w, clip_fn=lambda x: jnp.maximum(x, 0.0))
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    def test_global_variant_passes_it_through(self):
        from legoesm.core.conservation import conservative_positive_clip_global
        # no net-negative column: the global step is a no-op, so the global
        # result must equal the column result WITH the smooth clip, and differ
        # from the hard-clip one (fails if clip_fn is not forwarded)
        q = jnp.array([[-2e-4, 5e-4, 3e-3, 1e-2], [1e-3, -1e-4, 2e-5, 4e-3]])
        w = jnp.array([0.1, 0.2, 0.3, 0.4])
        out = conservative_positive_clip_global(q, w, clip_fn=self._smooth)[0]
        col = conservative_positive_clip(q, w, clip_fn=self._smooth)[0]
        hard = conservative_positive_clip_global(q, w)[0]
        np.testing.assert_allclose(np.asarray(out), np.asarray(col), rtol=1e-13)
        assert float(jnp.max(jnp.abs(out - hard))) > 1e-6
        # with a net-negative column the global total is still exact
        q2 = q.at[0].set(jnp.array([-5e-3, 1e-4, 2e-4, -1e-3]))
        out2 = conservative_positive_clip_global(q2, w, clip_fn=self._smooth)[0]
        np.testing.assert_allclose(float(jnp.sum(out2 * w)),
                                   float(jnp.sum(q2 * w)), rtol=1e-13)
        assert float(out2.min()) >= 0.0

    def test_gradient_finite_through_the_smooth_rescale(self):
        q = jnp.array([[-2e-4, 5e-4, 3e-3, 1e-2]])
        w = jnp.array([0.1, 0.2, 0.3, 0.4])
        g = jax.grad(lambda x: jnp.sum(
            conservative_positive_clip(x, w, clip_fn=self._smooth)[0] ** 2))(q)
        assert bool(jnp.all(jnp.isfinite(g))) and float(jnp.abs(g).sum()) > 0

    def test_degenerate_tiny_column_keeps_its_water(self):
        # codex 2026-12-07: q=1e-22 all-positive columns kept clip_fn(q)~1e-37
        q = jnp.array([[1e-22], [1e-22]])
        w = jnp.array([1e5])
        out, _ = conservative_positive_clip(q, w, clip_fn=self._smooth)
        np.testing.assert_allclose(np.asarray(out), np.asarray(q), rtol=1e-13)


@pytest.mark.parametrize("first", [0, 1])
@pytest.mark.parametrize("name", ["conservative_positive_clip",
                                  "conservative_positive_clip_global"])
def test_nothing_to_clip_changes_nothing_when_sums_round_differently(
        name, first, monkeypatch):
    """A GPU rounds two sums of the same numbers differently.  Every other sum
    here comes out one part in 1e7 low: a clip that compares two totals then
    takes water from a column it did not have to touch (1.1e-8 of all salt per
    call, fp32, RTX 5090)."""
    q = jnp.asarray(np.random.default_rng(0).uniform(0.5, 35.0, (50, 8)), jnp.float32)
    w = jnp.asarray(np.random.default_rng(1).uniform(10.0, 900.0, (50, 8)), jnp.float32)
    total, calls = jnp.sum, itertools.count(first)
    monkeypatch.setattr(jnp, "sum", lambda *a, **k: total(*a, **k) * (
        1.0 - 1e-7 * (next(calls) % 2)))
    out, _ = getattr(conservation, name)(q, w)
    np.testing.assert_array_equal(out, q)
