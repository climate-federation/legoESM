"""SFNO-based Hydrostatic Primitive Equation Dynamical Core.

Provides a learned dynamical core for the hydrostatic primitive
equations on the sphere, using the Spherical Fourier Neural Operator
(SFNO). Operates on SpectralHydrostaticState using the Gaussian grid.

Two modes:
- **state_update**: SFNO directly predicts the next full state
- **hybrid_tendencies**: the SFNO's next-state prediction (a residual
  net: ``output = input + delta``) is converted to a finite-difference
  tendency ``(output - input) / dt_sfno`` and integrated with the
  configured RK scheme (requires ``residual_prediction=True``)

Supports post-hoc conservation corrections for dry air mass and
moisture, and optional physics coupling.

References
----------
- Bonev et al. (2023). Spherical Fourier Neural Operators. ICML.
- Watt-Meyer et al. (2023). ACE. arXiv:2310.02074.
"""

from __future__ import annotations

import math
from typing import NamedTuple, Callable

import jax
import jax.numpy as jnp

from legoesm.grids.gaussian import (
    GaussianGrid,
    sh_analysis,
    sh_synthesis,
)
from legoesm.grids.vertical import SigmaCoordinate
from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
    SpectralHydrostaticState,
    apply_spectral_filter_to_state,
    compute_spectral_filter,
)
from legoesm.ml.sfno import SFNO, SFNOConfig
from legoesm.core.normalization import (
    NormalizationStats,
    normalize,
    denormalize,
)
from legoesm.atmosphere.dynamics.neural.channel_packing import pack_pe_state, unpack_pe_output
from legoesm.core.conservation import conservative_positive_clip_global
from legoesm.grids.neural_conservation import (
    clip_humidity,
    correct_dry_air_mass,
)
from legoesm.timestepping.dispatch import dispatch_integrator
from legoesm.timestepping.integration import (
    refuse_unthreaded_stateful_physics,
)


class SFNOPrimitiveEquationConfig(NamedTuple):
    """Configuration for the SFNO primitive equation model.

    Attributes
    ----------
    sfno_config : SFNOConfig
        SFNO architecture configuration.
    mode : str
        "state_update" or "hybrid_tendencies".
    dt_sfno : float
        Time step for SFNO predictions [s].
    correct_mass : bool
        Apply dry air mass conservation correction.
    correct_moisture_budget : bool
        Apply moisture budget correction.  NOT YET WIRED — ``correct_moisture``
        exists in ``legoesm.grids.neural_conservation`` but ``_apply_conservation`` does
        not call it (moisture is a spectral tracer needing synthesis,
        correction and re-analysis).  Defaults to ``False`` so the config does
        not advertise a correction it does not perform.
    clip_q : bool
        Clamp negative specific humidity to zero after each state update
        (``legoesm.grids.neural_conservation.clip_humidity``), mirroring ACE2's
        corrector step 1 ("moisture, precipitation rate and radiative fluxes
        are all made to be positive by setting any negative values to zero",
        arXiv:2411.11268 §4.3). Acts on the grid-space ``q_v`` tracer, before
        the loss, so the optimizer never sees a state reachable only through
        negative moisture. No-op when the state carries no ``q_v``.

        On its own NOT water-conserving: zeroing a negative value ADDS water.
        Measured on the trained WB v9 checkpoint (2026-12-07, 4 seasons of
        2015, 5-day leads): +0.16..0.19 kg/m2/day global mean, ~6 % of
        evaporation. ``conserve_water_clip`` (default on) removes that source.
    conserve_water_clip : bool
        Make the clip water-conserving (user 2026-12-07; votes in the commit):
        each water tracer goes through
        ``core.conservation.conservative_positive_clip_global`` with the clip
        above as its positive part -- per column the positives are rescaled
        so the column integral of q dsigma p_s / g is unchanged, and the
        residual of net-negative columns is taken proportionally from all
        positive cells (Gaussian-weight area), so the global water total is
        exact. ``False`` reproduces the clip that the checkpoints trained
        before this date used.
    clip_q_width_kg_kg : float
        Width [kg/kg] of the C1 smoothing band of that clip
        (``clip_humidity(q, width_kg_kg=...)``, built on
        ``legoesm.core.smooth.positive_part_c1``). ``0.0`` is exactly the hard
        ``max(q, 0)``. Default ``1e-7`` for both sfno_full pipelines (user
        2026-11-09); KNOWN DIFFERENCE from the hard clip in
        ``clip_humidity``'s docstring (output at most ``4 w / 27`` below
        ``max(q, 0)`` inside ``0 < q < w``, never negative). With the smooth
        default the clamped cells near zero keep a non-zero gradient.
    spectral_filter_strength : float
        Exponential-filter value at the truncation limit ``n_max``, applied to
        the prognostic spectral fields once per macro step
        (``spectral_pe.compute_spectral_filter`` +
        ``apply_spectral_filter_to_state`` — the SAME pair the dycore rollout
        uses every step). ``0.0`` disables it.

        WHY THIS EXISTS: in ``state_update`` mode the network emits grid-space
        ``u, v`` and ``unpack_pe_output`` rebuilds vorticity/divergence from
        them by spectral differentiation, which multiplies each coefficient by
        ~n. With no damping anywhere in ``step()`` the small-scale end of that
        cascade grows without bound. Measured on a trained T63 checkpoint
        (2026-07-28, ``scripts/tmp/diag_sfno_full_rollout.py``): |u850|max
        33 -> 158 m/s by macro step 3 (18 h) -> 969 m/s at step 4 -> 1.3e4 at
        step 7, |vor|max rising ~x2.5/step from step 3, with T, q and z500
        leaving physical range only at steps 6-7 and global-mean p_s pinned
        exactly by the mass corrector until step 9 — i.e. the wind cascade is
        the source and everything else is downstream of it. First NaN at step
        12 (72 h). The dycore path never showed this because
        ``spectral_rollout`` filters every step.
    spectral_filter_order : int
        Order of that exponential filter (higher = sharper cutoff, less
        damping of resolved scales).
    filter_lnps : bool or None
        Whether that filter also smooths ln(p_s). Must be stated when the
        filter is on. The terrain is not smoothed, so smoothing ln(p_s)
        breaks its balance with the terrain; use ``False`` for new weights.
        Measured at T63 (strength 0.01, order 8) with a network fitted to
        6 h changes, 8 start dates of 2020: z500 error after one step 28.8 m
        with ``True`` (27.4 m of it one pattern common to all dates, ringing
        over mountains), 10.5 m with ``False``; T850, u850, q700 change by
        less than 1 %. ``True`` is for weights trained with it.
    change_scale : tuple of float or None
        ``None``: the network's output is the whole next state (de-normalised
        with ``norm_stats``). A tuple, one size per output channel in the
        units of the packed state: the output is the CHANGE over one step in
        these units, ``next = state + change_scale * output``, so a network
        that outputs zero leaves the state as it is. ``mode="state_update"``
        and ``sfno_config.residual_prediction=False`` only.
        Measured at T63, both forms fitted to the same 6 h pairs with 4,600
        updates (one run each), z500 error on 8 start dates of 2020, state |
        change: 25.2 | 18.3 m after a day, 114 | 76.7 m after five days.
    use_normalization : bool
        Whether to apply Z-score normalization.

    Note: channels are packed on the MODEL SIGMA LEVELS directly (see
    ``legoesm.atmosphere.dynamics.neural.channel_packing.pack_pe_state``); no sigma→pressure
    interpolation is performed.  A former ``pressure_levels`` field
    advertised WeatherBench2 levels that were never used — removed.
    """
    sfno_config: SFNOConfig = SFNOConfig(
        in_channels=54, out_channels=54, embed_dim=256, n_blocks=8
    )
    mode: str = "state_update"
    dt_sfno: float = 21600.0  # 6 hours default
    correct_mass: bool = True
    correct_moisture_budget: bool = False  # not yet wired in _apply_conservation
    clip_q: bool = False
    use_normalization: bool = False
    time_integrator: str = "ssp_rk3"
    # 0.0 = legacy (no damping). Callers that roll autoregressively MUST set
    # this; see the class docstring for the measured divergence it prevents.
    spectral_filter_strength: float = 0.0
    spectral_filter_order: int = 8
    # Number of PAST states fed alongside the current one. 0 = the historical
    # single-snapshot input (every existing arm); 1 = the U-Cast / GraphCast
    # convention of two inputs, which lets the network read a finite-difference
    # tendency instead of inferring d/dt from spatial structure alone.
    #
    # WHY IT IS HERE: measured 2026-08-08, the muonlr arm's z500 error is
    # 11.6 m after ONE 6-hour step and 20.5 m at 24 h, i.e. 57 % of the day-1
    # error is made in the first step, and that single step already costs 2.9x
    # GraphCast's entire 24 h forecast (4.06 m). The binding constraint is
    # single-step accuracy, not error accumulation.
    #
    # ``sfno_config.in_channels`` must be (1 + history_steps) x the packed
    # channel count; __init__ checks it rather than silently mis-slicing.
    history_steps: int = 0
    # Extra input channels appended AFTER the (normalised) packed state:
    # prescribed forcing the caller supplies already scaled to O(1) (the WB
    # sfno_full mode's seven ERA5 climatology surface fluxes). 0 = none
    # (every AIMIP arm). Inputs only: the output is still the packed state.
    n_forcing_channels: int = 0
    clip_q_width_kg_kg: float = 1.0e-7
    conserve_water_clip: bool = True
    filter_lnps: bool | None = None
    change_scale: tuple | None = None


def check_state_update_dt(dt: float, dt_sfno: float) -> None:
    """Refuse a caller ``dt`` that disagrees with ``dt_sfno``.

    In state_update mode the network advances the state by exactly
    ``dt_sfno`` regardless of ``dt``; silently accepting a different ``dt``
    desynchronises the caller's clock from the model state (and, in
    ``step_with_physics``, applies physics over ``dt`` while the dynamics
    jumped ``dt_sfno``).  Shared by the SFNO primitive-equation and
    shallow-water models.

    ``dt`` must be a STATIC Python number on this path (it selects a
    fixed macro step; it is not integrable).  A traced ``dt`` (e.g.
    ``jax.jit`` over ``step`` with a jnp-scalar dt) is converted to a
    clear contract error here instead of an opaque
    ``TracerBoolConversionError`` downstream.
    """
    try:
        dt_val = float(dt)
    except TypeError as e:
        raise ValueError(
            "mode='state_update' requires a STATIC Python-float dt "
            "(the network advances the fixed macro step dt_sfno; dt "
            "cannot be traced). Mark dt static under jit, or call "
            "step() outside jit."
        ) from e
    if abs(dt_val - dt_sfno) > 1e-6 * dt_sfno:
        raise ValueError(
            f"mode='state_update' advances the state by exactly "
            f"dt_sfno={dt_sfno} s per call; got dt={dt_val}. "
            f"Pass dt=dt_sfno (or set config.dt_sfno to the desired "
            f"macro step)."
        )


class SFNOPrimitiveEquationModel:
    """SFNO-based hydrostatic primitive equation model.

    Parameters
    ----------
    grid : GaussianGrid
        Gaussian grid with precomputed SH transform matrices.
    sigma_coord : SigmaCoordinate
        Vertical sigma coordinate.
    config : SFNOPrimitiveEquationConfig, optional
        Model configuration.
    sfno_model : SFNO, optional
        Pre-trained SFNO model. If None, randomly initialized.
    norm_stats : NormalizationStats, optional
        Normalization statistics.
    key : jax.random.PRNGKey, optional
        Random key for initialization.
    """

    def __init__(
        self,
        grid: GaussianGrid,
        sigma_coord: SigmaCoordinate,
        config: SFNOPrimitiveEquationConfig | None = None,
        sfno_model: SFNO | None = None,
        norm_stats: NormalizationStats | None = None,
        *,
        key: jax.Array | None = None,
    ):
        self.config = config or SFNOPrimitiveEquationConfig()
        self.grid = grid
        self.sigma_coord = sigma_coord
        self.norm_stats = norm_stats

        # Precompute the post-step exponential filter (pure function of the
        # static grid) so ``step`` is a cheap pointwise multiply rather than a
        # per-step filter build. Once per WRAPPER construction — training
        # rebuilds the wrapper inside the JIT trace, so this is once per trace,
        # not once per scan iteration. ``None`` = disabled.
        # History input: refuse a config whose in_channels does not match the
        # declared history, rather than mis-slicing a packed tensor silently.
        # ``PE3DChannelSpec`` is 4*nlev+2, so the check is exact.
        _hist = int(self.config.history_steps)
        if _hist < 0:
            raise ValueError(
                f"history_steps must be >= 0, got {_hist!r} (0 = the "
                "single-snapshot input; 1 = U-Cast/GraphCast's two inputs)."
            )
        _n_force = int(self.config.n_forcing_channels)
        if _n_force < 0:
            raise ValueError(
                f"n_forcing_channels must be >= 0, got {_n_force!r}.")
        if _hist or _n_force:
            _n_state = 4 * sigma_coord.n_levels + 2
            _want = _n_state * (1 + _hist) + _n_force
            _have = int(self.config.sfno_config.in_channels)
            if _have != _want:
                raise ValueError(
                    f"history_steps={_hist}, n_forcing_channels={_n_force} "
                    f"need sfno_config.in_channels={_want} ({1 + _hist} x "
                    f"{_n_state} packed channels + {_n_force}), got "
                    f"{_have}. A mismatched width would either fail deep inside "
                    "the network or silently read the wrong channels."
                )

        # Output: the full packed state, or all of it but the last channel
        # (phis, which unpack_pe_output never reads in state_update mode).
        _n_out = int(self.config.sfno_config.out_channels)
        _n_full = 4 * sigma_coord.n_levels + 2
        if _n_out not in (_n_full, _n_full - 1):
            raise ValueError(
                f"sfno_config.out_channels={_n_out} must be {_n_full} (packed "
                f"state) or {_n_full - 1} (without the unread phis channel).")
        if _n_out != _n_full and self.config.mode != "state_update":
            raise ValueError("an output without the phis channel is only "
                             "supported in mode='state_update'.")

        _change = self.config.change_scale
        if _change is not None:
            if (self.config.mode != "state_update"
                    or self.config.sfno_config.residual_prediction):
                raise ValueError(
                    "change_scale adds the state to the output itself: it needs "
                    "mode='state_update' and residual_prediction=False.")
            if len(_change) != _n_out or not all(
                    math.isfinite(c) and c > 0.0 for c in _change):
                raise ValueError(
                    f"change_scale must hold {_n_out} positive finite sizes, one "
                    f"per output channel; got {_change!r}.")

        if not 0.0 <= self.config.spectral_filter_strength < 1.0:
            raise ValueError(
                "spectral_filter_strength is the filter VALUE at n_max and "
                "must lie in [0, 1); 0 disables the filter. Got "
                f"{self.config.spectral_filter_strength!r}."
            )
        if self.config.spectral_filter_order < 1:
            raise ValueError(
                "spectral_filter_order is the exponent in exp(-a (n/n_max)^p) "
                f"and must be >= 1; got {self.config.spectral_filter_order!r}."
            )
        if (self.config.spectral_filter_strength > 0.0
                and not isinstance(self.config.filter_lnps, bool)):
            raise ValueError(
                "the post-step spectral filter is on, so filter_lnps must be "
                "stated: False (the terrain is not filtered either) or True "
                "(only for weights trained with ln(p_s) filtered, as all were "
                "before this field). Got "
                f"{self.config.filter_lnps!r}. Deck keys: "
                "sfno_full.filter_lnps (WeatherBench), sfno_filter_lnps (AIMIP)."
            )
        self._spectral_filter = (
            compute_spectral_filter(
                grid.ls, grid.n_max,
                order=self.config.spectral_filter_order,
                cutoff_fraction=self.config.spectral_filter_strength,
            )
            if self.config.spectral_filter_strength > 0.0
            else None
        )

        # Z-score denormalisation (``y*std + mean``) inverts a *state*
        # normalisation, so it is only meaningful when the network output is a
        # state.  In hybrid_tendencies mode the output is read as a tendency;
        # denormalising it with state-level stats would add the state mean to a
        # d/dt (a zero output would map to ``mean``).  That needs separate
        # tendency-output statistics which are not wired here, so reject the
        # combination rather than silently corrupt the tendency.
        if self.config.mode == "hybrid_tendencies" and self.config.use_normalization:
            raise NotImplementedError(
                "use_normalization=True is not supported with "
                "mode='hybrid_tendencies': denormalising the network output "
                "with state-level NormalizationStats would add the state mean "
                "to a tendency. Use mode='state_update', or supply dedicated "
                "tendency-output stats (not yet wired)."
            )

        # hybrid_tendencies reads the SFNO as a next-state predictor and
        # forms the finite-difference tendency (output - input)/dt_sfno
        # (see ``_sfno_tendency``).  That is only well-defined for a
        # residual net (``output = input + delta`` by construction).  With
        # ``residual_prediction=False`` the raw decoder output has no
        # defined scale/semantics (state vs tendency depends entirely on
        # the training loss), so refuse loudly rather than integrate
        # garbage.
        if (self.config.mode == "hybrid_tendencies"
                and not self.config.sfno_config.residual_prediction):
            raise ValueError(
                "mode='hybrid_tendencies' requires "
                "sfno_config.residual_prediction=True: the hybrid path "
                "converts the residual net's next-state prediction to a "
                "tendency via (output - input)/dt_sfno. With "
                "residual_prediction=False the raw decoder output has no "
                "defined scale. Use mode='state_update' for non-residual "
                "state-predicting networks."
            )

        # Mirror the U-Cast PE bridge guard: refuse loudly rather than silently
        # ignore a requested correction that is not wired.
        #
        # ``clip_q`` IS wired now (see ``step``). The old guard also refused it
        # on the grounds that "moisture is a spectral tracer needing synthesis,
        # correction and re-analysis" — that reason does not hold for the
        # clamp: ``SpectralHydrostaticState.tracers`` are GRID-space fields
        # (n_lat, n_lon, nlev), so ``clip_humidity`` is a pointwise maximum with
        # no SH round-trip and therefore no Gibbs ringing. It does still hold
        # for ``correct_moisture_budget``, which needs a column-integrated
        # E - P budget this state carries no precipitation/evaporation channel
        # for; that one stays refused.
        if self.config.correct_moisture_budget:
            raise NotImplementedError(
                "correct_moisture_budget is not yet wired in the SFNO PE "
                "bridge: it needs the column-integrated E - P budget "
                "(ACE2 arXiv:2411.11268 eq. 2), and SpectralHydrostaticState "
                "carries no precipitation or evaporation channel. Leave it "
                "False; correct_mass, clip_q and the post-step spectral "
                "filter are applied."
            )
        # ``use_normalization`` without stats would silently skip (de)normalisation
        # (see ``_step_state_update`` / ``_sfno_tendency``), so a normalised
        # checkpoint could run on raw PE channels and emit wrongly-scaled states.
        # Require the stats up front.
        if self.config.use_normalization and self.norm_stats is None:
            raise ValueError(
                "use_normalization=True requires norm_stats; got None. Pass "
                "NormalizationStats or set use_normalization=False."
            )

        # dt_sfno is the network's trained macro step: state_update jumps
        # by exactly this, hybrid divides by it — zero/negative is
        # meaningless in both modes and would divide-by-zero in hybrid.
        if not self.config.dt_sfno > 0.0:
            raise ValueError(
                f"config.dt_sfno must be positive (trained macro step in "
                f"seconds); got {self.config.dt_sfno!r}."
            )

        if sfno_model is not None:
            # The config-derived guards above (hybrid residual contract,
            # normalization) only protect the model if the supplied network
            # actually matches ``config.sfno_config``.  Validate it so e.g.
            # a NON-residual network cannot be slipped under a residual
            # hybrid config — ``(y - x)/dt_sfno`` would then divide raw
            # decoder output with undefined scale (mirrors the U-Cast
            # bridge guard).
            net_cfg = getattr(sfno_model, "config", None)
            if net_cfg is None:
                raise ValueError(
                    "Supplied sfno_model exposes no .config attribute; the "
                    "SFNO PE bridge needs it to validate the architecture "
                    "contract (residual_prediction, channels). Pass a "
                    "legoesm.ml.sfno.SFNO (or a module carrying an "
                    "SFNOConfig as .config)."
                )
            if net_cfg != self.config.sfno_config:
                raise ValueError(
                    "Supplied sfno_model.config does not match "
                    "config.sfno_config; the architecture/contract guards "
                    "(residual_prediction, channels) would not apply to "
                    f"the actual network.\n  model:  {net_cfg}\n"
                    f"  config: {self.config.sfno_config}"
                )
            # Equal configs do NOT prove grid compatibility: the spectral
            # conv weights are sized (n_sh, ...) by the CONSTRUCTION grid.
            # A T5-trained net under a T8 wrapper passes the config check
            # and then fails deep in sh_analysis — check n_sh up front.
            _blocks = getattr(sfno_model, "blocks", None)
            if _blocks:
                _net_n_sh = getattr(
                    getattr(_blocks[0], "spectral_conv", None), "n_sh", None,
                )
                if _net_n_sh is not None and _net_n_sh != grid.n_sh:
                    raise ValueError(
                        f"Supplied sfno_model was built for n_sh="
                        f"{_net_n_sh} but this wrapper's grid has n_sh="
                        f"{grid.n_sh} (different spectral truncation). "
                        f"Rebuild or load the network on the same grid."
                    )
            self.sfno = sfno_model
        else:
            if key is None:
                key = jax.random.PRNGKey(0)
            self.sfno = SFNO(
                config=self.config.sfno_config,
                grid=grid,
                key=key,
            )

    def step(
        self,
        state: SpectralHydrostaticState,
        dt: float,
        *,
        key: jax.Array | None = None,
        prev_states: tuple[SpectralHydrostaticState, ...] = (),
        forcing_channels: jnp.ndarray | None = None,
    ) -> SpectralHydrostaticState:
        """Advance one time step.

        Parameters
        ----------
        state : SpectralHydrostaticState
            Current state.
        dt : float
            Time step [s].  In ``state_update`` mode this MUST equal
            ``config.dt_sfno`` (the network's trained macro step).
        prev_states : tuple of SpectralHydrostaticState, optional
            Past states, OLDEST FIRST, exactly ``config.history_steps`` of
            them. Empty (default) is the historical single-snapshot input.
            ``state_update`` mode only.
        forcing_channels : array (n_lat, n_lon, n_forcing_channels), optional
            Prescribed inputs for THIS step, already scaled; required exactly
            when ``config.n_forcing_channels > 0``. ``state_update`` only.
        key : jax.random.PRNGKey, optional
            MC-Dropout key for ``state_update`` mode.  ``None`` (default) is
            the deterministic step.  A stochastic ROLLOUT wants a FRESH key per
            macro step — reusing one key freezes the same dropout mask for the
            whole trajectory, which under-disperses the ensemble.  Rejected in
            ``hybrid_tendencies`` mode, where the network is used as a
            deterministic tendency operator inside an RK integrator (a
            per-stage random mask would make the integrator inconsistent).

        Returns
        -------
        SpectralHydrostaticState
            Advanced state.
        """
        if self.config.mode == "state_update":
            check_state_update_dt(dt, self.config.dt_sfno)
            new_state = self._step_state_update(
                state, key=key, prev_states=prev_states,
                forcing_channels=forcing_channels)
        elif self.config.mode == "hybrid_tendencies":
            if forcing_channels is not None or self.config.n_forcing_channels:
                raise ValueError(
                    "forcing channels are only supported in mode='state_update'.")
            if prev_states:
                raise ValueError(
                    "step(prev_states=...) is only supported in "
                    "mode='state_update'. hybrid_tendencies evaluates the "
                    "network at RK STAGE states, which have no history — "
                    "silently reusing the macro-step history at every stage "
                    "would make the integrator inconsistent."
                )
            if key is not None:
                raise ValueError(
                    "step(key=...) is only supported in mode='state_update'; "
                    "the hybrid_tendencies path integrates the network as a "
                    "deterministic tendency operator."
                )
            new_state = self._step_hybrid(state, dt)
        else:
            raise ValueError(
                f"Unknown mode: {self.config.mode!r}. "
                f"Choose 'state_update' or 'hybrid_tendencies'."
            )

        return self._apply_postprocess(new_state, state)

    def step_with_physics(
        self,
        state: SpectralHydrostaticState,
        dt: float,
        physics_fn: Callable,
    ) -> SpectralHydrostaticState:
        """Advance one step with physics coupling.

        In hybrid mode, physics tendencies are added to SFNO tendencies
        before SSP-RK3 integration. In state_update mode, physics
        tendencies are applied additively after the SFNO state update.

        Parameters
        ----------
        state : SpectralHydrostaticState
            Current state.
        dt : float
            Time step [s].
        physics_fn : callable
            Physics function: (state, grid, sigma_coord) → tendencies.

        Returns
        -------
        SpectralHydrostaticState
        """
        # SFNO PE has no PhysicsState carry slot — refuse a stateful
        # ``make_physics`` fn (tagged _requires_phys_state) rather than
        # silently reseed its prognostic fields every step (#405/#413).
        refuse_unthreaded_stateful_physics(
            physics_fn, None, where="SFNO PE step_with_physics()")
        if self.config.mode == "hybrid_tendencies":
            def combined_tendency(s):
                sfno_tend = self._sfno_tendency(s)
                _phys_result = physics_fn(s, self.grid, self.sigma_coord)
                phys_tend = _phys_result[0] if type(_phys_result) is tuple else _phys_result
                return jax.tree.map(
                    lambda a, b: a + b, sfno_tend, phys_tend
                )
            new_state = dispatch_integrator(state, combined_tendency, dt, self.config.time_integrator)
        elif self.config.mode == "state_update":
            # State update mode: SFNO prediction + physics tendencies
            # (same dt contract as step(); guard AFTER the carry-contract
            # refusal above so stateful-physics misuse stays the first,
            # more specific error).
            check_state_update_dt(dt, self.config.dt_sfno)
            new_state = self._step_state_update(state)
            _phys_result = physics_fn(state, self.grid, self.sigma_coord)
            phys_tend = _phys_result[0] if type(_phys_result) is tuple else _phys_result
            new_state = jax.tree.map(
                lambda s, t: s + dt * t, new_state, phys_tend
            )
        else:
            # Mirror step(): unknown mode raises, never silently runs
            # state_update (dispatch hardening).
            raise ValueError(
                f"Unknown mode: {self.config.mode!r}. "
                f"Choose 'state_update' or 'hybrid_tendencies'."
            )

        # SAME postprocessing as the uncoupled step: an unfiltered coupled
        # rollout diverges exactly like the uncoupled one did.
        return self._apply_postprocess(new_state, state)

    def _apply_postprocess(
        self,
        new_state: SpectralHydrostaticState,
        old_state: SpectralHydrostaticState,
    ) -> SpectralHydrostaticState:
        """Damping + conservation + positivity, in the ONE correct order.

        Shared by :meth:`step` and :meth:`step_with_physics` so a coupled route
        cannot silently keep the divergent legacy behaviour — that split is how
        the physics path was left unguarded when the filter was first added
        (codex review, 2026-07-28).

        ORDER IS LOAD-BEARING — filter, THEN correct_mass, THEN clip:

        * The filter must not be the last thing to touch ``lnps_hat``. It leaves
          the n=0 coefficient at 1.0, so it preserves the global mean of
          ``ln(p_s)`` — but the conserved quantity is the mean of
          ``p_s = exp(lnps)``, and those are not the same functional. Changing
          the spread of ``lnps`` therefore moves ``<exp(lnps)>`` and re-breaks
          the correction (measured on the T8 unit fixture: ``<p_s>`` 1.0e5 ->
          1.79e6 Pa in one step with the order reversed). Note this is a
          "generally will", not an identity: for spatially uniform ``lnps`` the
          filter is a no-op and the mean is untouched.
        * The moisture clamp acts only on grid-space tracers, so it commutes
          with both, and is placed last so nothing can reintroduce a negative.
        """
        if self._spectral_filter is not None:
            new_state = apply_spectral_filter_to_state(
                new_state, self._spectral_filter,
                filter_lnps=self.config.filter_lnps)

        if self.config.correct_mass:
            new_state = self._apply_conservation(new_state, old_state)

        if self.config.clip_q and new_state.tracers:
            _w = float(self.config.clip_q_width_kg_kg)

            def _clip(q):
                return clip_humidity(q, width_kg_kg=_w)

            if self.config.conserve_water_clip:
                # Tracers are (n_lat, n_lon, nlev): layer mass dsigma * p_s
                # (g cancels), area = Gaussian latitude weights per column.
                _ps = jnp.exp(sh_synthesis(self.grid, new_state.lnps_hat.data))
                _wgt = (_ps[..., None]
                        * jnp.asarray(self.sigma_coord.dsigma)[None, None, :])
                _area = jnp.broadcast_to(
                    jnp.asarray(self.grid.weights)[:, None], _ps.shape)

                def _fix(q):
                    return conservative_positive_clip_global(
                        q, _wgt.astype(q.dtype), area=_area,
                        clip_fn=_clip)[0]
            else:
                _fix = _clip
            new_state = new_state._replace(
                tracers={
                    name: (
                        t.replace(data=_fix(t.data))
                        if hasattr(t, "replace")
                        else _fix(t)
                    )
                    if name.startswith("q") else t
                    for name, t in new_state.tracers.items()
                }
            )
        return new_state

    def ensemble_step(
        self,
        state: SpectralHydrostaticState,
        key: jax.Array,
        n_members: int,
    ) -> SpectralHydrostaticState:
        """Advance one macro step as an MC-Dropout ensemble.

        Runs ``n_members`` forward passes with **active** dropout (distinct
        per-member keys), batched with ``jax.vmap``, and returns a state whose
        leaves carry a leading ``n_members`` axis.  This is the U-Cast
        stochasticity mechanism (arXiv:2604.09041) on the SFNO backbone: one
        trained network, an unlimited number of members, no diffusion sampler
        and no extra training runs.  Pair with ``area_weighted_afcrps`` for
        probabilistic training/scoring.

        Requires ``sfno_config.dropout > 0`` — with p=0 every member is the
        same deterministic forecast and CRPS collapses to the MAE, which is a
        silently-useless ensemble rather than an error, so it is refused.

        Each member is post-processed through the SAME
        :meth:`_apply_postprocess` chain (filter → mass → clip) as
        :meth:`step`; skipping it would let the members diverge exactly the
        way the unfiltered deterministic rollout did.
        """
        if self.config.mode != "state_update":
            raise ValueError(
                f"ensemble_step requires mode='state_update', got "
                f"{self.config.mode!r}."
            )
        if float(self.config.sfno_config.dropout) <= 0.0:
            raise ValueError(
                "ensemble_step needs sfno_config.dropout > 0 — MC-Dropout is "
                "the only stochasticity source, so at p=0 every member is "
                "identical and the CRPS degenerates to the MAE."
            )
        if self.config.n_forcing_channels:
            raise ValueError("ensemble_step does not take forcing channels.")
        member_keys = jax.random.split(key, n_members)

        def one_member(member_key):
            new_state = self._step_state_update(state, key=member_key)
            return self._apply_postprocess(new_state, state)

        return jax.vmap(one_member)(member_keys)

    def _step_state_update(
        self,
        state: SpectralHydrostaticState,
        key: jax.Array | None = None,
        prev_states: tuple[SpectralHydrostaticState, ...] = (),
        forcing_channels: jnp.ndarray | None = None,
    ) -> SpectralHydrostaticState:
        """Direct state update: SFNO(state_t) → state_{t+1}.

        ``key`` is forwarded to the network's dropout: ``None`` → deterministic
        (inference dropout); a key → one MC-Dropout sample.

        ``prev_states`` is the history, OLDEST FIRST, and must hold exactly
        ``config.history_steps`` entries. Each is packed with the SAME
        ``pack_pe_state`` and normalised with the SAME per-channel statistics as
        the current state. The CURRENT state occupies the FIRST channel block
        and the history follows it, because SFNO's residual skip adds
        ``x_in[..., :out_channels]``; putting the past first would make a
        residual net predict from a 6 h-stale baseline. Sharing the statistics is
        deliberate: the two halves are the same physical variables at different
        times, so one set of moments keeps them on a common scale and a finite
        difference between corresponding channels stays meaningful.
        """
        if len(prev_states) != int(self.config.history_steps):
            raise ValueError(
                f"history_steps={self.config.history_steps} requires that many "
                f"prev_states (oldest first), got {len(prev_states)}."
            )
        x = now = pack_pe_state(state, self.grid, self.sigma_coord)
        if prev_states:
            # CURRENT STATE FIRST, history after — the order is load-bearing,
            # not cosmetic. SFNO's ACE-style residual skip adds
            # ``x_in[..., :out_channels]`` (ml/sfno.py), i.e. the FIRST
            # out_channels block of the input. With the past packed first a
            # residual state-update network would predict
            # ``past_state + correction`` instead of ``current + correction`` —
            # a 6 h-stale baseline, silently, on the default configuration
            # (``residual_prediction`` defaults True). Chronological order would
            # read better; correctness wins.
            x = jnp.concatenate(
                [x] + [pack_pe_state(p, self.grid, self.sigma_coord)
                       for p in prev_states],
                axis=-1,
            )
        x = x.astype(jnp.float32)

        # ``norm_stats`` is guaranteed present when use_normalization=True
        # (validated in __init__), so this never silently skips. With history
        # the stats are TILED, not recomputed: same variables, same scale.
        if self.config.use_normalization:
            stats = self.norm_stats
            if prev_states:
                stats = jax.tree.map(
                    lambda a: jnp.concatenate([a] * (1 + len(prev_states)),
                                              axis=-1),
                    stats,
                )
            x = normalize(x, stats)

        # Prescribed forcing rides AFTER the normalised state (never
        # z-scored: the caller scales it). Refused when the config and the
        # call disagree, rather than silently dropping or mis-slicing it.
        _n_force = int(self.config.n_forcing_channels)
        if (forcing_channels is None) != (_n_force == 0):
            raise ValueError(
                f"n_forcing_channels={_n_force} but forcing_channels "
                f"{'missing' if forcing_channels is None else 'given'}.")
        if _n_force:
            if forcing_channels.shape != x.shape[:-1] + (_n_force,):
                raise ValueError(
                    f"forcing_channels shape {forcing_channels.shape} != "
                    f"{x.shape[:-1] + (_n_force,)}.")
            x = jnp.concatenate(
                [x, forcing_channels.astype(x.dtype)], axis=-1)

        y = self.sfno(x, self.grid, key=key)

        if self.config.change_scale is not None:
            y = now[..., :y.shape[-1]] + y * jnp.asarray(
                self.config.change_scale, now.dtype)
        elif self.config.use_normalization:
            # The output may omit the last (phis) channel: its stats are the
            # first out_channels of the packed-state stats.
            n_out = y.shape[-1]
            y = denormalize(y, jax.tree.map(lambda a: a[..., :n_out],
                                            self.norm_stats))

        return unpack_pe_output(y, state, self.grid, mode="state_update")

    def _step_hybrid(
        self,
        state: SpectralHydrostaticState,
        dt: float,
    ) -> SpectralHydrostaticState:
        """Hybrid mode: SFNO tendencies + configurable RK integrator."""
        return dispatch_integrator(state, self._sfno_tendency, dt, self.config.time_integrator)

    def _sfno_tendency(
        self,
        state: SpectralHydrostaticState,
    ) -> SpectralHydrostaticState:
        """Compute SFNO-derived tendencies.

        The SFNO is a next-state predictor (``residual_prediction=True``
        enforced in ``__init__``: ``y = x + delta``), NOT a per-second
        tendency net, so the tendency is the finite difference
        ``(y - x) / dt_sfno`` in packed-channel space.  Reading ``y``
        directly as a tendency (the previous behaviour) integrated an
        O(state)-sized field as a d/dt — wrong by a factor ~dt_sfno.
        Pure array ops; differentiable through both ``y`` and ``x``.

        Normalization is rejected for this mode in ``__init__``, so
        ``x`` here is exactly the tensor the network consumed.
        """
        x = pack_pe_state(state, self.grid, self.sigma_coord)
        x = x.astype(jnp.float32)

        y = self.sfno(x, self.grid)

        tend = (y - x) / self.config.dt_sfno

        return unpack_pe_output(tend, state, self.grid, mode="tendencies")

    def _apply_conservation(
        self,
        new_state: SpectralHydrostaticState,
        old_state: SpectralHydrostaticState,
    ) -> SpectralHydrostaticState:
        """Global dry-air-mass correction (grid space, then back to spectral).

        Scope note (kept accurate — an earlier version of this docstring said
        humidity clipping was unwired and that moisture is a spectral tracer;
        both were wrong): ``clip_q`` IS wired, in :meth:`_apply_postprocess`,
        and tracers are GRID-space fields so the clamp needs no SH round-trip.
        ``correct_moisture_budget`` remains unimplemented — it needs the
        column-integrated E - P budget and this state carries no
        precipitation/evaporation channel — and the constructor refuses it.

        CAVEAT on the ``max(p_s, 1.0)`` floor below: it is lossy. Once the
        prediction drives p_s negative somewhere, clamping breaks the very
        conservation this function just imposed. It only fires in the diverged
        regime the post-step spectral filter exists to prevent, so it is left
        as a loud-but-unrepaired edge rather than silently rescaled.
        """
        if not self.config.correct_mass:
            return new_state

        grid = self.grid

        # Get surface pressure from lnps
        lnps_new = sh_synthesis(grid, new_state.lnps_hat.data)
        lnps_old = sh_synthesis(grid, old_state.lnps_hat.data)
        p_s_new = jnp.exp(lnps_new)
        p_s_old = jnp.exp(lnps_old)

        p_s_new = correct_dry_air_mass(p_s_new, p_s_old, grid)
        lnps_new = jnp.log(jnp.maximum(p_s_new, 1.0))
        lnps_hat = sh_analysis(grid, lnps_new.astype(jnp.float64))
        new_state = new_state._replace(
            lnps_hat=new_state.lnps_hat.replace(data=lnps_hat)
        )

        return new_state

    def integrate(
        self,
        state: SpectralHydrostaticState,
        duration: float,
        dt: float,
        save_every: int = 1,
        physics_fn: Callable | None = None,
    ) -> tuple[SpectralHydrostaticState, list]:
        """Integrate forward for a given duration.

        Parameters
        ----------
        state : SpectralHydrostaticState
            Initial state.
        duration : float
            Total integration time [s].
        dt : float
            Time step [s].
        save_every : int
            Save state every N steps.
        physics_fn : callable, optional
            Physics function for coupled integration.

        Returns
        -------
        (final_state, trajectory)
        """
        n_steps = int(duration / dt)
        trajectory = [state]
        for i in range(n_steps):
            if physics_fn is not None:
                state = self.step_with_physics(state, dt, physics_fn)
            else:
                state = self.step(state, dt)
            if (i + 1) % save_every == 0:
                trajectory.append(state)
        return state, trajectory
