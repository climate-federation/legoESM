"""Microphysics output containers.

HydrometeorState holds the prognostic hydrometeor fields passed to backends.
MicrophysicsOutput is the common interface returned by all backends.

All backends accept and return the same containers so that integration
code can be backend-agnostic.
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp

from legoesm.core.smooth import smoothstep_quintic, validate_smoothing_width

# --- sub-step counting (numerics, not physics) ---
# Ceiling of the CFL a required-sub-step count is derived from: the count
# is cast to int32, and a non-finite or absurd fall speed must report a
# saturated integer rather than overflow or a quiet 1.
_CFL_COUNT_CEILING = 2.0 ** 30
# Largest amount [kg/kg] that may count as a trace in the sub-step count: MG2's
# icsmall, below which rain and snow take no part in its collection processes
# (micro_mg_utils.F90:160).
_COUNT_TRACE_MAX = 1.0e-8
# Sub-steps run per early-exit check; loop-structure only (answers do not
# depend on it).
_SED_CHUNK = 8


class HydrometeorState(NamedTuple):
    """Hydrometeor state for backends. All fields shape (ncol, nlev).

    **Number-concentration conventions** are NOT uniform across species
    — different schemes inherit different SB / Morrison / Thompson
    historical conventions:

    * ``N_c`` (cloud droplets) — **per-volume** ``[1/m³]``.  The
      Seifert-Beheng autoconversion ``x_c = q_c · ρ / N_c`` depends
      on this so the result is in ``[kg]`` (mean droplet mass)
      comparable to ``x_star = 2.6e-10 kg``.  Default
      ``Nc_0 = 1e8 /m³`` is the maritime SB value.
    * ``N_r`` (rain drops) — **per-volume** ``[1/m³]``.  The
      self-collection ``-k_sc · N_r · q_r · ρ`` and breakup-diameter
      ``D = (q_r · ρ / N_r / (π/6 · ρ_w))^(1/3)`` both rely on the
      per-volume form (D in ``[m]``).
    * ``N_i`` (ice crystals) — **per-mass** ``[1/kg]``.  Cooper (1986)
      nucleation ``N_target = N_i0 · exp(…) / ρ`` divides the
      per-volume Cooper expression by ρ to obtain a per-mass
      concentration (``N_i0 = 5e3 /m³`` from the Cooper fit, but the
      stored ``N_i`` is per-mass).

    Mixing the two conventions in the same NamedTuple is a known
    historical artifact (audit Codex cycle 2) — each formula was
    written for the convention native to its scheme of origin.
    Converting either at the boundary would change the numerics; the
    docstring drift was the actionable fix.
    """
    q_c: jax.Array    # cloud water [kg/kg]
    q_r: jax.Array    # rain water [kg/kg]
    q_i: jax.Array    # cloud ice [kg/kg]
    q_s: jax.Array    # snow [kg/kg]
    q_g: jax.Array    # graupel [kg/kg]
    N_c: jax.Array    # cloud droplet number [1/m³] (Seifert-Beheng per-volume)
    N_r: jax.Array    # rain drop number     [1/m³] (Seifert-Beheng per-volume)
    N_i: jax.Array    # ice crystal number   [1/kg] (Morrison/Thompson per-mass)
    # Optional prognostic SNOW number [1/kg] (per-mass, like N_i / SAM NS3D).
    # ``None`` ⇒ single-moment snow (bulk fall speed, no snow PSD); an array
    # ⇒ double-moment snow (PSD slope LAMS=(π·ρ_sn·N_s/q_s)^⅓, PSD fall speed).
    # Carried in tracer slot [9] by the plane CRM when allocated with ≥10 slots.
    N_s: jax.Array | None = None
    # Optional prognostic GRAUPEL number [1/kg] (per-mass, like N_s / SAM NG3D).
    # ``None`` ⇒ single-moment graupel (fixed intercept N0G, LAMG=(π·ρ_g·N0G/
    # (ρ·q_g))^¼); an array ⇒ double-moment graupel (LAMG=(π·ρ_g·N_g/q_g)^⅓).
    # Carried in tracer slot [10] by the plane CRM when allocated with ≥11 slots.
    N_g: jax.Array | None = None
    q_h: jax.Array | None = None    # hail [kg/kg]
    N_h: jax.Array | None = None    # hail number [1/kg]
    qgl: jax.Array | None = None    # liquid subset of q_g [kg/kg]
    qhl: jax.Array | None = None    # liquid subset of q_h [kg/kg]
    # WRF aerosol-aware Thompson: aerosol numbers per kg of MOIST air (as N_i)
    nwfa: jax.Array | None = None   # water-friendly aerosols [1/kg]
    nifa: jax.Array | None = None   # ice-friendly aerosols [1/kg]


class MicrophysicsOutput(NamedTuple):
    """Backend-agnostic output. All (ncol, nlev) except precipitation (ncol,).

    Number tendencies match the per-species convention of
    ``HydrometeorState`` — see that class's docstring for the
    cloud-vs-rain (per-volume) vs ice (per-mass) split.
    """
    dT_dt: jax.Array          # latent heating [K/s]
    dq_v_dt: jax.Array        # vapor tendency [kg/kg/s]
    dq_c_dt: jax.Array        # cloud water tendency
    dq_r_dt: jax.Array        # rain tendency
    dq_i_dt: jax.Array        # ice tendency
    dq_s_dt: jax.Array        # snow tendency
    dq_g_dt: jax.Array        # graupel tendency
    dN_c_dt: jax.Array        # cloud number tendency [1/(m³·s)] per-volume
    dN_r_dt: jax.Array        # rain number tendency  [1/(m³·s)] per-volume
    dN_i_dt: jax.Array        # ice number tendency   [1/(kg·s)] per-mass
    precipitation: jax.Array  # surface precip [kg/m^2/s]
    # Optional SNOW number tendency [1/(kg·s)] per-mass; None for single-moment
    # snow (matches HydrometeorState.N_s). Written to tracer slot [9].
    dN_s_dt: jax.Array | None = None
    # Optional GRAUPEL number tendency [1/(kg·s)] per-mass; None for single-
    # moment graupel (matches HydrometeorState.N_g). Written to tracer slot [10].
    dN_g_dt: jax.Array | None = None
    # Optional: the POSITIVE saturation-adjustment condensation rate
    # [kg/kg/s, >= 0] — the part of the scheme's vapour sink that becomes cloud
    # water (distinct from the net ``dq_c_dt``, which also carries autoconversion
    # / accretion sinks).  The coupled pipeline's JOINT vapour donor clamp needs
    # this isolated condensation to scale it consistently against the
    # convective vapour sink (both draw the same pre-physics q_v).  ``None`` for
    # schemes that do not expose it (the joint clamp then skips the micro term).
    dq_v_to_qc_dt: jax.Array | None = None
    # Optional: the APPLIED (post-donor-clamp) cloud-water budget terms,
    # [kg/kg/s], as a plain dict keyed by process name.  Populated only when
    # ``MorrisonConfig.publish_qc_budget`` is set, which is a STATIC Python
    # branch, so the default graph is untouched.  Exists because the aggregate
    # ``dq_c_dt`` cannot be decomposed after the fact: the donor clamp scales
    # every sink by a common factor, so a re-derivation outside the scheme
    # reports PRE-clamp rates and cannot close the budget (codex review,
    # 2026-09-23).  The terms sum to ``dq_c_dt`` by construction.
    qc_budget: dict | None = None
    # MG2-style CFL sub-stepping (``sedimentation_tendency(n_substeps_max>1)``):
    # per-column max over species of the REQUIRED sub-step count, unclipped.
    # Above the scheme's static cap the loop clamped (mass conserved, the
    # species fell slower than its terminal speed).  None when the sub-
    # stepping is off.
    sed_substeps_required: jax.Array | None = None
    # MG2 snow-number limiter: per-column count of cells where the limiter
    # triggered on a ZERO aggregation sink and was skipped
    # (``mg2_snow_number_limiter``).  Non-zero = a negative snow-number source
    # upstream.  None when the MG2 snow path is off.
    snow_number_limiter_skipped: jax.Array | None = None
    # FROZEN part of ``precipitation`` [kg/m^2/s, +into surface, (ncol,)]: the
    # ice + snow + graupel surface fluxes.  The land must receive the
    # atmosphere's OWN phase partition, or the latent heat of fusion the
    # scheme released (or did not) is not matched at the surface (review
    # 2026-10-10 F29).  Zeros for schemes whose latent heating is L_v-only
    # (no ice phase: all their precipitation is liquid energetically); None =
    # the scheme does not publish it (an interactive land then refuses).
    precip_frozen: jax.Array | None = None
    # Optional: the APPLIED cloud-droplet NUMBER budget terms [1/(m^3 s)],
    # per-volume like ``dN_c_dt``, as a dict keyed by process.  Populated only
    # under ``MorrisonConfig.publish_qc_budget`` with the MG2 prognostic
    # droplet number (static branch, default graph untouched).  The terms sum
    # to ``dN_c_dt`` up to round-off.
    nc_budget: dict | None = None
    # Optional: the scheme's UPDATED prognostic cloud fraction [1], (ncol,
    # nlev), for a scheme that carries one (IFS CLOUDSC).  The host writes
    # it back to its advected cloud-fraction tracer.  None = the scheme has
    # no prognostic cloud fraction.
    cloud_fraction_new: jax.Array | None = None
    # Scheme state the next call reads (Sundqvist: the gscond previous-step
    # state, keyed by PhysicsState field name); None for stateless schemes.
    carry: dict | None = None
    # Appended optional diagnostics preserve older positional constructors.
    # Optional SEDIMENTATION mass fluxes at half levels, step-mean, positive
    # DOWNWARD [kg m-2 s-1], shape (ncol, nlev+1, 6) in
    # ``conservation.WATER_MASS_SPECIES`` order (q_v, q_c, q_r, q_i, q_s, q_g;
    # the q_v slot stays zero): half level 0 is the model top (0), half level
    # nlev the surface (= that species' surface precipitation).  The flux
    # divergence is the species' sedimentation mass change, so a coupler can
    # move momentum and enthalpy with the falling water.  None = the scheme
    # does not report it (the coupling then keeps winds and enthalpy in place).
    sed_flux_half: jax.Array | None = None
    # Activated ice nuclei [1/(kg·s)], present for schemes carrying n_inact.
    dn_inact_dt: jax.Array | None = None
    dq_h_dt: jax.Array | None = None
    dN_h_dt: jax.Array | None = None
    # ICON 2mom native new-time bottom fluxes [kg/m^2/s], shape (ncol,).
    prec_r: jax.Array | None = None
    prec_i: jax.Array | None = None
    prec_s: jax.Array | None = None
    prec_g: jax.Array | None = None
    prec_h: jax.Array | None = None
    dqgl_dt: jax.Array | None = None
    dqhl_dt: jax.Array | None = None
    # Optional: ice crystals removed by MG2's cap of the ice-number process
    # tendency at the nuclei limit [1/(kg s), >= 0]; the explicit sink of the
    # ice-number budget.  None unless MorrisonConfig.cirrus_number_cap is on.
    ni_cap_sink: jax.Array | None = None
    # Aerosol numbers [1/(kg s)], per kg of moist air (HydrometeorState.nwfa / nifa).
    dnwfa_dt: jax.Array | None = None
    dnifa_dt: jax.Array | None = None


def make_zero_hydrometeors(
    ncol: int, nlev: int, dtype=None,
) -> HydrometeorState:
    """Create a zero-initialized HydrometeorState.

    ``dtype`` defaults to the JAX default float (``float64`` under x64,
    ``float32`` otherwise).  Callers integrating with the column physics
    pipeline should pass the upstream state dtype explicitly so this
    fallback never silently promotes a float32 column path to float64.
    """
    z = jnp.zeros((ncol, nlev), dtype=dtype)
    return HydrometeorState(
        q_c=z, q_r=z, q_i=z, q_s=z, q_g=z,
        N_c=z, N_r=z, N_i=z,
    )


def make_zero_output(
    ncol: int, nlev: int, dtype=None,
) -> MicrophysicsOutput:
    """Create a zero-initialized MicrophysicsOutput.

    ``dtype`` is forwarded to ``jnp.zeros`` for the same reason as
    ``make_zero_hydrometeors``: defaulting allows x64 mode to silently
    promote the precip path.
    """
    z2 = jnp.zeros((ncol, nlev), dtype=dtype)
    z1 = jnp.zeros((ncol,), dtype=dtype)
    return MicrophysicsOutput(
        dT_dt=z2, dq_v_dt=z2, dq_c_dt=z2, dq_r_dt=z2,
        dq_i_dt=z2, dq_s_dt=z2, dq_g_dt=z2,
        dN_c_dt=z2, dN_r_dt=z2, dN_i_dt=z2,
        precipitation=z1, precip_frozen=z1,
    )


def sedimentation_tendency(
    q: jax.Array,
    rho: jax.Array,
    V_t: jax.Array,
    dz: jax.Array,
    dt: float | jax.Array | None = None,
    return_surface_flux: bool = False,
    extra_sink: jax.Array | None = None,
    n_substeps_max: int = 1,
    cfl_speed: jax.Array | None = None,
    return_substeps: bool = False,
    dz_floor: bool = True,
    count_width: float = 0.0,
    count_share: jax.Array | None = None,
) -> jax.Array | tuple:
    """Compute sedimentation tendency from vertical flux divergence.

    When ``dt`` is supplied the outgoing flux at each level is capped
    by the layer's in-column mass per step
    (``q · rho · dz / dt``), which guarantees positivity of
    ``q_new = q + dt · tendency`` for any Courant number ``V_t·dt/dz``
    (Bott / explicit-FCT positivity).  Without the limiter explicit
    sedimentation can drive ``q`` negative when ``V_t·dt/dz > 1``.

    Parameters
    ----------
    q : jax.Array
        Hydrometeor mixing ratio [kg/kg], shape (ncol, nlev).
    rho : jax.Array
        Air density [kg/m^3], shape (ncol, nlev).
    V_t : jax.Array
        Terminal velocity [m/s], shape (ncol, nlev).
    dz : jax.Array
        Layer thickness [m], shape (ncol, nlev).
    dt : float, optional
        Physics step [s].  When provided, applies CFL-aware positivity
        limiter (recommended).
    return_surface_flux : bool, default False
        When True returns ``(tendency, surface_flux)`` where
        ``surface_flux`` is the dt-limited outgoing mass flux at the
        bottom interface [kg/m²/s].  Precipitation diagnostics MUST use
        this — using the raw ``V_t · q · rho`` at the surface breaks
        column water conservation whenever the limiter fires.
    extra_sink : jax.Array, optional
        Additional per-level sink rate [kg/kg/s] (e.g. rain evaporation
        in the same step).  When supplied with ``dt``, the outgoing-flux
        cap becomes ``(q - extra_sink·dt) · ρ · dz / dt`` so the
        combined per-step removal by sedimentation plus the external
        sink cannot exceed available ``q``.  Codex iter-29 #1.
    n_substeps_max : int, default 1
        Static cap on MG2-style CFL sub-stepping (``micro_mg2_0.F90``
        sedimentation loop).  1 (default) = one upwind pass per call with
        the flux cap above, byte-identical.  > 1: per column
        ``nstep = 1 + floor(max_k V·dt/dz)`` clipped to the cap, the
        column is advanced ``nstep`` times at ``dt/nstep`` on a running
        ``q`` (each sub-step falls through as many layers as its Courant
        number allows), tendency and surface flux are the sub-step means.
        Requires ``dt``.  The flux cap reserves the FULL-step
        ``extra_sink·dt`` at every sub-step, so the joint positivity
        guarantee is unchanged.
    cfl_speed : jax.Array, optional
        Extra fall speed entering the sub-step count only (MG2 sizes one
        ``nstep`` per species from ``max(mass-, number-weighted)`` speed
        so the number falls in lock-step with the mass).
    dz_floor : bool, default True
        Floor ``dz`` at 1 m in the divergence and the CFL count (the MG2
        machinery's guard).  gSAM's warm rain has no such floor and passes
        False.
    count_width : float, default 0
        RULE 5 width [sub-steps] of the jump of the whole-number count, see
        :func:`fading_substep`; read only with ``n_substeps_max > 1``.  0 =
        the reference's whole number.
    count_share : jax.Array, optional
        (ncol, nlev), how much of a level's fall speeds enters the sub-step
        count, see :func:`trace_count_share`.  None = all of it, as in MG2.
    return_substeps : bool, default False
        Append the per-column REQUIRED sub-step count ``(ncol,)`` int32
        (``1 + floor(max_k V dt/dz)``, NOT clipped to ``n_substeps_max``) to
        the return tuple.  A value above the cap means the loop clamped and
        that column fell slower than its terminal speed (mass conserved) --
        the caller must surface it.  It is computed from the CFL on EVERY
        path, including the one-pass one (``n_substeps_max=1`` is itself a
        cap that can be exceeded; reporting 1 there hid the clamp).

    Returns
    -------
    jax.Array or tuple
        Sedimentation tendency [kg/kg/s], shape (ncol, nlev); or
        ``(tendency, surface_flux)`` if ``return_surface_flux=True``.
    """
    q_pos = jnp.clip(q, 0.0, None)
    if n_substeps_max > 1:
        if dt is None:
            raise ValueError("sedimentation sub-stepping needs dt")
        return _sedimentation_substepped(
            q_pos, rho, V_t, dz, dt, return_surface_flux, extra_sink,
            int(n_substeps_max), cfl_speed, return_substeps, dz_floor,
            count_width, count_share)
    flux = V_t * q_pos * rho  # (ncol, nlev) outgoing flux density [kg/m^2/s]

    if dt is not None:
        # Positivity-preserving flux limiter: outgoing flux at level k
        # cannot exceed the mass available in that layer per step,
        # net of any other per-step sink (``extra_sink·dt``).  Without
        # this joint accounting, separately-capped sedimentation and
        # rain evaporation can each remove q/dt, summing to 2·q/dt
        # over one step and driving q < 0.
        if extra_sink is not None:
            q_for_cap = jnp.maximum(q_pos - extra_sink * dt, 0.0)
        else:
            q_for_cap = q_pos
        max_outflux = q_for_cap * rho * dz / jnp.maximum(dt, 1.0e-12)
        flux = jnp.minimum(flux, max_outflux)

    # Flux from above: zero at top, flux[k-1] enters level k.  Use
    # ``jnp.pad`` (single Pad HLO) instead of allocating a fresh
    # zero buffer + concatenate.
    flux_in = jnp.pad(flux[:, :-1], ((0, 0), (1, 0)))
    dz_safe = jnp.clip(dz, 1.0, None) if dz_floor else dz
    tendency = (flux_in - flux) / (rho * dz_safe)

    # Bottom outgoing flux is the precipitation reaching the surface.
    out = (tendency, flux[:, -1]) if return_surface_flux else (tendency,)
    if return_substeps:
        out = out + (_required_substeps(V_t, dz, dt, cfl_speed, dz_floor, count_share),)
    return out if len(out) > 1 else out[0]


def _required_substeps(V_t, dz, dt, cfl_speed, dz_floor=True, count_share=None):
    """``1 + floor(max_k V dt/dz)`` per column, int32, never clipped.

    ``dt`` None (a rate-only call) cannot overflow anything, so the count is
    1.  A NON-FINITE fall speed reports the int32 ceiling: the count must
    stay a sane integer, and a quiet 1 would hide a column whose transport
    is meaningless (GLM 2026-09-22) -- the strict gate then fires.
    """
    if dt is None:
        return jnp.ones(V_t.shape[0], dtype=jnp.int32)
    v_cfl = V_t if cfl_speed is None else jnp.maximum(V_t, cfl_speed)
    if count_share is not None:
        v_cfl = v_cfl * count_share
    dz_cfl = jnp.clip(dz, 1.0, None) if dz_floor else dz
    cfl = jnp.max(v_cfl * jnp.maximum(dt, 1.0e-12) / dz_cfl, axis=1)
    # bounded BOTH ways: int32 headroom above, and a negative fall speed must
    # not report a nonsensical count the strict gate would never catch.
    # coeff-ok: int32 headroom for an infinite CFL
    cfl = jnp.where(jnp.isfinite(cfl),
                    jnp.clip(cfl, 0.0, _CFL_COUNT_CEILING),
                    _CFL_COUNT_CEILING)
    return 1 + jnp.floor(cfl).astype(jnp.int32)


def fading_substep(speeds, per_speed, nstep, n_max, width):
    """RULE 5 form of the whole-number fall sub-step count ``nstep = 1 +
    floor(max C)``: ``(extra, slow)``, each (ncol, 1).

    ``speeds`` are the fall speeds that set the count (mass, number), each
    (ncol, nlev); ``per_speed`` is the full-step Courant number C per unit
    speed (``dt/dz``); ``nstep`` is the column's clipped count, (ncol, 1).  The
    count jumps where C passes a whole number.  In the last ``width`` below it
    one more sub-step fades in: ``extra`` rises from 0 at ``max C = nstep -
    width`` to 1 at ``max C = nstep``.  The caller runs its ``nstep`` sub-steps and
    then one more with ``extra`` times its flux, all at ``slow = nstep/(nstep +
    extra)`` times the fall speed, so the column falls as far as before; at
    ``extra = 1`` that is ``nstep + 1`` equal sub-steps, what the next count
    does.  Every sub-step moves mass in flux form, so the budget closes as
    before, and none has a larger Courant number than the hard one (below 1,
    except in a trace that follows the count: :func:`trace_count_share`).
    The extra one is a single pass after the loop for all columns, exact zeros
    where ``extra`` is 0.  Shorter sub-steps, ``dt/(nstep + extra)``, are the same
    thing, but then the reverse gradient carries them through every pass.
    Every level and speed has a C2 step e(C) of its own, and they combine as
    ``extra = 1 - prod(1 - e)``, not through the largest C: which one is the
    fastest may change without a kink.

    KNOWN DIFFERENCE from MG2 (``width`` 0, exactly the whole number): a column
    inside the band takes a share of the reference's own jump.  Outside it the
    result is bit for bit the hard one, as in a non-finite column and at the
    static cap ``n_max`` (no room for one more, and no jump: the count stays
    clipped).  C itself is MG2's and may jump where a level holds so little that
    its fall speed follows the size of a residue: :func:`trace_count_share`.
    """
    validate_smoothing_width("fall sub-step count width", width)
    if width > 1.0:
        raise ValueError(f"fall sub-step count width must be at most 1, got {width!r}")
    if width == 0.0:
        return 0.0, 1.0
    live = nstep < n_max
    for v in speeds:
        live = live & jnp.all(jnp.isfinite(v), axis=1, keepdims=True)
    stay = 1.0
    for v in speeds:   # masked before any product: a NaN speed never meets the gradient
        c = jnp.where(live, v, 0.0) * per_speed
        stay = stay * jnp.prod(1.0 - smoothstep_quintic((c - nstep) / width + 1.0),
                               axis=1, keepdims=True)
    extra = jnp.where(live, 1.0 - stay, 0.0)   # again: no cotangent of such a column returns
    return extra, jnp.where(live, 1.0 / (1.0 + extra / nstep), 1.0)


def validate_count_trace(name, trace):
    """One legal range for the trace amount of the fall sub-step count: 0 or a
    smoothing width (float32-safe) up to 1e-8 kg/kg."""
    validate_smoothing_width(name, trace)
    if trace > _COUNT_TRACE_MAX:
        raise ValueError(f"{name} must be at most {_COUNT_TRACE_MAX:g} kg/kg (more is no "
                         f"trace: the levels that carry the precipitation set the count), got {trace!r}")


def trace_count_share(mass, trace):
    """How much of a level's fall speeds enters its column's number of fall
    sub-steps: the C2 step of ``mass/trace`` (both [kg/kg], the grid mean), 0 where
    there is nothing and 1 from ``trace`` up.  None (all of it) for ``trace`` 0.

    A level with less then follows the number instead of setting it.  Its fall
    speed is not changed: where it is too fast for the number, the donor bound of
    both fall routines (a sub-step moves at most what the level holds) empties it
    in every whole sub-step; the fading one takes its share.  All that leaves arrives
    in the level below (ice and droplets in clear air as vapour), so the budget closes
    as before, and mass and number share one number of sub-steps.

    KNOWN DIFFERENCE from MG2 (``trace`` 0): there every level with 1e-18 kg/kg in
    its precipitation sets the number, and the fall speed of such a trace jumps with
    the size of a residue, so the tendencies of the whole column jump (issue 3227).
    Measured over one production physics call (642 columns, three microphysics calls),
    half an hour and five days after an ERA5 start: less than 1e-14 kg/kg sets the
    number in 81 and 25 % of the columns with more than one sub-step of rain, 88 and
    46 % of snow, 95 and 87 % of cloud ice.  At ``trace`` = 1e-14 the tendencies change
    by (rms of the change over rms) 0.02 and 0.16 % for T, 7 and 7 % for snow, 18 and
    2 % for rain, 0.6 and 3 % for cloud ice, 0.03 and 0.04 % for the precipitation at
    the ground.  test_fall_trace_follows_count.py records the gap of single columns,
    constructed ones and those of the MG2 oracles.

    A trace still has to begin to count somewhere, here between about 2e-15 and 8e-15
    kg/kg.  Where its share passes the band of :func:`fading_substep` the tendencies
    are smooth but steep in its amount, and the scheme's gradient, which holds amounts
    that small (``mg2_absent_gradient_gate``), does not see it.  Averaged over columns
    this costs the gradient about as much as MG2's jumps, with any ``trace`` from 1e-17
    to 1e-12 kg/kg, and more from 1e-11 on (estimated on the same columns).
    """
    validate_count_trace("fall sub-step count trace", trace)
    return None if trace == 0.0 else smoothstep_quintic(mass / trace)


# Compiled once per (shapes, flags): called eagerly, the loop closures below
# are new objects each call, so every call compiled fresh loop executables that
# are never freed, until LLVM section memory ran out after a few hundred calls.
@functools.partial(jax.jit, static_argnames=(
    "return_surface_flux", "n_max", "return_substeps", "dz_floor", "count_width"))
def _sedimentation_substepped(q_pos, rho, V_t, dz, dt, return_surface_flux,
                              extra_sink, n_max, cfl_speed, return_substeps,
                              dz_floor=True, count_width=0.0, count_share=None):
    """MG2 ``micro_mg2_0.F90`` sedimentation loop (see caller docstring).

    Static-shape ``lax.fori_loop`` over ``n_max`` with sub-steps beyond a
    column's own ``nstep`` masked out, so the graph is fixed and reverse-mode
    AD flows through every active sub-step.  ``nstep`` is an integer (no
    gradient), as in the reference; :func:`fading_substep` smooths its jump.
    """
    dz_safe = jnp.clip(dz, 1.0, None) if dz_floor else dz
    dt = jnp.maximum(dt, 1.0e-12)
    v_cfl = V_t if cfl_speed is None else jnp.maximum(V_t, cfl_speed)
    per_speed = dt / dz_safe
    if count_share is not None:
        v_cfl, per_speed = v_cfl * count_share, per_speed * count_share
    cfl = jnp.max(v_cfl * dt / dz_safe, axis=1, keepdims=True)  # (ncol, 1)
    # A non-finite CFL reports the ceiling (it is not a runnable column) and
    # runs the full cap; a negative speed cannot report a negative count.
    # Accepted consequence: a column whose PAIRED number fall speed is NaN
    # while its own is finite now runs the cap instead of one pass, so its
    # tendency differs -- on a column already carrying a NaN, and the count
    # then names it (GLM 2026-09-22).
    cfl = jnp.where(jnp.isfinite(cfl),
                    jnp.clip(cfl, 0.0, _CFL_COUNT_CEILING),
                    _CFL_COUNT_CEILING)
    nstep_req = 1 + jnp.floor(cfl).astype(jnp.int32)
    nstep = jnp.clip(nstep_req, 1, n_max)
    # The state dtype rules: a float64 dt (or a float64 python scalar) must
    # not promote an f32 column, or the fori_loop carry types stop matching
    # and the lane dies at trace time (found by the coupled-voronoi driver
    # test: mixed precision, f32 state under JAX_ENABLE_X64).
    _dtype = q_pos.dtype
    extra, slow = (jnp.asarray(x, _dtype) for x in fading_substep(
        (V_t,) if cfl_speed is None else (V_t, cfl_speed), per_speed, nstep, n_max,
        count_width))
    V_t = V_t * slow
    dt_s = (dt / nstep).astype(_dtype)
    reserve = ((extra_sink * dt).astype(_dtype)
               if extra_sink is not None else None)

    def body(active, carry, share=1.0):   # active, share: (ncol, 1)
        q_dum, tend_acc, sfc_acc = carry
        flux = V_t * q_dum * rho
        q_for_cap = (jnp.maximum(q_dum - reserve, 0.0) if reserve is not None
                     else q_dum)
        flux = jnp.minimum(flux, q_for_cap * rho * dz / dt_s)
        flux = jnp.where(active, flux, 0.0) * share
        flux_in = jnp.pad(flux[:, :-1], ((0, 0), (1, 0)))
        tend = (flux_in - flux) / (rho * dz_safe)
        q_dum = (q_dum + dt_s * tend).astype(_dtype)
        return (q_dum, (tend_acc + tend / nstep).astype(_dtype),
                (sfc_acc + flux[:, -1] / nstep[:, 0]).astype(_dtype))

    # Passes past every column's nstep add exact zeros, so stop after the
    # chunk holding max(nstep): bit-identical to running all n_max, and the
    # cond + static-length loops keep reverse-mode AD.
    n_run = jnp.max(nstep, initial=0)  # empty column batch: no passes

    # Remat per chunk: reverse mode stores each chunk's input carry and
    # recomputes its sub-steps, instead of stacking every sub-step's
    # residuals up to the n_max cap (forward values unchanged).
    @jax.checkpoint
    def chunk(c, carry):
        return jax.lax.cond(
            c * _SED_CHUNK < n_run,
            lambda cr: jax.lax.fori_loop(
                0, _SED_CHUNK, lambda j, x: body(c * _SED_CHUNK + j < nstep, x), cr),
            lambda cr: cr,
            carry)

    carry = jax.lax.fori_loop(
        0, -(-n_max // _SED_CHUNK), chunk,
        (q_pos, jnp.zeros_like(q_pos), jnp.zeros_like(q_pos[:, -1])))
    if count_width > 0.0:
        carry = body(extra > 0.0, carry, extra)
    _, tendency, sfc = carry
    out = (tendency, sfc) if return_surface_flux else (tendency,)
    if return_substeps:
        out = out + (nstep_req[:, 0],)
    return out if len(out) > 1 else out[0]


def sedimentation_overflow_guard(required, n_max, arrays, message):
    """Strict CFL sub-step gate: ``(arrays, poison)``.

    Raises (``equinox.error_if``, jit- and gradient-safe: the check sits in a
    custom_jvp) when any column's REQUIRED sub-step count exceeds the static
    cap ``n_max``.  The check is attached to ``arrays`` (the sedimentation
    tendencies and surface fluxes), not only to the diagnostic count, so a
    caller that discards the count cannot let XLA eliminate it as dead code
    (codex 2026-09-22 reproduced exactly that, under jit AND under grad).

    ``error_if`` alone is not enough: its check sits OUTSIDE AD, so
    ``jit(grad(f))`` keeps the gradient and drops the abort, and a caller
    reading an output that does not descend from sedimentation never touches
    it at all (codex 2026-09-22 reproduced both).  ``poison`` is exactly 1.0
    unless the cap is exceeded (then NaN); the caller multiplies EVERY returned
    field by it via :func:`apply_sedimentation_poison`, so the guard is a real
    data dependency of every consumer and of its derivative.
    """
    overflow = jnp.any(required > n_max)
    arrays = eqx.error_if(arrays, overflow, message)
    return arrays, jnp.where(overflow, jnp.nan, 1.0)


def apply_sedimentation_poison(out, poison):
    """Multiply-and-add the strict-gate ``poison`` into every FLOAT field of a
    :class:`MicrophysicsOutput` (the count stays a usable integer).

    BOTH a multiply and an add: the multiply propagates the poison into
    derivatives, the add reaches a field that is structurally ZERO (e.g.
    ``dN_c_dt`` with a specified droplet number), where a multiply alone still
    leaves 0 * NaN unevaluated in some simplifications.  Residual, documented
    limit: a loss reading ONLY a field that does not depend on the
    differentiated input at all has no AD path, so jit(grad) of it returns
    zeros with no abort -- the forward value is NaN and the reported count
    still shows the overflow (codex 2026-09-22).  A ``where`` would be
    bit-neutral on the clean path (the ADD turns -0.0 into +0.0; the multiply
    by 1.0 does not) but its DERIVATIVE on overflow is 0, not NaN, which is the
    silent failure this guard exists to prevent; strict and non-strict arms
    are not claimed bit-identical (GLM 2026-09-22).
    """
    bias = jnp.where(jnp.isnan(poison), jnp.nan, 0.0)

    # ``qc_budget`` is a dict of arrays, not an array: ``jnp.asarray`` on a
    # dict raises, so filter on type BEFORE probing the dtype.  The budget is a
    # diagnostic and carries no gradient the guard needs to poison.
    def _is_float_array(v):
        if v is None or isinstance(v, dict):
            return False
        return jnp.issubdtype(jnp.asarray(v).dtype, jnp.floating)

    return out._replace(**{
        k: getattr(out, k) * poison + bias
        for k in out._fields if _is_float_array(getattr(out, k))})
