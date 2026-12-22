"""Faithful E3SM/CAM gravity-wave drag (``gw_drag_prof`` spectral solver).

This is a differentiable JAX re-implementation of the core E3SM EAM
gravity-wave module, faithful term-by-term to the Fortran oracle:

* ``gw_prof``       — background interface density ``rhoi`` and
  Brunt-Vaisala frequency ``ni`` (+ midpoint ``nm``).
  (``components/eam/src/physics/cam/gw_common.F90``)
* ``gw_oro_src``    — McFarlane (1987) orographic c=0 source: depth-averaged
  source region, ``sghmax`` Froude cap, ``tauoro`` launch stress.
  (``components/eam/src/physics/cam/gw_oro.F90``)
* ``gw_cm_src``     — frontal source: uniform Gaussian spectrum launched
  where the frontogenesis function exceeds a threshold.
  (``components/eam/src/physics/cam/gw_front.F90``)
* ``gw_drag_prof``  — the spectral solver: bottom-up stress profile with
  Lindzen saturation + WKB damping, then top-down stress-divergence
  tendency with the stability limiters and re-derived stress.
  (``components/eam/src/physics/cam/gw_common.F90``)

Faithfulness scope & departures
-------------------------------
"Faithful term-by-term" is pinned to **E3SM-3.0.1** (``gw_common.F90`` /
``gw_oro.F90`` / ``gw_front.F90`` at the line numbers cited inline), pinned by
the committed gfortran oracle regression anchors in
``tests/atmosphere/hydrostatic/unit/test_gwd_e3sm_cam.py`` (anchors truncated
to 8 significant figures, tested at ``rtol=1e-7``) — NOT by a live diff against
a vendored source tree (the Fortran is path-referenced, not committed). Known,
deliberate departures / version choices (canaries in
``test_e3sm_cam_gwd_faithful.py``):

* **Heating frame (version choice).** The spectral thermal term defaults to the
  E3SM-3.0.1 *ground-relative* form ``dttke = sum_l c_l*gwut_l``
  (``gw_common.F90:727``). This is the wave-energy-flux-divergence term, NOT the
  irreversible heating: for ``U>c>0`` (``gwut<0``) it is negative, so the
  shipped spectral path can locally cool. Newer CAM/EAM trunk uses the
  *intrinsic-frequency* form ``sum_l (c_l - ubm)*gwut_l`` (the irreversible
  dissipative conversion, non-negative for the ``sign(c-ubm)`` tendency); the
  two differ by ``-ubm*gwut``. Opt in with ``config.dttke_use_intrinsic``
  (default ``False`` = the pinned 3.0.1 oracle).
* **Spectral thermal term (flag-selectable, ``use_e3sm_spectral_heating``).**
  E3SM's spectral (``ngwv > 0``) path UNCONDITIONALLY band-limits ``dttke`` to
  midpoints ``ktop+1..kbotbg`` (gw_common.F90:726-728) and adds the
  dse-diffusion heating ``dttdf`` (``ttgw = dttke + dttdf``, :721,731) — with
  NO u/v diffusion: ``egwdffi`` is exported ONLY as the ``EKGWSPEC``
  diagnostic, ``vertical_diffusion`` never reads it, and E3SM never diffuses
  u/v with it (the earlier "defers to the host" wording here was WRONG).  The
  LEGACY opt-out (flag OFF; ON is the default since 2026-07-17) sums
  ``dttke`` over ALL levels (a deep Beres source deposits heating below
  500 hPa that E3SM does not) and omits ``dttdf``;
  constituent ``qtgw`` diffusion is not represented (no ``q`` in the
  interface).  ``do_eddy_diffusion`` remains a STANDALONE ADDITION (u/v
  diffusion with no E3SM analog + the same ``dttdf``, added once when both
  are on).
* **C.-C. Chen fixer is unconditional in E3SM** (called after each spectral
  ``gw_drag_prof``: Beres gw_drag.F90:800, CM :863);
  ``config.do_energy_conservation`` defaults ``True`` since 2026-07-17,
  matching the oracle's shipped always-on behavior (``False`` = legacy
  opt-out departure).
* **Driver-level orographic heating + landfrac (E3SM gw_tend, gw_drag.F90:
  902-915).** E3SM applies the oro tendencies OUTSIDE gw_drag_prof: it scales
  ``utgw *= cam_in%landfrac`` (:904-906, zeroing oro drag over ocean) and heats
  with the DISCRETE-step KE closure ``ptend%s += -(ptend%u*(u+0.5*dt*ptend%u)
  + ...)`` (:908-913).  Both are available here: pass ``land_frac_col`` for
  the landfrac scaling (``None`` default = no scaling), and set
  ``config.use_discrete_ke_heating=True`` for the discrete closure (the
  DEFAULT since 2026-07-17; ``False`` = the legacy continuous-rate
  identity, which over-heats by
  ``0.5*dt*(du²+dv²)/c_pd`` per step).  As in E3SM the closure runs over the
  ACCUMULATED ptend of all GW sources ("includes spectrum") against the
  un-updated wind.  NOT IMPLEMENTED: the ``use_gw_energy_fix`` branch
  (:916-937), which deposits a column-UNIFORM dE.  Its code default is
  ``.false.`` (phys_control.F90:174), but the E3SM v3 default physics
  namelist sets it ``.true.`` (namelist_defaults_eam.xml:1886), so E3SM v3
  default runs heat the orographic member uniformly over the whole column
  (open question, orographic source only).  E3SM divides the closure by the spatially-varying
  ``cpairv(:,k,lchnk)`` (gw_drag.F90:914); we use the scalar
  ``constants.c_pd`` — the declared required-inputs departure, legoESM has
  no spatially-varying heat capacity.)
* **Frontal cos(lat) taper is DYCORE-dependent in E3SM** (gw_drag.F90:829-833:
  ``do_latitude_taper = .not. dycore_is('UNSTRUCTURED')``) — ON for
  structured lat-lon, OFF for the unstructured (SE-family) dycore.  (Which
  dycore a given E3SM production campaign ran is NOT provable from the
  vendored source tree — same epistemic status as the ``use_gw_energy_fix``
  XML ambiguity.)  legoESM's cubed-sphere/icosahedral/MPAS grids correspond to
  the UNSTRUCTURED branch, so the E3SM-equivalent setting there is
  ``frontal.latitude_taper=False``; the DEFAULT ``True`` (legacy) tapers
  frontal drag → 0 toward the poles — a first-order high-latitude
  difference.  Config-selectable, flip per grid family (AMIP-gated).
* **Newtonian alpha profile and level indices on ``pref_edge``.** As in
  E3SM (gw_drag.F90:313-346, :417-420, :453-456) the spectral sources, and the
  orographic member of a spectral suite, interpolate the ``alpha0`` table onto
  the REFERENCE interfaces ``p_ref_half`` and take kbotbg / kfront / k700 from
  them (``config.use_newtonian_profile`` defaults ``True``; ``False`` is a
  legacy non-E3SM opt-out with uniform ``alpha_newtonian``).  The
  orographic-only path keeps the uniform ``alpha_newtonian`` (default 0.0;
  E3SM uses 1e-6 there, gw_drag.F90:343, NOT-YET-FAITHFUL).
* **Beres source heating: TOTAL convective, not deep-only** (coupled runs):
  E3SM feeds ``gw_beres_src`` the DEEP-only ``pbuf TTEND_DP``
  (gw_drag.F90:766-778); the coupled pipeline threads the convection
  scheme's TOTAL heating (deep + shallow + downdraft) as ``netdt_col``, so
  Beres's hdepth/q0 scan sees the full convective column — no deep-only
  decomposition exists in our convection interface.
* **Beres (2004) convective source: TABLE not bundled.** ``source="convective"``
  RUNS, but on a clearly-labelled analytic STAND-IN spectrum
  (``build_stand_in_mfcc``, NOT-YET-FAITHFUL: not Beres, and it launches
  ~1e-12 Pa at realistic heating, i.e. effectively nothing); the real
  offline ``mfcc`` lookup table (``newmfspectra*.nc``) is not vendored. Pass a
  real ``mfcc_table`` (``beres.use_stand_in_table=False``) for faithfulness.
* **Smoothing (RULE 5, #2241).** The critical-level sign test, the
  ``min(taudmp, tausat)`` saturation cap, the tendency limiters (orographic
  saturation, ``umcfac``, ``tndmax``), ``dscal = min(1, .)``, the diffusivity
  ``max(dback, max over waves)`` and the orographic launch Froude cap are
  smooth by default (``E3SMCAMConfig.softmin_sharpness`` = 50 for the p-norm
  min/max, ``crit_level_sharpness`` = 100 s/m, ``crit_level_floor`` = 0;
  Lindzen passes its own ``Fr_sharpness``/``crit_level_*``).  Sharpness 1e12
  is E3SM's hard switch and matches the E3SM v3.0.1 oracle to <= 5e-14.
  Since 2026-11-16 (#2241, widths voted 3-0 by Claude/GLM/codex) the
  ``|c - u|`` of the ``umcfac`` limit is ``(c-u)*tanh((c-u)/w)``
  (``umcfac_abs_width`` 0.01 m/s; its E3SM kink at a critical level was 43 of
  66 kinks of a wind-scale scan, incl. the one left unattributed on
  2026-11-12), the tendency's ``sign(c - u)`` is ``tanh((c-u)/ws)``
  (``umcfac_sign_width`` 1e-3 m/s; with the smooth ``|c - u|`` alone the
  signed tendency is only C1) and the ``taumin`` zeroing is a one-sided quintic ramp
  (``taumin_ramp_width`` 1e-10 Pa; 3 of 66); 0 = E3SM for each.
  Since #2546 the stress redetermined below a limited layer adds E3SM's
  ``abs(gwut)`` (= ``|tanh|*ubtl`` under the smooth sign), so the stress drop
  equals the momentum the layer receives (RULE 0; carrying ``ubtl``, as
  #2241 did, lost up to 24 % of a layer's deposit).  It is C1, not C2, where
  a layer's unlimited non-positive divergence crosses a critical level (one
  test point; vote 3-0).
  KNOWN DIFFERENCE at the defaults (measured 2026-11-16, per column, pinned
  in ``test_gw_spec_e3sm_oracle.py``): spectral arms up to 7.9e-3 in du/dt
  and 6.7e-3 in the dT field (background at dt = 1800 s, where the umcfac
  limit binds; 2.6e-3 and 1.0e-3 before the |c - u| width) and 9.0e-3 in a
  single flat column's dT (the p-norm diffusivity max); the orographic member
  of the spectral suite up to 3.6e-2 du/dt, 2.1e-2 dT.  Kept hard: the
  ``ubmc2mn`` floor, the static mountain-height gate and the
  defensive clamps (e.g. ``mi>=0``) that bind only for pathological inputs
  (see below).  The 10 kinks of that scan on the convective (Beres) arms are
  the Beres source's E3SM ``NINT``/``INT`` of traced state (MEASURED
  2026-11-16, #2545: critical-level bin bounds, table column ``NINT(uh)``,
  cell speed ``INT(CS)`` and Doppler shift ``NINT(CS/dc)``); since #2545 each
  is a C2 staircase with linear neighbour blending, ``beres.index_round_width``
  0.1 index units (vote 3-0; 0 = E3SM), the table row ``NINT(hdepth)`` too;
  the bounds' ``min``/``max`` over the heating-range levels are a masked
  log-sum-exp (``beres.crit_minmax_sharpness`` 100 s/m, inf = E3SM; a level
  swap inside a rounding window kinked, codex review).  A rescan of every Beres-arm column at the default finds no kink left.
  KNOWN DIFFERENCE (#2545, pinned per case in ``test_gw_spec_e3sm_oracle.py``):
  on the Beres arms the max per-column du/dt gap goes 2.2e-3 -> 9.7e-3 (L36)
  and 3.4e-3 -> 1.5e-2 (L32, convective+frontal), flat-column dT 6.1e-3 ->
  1.6e-2; the oro+frontal+convective L36 maximum (3.6e-2) is unchanged.
  Width 0.5 gave 0.39 and 1.0 gave 0.46 (not chosen).  Since #2569 the
  remaining Beres switches on traced heating are smooth too (votes 3-0 /
  2-1): the per-level ``netdt > 0`` of the heating-range scan is
  ``smoothstep_quintic(netdt/beres.heating_ramp_width)`` (1e-7 K/s) feeding a
  survival recurrence whose per-level weights give hdepth, uh, Umin/Umax and
  the expected launch interface (two neighbouring launches blended, the
  fixer's energy step applied once to the blend); ``q0 = max`` is a
  range-weighted log-sum-exp (``beres.q0_max_sharpness`` 1e8 s/K); the
  ``hdepth >= hdepth_min_km`` gate ramps over the 0.1 km below the threshold
  (``beres.hdepth_gate_width``).  KNOWN DIFFERENCE (#2569, measured on the
  oracle fixture, pinned per case): only convective+frontal L36 moves, by
  <= 5.1e-8 in a column's du/dt gap (q0's soft max); no fixture level has
  heating in (0, 1e-7) K/s and no column is within 0.5 km of the gate, so the
  other two cost nothing there (1e-6 K/s would have added 1.5e-2 on L32).
  The soft max reads at most ln(n + 1)/1e8 K/s above E3SM's q0.

Conservation (see ``__physics_contract__`` energy note): ``conserves=["none"]``
as the static INTERSECTION over all selectable sources (a contract must hold
for every config a user can select). The orographic (c=0, DEFAULT) path IS
energy-conserving in-atmosphere — the resolved mean-flow KE it removes is
returned as heat by construction (as a continuous RATE under the legacy
opt-out ``use_discrete_ke_heating=False``; the default is the discrete
closure since 2026-07-17; ``eps_gwd`` is always that continuous
mean-flow KE-removal-rate diagnostic, so with the discrete closure ON the
column heat equals ``eps_gwd`` minus the ``0.5*dt*int(rho*(du²+dv²))dz``
finite-step term — by design, not a leak). But the frontal / convective sources launch
NONSTATIONARY spectral components from an EXTERNAL, unbudgeted reservoir
(momentum not conserved), and their default ground-relative thermal term is not
the irreversible ``(c-ubm)*gwut`` conversion — so no single conserved quantity
holds across every source. ``do_energy_conservation=True`` forces the discrete
air-column momentum+dse finite-step residual to zero (a corrective
redistribution below source, not a physical source / boundary-flux accounting).

Index convention (matches the rest of legoESM column physics): array axis
``k = 0`` is the **model top**, ``k = nlev-1`` is the **surface**; interface
arrays have ``nlev+1`` points with index ``0`` the top interface and
``nlev`` the surface interface.  This is the E3SM ``1..pver`` /
``0..pver`` convention shifted to 0-based Python indexing.

Differentiability notes
-----------------------
At the hard limit the E3SM solver is piecewise-smooth with the Fortran's
kinks — the critical-level test ``sign(u-c)`` changing between interfaces, the
``min(taudmp, tausat)`` saturation cap, and the ``min`` tendency limiters —
which the default smooths (above); the remaining hard selects and defensive
clamps (e.g. ``mi>=0``) have correct sub-gradients on each side, so
``jax.grad`` is well-defined almost everywhere and never NaN.  No hard Python control flow on traced values is
used; both vertical sweeps are ``lax.scan``.

The Beres (2004) convective source (``gw_convect.F90``) source-SPECTRUM table
(the offline ``mfcc`` lookup, ``newmfspectra*.nc``) is not vendored;
``source="convective"`` runs on a clearly-labelled analytic stand-in
(``build_stand_in_mfcc``) unless a real ``mfcc_table`` is supplied.  See module
``REPORT`` for the gap.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp

from legoesm import constants
from legoesm.atmosphere.physics.gravity_wave_drag.config import (
    E3SMBeresConfig,
    E3SMCAMConfig,
)
from legoesm.atmosphere.physics.gravity_wave_drag.oro_source import (
    depth_averaged_oro_source,
)
from legoesm.atmosphere.physics.gravity_wave_drag.output import GWDOutput
from legoesm.core.smooth import (
    abs_tanh,
    blend_integer_index,
    pnorm_smooth_min,
    sign_tanh,
    smooth_round,
    smooth_trunc,
    smoothstep_quintic,
    validate_smoothing_width,
    zero_at_or_below,
)

# Machine-checked scheme contract (see tests/test_physics_contracts.py). Applies
# to the top-level driver ``e3sm_cam_gwd``; the ``gw_*`` functions above/below
# are its faithful E3SM sub-steps (source, stress solver, ediff, fixer).
__physics_contract__ = {
    "summary": (
        "Faithful differentiable E3SM/CAM gravity-wave drag (gw_drag_prof "
        "spectral solver): orographic (McFarlane c=0), frontal (CM), or "
        "convective (Beres) source launched, propagated with Lindzen "
        "saturation + WKB damping, deposited as wind tendencies + heating."
    ),
    "inputs": {
        "u": "m/s", "v": "m/s", "T": "K",
        "p_full": "Pa", "p_half": "Pa", "z_full": "m", "z_half": "m",
        "rho": "kg/m^3", "lat": "rad", "dt": "s",
        "h_topo_col": "m (optional subgrid orographic stddev, sgh)",
        "frontgf_col": "K^2 m^-2 s^-1 (optional frontogenesis function, frontal source)",
        "netdt_col": "K/s (optional convective heating rate, Beres source)",
        "land_frac_col": (
            "1 (optional land fraction in [0,1]; E3SM driver-level oro "
            "scaling utgw *= landfrac, gw_drag.F90:904-906 — oro source only)"
        ),
    },
    "outputs": {
        "du_dt": "m/s^2", "dv_dt": "m/s^2", "dT_dt": "K/s", "eps_gwd": "W/m^2",
    },
    "sign_convention": (
        "z up; k=0 model top, k=nlev-1 surface. EACH wave's tendency is signed "
        "sign(c - ubm) -- it drives the flow toward that wave's phase speed c "
        "(deceleration for c<U, acceleration for c>U), and its limiter caps the "
        "magnitude without changing sign; the SUMMED multi-wave tendency need "
        "not have a single sign. For the orographic (single c=0 wave) path "
        "dT_dt >= 0 and eps_gwd >= 0 (resolved KE->heat; the continuous-rate "
        "closure -(u*du+v*dv)/c_pd by default, or the E3SM discrete-step "
        "closure -(du*(u+0.5*dt*du)+dv*(v+0.5*dt*dv))/c_pd when "
        "use_discrete_ke_heating=True). "
        "For the spectral path dT_dt is, since the 2026-07-17 default "
        "flips, the band-limited dttke + the dse-diffusion dttdf with the "
        "C.-C. Chen fixer applied; the raw ground-relative dttke term, "
        "which is SIGNED (can cool where U>c>0), is the explicit legacy "
        "opt-out.  With use_e3sm_spectral_heating or do_eddy_diffusion dT_dt is dttke + the "
        "dse-diffusion dttdf (and the E3SM flag band-limits dttke to "
        "midpoints above ~500 hPa); with do_energy_conservation=True the "
        "C.-C. Chen fixer additionally redistributes the below-source dse "
        "so the final dT_dt is the fixer-adjusted total. "
        "eps_gwd = -integral rho*(u*du+v*dv)*dz "
        "is the mean-flow KE removal rate (positive for the orographic path; "
        "SIGNED for spectra, negative where the flow is accelerated toward c)."
    ),
    # Conserved quantity: NONE — the static INTERSECTION over all selectable
    # sources (a contract must hold for every config a user can select). This is
    # NOT because the default runtime path fails to conserve; it is because some
    # selectable source does. Nuance (pinned in test_e3sm_cam_gwd_faithful.py):
    #  - Orographic (c=0, the DEFAULT source) IS energy-conserving in-atmosphere:
    #    a stationary mountain exchanges momentum without mechanical work, and the
    #    code returns the resolved mean-flow KE it removes as heat BY CONSTRUCTION.
    #    Under the legacy opt-out use_discrete_ke_heating=False the closure is
    #    the continuous rate dT_dt=-(u*du+v*dv)/c_pd, so
    #    c_pd*sum(rho*dT*dz)==eps_gwd definitionally; with the E3SM discrete
    #    closure ON (the DEFAULT since 2026-07-17) the heat equals the
    #    DISCRETE resolved-KE change instead, and c_pd*sum(rho*dT*dz) ==
    #    eps_gwd - 0.5*dt*int(rho*(du^2+dv^2))dz (eps_gwd stays the continuous
    #    KE-removal-rate diagnostic — by design, not a leak).
    #    Momentum is a surface sink (mountain drag), never conserved.
    #  - Frontal / convective sources launch NONSTATIONARY spectral components
    #    whose momentum AND energy come from an EXTERNAL, unbudgeted reservoir
    #    (the front / convection) -> a one-way source, so momentum is not
    #    conserved. Their DEFAULT thermal term is the GROUND-RELATIVE
    #    dttke=sum_l c_l*gwut_l, which is the wave-energy-flux-divergence term,
    #    NOT the irreversible conversion sum_l (c_l-ubm)*gwut_l (they differ by
    #    ubm*gwut, pinned by test_frontal_dttke_intrinsic_switch) and can be
    #    signed. So neither a resolved-KE->heat closure nor a total-energy law
    #    holds across these sources -> a static ["energy"] claim is FALSE ->
    #    conserves=["none"].
    #  - config.dttke_use_intrinsic=True switches to the irreversible
    #    (c-ubm)*gwut conversion; config.do_energy_conservation=True (C.-C. Chen
    #    fixer, default ON since 2026-07-17) forces the discrete air-column momentum+dse
    #    finite-step residual to zero (a corrective below-source redistribution,
    #    NOT a physical accounting of the wave/frontal source or boundary
    #    fluxes). The fixer ships ON since 2026-07-17; the intrinsic frame
    #    remains opt-in.
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "McFarlane (1987) / Lindzen (1981) / Beres (2004); E3SM EAM "
        "gw_common.F90 (gw_prof, gw_drag_prof, momentum_energy_conservation), "
        "gw_oro.F90, gw_front.F90, gw_convect.F90"
    ),
    "idealized_test": (
        "tests/atmosphere/hydrostatic/unit/test_gwd_e3sm_cam.py: rest state -> "
        "zero tendency; drag decelerates a westerly jet; "
        "test_gwd_damping_factor_never_amplifies_stress (mi>=0, stress "
        "monotone); do_energy_conservation closes the column energy budget"
    ),
}
# Default critical-Froude tuning + orographic tendency cap (scheme defaults).
_DCA_DEFAULT = 0.1
_TNDMAX_ORO_PER_DAY = 500.0



# ---------------------------------------------------------------------------
# gw_prof: background profiles
# ---------------------------------------------------------------------------

def gw_prof(
    t: jax.Array,
    pmid: jax.Array,
    pint: jax.Array,
    cpair: float,
    rair: float,
    gravit: float,
    n2min: float,
):
    """Background interface density and Brunt-Vaisala frequency.

    Faithful to ``gw_prof`` (gw_common.F90).

    Parameters
    ----------
    t : (ncol, nlev)      midpoint temperature [K] (k=0 top, k=nlev-1 sfc).
    pmid : (ncol, nlev)   midpoint pressure [Pa].
    pint : (ncol, nlev+1) interface pressure [Pa] (k=0 top .. k=nlev sfc).
    cpair, rair, gravit, n2min : scalars.

    Returns
    -------
    rhoi : (ncol, nlev+1) interface density [kg/m^3].
    ti   : (ncol, nlev+1) interface temperature [K].
    nm   : (ncol, nlev)   midpoint Brunt-Vaisala frequency [1/s].
    ni   : (ncol, nlev+1) interface Brunt-Vaisala frequency [1/s].
    """
    ncol, nlev = t.shape

    # Top interface (k=0): isothermal-above assumption -> ti = t[0].
    ti_top = t[:, 0]
    rhoi_top = pint[:, 0] / (rair * ti_top)
    ni_top = jnp.sqrt(gravit * gravit / (cpair * ti_top))

    # Interior interfaces k = 1 .. nlev-1 (between midpoints k-1 and k).
    # ti[k] = 0.5*(t[k-1] + t[k]); dtdp = (t[k]-t[k-1])/(pmid[k]-pmid[k-1]).
    # (E3SM: ti(1:pver-1)=midpoint_interp(t); dtdp=(t(k+1)-t(k))/(pmid(k+1)-pmid(k)))
    t_lo = t[:, :-1]   # k-1  (upper)   -> E3SM t(k)
    t_hi = t[:, 1:]    # k    (lower)   -> E3SM t(k+1)
    pm_lo = pmid[:, :-1]
    pm_hi = pmid[:, 1:]
    ti_int = 0.5 * (t_lo + t_hi)                   # (ncol, nlev-1)
    rhoi_int = pint[:, 1:-1] / (rair * ti_int)
    dtdp = (t_hi - t_lo) / (pm_hi - pm_lo)
    n2 = gravit * gravit / ti_int * (1.0 / cpair - rhoi_int * dtdp)
    ni_int = jnp.sqrt(jnp.maximum(n2min, n2))      # (ncol, nlev-1)

    # Bottom interface (k=nlev): ti = t[nlev-1]; ni = ni[nlev-1] (interior top).
    ti_bot = t[:, -1]
    rhoi_bot = pint[:, -1] / (rair * ti_bot)
    ni_bot = ni_int[:, -1]                          # E3SM ni(pver)=ni(pver-1)

    ti = jnp.concatenate([ti_top[:, None], ti_int, ti_bot[:, None]], axis=1)
    rhoi = jnp.concatenate(
        [rhoi_top[:, None], rhoi_int, rhoi_bot[:, None]], axis=1
    )
    ni = jnp.concatenate([ni_top[:, None], ni_int, ni_bot[:, None]], axis=1)

    # Midpoint nm = midpoint_interp(ni): nm[k] = 0.5*(ni[k]+ni[k+1]).
    nm = 0.5 * (ni[:, :-1] + ni[:, 1:])             # (ncol, nlev)

    return rhoi, ti, nm, ni


# ---------------------------------------------------------------------------
# gw_oro_src: McFarlane orographic source
# ---------------------------------------------------------------------------

def source_direction(usrc: jax.Array, vsrc: jax.Array):
    """Source-wind magnitude and unit vector, safe at zero wind.

    ``sqrt`` has an infinite derivative at 0, so ``sqrt(u**2 + v**2)`` returns a
    finite 0.0 for a calm column but a non-finite reverse-mode cotangent that a
    later ``where`` cannot repair; the argument is made strictly positive before
    the sqrt rather than the result masked after it.
    """
    magsq = usrc * usrc + vsrc * vsrc
    safe = magsq > 0.0
    mag = jnp.where(safe, jnp.sqrt(jnp.where(safe, magsq, 1.0)), 0.0)
    xv = jnp.where(safe, usrc / jnp.where(safe, mag, 1.0), 0.0)
    yv = jnp.where(safe, vsrc / jnp.where(safe, mag, 1.0), 0.0)
    return mag, xv, yv


def gw_oro_src(
    u: jax.Array,
    v: jax.Array,
    t: jax.Array,
    sgh: jax.Array,
    pmid: jax.Array,
    pint: jax.Array,
    dpm: jax.Array,
    zm: jax.Array,
    nm: jax.Array,
    rair: float,
    kwv: float,
    fcrit2: float,
    oro_min_h: float,
    oro_min_wind: float,
    oro_wind_ramp_width: float = 0.0,
    froude_cap_sharpness: float | None = None,
):
    """McFarlane (1987) orographic source (single c=0 wave).

    ``froude_cap_sharpness = p`` (RULE 5, #2241): the Froude cap
    ``min(hdsp^2, fcrit2*(U/N)^2)`` becomes the p-norm smooth min (the
    ``gw_drag_prof`` stress-cap form); ``None`` is E3SM's hard ``min``.

    ``oro_wind_ramp_width = w`` [m/s] (static Python float): ``0.0`` is E3SM's
    hard ``U > oro_min_wind`` launch gate (the stress jumps from tau(U) to 0);
    ``w > 0`` (RULE 5, the Lindzen scheme's default, #2241) multiplies the
    launch stress by ``smoothstep_quintic((U - oro_min_wind)/w)``: exactly 0 at
    and below the gate, exact from ``oro_min_wind + w``, never above the hard
    stress.  The launch level keeps the hard test (the weight is 0 there).
    The mountain-height gate ``hdsp > oro_min_h`` stays hard: ``hdsp`` is
    static orography, not model state.

    Faithful to ``gw_oro_src`` (gw_oro.F90).  Returns the launched stress
    profile (ncol, nlev+1), source/tend levels, projection unit vectors,
    and the projected winds (ubm, ubi).  The depth-averaged source region
    selection uses a smooth mask so the result stays differentiable; the
    selection threshold ``hdsp > sqrt(zm[k]*zm[k+1])`` is the same as
    E3SM (a sharp inequality there, but its sub-gradient is benign).

    Index: k=0 top, k=nlev-1 surface.
    """
    ncol, nlev = u.shape
    hdsp = 2.0 * sgh                                    # (ncol,)
    inv_rt = 1.0 / (rair * t)
    rho_mid = pmid * inv_rt                             # pmid/(rair*t)

    # --- E3SM source-region selection + dp-weighted averages -------------
    # Factored into the shared ``oro_source.depth_averaged_oro_source``
    # (gw_oro.F90:119-145; the one canonical implementation, reused by the
    # lightweight mcfarlane scheme — GWD-recon G3).  See that module for the
    # index-mapping commentary (E3SM 1-based kk loop -> 0-based masks,
    # pressure-interval dpsrc, src_level = interface above topmost included
    # midpoint).
    rsrc, usrc, vsrc, nsrc, src_level = depth_averaged_oro_source(
        u, v, rho_mid, hdsp, pint, dpm, zm, nm,
    )

    mag, xv, yv = source_direction(usrc, vsrc)

    # Project winds onto source direction.
    ubm = u * xv[:, None] + v * yv[:, None]             # (ncol, nlev)
    ubi = _interface_proj(ubm, mag)                     # (ncol, nlev+1)

    ubi_sfc = ubi[:, -1]                                # = mag
    # McFarlane c=0 launch stress (gw_oro.F90).
    oroko2 = 0.5 * kwv
    sghmax = fcrit2 * (ubi_sfc / jnp.where(nsrc > 0.0, nsrc, 1.0)) ** 2
    if froude_cap_sharpness is None:
        h_eff_sq = jnp.minimum(hdsp ** 2, sghmax)
    else:
        h_eff_sq = pnorm_smooth_min(hdsp ** 2, sghmax, froude_cap_sharpness, 0.0)
    tauoro = oroko2 * h_eff_sq * rsrc * nsrc * ubi_sfc
    active = (ubi_sfc > oro_min_wind) & (hdsp > oro_min_h)
    if oro_wind_ramp_width != 0.0:
        if not (math.isfinite(oro_wind_ramp_width) and oro_wind_ramp_width > 0.0):
            raise ValueError(
                f"oro_wind_ramp_width must be finite and >= 0, got {oro_wind_ramp_width!r}")
        tauoro = tauoro * smoothstep_quintic((ubi_sfc - oro_min_wind) / oro_wind_ramp_width)
    tauoro = jnp.where(active, tauoro, 0.0)             # (ncol,)
    # Where orographic term is zero, E3SM sets src_level = pver (no waves).
    src_level = jnp.where(active, src_level, nlev).astype(jnp.int32)

    # Launch stress fills interfaces k = src_level .. nlev (E3SM:
    # tau(:,0,k)=tauoro for src_level<=k).
    iface_idx = jnp.arange(nlev + 1)
    fill = (iface_idx[None, :] >= src_level[:, None]).astype(u.dtype)
    tau0 = (tauoro[:, None] * fill)[:, None, :]         # (ncol, 1, nlev+1)

    # E3SM: tend_level = pver (tendencies allowed all the way to bottom).
    tend_level = jnp.full((ncol,), nlev, dtype=jnp.int32)

    c = jnp.zeros((ncol, 1), dtype=u.dtype)            # single c=0 wave
    return tau0, src_level, tend_level, xv, yv, c, ubm, ubi


def _interface_proj(ubm: jax.Array, mag_sfc: jax.Array) -> jax.Array:
    """Interface projection of the midpoint projected wind (E3SM convention).

    ubi[0] = ubm[0] (top); ubi[k] = 0.5*(ubm[k-1]+ubm[k]) for interior;
    ubi[nlev] = mag_sfc (source magnitude at surface).
    """
    ncol, nlev = ubm.shape
    ubi_top = ubm[:, 0:1]
    ubi_int = 0.5 * (ubm[:, :-1] + ubm[:, 1:])         # (ncol, nlev-1)
    ubi_bot = mag_sfc[:, None]
    return jnp.concatenate([ubi_top, ubi_int, ubi_bot], axis=1)


# ---------------------------------------------------------------------------
# gw_cm_src: frontal source
# ---------------------------------------------------------------------------

def _front_fav(pgwv: int, dc: float, c0: float, taubgnd: float, dtype,
               dca: float = _DCA_DEFAULT):
    """Average Gaussian over each phase-speed bin (E3SM gw_front_init).

    ``dca`` is the sub-bin c-grid spacing [m/s] for the quadrature
    (E3SM ``gw_front.F90`` ``dca``; default 0.1).

    Returns ``fav`` of length ``2*pgwv+1`` (index 0 = wave -pgwv).
    """
    if pgwv == 0:
        return jnp.array([0.0], dtype=dtype)  # wavenumber 0 prohibited
    # cref(l) = l*dc for l = -pgwv..pgwv
    ls = jnp.arange(-pgwv, pgwv + 1)
    cref = ls.astype(dtype) * dc
    # Fortran nint = round half away from zero (Python round is banker's
    # rounding -> differs on exact .5 ties; codex iter-1 #8).
    n_sub = int(math.floor(dc / dca + 0.5)) - 1
    cmn = cref - 0.5 * dc
    cmx = cref + 0.5 * dc
    fav = 0.5 * dca * (jnp.exp(-(cmn / c0) ** 2) + jnp.exp(-(cmx / c0) ** 2))
    if n_sub > 0:
        ns = jnp.arange(1, n_sub + 1).astype(dtype)
        # sum over interior sub-intervals
        contrib = dca * jnp.exp(-(((cmn[:, None] + ns[None, :] * dca)) / c0) ** 2)
        fav = fav + jnp.sum(contrib, axis=1)
    fav = fav / dc
    fav = taubgnd * fav
    # prohibit wavenumber 0
    fav = fav.at[pgwv].set(0.0)
    return fav


def gw_cm_src(
    u: jax.Array,
    v: jax.Array,
    frontgf: jax.Array,
    pgwv: int,
    dc: float,
    c0: float,
    taubgnd: float,
    frontgfc: float,
    kbot: int,
    kfront: int,
    dca: float = _DCA_DEFAULT,
):
    """Frontal source (E3SM gw_cm_src).

    Launches a uniform Gaussian spectrum at LAUNCH interface ``kbot`` where
    the frontogenesis function ``frontgf`` exceeds ``frontgfc`` at the
    TRIGGER level ``kfront`` (E3SM tests the trigger at ``kfront`` ~600 hPa
    but launches at ``kbot`` ~500 hPa — they differ; codex iter-1 #2).
    Index k=0 top.

    Returns the launched stress (ncol, 2*pgwv+1, nlev+1), src/tend levels,
    projection vectors, projected winds, and phase speeds c (ncol, 2*pgwv+1).
    """
    ncol, nlev = u.shape
    # Spectrum has ``nwav = 2*pgwv + 1`` phase-speed bins; the per-wave axis
    # is built directly from ``pgwv`` (see the ``(ncol, nwav)`` shape comments).
    # kbot / kfront are 0-d traced integers (jit-safe).  All level access uses
    # dynamic gathers / a one-hot launch mask so nothing requires a Python int
    # (codex iter-2 #1 — int(argmin) on traced pressure broke under jit).
    kbot_i = jnp.asarray(kbot, dtype=jnp.int32)
    kfront_i = jnp.asarray(kfront, dtype=jnp.int32)
    klo_i = jnp.maximum(kbot_i - 1, 0)

    # Source-region winds = average of midpoints straddling kbot interface.
    # E3SM: usrc = 0.5*(u(:,kbot+1)+u(:,kbot)). With 0-based top-down, the
    # midpoints adjacent to interface kbot are (kbot-1, kbot).
    gather = lambda a, idx: jnp.take(a, idx, axis=1)   # (ncol,) dynamic gather
    usrc = 0.5 * (gather(u, klo_i) + gather(u, kbot_i))
    vsrc = 0.5 * (gather(v, klo_i) + gather(v, kbot_i))
    mag, xv, yv = source_direction(usrc, vsrc)

    ubm = u * xv[:, None] + v * yv[:, None]
    ubi = _interface_proj(ubm, mag)

    fav = _front_fav(pgwv, dc, c0, taubgnd, u.dtype, dca)   # (nwav,)
    # E3SM gw_front.F90:169 — launch_wave = frontgf(:,kfront) > frontgfc.
    launch = gather(frontgf, kfront_i) > frontgfc      # (ncol,) tested at kfront
    tau_launch = jnp.where(launch[:, None], fav[None, :], 0.0)  # (ncol, nwav)
    # Place launched stress at interface kbot via a one-hot mask (jit-safe).
    iface_onehot = (jnp.arange(nlev + 1) == kbot_i).astype(u.dtype)  # (nlev+1,)
    tau0 = tau_launch[:, :, None] * iface_onehot[None, None, :]

    # Phase speeds: cref + |ubi[kbot]| (E3SM gw_cm_src).
    ls = jnp.arange(-pgwv, pgwv + 1).astype(u.dtype)
    cref = ls * dc
    ubi_kbot = jnp.take(jnp.abs(ubi), kbot_i, axis=1)  # (ncol,)
    c = cref[None, :] + ubi_kbot[:, None]

    src_level = jnp.full((ncol,), kbot_i, dtype=jnp.int32)
    tend_level = jnp.full((ncol,), kbot_i, dtype=jnp.int32)
    return tau0, src_level, tend_level, xv, yv, c, ubm, ubi


# ---------------------------------------------------------------------------
# gw_beres_src: Beres (2004) convective source
# ---------------------------------------------------------------------------

def build_stand_in_mfcc(pgwv: int, dc: float, beres: E3SMBeresConfig, dtype):
    """Documented analytic STAND-IN ``mfcc`` mean-flux lookup table.

    *** NOT bit-faithful to Beres (2004). ***  The real E3SM source spectrum
    is an offline-generated lookup table ``mfcc(maxh, -maxuh:maxuh, -pgwv:pgwv)``
    stored in the ``gw_drag_file`` netcdf (``newmfspectra*.nc``, default
    namelist name ``Beres04_file``; variable name ``mfcc``; E3SM expects
    ``maxh = 20`` heating-depth bins [1..20 km], ``2*maxuh+1 = 81`` mean-wind
    bins [-40..40 m/s], and ``2*ngwv_file+1 = 81`` phase-speed bins with
    ``ngwv_file = 40``, sliced to ``-pgwv:pgwv`` at load via
    ``start=[1,1,ngwv_file-pgwv+1]``).  That table is NOT bundled here.

    This stand-in reproduces the *algorithm* with a clearly-labelled,
    physically-plausible placeholder so the convective scheme RUNS and is
    testable: a phase-speed Gaussian (width ``mfcc_c0``, peak ``mfcc_peak``)
    that grows monotonically with heating depth (factor
    ``1 + mfcc_hdepth_growth*(h-1)``) and is independent of mean wind ``uh``
    (the real table's uh-dependence is a Doppler shift the algorithm applies
    separately via the ground-relative cshift).  To recover bit-faithfulness,
    set ``beres.use_stand_in_table=False`` and pass the real ``mfcc_table``
    to ``gw_beres_src`` / ``e3sm_cam_gwd``.

    Returns
    -------
    mfcc : (maxh, 2*maxuh+1, 2*pgwv+1)
        ``mfcc[h-1, j, :]`` is the source spectrum for heating-depth index
        ``h`` (1-based -> ``h-1``) and mean-wind index ``uh`` (``j = uh +
        maxuh``).  Indexed exactly as E3SM ``mfcc(NINT(hdepth), NINT(uh), :)``
        with the 1-based ``hdepth`` / ``-maxuh:maxuh`` ``uh`` shifted to
        0-based Python.
    """
    maxh = beres.maxh
    maxuh = beres.maxuh
    # Phase-speed bin centres cref(l) = l*dc, l=-pgwv..pgwv (the per-wave axis
    # has length ``nwav = 2*pgwv + 1``; see the ``(nwav,)`` shape comments).
    ls = jnp.arange(-pgwv, pgwv + 1, dtype=dtype)
    cref = ls * dc                                          # (nwav,)
    base_spec = beres.mfcc_peak * jnp.exp(-(cref / beres.mfcc_c0) ** 2)
    base_spec = base_spec.at[pgwv].set(0.0)                 # prohibit c=0 wave
    h_idx = jnp.arange(1, maxh + 1, dtype=dtype)            # 1..maxh (km)
    h_growth = 1.0 + beres.mfcc_hdepth_growth * (h_idx - 1.0)  # (maxh,)
    # (maxh, nwav): depth-scaled spectrum.
    spec_h = h_growth[:, None] * base_spec[None, :]
    # uh dependence: amplitude factor 1 + mfcc_uh_slope*uh, where uh ranges
    # over the table columns [-maxuh, maxuh].  Default slope 0 -> uh-independent
    # (back-compatible); a non-zero slope makes the stand-in exercise the
    # uh table-column lookup (used by the oracle to validate uh_idx/uh_col).
    uh_vals = jnp.arange(-maxuh, maxuh + 1, dtype=dtype)    # (2*maxuh+1,)
    uh_factor = 1.0 + beres.mfcc_uh_slope * uh_vals         # (2*maxuh+1,)
    # mfcc[h, j, l] = spec_h[h, l] * uh_factor[j]
    mfcc = (spec_h[:, None, :] * uh_factor[None, :, None]).astype(dtype)
    return mfcc


def gw_beres_src(
    u: jax.Array,
    v: jax.Array,
    netdt: jax.Array,
    zm: jax.Array,
    lat: jax.Array,
    k700: int,
    mfcc: jax.Array,
    pgwv: int,
    dc: float,
    beres: E3SMBeresConfig,
):
    """Beres (2004) convective gravity-wave source (``gw_beres_src``).

    Faithful to ``components/eam/src/physics/cam/gw_convect.F90``.  Builds
    the launched phase-speed spectrum from the deep-convective heating
    profile: the heating depth ``hdepth`` (first continuously-positive
    ``netdt`` range from the surface, capped at ``z_heat_max``) and the
    maximum heating rate ``q0`` index the mean-flux lookup ``mfcc(hdepth,
    uh, c)``; the spectrum is Doppler-shifted to be ground-relative by the
    cell speed ``CS``, scaled by ``q0^2/AL``, and critical-level filtered
    (zeroed for ``Umin <= c <= Umax``).

    Index: k=0 top, k=nlev-1 surface; interfaces 0..nlev.

    Parameters
    ----------
    u, v : (ncol, nlev)   midpoint winds [m/s].
    netdt : (ncol, nlev)  convective heating rate [K/s] (>0 where heating).
    zm : (ncol, nlev)     midpoint heights [m].
    lat : (ncol,)         latitudes [rad].
    k700 : int            0-based midpoint index of the source-wind level
                          (E3SM k700: the layer whose top reference interface
                          is the last one above 700 hPa).  Traced int32 ok
                          (consumed via jnp.take).
    mfcc : (maxh, 2*maxuh+1, 2*pgwv+1)  mean-flux lookup table.
    pgwv, dc, beres : spectral half-width, bin width, Beres sub-config.

    Returns
    -------
    tau0    : (ncol, nwav, nlev+1) launched stress (set at maxi interface).
    src_level, tend_level : (ncol,) int interface indices (= maxi).
    xv, yv  : (ncol,) source unit vectors.
    c       : (ncol, nwav) phase speeds (= cref).
    ubm, ubi: projected winds (ncol,nlev)/(ncol,nlev+1).
    hdepth  : (ncol,) heating depth [km] (diagnostic).
    maxq0   : (ncol,) max heating rate [K/day] (diagnostic).
    launch_t : (ncol,) weight of the launch at interface ``src_level + 1``
              (the RULE 5 launch-level blend, #2569; 0 with hard indicators).
    """
    ncol, nlev = u.shape
    nwav = 2 * pgwv + 1
    maxuh = beres.maxuh
    maxh = beres.maxh
    dtype = u.dtype
    k700_i = jnp.asarray(k700, dtype=jnp.int32)
    # RULE 5 (#2545): width of the smooth integer staircases that replace
    # E3SM's NINT/INT of traced winds and heating depth (0 = exact E3SM).
    rw = beres.index_round_width
    validate_smoothing_width("index_round_width", rw)      # 0, or fp32-safe
    if rw > 1.0:
        raise ValueError(
            f"index_round_width must be 0 (E3SM NINT/INT) or in (0, 1] index "
            f"units; got {rw!r}.")

    # --- Source-wind direction from the 700 hPa winds (E3SM uses u(:,k700)).
    u700 = jnp.take(u, k700_i, axis=1)                     # (ncol,)
    v700 = jnp.take(v, k700_i, axis=1)
    mag700, xv, yv = source_direction(u700, v700)

    ubm = u * xv[:, None] + v * yv[:, None]                # (ncol, nlev)
    ubi = _interface_proj(ubm, mag700)                     # (ncol, nlev+1)

    # --- Heating range (E3SM gw_convect.F90:186-245).  Scanning up from the
    # surface (0-based top-down: k = nlev-1 .. 0), mini = first level with
    # netdt > 0, maxi = first level above it that is not heating; a level at
    # or above z_heat_max sets mini = maxi there (before mini) or maxi (after).
    # The range [maxi, mini] includes the non-heating maxi level.  A run that
    # reaches the model top unterminated launches nothing (E3SM's maxi stays
    # 0; the precondition is a model top above z_heat_max).
    # RULE 5 (#2569): each level's ``netdt > 0`` becomes the indicator
    # h = smoothstep_quintic(netdt/heating_ramp_width) (exactly 0 for
    # netdt <= 0 and 1 from the width up; width 0 = E3SM) and the scan a
    # survival recurrence over the two scan states, A (no heating found yet)
    # and B (in the run).  Treating the levels' indicators as independent,
    # it gives each level's probability of being mini (pm, on runs that
    # terminate), maxi (e) and in the range (r); every reader below takes
    # these weights, so all of them are E3SM exactly when h is 0/1.
    hw = beres.heating_ramp_width
    validate_smoothing_width("heating_ramp_width", hw)
    if hw == 0:
        h = (netdt > 0.0).astype(dtype)
    else:
        h = smoothstep_quintic(netdt / hw)
    win = zm >= beres.z_heat_max                           # hard: zm is not smoothed
    ks_idx = jnp.arange(nlev)

    # G[:, k] = P(a run in progress entering level k terminates at or above
    # k); top-down, G = 0 above the model top.
    def _term_step(g_above, k):
        g = jnp.where(win[:, k], 1.0, (1.0 - h[:, k]) + h[:, k] * g_above)
        return g, g_above                                  # emit G above level k

    _, g_above = jax.lax.scan(_term_step, jnp.zeros((ncol,), dtype), ks_idx)
    g_above = g_above.T                                    # (ncol, nlev)

    def _range_step(carry, k):
        a, b = carry                                       # P(state A), P(state B)
        hk, wk, gk = h[:, k], win[:, k], g_above[:, k]
        pm = jnp.where(wk, a, a * hk * gk)                 # mini here, run terminates
        e = jnp.where(wk, a + b, b * (1.0 - hk))           # maxi here
        r = jnp.where(wk, a + b, (a + b) * hk * gk + b * (1.0 - hk))
        a_new = jnp.where(wk, 0.0, a * (1.0 - hk))
        b_new = jnp.where(wk, 0.0, (a + b) * hk)
        return (a_new, b_new), (pm, e, r)

    one = jnp.ones((ncol,), dtype)
    _, (pm, e, r) = jax.lax.scan(
        _range_step, (one, jnp.zeros((ncol,), dtype)), ks_idx[::-1])
    pm, e, r = (x[::-1].T for x in (pm, e, r))             # (ncol, nlev), top-down
    found = jnp.sum(e, axis=1)                             # P(the range exists)

    # E3SM hdepth = (zm(maxi) - zm(mini))/1000 [km]; 0 when nothing is found.
    hdepth = jnp.sum((e - pm) * zm, axis=1) / 1000.0
    hdepth = jnp.minimum(hdepth, float(maxh))
    hdepth = hdepth * beres.hdepth_scaling_factor

    # --- Max heating q0 over the range, from E3SM's q0 = 0 start
    # (gw_convect.F90:153, :222-227).  RULE 5 (#2569): each level enters as
    # the candidate r_k*netdt_k with weight r_k (the start value 0 with weight
    # 1), so a level leaving the range fades out in value AND weight: a weight
    # alone would let a tiny r_k carry a large netdt_k into the soft max
    # (log r_k is a weak penalty).  The soft max is the weighted log-sum-exp
    # (1/s)*log(1 + sum_k r_k*exp(s*r_k*netdt_k)), s = q0_max_sharpness [s/K]:
    # exactly 0 with no range, above the max by at most ln(n_range + 1)/s.
    # inf = the max of the same candidates, E3SM's max when r is 0/1.
    qs = beres.q0_max_sharpness
    if isinstance(qs, bool) or not isinstance(qs, (int, float)) or not qs > 0.0:
        raise ValueError(f"q0_max_sharpness must be > 0 (inf = E3SM); got {qs!r}.")
    q_cand = jnp.concatenate([jnp.zeros((ncol, 1), dtype), r * netdt], axis=1)
    if math.isinf(qs):
        q0 = jnp.max(q_cand, axis=1)
    else:
        validate_smoothing_width("q0_max_sharpness (as 1/sharpness)", 1.0 / qs)
        q0 = jax.nn.logsumexp(qs * q_cand, axis=1,
                              b=jnp.concatenate([one[:, None], r], axis=1)) / qs
    maxq0 = q0 * 24.0 * 3600.0  # coeff-ok: hours/day x s/hr -> K/day diagnostic
    q0 = q0 * beres.cf                                     # convert to source amp

    # Cell speed CS (integer, ground-relative shift).
    ubm700 = jnp.take(ubm, k700_i, axis=1)                 # (ncol,)
    cs_f = jnp.sign(ubm700) * jnp.maximum(
        jnp.abs(ubm700) - beres.storm_speed_min, 0.0
    )
    # E3SM truncates CS to an integer (``int(sign(...))``); CAM6
    # (gw_convect.F90:217) keeps it real.  Static Python switch.
    cs = smooth_trunc(cs_f, rw) if beres.storm_speed_truncate else cs_f

    # Range-mean wind uh = sum_range ubm/(mini-maxi+1); the denominator
    # sum(r) + (1 - found) is the range length when found (an integer >= 1)
    # and 1 when not (uh = 0, E3SM's start value), and >= 1 in between.
    uh = jnp.sum(r * ubm, axis=1) / (jnp.sum(r, axis=1) + (1.0 - found))
    uh = uh - cs
    uh = jnp.clip(uh, -float(maxuh), float(maxuh))

    # Speeds for critical-level filtering (min/max projected wind in range),
    # from E3SM's sentinels +-pgwv*dc (the value of an empty range).  RULE 5
    # (#2569): each level enters as r_k*ubm_k + (1 - r_k)*sentinel with
    # weight r_k (the q0 form above), E3SM's masked min/max when r is 0/1.
    ks = beres.crit_minmax_sharpness
    if isinstance(ks, bool) or not isinstance(ks, (int, float)) or not ks > 0.0:
        raise ValueError(f"crit_minmax_sharpness must be > 0 (inf = E3SM); got {ks!r}.")

    def cand(sentinel):                                  # (ncol, nlev + 1)
        return jnp.concatenate([r * ubm + (1.0 - r) * sentinel,
                                jnp.full((ncol, 1), sentinel, dtype)], axis=1)

    if math.isinf(ks):
        umin = jnp.min(cand(pgwv * dc), axis=1)
        umax = jnp.max(cand(-pgwv * dc), axis=1)
    else:
        # RULE 5 (#2545, vote 3-0): log-sum-exp soft min/max; overestimates
        # |extremum| by <= ln(n+1)/ks.  1/ks is the soft extremum's width
        # [m/s]: the same fp32-safe range as every RULE 5 width (codex review
        # 2: 1e-50 / 1e40 gave NaN).
        validate_smoothing_width("crit_minmax_sharpness (as 1/sharpness)", 1.0 / ks)
        wts = jnp.concatenate([r, one[:, None]], axis=1)
        umin = -jax.nn.logsumexp(-ks * cand(pgwv * dc), axis=1, b=wts) / ks
        umax = jax.nn.logsumexp(ks * cand(-pgwv * dc), axis=1, b=wts) / ks

    # --- Table lookup.  E3SM: tau0 = mfcc(NINT(hdepth), NINT(uh), :).
    # Round-half-away-from-zero like Fortran NINT.  NOTE (codex beres-1 #2):
    # E3SM caps hdepth at maxh BEFORE applying hdepth_scaling_factor and then
    # indexes mfcc(NINT(hdepth),...) WITHOUT a second cap; with a scaling
    # factor > 1 this could push NINT(hdepth) past maxh and read out of bounds
    # (E3SM relies on the namelist keeping it in range).  We instead clip the
    # table ROW index to [1, maxh] (a deliberate, documented safety guard) so
    # the gather is always valid and jit/grad-safe.  For the default
    # hdepth_scaling_factor == 1 this clip is a no-op and the lookup is
    # bit-identical to E3SM.
    if beres.hd_index_rule not in ("nint", "nearest_grid"):
        raise ValueError(
            f"Unknown E3SMBeresConfig.hd_index_rule {beres.hd_index_rule!r}; "
            "expected 'nint' (E3SM) or 'nearest_grid' (CAM6)."
        )
    if beres.spectrum_shift not in ("circular", "end_off"):
        raise ValueError(
            f"Unknown E3SMBeresConfig.spectrum_shift {beres.spectrum_shift!r}; "
            "expected 'circular' (E3SM cshift) or 'end_off' (CAM6 eoshift)."
        )
    shift_rows = _cshift_rows if beres.spectrum_shift == "circular" else _eoshift_rows
    if rw == 0:
        if beres.hd_index_rule == "nint":
            h_idx = _nint(hdepth)                              # 1..maxh (km)
        elif beres.hd_index_rule == "nearest_grid":
            # CAM6 index_of_nearest on hd = 1..maxh km: interfaces at k + 0.5,
            # idx = 1 + count(hdepth > interface)  (exact ties -> lower row).
            interfaces = jnp.arange(1, maxh, dtype=dtype) + 0.5    # (maxh-1,)
            h_idx = 1 + jnp.sum(hdepth[:, None] > interfaces[None, :], axis=1)
        h_idx = jnp.clip(h_idx, 1, maxh)
        h_row = (h_idx - 1).astype(jnp.int32)                  # 0-based table row
        uh_idx = _nint(uh)
        uh_idx = jnp.clip(uh_idx, -maxuh, maxuh)
        uh_col = (uh_idx + maxuh).astype(jnp.int32)            # 0-based table col
        # gather per column: mfcc[h_row, uh_col, :] -> (ncol, nwav)
        tau0 = mfcc[h_row, uh_col, :]                          # (ncol, nwav)

        # Doppler shift so the spectrum is ground-relative by -nint(CS/dc):
        # E3SM ``cshift`` (wraps) or CAM6 ``eoshift`` (zero fill).
        shift = -_nint(cs / dc).astype(jnp.int32)              # (ncol,)
        if beres.spectrum_shift == "circular":
            tau0 = _cshift_rows(tau0, shift)
        elif beres.spectrum_shift == "end_off":
            tau0 = _eoshift_rows(tau0, shift)

        # Adjust magnitude by q0^2/AL.
        tau0 = tau0 * (q0 * q0 / beres.al)[:, None]

        # Critical-level filtering: zero tau0 for Umini <= l <= Umaxi (bounds
        # guard below).
        umini = jnp.maximum(_nint(umin / dc), -pgwv).astype(jnp.int32)  # (ncol,)
        umaxi = jnp.minimum(_nint(umax / dc), pgwv).astype(jnp.int32)
        ls = jnp.arange(-pgwv, pgwv + 1)[None, :]              # (1, nwav) wave index
        # E3SM gw_convect.F90:293-295 guards the slice with ``if (Umaxi > Umini)``,
        # so equal bounds zero NOTHING; CAM6 gw_convect.F90:285 slices
        # unconditionally, and ``tau0(Umini:Umaxi) = 0`` with equal bounds zeroes
        # ONE bin.  The E3SM rule goes with the E3SM ``cshift`` spectrum
        # (spectrum_shift="circular"), the CAM6 rule with ``eoshift``.
        if beres.spectrum_shift == "circular":
            bounds_ok = umaxi[:, None] > umini[:, None]
        else:
            bounds_ok = umaxi[:, None] >= umini[:, None]
        crit_mask = (
            bounds_ok
            & (ls >= umini[:, None])
            & (ls <= umaxi[:, None])
        )                                                      # (ncol, nwav)
        tau0 = jnp.where(crit_mask, 0.0, tau0)
    else:
        # RULE 5 (#2545): every NINT above becomes the C2 staircase
        # smooth_round (width rw, in index units) and every integer lookup /
        # shift / bin bound a linear blend of the two neighbouring integers,
        # exact wherever the staircase is flat.  Clamps to the integer table
        # bounds act BEFORE rounding (equal to E3SM's clamp after NINT), so
        # their kinks sit on flat steps.  The nint/nearest_grid row rules
        # differ only at exact half-km ties, a measure-zero set here.
        h_r = smooth_round(jnp.clip(hdepth, 1.0, float(maxh)), rw) - 1.0
        uh_r = smooth_round(jnp.clip(uh, -float(maxuh), float(maxuh)), rw) + maxuh

        def take_hu(ui):                                 # (ncol,) -> (ncol, nwav)
            ui = jnp.clip(ui, 0, 2 * maxuh)
            return blend_integer_index(
                h_r, lambda hi: mfcc[jnp.clip(hi, 0, maxh - 1), ui, :])

        tau0 = blend_integer_index(uh_r, take_hu)       # (ncol, nwav)
        shift_r = -smooth_round(cs / dc, rw)
        tau0 = blend_integer_index(shift_r, lambda k: shift_rows(tau0, k))
        tau0 = tau0 * (q0 * q0 / beres.al)[:, None]
        # The filter keeps E3SM's integer mask (incl. its bounds guard) and
        # blends the masks of the neighbouring integer bounds, so it is exact
        # on flat steps and C2 where both bounds move at once (codex vote 1).
        umini_r = smooth_round(jnp.maximum(umin / dc, -float(pgwv)), rw)
        umaxi_r = smooth_round(jnp.minimum(umax / dc, float(pgwv)), rw)
        ls = jnp.arange(-pgwv, pgwv + 1)[None, :]
        strict = beres.spectrum_shift == "circular"

        def crit_mask(lo, hi):                           # E3SM/CAM6 integer mask
            ok = (hi > lo) if strict else (hi >= lo)
            return (ok[:, None] & (ls >= lo[:, None]) & (ls <= hi[:, None])).astype(dtype)

        crit = blend_integer_index(
            umini_r, lambda lo: blend_integer_index(umaxi_r, lambda hi: crit_mask(lo, hi)))
        tau0 = tau0 * (1.0 - crit)

    # Only launch where hdepth >= hdepth_min and |lat| < pi/2 (E3SM gate).
    # RULE 5 (#2569): the depth gate ramps by smoothstep_quintic over
    # [hdepth_min - hdepth_gate_width, hdepth_min] (E3SM's value kept at and
    # above the threshold); width 0 = E3SM.  The latitude test is geometry.
    gw_ = beres.hdepth_gate_width
    validate_smoothing_width("hdepth_gate_width", gw_)
    if gw_ == 0:
        gate = (hdepth >= beres.hdepth_min_km).astype(dtype)
    else:
        gate = smoothstep_quintic((hdepth - beres.hdepth_min_km) / gw_ + 1.0)
    gate = jnp.where(jnp.abs(lat) < (0.5 * math.pi), gate, 0.0)
    tau_launch = tau0 * gate[:, None]                      # (ncol, nwav)

    # Place launched stress at interface maxi via one-hot (jit-safe), and set
    # src/tend levels = maxi.  E3SM uses the 1-based midpoint index ``maxi``
    # directly as an INTERFACE index in tau(:,:,maxi) / src_level=maxi.  In our
    # 0-based top-down convention E3SM's interface index ``maxi`` is the
    # interface BELOW our midpoint ``maxi`` (0-based), i.e. our interface
    # ``maxi + 1``.  Non-launching columns get interface nlev and carry zero
    # tau.  RULE 5 (#2569): the launch interface is the expected one over the
    # scans that find a range, x = sum_k e_k*(k + 1)/found (nlev when none
    # does; tau is then 0), made a C2 staircase by smooth_round(x,
    # index_round_width); ``launch_t`` is the weight of the interface below
    # (src_level + 1), which e3sm_cam_gwd blends in.  maxi < mini <= nlev - 1
    # keeps x <= nlev - 1, so a launching blend never reaches the surface
    # interface, where the fixer has no region below the source (codex
    # review 2).  With 0/1 indicators x is an integer and launch_t = 0.
    # found below sqrt(tiny) counts as none, so d x/d found ~ 1/found^2 stays
    # finite in fp32 (codex review 3: NaN gradient at found ~ 1e-24); there
    # q0 <= found*max(netdt), so tau ~ found^2 and the switch is invisible.
    has = found > float(jnp.finfo(dtype).tiny) ** 0.5
    x = jnp.where(has, jnp.sum(e * (ks_idx + 1.0), axis=1) / jnp.where(has, found, 1.0),
                  float(nlev))
    x = jnp.clip(smooth_round(x, rw), 0.0, float(nlev))   # rw 0: NINT
    lo = jnp.floor(x)
    launch_t = x - lo
    src_iface = lo.astype(jnp.int32)                       # (ncol,)
    iface_idx = jnp.arange(nlev + 1)[None, :]              # (1, nlev+1)
    iface_onehot = (iface_idx == src_iface[:, None]).astype(dtype)
    tau0_full = tau_launch[:, :, None] * iface_onehot[:, None, :]

    src_level = src_iface
    tend_level = src_iface
    # Phase speeds: just the reference speeds (E3SM c = spread(cref,...)).
    cref = (jnp.arange(-pgwv, pgwv + 1, dtype=dtype) * dc)[None, :]
    c = jnp.broadcast_to(cref, (ncol, nwav))
    return (tau0_full, src_level, tend_level, xv, yv, c, ubm, ubi, hdepth, maxq0,
            launch_t)


def _nint(x: jax.Array) -> jax.Array:
    """Fortran NINT: round half away from zero (int32)."""
    return jnp.sign(x) * jnp.floor(jnp.abs(x) + 0.5)


def _eoshift_rows(a: jax.Array, shift: jax.Array) -> jax.Array:
    """Fortran ``eoshift(array, SHIFT)`` per row: element ``i`` receives
    ``a[i + SHIFT]`` when that index exists, else 0 (no wrap).  Same index
    arithmetic as :func:`_cshift_rows` with zero fill; gather-based so it is
    jit/vmap/grad-safe."""
    ncol, n = a.shape
    cols = jnp.arange(n)[None, :]                          # (1, n)
    src = cols + shift[:, None]                            # (ncol, n)
    valid = (src >= 0) & (src < n)
    src_safe = jnp.clip(src, 0, n - 1).astype(jnp.int32)
    return jnp.where(valid, jnp.take_along_axis(a, src_safe, axis=1), 0.0)


# CESM/E3SM inputdata atm/waccm/gw/newmfspectra40_dc25.nc (svn rev 15), the only
# Beres table this port is certified against (oracle fixture gw_beres_table).
MFCC_TABLE_SHA256 = "8f1528d85b3642b5024ba186f45720ecaf7998adcf9fbcb9cd21399c67d3cc16"


@functools.lru_cache(maxsize=4)
def load_mfcc_table(path: str, pgwv: int, allow_unpinned: bool = False):
    """Load the offline Beres lookup table the way ``gw_init_beres`` does.

    The file's sha256 must equal ``MFCC_TABLE_SHA256`` (a structurally valid
    but different table would otherwise run silently); ``allow_unpinned=True``
    is the explicit opt-out for synthetic test tables.

    The netcdf (``newmfspectra40_dc25.nc``) stores ``mfcc(PS, MW, HD)`` in the
    file's (C-order) dimension list, which Fortran reads column-major into
    ``mfcc(HD, -maxuh:maxuh, -ngwv:ngwv)`` with the phase-speed axis SUBSET
    ``start=[1, 1, ngwv_file-ngwv+1]`` (gw_drag.F90:1099-1101).  In NumPy the
    same array is ``data[ps, mw, hd]``; the kernel wants
    ``(maxh, 2*maxuh+1, 2*pgwv+1)`` indexed ``[hd-1, uh+maxuh, l+pgwv]``, so
    this transposes to ``(hd, mw, ps)`` and slices ``ps`` to
    ``[ngwv_file-pgwv, ngwv_file+pgwv]`` inclusive.  Cached per (path, pgwv);
    returns a float64 NumPy array (a trace-time constant for the closures).
    """
    import hashlib

    import numpy as np
    import xarray as xr

    if not allow_unpinned:
        with open(path, "rb") as fh:
            digest = hashlib.sha256(fh.read()).hexdigest()
        if digest != MFCC_TABLE_SHA256:
            raise ValueError(
                f"mfcc table {path!r}: sha256 {digest} is not the pinned CESM "
                f"newmfspectra40_dc25.nc ({MFCC_TABLE_SHA256}); pass "
                f"allow_unpinned=True only for a deliberate non-production table")
    with xr.open_dataset(path) as ds:
        var = ds["mfcc"]
        dims = tuple(var.dims)
        if set(dims) != {"PS", "MW", "HD"}:
            raise ValueError(
                f"mfcc table {path!r}: expected dims (PS, MW, HD), got {dims}")
        data = np.asarray(var.transpose("HD", "MW", "PS").values, dtype=np.float64)
        hd = np.asarray(ds["HD"].values, dtype=np.float64)
    maxh, n_mw, n_ps = data.shape
    if n_mw % 2 != 1 or n_ps % 2 != 1:
        raise ValueError(
            f"mfcc table {path!r}: MW/PS dims must be odd (symmetric about 0), "
            f"got MW={n_mw}, PS={n_ps}")
    ngwv_file = (n_ps - 1) // 2
    if ngwv_file < pgwv:
        raise ValueError(
            f"mfcc table {path!r}: PS half-width {ngwv_file} does not cover "
            f"the model's pgwv={pgwv} (gw_init_beres shr_assert)")
    if not np.allclose(hd, np.arange(1, maxh + 1)):
        raise ValueError(
            f"mfcc table {path!r}: HD axis must be 1..{maxh} km (the kernel "
            f"indexes rows by NINT(hdepth [km])), got {hd}")
    lo = ngwv_file - pgwv
    tbl = np.ascontiguousarray(data[:, :, lo:lo + 2 * pgwv + 1])
    tbl.setflags(write=False)                              # shared lru_cache object
    return tbl


def _ref_level_index(p_ref_half, p_target, lo, hi):
    """E3SM gw_init level rule on the REFERENCE interfaces ``pref_edge``.

    The 0-based index of the LAST reference interface with ``pref < p_target``
    (``p_ref_half`` increases top-down).  That is E3SM's ``kbotbg =
    maxloc(pref_edge, pref_edge < 50000) - 1`` (gw_drag.F90:346) as an
    interface index, and, read as a 0-based MIDPOINT index, E3SM's 1-based
    ``kfront`` / ``k700`` (``if (pref_edge(k+1) < p) kidx = k+1``,
    gw_drag.F90:417-420, :453-456; CAM6 gw_drag.F90:871-874 is the same
    rule).  ``[lo, hi]`` is the pre-existing index clip: it binds only when
    fewer than ``lo + 1`` reference interfaces lie above ``p_target`` (or
    none lie below), which no legoESM grid reaches.  Static per grid, so
    the index carries no gradient, as in E3SM.
    """
    k = jnp.sum(p_ref_half < p_target) - 1
    return jnp.clip(k, lo, hi).astype(jnp.int32)


def _source_level_index(p_ref_half, nlev, p_target, rule):
    """0-based midpoint index of the Beres source wind level (E3SM ``k700``).

    ``"interface_below_p"`` (E3SM gw_drag.F90:453-456 and CAM6
    gw_drag.F90:871-874, the same rule): the LOWEST midpoint whose top
    reference interface has ``pref < p_target``.  The former
    ``"nearest_midpoint"`` option (column-mean pressure nearest
    ``p_target``) has no counterpart in either oracle and now raises.
    """
    if rule == "nearest_midpoint":
        raise ValueError(
            "E3SMBeresConfig.source_level_rule='nearest_midpoint' is not an "
            "E3SM or CAM6 rule (both pick the last reference interface above "
            "source_wind_p, gw_drag.F90:453-456); use 'interface_below_p'."
        )
    if rule != "interface_below_p":
        raise ValueError(
            f"Unknown E3SMBeresConfig.source_level_rule {rule!r}; expected "
            "'interface_below_p'."
        )
    return _ref_level_index(p_ref_half, p_target, 0, nlev - 1)


def _cshift_rows(a: jax.Array, shift: jax.Array) -> jax.Array:
    """Per-row circular shift matching Fortran ``cshift(a, shift)``.

    Fortran ``cshift(array, SHIFT)`` moves element ``i`` to ``i-SHIFT``
    (positive SHIFT = leftward/toward lower index, wrapping).  ``a`` is
    (ncol, n); ``shift`` is (ncol,) int.  Implemented with a gather so it is
    jit/vmap/grad-safe.
    """
    ncol, n = a.shape
    cols = jnp.arange(n)[None, :]                          # (1, n)
    src = jnp.mod(cols + shift[:, None], n)                # (ncol, n)
    return jnp.take_along_axis(a, src.astype(jnp.int32), axis=1)


# ---------------------------------------------------------------------------
# gw_drag_prof: the spectral solver (momentum path)
# ---------------------------------------------------------------------------

def gw_drag_prof(
    tau_launch: jax.Array,
    c: jax.Array,
    src_level: jax.Array,
    tend_level: jax.Array,
    t: jax.Array,
    ti: jax.Array,
    piln: jax.Array,
    rhoi: jax.Array,
    nm: jax.Array,
    ni: jax.Array,
    ubm: jax.Array,
    ubi: jax.Array,
    xv: jax.Array,
    yv: jax.Array,
    dpm: jax.Array,
    rdpm: jax.Array,
    lat: jax.Array,
    effgw: float,
    dt: float,
    cfg: E3SMCAMConfig,
    orographic_only: bool,
    do_taper: bool = False,
    alpha_iface: jax.Array | None = None,
    *,
    softmin_sharpness: float | None = None,
    crit_level_sharpness: float | None = None,
    crit_level_floor: float = 0.0,
    tndmax_per_day: float | None = None,
    umcfac_abs_width: float = 0.0,
    umcfac_sign_width: float = 0.0,
    taumin_ramp_width: float = 0.0,
):
    """Stress-profile + tendency solver, faithful to ``gw_drag_prof``.

    Index: k=0 top (= ktop), k=nlev-1 surface; interfaces 0..nlev.

    KNOWN DIFFERENCE (#2567, RULE 0; vote 3-0): where a layer's raw stress
    divergence ``ubtl`` is negative, E3SM v3.0.1 applies ``sign(ubtl, c-u)``
    = ``|ubtl|*sgn(c-u)`` (gw_common.F90:649) while carrying the signed
    ``ubtl`` to the interface below (:671), so its column deposits momentum
    the stress profile does not supply.  The port applies ``sgn(c-u)*ubtl``
    (smooth sign: ``tanh*ubtl``), whose column deposit equals the stress
    divergence to round-off.  The carry is E3SM's at width 0 (CAM's
    ``abs(gwut)`` carry is a different code base).  Measured with
    ``scripts/validate/oracle/gw_spec_e3sm/neg_div_probe.py`` on a constructed
    column whose launched stress grows upward below the source: du/dt differs
    from E3SM by 3.9 % of the column maximum (13 % with c near u), and E3SM's
    column deposit is +0.0155 against a stress divergence of -0.0045 Pa.  No
    E3SM source reaches it: the stress is non-increasing above the source,
    and each source sets tend_level = src_level (frontal, Beres) or launches
    uniform stress between them (orographic); the oracle fixture's
    arms meet no negative divergence (hard limit and default).  Not in
    production (mcfarlane.py has its own tendency loop).

    Parameters
    ----------
    tau_launch : (ncol, nwav, nlev+1) launched stress (source level set).
    c          : (ncol, nwav) phase speeds.
    src_level, tend_level : (ncol,) int interface indices.
    t, nm, ubm, dpm, rdpm : (ncol, nlev) midpoint fields.
    ti, piln, rhoi, ni, ubi : (ncol, nlev+1) interface fields.
    xv, yv : (ncol,) source unit vectors.
    alpha_iface : (ncol, nlev+1) or None
        Height-dependent Newtonian-cooling coefficient [1/s] at interfaces
        (E3SM ``alpha(0:pver)``).  ``None`` -> uniform ``cfg.alpha_newtonian``
        at every interface (the default clean-oracle behaviour).
    softmin_sharpness, crit_level_sharpness, crit_level_floor : optional
        Smoothing from the caller's sharpness fields (``lindzen.py``,
        ``e3sm_cam_gwd``): a p-norm smooth min (p = ``softmin_sharpness``) for
        ``min(taudmp, tausat)`` and for the tendency limiters (orographic
        saturation, ``umcfac``, ``tndmax``; #2241), and, in the form ``mcfarlane.py`` uses, a smooth XNOR of the two
        ``(u - c) - crit_level_floor`` sign tests for the critical level.
        Each reduces to the E3SM hard switch at infinite sharpness (floor 0).
        ``None`` (default) = the exact E3SM kinks, unchanged.
    umcfac_abs_width, umcfac_sign_width, taumin_ramp_width : float
        RULE 5 (#2241) widths [m/s, m/s, Pa]: ``(c-u)*tanh((c-u)/w)`` for the
        ``|c - u|`` of the ``umcfac`` limit, ``tanh((c-u)/ws)`` for the
        sign the tendency takes, and ``tau*smoothstep_quintic(
        (tau - taumin)/w)`` for the ``taumin`` zeroing of ``tausat``/``taudmp``
        (the stress cap's p-norm then takes eps 0).  ``0.0`` (default) = E3SM.
    tndmax_per_day : optional
        Tendency ceiling [m/s/day] overriding the E3SM value selected by
        ``orographic_only`` (500 orographic-only, else ``cfg.tndmax_per_day``).

    Returns
    -------
    tau   : (ncol, nwav, nlev+1) final stress profile.
    utgw  : (ncol, nlev) zonal wind tendency [m/s^2].
    vtgw  : (ncol, nlev) meridional wind tendency [m/s^2].
    gwut  : (ncol, nlev, nwav) per-wave tendency (for ediff).
    """
    ncol, nwav, _ = tau_launch.shape
    nlev = ubm.shape[1]
    # E3SM keys the orographic-only code paths (the analytic (u-c)^3 tendency
    # cap and the deferred efficiency/taper application) on the global
    # ``orographic_only`` flag, NOT on the wave count.  Pass it explicitly so
    # a single-wave non-orographic call is not silently routed through the
    # orographic branch (codex iter-1 finding #7).
    is_oro = orographic_only
    validate_smoothing_width("umcfac_abs_width", umcfac_abs_width)
    validate_smoothing_width("umcfac_sign_width", umcfac_sign_width)
    validate_smoothing_width("taumin_ramp_width", taumin_ramp_width)

    def zero_below_taumin(tau):
        return zero_at_or_below(tau, cfg.taumin, taumin_ramp_width)

    # the ramp leaves stresses in (0, taumin], so the cap's eps contract
    # (inputs <= eps zeroed) needs eps 0 there (pnorm_smooth_min docstring).
    cap_eps = cfg.taumin if taumin_ramp_width == 0.0 else 0.0

    effkwv = cfg.kwv * cfg.fcrit2
    rog = constants.R_d / constants.g
    gravit = constants.g
    kwv = cfg.kwv
    # E3SM: tndmax = 400/86400 for spectral (multi-source), 500/86400 when
    # orographic_only (gw_common.F90:156).  (codex iter-1 finding #4)
    if tndmax_per_day is None:
        tndmax_per_day = _TNDMAX_ORO_PER_DAY if orographic_only else cfg.tndmax_per_day
    tndmax = tndmax_per_day / 86400.0
    # Newtonian cooling: a height profile (E3SM alpha(k)) when supplied, else
    # a single uniform value at every interface.  alpha_arr is (ncol, nlev+1).
    if alpha_iface is None:
        alpha_arr = jnp.full((ncol, nlev + 1), cfg.alpha_newtonian, dtype=t.dtype)
    else:
        alpha_arr = alpha_iface

    # Polar taper applied to the tendency (E3SM ptaper = cos(lat) when
    # do_taper, else 1).  (codex iter-1 finding #3)
    ptaper = jnp.cos(lat) if do_taper else jnp.ones((ncol,))

    # interface index array 0..nlev; src_level/tend_level are interface idx.
    # E3SM scans k = maxval(src_level)-1 .. ktop (=0), i.e. from the interface
    # just above the source upward to the top. With src_level=nlev (surface
    # interface) the first computed interface is nlev-1.

    # ---- Bottom-up stress profile via lax.scan over interface index. ----
    # carry: tau at interface k+1 (below), shape (ncol, nwav).
    # We iterate k from nlev-1 down to 0.
    # scan index j = 0..nlev-1 maps to k = nlev-1-j.

    c_col = c                                   # (ncol, nwav)
    # source-active mask per column at interface k: src_level > k means the
    # interface is ABOVE the source (E3SM `where (src_level > k)`).  At and
    # below the source (k >= src_level) the stress stays at the launched
    # value (the launched stress is uniform there, so it carries through).
    tau_launched_iface = tau_launch              # (ncol, nwav, nlev+1)

    def stress_step(carry, j):
        tau_below = carry                        # (ncol, nwav) at interface k+1
        k = nlev - 1 - j                         # interface index 0..nlev-1
        active = (src_level > k)[:, None]        # (ncol,1)

        ubi_k = ubi[:, k][:, None]               # (ncol,1)
        ubi_kp1 = ubi[:, k + 1][:, None]
        ubmc = ubi_k - c_col                     # (ncol,nwav)  (u-c) at k
        ubmc_below = ubi_kp1 - c_col             # (u-c) at k+1

        tausat = jnp.abs(
            effkwv * rhoi[:, k][:, None] * ubmc ** 3
            / (2.0 * ni[:, k][:, None])
        )
        if crit_level_sharpness is None:
            same_sign = (ubmc * ubmc_below) > 0.0
            tausat = jnp.where(same_sign, tausat, 0.0)
        else:
            # Smooth XNOR of the two sign tests (mcfarlane.py form).
            s_top = jax.nn.sigmoid(crit_level_sharpness * (ubmc - crit_level_floor))
            s_bot = jax.nn.sigmoid(
                crit_level_sharpness * (ubmc_below - crit_level_floor))
            tausat = tausat * (s_top * s_bot + (1.0 - s_top) * (1.0 - s_bot))
            # E3SM's strict test (product > 0) fails at an exactly zero wind,
            # where the sigmoids sit at 1/2 for any sharpness.
            tausat = jnp.where(ubmc * ubmc_below == 0.0, 0.0, tausat)
        tausat = zero_below_taumin(tausat)

        # diffusivity: d = max(dback, dscal*dsat) over waves.  alpha is the
        # Newtonian-cooling coefficient at interface k (E3SM alpha(k)).
        alpha_k = alpha_arr[:, k][:, None]       # (ncol,1)
        ni_k = ni[:, k][:, None]
        ti_k = ti[:, k][:, None]
        dsat = (ubmc / ni_k) ** 2 * (
            effkwv * ubmc ** 2 / (rog * ti_k * ni_k) - alpha_k
        )
        ratio = tau_below / (tausat + cfg.taumin)
        if softmin_sharpness is None:
            dscal = jnp.minimum(1.0, ratio)
            d_waves = jnp.where(active, dscal * dsat, -jnp.inf)
            d = jnp.maximum(cfg.dback, jnp.max(d_waves, axis=1, keepdims=True))
        else:
            # RULE 5 (#2241): the p-norm smooth min for dscal and the p-norm
            # smooth max (dback^p + sum_waves x^p)^(1/p) over the positive
            # parts x for d, scaled by the hard max so x^p cannot overflow
            # (the scale cancels exactly).  Exact at p -> inf.
            dscal = pnorm_smooth_min(ratio, jnp.ones_like(ratio), softmin_sharpness, 0.0)
            x = jnp.where(active, jnp.maximum(dscal * dsat, 0.0), 0.0)
            scale = jnp.maximum(cfg.dback, jnp.max(x, axis=1, keepdims=True))
            ok = scale > 0.0
            safe = jnp.where(ok, scale, 1.0)
            # the power's argument is >= 1 where ok (the max term is 1); 1.0
            # elsewhere keeps 0**(1/p) and its infinite derivative out of AD.
            inner = jnp.where(ok, (cfg.dback / safe) ** softmin_sharpness
                              + jnp.sum((x / safe) ** softmin_sharpness, axis=1, keepdims=True),
                              1.0)
            d = jnp.where(ok, safe * inner ** (1.0 / softmin_sharpness), 0.0)

        # stress this interface: min(taudmp, tausat).
        # E3SM: wrk = -2*mi*rog*t(k+1)*(piln(k+1)-piln(k)) where t(k+1) is the
        # midpoint below interface k and (piln(k+1)-piln(k)) spans the layer
        # below interface k.  In 0-based top-down: midpoint below interface k
        # is t[k]; the layer below interface k spans interfaces k..k+1, so the
        # piln difference is piln[k+1]-piln[k].
        ubmc2 = jnp.maximum(ubmc ** 2, cfg.ubmc2mn)
        mi = ni_k / (2.0 * kwv * ubmc2) * (alpha_k + ni_k ** 2 / ubmc2 * d)
        # Sign convention: ``mi`` is Im(m), the wave-damping rate; it must be
        # >= 0 so the damping factor exp(-2*mi*...) NEVER amplifies stress
        # upward.  DEFENSIVE floor: ``mi ∝ (alpha + ni^2/ubmc2 * d)`` and in
        # the orographic path ``d = max(dback, dscal*dsat)`` with ``dscal<=1``,
        # so the negative ``-alpha`` inside ``dsat`` is scaled down before being
        # added back to ``+alpha`` and ``mi`` stays >= 0 for every reachable
        # ``(alpha, dback)`` (an empirical sweep confirmed the floor does not
        # bind here).  It guards a HYPOTHETICAL inverted-diffusivity config
        # where ``d`` is forced so negative that ``ni^2/ubmc2 * d < -alpha``,
        # which would make ``exp(-2*mi*...) > 1`` (anti-dissipative); the unit
        # test ``test_gwd_damping_factor_never_amplifies_stress`` exercises that
        # forced regime.  Floor at 0 so the column is always a momentum sink.
        mi = jnp.maximum(mi, 0.0)
        wrk = -2.0 * mi * rog * t[:, k][:, None] * (
            piln[:, k + 1][:, None] - piln[:, k][:, None]
        )
        taudmp = tau_below * jnp.exp(wrk)
        taudmp = zero_below_taumin(taudmp)
        if softmin_sharpness is None:
            tau_computed = jnp.minimum(taudmp, tausat)
        else:
            # Smooth min(taudmp, tausat): p-norm (taudmp^-p + tausat^-p)^(-1/p),
            # p = softmin_sharpness (shared with mcfarlane.py; user decision
            # 2026-10-28).  C-infinity for positive stresses, in
            # [0, min(taudmp, tausat)]; exact min at p -> inf.
            tau_computed = pnorm_smooth_min(taudmp, tausat, softmin_sharpness, cap_eps)
            tau_computed = jnp.where(tausat > 0.0, tau_computed, 0.0)
        # In the source region keep the launched value at interface k.
        tau_k = jnp.where(active, tau_computed, tau_launched_iface[:, :, k])

        return tau_k, tau_k

    # carry init = launched stress at the surface interface (k=nlev).
    tau_src = tau_launched_iface[:, :, nlev]         # (ncol, nwav)
    _, tau_stack = jax.lax.scan(
        stress_step, tau_src, jnp.arange(nlev)
    )
    # tau_stack[j] = tau at interface k=nlev-1-j -> reorder to (ncol,nwav,nlev)
    tau_interior = jnp.transpose(tau_stack[::-1], (1, 2, 0))  # interfaces 0..nlev-1
    tau = jnp.concatenate(
        [tau_interior, tau_src[:, :, None]], axis=2
    )                                                # (ncol, nwav, nlev+1)

    # ---- Top-down tendency via lax.scan over midpoint level. ----
    # E3SM loops k = ktop+1 .. maxval(tend_level). midpoint k uses interfaces
    # (k-1, k) i.e. tau[k] - tau[k-1]. In 0-based top-down: midpoint level m
    # (0..nlev-1) is bounded by interfaces m (above) and m+1 (below).
    # E3SM ubtl = g*(tau(k)-tau(k-1))*rdpm(k): interface k (below) minus
    # interface k-1 (above). For midpoint m -> tau[m+1]-tau[m].
    nm_m = nm                                        # (ncol, nlev)
    ubm_m = ubm

    def tend_step(carry, m):
        tau_state = carry                            # (ncol, nwav, nlev+1) mutable stress
        tau_above = tau_state[:, :, m]               # interface above midpoint m
        tau_below = tau_state[:, :, m + 1]           # interface below midpoint m
        ubtl_raw = gravit * (tau_below - tau_above) * rdpm[:, m][:, None]

        cmu = c_col - ubm_m[:, m][:, None]           # (ncol, nwav)
        # RULE 5 (#2241): |c-u| -> (c-u)*tanh((c-u)/w) and, below, sign(c-u)
        # -> tanh((c-u)/ws); smoothing only the |.| would leave the signed
        # tendency ~ sign(x)*x^2/w, C1 but not C2, at a critical level.
        abs_cmu = abs_tanh(cmu, umcfac_abs_width)
        sign_cmu = sign_tanh(cmu, umcfac_sign_width)
        limits = [cfg.umcfac * abs_cmu / dt, jnp.full_like(cmu, tndmax)]
        if is_oro:
            limits.insert(0, effkwv * jnp.abs(cmu) ** 3 / (
                2.0 * rog * t[:, m][:, None] * nm_m[:, m][:, None]
            ))
        ubtl = ubtl_raw
        for limit in limits:
            if softmin_sharpness is None:
                ubtl = jnp.minimum(ubtl, limit)
            else:
                # The same p-norm smooth min as the stress cap (#2241, the
                # mcfarlane.py limiter form) on the positive part, applied in
                # sequence like E3SM's mins (not one joint p-norm); a negative
                # divergence is below every (non-negative) limit, as in E3SM.
                ubtl = jnp.where(
                    ubtl > 0.0,
                    pnorm_smooth_min(jnp.maximum(ubtl, 0.0), limit,
                                     softmin_sharpness, 0.0),
                    ubtl)

        within = (m < tend_level)[:, None]           # midpoint m below tend
        signed = sign_cmu * ubtl
        ptap = ptaper[:, None]                        # (ncol,1)
        if is_oro:
            # E3SM: gwut = sign(ubtl,c-ubm)*effgw*ptaper, but ubt accumulates
            # the UN-tapered, UN-efficiency'd signed tendency; effgw & ptaper
            # are applied once to utgw/vtgw below.
            gwut = jnp.where(within, signed * effgw * ptap, 0.0)
            ubt = jnp.sum(jnp.where(within, signed, 0.0), axis=1)
        else:
            # E3SM: gwut already carries effgw*ptaper; ubt sums gwut.
            gwut = jnp.where(within, signed * effgw * ptap, 0.0)
            ubt = jnp.sum(gwut, axis=1)

        # re-derive stress on the interface below from the bounded tendency
        # (E3SM: abs(gwut)/(effgw*ptaper) = ubtl).  Under the smooth sign the
        # deposited divergence is |tanh|*ubtl; carrying ubtl would drop
        # (1-|tanh|)*ubtl of momentum (RULE 0, #2546 review).
        deposited = ubtl if umcfac_sign_width == 0.0 else jnp.abs(sign_cmu) * ubtl
        tau_below_new = jnp.where(
            within,
            tau_above + deposited * dpm[:, m][:, None] / gravit,
            tau_below,
        )
        tau_state = tau_state.at[:, :, m + 1].set(tau_below_new)

        if is_oro:
            utgw_m = ubt * xv * effgw * ptaper
            vtgw_m = ubt * yv * effgw * ptaper
        else:
            utgw_m = ubt * xv
            vtgw_m = ubt * yv
        return tau_state, (utgw_m, vtgw_m, gwut)

    tau_state0 = tau
    tau_final, (utgw, vtgw, gwut) = jax.lax.scan(
        tend_step, tau_state0, jnp.arange(nlev)
    )
    # scan stacks along axis 0 = midpoint level -> transpose to (ncol, nlev).
    utgw = utgw.T                                    # (ncol, nlev)
    vtgw = vtgw.T
    gwut = jnp.transpose(gwut, (1, 0, 2))            # (ncol, nlev, nwav)

    # ``tau`` here is the saturation profile, i.e. the stress BEFORE the
    # tendency loop re-derives it from the limited tendency.  E3SM accumulates
    # taucd from exactly this profile (gw_common.F90:562-599, ahead of the
    # tendency loop at :627), so it is returned alongside the limited stress for
    # the column momentum fixer.
    return tau_final, utgw, vtgw, gwut, tau_state0


# ---------------------------------------------------------------------------
# Newtonian-cooling height profile (gw_drag.F90)
# ---------------------------------------------------------------------------

# E3SM pre-calculated Newtonian-cooling coefficients (1/day) and the pressure
# levels (hPa) at which they were tabulated (gw_drag.F90:242-281).  This is a
# published DATA table (the radiative-damping profile), not a tunable, so it
# lives here as a named constant rather than in a *Config (akin to the PFT
# lookup tables exempted in surface_params.py).
_ALPHA0_PER_DAY = (
    1.896007, 1.196965, 0.7251356, 0.6397463, 0.5777858, 0.5712274,
    0.6836302, 0.6678557, 0.5683219, 0.4754283, 0.3960519, 0.332022,
    0.2497581, 0.168667, 0.1323903, 0.1257139, 0.1069889, 0.09873954,
    0.09215571, 0.09398635, 0.1061087, 0.1294598, 0.1544743, 0.1648226,
    0.1687332, 0.1691513, 0.1664987, 0.159048, 0.149292, 0.1351563,
    0.1174998, 0.09913579, 0.08300615, 0.0707, 0.0615588, 0.0542623,
    0.0478562, 0.04132157, 0.03454087, 0.02296682, 0.006723819, 0.02164464,
    0.05756261, 0.003844868, 0.02929285, 0.006627098, 0.04558291, 0.02042176,
    0.00000000, 0.005880283, 0.00689498, 0.01343466, 0.00000000, 0.03415992,
    0.02855049, 0.01688839, 0.0272628, 0.02772121, 0.02135626, 0.04863235,
    0.04568304, 0.00000000, 0.009604108, 0.00000000, 0.00000000, 0.00000000,
)
_PALPH_HPA = (
    5.11075e-6, 9.8269e-6, 1.620185e-5, 2.671225e-5, 4.4041e-5, 7.261275e-5,
    1.19719e-4, 1.9738e-4, 3.254225e-4, 5.365325e-4, 8.846025e-4, 0.001458458,
    0.002404575, 0.00397825, 0.006556825, 0.01081382, 0.017898, 0.02955775,
    0.04873075, 0.07991075, 0.1282732, 0.19812, 0.292025, 0.4101675, 0.55347,
    0.73048, 0.9559475, 1.244795, 1.61285, 2.079325, 2.667425, 3.404875,
    4.324575, 5.4654, 6.87285, 8.599725, 10.70705, 13.26475, 16.35175,
    20.05675, 24.479, 29.728, 35.92325, 43.19375, 51.6775, 61.5205, 72.8745,
    85.65715, 100.5147, 118.2503, 139.1154, 163.6621, 192.5399, 226.5132,
    266.4812, 313.5013, 368.818, 433.8952, 510.4553, 600.5242, 696.7963,
    787.7021, 867.1607, 929.6489, 970.5548, 992.5561,
)
# Minimum Newtonian-cooling coefficient (E3SM floor, 1/s); ~10-day damping.
_ALPHA_MIN_PER_S = 1.0e-6


def newtonian_alpha_profile(
    pint: jax.Array,
    alpha0_per_day=_ALPHA0_PER_DAY,
    palph_hpa=_PALPH_HPA,
) -> jax.Array:
    """E3SM height-dependent Newtonian-cooling coefficient at interfaces.

    ``alpha0_per_day`` / ``palph_hpa`` default to E3SM's table; CAM6's
    gw_init table (Wehrbein & Leovy 1982) is passed by ``mcfarlane``, whose
    ``pint`` is the reference ``pref_edge`` (CAM gw_init) — the same
    end-clamped linear interpolation as CAM's lininterp (extrap bndry).

    Faithful to gw_drag.F90:315-342: convert ``alpha0`` to 1/s, floor at
    ``1e-6``, convert ``palph`` hPa->Pa, then linearly interpolate (in
    pressure) onto the column interface pressures.  Returns ``alpha`` of
    shape ``(ncol, nlev+1)`` [1/s].

    The interpolation is differentiable (``jnp.interp``); the table itself
    is the published radiative-damping profile.
    """
    palph_pa = jnp.asarray(palph_hpa, dtype=pint.dtype) * 1.0e2  # hPa -> Pa
    alpha0_s = jnp.maximum(
        jnp.asarray(alpha0_per_day, dtype=pint.dtype) / 86400.0,
        _ALPHA_MIN_PER_S,
    )
    # jnp.interp requires increasing xp; palph_pa is already increasing.
    # E3SM lininterp clamps outside the table range to the endpoint values,
    # which is exactly jnp.interp's default left/right behaviour.
    flat = pint.reshape(-1)
    alpha_flat = jnp.interp(flat, palph_pa, alpha0_s)
    return alpha_flat.reshape(pint.shape)


# ---------------------------------------------------------------------------
# gw_ediff + gw_diff_tend: GW-induced eddy diffusion (gw_diffusion.F90)
# ---------------------------------------------------------------------------

def gw_ediff(
    gwut: jax.Array,
    ubm: jax.Array,
    nm: jax.Array,
    c: jax.Array,
    rhoi_kludge: jax.Array,
    pmid: jax.Array,
    rdpm: jax.Array,
    tend_level: jax.Array,
    dt: float,
    gravit: float,
    rair: float,
    ktop: int,
    kbot: int,
    prndl: float,
    egwd_max: float,
):
    """GW-induced effective eddy diffusivity at interfaces (``gw_ediff``).

    Faithful to ``gw_diffusion.F90``: the per-wave diffusivity
    ``prndl*0.5*gwut*(c-ubm)/nm^2`` summed over waves at midpoints,
    interpolated to interfaces (zero at top/bottom), capped at ``egwd_max``,
    and zeroed at/below ``tend_level``.  Returns ``egwdffi`` (ncol, nlev+1).

    Index: k=0 top, k=nlev-1 surface; interfaces 0..nlev.  E3SM operates on
    interfaces ``ktop+1 .. kbot`` (0-based here ktop=0, kbot=kbotbg).

    Notes
    -----
    The E3SM diffusivity is signed by ``gwut*(c-ubm)`` and CAN be negative;
    E3SM only caps it from ABOVE (``min(150, egwdffi)``) and never floors it
    at zero, so we keep the same (a negative diffusivity = up-gradient flux
    is a known feature of the linear GW saturation theory there).
    """
    ncol, nlev = ubm.shape
    # ``gwut`` carries the per-wave axis (length ``nwav = gwut.shape[2]``); the
    # sum over waves below collapses it (see the ``(ncol, nlev, nwav)`` shapes).
    # egwdffm at midpoints: sum over waves.
    cmu = c[:, None, :] - ubm[:, :, None]                  # (ncol, nlev, nwav)
    egwdffm = prndl * 0.5 * jnp.sum(
        gwut * cmu, axis=2
    ) / (nm ** 2)                                          # (ncol, nlev)
    # E3SM accumulates egwdffm over 1-based midpoints k = ktop+1 .. kbot.  A
    # 1-based midpoint k maps to our 0-based midpoint k-1, so E3SM midpoints
    # ktop+1 .. kbot -> our midpoints ktop .. kbot-1.  (kbot is an INTERFACE
    # index, kbotbg.)
    k_idx = jnp.arange(nlev)[None, :]
    in_band = (k_idx >= ktop) & (k_idx <= (kbot - 1))
    egwdffm = jnp.where(in_band, egwdffm, 0.0)

    # Interpolate to interfaces: egwdffi[k] = 0.5*(egwdffm[k-1]+egwdffm[k]) for
    # interior; zero at top and bottom interfaces.  E3SM:
    # egwdffi(:,ktop+1:kbot-1) = midpoint_interp(egwdffm(:,ktop+1:kbot)).
    # In 0-based: interface k sits below midpoint k-1 and above midpoint k.
    egwdffi = jnp.zeros((ncol, nlev + 1), dtype=ubm.dtype)
    interior = 0.5 * (egwdffm[:, :-1] + egwdffm[:, 1:])    # (ncol, nlev-1) at iface 1..nlev-1
    # interface index i (1..nlev-1) <- 0.5*(egwdffm[i-1]+egwdffm[i])
    egwdffi = egwdffi.at[:, 1:nlev].set(interior)
    # Mask to the E3SM band [ktop+1, kbot-1] interfaces.
    iface_idx = jnp.arange(nlev + 1)[None, :]
    iface_band = (iface_idx >= (ktop + 1)) & (iface_idx <= (kbot - 1))
    egwdffi = jnp.where(iface_band, egwdffi, 0.0)

    # Cap from above only (E3SM min(150, egwdffi)).
    egwdffi = jnp.minimum(egwd_max, egwdffi)

    # Zero at/below tend_level (E3SM: where k >= tend_level -> 0).
    below_tend = iface_idx >= tend_level[:, None]
    egwdffi = jnp.where(below_tend, 0.0, egwdffi)
    return egwdffi


def gw_diff_tridiag_coeffs(
    egwdffi: jax.Array,
    rhoi_kludge: jax.Array,
    pmid: jax.Array,
    rdpm: jax.Array,
    dt: float,
    gravit: float,
    ktop: int,
    kbot: int,
):
    """Build the implicit-diffusion tridiagonal coefficients (``vd_lu_decomp``).

    Faithful to ``vdiff_lu_solver.vd_lu_decomp`` (no surface drag, no fixed
    upper BC, ``cpairv`` absent): the off-diagonals are

        ca[k] = kv[k+1]*tmpi[k+1]*rdpm[k]      (super-diagonal of row k)
        cc[k] = kv[k]  *tmpi[k]  *rdpm[k]      (sub-diagonal of row k)

    with ``tmpi[k] = dt*(g*rhoi[k])^2/(pmid[k]-pmid[k-1])`` at interior
    interfaces and the implicit-diffusion matrix
    ``-ca*q[k+1] + (1+ca+cc)*q[k] - cc*q[k-1] = q_old[k]``.

    Returns ``(a, b, cc)`` for the Thomas solver ``a*x[k-1]+b*x[k]+c*x[k+1]=d``
    where ``a=-cc``, ``b=1+ca+cc``, ``c=-ca``.  Shapes (ncol, nlev), but the
    system is only solved on rows ``ktop .. kbot`` (other rows are identity).

    Index: k=0 top, kv/rhoi/tmpi on interfaces 0..nlev (here egwdffi/rhoi are
    (ncol, nlev+1)).  E3SM midpoint k uses interface k (above) and k+1 (below)
    in the 1-based decomp; mapped to 0-based below.
    """
    ncol, nlev = pmid.shape
    # tmpi at interfaces: dt*(g*rhoi)^2/(pmid[k]-pmid[k-1]) at interior
    # interfaces (E3SM ktop+2..kbot+1 in 1-based -> our interior interfaces).
    # tmpi[i] uses midpoints i-1 (above) and i (below): pmid[i]-pmid[i-1].
    dpmid = pmid[:, 1:] - pmid[:, :-1]                     # (ncol, nlev-1) iface 1..nlev-1
    # Unfloored, as CAM/E3SM: Coords1D rdst = 1/(mid(k+1)-mid(k))
    # (CAM cam_cesm2_1_rel_60 src/utils/coords_1d.F90:81-83).
    tmpi_int = dt * (gravit * rhoi_kludge[:, 1:nlev]) ** 2 / dpmid  # iface 1..nlev-1
    tmpi = jnp.zeros((ncol, nlev + 1), dtype=pmid.dtype)
    tmpi = tmpi.at[:, 1:nlev].set(tmpi_int)

    # Off-diagonals at midpoint row k:
    #   ca[k] = kv[k+1]*tmpi[k+1]*rdpm[k]   (couples to k+1, below)
    #   cc[k] = kv[k]  *tmpi[k]  *rdpm[k]   (couples to k-1, above)
    # kv on interfaces 0..nlev; midpoint row k is between iface k (above) and
    # iface k+1 (below) in 0-based top-down.
    kv = egwdffi                                           # (ncol, nlev+1)
    ca = kv[:, 1:] * tmpi[:, 1:] * rdpm                    # (ncol, nlev) k+1 iface
    cc = kv[:, :-1] * tmpi[:, :-1] * rdpm                  # (ncol, nlev) k iface

    # Only rows ktop..kbot participate; outside -> identity (ca=cc=0).
    k_idx = jnp.arange(nlev)[None, :]
    active = (k_idx >= ktop) & (k_idx <= kbot)
    ca = jnp.where(active, ca, 0.0)
    cc = jnp.where(active, cc, 0.0)
    # Top row of the active band has no upper coupling beyond the band; bottom
    # row no lower coupling.  E3SM zeroes ca at nbot and the band edges are
    # handled by zero kv at the top/bottom interfaces (egwdffi already zero
    # there), so ca/cc vanish at the band boundary automatically.

    a = -cc                                                # sub-diagonal
    b = 1.0 + ca + cc                                      # diagonal
    c = -ca                                                # super-diagonal
    # Identity rows outside the band: a=c=0, b=1 already (ca=cc=0 -> b=1).
    return a, b, c


def gw_diff_tend(
    q: jax.Array,
    a: jax.Array,
    b: jax.Array,
    c: jax.Array,
    dt: float,
):
    """Implicit GW eddy-diffusion tendency of a scalar ``q`` (``gw_diff_tend``).

    Solves the tridiagonal implicit-diffusion system ``M q_new = q`` (zero-flux
    BCs) via the shared Thomas solver in E3SM's ``vd_lu_solve`` operation
    order and returns ``dq = (q_new - q)/dt``.  Faithful to
    ``gw_diffusion.F90`` / ``vdiff_lu_solver.F90``.

    Pivot note (codex ediff-1 #4)
    -----------------------------
    The GW effective diffusivity is signed (E3SM preserves negative
    egwdffi), so the off-diagonals ``ca, cc`` can be negative.  The diagonal
    ``b = 1 + ca + cc``, however, is the implicit-Euler diagonal and stays
    positive for any physical timestep because ``ca, cc`` are
    ``dt*(g*rho)^2*kv*rdpm/dp`` terms whose negative excursions are tiny
    relative to 1 (validated against the LU oracle to ~5e-16).  The shared
    ``thomas_solve`` additionally clamps a near-zero pivot to ``+_TINY`` for
    JAX safety; this differs from the Fortran LU only in the (non-physical)
    event of a singular pivot, which the E3SM system does not reach either.
    """
    from legoesm.timestepping.tridiagonal import thomas_solve
    # E3SM's own LU arithmetic (vd_lu_decomp/vd_lu_solve: bottom-up
    # elimination, reciprocal pivots).  dq = (q_new - q)/dt cancels ~5 digits
    # of dse, so the solve order decides the last ulps of q_new, i.e.
    # ulp(dse)/dt ~ 5e-13 W/kg at dt = 112.5 s.
    q_new = thomas_solve(a, b, c, q, "e3sm_vd_lu")
    return (q_new - q) / dt


# ---------------------------------------------------------------------------
# momentum_energy_conservation: C.-C. Chen column fixer (gw_common.F90)
# ---------------------------------------------------------------------------

def gw_taucd_net(
    tau: jax.Array,
    c: jax.Array,
    ubi: jax.Array,
    tend_level: jax.Array,
):
    """Net signed Reynolds stress at the source/tend interface (``taucd`` sum).

    Faithful to the ``taucd`` block of ``gw_drag_prof`` (gw_common.F90:559-602)
    reduced to the only quantity the momentum fixer consumes:

        tau_net = sum_l sign(tau(l, tend_level), c(l) - ubi(tend_level))

    E3SM splits this into forward/backward (``tauf``/``taub``) and projects
    onto the four cardinal directions, but the momentum fixer only ever uses
    ``taucd_east + taucd_west = tau_net*xv`` and
    ``taucd_north + taucd_south = tau_net*yv`` (the cardinal split cancels in
    the sum), so we compute the scalar ``tau_net`` directly.

    Returns ``tau_net`` (ncol,): the total stress penetrating below the source
    to be redistributed as a uniform body force.
    """
    ncol, nwav, _ = tau.shape
    # tau at the tend_level interface, per wave.
    tau_tend = jnp.take_along_axis(
        tau, tend_level[:, None, None], axis=2
    )[:, :, 0]                                             # (ncol, nwav)
    ubi_tend = jnp.take_along_axis(
        ubi, tend_level[:, None], axis=1
    )[:, 0]                                                # (ncol,)
    # E3SM accumulates taub (c < ubi_tend) and tauf (c > ubi_tend) and the
    # fixer uses taub+tauf; a wave with c == ubi_tend contributes to NEITHER
    # (dropped).  So tau_net = sum_{c != ubi_tend} sign(tau, c-ubi_tend)
    # = sum [ +|tau| if c>ubi_tend, -|tau| if c<ubi_tend, 0 if c==ubi_tend ].
    cmu = c - ubi_tend[:, None]                            # (ncol, nwav)
    sgn = jnp.where(cmu > 0.0, 1.0, jnp.where(cmu < 0.0, -1.0, 0.0))
    tausg = jnp.abs(tau_tend) * sgn                        # (ncol, nwav)
    tau_net = jnp.sum(tausg, axis=1)                       # (ncol,)
    return tau_net


def momentum_energy_conservation(
    tend_level: jax.Array,
    dt: float,
    pdel: jax.Array,
    u: jax.Array,
    v: jax.Array,
    dudt: jax.Array,
    dvdt: jax.Array,
    dsdt: jax.Array,
    pint: jax.Array,
    gravit: float,
    tau_net: jax.Array,
    xv: jax.Array,
    yv: jax.Array,
    apply_energy: bool = True,
):
    """C.-C. Chen column momentum & energy fixer (``momentum_energy_conservation``).

    Faithful to ``gw_common.F90:249``.  Two corrections, applied below the
    source level (E3SM: 1-based midpoints ``k > tend_level`` -> our 0-based
    midpoints ``m >= tend_level``):

    1. **Momentum** (codex ediff-1 #2): the net stress that penetrated below
       the source, ``tau_net`` (from :func:`gw_taucd_net`), is deposited as a
       uniform body force ``-(tau_net*xv)/dz`` / ``-(tau_net*yv)/dz`` where
       ``dz = sum_{m>=tend_level} pdel/gravit`` is the mass below the source.
       (E3SM uses ``taucd_east+taucd_west = tau_net*xv`` etc.)
    2. **Energy**: the net column total-energy change (computed AFTER the
       momentum correction) is removed uniformly from ``dsdt`` below source so
       the column total-energy budget self-closes.

    Returns the corrected ``(dudt, dvdt, dsdt)``; ``apply_energy=False``
    stops after step 1 (the Beres launch blend applies step 2 once to the
    blended tendencies, #2569).

    Index convention (codex ediff-1 #1): ``tend_level`` is an INTERFACE index.
    The below-source region is our 0-based midpoints ``m >= tend_level`` and
    the below-source pressure interval is ``pint[nlev] - pint[tend_level]``.
    """
    ncol, nlev = u.shape
    k_idx = jnp.arange(nlev)[None, :]
    below = k_idx >= tend_level[:, None]                   # (ncol, nlev) bool

    # --- 1. Momentum: uniform body force from the penetrating stress. ---
    # dz = mass below source = sum_{m>=tend_level} pdel/gravit.
    dz = jnp.sum(jnp.where(below, pdel, 0.0), axis=1) / gravit   # (ncol,)
    dz_safe = jnp.where(dz > 0.0, dz, 1.0)
    ut_dz = -(tau_net * xv) / dz_safe                      # (ncol,)
    vt_dz = -(tau_net * yv) / dz_safe
    # Only apply where there IS mass below source (dz>0); else no-op.
    has_below = (dz > 0.0)[:, None]
    add_u = jnp.where(below & has_below, ut_dz[:, None], 0.0)
    add_v = jnp.where(below & has_below, vt_dz[:, None], 0.0)
    dudt = dudt + add_u
    dvdt = dvdt + add_v

    if not apply_energy:
        return dudt, dvdt, dsdt
    # --- 2. Energy: remove the net column total-energy change below source. ---
    dE_int = _column_energy_change(dt, pdel, u, v, dudt, dvdt, dsdt)
    dE = dE_int / _below_source_dp(tend_level, pint)       # (ncol,)
    dsdt = jnp.where(below, dsdt - dE[:, None], dsdt)
    return dudt, dvdt, dsdt


def _column_energy_change(dt, pdel, u, v, dudt, dvdt, dsdt):
    """Column total-energy change rate times g, ``sum pdel*(dsdt + KE step)``,
    with E3SM's discrete finite-step kinetic energy (gw_common.F90:249)."""
    return jnp.sum(
        pdel * (
            dsdt
            + dudt * (u + 0.5 * dt * dudt)
            + dvdt * (v + 0.5 * dt * dvdt)
        ),
        axis=1,
    )                                                      # (ncol,)


def _below_source_dp(tend_level, pint):
    """Below-source pressure interval: E3SM pint(pver+1)-pint(tend_level+1)
    in 1-based pint -> our pint[nlev]-pint[tend_level] (1 where it is 0)."""
    pint_tend = jnp.take_along_axis(
        pint, tend_level[:, None], axis=1
    )[:, 0]
    denom = pint[:, -1] - pint_tend
    return jnp.where(jnp.abs(denom) > 0.0, denom, 1.0)


# ---------------------------------------------------------------------------
# Top-level driver
# ---------------------------------------------------------------------------

# CAM ``gw_tend`` runs its sources in this order (gw_drag.F90: Beres deep
# 1406, frontal 1582, orographic 1743); each source's energy fixer sees the
# tendencies ACCUMULATED so far, so the order is part of the answer.
_CAM_SOURCE_ORDER = ("convective", "frontal", "background", "orographic")


def _effgw_for_source(config: E3SMCAMConfig, source: str):
    """Per-source efficiency: the sub-config's ``effgw`` when set (CAM
    ``effgw_cm`` / ``effgw_beres_dp``), else ``config.effgw``.  No ``float()``
    cast: ``effgw`` is a tier-1 tunable and may arrive as a traced leaf."""
    if source == "frontal" and config.frontal.effgw is not None:
        return config.frontal.effgw
    if source == "convective" and config.beres.effgw is not None:
        return config.beres.effgw
    return config.effgw


def e3sm_cam_gwd(
    u: jax.Array,
    v: jax.Array,
    T: jax.Array,
    p_full: jax.Array,
    p_half: jax.Array,
    z_full: jax.Array,
    z_half: jax.Array,
    rho: jax.Array,
    lat: jax.Array,
    dt: float,
    config: E3SMCAMConfig,
    h_topo_col: jax.Array | None = None,
    frontgf_col: jax.Array | None = None,
    netdt_col: jax.Array | None = None,
    mfcc_table: jax.Array | None = None,
    land_frac_col: jax.Array | None = None,
    p_ref_half: jax.Array | None = None,
) -> GWDOutput:
    """Faithful E3SM/CAM gravity-wave drag; ``config.source`` may be one
    source or a ``+``-joined set (CAM6 f09: ``"orographic+frontal+convective"``).

    Each source runs :func:`_e3sm_cam_gwd_one_source` with its own
    efficiency (:func:`_effgw_for_source`) in CAM's ``gw_tend`` order
    (``_CAM_SOURCE_ORDER``: convective, frontal, orographic) and the
    tendencies are summed into ``ptend`` as E3SM does.  Each spectral
    source's C.-C. Chen fixer acts on the ACCUMULATED ``ptend`` (it receives
    the wind tendency of the sources before it, ``du_prior``), so the
    spectral suite closes the discrete column energy.  The orographic member
    then applies E3SM's closure ``-(ptend%u*(u + 0.5*dt*ptend%u) + ...)``
    over the WHOLE accumulated ptend against the un-updated wind
    (gw_drag.F90:903-913): in a mixed suite this adds the spectral sources'
    kinetic-energy change as heat a second time, even over ocean
    (landfrac = 0), and the column energy budget does not close.  That is
    the E3SM v3.0.1 ``use_gw_energy_fix = .false.`` behaviour, ported as
    is.  See the single-source docstring for the arguments.

    DOCUMENTED DEPARTURES from CAM6 ``gw_tend`` (dual review 2026-09-21):
    * the orographic source keeps the E3SM LOCAL discrete-KE heating; CAM6
      spreads ``energy_fixer(de - flx_heat)`` uniformly below ``tend_level``
      (gw_drag.F90:1798-1817).  The vertical profile of the orographic
      heating differs; column budgets agree only for the orographic-only
      suite.
    * (removed) the Beres source level, the frontal launch/trigger levels,
      the ediff bottom and the Newtonian alpha profile now all come from the
      reference interfaces ``p_ref_half`` (E3SM ``pref_edge``), as in E3SM.
    * the compiled cube pipeline feeds Beres THIS step's convective heating,
      the MPAS/hydrostatic factories the previous step's (``conv_heating``
      carry); both are the TOTAL heating, not CAM's deep-only ``TTEND_DP``.
    * CAM's ``vramp``/``gw_polar_taper`` and the ridge scheme are not ported.
    """
    sources = config.source.split("+")
    if len(set(sources)) != len(sources):
        raise ValueError(f"Duplicate E3SM GWD source in {config.source!r}.")
    # E3SM gw_drag.F90:287-288: do_spectral_waves = pgwv > 0 .and. (front .or.
    # convect); orographic_only = use_gw_oro .and. .not. do_spectral_waves.
    # The orographic member of a spectral suite therefore runs the spectral
    # gw_drag_prof semantics (tndmax 400, no ubtlsat cap, alpha profile).
    orographic_only = not (
        config.pgwv > 0 and any(x != "orographic" for x in sources))
    if len(sources) == 1:
        out = _e3sm_cam_gwd_one_source(
            u, v, T, p_full, p_half, z_full, z_half, rho, lat, dt,
            config._replace(effgw=_effgw_for_source(config, sources[0])),
            h_topo_col=h_topo_col, frontgf_col=frontgf_col,
            netdt_col=netdt_col, mfcc_table=mfcc_table,
            land_frac_col=land_frac_col, p_ref_half=p_ref_half,
            orographic_only=orographic_only,
        )
        return out._replace(sso=(out.du_dt, out.dv_dt)) if sources[0] == "orographic" else out
    unknown = [x for x in sources if x not in _CAM_SOURCE_ORDER]
    if unknown:
        raise ValueError(
            f"Unknown E3SM GWD source: {unknown[0]!r}. "
            "Choose 'orographic', 'frontal', 'background', or 'convective'."
        )
    du = dv = dT = eps = sso = None
    for src in [x for x in _CAM_SOURCE_ORDER if x in sources]:
        out = _e3sm_cam_gwd_one_source(
            u, v, T, p_full, p_half, z_full, z_half, rho, lat, dt,
            config._replace(source=src, effgw=_effgw_for_source(config, src)),
            h_topo_col=h_topo_col, frontgf_col=frontgf_col,
            netdt_col=netdt_col, mfcc_table=mfcc_table,
            land_frac_col=land_frac_col, p_ref_half=p_ref_half,
            orographic_only=orographic_only,
            du_prior=du, dv_prior=dv,
        )
        if src == "orographic":
            sso = (out.du_dt, out.dv_dt)
        du = out.du_dt if du is None else du + out.du_dt
        dv = out.dv_dt if dv is None else dv + out.dv_dt
        dT = out.dT_dt if dT is None else dT + out.dT_dt
        eps = out.eps_gwd if eps is None else eps + out.eps_gwd
    return GWDOutput(du_dt=du, dv_dt=dv, dT_dt=dT, eps_gwd=eps, sso=sso)


def _e3sm_cam_gwd_one_source(
    u: jax.Array,
    v: jax.Array,
    T: jax.Array,
    p_full: jax.Array,
    p_half: jax.Array,
    z_full: jax.Array,
    z_half: jax.Array,
    rho: jax.Array,
    lat: jax.Array,
    dt: float,
    config: E3SMCAMConfig,
    h_topo_col: jax.Array | None = None,
    frontgf_col: jax.Array | None = None,
    netdt_col: jax.Array | None = None,
    mfcc_table: jax.Array | None = None,
    land_frac_col: jax.Array | None = None,
    du_prior: jax.Array | None = None,
    dv_prior: jax.Array | None = None,
    p_ref_half: jax.Array | None = None,
    orographic_only: bool = True,
    _launch_shift: int | None = None,
) -> GWDOutput:
    """Faithful E3SM/CAM gravity-wave drag (gw_drag_prof solver), ONE source.

    ``du_prior``/``dv_prior`` (ncol, nlev) are the wind tendencies already
    accumulated by earlier sources of a multi-source call.  The spectral
    fixer acts on ``u + dt*du_prior`` (the accumulated ptend, as E3SM's
    momentum_energy_conservation does); the orographic closure acts on the
    accumulated tendency ``du_prior + du`` against the un-updated ``u``
    (gw_drag.F90:903-913).  ``None`` (single source) = plain ``u``.

    Parameters
    ----------
    u, v, T, p_full, p_half, z_full, z_half, rho, lat, dt, config
        Standard GWD backend signature. Column arrays (ncol, nlev);
        ``p_half``/``z_half`` are (ncol, nlev+1).  Index 0 = model top.
    h_topo_col : (ncol,) or None
        Per-column subgrid orographic stddev [m] (``sgh``) for the
        orographic source.  ``None`` -> ``config.orographic.sgh_default``.
    frontgf_col : (ncol, nlev) or None
        Frontogenesis function for the frontal source.  Required when
        ``config.source == "frontal"``.
    netdt_col : (ncol, nlev) or None
        Convective heating rate [K/s] for the Beres source (k=0 model top).
        Required when ``config.source == "convective"``; ``None`` -> zero
        heating (no convective waves).  E3SM feeds the DEEP-only pbuf
        TTEND_DP here; the coupled pipeline threads the convection
        scheme's TOTAL heating (deep + shallow + downdraft) — a documented
        departure (Beres's hdepth/q0 scan sees the full convective
        column).
    mfcc_table : array or None
        The real offline E3SM ``mfcc`` mean-flux lookup table for the Beres
        source, shape ``(maxh, 2*maxuh+1, 2*pgwv+1)`` (see
        ``E3SMBeresConfig`` / ``build_stand_in_mfcc`` for the layout).  When
        ``None`` and ``config.beres.use_stand_in_table`` is ``True`` the
        documented analytic stand-in spectrum is used (NOT bit-faithful to
        Beres-2004); when ``None`` and ``use_stand_in_table`` is ``False`` a
        ``ValueError`` is raised.
    land_frac_col : (ncol,) or None
        Per-column land fraction in [0, 1] for the E3SM driver-level
        orographic scaling ``utgw *= landfrac`` (gw_drag.F90:904-906 — the
        oro drag is zeroed over ocean BEFORE the heating closure, so in an
        orographic-only suite ocean columns get neither drag nor heat).
        Applied ONLY when
        ``config.source == "orographic"`` — E3SM scales the oro tendencies
        only; spectral (frontal/convective) sources ignore this argument,
        matching the oracle.  ``None`` -> no scaling (legacy behaviour,
        bit-identical).
    p_ref_half : (nlev+1,) or None
        Reference interface pressures [Pa], E3SM ``pref_edge`` (the vertical
        coordinate's interfaces at ``constants.p_ref``).  E3SM takes every
        spectral level index (kbotbg, kfront, k700) and the Newtonian
        ``alpha`` profile from it (gw_drag.F90:313-346, :417-420,
        :453-456).  REQUIRED for a frontal / background / convective
        source, and for the orographic source inside a spectral suite.
    orographic_only : bool
        E3SM's suite-level flag (gw_drag.F90:287-288), set by
        :func:`e3sm_cam_gwd`: ``False`` when spectral waves run in the same
        call, which switches the orographic member to the spectral
        ``gw_drag_prof`` semantics and the alpha profile.
    _launch_shift : internal
        RULE 5 (#2569) Beres launch-level blend: with a smooth heating
        indicator (``beres.heating_ramp_width > 0``) this function runs
        itself at the source's launch interface (0) and the one below (1),
        each stopping before the fixer's energy step, blends the two by the
        source's ``launch_t`` and applies the energy step once to the blend
        (so the column energy closes; blending two closed branches would
        leave ``-dt/2*t*(1-t)*sum pdel*|du_1 - du_0|^2``).

    Returns
    -------
    GWDOutput
    """
    if (config.source == "convective" and config.beres.heating_ramp_width > 0
            and _launch_shift is None):
        args = (u, v, T, p_full, p_half, z_full, z_half, rho, lat, dt, config)
        kw = dict(h_topo_col=h_topo_col, frontgf_col=frontgf_col,
                  netdt_col=netdt_col, mfcc_table=mfcc_table,
                  land_frac_col=land_frac_col, du_prior=du_prior,
                  dv_prior=dv_prior, p_ref_half=p_ref_half,
                  orographic_only=orographic_only)
        du0, dv0, ds0, tend0, t = _e3sm_cam_gwd_one_source(*args, **kw, _launch_shift=0)
        du1, dv1, ds1, tend1, _ = _e3sm_cam_gwd_one_source(*args, **kw, _launch_shift=1)
        w = t[:, None]
        du_dt, dv_dt, dsdt = ((1.0 - w) * a + w * b for a, b in
                              ((du0, du1), (dv0, dv1), (ds0, ds1)))
        if config.do_energy_conservation:
            # The fixer's energy step once, on the blend, removing the column
            # change from each branch's below-source region in proportion.
            u_ke = u if du_prior is None else u + dt * du_prior
            v_ke = v if dv_prior is None else v + dt * dv_prior
            dpm = jnp.maximum(jnp.abs(p_half[:, 1:] - p_half[:, :-1]), 1.0)
            dE_int = _column_energy_change(dt, dpm, u_ke, v_ke, du_dt, dv_dt, dsdt)
            k_idx = jnp.arange(u.shape[1])[None, :]
            prof = sum(wt * (k_idx >= tl[:, None]) / _below_source_dp(tl, p_half)[:, None]
                       for wt, tl in ((1.0 - w, tend0), (w, tend1)))
            dsdt = dsdt - dE_int[:, None] * prof
        dz = jnp.abs(z_half[:, :-1] - z_half[:, 1:])
        eps_gwd = -jnp.sum(rho * (u * du_dt + v * dv_dt) * dz, axis=1)
        return GWDOutput(du_dt=du_dt, dv_dt=dv_dt, dT_dt=dsdt / constants.c_pd,
                         eps_gwd=eps_gwd)
    ncol, nlev = u.shape
    needs_ref = config.source != "orographic" or (
        not orographic_only and config.use_newtonian_profile)
    if needs_ref and p_ref_half is None:
        raise ValueError(
            f"e3sm_cam_gwd source {config.source!r} needs p_ref_half (E3SM "
            "pref_edge: the coordinate's interfaces at constants.p_ref): "
            "E3SM takes its spectral level indices and Newtonian alpha "
            "profile from the reference interfaces (gw_drag.F90:313-346).")
    if p_ref_half is not None:
        p_ref_half = jnp.asarray(p_ref_half, dtype=u.dtype).reshape(-1)
        if p_ref_half.shape != (nlev + 1,):
            raise ValueError(
                f"p_ref_half has shape {p_ref_half.shape}, expected "
                f"({nlev + 1},) reference interfaces.")
    cpair = constants.c_pd
    rair = constants.R_d
    gravit = constants.g

    pmid = p_full
    pint = p_half
    dpm = jnp.abs(pint[:, 1:] - pint[:, :-1])         # (ncol, nlev)
    dpm = jnp.maximum(dpm, 1.0)
    rdpm = 1.0 / dpm
    piln = jnp.log(jnp.maximum(pint, 1.0))            # (ncol, nlev+1)
    zm = z_full

    rhoi, ti, nm, ni = gw_prof(
        T, pmid, pint, cpair, rair, gravit, config.n2min
    )

    if config.source == "orographic":
        if h_topo_col is None:
            sgh = jnp.full((ncol,), config.orographic.sgh_default, dtype=u.dtype)
        else:
            sgh = jnp.clip(jnp.asarray(h_topo_col), 0.0, None).astype(u.dtype)
        tau0, src_level, tend_level, xv, yv, c, ubm, ubi = gw_oro_src(
            u, v, T, sgh, pmid, pint, dpm, zm, nm,
            rair, config.kwv, config.fcrit2,
            config.orographic.oro_min_h, config.orographic.oro_min_wind,
            oro_wind_ramp_width=config.orographic.oro_wind_ramp_width,
            froude_cap_sharpness=config.softmin_sharpness,
        )
        do_taper = False
    elif config.source in ("frontal", "background"):
        if config.source == "background":
            frontgf_col = jnp.zeros((ncol, nlev), dtype=u.dtype)
            frontgfc = -jnp.inf
        else:
            if frontgf_col is None:
                frontgf_col = jnp.zeros((ncol, nlev), dtype=u.dtype)
            frontgfc = config.frontal.frontgfc
        # E3SM picks kbotbg (launch, 500 hPa) and kfront (trigger, 600 hPa)
        # on the REFERENCE interfaces pref_edge (gw_drag.F90:346, :417-420).
        # The index stays a 0-d TRACED integer so the kernel is jit-safe;
        # gw_cm_src consumes it via dynamic gathers / a one-hot launch mask.
        kbot = _ref_level_index(p_ref_half, config.frontal.launch_p, 1, nlev - 1)
        kfront = _ref_level_index(p_ref_half, config.frontal.front_p, 0, nlev - 1)
        tau0, src_level, tend_level, xv, yv, c, ubm, ubi = gw_cm_src(
            u, v, frontgf_col, config.pgwv, config.dc,
            config.frontal.c0, config.frontal.taubgnd,
            frontgfc, kbot, kfront,
            config.frontal.front_spectrum_dc_resolution,
        )
        orographic_only = False
        # E3SM sets the frontal cos(lat) polar taper BY DYCORE
        # (gw_drag.F90:829-833: do_latitude_taper = .not.
        # dycore_is('UNSTRUCTURED')): ON for structured lat-lon, OFF for the
        # unstructured (SE-family) dycore.  Config-selectable here; the
        # default True is the legacy/structured branch — see
        # E3SMFrontalConfig.latitude_taper.
        do_taper = config.frontal.latitude_taper
    elif config.source == "convective":
        if netdt_col is None:
            netdt_col = jnp.zeros((ncol, nlev), dtype=u.dtype)
        # Build / select the mfcc lookup table.
        if mfcc_table is None:
            if not config.beres.use_stand_in_table:
                raise ValueError(
                    "E3SM Beres convective source: mfcc_table is None and "
                    "config.beres.use_stand_in_table is False.  Either supply "
                    "the offline E3SM mfcc table (newmfspectra*.nc, variable "
                    "'mfcc') or set use_stand_in_table=True to run with the "
                    "documented analytic stand-in spectrum."
                )
            mfcc = build_stand_in_mfcc(
                config.pgwv, config.dc, config.beres, u.dtype
            )
        else:
            mfcc = jnp.asarray(mfcc_table, dtype=u.dtype)
            want = (config.beres.maxh, 2 * config.beres.maxuh + 1,
                    2 * config.pgwv + 1)
            if tuple(mfcc.shape) != want:
                raise ValueError(
                    f"mfcc_table shape {tuple(mfcc.shape)} does not match "
                    f"E3SMBeresConfig (maxh, 2*maxuh+1, 2*pgwv+1) = {want}; "
                    "CAM's gw_init_beres sizes maxh/maxuh from the file — set "
                    "beres.maxh/maxuh to the table's HD and (MW-1)/2."
                )
        # k700: 0-based midpoint of the layer whose top reference interface
        # is the last one above source_wind_p (E3SM gw_drag.F90:453-456).
        # Traced int, jit-safe.
        k700 = _source_level_index(
            p_ref_half, nlev, config.beres.source_wind_p,
            config.beres.source_level_rule,
        )
        (tau0, src_level, tend_level, xv, yv, c, ubm, ubi,
         _hdepth, _maxq0, launch_t) = gw_beres_src(
            u, v, netdt_col, zm, lat, k700, mfcc,
            config.pgwv, config.dc, config.beres,
        )
        if _launch_shift == 1:
            # The blend's second branch: the same spectrum launched one
            # interface lower (clipped at the surface interface, where its
            # weight launch_t is 0).
            spec = jnp.sum(tau0, axis=2, keepdims=True)    # tau0 is one-hot in k
            src_level = jnp.minimum(src_level + 1, nlev)
            tend_level = src_level
            tau0 = spec * (jnp.arange(nlev + 1)[None, None, :]
                           == src_level[:, None, None]).astype(tau0.dtype)
        orographic_only = False
        # E3SM does NOT latitude-taper the Beres source (do_latitude_taper=F).
        do_taper = False
    else:
        raise ValueError(
            f"Unknown E3SM GWD source: {config.source!r}. "
            "Choose 'orographic', 'frontal', 'background', or 'convective'."
        )

    # Newtonian-cooling profile: E3SM interpolates alpha0 onto pref_edge
    # whenever the suite is not orographic_only (gw_drag.F90:313-341), so the
    # orographic member of a spectral suite gets it too; orographic_only
    # keeps the uniform alpha_newtonian (E3SM: 1e-6, gw_drag.F90:343).
    if config.use_newtonian_profile and not orographic_only:
        alpha_iface = newtonian_alpha_profile(
            jnp.broadcast_to(p_ref_half[None, :], pint.shape))
    else:
        alpha_iface = None

    tau, utgw, vtgw, gwut, tau_sat = gw_drag_prof(
        tau0, c, src_level, tend_level, T, ti, piln, rhoi, nm, ni,
        ubm, ubi, xv, yv, dpm, rdpm, lat, config.effgw, dt, config,
        orographic_only=orographic_only, do_taper=do_taper,
        alpha_iface=alpha_iface,
        softmin_sharpness=config.softmin_sharpness,
        crit_level_sharpness=config.crit_level_sharpness,
        crit_level_floor=config.crit_level_floor,
        umcfac_abs_width=config.umcfac_abs_width,
        umcfac_sign_width=config.umcfac_sign_width,
        taumin_ramp_width=config.taumin_ramp_width,
    )

    du_dt = utgw
    dv_dt = vtgw

    # E3SM driver-level orographic land-fraction scaling (gw_drag.F90:904-906):
    # ``utgw(:,k) = utgw(:,k) * cam_in%landfrac`` — the oro drag is zeroed
    # over ocean.  ORDER MATTERS: E3SM scales the momentum tendencies BEFORE
    # the heating closure at :908-913 (the closure reads the scaled ptend%u),
    # so in an orographic-only suite ocean columns get neither drag nor heat
    # (in a spectral suite the closure still heats them with the spectral
    # ptend, as E3SM does).  Oro source only; E3SM does
    # NOT landfrac-scale the spectral (frontal/Beres) tendencies.
    if land_frac_col is not None and config.source == "orographic":
        lfrac = jnp.clip(
            jnp.asarray(land_frac_col), 0.0, 1.0
        ).astype(u.dtype)[:, None]
        du_dt = du_dt * lfrac
        dv_dt = dv_dt * lfrac

    # Wind the SPECTRAL energy fixer sees: the state plus the tendencies
    # accumulated by earlier sources (E3SM ptend accumulation).  The wave
    # physics above, and the discrete orographic closure below, use the
    # un-updated ``u``, as in E3SM.
    u_ke = u if du_prior is None else u + dt * du_prior
    v_ke = v if dv_prior is None else v + dt * dv_prior

    # Temperature tendency (thermal deposition).
    #
    # Orographic (single c=0 wave): a stationary wave does no mechanical work,
    # so the kinetic energy lost by the mean flow is deposited locally as heat.
    # Two closures (config.use_discrete_ke_heating; True is the DEFAULT
    # since 2026-07-17):
    #   False (legacy opt-out): the CONTINUOUS-rate identity
    #     dT/dt = -(u*du + v*dv)/c_pd (exact as dt -> 0).
    #   True: the E3SM DISCRETE-step closure (gw_drag.F90:908-913, default
    #     no-energy-fix branch; ttgw = 0 for the oro ngwv=0 call per
    #     gw_common.F90:739):
    #     dT/dt = -(du*(u + 0.5*dt*du) + dv*(v + 0.5*dt*dv))/c_pd,
    #     which returns EXACTLY the discrete resolved-KE change
    #     -[KE(u+dt*du) - KE(u)]/dt as heat, closing the discrete column
    #     energy budget the way E3SM's does.  The continuous form over-heats
    #     by 0.5*dt*(du^2+dv^2)/c_pd per step (O(10%) of local heating in
    #     tndmax-limited layers at dt=1800 s).  As in E3SM the closure runs
    #     over the ACCUMULATED ptend of all GW sources ("includes spectrum",
    #     gw_drag.F90:898-913), so the spectral-x-oro cross terms are
    #     included and, in a mixed suite, the spectral KE change is heated a
    #     second time (E3SM v3.0.1 behaviour).
    #
    # Spectral (frontal / convective): dttke is the GROUND-RELATIVE
    # wave-energy-flux-divergence term, NOT the irreversible (c-ubm)*gwut
    # heating -- it is signed (cools where U>c>0) and is not the mean-flow KE
    # removal rate eps_gwd. The E3SM-3.0.1 oracle (gw_common.F90:727,
    #   dttke(:,k) = dttke(:,k) + c(:,l) * gwut(:,k,l))
    # uses ``sum_l c_l * gwut_l`` — faithfully reproduced below.  E3SM adds
    # the dse-diffusion heating ``dttdf`` UNCONDITIONALLY on the spectral
    # path (ttgw = dttke + dttdf, gw_common.F90:731) and band-limits dttke —
    # here both follow ``use_e3sm_spectral_heating`` (default ON since
    # 2026-07-17; or the
    # ``do_eddy_diffusion`` standalone addition supplies dttdf too).
    #
    # NOTE (cross-version): newer CAM/EAM trunk uses the intrinsic-frequency
    # form ``sum_l (c_l - ubm) * gwut_l`` instead (codex iter-2 #2).  We match
    # the pinned E3SM-3.0.1 oracle, not the trunk; the two differ by a
    # ``-ubm*gwut`` term.  Set ``config.dttke_use_intrinsic`` to switch.
    if config.source == "orographic":
        if config.use_discrete_ke_heating:
            # gw_drag.F90:903-913: the closure runs over the ACCUMULATED
            # ptend (spectral sources + oro) against the un-updated state
            # wind, ``-(ptend%u*(u + 0.5*dt*ptend%u) + ...)``.
            dut = du_dt if du_prior is None else du_prior + du_dt
            dvt = dv_dt if dv_prior is None else dv_prior + dv_dt
            dT_dt = -(
                dut * (u + 0.5 * dt * dut) + dvt * (v + 0.5 * dt * dvt)
            ) / cpair
        else:
            dT_dt = -(u_ke * du_dt + v_ke * dv_dt) / cpair
    else:
        if config.dttke_use_intrinsic:
            ceff = c[:, None, :] - ubm[:, :, None]      # (ncol, nlev, nwav)
        else:
            ceff = c[:, None, :]
        dttke = jnp.sum(ceff * gwut, axis=2)            # (ncol, nlev)

        # E3SM band-limits dttke to midpoints ktop+1..kbotbg (gw_common.F90:
        # 726-728; ktop = 0 parameter, gw_drag.F90:72; kbotbg = the interface
        # above 500 hPa, :346) — identical for the frontal source (whose
        # tend_level IS kbotbg so gwut = 0 below), but a deep Beres source
        # (tend_level = maxi below 500 hPa) deposits ground-relative wave
        # heating below the band that E3SM does not.  Flagged
        # (use_e3sm_spectral_heating); the band mask uses the SAME 0-based
        # convention as gw_ediff's egwdffm mask (E3SM 1-based midpoints
        # ktop+1..kbot -> ours ktop..kbot-1, i.e. ``k < kbot``).
        if config.use_e3sm_spectral_heating:
            kbot_bg = _ref_level_index(
                p_ref_half, config.ediff_kbot_p, 1, nlev - 1)
            band = (jnp.arange(nlev)[None, :] < kbot_bg).astype(u.dtype)
            dttke = dttke * band
        dT_dt = dttke / cpair

        # ---- GW-induced eddy diffusion (gw_ediff + gw_diff_tend) ----
        # E3SM PROVENANCE (gw_common.F90:708-731, corrected — the earlier
        # docstring's "E3SM defers u/v/T eddy diffusion to the host
        # vertical_diffusion" claim was FALSE): inside gw_drag_prof the
        # spectral (ngwv > 0) path UNCONDITIONALLY runs gw_ediff, diffuses
        # the constituents (qtgw) and dry static energy (``dttdf``), and
        # applies ``ttgw = dttke + dttdf`` — there is no flag.  egwdffi is
        # exported ONLY as the EKGWSPEC history diagnostic;
        # vertical_diffusion never reads it, and E3SM NEVER diffuses u/v
        # with it anywhere.  Two selectable behaviors here:
        #   * use_e3sm_spectral_heating (faithful, default ON since 2026-07-17): add the
        #     unconditional dse-diffusion heating dttdf (no u/v diffusion —
        #     matching E3SM).  Constituent qtgw is not represented (no q in
        #     the GWD interface; declared required-inputs departure).
        #   * do_eddy_diffusion (STANDALONE ADDITION, default OFF): also
        #     diffuse u/v through egwdffi — physics E3SM does NOT contain,
        #     kept for standalone use so the GW momentum eddy flux is not
        #     silently dropped; plus the same dttdf.
        # Both ON composes (band + dttdf once + u/v diffusion); dttdf is
        # added exactly once.  The implicit tridiagonal solve reuses the
        # shared thomas_solve, validated against the E3SM LU oracle ~5e-16.
        if config.do_eddy_diffusion or config.use_e3sm_spectral_heating:
            ktop = 0
            # E3SM kbotbg = the bottom of the background-wave region (~500 hPa).
            # Keep the index a 0-d TRACED int32 (jnp ops, NOT int(...)) so the
            # ediff path is jit-safe; gw_ediff / the coeff builder consume it via
            # comparison masks (no static slicing on kbot).
            kbot = _ref_level_index(p_ref_half, config.ediff_kbot_p, 1, nlev - 1)
            # Recalculate rhoi "kludge" exactly as E3SM (preserve answers).
            rhoi_kludge = jnp.zeros((ncol, nlev + 1), dtype=u.dtype)
            rhoi_kludge = rhoi_kludge.at[:, 0].set(
                pint[:, 0] / (rair * T[:, 0])
            )
            rhoi_kludge = rhoi_kludge.at[:, 1:nlev].set(
                pint[:, 1:nlev] * 2.0 / (rair * (T[:, 1:] + T[:, :-1]))
            )
            rhoi_kludge = rhoi_kludge.at[:, nlev].set(
                pint[:, nlev] / (rair * T[:, nlev - 1])
            )
            egwdffi = gw_ediff(
                gwut, ubm, nm, c, rhoi_kludge, pmid, rdpm, tend_level,
                dt, gravit, rair, ktop, kbot, config.prndl, config.egwd_max,
            )
            a, b, cc = gw_diff_tridiag_coeffs(
                egwdffi, rhoi_kludge, pmid, rdpm, dt, gravit, ktop, kbot,
            )
            if config.do_eddy_diffusion:
                # STANDALONE ADDITION (no E3SM analog): diffuse u, v through
                # the GW eddy diffusivity.
                du_diff = gw_diff_tend(u, a, b, cc, dt)
                dv_diff = gw_diff_tend(v, a, b, cc, dt)
                du_dt = du_dt + du_diff
                dv_dt = dv_dt + dv_diff
            # Dry static energy s = cpair*T + g*z; diffuse it and convert the
            # dse tendency to a temperature tendency (dttdf) — E3SM applies
            # this UNCONDITIONALLY on the spectral path (ttgw = dttke +
            # dttdf, gw_common.F90:721,731).
            dse = cpair * T + gravit * z_full
            dttdf = gw_diff_tend(dse, a, b, cc, dt)
            dT_dt = dT_dt + dttdf / cpair

        # ---- Column momentum & energy conservation (C.-C. Chen fixer) ----
        if config.do_energy_conservation:
            # Net penetrating stress at the source/tend interface (taucd sum),
            # redistributed as a uniform below-source body force.
            # Pre-limiter (saturation-profile) stress, as in E3SM: taucd is
            # accumulated before the tendency loop bounds the stress, so a
            # clipped layer must not turn a symmetric launch into a spurious
            # below-source body force.
            tau_net = gw_taucd_net(tau_sat, c, ubi, tend_level)
            # dsdt = cpair * dT_dt (dry-static-energy tendency).
            dsdt = cpair * dT_dt
            du_dt, dv_dt, dsdt = momentum_energy_conservation(
                tend_level, dt, dpm, u_ke, v_ke, du_dt, dv_dt, dsdt, pint,
                gravit, tau_net, xv, yv, apply_energy=_launch_shift is None,
            )
            dT_dt = dsdt / cpair
        if _launch_shift is not None:                    # a launch-blend branch
            return du_dt, dv_dt, cpair * dT_dt, tend_level, launch_t

    # Column mean-flow KE removal rate = -integral rho*(u*du+v*dv)*dz. Positive
    # (dissipative) for the orographic path; for a spectral source it is SIGNED
    # (negative where the spectrum accelerates the resolved flow toward c).
    dz = jnp.abs(z_half[:, :-1] - z_half[:, 1:])
    eps_gwd = -jnp.sum(rho * (u * du_dt + v * dv_dt) * dz, axis=1)

    return GWDOutput(du_dt=du_dt, dv_dt=dv_dt, dT_dt=dT_dt, eps_gwd=eps_gwd)
