"""Tune every SCM turbulence closure against a matched LES reference.

Runs a single-column model on the SAME initial sounding, large-scale forcing
and surface boundary condition as an LES of the same case, once per selectable
turbulence scheme, and scores the resulting mean-state profiles against the
LES time-mean. Then gradient-tunes each scheme's spec'd parameters against that
same reference.

CONTROLLED COMPARISON is the whole point, so the things that make it one are
mechanical rather than trusted:

* Every scheme is handed a byte-identical column and forcing built once by
  :mod:`legoesm.atmosphere.forcing.scm.sam_case_scm`; the ONLY difference
  between arms is ``PhysicsConfig.turbulence``. ``_assert_arms_differ_only_in_turbulence``
  checks that rather than assuming it.
* Every scheme is scored over the SAME trailing analysis window as the LES
  reference, on the same levels, with the same mass weights and the same
  metric. The window is printed next to every number.
* Radiation, convection and microphysics are held identical across arms.

Case matching, which is not negotiable:

* BOMEX and RICO apply NO radiation in the LES (``run_bomex_les.py`` has no
  radiation at all; the deck's ``lsf`` temperature tendency is the entire
  thermal forcing), so an SCM with ``radiation="none"`` is an exact match.
* DYCOMS applies a parameterized Stevens (2005) longwave cooling in the LES
  (``run_dycoms_les.py`` ``make_stevens_lw``) that the SCM has no equivalent
  for. Without cloud-top radiative cooling the SCM stratocumulus is a
  different problem, so DYCOMS is REFUSED here rather than scored into a
  confounded number. Porting that forcing to the SCM side is what unblocks it.

Usage::

    JAX_ENABLE_X64=1 python scripts/run/run_scm_les_turbulence_tuning.py \\
        --case bomex --les-dir results/les_ref/bomex
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
import dataclasses
import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_ENABLE_X64", "1")

import equinox as eqx  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax import lax  # noqa: E402
from legoesm.atmosphere.forcing.scm.analytic_scm_case import (  # noqa: E402
    ANALYTIC_SCM_CASES,
    load_analytic_scm_case,
)
from legoesm.atmosphere.forcing.scm.sam_case_scm import (  # noqa: E402
    SAM_SCM_CASES,
    load_sam_scm_case,
)
from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics._shared import exner_function  # noqa: E402
from legoesm.atmosphere.physics.combined import PhysicsConfig  # noqa: E402
from legoesm.atmosphere.physics.microphysics.config import (  # noqa: E402
    MorrisonConfig, apply_microphysics_experiment_flags,
)
from legoesm.atmosphere.physics.turbulence.clubb import CLUBBConfig  # noqa: E402
from legoesm.atmosphere.physics.turbulence.config import (  # noqa: E402
    TurbulenceConfig,
)
from legoesm.core.bulk_flux import neutral_drag_coefficient  # noqa: E402
from legoesm.ml.training import TrainingConfig, create_optimizer  # noqa: E402
from legoesm.training.les_reference import (  # noqa: E402
    SCORED_VARIABLES,
    load_les_reference,
)
from legoesm.core.param_overrides import apply_param_overrides  # noqa: E402
from legoesm.training.param_collector import (  # noqa: E402
    build_registry,
    build_trainable_params,
)
from legoesm.training.scm_rce_metrics import (  # noqa: E402
    normalized_profile_rmse,
    safe_sqrt,
)
from legoesm.training.trainable_params import (  # noqa: E402
    ParamConstraint,
    TrainablePhysicsParams,
    range_to_sigmoid_array,
)

# Every selectable closure in turbulence/integration.py::get_turbulence_fn,
# minus "none" (which is the absence of a closure, not a candidate) and the WRF
# ports with no tunable parameters ("tke" = MYJ, "mynn25", "ysu" = WRF YSU +
# WRF surface layer, R4 vote X17).
TURBULENCE_SCHEMES: tuple[str, ...] = (
    "smagorinsky", "louis", "clubb",
    "holtslag_boville", "edmf",
)

# Cases whose LES applies a radiative forcing the SCM cannot reproduce. Scoring
# these would compare two different problems; see the module docstring.
# RESOLVED for the stratocumulus cases: the Stevens (2005) longwave the LES
# applies is now a shared kernel the SCM selects with
# RadiationConfig(scheme="simple_lw"), so DYCOMS and ASTEX are matched rather
# than confounded. The dict is kept because the NEXT case whose LES applies a
# forcing the SCM cannot reproduce must be refused the same way, not scored.
_RADIATION_MISMATCH: dict[str, str] = {}

# Cases whose LES is driven by the gSAM `doradsimple` longwave, so the SCM arm
# selects the SAME kernel. All three decks set `dolongwave = .true.,
# doradsimple = .true.`.
#
# The KERNEL is shared; its CLOUD term is not, at the default
# `--microphysics none`. With no condensation the SCM column carries only q_v
# (measured: the state's tracer dict holds q_v alone), so the kernel sees zero
# liquid and reduces to its clear-sky term, while the LES has ~0.7 g/kg of
# liquid and the full cloud-top cooling. This comment previously claimed
# cloud-top cooling was "present on both sides", which it is not. The
# difference is identical across the closures being compared, so the ranking
# stands; it is listed in `known_scm_les_differences` in the output manifest.
_SIMPLE_LW_CASES = frozenset({"dycoms", "rf02", "astex"})

ALL_CASES: tuple[str, ...] = tuple(sorted(SAM_SCM_CASES)) + tuple(
    sorted(ANALYTIC_SCM_CASES))


def load_case(name: str, *, nlev: int, dt: float | None):
    """Load a case from whichever registry owns it."""
    if name in SAM_SCM_CASES:
        return load_sam_scm_case(name, nlev=nlev, dt=dt)
    if name in ANALYTIC_SCM_CASES:
        return load_analytic_scm_case(name, nlev=nlev, dt=dt)
    raise ValueError(f"Unknown case {name!r}; choose from {list(ALL_CASES)}")


def case_scored(name: str, override: tuple[str, ...] | None):
    """Variables this CASE is scored on.

    Per-case, not global: a neutral Ekman layer has no theta signal to speak of
    (constant by construction, so normalising by its own spread divides by the
    floor), a dry case has no q_v at all, and CBL has neither rotation nor a
    geostrophic wind so its winds stay ~0.
    """
    if override:
        return tuple(override)
    if name in ANALYTIC_SCM_CASES:
        return tuple(ANALYTIC_SCM_CASES[name].scored)
    return ("theta", "qv")


@dataclass
class CaseArm:
    """One case in a multi-case campaign, with everything it needs."""
    name: str
    case: Any
    reference: Any
    scored: tuple[str, ...]
    hours: float
    analysis_hours: float
    dt: float
    chunk_steps: int
    surface: Any
    prescribed_fluxes: bool
    les_dir: str


DEFAULT_OUTDIR = Path("results/scm_les_turbulence")
DEFAULT_NLEV = 64
DEFAULT_DT_S = 60.0
DEFAULT_ANALYSIS_HOURS = 2.0
DEFAULT_CHUNK_STEPS = 60
DEFAULT_STEPS = 8
DEFAULT_LR = 1.0e-1
GRAD_NONZERO_TOL = 1.0e-14
# Floor on the reference's own spread, so a nearly-uniform profile (u, v in a
# case with weak shear) cannot divide the score by ~0.
PROFILE_FLOOR = 1.0e-8
# Score assigned to a non-finite rollout. Large enough to lose every
# comparison, finite so gradients and the line search still work.
NONFINITE_PENALTY = 1.0e3

# Rank on any arm whose score is a VALID measurement, and let the status
# column say how it was obtained. Excluding "no_reducing_step" dropped
# closures whose DEFAULT score was genuinely good but which the fixed
# line-search scales could not improve -- a scheme scoring 0.2 vanished
# while a worse, marginally tunable one won. Only arms that raised, or
# whose rollout went non-finite, are unrankable.
_RANKABLE = {"ok", "tuned", "no_reducing_step", "no_active_gradient",
             "no_tunable_params"}
# The SCM's window may miss the LES window by at most this fraction of the
# window itself. Not a fraction of the timestep: rounding already bounds that
# residual by half a step, so a step-based test is vacuous. 1% of a 2 h window
# is 72 s, far below the LES frame cadence, while GABLS1's real 0.1 s endpoint
# overshoot is 0.0014% and passes.
_WINDOW_TOL_FRAC = 0.01
_LINE_SEARCH_SCALES = (1.0, 0.5, 0.25, 0.1, 0.05, 0.025, 0.01, 0.005, 0.001)
# Registry namespace for the ATMOSPHERIC turbulence configs. Class names alone
# collide across components (the ocean also registers a TKEConfig).
_ATM_TURB_NAMESPACE = "atm.turb."


# --------------------------------------------------------------------------
# configuration: identical across arms except turbulence
# --------------------------------------------------------------------------

def surface_flux_varies_in_time(case) -> bool:
    """Does this case's PRESCRIBED surface flux change during the run?

    One predicate for two decisions that must never disagree: whether the
    run-constant ``SurfaceLayerConfig`` scalar can carry the flux at all
    (:func:`deck_surface_scalar_fluxes`), and which of the two handover routes
    the arm takes. When these were separate expressions the second silently
    fell through to "no handover" and the closure saw a surface heat flux of
    zero on a case that prescribes one.
    """
    if case.forcing.prescribe != "fluxes":
        return False
    spec = getattr(case, "spec", None)
    return getattr(spec, "surface_theta_flux_fn", None) is not None


def deck_surface_scalar_fluxes(case) -> tuple[float, float] | None:
    """The deck's PRESCRIBED surface (sensible, latent) heat flux [W/m^2, up].

    ``None`` when the case does not prescribe its surface fluxes.

    SAM decks carry SHF/LHF in W/m^2 directly. The dry analytic cases carry a
    kinematic ABSOLUTE-temperature flux ``sfc_theta_flux_K_m_s``, which the SCM
    adds to dT/dt with no Exner factor -- so it inverts exactly through
    ``shf = w_T * rho_sfc * c_pd``, the same relation
    ``sam_case_scm.surface_kinematic_temperature_flux`` applies forwards. They
    are dry, so their latent flux is zero.
    """
    if case.forcing.prescribe != "fluxes":
        return None
    if surface_flux_varies_in_time(case):
        # A TIME-VARYING flux cannot go through THIS route: SurfaceLayerConfig
        # carries one scalar for the whole run, so writing it here freezes the
        # cycle at one instant. Wangara Day 33 measured 113.4 W/m^2 held for
        # 8 h against a cycle peaking at 13:00, and every closure scored ~9x
        # the LES profile's own spread there -- scheme-independent, i.e. the
        # arm, not the closures.
        #
        # It is no longer the end of the story: such a case now takes the
        # PER-STEP route instead (``SCMForcing.flux_to_closure`` ->
        # ``PhysicsState.surface_wth_override``), which carries the whole
        # cycle. Declining here selects that route rather than disabling the
        # handover -- see ``build_arms``.
        return None
    rho_sfc = float(case.rho_sfc)
    surf = getattr(case, "surface", None)
    if isinstance(surf, dict) and "shf" in surf and "lhf" in surf:
        return float(surf["shf"]), float(surf["lhf"])
    spec = getattr(case, "spec", None)
    w_T = getattr(spec, "sfc_theta_flux_K_m_s", None)
    if w_T is None:
        raise ValueError(
            f"case {case.name!r} prescribes surface fluxes but exposes neither "
            "a SAM surface dict nor sfc_theta_flux_K_m_s, so the flux cannot "
            "be handed to the closure."
        )
    return float(w_T) * rho_sfc * constants.c_pd, 0.0


def build_surface_config(case, *, bulk_scheme: str = "constant",
                         flux_to_closure: bool = False):
    """The ONE surface-layer config every arm uses, derived from case physics.

    The SCM default is a fixed ``Cd_neutral = 1.5e-3``, while every one of
    these LES cases drives its momentum stress with a MOST wall model at the
    case roughness. At BOMEX's z0 = 1e-4 m and a ~20 m lowest level the neutral
    log law gives Cd = 1.07e-3 and u* = 0.287 m/s at the 8.75 m/s trade wind --
    which is the LES's u* -- whereas the SCM default gives 0.339 m/s, a 18%
    surface-stress error the closures would otherwise be tuned to compensate
    for.

    So ``Cd_neutral`` is DERIVED as the neutral-MOST drag
    ``kappa^2 / ln^2(z_ref / z0)`` at the case's own z0, evaluated at the SCM's
    lowest full level (the level whose wind ``compute_surface_fluxes`` is
    handed) rather than the 10 m default, which would be inconsistent with
    that wind.

    ``bulk_scheme`` stays "constant" for these cases ON PURPOSE. All three
    prescribe or fix their surface HEAT flux (BOMEX/DYCOMS prescribe SHF/LHF,
    RICO uses fixed van Zanten C_H/C_Q), and the iterative "most" path derives
    heat from MOST scaling while ignoring Ch_neutral -- it would double-count a
    prescribed flux. "constant" with a log-law-derived Cd reproduces the LES
    momentum drag while leaving the heat channel to the case definition.
    """
    from legoesm.atmosphere.physics.turbulence.config import SurfaceLayerConfig
    z0 = float(case.spec.les_z0_m)
    z_ref = float(case.z_full[-1])
    if not z0 > 0.0 or not z_ref > z0:
        raise ValueError(
            f"need 0 < z0 ({z0}) < z_ref ({z_ref}) for a log-law drag."
        )
    cd_neutral = float(neutral_drag_coefficient(z_ref, z0))
    prescribed = case.forcing.prescribe == "fluxes"
    if prescribed:
        ch_neutral = 0.0            # heat comes from the prescribed channel
    elif case.spec.bulk_ch is not None:
        ch_neutral = float(case.spec.bulk_ch)
    else:
        ch_neutral = cd_neutral
    # SurfaceLayerConfig has ONE Ch_neutral and its consumer applies it to both
    # the sensible and the latent flux, so a case whose LES uses separate C_H
    # and C_Q cannot be reproduced exactly. Say so rather than carrying
    # bulk_ce as metadata that merely LOOKS applied.
    if (not prescribed and case.spec.bulk_ce is not None
            and case.spec.bulk_ch is not None
            and abs(case.spec.bulk_ce - case.spec.bulk_ch) > 1.0e-12):
        pct = 100.0 * (case.spec.bulk_ce - case.spec.bulk_ch) / case.spec.bulk_ch
        print(f"  WARNING: {case.name} LES uses separate C_H="
              f"{case.spec.bulk_ch:.6f} and C_Q={case.spec.bulk_ce:.6f}, but "
              f"SurfaceLayerConfig has a single Ch_neutral applied to BOTH "
              f"fluxes. The latent flux therefore runs {pct:+.1f}% off the "
              "LES; moisture tuning will absorb part of that.")
    if bulk_scheme not in ("constant", "most"):
        raise ValueError(
            f"surface bulk_scheme={bulk_scheme!r} not supported here; "
            "choose 'constant' or 'most'."
        )
    if bulk_scheme == "most" and prescribed:
        raise ValueError(
            "bulk_scheme='most' cannot be combined with a prescribed surface "
            "heat flux: the MOST path derives the heat flux from its own "
            "scaling and ignores Ch_neutral, so the prescribed flux would be "
            "counted twice."
        )
    shf = lhf = None
    if flux_to_closure:
        deck = deck_surface_scalar_fluxes(case)
        if deck is not None:
            shf, lhf = deck
    return SurfaceLayerConfig(
        z0=z0, z_ref=z_ref,
        Cd_neutral=cd_neutral, Ch_neutral=ch_neutral,
        bulk_scheme=bulk_scheme,
        prescribed_shflx_w_m2=shf, prescribed_lhflx_w_m2=lhf,
    )


def _dead_params_for(scheme: str) -> frozenset[str]:
    """Config fields with no consumer, for whichever module owns ``scheme``.

    CLUBB is the one that matters today (29 of its 102 coefficients are
    registry entries with no implementation) but nothing here is CLUBB-specific,
    so every closure gets the same check rather than only the one that was
    caught.
    """
    from legoesm.atmosphere.physics.turbulence import config as turb_config
    if scheme == "clubb":
        from legoesm.atmosphere.physics.turbulence import clubb as mod
        return unimplemented_params(mod, mod.CLUBBParams)
    cls_name = {
        "smagorinsky": "SmagorinskyConfig", "louis": "LouisConfig",
        "tke": "TKEConfig",
        "holtslag_boville": "HoltslagBovilleConfig",
        "edmf": "TurbulentEDMFConfig",
    }.get(scheme)
    if cls_name is None:
        raise ValueError(
            f"no config class registered for turbulence scheme {scheme!r}; "
            "add it here rather than silently skipping the dead-parameter "
            "check for a new closure.")
    # The scheme MODULE, not config.py: the config module only declares the
    # fields, so every one of them would read as dead.
    mod = importlib.import_module(
        f"legoesm.atmosphere.physics.turbulence.{scheme}")
    return unimplemented_params(mod, getattr(turb_config, cls_name))


def unimplemented_params(module, config_cls) -> frozenset[str]:
    """Fields of ``config_cls`` with NO consumer anywhere in ``module``.

    A registry entry without an implementation can never be tuned -- its
    gradient is structurally zero -- but the optimizer is handed it anyway and
    reports it as "trained", which is how a fit can claim 33 trained parameters
    while a third of them are wired to nothing.

    DERIVED, not listed. The hardcoded tuple this replaces named 13 of CLUBB's
    29 dead tunables; the other 16 (C13, C7_Lscale0, the two remaining
    C_invrs_tau_*, Lscale_pert_coef, a_const, alpha_corr, omicron,
    pdf_component_stdev_factor_w, thlp2_rad_coef, up2_sfc_coef,
    upsilon_precip_frac_rat, wpxp_Ri_exp, xp3_coef_base, xp3_coef_slope,
    z_displace) went to the optimizer as live parameters. A list goes stale the
    first time the port grows a consumer or the config grows a field; reading
    the source cannot.

    The test is deliberately CRUDE -- the field name appearing anywhere in the
    module outside its own declaration counts as a consumer. It therefore
    UNDER-reports (a name mentioned only in a comment reads as live), which is
    the safe direction: a live parameter wrongly frozen would silently shrink
    the search space, while a dead one wrongly kept is caught by the existing
    zero-gradient gate.
    """
    import inspect
    import re

    src = inspect.getsource(module)
    # Strip BOTH the field declaration and the __param_spec__ registry before
    # looking for consumers. Stripping only the declaration returned an EMPTY
    # dead set for CLUBB -- the spec dict names all 102 parameters in the same
    # file, so every one of them read as live and this check was inert. The
    # per-scheme "n trained" counts that looked like it working were the
    # zero-gradient gate doing the work.
    for pattern in (
        rf'class {config_cls.__name__}\(NamedTuple\):.*?(?=\n\S|\Z)',
        r'^__param_spec__\s*=\s*\{.*?^\}',
    ):
        m = re.search(pattern, src, re.S | re.M)
        if m:
            src = src.replace(m.group(0), '')
    return frozenset(
        f for f in config_cls._fields
        if not re.search(rf'\b{re.escape(f)}\b', src))


def build_physics_config(scheme: str, *, prescribed_fluxes: bool,
                         microphysics: str = "morrison",
                         kessler_variant: str = "escomp",
                         n_c_m3: float | None = None,
                         bulk_ch: float | None = None,
                         bulk_ce: float | None = None,
                         surface=None,
                         clubb_prognostic: bool = True,
                         clubb_routec_inversion: bool = False,
                         smag_stability_form: str = "lilly",
                         simple_lw: bool = False) -> PhysicsConfig:
    """PhysicsConfig with ONLY the turbulence scheme varying.

    ``microphysics`` defaults to "morrison", which is what every LES driver in
    this repo runs today. It is a DEFAULT, not a value derived from the LES
    configuration -- nothing here reads the driver -- so a case whose LES used
    a different scheme would silently stop being a like-for-like comparison.
    ``test_the_les_drivers_still_run_the_scm_default_scheme`` goes red if that
    ever becomes true.

    ``prescribed_fluxes`` zeroes the bulk exchange coefficient for heat on the
    active scheme's surface sub-config. The SCM refuses ``prescribe="fluxes"``
    alongside a live bulk formula (it would double-count the deck's SHF/LHF),
    and the zeroing has to happen identically on every arm or the arms stop
    being comparable.
    """
    if scheme not in TURBULENCE_SCHEMES:
        raise ValueError(
            f"Unknown turbulence scheme {scheme!r}; choose from "
            f"{list(TURBULENCE_SCHEMES)}."
        )
    turb = TurbulenceConfig(scheme=scheme,
                            clubb_routec_inversion=bool(clubb_routec_inversion))
    if scheme == "clubb":
        # The DIAGNOSTIC path (prognostic=False, the library default) reads only
        # six CLUBBParams fields and just four of them have a live gradient
        # (c_K, gamma_coef, lmin_coef, mu) -- beta cancels algebraically there
        # because Skw is passed as zeros, which pins mixt_frac to 0.5. The
        # prognostic path evolves the full moment set and takes the tunable
        # tier-1+2 count from 4 to 35 of 48. The SCM carries the moments in
        # PhysicsState.clubb_moments, so nothing else has to change.
        clubb_cfg = getattr(turb, "clubb", None) or CLUBBConfig()
        turb = turb._replace(
            clubb=clubb_cfg._replace(prognostic=bool(clubb_prognostic))
        )
    if clubb_routec_inversion and not (scheme == "clubb" and clubb_prognostic):
        raise ValueError("--clubb-routec-inversion needs --schemes clubb on the "
                         "prognostic path; elsewhere it would be silently inert.")
    sub = getattr(turb, scheme)
    if scheme == "smagorinsky":
        # The Deardorff stable-length option (PR #1647): stratification shrinks
        # the mixing length instead of driving a stability factor to zero. The
        # Lilly default is untunable on stable cases (its sqrt cutoff has an
        # unbounded gradient); "deardorff" is what makes smagorinsky trainable.
        sub = sub._replace(stability_form=smag_stability_form)
    if surface is None:
        # Fallback for callers with no case in hand (tests): keep the scheme's
        # own default and only honour the prescribed-flux requirement.
        surface = sub.surface
        if prescribed_fluxes:
            surface = surface._replace(Ch_neutral=0.0)
        elif bulk_ch is not None:
            surface = surface._replace(Ch_neutral=float(bulk_ch))
    # The SAME SurfaceLayerConfig object on every arm: the surface boundary
    # must not be a per-scheme degree of freedom.
    turb = turb._replace(**{scheme: sub._replace(surface=surface)})
    base = PhysicsConfig()
    return PhysicsConfig(
        turbulence=turb,
        # The stratocumulus decks run the gSAM doradsimple longwave, so the
        # SCM runs the SAME kernel; every other case has radiation off on
        # both sides. It is IDENTICAL across arms either way, so the
        # across-scheme comparison stays controlled.
        radiation=(base.radiation._replace(scheme="simple_lw")
                   if simple_lw else _scheme_none(base.radiation)),
        convection=_scheme_none(base.convection),
        # Condensation is ON by default, and by default it is the SAME
        # scheme the LES runs. It used to default to "none", which left the
        # single-column cloud layer as supersaturated vapour: no liquid, hence
        # no buoyancy from condensation and -- for the stratocumulus cases --
        # no cloud for the shared Stevens longwave to cool from, which is the
        # entire energy source of those cases. Held identical across arms
        # either way, so the ranking was never biased between closures; it was
        # the wrong regime for all of them.
        microphysics=_microphysics_config(
            base.microphysics, microphysics, n_c_m3, kessler_variant),
        gravity_wave_drag=_scheme_none(base.gravity_wave_drag),
    )


def _scheme_none(component):
    return component._replace(scheme="none")


def _microphysics_config(base, scheme: str, n_c_m3: float | None,
                         kessler_variant: str = "escomp"):
    """Microphysics sub-config, carrying the case's own droplet concentration.

    ``n_c_m3`` is the value the case's LES driver prescribes (140e6 for DYCOMS
    RF01, 55e6 for RF02, 100e6 for ASTEX). Morrison runs with a SPECIFIED
    droplet number rather than a predicted one on both sides, so leaving the
    library default of 1e8 here would give RF02's single column 100 cm^-3
    against its LES's 55 -- a factor 5 in autoconversion, and so a different
    liquid water path feeding the shared longwave.

    A case that prescribes nothing keeps the scheme default, which is what its
    LES uses too.
    """
    cfg = base._replace(scheme=scheme)
    if kessler_variant != "escomp":
        cfg = cfg._replace(kessler=apply_microphysics_experiment_flags(
            cfg.kessler, scheme, kessler_variant=kessler_variant))
    if scheme == "morrison" and cfg.morrison.warm_rain_scheme is None:
        # Pinned kk2000: an unset law resolves to kk2000_cam6 under mg (needs CLUBB relvar).
        cfg = cfg._replace(morrison=cfg.morrison._replace(warm_rain_scheme="kk2000"))
    if scheme != "morrison" or n_c_m3 is None:
        return cfg
    morrison = getattr(cfg, "morrison", None) or MorrisonConfig()
    return cfg._replace(morrison=morrison._replace(Nc_0=float(n_c_m3)))


def _assert_arms_differ_only_in_turbulence(configs: dict[str, PhysicsConfig]) -> None:
    """Every non-turbulence component must be identical across arms."""
    fields = [f for f in PhysicsConfig._fields if f != "turbulence"]
    reference_name = next(iter(configs))
    reference = configs[reference_name]
    for name, cfg in configs.items():
        for field in fields:
            if getattr(cfg, field) != getattr(reference, field):
                raise RuntimeError(
                    f"arm {name!r} differs from {reference_name!r} in "
                    f"PhysicsConfig.{field}; the comparison would not be "
                    "controlled."
                )


# --------------------------------------------------------------------------
# rollout
# --------------------------------------------------------------------------

def _create_scm(cfg: PhysicsConfig, case, dt: float):
    return case.create_scm(
        physics_config=cfg, dt=dt, dtype=jnp.float64,
        time_integrator="forward_euler",
    )


def _make_step_once(scm, dt: float):
    """One pure ``(carry, k) -> (carry, out)`` scan body.

    Uses the SCM's OWN tendency closure (``scm._tend_fn``), which applies the
    physics AND the SCMForcing (subsidence, advective tendencies, prescribed
    surface fluxes / skin temperature). Calling ``physics_fn`` directly instead
    would silently drop the entire large-scale forcing, which for these cases
    is most of the problem.
    """
    step_fn = scm._step_fn
    tend_fn = scm._tend_fn
    dt_arr = jnp.asarray(dt, dtype=jnp.float64)

    def step_once(carry, k):
        state, phys_state = carry
        t = k.astype(jnp.float64) * dt_arr
        new_state, new_phys = step_fn(state, phys_state, tend_fn, dt, t)
        out = (
            new_state.T.data[0, 0, 0],
            new_state.tracers["q_v"].data[0, 0, 0],
            new_state.u.data[0, 0, 0],
            new_state.v.data[0, 0, 0],
            # p_s.data is (1, 1, 1) (a 2-D field with a singleton level axis),
            # so index all three to get a SCALAR. [0, 0] leaves shape (1,) and
            # mismatches the scalar padding in masked_step's lax.cond.
            new_state.p_s.data[0, 0, 0],
        )
        return (new_state, new_phys), out

    return step_once


def _rollout_means(
    params: TrainablePhysicsParams | None,
    *,
    base_cfg: PhysicsConfig,
    case,
    dt: float,
    hours: float,
    analysis_hours: float,
    chunk_steps: int,
):
    """Integrate the column and return the analysis-window time-mean profiles.

    The SCM is rebuilt here, INSIDE the differentiated region, on purpose: the
    physics closure bakes config scalars in at construction, so building it
    once outside would capture concrete floats and give an identically zero
    gradient.
    """
    cfg = base_cfg if params is None else _apply_trainable_params(base_cfg, params)
    scm = _create_scm(cfg, case, dt)
    step_once = jax.checkpoint(_make_step_once(scm, dt))

    nsteps = max(1, int(round(hours * 3600.0 / dt)))
    analysis_steps = max(1, int(round(analysis_hours * 3600.0 / dt)))
    if analysis_steps > nsteps:
        raise ValueError(
            f"analysis window ({analysis_hours} h) exceeds the run ({hours} h)."
        )
    chunk_steps = max(1, int(chunk_steps))
    nchunks = int(math.ceil(nsteps / chunk_steps))
    total_steps = nchunks * chunk_steps
    nlev = case.nlev

    def masked_step(carry, k):
        zeros = (
            jnp.zeros((nlev,), dtype=jnp.float64),
            jnp.zeros((nlev,), dtype=jnp.float64),
            jnp.zeros((nlev,), dtype=jnp.float64),
            jnp.zeros((nlev,), dtype=jnp.float64),
            jnp.zeros((), dtype=jnp.float64),
        )
        return lax.cond(
            k < nsteps,
            lambda c: step_once(c, k),
            lambda c: (c, zeros),
            carry,
        )

    def chunk_body(carry, chunk_index):
        ks = chunk_index * chunk_steps + jnp.arange(chunk_steps)
        return lax.scan(masked_step, carry, ks)

    chunk_body = jax.checkpoint(chunk_body)
    carry0 = (scm.state, scm.phys_state)
    _final, history = lax.scan(chunk_body, carry0, jnp.arange(nchunks))

    T_h, qv_h, u_h, v_h, ps_h = (
        x.reshape((total_steps,) + x.shape[2:])[:nsteps] for x in history
    )
    window = slice(nsteps - analysis_steps, nsteps)
    means = {
        "T": jnp.mean(T_h[window], axis=0),
        "qv": jnp.mean(qv_h[window], axis=0),
        "u": jnp.mean(u_h[window], axis=0),
        "v": jnp.mean(v_h[window], axis=0),
    }
    return means, ps_h


def _theta_from_T(T_profile, p_full):
    """theta = T / Pi on the SCM's own (time-invariant) pressure levels.

    p_s carries no tendency in these cases, so Exner is a constant of the run;
    ``_assert_surface_pressure_static`` verifies that rather than assuming it.

    Uses the shared ``exner_function`` rather than an inline
    ``(p/p_ref)**kappa`` so the SCM, the global model and the CRM cannot drift
    apart on the Poisson exponent.
    """
    return jnp.asarray(T_profile) / exner_function(jnp.asarray(p_full))


def _assert_surface_pressure_static(ps_history, p_s: float, tol_pa: float = 1.0):
    drift = float(jnp.max(jnp.abs(jnp.asarray(ps_history) - p_s)))
    if drift > tol_pa:
        raise RuntimeError(
            f"surface pressure drifted {drift:.3f} Pa (> {tol_pa} Pa) during "
            "the run, so Exner is not a constant of the run and the "
            "theta conversion in _theta_from_T is invalid."
        )
    return drift


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------

def score_against_les(means, *, reference, p_full, scored):
    """Per-variable and combined normalized profile score vs the LES.

    Each variable is normalized by the LES profile's own mass-weighted spread
    (:func:`normalized_profile_rmse`), which is what makes K, kg/kg and m/s
    commensurable, then combined in quadrature.
    """
    mask = jnp.asarray(reference.mask)
    weights = jnp.asarray(reference.weights, dtype=jnp.float64)
    predicted = {
        "theta": _theta_from_T(means["T"], p_full),
        "qv": means["qv"],
        "u": means["u"],
        "v": means["v"],
    }
    # Check EVERY predicted field, not just the scored ones: CBL scores theta
    # alone, so a NaN u/v/qv rollout would otherwise pass with a finite score.
    any_bad = jnp.any(jnp.stack([
        jnp.any(~jnp.isfinite(jnp.asarray(v))) for v in predicted.values()]))
    # Double-where: sanitise BEFORE the arithmetic so no NaN enters the graph.
    # A forward-only where still lets a NaN poison the reverse-mode VJP, which
    # then shows up as a bogus "non-finite gradient" freeze instead of a
    # rejected rollout.
    predicted = {k: jnp.where(jnp.isfinite(v), v, 0.0)
                 for k, v in predicted.items()}
    components = {}
    for name in scored:
        ref_profile = jnp.asarray(
            np.nan_to_num(reference.profiles[name], nan=0.0), dtype=jnp.float64
        )
        pred = jnp.where(mask, predicted[name], 0.0)
        components[name] = normalized_profile_rmse(
            ref_profile, pred, weights, profile_floor=PROFILE_FLOOR,
        )
    stacked = jnp.stack([components[k] for k in sorted(components)])
    combined = safe_sqrt(jnp.mean(stacked ** 2))
    # A non-finite rollout must score WORST, never best. safe_sqrt returns 0
    # for a NaN input (NaN > 0 is False), and 0 is the perfect score, so a
    # scheme that blows up would otherwise rank FIRST -- which is exactly what
    # happened: an mynn25 CBL arm that went non-finite scored 0.000 against
    # louis's 1.938. Map any non-finite component to a large finite penalty
    # (finite so the gradient stays usable and the line search can still
    # reject the step).
    # Check the (nlev,) predictions and the (n_scored,) component scores
    # SEPARATELY -- stacking them together is a shape error.
    any_bad = any_bad | jnp.any(~jnp.isfinite(stacked))
    combined = jnp.where(any_bad, NONFINITE_PENALTY, combined)
    # Every COMPONENT is penalised too. Otherwise a NaN rollout still reports
    # per-variable zeros -- "perfect" -- while only the aggregate is large.
    components = {k: jnp.where(any_bad, NONFINITE_PENALTY, v)
                  for k, v in components.items()}
    # any_bad is returned so no caller ever has to INFER "was this rollout
    # non-finite?" from the score magnitude. A near-uniform reference divided
    # by the 1e-8 spread floor produces a legitimately huge FINITE score, which
    # a >= NONFINITE_PENALTY test misclassifies as a blow-up.
    return components, combined, any_bad


# --------------------------------------------------------------------------
# trainable parameters
# --------------------------------------------------------------------------

def _scheme_keys_for(scheme: str) -> set[str]:
    """Registry scheme keys carrying the tunable leaves of ``scheme``.

    Full CLUBB nests its closure coefficients one level down in ``.params``
    (a ``CLUBBParams``), and it is that nested tuple which carries the
    ``__param_spec__``, so the key is CLUBBParams rather than CLUBBConfig.
    """
    cfg = build_physics_config(scheme, prescribed_fluxes=False)
    sub = getattr(cfg.turbulence, scheme)
    target = sub.params if scheme == "clubb" else sub
    wanted = type(target).__name__
    # Class name alone is NOT unique across the registry: the ocean's vertical
    # mixing also registers a TKEConfig ('ocean.vm.tke'), so matching on the
    # name collected the ocean's parameters and then tried to splice them into
    # the atmospheric config ("TKEConfig has no field(s) ['Prandtl_tke0',
    # 'lc_coeff', ...]"). Restrict to the atmospheric turbulence namespace.
    keys = {m.scheme_key for m in build_registry()
            if m.config_class == wanted
            and m.scheme_key.startswith(_ATM_TURB_NAMESPACE)}
    if not keys:
        raise RuntimeError(
            f"no __param_spec__ registered under {_ATM_TURB_NAMESPACE!r} for "
            f"{wanted} (scheme {scheme!r}); it cannot be tuned."
        )
    # Every collected field must exist on the config the overrides are spliced
    # into, or apply_param_overrides raises mid-rollout.
    fields = set(type(target)._fields)
    stray = {m.field for m in build_registry()
             if m.scheme_key in keys and m.field not in fields}
    if stray:
        raise RuntimeError(
            f"registry entries {sorted(stray)} for scheme {scheme!r} are not "
            f"fields of {wanted}; the scheme_key lookup matched the wrong "
            "config."
        )
    return keys


def _apply_trainable_params(base_cfg: PhysicsConfig,
                            params: TrainablePhysicsParams) -> PhysicsConfig:
    """Splice traced leaves into the active turbulence sub-config."""
    scheme = base_cfg.turbulence.scheme
    sub = getattr(base_cfg.turbulence, scheme)
    overrides = params.to_overrides()
    for _scheme_key, field_values in overrides.items():
        if scheme == "clubb":
            sub = sub._replace(
                params=apply_param_overrides(sub.params, field_values)
            )
        else:
            sub = apply_param_overrides(sub, field_values)
    return base_cfg._replace(
        turbulence=base_cfg.turbulence._replace(**{scheme: sub})
    )


def _raw_from_physical(value: float, constraint: ParamConstraint):
    arr = jnp.asarray(value, dtype=jnp.float64)
    if constraint.transform == "sigmoid":
        return range_to_sigmoid_array(
            arr, constraint.min_val, constraint.max_val,
        ).astype(jnp.float64)
    if constraint.transform == "softplus":
        y = jnp.maximum(arr, jnp.asarray(PROFILE_FLOOR, dtype=jnp.float64))
        # overflow-safe inverse of softplus: log(exp(y)-1) == y + log1p(-exp(-y))
        return (y + jnp.log1p(-jnp.exp(-y))).astype(jnp.float64)
    return arr


def _initial_params(scheme: str, tier: str, *, seed: int | None = None,
                    jitter: float = 0.0) -> TrainablePhysicsParams:
    """Initial trainable params for a scheme.

    With ``seed is None`` (default) this is the deterministic prior, exactly as
    before. With a seed AND ``jitter > 0`` each RAW (unconstrained, pre-sigmoid)
    leaf gets additive Gaussian noise of scale ``jitter``, giving a different
    but reproducible starting point per seed. The spread of the tuned results
    across seeds is the optimization/landscape uncertainty -- the tuning itself
    is full-batch deterministic gradient descent, so a jittered START is the
    ONLY thing that makes distinct seeds explore distinct optima.
    """
    params = build_trainable_params(
        active_scheme_keys=_scheme_keys_for(scheme),
        tier=tier,
        dtype=jnp.float64,
    )
    if seed is None or jitter <= 0.0 or not params.constraints:
        return params
    import jax
    # One key per leaf, split from the seed, so adding/removing a param does not
    # reshuffle the noise on the others (stable across tier changes).
    key = jax.random.PRNGKey(seed)
    raw = dict(params.raw_values)
    for name, k in zip(sorted(raw), jax.random.split(key, len(raw))):
        raw[name] = raw[name] + jitter * jax.random.normal(
            k, raw[name].shape, dtype=raw[name].dtype)
    return TrainablePhysicsParams(raw_values=raw, constraints=params.constraints)


def _grad_stats(grads: TrainablePhysicsParams, tol: float) -> dict[str, dict]:
    stats = {}
    for constraint in grads.constraints:
        grad = grads.raw_values[constraint.name]
        abs_max = float(jnp.max(jnp.abs(grad)))
        finite = bool(jnp.all(jnp.isfinite(grad)))
        stats[constraint.name] = {
            "abs_max": abs_max,
            "finite": finite,
            "nonzero": bool(finite and abs_max > tol),
        }
    return stats


def _filter_params(params: TrainablePhysicsParams,
                   keep: set[str]) -> TrainablePhysicsParams:
    constraints = [c for c in params.constraints if c.name in keep]
    raw = {c.name: params.raw_values[c.name] for c in constraints}
    return TrainablePhysicsParams(raw_values=raw, constraints=constraints)


def _assert_strict_bounds(params: TrainablePhysicsParams) -> None:
    physical = params.as_dict()
    for constraint in params.constraints:
        value = physical[constraint.name]
        if not bool(jnp.all(jnp.isfinite(value))):
            raise RuntimeError(f"{constraint.name} is non-finite after transform")
        lo = jnp.asarray(constraint.min_val, dtype=value.dtype)
        hi = jnp.asarray(constraint.max_val, dtype=value.dtype)
        if not bool(jnp.all((value > lo) & (value < hi))):
            raise RuntimeError(
                f"{constraint.name}={np.asarray(value)} escaped strict bounds "
                f"({constraint.min_val}, {constraint.max_val})"
            )


# --------------------------------------------------------------------------
# per-scheme evaluation and tuning
# --------------------------------------------------------------------------

@dataclass
class SchemeResult:
    scheme: str
    # ok / tuned            -> rankable, score reflects a real optimisation
    # no_reducing_step      -> line search never accepted; score IS the default
    # no_active_gradient    -> every parameter disconnected from the loss
    # no_tunable_params     -> nothing spec'd to tune
    # failed / tune_failed  -> raised
    status: str
    score_default: float | None = None
    score_tuned: float | None = None
    components_default: dict[str, float] | None = None
    components_tuned: dict[str, float] | None = None
    n_trained: int = 0
    frozen: dict[str, str] | None = None
    parameters: list[dict[str, Any]] | None = None
    loss_history: list[float] | None = None
    error: str | None = None
    wall_s: float = 0.0
    ps_drift_pa: float | None = None
    nonfinite_cases: list[str] | None = None
    per_case_default: dict[str, float] | None = None
    per_case_tuned: dict[str, float] | None = None
    # mean of s_i(tuned)/s_i(default); 1.0 = no net change. None when
    # the scheme was never tuned.
    score_relative_tuned: float | None = None
    # Analysis-window mean profiles at the TUNED parameters, one dict per arm
    # in `arms` order. None until the scheme has actually been tuned.
    profiles_tuned: list[dict[str, np.ndarray]] | None = None
    # How many times the line search found the optimizer's direction pointing
    # UPHILL and the momentum buffer had to be dropped to continue. A fit with
    # several of these converged despite the optimizer, not because of it.
    n_momentum_restarts: int = 0


def _arm_config(scheme: str, arm: "CaseArm", args) -> PhysicsConfig:
    return build_physics_config(
        scheme, prescribed_fluxes=arm.prescribed_fluxes,
        microphysics=args.microphysics,
        kessler_variant=getattr(args, "kessler_variant", "escomp"),
        n_c_m3=arm.case.spec.les_n_c_m3,
        simple_lw=arm.name in _SIMPLE_LW_CASES,
        bulk_ch=arm.case.spec.bulk_ch, bulk_ce=arm.case.spec.bulk_ce,
        surface=arm.surface, clubb_prognostic=args.clubb_prognostic,
        clubb_routec_inversion=getattr(args, "clubb_routec_inversion", False),
        smag_stability_form=getattr(args, "smag_stability_form", "lilly"),
    )


def _arm_score(scheme: str, arm: "CaseArm", args, params=None,
               base_cfg=None):
    """Score one arm. ``params`` traced => differentiable."""
    cfg = base_cfg if base_cfg is not None else _arm_config(scheme, arm, args)
    means, ps_hist = _rollout_means(
        params, base_cfg=cfg, case=arm.case, dt=arm.dt, hours=arm.hours,
        analysis_hours=arm.analysis_hours, chunk_steps=arm.chunk_steps,
    )
    # theta = T/Exner uses the case's FIXED p_full, which is only valid while
    # p_s is static. Discarding ps_hist left this check permanently
    # unexecuted while the output still advertised it.
    #
    # ONLY on the untraced path: the assert concretizes with float(), so
    # calling it inside the differentiated loss would raise
    # TracerArrayConversionError. params is None exactly on the evaluation
    # path, which is where a drift would show up anyway -- the tuned
    # parameters cannot change p_s, only the physics can.
    drift = (None if params is not None
             else _assert_surface_pressure_static(ps_hist, arm.case.p_s))
    components, combined, bad = score_against_les(
        means, reference=arm.reference, p_full=arm.case.p_full,
        scored=arm.scored,
    )
    return means, drift, components, combined, bad


def joint_score(scheme: str, arms: list, args, params=None, cfgs=None,
                case_norm: dict[str, float] | None = None):
    """Aggregate across cases.

    Each arm's score is normalised by that case's OWN reference spread, which
    makes the arms dimensionless. It does NOT make them the same size, and the
    difference decides what the optimizer actually fits.

    ``case_norm=None`` is the plain mean of those scores. It weights every
    regime's ABSOLUTE normalized error equally, so a case every scheme fits
    badly contributes proportionally more gradient than a case every scheme
    already fits. Measured on the five-case run, that put 43% of the joint
    loss on ekman (70% for tke) against 3.1% on bomex -- i.e. the "joint" fit
    was largely an ekman fit, which is not what a generalization fit means.

    ``case_norm`` supplies each case's score at DEFAULT parameters, making the
    loss the mean of ``s_i(p)/s_i(p_default)`` -- the fraction of each
    regime's own default error that remains. Every regime then enters with
    equal improvement HEADROOM regardless of how hard it is in absolute terms.
    The normalisers are constants captured before tuning; recomputing them
    from the traced parameters would make the loss scale-invariant and
    meaningless.
    """
    per_case, per_components, drifts, means_out = {}, {}, {}, []
    nonfinite = set()
    total = None
    for i, arm in enumerate(arms):
        cfg = None if cfgs is None else cfgs[i]
        _m, _drift, comp, combined, bad = _arm_score(
            scheme, arm, args, params=params, base_cfg=cfg)
        means_out.append(_m)
        # per_case reports the RAW score in every mode, so the per-case table
        # means the same thing whichever aggregation produced the fit.
        per_case[arm.name] = combined
        per_components[arm.name] = comp
        if _drift is not None:
            drifts[arm.name] = float(_drift)
        # The FLAG, not the magnitude. `bad` is traced when params is not
        # None, so it is only concretized on the evaluation path -- which is
        # the only path that reports a non-finite arm anyway.
        if params is None and bool(bad):
            nonfinite.add(arm.name)
        contribution = combined
        if case_norm is not None:
            # Floor the divisor: a case already fitted to well inside the
            # reference's own spread has no headroom left, and dividing by it
            # would turn its remaining noise into the dominant gradient --
            # the exact pathology this aggregation exists to remove, merely
            # moved to the other end.
            contribution = combined / max(
                float(case_norm[arm.name]), args.relative_norm_floor)
        total = contribution if total is None else total + contribution
    joint = total / float(len(arms))
    joint_score.last_ps_drift_pa = drifts
    joint_score.last_nonfinite = nonfinite
    joint_score.last_means = means_out
    return joint, per_case, per_components


def relative_joint(per_case: dict[str, float],
                   case_norm: dict[str, float] | None,
                   floor: float) -> float | None:
    """Mean of ``s_i / s_i^0`` -- the fraction of each regime's DEFAULT error
    that survives tuning.

    1.0 is "no net change", below 1.0 is "improved on average headroom". It is
    reported for every run, including runs fitted with the plain mean, because
    it is the number that says whether one parameter set helped every regime
    or bought one regime at another's expense. Costs no extra rollouts: the
    per-case scores are already raw.
    """
    if not case_norm:
        return None
    return float(np.mean([
        per_case[c] / max(float(case_norm[c]), floor) for c in per_case
    ]))


def line_search_verdict(*, accepted: bool, restarted: bool,
                        dir_deriv: float) -> str:
    """What to do after one pass of the line search: accept / restart / stop.

    ``dir_deriv`` is ``sum(grad . update)``. optax returns updates to be
    ADDED, so ``dir_deriv < 0`` is a descent direction and every scale in
    ``_LINE_SEARCH_SCALES`` shrinks the same direction: if a descent direction
    was rejected at all nine scales the fit really has stalled. A REJECTED
    direction with ``dir_deriv > 0`` points uphill, and no positive scale of it
    can ever reduce the loss -- that is Adam's momentum buffer disagreeing with
    the current gradient, not a step that is too long. Dropping the buffer
    turns it back into a descent direction, so it is worth exactly one retry
    per step; ``restarted`` is what bounds it to one and keeps a genuinely
    converged fit from looping.

    MEASURED (job 9417294, 7 cases): the uphill branch did NOT fire on either
    scheme that stalls. mynn25 reported ``dL = -5.25`` at its stall and
    smagorinsky ``dL = -2.08e17`` -- both descent directions rejected at every
    scale down to 1e-4 of the step. So stale momentum is NOT why these fits
    stop, and this branch is a bounded guard for a case not yet observed, not
    the explanation. The measured cause is a locally NON-SMOOTH objective
    (smagorinsky's ``sqrt(max(0, 1 - Ri/Pr_t))`` cutoff has an unbounded
    derivative; mynn25 runs against its D25 denominator floor on cbl), where a
    correct gradient predicts a decrease the finite step does not deliver.
    Do not read this helper as the fix for a stalled fit.
    """
    if accepted:
        return "accept"
    if restarted or dir_deriv <= 0.0:
        return "stop"
    return "restart"


def tune_scheme_multicase(scheme: str, *, arms, args, cfgs,
                          case_norm: dict[str, float] | None = None,
                          default_per_case: dict[str, float] | None = None,
                          ) -> SchemeResult:
    """Tune ONE parameter set per scheme against ALL cases at once.

    ``case_norm`` selects the aggregation: ``None`` is the plain mean of
    the per-case scores, a dict of per-case DEFAULT scores makes the loss
    the mean of ``s_i/s_i^0``. See :func:`joint_score`.
    """
    result = SchemeResult(scheme=scheme, status="tuned")
    t0 = time.time()

    params_all = _initial_params(
        scheme, args.tier,
        seed=getattr(args, "seed", None),
        jitter=getattr(args, "init_jitter", 0.0))
    if not params_all.constraints:
        result.status = "no_tunable_params"
        result.wall_s = time.time() - t0
        return result

    def loss_fn(params: TrainablePhysicsParams):
        joint, _pc, _comp = joint_score(scheme, arms, args, params=params,
                                        cfgs=cfgs, case_norm=case_norm)
        return joint

    # JIT the value-and-grad and the line-search candidate score, with the
    # trainable params as the only traced argument (arms/cfgs/args captured as
    # compile-time constants). Without this the whole rollout + reverse-mode ran
    # EAGERLY, dispatching every primitive op separately. The size of the win
    # depends on whether a scheme is DISPATCH-bound or COMPUTE-bound, and the
    # dispatch-bound (algebraic) schemes benefit FAR more:
    #   louis (algebraic):  value_and_grad 14.4 s eager -> 0.36 s jit = ~40x
    #                       (its real compute is tiny; eager was ~all dispatch).
    #   CLUBB (15-moment, implicit band solves): 344 s -> 238 s = ~1.45x
    #                       (genuinely compute-bound; little dispatch to save).
    # A full 8-scheme cheap-tier seed dropped from 10.8 h to 1.84 h (~5.9x
    # wall; the fused-graph compile, one per scheme, caps it below the per-eval
    # 40x). NET is scheme-mix-dependent, biggest where eager dispatch dominated.
    #
    # Two compiles per scheme, not one (codex review): the preflight below
    # traces the FULL param set, then the loop traces the FILTERED trainable set
    # (frozen leaves dropped), a different cache key. Both are one-time.
    #
    # jit fuses/reassociates, so loss and gradient match eager to fp round-off
    # (loss ~3e-16, grad ~2e-14 on a bomex CLUBB step; the 3-step trajectory was
    # byte-identical), NOT bitwise. A near-TIED line-search candidate could
    # therefore be accepted differently step-to-step -- a different valid step,
    # not a wrong one (codex/GLM review). The loss path has no RNG or wall-clock
    # (the only jax.random is the one-time init jitter, outside this), so there
    # is no host state for jit to freeze.
    jit_value_and_grad = eqx.filter_jit(eqx.filter_value_and_grad(loss_fn))
    jit_candidate_score = eqx.filter_jit(
        lambda p: joint_score(scheme, arms, args, params=p,
                              cfgs=cfgs, case_norm=case_norm))

    preflight_loss, preflight_grads = jit_value_and_grad(params_all)
    if not np.isfinite(float(preflight_loss)):
        result.status = "failed"
        result.error = f"preflight loss non-finite: {float(preflight_loss)}"
        result.wall_s = time.time() - t0
        return result
    stats = _grad_stats(preflight_grads, args.grad_nonzero_tol)
    # The gradient SPECTRUM, not just its zero/non-zero flag. A loss of order 1
    # whose gradient is 1e15 is not a physical sensitivity -- it is a near-
    # singular denominator or a clip boundary, and it is why no line-search
    # scale can find a reducing step (measured: clubb dL = -9.95e14,
    # smagorinsky -1.82e17, both descent directions rejected at every scale).
    # Printed unconditionally so a stalled fit names its own worst parameter
    # instead of needing a second job to find it.
    _ranked = sorted(stats.items(), key=lambda kv: -kv[1]["abs_max"])
    _top = "  ".join(f"{n.rsplit('.', 1)[-1]}={s['abs_max']:.3g}"
                     for n, s in _ranked[:8])
    print(f"    [{scheme}] preflight loss={float(preflight_loss):.6g} "
          f"|grad| max-to-min {_ranked[0][1]['abs_max']:.3g} .. "
          f"{_ranked[-1][1]['abs_max']:.3g}\n"
          f"    [{scheme}] largest: {_top}", flush=True)

    dead = _dead_params_for(scheme)

    def _reason(name, stat):
        if not stat["finite"]:
            return "non-finite gradient"
        if name.rsplit(".", 1)[-1] in dead:
            return "UNIMPLEMENTED: no consumer anywhere in the scheme module"
        return f"|grad| <= {args.grad_nonzero_tol:g} in preflight"

    frozen = {n: _reason(n, st) for n, st in stats.items() if not st["nonzero"]}
    keep = {n for n, st in stats.items() if st["nonzero"]}
    # A parameter with no consumer must NEVER reach the optimizer, whatever its
    # measured gradient. Relying on the zero-gradient gate alone let 16 of
    # CLUBB's 29 dead tunables through as "trained": the gate tests |grad| >
    # 1e-14, and a dead leaf in a long rollout can pick up round-off noise
    # above that floor. Excluding them structurally is what makes n_trained
    # mean what it says.
    dead_but_live = {n for n in keep if n.rsplit(".", 1)[-1] in dead}
    if dead_but_live:
        for n in sorted(dead_but_live):
            frozen[n] = ("UNIMPLEMENTED: no consumer anywhere in the scheme "
                         f"module, yet |grad| = {stats[n]['abs_max']:.3g} "
                         "> tol -- round-off on a disconnected leaf")
        keep -= dead_but_live
        print(f"    [{scheme}] {len(dead_but_live)} parameter(s) with no "
              f"consumer had a NON-zero gradient and were excluded anyway: "
              f"{', '.join(sorted(n.rsplit('.', 1)[-1] for n in dead_but_live))}",
              flush=True)
    result.frozen = frozen
    if not keep:
        result.status = "no_active_gradient"
        result.wall_s = time.time() - t0
        return result

    params = _filter_params(params_all, keep)
    _assert_strict_bounds(params)
    result.n_trained = len(params.constraints)

    optimizer = create_optimizer(TrainingConfig(
        lr=args.lr, warmup_steps=args.warmup_steps,
        total_steps=max(args.steps, 1), grad_clip_norm=args.grad_clip_norm,
        optimizer=args.optimizer))
    opt_state = optimizer.init(eqx.filter(params, eqx.is_array))
    loss_history = [float(preflight_loss)]

    for step in range(1, args.steps + 1):
        loss, grads = jit_value_and_grad(params)
        loss_val = float(loss)
        bad = {n: st for n, st in _grad_stats(
            grads, args.grad_nonzero_tol).items()
            if not st["finite"] or not st["nonzero"]}
        if bad:
            result.error = f"gradient gate failed at step {step}: {bad}"
            result.status = "failed"
            break
        accepted, note, restarted = False, "", False
        while True:
            updates, opt_next = optimizer.update(
                eqx.filter(grads, eqx.is_array), opt_state,
                eqx.filter(params, eqx.is_array))
            # Directional derivative of the loss along the update optax
            # actually proposes. optax returns updates to be ADDED, so a
            # descent direction is dL = sum(g . u) < 0, and NO line-search
            # scale can rescue a direction with dL > 0. Measuring it separates
            # two unrelated causes that "no reducing step" used to report with
            # one message: "the step is too big" (dL < 0, every scale still
            # rejected, so the reduction fell under the comparison's
            # resolution) from "the direction is uphill" (dL > 0, which is
            # stale momentum -- Adam's m is an average over past steps and can
            # point against the current gradient -- and is not a step-size
            # problem at all).
            dir_deriv = float(sum(
                jnp.sum(g * u) for g, u in zip(
                    jax.tree_util.tree_leaves(
                        eqx.filter(grads, eqx.is_array)),
                    jax.tree_util.tree_leaves(
                        eqx.filter(updates, eqx.is_array)))))
            best_rejected = None
            for scale in _LINE_SEARCH_SCALES:
                cand = eqx.apply_updates(
                    params,
                    jax.tree_util.tree_map(lambda x: x * scale, updates))
                _assert_strict_bounds(cand)
                # Score the candidate PER CASE, not just as the aggregate. A
                # non-finite rollout is mapped to exactly NONFINITE_PENALTY in
                # the case that blew up, but the objective is a MEAN over
                # cases, so one blown case among five contributes only ~200 --
                # far under the penalty. Testing the aggregate therefore did
                # not reliably reject a blown-up candidate, and could not
                # reject one at all under an aggregation that divides each
                # case by a normalizer above 1.
                cand_joint, cand_per_case, _ = jit_candidate_score(cand)
                cand_loss = float(cand_joint)
                if any(float(v) >= NONFINITE_PENALTY
                       for v in cand_per_case.values()):
                    continue
                if np.isfinite(cand_loss) and cand_loss < loss_val:
                    params, opt_state = cand, opt_next
                    loss_history.append(cand_loss)
                    accepted = True
                    break
                if np.isfinite(cand_loss) and (
                        best_rejected is None or cand_loss < best_rejected[1]):
                    best_rejected = (scale, cand_loss)
            verdict = line_search_verdict(
                accepted=accepted, restarted=restarted, dir_deriv=dir_deriv)
            if verdict != "restart":
                if not accepted and best_rejected is not None:
                    note = (f" dL={dir_deriv:.3g} best rejected "
                            f"{best_rejected[1]:.10g} at scale "
                            f"{best_rejected[0]:g}")
                elif not accepted:
                    note = f" dL={dir_deriv:.3g} every scale non-finite"
                break
            # Uphill direction: the momentum buffer, not the step size, is what
            # blocks progress, so scaling it down cannot help. Drop the buffer
            # and retry this step once from the raw gradient, which IS a
            # descent direction. Re-init also restarts the cosine learning-rate
            # schedule at its peak -- a warm restart, deliberate: a stalled fit
            # has nothing to lose from a larger step it must still pass the
            # line search to take.
            restarted = True
            opt_state = optimizer.init(eqx.filter(params, eqx.is_array))
            result.n_momentum_restarts += 1
        print(f"    [{scheme}] step {step}/{args.steps} joint={loss_val:.6g} "
              f"{'accepted' if accepted else 'no reducing step -> stop'}"
              f"{' (after momentum restart)' if restarted and accepted else ''}"
              f"{note}", flush=True)
        if not accepted:
            if step == 1:
                result.status = "no_reducing_step"
            break

    result.loss_history = loss_history
    tuned_cfgs = [_materialize_static(_apply_trainable_params(c, params))
                  for c in cfgs]
    # Scored with case_norm=None on purpose: score_tuned must be the SAME
    # metric as score_default whichever aggregation drove the fit, or the
    # headline default-vs-tuned comparison silently changes units. The
    # aggregation actually minimised is reported alongside it.
    joint, per_case, per_comp = joint_score(scheme, arms, args, params=None,
                                            cfgs=tuned_cfgs)
    result.score_tuned = float(joint)
    # The TUNED profiles cost NOTHING extra: the call above already rolled
    # every arm out at the tuned parameters to produce score_tuned, and
    # `last_means` holds exactly those rollouts. Capturing them here is what
    # lets the per-case figure draw the fit instead of only its starting
    # point -- previously the npz held DEFAULT profiles alone, so a figure
    # captioned with a tuned ranking showed untuned curves.
    result.profiles_tuned = [
        {"theta": np.asarray(_theta_from_T(mm["T"], a.case.p_full)),
         "qv": np.asarray(mm["qv"]), "u": np.asarray(mm["u"]),
         "v": np.asarray(mm["v"])}
        for a, mm in zip(arms, joint_score.last_means)
    ]
    # Normalised by the DEFAULT scores, not by case_norm: the headroom
    # number is reported in BOTH aggregations, and case_norm is None in
    # 'mean' mode. Reporting it only when it happened to drive the fit is
    # what made the --joint-aggregation help text ('both are reported')
    # false.
    result.score_relative_tuned = relative_joint(
        {k: float(v) for k, v in per_case.items()}, default_per_case,
        args.relative_norm_floor)
    result.per_case_tuned = {k: float(v) for k, v in per_case.items()}
    result.components_tuned = {
        k: {kk: float(vv) for kk, vv in c.items()}
        for k, c in per_comp.items()}
    # The TUNED evaluation's non-finite flag was dropped on the floor, so an
    # arm whose tuned parameters blow up kept the clean flag from its DEFAULT
    # evaluation and stayed rankable -- possibly first. Union the two: an arm
    # is penalised if EITHER evaluation went non-finite.
    result.nonfinite_cases = sorted(
        set(result.nonfinite_cases or [])
        | set(getattr(joint_score, "last_nonfinite", set())))

    meta = {f"{m.scheme_key}.{m.field}": m for m in build_registry()}
    phys, allphys = params.as_dict(), params_all.as_dict()
    trained_names = {c.name for c in params.constraints}
    result.parameters = [{
        "name": c.name, "units": getattr(meta.get(c.name), "units", None),
        "default": float(np.asarray(allphys[c.name])),
        "tuned": (float(np.asarray(phys[c.name]))
                  if c.name in trained_names else None),
        "lower": c.min_val, "upper": c.max_val,
        "trained": c.name in trained_names,
        "frozen_reason": frozen.get(c.name),
    } for c in params_all.constraints]
    result.wall_s = time.time() - t0
    return result


def _materialize_static(cfg: PhysicsConfig) -> PhysicsConfig:
    """Turn traced 0-d arrays back into Python floats for a non-traced rerun."""
    return jax.tree_util.tree_map(
        lambda x: float(x) if isinstance(x, jax.Array) and x.ndim == 0 else x,
        cfg,
    )


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--case", choices=list(ALL_CASES),
                   help="single case (shorthand for --cases NAME:DIR)")
    p.add_argument("--les-dir", type=Path,
                   help="LES output directory for --case")
    p.add_argument("--cases", default=None,
                   help="comma-separated NAME:LES_DIR pairs. ONE parameter set "
                        "per scheme is fitted to all of them jointly, so a "
                        "setting that wins on one regime by wrecking another "
                        "cannot score well. Choices: "
                        + ",".join(ALL_CASES))
    p.add_argument("--outdir", type=Path, default=None)
    p.add_argument("--schemes", default="all",
                   help="comma-separated subset, or 'all'")
    p.add_argument("--nlev", type=int, default=DEFAULT_NLEV)
    p.add_argument("--dt", type=float, default=None,
                   help="physics timestep, ALL cases. Default: each case's own "
                        "spec value (60 s for the cumulus decks, 10 s for the "
                        "dry PBL cases). A single 60 s step blew mynn25 up on "
                        "CBL, whose convective eddy turnover is ~850 s.")
    p.add_argument("--hours", type=float, default=None,
                   help="SCM run length; defaults to the LES record length")
    p.add_argument("--analysis-hours", type=float,
                   default=DEFAULT_ANALYSIS_HOURS)
    p.add_argument("--chunk-steps", type=int, default=DEFAULT_CHUNK_STEPS)
    p.add_argument("--seed", type=int, default=None,
                   help="jitter the INITIAL params with this seed (default "
                        "None = deterministic prior, unchanged). Distinct "
                        "seeds explore distinct optima only when --init-jitter "
                        ">0; use several to assess tuning uncertainty.")
    p.add_argument("--init-jitter", type=float, default=0.25,
                   help="Gaussian scale (raw/pre-sigmoid space) on the initial "
                        "params when --seed is set. 0 disables jitter.")
    p.add_argument("--smag-stability-form", default="lilly",
                   choices=["lilly", "deardorff", "wrf_km3"],
                   help="smagorinsky stable-stratification treatment. 'lilly' "
                        "(default, unchanged) is untunable on stable cases; "
                        "'deardorff' (PR #1647) shrinks the mixing length and "
                        "is trainable.")
    p.add_argument("--tier", default="extended",
                   choices=("core", "extended", "aggressive"))
    p.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    p.add_argument("--lr", type=float, default=DEFAULT_LR)
    p.add_argument("--warmup-steps", type=int, default=0)
    p.add_argument("--grad-clip-norm", type=float, default=1.0)
    p.add_argument("--optimizer", default="muon",
                   choices=("muon", "muon_partitioned", "adam", "adamw"))
    p.add_argument("--grad-nonzero-tol", type=float, default=GRAD_NONZERO_TOL)
    p.add_argument("--score-variables", default="",
                   dest="score_variables",
                   help="comma-separated scored profiles. Default excludes u "
                        "and v: the SCM uses a constant-Cd surface drag while "
                        "the LES uses a z0 log-law wall model, so the momentum "
                        "profiles carry a surface-drag mismatch that tuning "
                        "would absorb into the turbulence parameters. The heat "
                        "and moisture fluxes ARE matched (both prescribed from "
                        "the deck), so theta and qv are the well-posed target.")
    p.add_argument("--clubb-prognostic", action=argparse.BooleanOptionalAction,
                   default=True,
                   help="run full CLUBB on its prognostic path. The diagnostic "
                        "default leaves 44 of 48 tunable params with a zero "
                        "gradient; prognostic makes 35 of 48 live.")
    p.add_argument("--clubb-routec-inversion", action=argparse.BooleanOptionalAction,
                   default=False,
                   help="Route C: Grenier-Bretherton (2001) subgrid inversion with "
                        "explicit cloud-top entrainment inside CLUBB (prognostic "
                        "path only). Widths of its smooth switches are CLUBBConfig "
                        "fields.")
    p.add_argument("--surface-bulk-scheme", default="constant",
                   choices=("constant", "most"),
                   help="surface flux law, IDENTICAL on every arm. 'constant' "
                        "uses a Cd derived from the neutral log law at the "
                        "case's own LES z0 (which reproduces the LES u*), and "
                        "is required whenever the case prescribes its surface "
                        "heat flux, since the MOST path would double-count it.")
    p.add_argument("--kessler-variant", choices=("escomp", "icon"), default="escomp")
    p.add_argument("--microphysics", default="morrison",
                   help="microphysics scheme, held identical across arms. "
                        "Defaults to morrison, which is the scheme every LES "
                        "driver here runs today. 'none' means "
                        "the SCM cannot condense at all, so its cloud layer "
                        "is supersaturated vapour where the LES holds liquid "
                        "and the stratocumulus cases lose their cloud-top "
                        "radiative cooling entirely.")
    p.add_argument("--surface-flux-to-closure",
                   action=argparse.BooleanOptionalAction, default=False,
                   help="Hand a case deck's PRESCRIBED surface heat/moisture "
                        "flux to the turbulence closure as its lower boundary "
                        "condition, instead of zeroing the exchange "
                        "coefficient and injecting the flux as a separate "
                        "column tendency afterwards. The old path left every "
                        "closure computing a surface flux of exactly ZERO, "
                        "which disables the defining pathway of every "
                        "flux-driven nonlocal scheme (YSU's convective "
                        "velocity scale, PBL depth, entrainment and "
                        "countergradient all come from shflx). Default False "
                        "reproduces the historical runs bit for bit.")
    p.add_argument("--joint-aggregation", default="mean",
                   choices=["mean", "default_relative"],
                   help="How the per-case scores become ONE number for the "
                        "optimizer. 'mean' is the plain mean of the "
                        "spread-normalized scores; it weights every regime's "
                        "ABSOLUTE error equally, which on the five-case run "
                        "put 43%% of the loss on ekman and 3%% on bomex. "
                        "'default_relative' minimizes the mean of "
                        "s_i/s_i(default), so every regime enters with equal "
                        "improvement HEADROOM. Both numbers are reported "
                        "whichever is chosen.")
    p.add_argument("--relative-norm-floor", type=float, default=0.05,
                   help="Floor on the per-case divisor under "
                        "--joint-aggregation default_relative. A case already "
                        "fitted well inside the LES reference's own spread has "
                        "no headroom left, and dividing by it would promote "
                        "its residual noise to the dominant gradient.")
    p.add_argument("--skip-tuning", action="store_true")
    p.add_argument("--allow-radiation-mismatch", action="store_true",
                   help="run a case whose LES radiation the SCM cannot match; "
                        "the result is a confound and is labelled as one")
    return p.parse_args(argv)


def _build_arms(args, case_names: list[str], les_dirs: dict[str, Path]):
    """Resolve every case into a CaseArm, with its own window and surface.

    Per-case, because the regimes differ: each case has its own LES record
    length, its own analysis window, its own scored variables and its own
    roughness. Only the SCHEME is held constant across arms.
    """
    arms = []
    for name in case_names:
        case = load_case(name, nlev=args.nlev, dt=args.dt)
        dt = float(args.dt) if args.dt is not None else float(case.dt)
        scored = case_scored(name, args.scored_override)
        ref = load_les_reference(
            les_dirs[name], case=name, z_scm=case.z_full,
            p_half=_half_pressures(case),
            domain_top_m=case.les_domain_top_m,
            analysis_hours=args.analysis_hours, scored=scored,
        )
        # The SCM must land on the LES endpoint to within its OWN time
        # resolution. Demanding bit-exactness is wrong: a real LES ends at
        # whatever `while t < T` overshoots to (GABLS1's record is 9.0000278 h,
        # 0.1 s past 9 h, because its dt is 0.1 s), and no dt divides that.
        # Half a step is the finest the SCM can resolve, so a residual below
        # it is not a window mismatch -- it is rounding, and it is reported.
        les_end = float(ref.window_hours[1])
        if args.hours is not None:
            # Honour it, but only where it still lands on the reference: the
            # whole point of the guard below is that both sides average the
            # same window. Silently ignoring the flag was worse than either
            # obeying or refusing it.
            if abs(float(args.hours) - les_end) > 0.5 * dt / 3600.0:
                raise SystemExit(
                    f"{name}: --hours {args.hours} does not match the LES "
                    f"reference end {les_end:.6f} h, so the two sides would "
                    "average different windows. Omit --hours to follow the "
                    "reference.")
            les_end = float(args.hours)
        nsteps = max(1, int(round(les_end * 3600.0 / dt)))
        # Tolerance is a fraction of the WINDOW, not of the step. n =
        # round(T/dt) makes the residual <= dt/2 BY CONSTRUCTION, so a
        # "half a step" test can never fire -- it was vacuous. What matters is
        # whether the two sides average materially different intervals, which
        # is a fraction of the window.
        end_residual_s = abs(nsteps * dt - les_end * 3600.0)
        if end_residual_s > _WINDOW_TOL_FRAC * les_end * 3600.0:
            raise SystemExit(
                f"{name}: --dt {dt} s cannot land on the LES record end "
                f"{les_end:.6f} h: {nsteps} steps miss it by "
                f"{end_residual_s:.3f} s, over {_WINDOW_TOL_FRAC:.0%} of it, so the SCM "
                "would not end where the reference does."
            )
        span = les_end - float(ref.window_hours[0])
        n_an = max(1, int(round(span * 3600.0 / dt)))
        span_residual_s = abs(n_an * dt - span * 3600.0)
        if span_residual_s > _WINDOW_TOL_FRAC * span * 3600.0:
            raise SystemExit(
                f"{name}: --dt {dt} s cannot cover the retained analysis "
                f"window {span:.6f} h: {n_an} steps miss it by "
                f"{span_residual_s:.3f} s, over {_WINDOW_TOL_FRAC:.0%} of it, so the two "
                "sides would average different spans."
            )
        if max(end_residual_s, span_residual_s) > 1.0e-6:
            print(f"  NOTE {name}: SCM lands within "
                  f"{max(end_residual_s, span_residual_s):.3f} s of the LES "
                  f"endpoint/window (dt = {dt:g} s); the residual is "
                  "below one SCM step.")
        # Round the window START, not the span, so the endpoint and the start
        # are snapped on the SAME grid. Rounding both endpoint and span
        # independently lets each sit within half a step while their DIFFERENCE
        # moves the window start by nearly a full step.
        n_start = nsteps - n_an
        start_residual_s = abs(
            n_start * dt - float(ref.window_hours[0]) * 3600.0)
        if start_residual_s > _WINDOW_TOL_FRAC * span * 3600.0:
            raise SystemExit(
                f"{name}: with --dt {dt} s the analysis window would "
                f"start {start_residual_s:.3f} s from the LES window start, "
                "more than half a step.")
        les_end = nsteps * dt / 3600.0
        span = (nsteps - n_start) * dt / 3600.0
        surface = build_surface_config(
            case, bulk_scheme=args.surface_bulk_scheme,
            flux_to_closure=args.surface_flux_to_closure)
        prescribed = case.forcing.prescribe == "fluxes"
        # Two routes to the SAME destination -- the closure's lower boundary
        # condition -- chosen by whether the flux is constant over the run.
        #   STEADY: the value goes into SurfaceLayerConfig and the SCMForcing
        #     surface channel is switched OFF.
        #   TIME-VARYING: the channel STAYS ON but is redirected, per step,
        #     into PhysicsState instead of into a column tendency.
        # Both apply the flux exactly once. Everything else about the arm is
        # identical, so a case does not change category by being tuned.
        steady_handover = (args.surface_flux_to_closure and prescribed
                           and surface.prescribed_shflx_w_m2 is not None)
        varying_handover = (args.surface_flux_to_closure
                            and surface_flux_varies_in_time(case))
        if steady_handover:
            # The closure now applies the deck flux as its lower boundary
            # condition, so the forcing channel MUST be switched off: leaving
            # both on would add the same flux to the column twice.
            # SAMSCMCase / AnalyticSCMCase are frozen DATACLASSES, so they
            # have no _replace; SCMForcing is a NamedTuple and does.
            case = dataclasses.replace(case, forcing=case.forcing._replace(
                prescribe="none", w_th_s=None, w_qv_s=None))
            print(f"  {name}: surface flux -> closure "
                  f"(SHF={surface.prescribed_shflx_w_m2:.4g} "
                  f"LHF={surface.prescribed_lhflx_w_m2:.4g} W/m^2); "
                  "the SCMForcing surface channel is OFF so it is not "
                  "counted twice.")
        elif varying_handover:
            # prescribe STAYS "fluxes" and w_th_s stays live: the flag only
            # moves WHERE the flux is applied. compute_forcing_tendencies
            # skips its column injection under the same flag, so it is still
            # applied exactly once -- now as the closure's boundary condition,
            # which is the input every flux-driven nonlocal scheme is built on.
            case = dataclasses.replace(
                case, forcing=case.forcing._replace(flux_to_closure=True))
            w0 = float(case.forcing.w_th_s(0.0))
            print(f"  {name}: TIME-VARYING surface flux -> closure per step "
                  f"(w'T' = {w0:.4g} K m/s at t=0, ~"
                  f"{w0 * float(case.rho_sfc) * constants.c_pd:.4g} W/m^2); "
                  "the SCMForcing column injection is OFF so it is not "
                  "counted twice.")
        elif args.surface_flux_to_closure and prescribed:
            raise SystemExit(
                f"{name}: prescribes a surface flux but took neither handover "
                "route. A steady flux goes through SurfaceLayerConfig and a "
                "time-varying one through PhysicsState; falling through means "
                "the closure would silently see a surface heat flux of zero.")
        arms.append(CaseArm(
            name=name, case=case, reference=ref, scored=scored,
            hours=les_end, analysis_hours=span, dt=dt,
            chunk_steps=args.chunk_steps, surface=surface,
            prescribed_fluxes=prescribed,
            les_dir=str(les_dirs[name]),
        ))
    return arms


def main(argv=None) -> int:
    args = parse_args(argv)
    if not jax.config.read("jax_enable_x64"):
        raise RuntimeError("JAX_ENABLE_X64=1 is required for this driver.")

    if bool(args.cases) == bool(args.case):
        raise SystemExit("give exactly one of --case/--les-dir or --cases")
    if args.cases:
        case_names, les_dirs = [], {}
        for tok in args.cases.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if ":" not in tok:
                raise SystemExit(f"--cases entry {tok!r} is not NAME:LES_DIR")
            n, d = tok.split(":", 1)
            n = n.strip()
            if n not in ALL_CASES:
                raise SystemExit(
                    f"unknown case {n!r}; choose from {list(ALL_CASES)}")
            if n in les_dirs:
                raise SystemExit(
                    f"--cases lists {n!r} more than once. Duplicates would "
                    "double-weight that case in the joint loss and overwrite "
                    "its per-case entry in the report, so only one directory "
                    "would actually be read.")
            case_names.append(n)
            les_dirs[n] = Path(d.strip())
    else:
        if args.les_dir is None:
            raise SystemExit("--case requires --les-dir")
        case_names, les_dirs = [args.case], {args.case: args.les_dir}
    for n in case_names:
        if n in _RADIATION_MISMATCH and not args.allow_radiation_mismatch:
            raise SystemExit(
                f"refusing to tune {n!r}: {_RADIATION_MISMATCH[n]}\n"
                "Pass --allow-radiation-mismatch to override; the output will "
                "be labelled a confound.")

    if args.score_variables:
        args.scored_override = tuple(
            v.strip() for v in args.score_variables.split(",") if v.strip())
        if not args.scored_override:
            raise SystemExit("--score-variables selected nothing")
    else:
        args.scored_override = None      # "" => per-case defaults
    args.scored = args.scored_override or ("theta", "qv")
    bad_scored = [v for v in args.scored if v not in SCORED_VARIABLES]
    if bad_scored:
        raise SystemExit(
            f"unknown scored variable(s) {bad_scored}; choose from "
            f"{list(SCORED_VARIABLES)}"
        )
    if not args.scored:
        raise SystemExit("--score-variables selected nothing")

    args.radiation_confound = {
        n: _RADIATION_MISMATCH[n] for n in case_names
        if n in _RADIATION_MISMATCH
    } or None

    schemes = (list(TURBULENCE_SCHEMES) if args.schemes == "all"
               else [s.strip() for s in args.schemes.split(",") if s.strip()])
    unknown = [s for s in schemes if s not in TURBULENCE_SCHEMES]
    if unknown:
        raise SystemExit(
            f"unknown scheme(s) {unknown}; choose from {list(TURBULENCE_SCHEMES)}"
        )

    # Recorded so the report can say how much of the campaign it holds; the
    # per-scheme flush means a killed run still writes a full-looking one.
    args.resolved_schemes = list(schemes)
    args.run_complete = False

    outdir = args.outdir or (DEFAULT_OUTDIR / ("+".join(case_names)
                                                if len(case_names) > 1
                                                else case_names[0]))
    outdir.mkdir(parents=True, exist_ok=True)

    arms = _build_arms(args, case_names, les_dirs)
    print(f"cases: {', '.join(a.name for a in arms)}   "
          f"(one parameter set per scheme, fitted to ALL of them)")
    for a in arms:
        sc = a.surface
        print(f"  {a.name:8s} nlev={a.case.nlev} dt={a.dt:g}s hours={a.hours:g} "
              f"window={a.reference.window_label} "
              f"levels={int(a.reference.mask.sum())}/{a.case.nlev} "
              f"scored={list(a.scored)} prescribe={a.case.forcing.prescribe}")
        print(f"           z0={sc.z0:.2e} z_ref={sc.z_ref:.1f} m "
              f"Cd={sc.Cd_neutral:.4e} Ch={sc.Ch_neutral:.4e}")

    configs: dict[str, list] = {}
    profiles: dict[str, list] = {}
    results: list[SchemeResult] = []
    for scheme in schemes:
        print(f"\n[eval] {scheme}", flush=True)
        res = SchemeResult(scheme=scheme, status="ok")
        t0 = time.time()
        try:
            cfgs = [_arm_config(scheme, a, args) for a in arms]
            joint, per_case, per_comp = joint_score(
                scheme, arms, args, params=None, cfgs=cfgs)
            configs[scheme] = cfgs
            profiles[scheme] = [
                {"theta": np.asarray(_theta_from_T(mm["T"], a.case.p_full)),
                 "qv": np.asarray(mm["qv"]), "u": np.asarray(mm["u"]),
                 "v": np.asarray(mm["v"])}
                for a, mm in zip(arms, joint_score.last_means)
            ]
            res.score_default = float(joint)
            res.per_case_default = {k: float(v) for k, v in per_case.items()}
            res.ps_drift_pa = max(
                getattr(joint_score, "last_ps_drift_pa", {}).values(),
                default=None)
            res.nonfinite_cases = sorted(
                getattr(joint_score, "last_nonfinite", set()))
            res.components_default = {
                k: {kk: float(vv) for kk, vv in c.items()}
                for k, c in per_comp.items()}
            print(f"    joint={res.score_default:.6g}   " + "  ".join(
                f"{k}={v:.4g}" for k, v in res.per_case_default.items()))
        except Exception as exc:                      # noqa: BLE001
            res.status = "failed"
            res.error = f"{type(exc).__name__}: {exc}"
            print(f"    FAILED {res.error}", flush=True)
        res.wall_s = time.time() - t0
        results.append(res)
        _flush_outputs(outdir, args, arms, results, profiles)
        jax.clear_caches()

    if configs:
        # The control is per CASE: within a case every scheme must differ only
        # in PhysicsConfig.turbulence.
        for i, a in enumerate(arms):
            _assert_arms_differ_only_in_turbulence(
                {s: c[i] for s, c in configs.items()})
        print("\n[control] within every case, arms verified identical "
              "outside PhysicsConfig.turbulence")

    if not args.skip_tuning:
        for res in results:
            if res.status != "ok":
                continue
            print(f"\n[tune] {res.scheme}", flush=True)
            try:
                # The normalizers are this scheme's own per-case scores
                # at DEFAULT parameters, captured before any step is
                # taken. Recomputing them from traced parameters would
                # make the loss scale-invariant.
                case_norm = (dict(res.per_case_default or {})
                             if args.joint_aggregation == "default_relative"
                             else None)
                tuned = tune_scheme_multicase(
                    res.scheme, arms=arms, args=args,
                    cfgs=configs[res.scheme], case_norm=case_norm,
                    default_per_case=dict(res.per_case_default or {}))
            except Exception as exc:                  # noqa: BLE001
                res.status = "tune_failed"
                res.error = f"{type(exc).__name__}: {exc}"
                print(f"    FAILED {res.error}", flush=True)
                # Flush before the continue: this branch CHANGES the report
                # (status + error), and a job killed after it would otherwise
                # leave a stale "ok" on disk for an arm that died.
                _flush_outputs(outdir, args, arms, results, profiles)
                continue
            for f in ("status", "score_tuned", "components_tuned", "n_trained",
                      "frozen", "parameters", "loss_history",
                      "per_case_tuned", "score_relative_tuned",
                      "profiles_tuned"):
                setattr(res, f, getattr(tuned, f))
            # UNION, and NOT part of the loop above. `tune_scheme_multicase`
            # computes the TUNED evaluation's non-finite flag on its own fresh
            # SchemeResult, so a plain copy would overwrite the DEFAULT flag
            # this arm already carries, and omitting it entirely -- which is
            # what happened -- threw the tuned flag away and let an arm whose
            # tuned parameters blow up stay rankable, possibly first. An arm is
            # penalised if EITHER evaluation went non-finite. (codex)
            res.nonfinite_cases = sorted(
                set(res.nonfinite_cases or []) | set(tuned.nonfinite_cases or []))
            if tuned.error:
                res.error = tuned.error
            if res.score_tuned is not None:
                rel = ("" if res.score_relative_tuned is None else
                       f"  rel={res.score_relative_tuned:.4f}")
                print(f"    joint {res.score_default:.6g} -> "
                      f"{res.score_tuned:.6g} ({res.n_trained} trained)"
                      f"{rel}   "
                      + "  ".join(f"{k}={v:.4g}"
                                  for k, v in (res.per_case_tuned or {}).items()))
            _flush_outputs(outdir, args, arms, results, profiles)
            jax.clear_caches()

    _flush_outputs(outdir, args, arms, results, profiles, complete=True)
    print(f"\nwrote {outdir}")

    # Per-arm exceptions are caught so one bad scheme cannot destroy the whole
    # campaign, but the EXIT CODE must still report them: a run where every arm
    # failed was previously indistinguishable from a clean sweep, and a wrapper
    # script checking $? would have called it success.
    failed = [r for r in results if r.status in ("failed", "tune_failed")]
    if failed:
        print(f"\n{len(failed)} of {len(results)} arm(s) FAILED: "
              + ", ".join(f"{r.scheme} ({r.status})" for r in failed))
        return 1
    return 0


def _half_pressures(case) -> np.ndarray:
    """SCM half-level pressures [Pa] from the case's sigma column."""
    from legoesm.grids.vertical import create_sigma_coordinate
    sigma = create_sigma_coordinate(
        case.nlev, sigma_top=case.sigma_top, dtype=jnp.float64,
    )
    return np.asarray(sigma.sigma_half, dtype=np.float64) * case.p_s


def _write_case_profiles(outdir: Path, arm, per_scheme: dict,
                         per_scheme_tuned: dict | None = None) -> None:
    """One profiles npz PER CASE, so the plot keeps working and a successful
    run does not silently lose its profile-level audit trail.

    Two families of SCM keys are written per scheme: ``scm_<scheme>_<var>`` at
    the DEFAULT parameters and ``scm_<scheme>_tuned_<var>`` at the fitted ones.
    A scheme that was never tuned (excluded, failed, nothing spec'd) contributes
    only the first family, so the plotter must treat the tuned key as optional
    rather than assume the pair exists.
    """
    payload = {
        "z_scm": np.asarray(arm.case.z_full),
        "p_full": np.asarray(arm.case.p_full),
        "mask": np.asarray(arm.reference.mask),
        "weights": np.asarray(arm.reference.weights),
        "z_les": np.asarray(arm.reference.z_les),
        "window_hours": np.asarray(arm.reference.window_hours),
        "scored": np.asarray(list(arm.scored)),
    }
    for name, prof in arm.reference.profiles.items():
        payload[f"les_scmlev_{name}"] = np.asarray(prof)
    for name, prof in arm.reference.profiles_les.items():
        payload[f"les_native_{name}"] = np.asarray(prof)
    for scheme, prof in per_scheme.items():
        for name, values in prof.items():
            payload[f"scm_{scheme}_{name}"] = np.asarray(values)
    for scheme, prof in (per_scheme_tuned or {}).items():
        for name, values in prof.items():
            payload[f"scm_{scheme}_tuned_{name}"] = np.asarray(values)
    out = outdir / (f"profiles_{arm.name}.npz" if outdir.name != arm.name
                    else "profiles.npz")
    np.savez(out, **payload)


def _flush_outputs(outdir: Path, args, arms, results, profiles,
                   complete: bool = False) -> None:
    """Write every artifact from whatever is finished so far.

    Called after EACH scheme, not once at the end. The eight-case campaign is
    tens of hours of XLA compilation and `_write_outputs` used to run a single
    time after the last arm, so a walltime kill, an OOM or one fatal arm threw
    away every completed scheme with it. Each writer is a full rewrite of its
    own file from `results`, so a partial call is a partial report rather than
    a corrupt one, and the penalty relabelling inside `_write_outputs` is
    idempotent (an arm it demotes leaves `_RANKABLE`, so a later call skips it).

    ``complete`` is False for every intermediate call and True only for the one
    after the last scheme. Without it a campaign killed after scheme one left a
    normal-looking rank-1 report whose own prose described a finished
    comparison; now the report says how many of the requested schemes it
    actually holds. (codex)
    """
    args.run_complete = bool(complete)
    _write_outputs(outdir, args, arms, results)
    for i, a in enumerate(arms):
        _write_case_profiles(
            outdir, a,
            {s_: p_[i] for s_, p_ in profiles.items() if p_[i] is not None},
            {r.scheme: r.profiles_tuned[i] for r in results
             if r.profiles_tuned is not None},
        )


def _write_outputs(outdir: Path, args, arms, results) -> None:
    # A failed or gradient-dead arm must NOT be ranked: one that fails after a
    # single favourable update would otherwise be reported as the winner.
    # An arm is RANKED only if its score reflects a genuine optimisation.
    # "no_active_gradient" was previously included, which let a closure whose
    # parameters are disconnected from the loss be ranked -- possibly FIRST --
    # on its untouched default score against genuinely tuned arms.

    def _score_of(r):
        if r.score_tuned is not None:
            return r.score_tuned
        if r.score_default is not None:
            return r.score_default
        return float("inf")

    def _penalised(r) -> bool:
        # Uses the flag recorded during evaluation, not the score magnitude.
        return bool(getattr(r, "nonfinite_cases", None))

    for r in results:
        if r.status in _RANKABLE and _penalised(r):
            r.status = "nonfinite_rollout"
            r.error = (r.error or "") + (
                " non-finite rollout on "
                f"{', '.join(r.nonfinite_cases or ['?'])}; excluded from the "
                "ranking")
    rankable = [r for r in results
                if r.status in _RANKABLE and r.score_default is not None]
    excluded = [r for r in results if r not in rankable]
    ranked = sorted(rankable, key=_score_of) + sorted(
        excluded, key=lambda r: r.scheme)
    with (outdir / "ranking.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        # n_accepted_steps, not just n_trained: a scheme whose FIRST line
        # search found no reducing step is still reported as "tuned" with a
        # non-zero n_trained and a score_tuned equal to its default, which
        # reads as a successful fit. The count of accepted updates is the
        # number that says how much optimisation actually happened.
        w.writerow(["rank", "scheme", "status", "score_default",
                    "score_tuned", "score_relative_tuned", "n_trained",
                    "n_accepted_steps", "n_momentum_restarts", "n_frozen",
                    "wall_s", "error"])
        for i, r in enumerate(ranked):
            rankable = r.status in _RANKABLE and r.score_default is not None
            n_acc = max(0, len(r.loss_history or []) - 1)
            w.writerow([(i + 1) if rankable else "EXCLUDED",
                        r.scheme, r.status, r.score_default, r.score_tuned,
                        r.score_relative_tuned,
                        r.n_trained, n_acc, r.n_momentum_restarts,
                        len(r.frozen or {}),
                        f"{r.wall_s:.1f}", r.error or ""])

    # COMPLETENESS, recorded rather than implied. The report is rewritten after
    # every scheme so a killed campaign still yields what finished; without
    # these fields that partial report is indistinguishable from a full one.
    requested = list(getattr(args, "resolved_schemes", None)
                     or [r.scheme for r in results])
    complete = bool(getattr(args, "run_complete", False))
    missing = [s for s in requested if s not in {r.scheme for r in results}]

    payload = {
        "case": args.case,
        "run_complete": complete,
        "schemes_requested": requested,
        "schemes_present": [r.scheme for r in ranked],
        "schemes_missing": missing,
        # Present and non-null ONLY when --allow-radiation-mismatch was used.
        # Without this the JSON claimed a controlled comparison while ranking a
        # case whose LES radiation the SCM cannot reproduce.
        "RADIATION_CONFOUND": args.radiation_confound,
        "protocol": {
            "nlev": args.nlev,
            "dt_s": {a.name: a.dt for a in arms},
            "cases": [a.name for a in arms],
            "tier": args.tier, "optimizer": args.optimizer, "lr": args.lr,
            "seed": args.seed, "init_jitter": args.init_jitter,
            "smag_stability_form": args.smag_stability_form,
            "steps": args.steps,
            # WHICH number the optimizer minimized. 'mean' weights every
            # regime's absolute normalized error equally and is therefore
            # dominated by whichever regime every scheme fits worst;
            # 'default_relative' gives every regime equal improvement headroom.
            "joint_aggregation": args.joint_aggregation,
            "relative_norm_floor": args.relative_norm_floor,
                        "radiation": "none", "convection": "none",
            "microphysics": args.microphysics,
            **({"kessler_variant": args.kessler_variant}
               if getattr(args, "kessler_variant", "escomp") != "escomp" else {}),
            "scored_variables_per_case": {a.name: list(a.scored) for a in arms},
            "note": (
                "All arms share one column and forcing built from the same "
                "gSAM deck as the LES; only PhysicsConfig.turbulence differs, "
                "verified mechanically. This makes the ACROSS-SCHEME "
                "comparison controlled. It does NOT make the SCM a replica of "
                "the LES: see known_scm_les_differences."
            ),
            # Stated, not buried. Each of these is identical across arms, so
            # the ranking stays controlled, but each degrades the absolute
            # LES-match and could be absorbed into a tuned parameter.
            "single_surface_exchange_coefficient": {
                a.name: {
                    "les_C_H": a.case.spec.bulk_ch,
                    "les_C_Q": a.case.spec.bulk_ce,
                    "scm_Ch_neutral_applied_to_both": a.case.spec.bulk_ch,
                    "latent_flux_error_pct": 100.0
                    * (a.case.spec.bulk_ce - a.case.spec.bulk_ch)
                    / a.case.spec.bulk_ch,
                }
                for a in arms
                if a.case.spec.bulk_ce is not None
                and a.case.spec.bulk_ch is not None
                and not a.prescribed_fluxes
            } or None,
            "known_scm_les_differences": [
                "Surface momentum: the SCM uses a constant-Cd bulk drag while "
                "the LES uses a z0 log-law wall model. This is why u and v are "
                "not scored by default.",
                "Microphysics: the LES runs Morrison; the SCM runs "
                f"{args.microphysics!r}. With 'none' the SCM cannot condense, "
                "so its cloud layer holds supersaturated vapour where the LES "
                "forms liquid, and for RICO the LES precipitates.",
                "Resolved vs parameterized: the LES resolves the large eddies "
                "the SCM closure must represent — that difference IS the "
                "quantity being tuned, not an error.",
                "Fixed comparison heights: the LES target is interpolated ONCE "
                "onto the initial hydrostatic heights, while the SCM's own "
                "level heights drift with temperature (a 5 K warming moves a "
                "mid-column level ~18 m). The reported error therefore mixes "
                "thermal expansion with turbulence error. Re-interpolating the "
                "target each step would make the reference a function of the "
                "scheme being scored, which is worse; the effect is identical "
                "across arms, so the RANKING is unaffected.",
            ],
        },
        "cases": [
            {
                "case": a.name,
                "les_dir": a.les_dir,
                "window_hours": list(a.reference.window_hours),
                "n_frames": a.reference.n_frames,
                "levels_in_domain": int(a.reference.mask.sum()),
                "nlev": a.case.nlev,
                "scored": list(a.scored),
                "surface_prescribe": a.case.forcing.prescribe,
                "Cd_neutral": float(a.surface.Cd_neutral),
                "Ch_neutral": float(a.surface.Ch_neutral),
                "z0_m": float(a.surface.z0),
                "z_ref_m": float(a.surface.z_ref),
            }
            for a in arms
        ],
        "schemes": [
            {
                "scheme": r.scheme, "status": r.status,
                "score_default": r.score_default, "score_tuned": r.score_tuned,
                "components_default": r.components_default,
                "components_tuned": r.components_tuned,
                "per_case_default": r.per_case_default,
                "per_case_tuned": r.per_case_tuned,
                "score_relative_tuned": r.score_relative_tuned,
                "n_trained": r.n_trained, "frozen": r.frozen,
                "n_momentum_restarts": r.n_momentum_restarts,
                "parameters": r.parameters, "loss_history": r.loss_history,
                "surface_pressure_drift_pa": r.ps_drift_pa,
                "error": r.error, "wall_s": r.wall_s,
            }
            for r in ranked
        ],
    }
    (outdir / "tuned_parameters.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )

    # args.case is None whenever --cases drove the run, which titled every
    # multi-case report "vs LES — None". Name the regimes that were actually
    # fitted instead.
    lines = [
        f"# SCM turbulence closures vs LES — "
        f"{args.case or ' + '.join(a.name for a in arms)}", "",
    ]
    if not complete:
        lines += [
            "> **PARTIAL — THIS CAMPAIGN DID NOT FINISH.** The report is "
            f"rewritten after every scheme, and it currently holds "
            f"{len(results)} of {len(requested)} requested "
            f"({', '.join(missing)} still to run). The ranking below is a "
            "ranking of what completed, not of every closure.", ""]
    if args.radiation_confound:
        lines += ["> **THIS IS NOT A TURBULENCE RANKING.** "
                  "`--allow-radiation-mismatch` was used:", ""]
        lines += [f"> - **{k}**: {v}" for k, v in
                  args.radiation_confound.items()] + [""]
    lines += [
        "\n".join(
            f"- **{a.name}**: `{a.les_dir}`, window {a.reference.window_label}, "
            f"{int(a.reference.mask.sum())} of {a.case.nlev} SCM levels inside "
            f"the LES domain, scored on {', '.join(a.scored)}"
            for a in arms),
        "",
        f"SCM: per-case dt, one parameter set per scheme fitted to ALL "
        f"{len(arms)} case(s) jointly; the joint score is the mean of the "
        "per-case normalized scores.", "",
        "Within every case, all arms share one initial column, one forcing and "
        "one surface boundary condition; only `PhysicsConfig.turbulence` "
        "differs, checked mechanically. Lower is better.", "",
        "| rank | scheme | status | joint (default) | joint (tuned) | "
        "trained | frozen |",
        "|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(ranked):
        d = "—" if r.score_default is None else f"{r.score_default:.4f}"
        t = "—" if r.score_tuned is None else f"{r.score_tuned:.4f}"
        rankable = r.status in _RANKABLE and r.score_default is not None
        pos = str(i + 1) if rankable else "excl."
        lines.append(f"| {pos} | {r.scheme} | {r.status} | {d} | {t} | "
                     f"{r.n_trained} | {len(r.frozen or {})} |")
    # The scores say a fit helped; only the parameter values say WHAT it did,
    # and they were reachable solely by reading tuned_parameters.json. Trained
    # parameters only: a scheme like full CLUBB carries 48 spec'd leaves of
    # which 15 have no gradient, and listing all of them buries the ones that
    # moved. The frozen ones are counted, and named with their reason in the
    # JSON.
    lines += ["", "## Parameters, prior and tuned", ""]
    for r in ranked:
        moved = [p for p in (r.parameters or []) if p.get("trained")]
        n_frozen = len(r.frozen or {})
        if not moved:
            lines += [f"### {r.scheme}", "",
                      f"no trained parameters ({r.status}; {n_frozen} frozen)",
                      ""]
            continue
        lines += [
            f"### {r.scheme}", "",
            f"{len(moved)} trained, {n_frozen} frozen (zero preflight "
            "gradient or unimplemented; see `tuned_parameters.json`)", "",
            "| parameter | units | prior | tuned | change | bounds |",
            "|---|---|---|---|---|---|",
        ]
        for p in sorted(moved, key=lambda q: q["name"]):
            prior, tuned = p.get("default"), p.get("tuned")
            if prior is None or tuned is None:
                change = "—"
            elif abs(prior) > 0.0:
                change = f"{100.0 * (tuned - prior) / abs(prior):+.1f}%"
            else:
                # A prior of exactly zero has no percentage; say the absolute
                # move rather than printing a division by zero as "inf%".
                change = f"{tuned - prior:+.4g} (prior 0)"
            lines.append(
                f"| `{p['name'].rsplit('.', 1)[-1]}` | {p.get('units') or '—'} "
                f"| {prior:.6g} | {tuned:.6g} | {change} "
                f"| [{p['lower']:.4g}, {p['upper']:.4g}] |")
        lines.append("")

    failures = [r for r in ranked if r.error]
    if failures:
        lines += ["", "## Failures", ""]
        lines += [f"- **{r.scheme}** ({r.status}): {r.error}" for r in failures]
    lines += [
        "", "## Caveats", "",
        "- Turbulent fluxes are NOT scored. The SCM's hydrostatic turbulence "
        "driver drops `Km`/`Kh`/`shflx`/`lhflx` from `TurbulenceOutput`, and "
        "only prognostic CLUBB carries a per-level `w'theta_l'`, so a flux "
        "score would exist for 1 of 9 schemes.",
        "- RADIATION matches the LES for BOMEX/RICO: the deck's `lsf` "
        "temperature tendency IS the case's radiative cooling (-2.0 K/day "
        "below 1500 m, tapering to 0 by 2500 m for BOMEX) and both models read "
        "it from the same file. That is why DYCOMS, whose LES adds a Stevens "
        "longwave parameterization, is refused.",
        "- The SCM is NOT otherwise a replica of the LES. It uses a "
        "constant-Cd surface drag against the LES's z0 log-law wall model "
        "(which is why u and v are excluded from the score by default), and "
        "the LES runs Morrison microphysics while the SCM's is set by "
        "`--microphysics`. Each difference is identical across arms, so the "
        "RANKING is controlled, but each also degrades the absolute LES-match "
        "and can be absorbed into a tuned parameter. See "
        "`known_scm_les_differences` in tuned_parameters.json.",
        "- The averaging WINDOW is identical on both sides, but the sampling "
        "inside it is not: the LES mean is over its saved frames (10-minute "
        "cadence), the SCM mean is over every timestep. Same interval, "
        "different estimator variance — not a window confound, but do not "
        "quote a difference smaller than the LES frame-to-frame scatter.",
        "",
    ]
    (outdir / "summary.md").write_text("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
