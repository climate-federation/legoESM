"""Moist-buoyancy probes (importable; the dycore acceptance gate's tier 1).

STRICT rule (user, 2026-12-01): "We should have virtual temperature or water
in buoyancy as strict rules."  Every gated atmosphere dycore with
thermodynamics must let moisture enter the dynamics -- virtual / density
temperature (or moist theta_m / a moist EOS) in the pressure gradient,
buoyancy, geopotential or EOS, plus condensate loading where the core
carries condensate.  A dynamics path on which moisture is PASSIVE fails.

Each probe is BEHAVIOURAL (no source grep).  On one small deck of the core:

1. ``base``: a resting / balanced dry state that already carries the core's
   moisture slots, all ZERO;
2. per LEG (:func:`legs_for`: ``vapour``; one ``condensate:<species>`` leg
   per production condensate species; ``mixed``) a localized,
   non-negative anomaly of amplitude :data:`Q_AMP` is put into the moisture
   slots with every dry prognostic (T / theta, p_s / rho, winds) UNCHANGED
   (checked bit for bit), and ONE step of the core is taken;
3. the same core takes one step from the DRY-EQUIVALENT state: the dry
   state with the same pressure and density as the moist one, i.e. the
   temperature-like prognostic raised by the density-temperature increment
   ``dT/T = (1/eps - 1) q_v - q_c`` (and, for a core whose prognostic
   density is DRY air, the moist mass added to it: see ``CONVENTIONS``);
4. per gated response field (winds / w), the moist response
   ``R_m = F(moist) - F(base)`` is projected on the dry-equivalent response
   ``R_d = F(dry_eq) - F(base)``: ``ratio = <R_m, R_d> / <R_d, R_d>`` and
   ``cos = <R_m, R_d> / (|R_m| |R_d|)``.  A passive core has ``R_m = 0``
   (ratio 0), a wrong sign ratio -1, ``R_v/R_d`` instead of ``1/eps - 1``
   ratio 2.6; the gate (``tests/dycore_gate/checks.py``) demands
   ``MOIST_RATIO_LO <= ratio <= MOIST_RATIO_HI`` and ``cos >=
   MOIST_COS_MIN``.  The dry-equivalent response must be resolvable: above
   round-off and linear (half the anomaly, half the response);
5. ``dry_bitwise``: the moist-capable step with all moisture ZERO equals,
   byte for byte on every dry prognostic (and finite), the core's DRY configuration
   (no moisture slots, moisture switch off where the core has one).

``solver`` is read off the stepped object (``solver_id``), as for the
conservation probes, so the gate can check a probe still steps the core
the registry says it covers.
"""
from __future__ import annotations

import math
import time
import traceback
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants
from scripts.matrix.conservation_probes import (
    assert_run_precision,
    config_digest,
    to_run_precision,
    require_x64,
    solver_id,
)

#: anomaly amplitude [kg/kg] (2 g/kg vapour -> ~0.36 K of virtual warming)
Q_AMP = 2.0e-3
#: (1/eps - 1) = R_v/R_d - 1 ~= 0.608
EPS_V = 1.0 / constants.epsilon - 1.0

#: how a core's prognostics read when moisture is ADDED with them fixed,
#: hence which dry state is its dry equivalent (same p, same total rho):
#: * ``hydrostatic``: T and the TOTAL surface pressure fixed; dry eq.
#:   T -> T (1 + EPS_V q_v - q_c) (virtual T in the geopotential / PGF);
#: * ``total_density``: theta and the TOTAL density fixed (moist EOS
#:   p = rho R_d T_rho); dry eq. theta -> theta (1 + EPS_V q_v - q_c), rho
#:   fixed;
#: * ``dry_density``: theta and the DRY density fixed (MPAS-A theta_m form:
#:   p from rho_d theta (1 + q_v/eps), gravity on rho_d (1 + q_t)); dry eq.
#:   rho -> rho_d (1 + q_t), theta -> theta (1 + q_v/eps) / (1 + q_t);
#: * ``anelastic_buoyancy``: moisture enters as a buoyancy only (SAM
#:   buoyancy.f90 form: no moist pressure); dry eq. the same buoyancy at
#:   fixed pressure: theta' += theta (EPS_V q_v - q_c), rho' -= rho * that.
CONVENTIONS = ("hydrostatic", "total_density", "dry_density",
               "anelastic_buoyancy")

#: leg KINDS: ``vapour`` (q_v alone); ``condensate`` -- one leg PER
#: production condensate species, ``condensate:<name>`` (a core that skips
#: or mis-indexes a species fails that leg); ``mixed`` -- q_v plus every
#: species at DISTINCT weights 1:2:...:n summing to the amplitude (a branch
#: that drops loading when vapour is present, or reads one slot twice,
#: fails)
LEG_KINDS = ("vapour", "condensate", "mixed")


def legs_for(condensate: tuple) -> tuple:
    """The legs of a core carrying the ``condensate`` species."""
    if not condensate:
        raise ValueError("no condensate species")
    return (("vapour",) + tuple(f"condensate:{c}" for c in condensate)
            + ("mixed",))


def leg_kind(leg: str) -> str:
    return leg.split(":", 1)[0]


@dataclass(frozen=True)
class MoistProbeResult:
    name: str
    solver: str
    variant: str
    convention: str = ""
    #: leg -> field -> {"ratio", "cos", "moist_rms", "dry_rms"}
    #: (legs: :func:`legs_for` of the core's condensate species)
    legs: dict = field(default_factory=dict)
    #: the zero-moisture step equals the dry configuration bit for bit
    dry_bitwise: bool = False
    dry_mismatch: tuple = ()
    #: field -> [max, rms] of |moist-capable(q=0) - dry| (inf: missing,
    #: reshaped, retyped or non-finite)
    dry_maxdiff: dict = field(default_factory=dict)
    #: the dry-equivalent response of every gated field is resolvable
    #: (non-degenerate probe)
    resolvable: bool = False
    #: leg -> step ("1", "2") -> slot -> [min, retention]: the returned
    #: moisture of the leg's two consecutive steps (see
    #: :func:`_moisture_checked`)
    moisture: dict = field(default_factory=dict)
    #: leg -> [step-1, step-2] relative change of the global MASS-WEIGHTED
    #: total water (every slot, the core's own conserved tracer mass; see
    #: :data:`MOIST_WATER_TOL`)
    water: dict = field(default_factory=dict)
    wall: float = math.nan
    x64: bool = False
    status: str = "OK"
    notes: str = ""

    def as_dict(self):
        return asdict(self)


def _arr(x):
    x = np.asarray(getattr(x, "data", x))
    if np.iscomplexobj(x):
        x = np.stack([x.real, x.imag], axis=-1)
    return np.asarray(x, np.float64)


def _rms(x) -> float:
    return float(np.sqrt(np.mean(x * x))) if x.size else 0.0


def _mismatch(fa: dict, fb: dict) -> dict:
    """``{field: [max|diff|, rms diff]}`` of the fields of two ``dynamics``
    dicts that are not BYTE-identical (signed zeros and NaN payloads
    count); ``inf`` for a missing, reshaped, retyped or non-finite field."""
    out = {}
    for k in sorted(set(fa) | set(fb)):
        if k not in fa or k not in fb:
            out[k] = [math.inf, math.inf]
            continue
        a = np.ascontiguousarray(np.asarray(getattr(fa[k], "data", fa[k])))
        b = np.ascontiguousarray(np.asarray(getattr(fb[k], "data", fb[k])))
        if a.shape != b.shape or a.dtype != b.dtype or not (
                np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            out[k] = [math.inf, math.inf]
        elif a.tobytes() != b.tobytes():
            d = np.abs(a - b)
            out[k] = [float(np.max(d)), float(np.sqrt(np.mean(d * d)))]
    return out


_FP64 = (np.dtype(np.float64), np.dtype(np.complex128))


def _schema(fields: dict) -> dict:
    return {k: (np.shape(np.asarray(getattr(v, "data", v))),
                np.asarray(getattr(v, "data", v)).dtype)
            for k, v in fields.items()}


def _finite(name: str, what: str, fields: dict, schema=None) -> dict:
    """Every dry prognostic of a step's output finite, fp64 and (given
    ``schema``) of the reference keys/shapes/dtypes, else the probe errors
    (never a pending-able failure; no silent broadcast or precision loss
    before the response arithmetic)."""
    bad = [k for k, v in fields.items()
           if not np.all(np.isfinite(np.asarray(getattr(v, "data", v))))]
    if bad:
        raise FloatingPointError(f"{name}: non-finite {bad} after {what}")
    sch = _schema(fields)
    low = sorted(k for k, (_, dt) in sch.items() if dt not in _FP64)
    if low:
        raise TypeError(f"{name}: non-fp64 {low} after {what}")
    if schema is not None and sch != schema:
        raise ValueError(f"{name}: field keys/shapes/dtypes after {what} "
                         f"differ from the zero-moisture step")
    return fields


#: the dry-equivalent response must exceed this many ulps of the field's
#: own scale (a round-off response is no measurement)
RESOLVE_ULPS = 1.0e4
#: and it must scale with the anomaly: half the anomaly gives half the
#: response, full residual within this fraction (round-off does not scale:
#: an uncorrelated response reads ~2.2).  Measured 2026-12-01: <= 0.007 on
#: every gated field except FV3 NH w (0.27, a weak 4e-6 m/s response,
#: which gets ``LINEARITY_TOL_FV3_NH_W`` through ``linearity_tol``)
LINEARITY_TOL = 0.1
#: the ONE reviewed exception (codex + author vote, round 3): FV3 NH w
LINEARITY_TOL_FV3_NH_W = 0.5

#: the moisture a step returns: no value below the input's own minimum
#: (or 0) by more than this fraction of :data:`Q_AMP` (a sign flip or a
#: corrupted slot reads ~1), and each non-zero slot RETAINED: the RMS
#: change over a step at most a fraction of the slot's input RMS (a zeroed
#: or dropped slot reads 1, a sign flip 2).  The FIRST step from the
#: probe's grid-space anomaly may project it onto the core's resolved
#: (dealiased) band once -- measured 2026-12-02: 0.152 spectral NH, 0.094
#: spectral plane on the sharper condensate shapes, mass unchanged, then
#: <= 8.4e-5 per step -- so it gets ``MOIST_RETAIN_TOL_FIRST``; the
#: SECOND step is measured against the first one's output and gets
#: ``MOIST_RETAIN_TOL`` (measured <= 0.029, FV3 duo C12 dt 1800 s).
MOIST_NEG_TOL = 1.0e-2
MOIST_RETAIN_TOL_FIRST = 0.5
MOIST_RETAIN_TOL = 0.1
#: largest relative change of the global mass-weighted total water from
#: the leg input after the first AND after the second probe step
#: (cumulative): measured <= 4.8e-11 over every core and leg (fp64,
#: 2026-12-14; plane spectral mixed leg the largest), ~20x headroom
MOIST_WATER_TOL = 1.0e-9


def _moisture_checked(name: str, what: str, before: dict, after: dict,
                      retain_tol: float = MOIST_RETAIN_TOL) -> dict:
    """The moisture a step returned, checked against its input: the same
    slots and shapes, fp64, finite, non-negative (to :data:`MOIST_NEG_TOL`
    of the anomaly, below the input's own minimum) and not zeroed or
    dropped (``retain_tol``).  A violation raises: a core that
    loses, zeroes or corrupts its moisture is a probe error, never a
    pending-able buoyancy failure.  Returns ``{slot: [min, retention]}``."""
    b = {k: _arr(v) for k, v in before.items()}
    if not b:
        raise ValueError(f"{name}: no moisture slots before {what}")
    if after is None or sorted(after) != sorted(b):
        raise RuntimeError(f"{name}: moisture slots after {what} "
                           f"{None if after is None else sorted(after)} != "
                           f"{sorted(b)} (dropped or renamed)")
    out = {}
    for k, bv in b.items():
        raw = np.asarray(getattr(after[k], "data", after[k]))
        if raw.dtype not in _FP64:
            raise TypeError(f"{name}: moisture {k} after {what} is "
                            f"{raw.dtype}, not fp64")
        av = _arr(raw)
        if av.shape != bv.shape:
            raise ValueError(f"{name}: moisture {k} after {what} has shape "
                             f"{av.shape}, input {bv.shape}")
        if not np.all(np.isfinite(av)):
            raise FloatingPointError(f"{name}: non-finite moisture {k} after "
                                     f"{what}")
        floor = min(0.0, float(np.min(bv))) - MOIST_NEG_TOL * Q_AMP
        if float(np.min(av)) < floor:
            raise ValueError(f"{name}: moisture {k} after {what} reaches "
                             f"{float(np.min(av)):.3e} < {floor:.3e} "
                             f"(negative / corrupted)")
        rb = _rms(bv)
        if rb == 0.0:
            # an EMPTY slot stays (near) empty: the dycore has no
            # microphysics, so water appearing in it is created
            ret = float(np.max(np.abs(av))) / Q_AMP
            if not ret <= MOIST_NEG_TOL:
                raise ValueError(f"{name}: moisture {k} after {what} was "
                                 f"empty and now reaches "
                                 f"{float(np.max(np.abs(av))):.3e} "
                                 f"(> {MOIST_NEG_TOL} of the anomaly): "
                                 f"water created")
            out[k] = [float(np.min(av)), ret]
            continue
        ret = _rms(av - bv) / rb
        if not ret <= retain_tol:
            raise ValueError(f"{name}: moisture {k} after {what} changed by "
                             f"{ret:.3g} of its RMS (> {retain_tol}): "
                             f"zeroed, dropped or corrupted")
        out[k] = [float(np.min(av)), ret]
    return out


def _water_checked(name: str, what: str, w_ref: float, w_before: float,
                   w_after: float) -> float:
    """The global mass-weighted total water a step returned, relative to
    the leg's input water ``w_ref``: a transport step creates or destroys
    none (the dycore has no microphysics), so a change beyond
    :data:`MOIST_WATER_TOL` raises (a uniform few-percent gain passes the
    per-slot retention check of :func:`_moisture_checked`, not this one).
    Returns the relative change."""
    if not (math.isfinite(w_ref) and w_ref > 0.0 and math.isfinite(w_after)):
        raise FloatingPointError(f"{name}: total water {w_ref!r} -> "
                                 f"{w_after!r} over {what}")
    rel = abs(w_after - w_before) / w_ref
    if not rel <= MOIST_WATER_TOL:
        raise ValueError(f"{name}: global total water changed by {rel:.3e} "
                         f"of the input over {what} (> {MOIST_WATER_TOL}): "
                         f"water created or destroyed")
    return rel


def _ratio_cos(rm, rd):
    """Projection ratio and cosine of a moist response ``rm`` on its
    dry-equivalent prediction ``rd`` (NaN when the prediction is 0; cosine
    0 for a zero moist response)."""
    dd = float(np.sum(rd * rd))
    mm = float(np.sum(rm * rm))
    md = float(np.sum(rm * rd))
    ratio = md / dd if dd > 0.0 else math.nan
    cos = (md / math.sqrt(mm * dd)) if mm > 0.0 and dd > 0.0 \
        else (0.0 if dd > 0.0 else math.nan)
    return ratio, cos


#: ``dry_parity_eager`` probes: per probe, per field, the bound on the
#: COMPILED zero-moisture vs dry step's max|diff| relative to the dry
#: field's max|.| (a field not listed must be bitwise).  Measured (MPAS NH
#: after main #3040, fp64 CPU, standalone AND under pytest, steps 1 and 2;
#: worst of the four): w 2.7e-8 (a near-rest perturbation: its round-off
#: is large relative to it), rho' 2.6e-10, theta' 1.1e-8 (1.5e-16 K; 5.3e-13
#: while the sponge also relaxed theta', whose largest value was then 4e4 times
#: larger: the noise itself is unchanged and the bound is lower in K), u 2.2e-17
#: (u ~ 20 m/s: 4.4e-16 m/s).  Each bound is ~100x its worst (u ~450x,
#: i.e. 2e-13 m/s); a compiled-only scheme divergence is O(1) relative.
DRY_PARITY_COMPILED_REL: dict[str, dict[str, float]] = {
    "moist_nh_mpas": {"w": 3e-6, "rho_prime": 3e-8, "theta_prime": 1e-6,
                      "u": 1e-14},
    # SPEEDY since its global integrals are carried beside the state (2026-12-27):
    # the uncompiled steps are bitwise equal; compiled, all four fields differ, by at
    # most 3e-28 (T_hat), 5e-34 (div_hat), 3e-33 (lnps_hat) and 3e-32 (vor_hat: 5e-17
    # of a field that is itself round-off at rest); bounds of a few ulp
    "moist_pe_speedy": {"vor_hat": 1e-14, "div_hat": 1e-14, "T_hat": 1e-15,
                        "lnps_hat": 1e-15},
    # spectral NH since each cell closes its energy budget (2026-12-28): the
    # uncompiled steps are bitwise equal; compiled, theta' differs by at most
    # 5.3e-15 of its largest value, w 2e-16, the others less; ~100x that
    "moist_nh_spectral": {"vor_hat": 1e-15, "div_hat": 1e-15, "w_hat": 2e-14,
                          "theta_prime_hat": 5e-13, "jrho_prime_hat": 1e-15},
}


def _compiled_excess(fa: dict, fb: dict, tag: str,
                     rel: dict[str, float]) -> dict:
    """``{"<field><tag> (compiled)": [max|diff|, bound]}`` of the fields of
    ``fa`` (zero moisture) and ``fb`` (dry) whose max|diff| exceeds
    ``rel[field]`` x the dry field's max|.| (an unlisted field: any
    difference); a missing, reshaped or non-finite field always counts."""
    out = {}
    for k, (dmax, _) in _mismatch(fa, fb).items():
        ref = float(np.max(np.abs(np.asarray(
            getattr(fb[k], "data", fb[k]))))) if k in fb else 0.0
        bound = rel.get(k, 0.0) * ref
        if not (math.isfinite(dmax) and dmax <= bound):
            out[f"{k}{tag} (compiled)"] = [dmax, bound]
    return out


def measure(name: str, *, model, dry_model, base, dry_base, dt: float,
            add_moisture: Callable, dry_equivalent: Callable,
            dynamics: Callable, response_fields: dict, condensate: tuple,
            convention: str, variant: str, moisture: Callable,
            water_mass: Callable, linearity_tol: dict | None = None,
            notes: str = "", dry_parity_eager: bool = False) -> MoistProbeResult:
    """Run the protocol above.

    ``add_moisture(state, leg) -> state`` puts the leg's anomaly (amplitude
    :data:`Q_AMP`) into the moisture slots, nothing else;
    ``dry_equivalent(state, leg, amp) -> state`` builds the same-p/same-rho
    dry state of the leg's anomaly at amplitude ``amp``; ``dynamics(state)
    -> {name: array}`` reads the dry prognostics (the bitwise check covers
    all of them; every step's output must be finite in all of them).
    ``moisture(state) -> {slot: array}`` reads the moisture slots in grid
    space: every leg's moist state is stepped TWICE (the second step from
    the first's output) and each step's returned moisture must pass
    :func:`_moisture_checked` against the leg's input, its dry
    prognostics stay finite, fp64 and of the reference schema.
    ``water_mass(state) -> float`` is the core's global mass-weighted total
    water (every slot): each of the two steps must keep it
    (:func:`_water_checked`), including the zero-moisture steps, whose
    budget changes are normalized by the first leg's input water.
    ``response_fields[kind]`` names the gated, directly excited fields of
    each leg kind (:data:`LEG_KINDS`); the legs are :func:`legs_for`
    ``(condensate)``.  Both
    ``model`` (moist-capable) and ``dry_model`` (the dry configuration,
    the SAME class) are stepped through ``type(model).step``."""
    require_x64()
    if convention not in CONVENTIONS:
        raise ValueError(f"{name}: convention {convention!r}")
    if set(response_fields) != set(LEG_KINDS) or not all(
            response_fields.values()):
        raise ValueError(f"{name}: response fields per kind {LEG_KINDS}")
    legs = legs_for(condensate)
    for m in (model, dry_model):
        if "step" in getattr(m, "__dict__", {}):
            raise RuntimeError(f"{name}: instance-level step on {m!r}")
    if type(dry_model) is not type(model):
        raise TypeError(f"{name}: the dry configuration must be the SAME "
                        f"core ({solver_id(dry_model)} != {solver_id(model)})")

    def _step(m, st, fresh=False):
        # fresh = the first step of a new run from ``st``: a core that
        # snapshots its mass-fixer target on its first step (MPAS
        # ``anchor_mass_to_initial``: ``_target_mass``) anchors to THIS
        # run's initial state, as a production run does -- not to the
        # state of whichever earlier probe run stepped the instance first
        # (that pulled the dry-equivalent's added dry mass back out)
        if fresh and getattr(m, "_target_mass", None) is not None:
            m._target_mass = None
        # ... and a multi-level (leapfrog) core restarts from ``st`` (SPEEDY
        # keeps level n-1 and refuses a state it did not return)
        if fresh and callable(getattr(type(m), "reset", None)):
            type(m).reset(m)
        if name == "moist_pe_mpas":
            assert_run_precision(st, "MPAS PE probe input state")
        result = type(m).step(m, st, dt)
        if name == "moist_pe_mpas":
            assert_run_precision(result, "MPAS PE probe output state")
        return result

    t0 = time.time()
    base = to_run_precision(base)
    dry_base = to_run_precision(dry_base)
    z1 = _step(model, base, fresh=True)
    fz = _finite(name, "the zero-moisture step", dynamics(z1))
    sch0 = _schema(fz)
    f0 = {k: _arr(v) for k, v in fz.items()}
    # the two-step references: zero moisture stepped twice (the baseline
    # of every leg's two-step response) and the dry configuration stepped
    # twice (the zero-moisture parity after a step from a stepped state)
    z2 = _step(model, z1)
    fz2 = _finite(name, "the second zero-moisture step", dynamics(z2), sch0)
    f02 = {k: _arr(v) for k, v in fz2.items()}
    # the zero-moisture runs' own moisture: same checks as every leg (a
    # core that creates water on either zero-moisture step fails here)
    _moisture_checked(name, "the zero-moisture step", moisture(base),
                      moisture(z1))
    _moisture_checked(name, "the second zero-moisture step", moisture(z1),
                      moisture(z2))
    d0 = dynamics(base)
    missing = sorted({k for v in response_fields.values() for k in v} - set(f0))
    if missing:
        raise ValueError(f"{name}: response fields {missing} not in dynamics")
    resolvable = True
    out_legs = {}
    moist_out = {}
    water_out = {}
    for leg in legs:
        moist = to_run_precision(add_moisture(base, leg))
        # the moist state differs from base ONLY in moisture: every dry
        # prognostic bit-identical, some other leaf changed
        bad = sorted(_mismatch(dynamics(moist), d0))
        if bad:
            raise RuntimeError(f"{name}: add_moisture({leg!r}) changed dry "
                               f"prognostics {bad}")
        if not any(np.asarray(a).tobytes() != np.asarray(b).tobytes()
                   for a, b in zip(jax.tree_util.tree_leaves(moist),
                                   jax.tree_util.tree_leaves(base))):
            raise RuntimeError(f"{name}: add_moisture({leg!r}) changed "
                               f"nothing")
        q_in = moisture(moist)
        s1 = _step(model, moist, fresh=True)
        fm = _finite(name, f"the {leg} step", dynamics(s1), sch0)
        q1 = moisture(s1)
        m1 = _moisture_checked(name, f"the {leg} step", q_in, q1,
                               MOIST_RETAIN_TOL_FIRST)
        # drive a second step from the first's output (a core that hands
        # back a state it cannot step again fails here)
        s2 = _step(model, s1)
        fm2 = _finite(name, f"the second {leg} step", dynamics(s2), sch0)
        moist_out[leg] = {"1": m1, "2": _moisture_checked(
            name, f"the second {leg} step", q1, moisture(s2))}
        w0, w1, w2 = (float(water_mass(x)) for x in (moist, s1, s2))
        if leg == legs[0]:
            wz = float(water_mass(base))
            _water_checked(name, "the zero-moisture step", w0, wz,
                           float(water_mass(z1)))
            _water_checked(name, "the second zero-moisture step", w0, wz,
                           float(water_mass(z2)))
        water_out[leg] = [
            _water_checked(name, f"the {leg} step", w0, w0, w1),
            # cumulative: the second output against the leg input too
            _water_checked(name, f"the second {leg} step", w0, w0, w2)]
        sd1 = _step(model, to_run_precision(dry_equivalent(base, leg, Q_AMP)),
                    fresh=True)
        fd = _finite(name, f"the {leg} dry-equivalent step", dynamics(sd1),
                     sch0)
        fd2 = _finite(name, f"the second {leg} dry-equivalent step",
                      dynamics(_step(model, sd1)), sch0)
        fh = (_finite(name, "the half-amplitude step", dynamics(
            _step(model, to_run_precision(
                dry_equivalent(base, leg, 0.5 * Q_AMP)), fresh=True)), sch0)
            if leg == "vapour" else None)
        per = {}
        for k in response_fields[leg_kind(leg)]:
            rm = _arr(fm[k]) - f0[k]
            rd = _arr(fd[k]) - f0[k]
            dd = float(np.sum(rd * rd))
            scale = max(float(np.max(np.abs(f0[k]))) if f0[k].size else 0.0,
                        float(np.max(np.abs(rd))) if rd.size else 0.0)
            ok_res = (math.isfinite(dd) and dd > 0.0 and _rms(rd)
                      > RESOLVE_ULPS * np.finfo(np.float64).eps * scale)
            lin = math.nan
            if fh is not None and ok_res:
                # the FULL residual, not a projection: a perpendicular
                # (non-linear / round-off) part counts
                resid = (_arr(fh[k]) - f0[k]) - 0.5 * rd
                lin = _rms(resid) / (0.5 * _rms(rd))
                ok_res = lin <= (linearity_tol or {}).get(k, LINEARITY_TOL)
            resolvable = resolvable and ok_res
            ratio, cos = _ratio_cos(rm, rd)
            # the same comparison after TWO steps (each from the previous
            # step's output): a core that stalls, reverts or drops the
            # moist response on its second step fails here
            ratio2, cos2 = _ratio_cos(_arr(fm2[k]) - f02[k],
                                      _arr(fd2[k]) - f02[k])
            # ... and the SECOND TRANSITION itself (step 2 minus step 1,
            # less the zero-moisture transition): the cumulative comparison
            # above still passes when EVERY branch stalls after one step
            # (the differences then equal the first step's); the dry
            # equivalent's transition must be resolvable
            tz = f02[k] - f0[k]
            tm = (_arr(fm2[k]) - _arr(fm[k])) - tz
            td = (_arr(fd2[k]) - _arr(fd[k])) - tz
            scale2 = max(float(np.max(np.abs(f02[k]))) if f02[k].size else 0.0,
                         float(np.max(np.abs(td))) if td.size else 0.0)
            floor2 = RESOLVE_ULPS * np.finfo(np.float64).eps * scale2
            ok_t = bool(math.isfinite(_rms(td)) and _rms(td) > floor2)
            # liveness of the ACTUAL second transitions: when the moist and
            # dry-equivalent runs both stall while the zero-moisture run
            # advances, tm == td == -tz and the corrected comparison is a
            # perfect 1; a run whose state did not move on step 2 while the
            # zero-moisture run did fails (a rest state that stays at rest
            # is not a stall)
            tz_live = _rms(tz) > floor2
            for lbl, a2, a1 in (("moist", fm2, fm), ("dry-equivalent", fd2,
                                                     fd)):
                raw = _arr(a2[k]) - _arr(a1[k])
                if not math.isfinite(_rms(raw)) or (
                        tz_live and not _rms(raw) > floor2):
                    raise RuntimeError(
                        f"{name}: the {leg} {lbl} run did not advance on its "
                        f"second step ({k}: rms change {_rms(raw):.3e}): "
                        f"stalled integration")
            resolvable = resolvable and ok_t
            ratio_t, cos_t = _ratio_cos(tm, td)
            per[k] = {"ratio": ratio, "cos": cos, "moist_rms": _rms(rm),
                      "dry_rms": _rms(rd), "nonlinearity": lin,
                      "ratio2": ratio2, "cos2": cos2,
                      "moist_rms2": _rms(_arr(fm2[k]) - f02[k]),
                      "ratio_t": ratio_t, "cos_t": cos_t,
                      "transition_resolvable": ok_t}
        out_legs[leg] = per
    # (c) zero moisture == the dry configuration, byte for byte
    # ``dry_parity_eager``: both sides re-stepped op by op (jax.disable_jit):
    # the SCHEME's arithmetic, without the backend compiling two
    # differently shaped step graphs (whose fusion rounds differently)
    compiled_excess: dict = {}
    if dry_parity_eager:
        # the COMPILED steps are still checked: per field, max|diff| at
        # most DRY_PARITY_COMPILED_REL[name][field] x the dry field's
        # max|.| (fusion round-off of two differently shaped graphs), so a
        # compiled-only divergence eager execution does not show still fails
        dry1 = _step(dry_model, dry_base, fresh=True)
        fd = _finite(name, "the dry step", dynamics(dry1))
        fd2 = _finite(name, "the second dry step",
                      dynamics(_step(dry_model, dry1)))
        rel = DRY_PARITY_COMPILED_REL[name]
        compiled_excess = {**_compiled_excess(fz, fd, "", rel),
                           **_compiled_excess(fz2, fd2, "@2", rel)}
        with jax.disable_jit():
            z1 = _step(model, base, fresh=True)
            fz = _finite(name, "the eager zero-moisture step", dynamics(z1))
            fz2 = _finite(name, "the second eager zero-moisture step",
                          dynamics(_step(model, z1)), sch0)
            dry1 = _step(dry_model, dry_base, fresh=True)
            fd = _finite(name, "the eager dry step", dynamics(dry1))
            fd2 = _finite(name, "the second eager dry step",
                          dynamics(_step(dry_model, dry1)))
    else:
        dry1 = _step(dry_model, dry_base, fresh=True)
        fd = _finite(name, "the dry step", dynamics(dry1))
        fd2 = _finite(name, "the second dry step",
                      dynamics(_step(dry_model, dry1)))
    mismatch = _mismatch(fz, fd)
    mismatch2 = _mismatch(fz2, fd2)
    cfg = getattr(model, "config", None)
    variant = f"{variant} cfg={config_digest(cfg)}" if cfg is not None \
        else variant
    return MoistProbeResult(
        name=name, solver=solver_id(model), variant=variant,
        convention=convention, legs=out_legs,
        dry_bitwise=not mismatch and not mismatch2 and not compiled_excess,
        dry_mismatch=tuple(f"{k}: max|diff|={v[0]:.3e} rms={v[1]:.3e}"
                           for k, v in mismatch.items())
        + tuple(f"{k} (second step): max|diff|={v[0]:.3e} rms={v[1]:.3e}"
                for k, v in mismatch2.items())
        + tuple(f"{k}: max|diff|={v[0]:.3e} > bound {v[1]:.3e}"
                for k, v in compiled_excess.items()),
        # both steps' signatures: a step-two mismatch is keyed "<field>@2"
        dry_maxdiff={**mismatch,
                     **{f"{k}@2": v for k, v in mismatch2.items()}},
        resolvable=bool(resolvable), moisture=moist_out, water=water_out,
        wall=time.time() - t0,
        x64=bool(jax.config.jax_enable_x64), notes=notes)


# ---------------------------------------------------------------------------
# anomaly patterns
# ---------------------------------------------------------------------------

#: anomaly centre / e-folding radius (sphere)
_LAT0, _LON0, _R0 = math.radians(30.0), math.radians(120.0), math.radians(15.0)


def sphere_bump(lat, lon):
    """Gaussian bump in great-circle distance (radians in, [0, 1] out)."""
    lat = np.asarray(lat, np.float64)
    lon = np.asarray(lon, np.float64)
    c = (np.sin(_LAT0) * np.sin(lat)
         + np.cos(_LAT0) * np.cos(lat) * np.cos(lon - _LON0))
    d = np.arccos(np.clip(c, -1.0, 1.0))
    return np.exp(-(d / _R0) ** 2)


def level_profile(nlev: int):
    """``sin^2`` over the level index: zero-ish at top and bottom."""
    k = np.arange(nlev, dtype=np.float64)
    return np.sin(np.pi * (k + 0.5) / nlev) ** 2


def leg_q(leg: str, pattern, condensate: tuple, amp: float = Q_AMP) -> dict:
    """``{"q_v": array, <species>: array, ...}`` of one leg (all >= 0)."""
    if leg not in legs_for(condensate):
        raise ValueError(f"leg {leg!r} not in {legs_for(condensate)}")
    q = amp * np.asarray(pattern, np.float64)
    z = np.zeros_like(q)
    out = {"q_v": q if leg in ("vapour", "mixed") else z}
    n = len(condensate)
    # mixed: condensate on a DIFFERENT spatial shape, 0.5 * amp *
    # pattern**2 (less than half the vapour total), split at distinct
    # weights 1:2:..:n
    q2 = 0.5 * amp * np.asarray(pattern, np.float64) ** 2
    for i, c in enumerate(condensate):
        if leg == "mixed":
            out[c] = q2 * (i + 1) / (n * (n + 1) / 2)
        else:
            out[c] = q if leg == f"condensate:{c}" else z
    return out


def density_temperature_rel(qd: dict, condensate: tuple):
    """Linear density-temperature increment ``(1/eps - 1) q_v - sum q_cond``."""
    return EPS_V * qd["q_v"] - sum(qd[c] for c in condensate)


#: the production condensate species: the bulk-microphysics water set
#: (spectral/lat-lon/MPAS PE dicts; plane condensate slots 1..6)
#: and the Kessler slot layout (FV3 duo, spectral NH, MPAS NH)
def bulk_species(layout="bulk"):
    """Full bulk water set, or the standard host layout without option hail."""
    from legoesm.core.conservation import CONDENSATE_TRACERS
    from legoesm.atmosphere.physics.microphysics.config import condensate_mass_species
    if layout == "bulk":
        return tuple(CONDENSATE_TRACERS)
    if layout == "standard":
        return condensate_mass_species("kessler")
    raise ValueError(f"bulk tracer layout {layout!r}")


def kessler_species():
    from legoesm.atmosphere.forcing.idealized.kessler_forcing import (
        KESSLER_TRACER_SLOTS,
    )
    if KESSLER_TRACER_SLOTS[0] != "q_v":
        raise RuntimeError(f"Kessler slots {KESSLER_TRACER_SLOTS}")
    return tuple(KESSLER_TRACER_SLOTS[1:])


def _tracer_dict(st):
    """Moisture of a state carrying a tracer dict (``None`` if dropped)."""
    tr = getattr(st, "tracers", None)
    return None if tr is None else dict(tr)


def _tracer_slots(st, slots):
    """Moisture of a state carrying a ``(..., n_slot)`` tracer array."""
    d = getattr(getattr(st, "tracers", None), "data", None)
    if d is None or d.shape[-1] != len(slots):
        return None
    return {k: d[..., i] for i, k in enumerate(slots)}


_PE_FIELDS = {kind: ("u", "v") for kind in LEG_KINDS}


def _sigma_water(q: dict | None, p_s, dsigma, area) -> float:
    """Global total water of a sigma-coordinate hydrostatic state:
    ``sum_slots (1/g) int q p_s dsigma dA`` (the shared
    :func:`legoesm.core.conservation.compute_global_moisture` per slot)."""
    from types import SimpleNamespace

    from legoesm.core.conservation import compute_global_moisture
    g = SimpleNamespace(area=jnp.asarray(area))
    return float(sum(compute_global_moisture(
        jnp.asarray(getattr(v, "data", v)), jnp.asarray(p_s),
        jnp.asarray(dsigma), g) for v in (q or {}).values()))


# ---------------------------------------------------------------------------
# hydrostatic PE (T and total p_s fixed)
# ---------------------------------------------------------------------------

def probe_moist_pe_spectral(*, cfg=None, dry_cfg=None, layout="bulk"):
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
        SpectralPEConfig,
        SpectralPrimitiveEquationModel,
        isothermal_rest_state_spectral,
        spectral_pe_to_grid,
    )
    from legoesm.core.field import Field
    from legoesm.grids.gaussian import create_gaussian_grid, sh_analysis_3d
    from legoesm.grids.vertical import create_sigma_coordinate
    grid = create_gaussian_grid(n_max=21)
    sigma = create_sigma_coordinate(8)
    T0 = 300.0
    dry = isothermal_rest_state_spectral(grid, sigma, T_init=T0,
                                         perturbation_amplitude=0.0)
    model = SpectralPrimitiveEquationModel(grid, sigma, cfg or SpectralPEConfig(
        fix_mass=False, anchor_mass_to_initial=False, energy_fixer=False))
    pat = (sphere_bump(np.asarray(grid.lat2d), np.asarray(grid.lon2d))[..., None]
           * level_profile(sigma.n_levels))
    cond = bulk_species(layout)

    def tr(qd):
        return {n: Field(data=jnp.asarray(a), name=n,
                         dims=("lat", "lon", "level"), units="kg/kg")
                for n, a in qd.items()}
    base = dry._replace(tracers=tr(leg_q("vapour", pat, cond, 0.0)))

    def dry_eq(st, leg, amp):
        dT = T0 * density_temperature_rel(leg_q(leg, pat, cond, amp), cond)
        return st._replace(T_hat=st.T_hat.replace(
            data=st.T_hat.data + sh_analysis_3d(grid, jnp.asarray(dT))))

    return measure(
        "moist_pe_spectral", model=model, base=base,
        dry_model=(model if dry_cfg is None else
                   SpectralPrimitiveEquationModel(grid, sigma, dry_cfg)),
        dry_base=dry, dt=600.0,
        add_moisture=lambda st, leg: st._replace(
            tracers=tr(leg_q(leg, pat, cond))),
        dry_equivalent=dry_eq,
        # the mass fixer sets the global mean of ln p_s, apart from the waves
        dynamics=lambda s: {"vor_hat": s.vor_hat, "div_hat": s.div_hat,
                            "T_hat": s.T_hat, "lnps_mean": s.lnps_hat.data[:1],
                            "lnps_hat": s.lnps_hat.data[1:]},
        # from rest the pressure gradient drives divergence; vorticity is
        # the secondary (Coriolis) response
        response_fields={leg: ("div_hat",) for leg in LEG_KINDS}, condensate=cond,
        moisture=_tracer_dict,
        water_mass=lambda st: _sigma_water(
            st.tracers, spectral_pe_to_grid(st, grid, sigma)["p_s"],
            sigma.dsigma, grid.grid_area),
        convention="hydrostatic", variant="T21L8",
        notes="isothermal 300 K rest; grid-space tracer dict q_v + "
              "q_c/q_r/q_i/q_s/q_g (plus q_h in bulk layout)")


def probe_moist_pe_speedy(*, cfg=None, dry_cfg=None, layout="bulk"):
    """SPEEDY (``speedy_pe``) on its T30 96x48 grid and L8 sigma, from the
    SPEEDY rest atmosphere (flat ln p_s, the SPEEDY lapse-rate T profile).
    Moisture enters through the density temperature (geopotential at level
    n-1, ``R (T_rho - Tref) grad ln p_s`` at level n); the dry equivalent
    adds ``T * density_temperature_rel`` to T.  Grid-space tracer dict
    q_v + the condensate species of ``layout`` (the core loads those its
    config names).  The model is reset before
    each run (its leapfrog keeps level n-1: :func:`measure`'s ``fresh``)."""
    from legoesm.atmosphere.dynamics.gcm import speedy_pe as sp
    from legoesm.grids.gaussian import sh_analysis_3d, sh_synthesis_3d
    grid = sp.create_speedy_grid(30)
    sigma = sp.speedy_sigma_coordinate(8)
    dry = to_run_precision(sp.speedy_rest_state(grid, sigma))
    model = sp.SpeedyPrimitiveEquationModel(grid, sigma, cfg)
    T = np.asarray(sh_synthesis_3d(grid, dry.T_hat.data))
    pat = (sphere_bump(np.asarray(grid.lat2d), np.asarray(grid.lon2d))[..., None]
           * level_profile(sigma.n_levels))
    cond = bulk_species(layout)

    def tr(qd):
        return {n: jnp.asarray(a) for n, a in qd.items()}
    base = dry._replace(tracers=tr(leg_q("vapour", pat, cond, 0.0)))

    def dry_eq(st, leg, amp):
        dT = T * density_temperature_rel(leg_q(leg, pat, cond, amp), cond)
        return st._replace(T_hat=st.T_hat.replace(
            data=st.T_hat.data + sh_analysis_3d(grid, jnp.asarray(dT))))

    return measure(
        "moist_pe_speedy", model=model, base=base,
        dry_model=(model if dry_cfg is None else
                   sp.SpeedyPrimitiveEquationModel(grid, sigma, dry_cfg)),
        dry_base=dry, dt=2400.0,
        add_moisture=lambda st, leg: st._replace(
            tracers=tr(leg_q(leg, pat, cond))),
        dry_equivalent=dry_eq,
        dynamics=lambda s: {"vor_hat": s.vor_hat, "div_hat": s.div_hat,
                            "T_hat": s.T_hat, "lnps_hat": s.lnps_hat},
        # from rest the pressure gradient drives divergence
        response_fields={leg: ("div_hat",) for leg in LEG_KINDS},
        condensate=cond, moisture=_tracer_dict,
        # the core's own tracer masses p_s dsigma q [Pa], area-integrated
        water_mass=lambda st: float(sum(
            jnp.sum(w * jnp.asarray(grid.grid_area)[..., None])
            for w in sp.speedy_tracer_mass(st, grid, sigma.dsigma).values())
            / constants.g),
        dry_parity_eager=True,
        convention="hydrostatic", variant="T30L8",
        notes="SPEEDY rest atmosphere (flat); grid-space tracer dict q_v + "
              "q_c/q_r/q_i/q_s/q_g (plus q_h in bulk layout)")


def probe_moist_pe_latlon(*, cfg=None, dry_cfg=None, layout="bulk"):
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonPrimitiveEquationConfig,
        CGridLatLonPrimitiveEquationModel,
        hydrostatic_to_cgrid,
    )
    from legoesm.atmosphere.forcing.idealized.held_suarez import (
        held_suarez_init_latlon,
    )
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.vertical import create_sigma_coordinate
    grid = create_latlon_grid(n_lat=36, radius=constants.R_earth,
                              omega=constants.Omega)
    sigma = create_sigma_coordinate(8)
    dry = to_run_precision(hydrostatic_to_cgrid(held_suarez_init_latlon(
        grid, sigma, T_init=280.0, perturbation_amplitude=0.0), grid))
    dry = dry._replace(tracers={})
    model = CGridLatLonPrimitiveEquationModel(
        grid, sigma, cfg or CGridLatLonPrimitiveEquationConfig(
            fix_mass=False, anchor_mass_to_initial=False, energy_fixer=False))
    pat = (sphere_bump(np.asarray(grid.lat2d), np.asarray(grid.lon2d))[..., None]
           * level_profile(sigma.n_levels))
    cond = bulk_species(layout)

    def tr(qd):
        return {n: jnp.asarray(a) for n, a in qd.items()}
    base = dry._replace(tracers=tr(leg_q("vapour", pat, cond, 0.0)))

    def dry_eq(st, leg, amp):
        return st._replace(T=st.T * (1.0 + jnp.asarray(
            density_temperature_rel(leg_q(leg, pat, cond, amp), cond))))

    return measure(
        "moist_pe_latlon", model=model, base=base,
        dry_model=(model if dry_cfg is None else
                   CGridLatLonPrimitiveEquationModel(grid, sigma, dry_cfg)),
        dry_base=dry, dt=30.0,
        add_moisture=lambda st, leg: st._replace(
            tracers=tr(leg_q(leg, pat, cond))),
        dry_equivalent=dry_eq,
        dynamics=lambda s: {"u": s.u, "v": s.v, "T": s.T, "p_s": s.p_s},
        response_fields=_PE_FIELDS, convention="hydrostatic", condensate=cond,
        moisture=_tracer_dict, variant="36x72L8",
        water_mass=lambda st: _sigma_water(st.tracers, st.p_s, sigma.dsigma,
                                           grid.area),
        notes="HS isothermal 280 K rest (no noise); tracer dict q_v + "
              "q_c/q_r/q_i/q_s/q_g (plus q_h in bulk layout)")


def probe_moist_pe_mpas(*, cfg=None, dry_cfg=None, layout="bulk"):
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
        MPASPrimitiveEquationConfig,
        MPASPrimitiveEquationModel,
    )
    from legoesm.atmosphere.forcing.idealized.held_suarez import (
        held_suarez_init_mpas,
    )
    from legoesm.core.field import Field
    from legoesm.grids.vertical import (
        create_sigma_coordinate,
        standard_hybrid_levels,
    )
    from scripts.matrix.conservation_probes import probe_mesh
    mesh = probe_mesh(4)
    assert_run_precision(mesh, "MPAS PE probe mesh")
    if cfg is not None and cfg.vertical_form.startswith("as83"):
        # MPAS refuses as83 on sigma (its lid moves with p_s): fixed-lid levels
        sigma = standard_hybrid_levels(8)
    else:
        sigma = create_sigma_coordinate(8)
    dry = to_run_precision(held_suarez_init_mpas(mesh, sigma, T_init=280.0,
                                             perturbation_amplitude=0.0))
    dry = dry._replace(tracers=None)
    model = MPASPrimitiveEquationModel(mesh, sigma, cfg or MPASPrimitiveEquationConfig(
        fix_mass=False, anchor_mass_to_initial=False, energy_fixer=False))
    pat = (sphere_bump(np.asarray(mesh.latCell), np.asarray(mesh.lonCell))
           [:, None] * level_profile(sigma.n_levels))
    cond = bulk_species(layout)

    def tr(qd):
        return {n: Field(data=jnp.asarray(a), name=n, units="kg/kg")
                for n, a in qd.items()}
    base = dry._replace(tracers=tr(leg_q("vapour", pat, cond, 0.0)))

    def dry_eq(st, leg, amp):
        rel = jnp.asarray(density_temperature_rel(
            leg_q(leg, pat, cond, amp), cond))
        return st._replace(T=st.T.replace(data=st.T.data * (1.0 + rel)))

    return measure(
        "moist_pe_mpas", model=model, base=base,
        dry_model=(model if dry_cfg is None else
                   MPASPrimitiveEquationModel(mesh, sigma, dry_cfg)),
        dry_base=dry, dt=300.0,
        add_moisture=lambda st, leg: st._replace(
            tracers=tr(leg_q(leg, pat, cond))),
        dry_equivalent=dry_eq,
        dynamics=lambda s: {"u": s.u, "T": s.T, "p_s": s.p_s},
        response_fields={leg: ("u",) for leg in LEG_KINDS}, condensate=cond,
        moisture=_tracer_dict,
        # the model's own layer mass: p_s * dsigma is wrong on hybrid levels
        water_mass=lambda st: float(sum(
            jnp.sum(q.data * sigma.layer_thickness_dp(st.p_s.data)
                    * jnp.asarray(mesh.areaCell)[:, None])
            for q in st.tracers.values()) / constants.g),
        convention="hydrostatic", variant="ico4L8",
        notes="HS isothermal 280 K rest (no noise); tracer dict q_v + "
              "q_c/q_r/q_i/q_s/q_g (plus q_h in bulk layout)")


# ---------------------------------------------------------------------------
# FV3 duo (hydrostatic + nonhydrostatic arms of one solver)
# ---------------------------------------------------------------------------

_DUO_N, _DUO_KM, _DUO_DT = 12, 10, 1800.0


def _duo_moist(name: str, *, hydrostatic: bool, cfg=None, dry_cfg=None):
    """FV3 duo on C12 / analytic L10, the balanced (unperturbed) DCMIP16
    wave with sphum zeroed.  Moisture rides the driver's Kessler tracer
    layout ``KESSLER_TRACER_SLOTS`` (``[q_v, q_c, q_r]``).  The moist arm is
    ``FV3DuoConfig(moist=True)`` (the switch the driver flips for Kessler);
    the dry configuration is ``moist=False`` with only the sphum slot."""
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import (
        FV3DuoConfig,
        FV3DuoDynamicsModel,
    )
    from legoesm.grids.factory import create_fv3_duo_grid
    grid = create_fv3_duo_grid(_DUO_N)
    if cfg is None:
        cfg = FV3DuoConfig(km=_DUO_KM, eta="analytic",
                           hydrostatic=hydrostatic, moist=True)
    dry_model = FV3DuoDynamicsModel(
        grid, cfg._replace(moist=False) if dry_cfg is None else dry_cfg)
    model = FV3DuoDynamicsModel(grid, cfg)
    mc = model.config
    if not (mc.moist and bool(mc.hydrostatic) == hydrostatic
            and not dry_model.config.moist):
        raise RuntimeError(f"{name}: built {mc}, dry {dry_model.config}")
    cond = kessler_species()
    b = dry_model.dcmip16_initial_state(do_pert=False)
    q0 = jnp.zeros_like(b["q"][0])
    dry = {**b, "q": [q0]}
    base = {**b, "q": [q0] * (1 + len(cond))}
    n, ng = grid.n, grid.ng
    pat = np.zeros(q0.shape, np.float64)          # (6, ni, nj, km) w/ halos
    if pat.shape[1:3] != (n + 2 * ng, n + 2 * ng):
        raise RuntimeError(f"{name}: unexpected duo tracer layout {pat.shape}")
    prof = level_profile(int(mc.km))
    for t in range(6):
        gs = grid.ctx_np["gs6"][t]
        lat = np.asarray(gs["agrid_lat"])[ng:ng + n, ng:ng + n]
        lon = np.asarray(gs["agrid_lon"])[ng:ng + n, ng:ng + n]
        pat[t, ng:ng + n, ng:ng + n, :] = sphere_bump(lat, lon)[..., None] * prof

    def add(st, leg):
        qd = leg_q(leg, pat, cond)
        return {**st, "q": [jnp.asarray(qd[k]) for k in ("q_v",) + cond]}

    def dry_eq(st, leg, amp):
        rel = jnp.asarray(density_temperature_rel(
            leg_q(leg, pat, cond, amp), cond))
        s = dict(st["state"])
        s["pt"] = s["pt"] * (1.0 + rel)
        return {**st, "state": s}

    def dyn(st):
        s = st["state"]
        keys = ("u", "v", "pt", "delp") + (() if hydrostatic
                                           else ("w", "delz"))
        return {k: s[k] for k in keys}

    resp = ("u", "v") if hydrostatic else ("u", "v", "w")
    slots = ("q_v",) + cond

    def moisture(st):
        # the compute window (the halo is filled by the step itself)
        q = st.get("q")
        if q is None or len(q) != len(slots):
            return None
        return {k: q[i][:, ng:ng + n, ng:ng + n, :]
                for i, k in enumerate(slots)}

    from scripts.matrix._cube_duo_adapters import duo_cell_geometry
    area = jnp.asarray(duo_cell_geometry(grid.ctx_np)[2])   # (6, n, n)

    def water(st):
        # FV3: q per TOTAL air mass, the layer mass delp/g (compute window)
        delp = st["state"]["delp"][:, ng:ng + n, ng:ng + n, :]
        return float(sum(jnp.sum(q * delp * area[..., None])
                         for q in moisture(st).values()) / constants.g)

    return measure(
        name, model=model, dry_model=dry_model, base=base, dry_base=dry,
        dt=_DUO_DT, add_moisture=add, dry_equivalent=dry_eq,
        water_mass=water,
        dynamics=dyn, response_fields={leg: resp for leg in LEG_KINDS}, condensate=cond,
        moisture=moisture,
        linearity_tol=(None if hydrostatic
                       else {"w": LINEARITY_TOL_FV3_NH_W}),
        convention=("hydrostatic" if hydrostatic else "total_density"),
        variant=f"hydrostatic={mc.hydrostatic} moist={mc.moist} "
                f"km={mc.km} C{_DUO_N}",
        notes=("unperturbed DCMIP16 wave, sphum zeroed; moist=True arm vs "
               "moist=False dry configuration; Kessler slots [q_v, q_c, q_r]"))


def probe_moist_pe_cubed_sphere(*, cfg=None, dry_cfg=None):
    return _duo_moist("moist_pe_cubed_sphere", hydrostatic=True, cfg=cfg,
                      dry_cfg=dry_cfg)


def probe_moist_nh_cubed_sphere(*, cfg=None, dry_cfg=None):
    return _duo_moist("moist_nh_cubed_sphere", hydrostatic=False, cfg=cfg,
                      dry_cfg=dry_cfg)


# ---------------------------------------------------------------------------
# global NH (spectral, MPAS)
# ---------------------------------------------------------------------------

def probe_moist_nh_spectral(n_max=21, nlev=20, *, cfg=None, dry_cfg=None):
    """Spectral NH on the DCMIP25 TC1 flat deck (as ``nh_spectral``).
    ``tracers_hat`` = J rho q with the TOTAL rho (the moist DCMIP16 IC's
    convention, Kessler slots ``[q_v, q_c, q_r]``); the dry configuration
    carries one zero slot (the constructors' ``max(n_tracers, 1)``)."""
    from legoesm.atmosphere.dynamics.gcm.spectral_nh import (
        SpectralCompressibleEulerModel,
        SpectralNHConfig,
        dcmip25_tc1_init_spectral,
    )
    from legoesm.grids.gaussian import (
        create_gaussian_grid,
        sh_analysis_3d,
        sh_synthesis_3d,
    )
    grid = create_gaussian_grid(n_max)
    df = SpectralNHConfig._field_defaults["dealiasing_fraction"]
    state, hc, tm = dcmip25_tc1_init_spectral(
        grid, n_levels=nlev, params={"mountain_height": 0.0},
        dealiasing_fraction=df)
    dt = max(0.5, 6.0 * (21.0 / n_max))
    driver_cfg = cfg
    cfg = SpectralNHConfig(
        n_acoustic_substeps=10, semi_implicit_acoustic=True,
        sponge_width=10000.0, sponge_coeff=0.05,
        hyperdiff_coeff=2.338e15 * (21.0 / n_max) ** 4,
        small_earth_factor=1.0, rotating=True,
        fix_mass=False, anchor_mass_to_initial=False,
        dealiasing_fraction=df)
    model = SpectralCompressibleEulerModel(grid, hc, tm, cfg if driver_cfg is None
                                           else driver_cfg)
    g = model.grid
    jac = np.asarray(tm.jacobian)
    rho_tot = (np.asarray(hc.rho_ref)[None, None, :]
               + np.asarray(sh_synthesis_3d(g, state.jrho_prime_hat.data))
               / jac[..., None])
    theta_tot = (np.asarray(hc.theta_ref)[None, None, :]
                 + np.asarray(sh_synthesis_3d(g, state.theta_prime_hat.data)))
    pat = (sphere_bump(np.asarray(g.lat2d), np.asarray(g.lon2d))[..., None]
           * level_profile(nlev))
    cond = kessler_species()
    tr0 = state.tracers_hat.data
    dry = to_run_precision(state._replace(tracers_hat=state.tracers_hat.replace(
        data=jnp.zeros(tr0.shape[:-1] + (1,), tr0.dtype))))
    base = to_run_precision(state._replace(tracers_hat=state.tracers_hat.replace(
        data=jnp.zeros(tr0.shape[:-1] + (1 + len(cond),), tr0.dtype))))
    jr = jac[..., None] * rho_tot
    slots = ("q_v",) + cond

    def moisture(st):
        # grid-space J*rho*q per slot (J*rho > 0: the sign and the
        # retention of q)
        d = getattr(getattr(st, "tracers_hat", None), "data", None)
        if d is None or d.shape[-1] != len(slots):
            return None
        return {k: sh_synthesis_3d(g, d[..., i]) for i, k in enumerate(slots)}

    def add(st, leg):
        qd = leg_q(leg, pat, cond)
        slots = [sh_analysis_3d(g, jnp.asarray(jr * qd[k]))
                 for k in ("q_v",) + cond]
        return st._replace(tracers_hat=st.tracers_hat.replace(
            data=jnp.stack(slots, axis=-1)))

    def dry_eq(st, leg, amp):
        dth = theta_tot * density_temperature_rel(
            leg_q(leg, pat, cond, amp), cond)
        return st._replace(theta_prime_hat=st.theta_prime_hat.replace(
            data=st.theta_prime_hat.data + sh_analysis_3d(g, jnp.asarray(dth))))

    return measure(
        "moist_nh_spectral", model=model, base=base,
        dry_model=(model if dry_cfg is None else
                   SpectralCompressibleEulerModel(grid, hc, tm, dry_cfg)),
        dry_base=dry, dt=dt, add_moisture=add, dry_equivalent=dry_eq,
        dynamics=lambda s: {"vor_hat": s.vor_hat, "div_hat": s.div_hat,
                            "w_hat": s.w_hat,
                            "theta_prime_hat": s.theta_prime_hat,
                            "jrho_prime_hat": s.jrho_prime_hat},
        response_fields={leg: ("div_hat", "w_hat") for leg in LEG_KINDS}, condensate=cond,
        moisture=moisture,
        water_mass=lambda st: float(jnp.sum(model.compute_tracer_mass(st))),
        convention="total_density", variant=f"T{n_max}L{nlev}",
        dry_parity_eager=True,
        notes="DCMIP25 TC1 flat; tracers J*rho*q (total rho) [q_v,q_c,q_r]")


def probe_moist_nh_mpas(level=4, nlev=20, *, cfg=None, dry_cfg=None):
    """MPAS NH on the DCMIP25 TC1 flat deck (as ``nh_mpas``).  The state's
    ``rho_prime`` is DRY density (``MPASNonHydrostaticState``) and tracers
    are mixing ratios in the Kessler layout ``[q_v, q_c, q_r]``: the
    ``dry_density`` convention (the MPAS-A theta_m form).  Dry
    configuration: no tracer slots."""
    from legoesm.atmosphere.dynamics.gcm.compressible_euler_mpas import (
        MPASCompressibleEulerConfig,
        MPASCompressibleEulerModel,
    )
    from legoesm.core.conservation import global_integral_voronoi
    from scripts.matrix.conservation_probes import probe_mesh

    from tests.atmosphere.nonhydrostatic.test_cases.dcmip2025.test_case_1_mpas import (
        dcmip25_tc1_init_mpas,
    )
    mesh = probe_mesh(level)
    state, hc, tm, base_state = dcmip25_tc1_init_mpas(
        mesh, n_levels=nlev, params={"mountain_height": 0.0})
    dx_mean = float(jnp.sqrt(4.0 * jnp.pi * mesh.radius ** 2 / mesh.nCells))
    dt = min(max(0.2, 6.0 * (200.0 / (dx_mean / 1000.0))), 6.0)
    cfg = cfg or MPASCompressibleEulerConfig(
        n_acoustic_substeps=10, sponge_width=10000.0, sponge_coeff=0.05,
        nu_del4=dx_mean ** 4 / (48.0 * 3600.0),
        fix_mass=False, anchor_mass_to_initial=False)
    model = MPASCompressibleEulerModel(mesh, hc, tm, cfg, base_state=base_state)
    rho_tot = np.asarray(base_state.rho) + np.asarray(state.rho_prime.data)
    theta_tot = (np.asarray(base_state.theta)
                 + np.asarray(state.theta_prime.data))
    pat = (sphere_bump(np.asarray(mesh.latCell), np.asarray(mesh.lonCell))
           [:, None] * level_profile(nlev))
    cond = kessler_species()
    dry = to_run_precision(state._replace(tracers=state.tracers.replace(
        data=jnp.zeros(pat.shape + (0,)))))
    base = to_run_precision(state._replace(tracers=state.tracers.replace(
        data=jnp.zeros(pat.shape + (1 + len(cond),)))))

    def add(st, leg):
        qd = leg_q(leg, pat, cond)
        return st._replace(tracers=st.tracers.replace(data=jnp.asarray(
            np.stack([qd[k] for k in ("q_v",) + cond], axis=-1))))

    def dry_eq(st, leg, amp):
        qd = leg_q(leg, pat, cond, amp)
        qt = qd["q_v"] + sum(qd[c] for c in cond)
        rho_new = rho_tot * (1.0 + qt)
        th_new = theta_tot * (1.0 + qd["q_v"] / constants.epsilon) / (1.0 + qt)
        return st._replace(
            rho_prime=st.rho_prime.replace(data=st.rho_prime.data
                                           + jnp.asarray(rho_new - rho_tot)),
            theta_prime=st.theta_prime.replace(
                data=st.theta_prime.data + jnp.asarray(th_new - theta_tot)))

    return measure(
        "moist_nh_mpas", model=model, base=base,
        # main #3040 (theta' in the RK tracer-mass blend): jitted, the
        # q = 0 and dry step graphs differ in shape and XLA rounds them
        # differently (<= 3e-15 in w); eager and at
        # --xla_backend_optimization_level=0 they are bit-identical
        dry_parity_eager=True,
        dry_model=(model if dry_cfg is None else
                   MPASCompressibleEulerModel(mesh, hc, tm, dry_cfg,
                                              base_state=base_state)),
        dry_base=dry, dt=dt, add_moisture=add, dry_equivalent=dry_eq,
        dynamics=lambda s: {"u": s.u, "w": s.w, "theta_prime": s.theta_prime,
                            "rho_prime": s.rho_prime},
        # condensate at fixed dry density leaves the EOS pressure unchanged:
        # its direct response is the loading on w (u is second order)
        response_fields={"vapour": ("u", "w"), "condensate": ("w",),
                         "mixed": ("u", "w")}, condensate=cond,
        moisture=lambda st: _tracer_slots(st, ("q_v",) + cond),
        # mixing ratios on the DRY density: sum J rho_d q dz dA (the dry-mass
        # integral's weights, compute_nh_dry_mass_mpas)
        water_mass=lambda st: float(global_integral_voronoi(jnp.sum(
            tm.jacobian[:, None] * (base_state.rho + st.rho_prime.data)
            * hc.dz[None, :] * jnp.sum(st.tracers.data, axis=-1), axis=-1),
            mesh)),
        convention="dry_density", variant=f"ico{level}L{nlev}",
        notes="DCMIP25 TC1 flat; tracer mixing ratios [q_v, q_c, q_r]")


def probe_moist_nh_icon(*, cfg=None, dry_cfg=None):
    """ICON-NH on the ``nh_icon`` conservation deck (icon3 L20, perturbed
    JW over a 2 km mountain).  ICON carries moisture in its prognostic
    virtual potential temperature: ``theta_v = T_v / exner`` with ``T_v =
    T * tv_factor(q)`` (``icon_nh_column.tv_factor``, the SHARED
    ``moist_density_temperature``), tracers specific on the total density
    in the Kessler layout ``[q_v, q_c, q_r]`` (the ``total_density``
    convention).  The moist state keeps T, rho, exner and forms ``theta_v``
    from the moist ``T_v``; the dry equivalent heats T by the linear
    density-temperature increment.  The step itself never reads the
    tracers: a moist state whose ``theta_v`` lost the moisture fails.  Dry
    configuration: no tracer slots."""
    import importlib.util
    import sys as _sys
    from pathlib import Path as _Path

    from legoesm.atmosphere.dynamics.gcm import icon_nh as nh
    from legoesm.atmosphere.dynamics.gcm.icon_nh_column import tv_factor
    path = _Path(__file__).resolve().parent / "icon_nh_conservation_probe.py"
    name = "_icon_nh_conservation_probe"
    mod = _sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        _sys.modules[name] = mod
        spec.loader.exec_module(mod)
    model, state = mod.build_probe()
    if cfg is not None:
        model = nh.ICONNonhydrostaticModel(model.grid, model.metrics, cfg)
    dry_model = (model if dry_cfg is None else
                 nh.ICONNonhydrostaticModel(model.grid, model.metrics, dry_cfg))
    grid = model.grid
    nlev = state.rho.shape[1]
    pat = (sphere_bump(np.asarray(grid.cell_lat), np.asarray(grid.cell_lon))
           [:, None] * level_profile(nlev))
    cond = kessler_species()
    names = ("q_v",) + cond
    dry = to_run_precision(state)
    base = to_run_precision(state._replace(
        tracers=jnp.zeros(pat.shape + (len(names),)),
        marchuk_even=jnp.asarray(0.0, jnp.float64)))

    def add(st, leg):
        qd = leg_q(leg, pat, cond)
        tr = jnp.asarray(np.stack([qd[k] for k in names], axis=-1))
        # T (= theta_v exner / tv_factor of the CURRENT tracers) kept; the
        # moist T_v enters theta_v through ICON's own factor
        T = st.theta_v * st.exner / tv_factor(st.tracers, names)
        return st._replace(tracers=tr,
                           theta_v=T * tv_factor(tr, names) / st.exner)

    def dry_eq(st, leg, amp):
        rel = density_temperature_rel(leg_q(leg, pat, cond, amp), cond)
        return st._replace(theta_v=st.theta_v * (1.0 + jnp.asarray(rel)))

    def dynamics(st):
        # theta_v carries the moisture, so it is not a dry prognostic here
        # (a T divided back out of it is not bit-exact); a theta_v that
        # differs moves vn / w after one step, which these compare
        return {"vn": st.vn, "w": st.w, "rho": st.rho, "exner": st.exner}

    return measure(
        "moist_nh_icon", model=model, base=base, dry_model=dry_model,
        dry_base=dry, dt=mod.PROBE_DT, add_moisture=add,
        dry_equivalent=dry_eq, dynamics=dynamics,
        response_fields={"vapour": ("vn", "w"), "condensate": ("vn", "w"),
                         "mixed": ("vn", "w")}, condensate=cond,
        moisture=lambda st: (None if st.tracers is None else
                             {k: st.tracers[..., i]
                              for i, k in enumerate(names)}),
        water_mass=lambda st: float(jnp.sum(
            nh.tracer_mass(st, model.grid, model.metrics))),
        convention="total_density",
        variant=f"icon{mod.PROBE_LEVEL}L{mod.PROBE_NLEV}",
        notes="nh_icon deck; theta_v = T tv_factor(q) / exner; tracers "
              "[q_v, q_c, q_r] specific")


# ---------------------------------------------------------------------------
# plane CRM/LES
# ---------------------------------------------------------------------------

def _plane_moist(name: str, *, spectral: bool, cfg=None, dry_cfg=None,
                 layout: str = "bulk"):
    """Plane NH core on a small rest deck (the ``nh_plane`` settings).
    Moisture: tracer slots ``[q_v, q_c, q_r, q_i, q_s, q_g, q_h]`` (``q_v`` +
    the bulk condensate set in slot order).  SAM-form buoyancy is relative
    to the LEVEL MEAN, so the dry equivalent heats by the level-mean-removed
    density-temperature increment at fixed pressure (exact isobaric:
    rho -> rho theta / (theta + dtheta))."""
    from legoesm.atmosphere.dynamics.crm.moist_mass_fixer import (
        compute_total_water_mass_plane,
    )
    from legoesm.atmosphere.dynamics.gcm.compressible_euler import (
        CompressibleEulerConfig,
    )
    from legoesm.atmosphere.dynamics.les.compressible_euler_plane import (
        PlaneCompressibleEulerModel,
        make_flat_plane_terrain_metric,
        make_rest_state,
    )
    from legoesm.atmosphere.dynamics.les.spectral_plane import (
        SpectralPlaneCompressibleEulerModel,
    )
    from legoesm.grids.plane import create_plane_grid
    from legoesm.grids.vertical import create_height_coordinate
    grid = create_plane_grid(nx=16, ny=4, nlev=16, dx=200.0, dy=200.0,
                             dtype=jnp.float64)
    hc = create_height_coordinate(grid.nlev, H=4000.0)
    tm = make_flat_plane_terrain_metric(grid, hc)
    base_cfg = CompressibleEulerConfig(
        sponge_coeff=0.05, sponge_width=1000.0, hyperdiff_coeff=0.0,
        hyperdiff_rho_coeff=0.0, hyperdiff_w_coeff=0.0,
        semi_implicit_acoustic=False, use_coriolis=False,
        fix_mass=False, anchor_mass_to_initial=False,
        hail_slot=((1 + bulk_species().index("q_h"))
                   if layout == "bulk" else None))
    cls = (SpectralPlaneCompressibleEulerModel if spectral
           else PlaneCompressibleEulerModel)
    # the moist arm is the PRODUCTION default (moist_buoyancy defaults on)
    if base_cfg.moist_buoyancy is not True:
        raise RuntimeError(f"{name}: CompressibleEulerConfig no longer "
                           f"defaults moist_buoyancy on")
    if cfg is not None:
        base_cfg = cfg
    model = cls(grid, hc, tm, base_cfg)
    dry_model = cls(grid, hc, tm, base_cfg._replace(moist_buoyancy=False)
                    if dry_cfg is None else dry_cfg)
    rest = to_run_precision(make_rest_state(grid, hc, dtype=jnp.float64))
    # independent x AND y structure (a row-broadcast or y-averaging bug
    # changes the response)
    x = np.asarray(grid.xc, np.float64)
    y = np.arange(grid.ny, dtype=np.float64) / grid.ny
    hx = 0.5 * (1.0 + np.cos(2.0 * np.pi * x / (grid.nx * 200.0)))
    hy = 1.0 + 0.5 * np.cos(2.0 * np.pi * y)
    pat = (hy[:, None, None] * hx[None, :, None]
           * level_profile(grid.nlev)[None, None, :]) / 1.5
    th_ref = np.asarray(hc.theta_ref)[None, None, :]
    rho_ref = np.asarray(hc.rho_ref)[None, None, :]
    # "bulk": the full bulk-microphysics slots; "kessler": the driver's
    # Kessler layout (three slots), the driver route's moist deck
    if layout == "bulk":
        cond = bulk_species()
    elif layout == "kessler":
        cond = kessler_species()
    else:
        raise ValueError(f"{name}: tracer layout {layout!r}")
    slots = ("q_v",) + cond
    base_ph = rest._replace(tracers=rest.tracers.replace(
        data=jnp.zeros(pat.shape + (len(slots),))))

    def to_state(ph):
        return to_run_precision(model.to_spectral(ph)) if spectral else ph

    def add(st, leg):
        qd = leg_q(leg, pat, cond)
        return to_state(base_ph._replace(tracers=base_ph.tracers.replace(
            data=jnp.asarray(np.stack([qd[k] for k in slots], axis=-1)))))

    def dry_eq(st, leg, amp):
        rel = density_temperature_rel(leg_q(leg, pat, cond, amp), cond)
        rel = rel - rel.mean(axis=(0, 1), keepdims=True)
        dth = th_ref * rel
        drho = rho_ref * (th_ref / (th_ref + dth) - 1.0)
        return to_state(base_ph._replace(
            theta_prime=base_ph.theta_prime.replace(
                data=base_ph.theta_prime.data + jnp.asarray(dth)),
            rho_prime=base_ph.rho_prime.replace(
                data=base_ph.rho_prime.data + jnp.asarray(drho))))

    def moisture(st):
        return _tracer_slots(model.to_physical(st) if spectral else st, slots)

    if spectral:
        def dyn(st):
            out = {k: getattr(st, k) for k in (
                "u_hat", "v_hat", "w_hat", "theta_prime_hat",
                "rho_prime_hat")}
            out["w"] = model.to_physical(st).w
            return out
    else:
        def dyn(st):
            return {"u": st.u, "v": st.v, "w": st.w,
                    "theta_prime": st.theta_prime, "rho_prime": st.rho_prime}

    return measure(
        name, model=model, dry_model=dry_model, base=to_state(base_ph),
        dry_base=to_state(rest), dt=0.5, add_moisture=add,
        dry_equivalent=dry_eq, dynamics=dyn,
        response_fields={leg: ("w",) for leg in LEG_KINDS}, condensate=cond,
        moisture=moisture,
        water_mass=lambda st: float(compute_total_water_mass_plane(
            model.to_physical(st) if spectral else st, hc, grid,
            tuple(range(len(slots))))),
        convention="anelastic_buoyancy", variant=f"16x4x16 {layout}",
        notes=("rest state; non-negative x-and-y-structured anomaly; "
               "moist_buoyancy=True vs the dry configuration "
               "(moist_buoyancy=False, no tracer slots); slots "
               "[q_v, q_c, q_r, q_i, q_s, q_g, q_h]"))


def probe_moist_nh_plane(*, cfg=None, dry_cfg=None, layout="bulk"):
    return _plane_moist("moist_nh_plane", spectral=False, cfg=cfg,
                        dry_cfg=dry_cfg, layout=layout)


def probe_moist_nh_plane_spectral(*, cfg=None, dry_cfg=None, layout="bulk"):
    return _plane_moist("moist_nh_plane_spectral", spectral=True, cfg=cfg,
                        dry_cfg=dry_cfg, layout=layout)


MOIST_PROBES: dict[str, Callable[[], MoistProbeResult]] = {
    "moist_pe_spectral": probe_moist_pe_spectral,
    "moist_pe_speedy": probe_moist_pe_speedy,
    "moist_pe_latlon": probe_moist_pe_latlon,
    "moist_pe_mpas": probe_moist_pe_mpas,
    "moist_pe_cubed_sphere": probe_moist_pe_cubed_sphere,
    "moist_nh_cubed_sphere": probe_moist_nh_cubed_sphere,
    "moist_nh_spectral": probe_moist_nh_spectral,
    "moist_nh_mpas": probe_moist_nh_mpas,
    "moist_nh_icon": probe_moist_nh_icon,
    "moist_nh_plane": probe_moist_nh_plane,
    "moist_nh_plane_spectral": probe_moist_nh_plane_spectral,
}


def run_moist_probe(name: str) -> MoistProbeResult:
    """Run one probe; an exception becomes an ``ERROR`` result."""
    t0 = time.time()
    try:
        r = MOIST_PROBES[name]()
        if r.name != name:
            raise RuntimeError(f"probe {name!r} reported name {r.name!r}")
        return r
    except Exception:  # noqa: BLE001 -- reported, fails the gate
        tb = traceback.format_exc().strip().splitlines()[-1]
        return MoistProbeResult(name=name, solver="?", variant="?",
                                wall=time.time() - t0,
                                x64=bool(jax.config.jax_enable_x64),
                                status="ERROR", notes=tb[:400])


if __name__ == "__main__":       # pragma: no cover -- CLI convenience
    import json
    import sys
    for nm in (sys.argv[1:] or list(MOIST_PROBES)):
        res = run_moist_probe(nm)
        print(json.dumps(res.as_dict(), default=str), flush=True)
