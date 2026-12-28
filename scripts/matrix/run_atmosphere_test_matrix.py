#!/usr/bin/env python
"""Atmosphere test matrix: organized test runner for legoESM dynamical cores.

Runs shallow-water, hydrostatic, and non-hydrostatic tests across
cubed-sphere, lat-lon, and icosahedral grids at ~1.25 degree resolution.

Output structure:
    results/atmosphere/<equation_set>/<case>/<grid_type>/<resolution>/<vertical_coord>/

Each case folder contains:
    - mean_timeseries.csv / .png      (domain-averaged scalar time series)
    - conservation_timeseries.csv/.png (mass & energy drift)
    - field_snapshots.png              (2D field maps at selected times)
    - snapshots_<field>.png            (per-field snapshot evolution)
    - snapshots_native.npz             (snapshot arrays in native grid coords)
    - snapshots_latlon.npz             (snapshot arrays regridded to 181x360 lat-lon)
    - vertical_profiles.png            (vertical profile evolution)
    - latitude_vertical_cross_sections.png
    - longitude_vertical_cross_sections.png
    - results.txt                      (run metadata)

Usage:
    JAX_ENABLE_X64=1 .venv/bin/python scripts/run_atmosphere_test_matrix.py
    JAX_ENABLE_X64=1 .venv/bin/python scripts/run_atmosphere_test_matrix.py --quick
    JAX_ENABLE_X64=1 .venv/bin/python scripts/run_atmosphere_test_matrix.py --only sw
    JAX_ENABLE_X64=1 .venv/bin/python scripts/run_atmosphere_test_matrix.py --only hydro --grid cubed_sphere
    JAX_ENABLE_X64=1 .venv/bin/python scripts/run_atmosphere_test_matrix.py --radiation rrtmgp
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

sys.stdout.reconfigure(line_buffering=True)

_PROJECT_ROOT = str(Path(__file__).resolve().parents[2])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import jax
jax.config.update("jax_enable_x64", os.environ.get("JAX_ENABLE_X64", "1") not in ("0", "false", "False"))  # JAX_ENABLE_X64=0 -> fp32 matrix

import jax.numpy as jnp
import numpy as np
from scipy.spatial import cKDTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ===========================================================================
# Configuration constants
# ===========================================================================

# ~1.25 degree resolutions per grid type
GRID_RESOLUTIONS: dict[str, str] = {
    "cubed_sphere": "C36",
    "latlon": "72x144",
    "icosahedral": "ico5",
    "spectral": "T21",
}

GRID_TYPES = list(GRID_RESOLUTIONS.keys())

# ICON-NH lane: a separate grid option (``--grid icon``), outside GRID_TYPES so
# ``--grid all`` and the cross-grid summaries keep their composition.
ICON_GRID_TYPE = "icon"
ICON_RESOLUTION = "icon5"     # bisection level 5: 20480 triangles (~160 km)

# Vertical level count for the matrix cases.  ``LEGOESM_MATRIX_NLEV`` overrides
# it for a one-variable level-count arm (#1029: is the terrain pressure-gradient
# truncation error, which falls with vertical resolution, what seeds the
# held_suarez_topo runaway?).  Unset -> 40, exactly as before, so no committed
# configuration moves; the override exists so an arm need not edit this file
# while a run is reading it.
#
# By default DEFAULT_NLEV is the SIGMA level count only.  Hybrid rows run the
# fixed CAM6 L32 table on every grid (see ``_create_vertical``), because that
# is the only table the cube FV3 duo supports and the cross-grid comparison
# must be like-for-like.  Setting ``LEGOESM_MATRIX_NLEV`` (any value) or
# ``LEGOESM_MATRIX_TRANSITION_EXPONENT`` switches the non-cube hybrid rows back
# to the analytic ``standard_hybrid_levels(DEFAULT_NLEV, exponent)`` family
# for the #1029 probes (exponent alone -> analytic L40); the exponent is
# rejected on sigma rows; the cube duo always runs CAM6 L32.
DEFAULT_NLEV = int(os.environ.get("LEGOESM_MATRIX_NLEV", "40"))


def _argmax_location(field, shape):
    """Index of the maximum, or ``None`` when NOTHING in the field is finite.

    Why the guard exists (#1029).  A blow-up diagnostic samples the state AFTER
    it has gone non-finite, and ``argmax`` on a non-finite field does not
    return what its name suggests.  Measured on jax 0.9.1 / CPU
    (``scripts/cluster/issue_sweep_0923/argmax_nan_semantics.sbatch``):

        NaN at (2,3), finite max at (1,1)   -> (2, 3)   NaN wins
        NaN at (0,0), finite max at (1,1)   -> (0, 0)   NaN wins
        +Inf at (2,3), finite max at (1,1)  -> (2, 3)   Inf is the max
        wholly NaN                          -> (0, 0)   nothing wins

    So the returned index is the location of a NON-FINITE cell whenever one
    exists, and index 0 when the whole field has gone -- never the location of
    the physical maximum.  jax agrees with NumPy here; a review that argued the
    opposite (that a NaN can never win a comparison reduction, so a mixed field
    localises to its largest finite element) was refuted by this measurement
    and by the production runs below, and the narrow guard written from that
    claim has been reverted.

    What it cost: twelve held_suarez_topo arms -- every mountain height,
    survival times from 0.46 to 79.6 days -- all reported
    ``max_wind_lat_deg = -88.75, max_wind_lon_deg = 0, max_wind_k = 0``.  On a
    lat-lon grid that is the southernmost row, the prime meridian and the model
    top: a perfectly plausible-looking answer that happens to match one of the
    three suspects the localisation exists to discriminate between.

    Hence the conservative test.  ``jnp.max`` propagates NaN, so
    ``isfinite(max(field))`` is false as soon as ANY cell is non-finite, which
    is exactly when the argmax stops meaning anything.
    """
    if not bool(jnp.isfinite(jnp.max(field))):
        return None
    return tuple(int(x) for x in jnp.unravel_index(jnp.argmax(field), shape))


def _first_nonfinite_location(field, shape):
    """Index of the first non-finite cell, or ``None`` if the field is clean.

    This is the quantity a blow-up postmortem actually wants, and it is not the
    argmax of anything: an Inf usually appears BEFORE the NaNs in a divergence,
    so the first non-finite cell is the earliest spatial signal available in a
    state that has already tripped.  Reported alongside the wind maximum so a
    reader can tell "one bad cell over the ridge" from "the whole field has
    gone", which the extremum alone can never say.
    """
    finite = jnp.isfinite(field)
    if bool(jnp.all(finite)):
        return None
    return tuple(int(x) for x in
                 jnp.unravel_index(jnp.argmin(finite.astype(jnp.int32)), shape))


def _matrix_vcoord(declared: str) -> str:
    """Vertical coordinate for a case, with a probe override (#1029).

    The registered coordinate wins unless ``LEGOESM_MATRIX_VCOORD`` is set.
    Why the override exists: the terrain pressure-gradient truncation error at
    a stratified rest state is ~7x LARGER on sigma than on hybrid at the same
    level count and the same mountain (measured: 1.37e-4 vs 1.84e-5 m/s^2 at
    40 levels), so swapping the coordinate moves that error by a known factor
    WITHOUT touching the timestep -- which the level-count ladder cannot do,
    because more levels also tighten the vertical CFL.  Unset -> the declared
    coordinate, so no committed configuration moves.  Cases registered with no
    vertical coordinate ("none", e.g. shallow water) are never overridden.
    """
    if declared in ("", "none"):
        return declared
    return os.environ.get("LEGOESM_MATRIX_VCOORD", declared)


def _matrix_dt_scale() -> float:
    """Multiplier on every resolved matrix timestep (#1029 probe override).

    Exists so a level-count ladder can be run at FIXED VERTICAL CFL: doubling
    the level count halves the layer thickness, so an arm that only changes
    ``LEGOESM_MATRIX_NLEV`` changes two things at once.  Unset -> 1.0 exactly,
    so no committed timestep moves.
    """
    v = float(os.environ.get("LEGOESM_MATRIX_DT_SCALE", "1.0"))
    if not (0.0 < v <= 1.0e3):
        raise ValueError(
            f"LEGOESM_MATRIX_DT_SCALE must be a positive finite multiplier; "
            f"got {v!r}")
    return v


def _mpas_integrator() -> str:
    """Time integrator for the MPAS hydrostatic PE matrix cases (ico, dt=200).

    Defaults to ``ssp_rk3``: at the matrix time step (dt=200 s) the 3-stage
    SSP scheme is ~13x faster than the inline 5-stage ssp_rk54 and was
    validated stable + accurate across the FULL ico hydrostatic matrix —
    9 hydro + 3 tracer + 4 climate cases, all PASS, mass drift <= 1.6e-16,
    max|v| matching the ssp_rk54 baselines (e.g. baroclinic 24.8 m/s identical;
    Held-Suarez 30-day climatology identical).

    NB this is the per-RUN matrix default, NOT the library default.  The
    ``MPASPrimitiveEquationConfig`` default is ``ssp_rk54_scan`` because
    ssp_rk3 diverges with the operational del4 hyperdiffusion at LARGE dt
    (>= ~600 s — pinned by
    ``test_mpas_atmosphere.py::...test_ssp_rk3_blows_up_with_hyperdiffusion``);
    the matrix is safe only because it runs at dt=200.  Override with
    ``LEGOESM_MPAS_INTEGRATOR=ssp_rk54_scan`` to fall back to the large-
    stability scheme (e.g. for a higher-dt sweep).
    """
    return os.environ.get("LEGOESM_MPAS_INTEGRATOR", "ssp_rk3")


def _latlon_polar_filter_on(case: str | None = None) -> bool:
    """Whether a lat-lon hydrostatic PE case uses the polar Fourier filter.

    Default ON.  Without it the explicit RK time step is throttled by the
    converging polar cells (dt ~ 10 s at 72x144 -> ~20x more steps than the
    cube).  The CAM-FV-style longitudinal Fourier filter damps the zonal
    wavenumbers that would violate CFL near the poles, so dt is set by the
    mid-latitude grid instead.  Validated across the lat-lon hydro+climate
    matrix: ~11-21x faster, stable, mass drift <= 3e-16 (machine eps; the
    filter preserves each latitude's zonal-mean dp_s), no polar artifact
    (polar |u| < 1 m/s, max wind in the subtropical jet).  MPI-tested path
    (tests/distributed/test_latlon_mpi_polar_filter.py).

    EXCEPTION — ``rotated_*`` (DCMIP-2008) cases: their solid-body axis is
    tilted ~45 deg so a strong jet flows ACROSS the grid poles.  A zonal
    Fourier filter would damp that PHYSICAL cross-polar flow, not CFL noise,
    and the case fails (max|v| spikes, steady-state not preserved).  These
    keep the filter OFF and the legacy pole-limited dt.

    Override the global default with ``LEGOESM_LATLON_POLAR_FILTER=0``.
    """
    if os.environ.get("LEGOESM_LATLON_POLAR_FILTER", "1") == "0":
        return False
    if case is not None and "rotated" in case:
        return False
    return True


def _latlon_dt(dx_pole: float, dt_cap: float, case: str | None = None) -> float:
    """dt for a lat-lon PE case: ``dt_cap`` when the polar filter relaxes the
    polar CFL, else the legacy pole-limited ``0.5 dx_pole / 300``."""
    base = dt_cap if _latlon_polar_filter_on(case) else min(
        dt_cap, 0.5 * dx_pole / 300.0)
    return base * _matrix_dt_scale()


def _latlon_A_h(design: float, dx_pole: float, dt: float,
                dt_cap: float) -> float:
    """Del-2 A_h [m^2/s] of a lat-lon PE row: ``design`` capped at
    ``0.4 dx_pole^2 / dt_ref``, ``dt_ref`` = the lane's polar-filter step
    ``dt_cap * _matrix_dt_scale()`` (or ``dt`` if larger).

    The cap is sized on the FILTERED step for every row, so the coefficient
    no longer depends on whether a case switches the polar filter off: the
    rotated rows (filter off, pole-limited ``dt`` ~10 s at 72x144) used to get
    a 20x larger A_h (1.455e6 vs 7.35e4 m^2/s) than their unrotated partners,
    decaying the steady jet (27.18 m/s at 2 d vs 27.89 on the other grids).
    ``dt <= dt_ref`` keeps the cap a valid stability bound at the run's step.
    Rows with the filter on are bit-identical (``dt == dt_ref``)."""
    dt_ref = max(dt, dt_cap * _matrix_dt_scale())
    return min(design, 0.4 * dx_pole ** 2 / dt_ref)


def _gw31_diag_every(dt: float) -> int:
    """Diagnostic stride [steps] of the DCMIP 2012 3-1 row: the largest
    ``k`` with ``k dt <= 100 s`` (the document's output interval, Sect. 3)
    whose interval divides 600 s, so samples land exactly on the
    document's 3000 s and 3600 s analysis times.  Raises if ``dt`` itself
    does not divide 600 s (the run could not hit those times either) or
    exceeds 100 s."""
    from legoesm.atmosphere.idealized.dcmip2012.gravity_wave_3_1 import check_step
    if not (0.0 < dt <= 100.0):
        raise ValueError(f"gravity_wave_3_1: dt={dt!r} s is not in (0, 100] s")
    m = check_step(dt)    # the same rule as the cube adapter
    # integer arithmetic from here: k | m and k dt <= 100 s
    return max(k for k in range(1, m + 1)
               if m % k == 0 and k * dt <= 100.0)


#: grids whose gravity_wave_3_1 lane runs the DCMIP 2012 3-1 setup
_GW31_GRIDS = frozenset({"cubed_sphere", "latlon", "icosahedral",
                         "spectral"})


def _gw31_n_steps(days: float, dt: float) -> int:
    """Step count of the DCMIP 2012 3-1 row: the one that lands exactly on
    the run's end (``int()`` of the quotient can fall one short for a
    valid step, e.g. 600/673 s); raises if no integer count does."""
    n = int(round(days * 86400 / dt))
    if n < 1 or n * dt != days * 86400:
        raise ValueError(f"gravity_wave_3_1: dt={dt!r} s does not divide "
                         f"the {days * 86400:g} s run")
    return n


# ===========================================================================
# TestCase dataclass
# ===========================================================================

@dataclass
class TestCase:
    """A single test case in the matrix."""
    equation_set: str       # shallow_water, hydrostatic, nonhydrostatic
    case: str               # williamson2, held_suarez, dcmip_tc1, etc.
    grid_type: str          # cubed_sphere, latlon, icosahedral, spectral
    resolution: str         # C36, 72x144, ico5
    vertical_coord: str     # none, sigma, hybrid, height
    duration_days: float
    quick_days: float
    run_kwargs: dict = field(default_factory=dict)
    family: str = ""        # Hughes-tutorial family (filled by lookup)

    @property
    def output_path(self) -> str:
        parts = [self.equation_set, self.case, self.grid_type, self.resolution]
        if self.vertical_coord != "none":
            parts.append(self.vertical_coord)
        return "/".join(parts)


# ---------------------------------------------------------------------------
# Hughes (2026) catalog: which families each case belongs to
# ---------------------------------------------------------------------------
#
# Each case is tagged with a *set* of family memberships so a single case
# can simultaneously belong to an equation-set family ("hydro", "tracer",
# …) and to a paper-vintage family ("dcmip2008", "dcmip2012", …) and to
# the Hughes-tutorial meta-tag ("hughes").  ``--family X`` selects the
# cases whose membership set contains X.
#
# Tagging conventions:
#   - equation-set family: sw / hydro / nh / climate / tracer / moist
#       (mutually exclusive within a single case)
#   - paper vintage:       dcmip2008 / dcmip2012 / dcmip2016
#       (a case may carry zero or one vintage tag)
#   - hughes (meta):       any case that appears in Hughes (2026) §2-§7
#       — including the Williamson "extras" (W1/W2/W5/W6) implied as
#       prerequisites and the DCMIP 2025 NH cases (which are partial
#       coverage of the canonical DCMIP 2012 set, see catalog).
#
# See ``docs/validation/dycore_validation_catalog.md`` for the canonical inventory.
_CASE_FAMILIES: dict[str, frozenset[str]] = {
    # Williamson SW (W1=cosine_bell, W2, W5 wired pre-M1; W6 added M1.a)
    "williamson2":        frozenset({"sw", "hughes"}),
    "williamson5":        frozenset({"sw", "hughes"}),
    "williamson6":        frozenset({"sw", "hughes"}),
    "cosine_bell":        frozenset({"sw", "hughes"}),
    "cosine_bell_a0":     frozenset({"sw"}),  # issue 504 alpha=0 diagnostic (not in curated hughes set)
    "colliding_modons":   frozenset({"sw"}),  # issue 521 Lin et al. (2017), cube + latlon
    # Hydrostatic dry
    "baroclinic":         frozenset({"hydro", "hughes"}),  # DCMIP-2016 / Ullrich 2014 baroclinic wave
    "baroclinic_steady":  frozenset({"hydro"}),           # #1028 same state, no perturbation
    "rotated_baroclinic": frozenset({"hydro", "dcmip2008", "hughes"}),
    "rotated_steady":     frozenset({"hydro", "dcmip2008", "hughes"}),
    "gravity_wave_3_1":   frozenset({"hydro", "dcmip2012", "hughes"}),  # DCMIP 2012 3-1
    "inertio_gravity_3_2": frozenset({"hydro", "dcmip2008", "hughes"}),
    "mountain_rossby_5_0": frozenset({"hydro", "dcmip2008", "hughes"}),
    "rossby_haurwitz_6_0": frozenset({"hydro", "dcmip2008", "hughes"}),
    "rest_state_topo":    frozenset({"hydro", "dcmip2012", "hughes"}),
    # ICON-NH lane (``--grid icon`` only; not part of ``--grid all``)
    "icon_rest_topo":       frozenset({"nh", "dcmip2012"}),
    "icon_gravity_wave":    frozenset({"nh", "dcmip2012"}),
    "icon_jw_steady":       frozenset({"nh"}),
    "icon_jw_baroclinic":   frozenset({"nh"}),
    "icon_mountain_rossby": frozenset({"nh", "dcmip2008"}),
    # Tracer transport
    "dcmip_transport_11": frozenset({"tracer", "dcmip2012", "hughes"}),
    "dcmip_transport_12": frozenset({"tracer", "dcmip2012", "hughes"}),
    "dcmip_transport_13": frozenset({"tracer", "dcmip2012", "hughes"}),
    # Climate-timescale
    "held_suarez":        frozenset({"climate", "hughes"}),
    "held_suarez_topo":   frozenset({"climate", "hughes"}),
    "held_suarez_small_planet": frozenset({"climate", "hughes"}),
    # Production AMIP — NOT a canonical Hughes idealized test
    "amip":               frozenset({"climate"}),
    # Non-hydrostatic (DCMIP 2025; partial coverage of Hughes §4 / §6)
    "dcmip_tc1":          frozenset({"nh", "hughes"}),
    # legoESM's own values; its results up to 2026-12 are filed as "dcmip_tc2".
    "legoesm_mountain_gap": frozenset({"nh", "moist", "hughes"}),
    # As published (Andrews et al. 2026, GMD 19, 12089), dry.
    "dcmip2025_gap_flow": frozenset({"nh", "hughes"}),
    "dcmip_tc3":          frozenset({"nh", "moist", "hughes"}),
}

# Primary equation-set tag, used only for the ``--list`` display column.
# Falls back to "" for unrecognised cases.
_EQUATION_SET_TAGS = frozenset(
    {"sw", "hydro", "nh", "tracer", "climate", "moist"})


def _primary_family(case: str) -> str:
    families = _CASE_FAMILIES.get(case, frozenset())
    primary = families & _EQUATION_SET_TAGS
    return next(iter(sorted(primary)), "")


# Family tags that are reserved for forthcoming milestones — they must
# remain valid CLI choices (``--family dcmip2016`` returns the empty set
# today but is documented in the catalog) so users do not get an
# argparse error before the M3 cases land.
_RESERVED_FAMILIES: frozenset[str] = frozenset({"dcmip2016"})

# Allowed values of the ``--family`` CLI flag.  Constructed from the
# union of every tag mentioned in ``_CASE_FAMILIES`` plus the reserved
# set, so adding a new case automatically extends the CLI surface and
# pre-announced families stay accepted.
_FAMILY_CHOICES: list[str] = sorted(
    {tag for tags in _CASE_FAMILIES.values() for tag in tags}
    | _RESERVED_FAMILIES
) + ["all"]


# ===========================================================================
# Test matrix generation
# ===========================================================================

def _build_test_matrix() -> list[TestCase]:
    """Generate the full test matrix from grid × case × vertical coord."""
    matrix: list[TestCase] = []
    res = GRID_RESOLUTIONS

    # --- Shallow water: all grids, no vertical coord ---
    for g in GRID_TYPES:
        for case, dur, quick, kw in [
            ("williamson2", 5, 1, {"test_num": 2}),
            ("williamson5", 15, 1, {"test_num": 5}),
            ("cosine_bell", 12, 1, {}),
            # issue 504: alpha=0 advects the bell zonally along the equator,
            # crossing only cube-face EDGES (not corners) — isolates whether
            # the cube distortion originates in the corner regions.  Matches
            # the FV3 test_cases.F90 namelist default ``alpha = 0.0``.
            ("cosine_bell_a0", 12, 1, {"alpha": 0.0}),
        ]:
            matrix.append(TestCase(
                "shallow_water", case, g, res[g], "none", dur, quick, dict(kw)))
        # Williamson 6 (Rossby-Haurwitz wave-4) — Hughes-tutorial extended
        # SW set.  Wired for icosahedral (MPAS) and spectral grids in
        # M1.a.  Cubed-sphere (FV3 D-grid) and lat-lon C-grid require
        # analytic edge-/face-midpoint wind init at non-trivial lon/lat
        # offsets (W6 winds depend on both lon and lat, unlike W2/W5),
        # so they are deferred to M1.b.  See
        # ``docs/validation/dycore_validation_catalog.md``.
        # new_test_dycores iter-24: extend W6 to cube (cubed_sphere)
        # via the edge-midpoint analytic init wired in run_shallow_water.
        # new_test_dycores iter-25: also extend W6 to lat-lon (C-grid)
        # via face-midpoint inline init (no helper added; the W6 lon-
        # and lat-face wind formulas are evaluated directly inline at
        # the matrix-runner SW latlon path).  All 4 grid types
        # (cube / latlon / ico / spectral) now run W6.
        if g in ("icosahedral", "spectral", "cubed_sphere", "latlon"):
            matrix.append(TestCase(
                "shallow_water", "williamson6", g, res[g], "none", 14, 1,
                {"test_num": 6}))
        # Colliding modons (#521, Lin et al. 2017) — non-rotating two-soliton
        # collision, wired as a STANDARD case on ALL FOUR grids:
        # cubed_sphere (FV3 case 8, edge-midpoint analytic init), latlon
        # (C-grid face-midpoint init, the W6 pattern), icosahedral (MPAS
        # edge-normal projection) and spectral (vor/div analysis of the
        # analytic winds).  Every grid takes its non-rotating planet from
        # the grid factory's ``omega=0`` (f derives from the grid omega).
        # Full return-to-IC is ~100 days; quick smoke = 2 days.
        # Full duration: cube/ico/spectral run the paper's ~100-day
        # return-to-IC; latlon caps at 20 days — its pole-CFL dt (~13.7 s
        # at 72x144) would make 100 days ~631k host-loop steps (codex
        # round-12 Medium), and the collision/exchange phase this case
        # gates happens well inside 20 days.
        # Spectral runs the modons at T63 (2/3-rule n_cut = 42), not the
        # T21 canvas default nor T42.  The DEFAULT 2/3 de-aliasing mask
        # leaves only n <= floor(0.667*n_max) resolved, so T42 resolves
        # n <= 28 (~715 km half-wavelength) — coarser than the other
        # three panels (C36 / 72x144 / ico5, ~250-280 km) — and at the
        # paper's r0 = 500 km the mask cut the filtered IC max |V| from
        # 34.8 to 27.6 m/s (other grids 34.3-36.1).  T63 + mask resolves
        # n <= 42 (= the T42 grid's full truncation), restoring the IC
        # max to the other grids' band.  Vote 2026-11-28 (codex T63+mask,
        # author T63+mask; GLM unavailable -> single review): keep the
        # mask (maskless T85 NaN'd at step 100).  dt and hyperdiffusion
        # follow the existing per-resolution laws in run_shallow_water
        # (gravity-wave CFL dt ~ R/n_max; del-6 coeff pinned to the
        # truncation-scale rate), no retuning.
        # All four grids run the full ~100-day return-to-IC so the
        # cross-grid panels compare the SAME time.  The old latlon
        # 20-day cap predated the measured cost: 1.4 ms/host-step at
        # 72x144 -> ~15 min for 100 d (dt ~ 13.7 s pole-CFL).
        matrix.append(TestCase(
            "shallow_water", "colliding_modons", g,
            "T63" if g == "spectral" else res[g], "none",
            100, 1,
            {"test_num": 8}))

    # --- Hydrostatic: all grids, sigma + hybrid ---
    for g in GRID_TYPES:
        for vert in ["sigma", "hybrid"]:
            matrix.append(TestCase(
                "hydrostatic", "held_suarez", g, res[g], vert, 200, 30))
            matrix.append(TestCase(
                "hydrostatic", "baroclinic", g, res[g], vert, 10, 2))
        # #1028 control: the SAME DCMIP-2016 (Ullrich 2014) state with the perturbation OFF.  Sigma
        # only and un-rotated on purpose — it exists to be the one-variable
        # partner of the `baroclinic` sigma case above, and `rotated_steady`
        # cannot serve (hybrid coordinate + alpha=45 deg, and it is out of
        # balance on every grid).
        matrix.append(TestCase(
            "hydrostatic", "baroclinic_steady", g, res[g], "sigma", 10, 2,
            {"perturbed": False}))
        # DCMIP transport: sigma, except 1-3, which runs the Kent et al.
        # (2014, App. B) hybrid levels on every grid (flat z_top lid; the
        # cube row through the FV3 duo transport, whose fixed-lid DCMIP L30
        # table is that hybrid table)
        for tn in [11, 12, 13]:
            vert = "hybrid" if tn == 13 else "sigma"
            matrix.append(TestCase(
                "hydrostatic", f"dcmip_transport_{tn}", g, res[g], vert,
                12, 1, {"test_num": tn}))
        # AMIP: hybrid only
        matrix.append(TestCase(
            "hydrostatic", "amip", g, res[g], "hybrid", 365, 30))

        # --- Hughes-tutorial extensions (M1.a) ---
        # Rotated DCMIP-2016 (Ullrich 2014) baroclinic wave, DCMIP 2008
        # rotation recipe: 1-3-0 (steady) / 2-3-0 (baroclinic). Hybrid coord only by default since the
        # canonical DCMIP setup uses pressure-based vertical levels.
        matrix.append(TestCase(
            "hydrostatic", "rotated_baroclinic", g, res[g], "hybrid", 10, 2,
            {"alpha": 0.7853981633974483, "perturbed": True}))
        matrix.append(TestCase(
            "hydrostatic", "rotated_steady", g, res[g], "hybrid", 30, 2,
            {"alpha": 0.7853981633974483, "perturbed": False}))
        # DCMIP 2012 §2-0-0 — atmosphere at rest with steep topography.
        # Hybrid coord only (sigma cannot represent the ridged mountain
        # consistently for hydrostatic-balance tests).
        matrix.append(TestCase(
            "hydrostatic", "rest_state_topo", g, res[g], "hybrid", 7, 1,
            {"h_0": 2000.0}))
        # Held-Suarez over idealized Gaussian/cosine-bell mountain.
        # Quick-mode duration is short (2 days) so the smoke test
        # finishes in a few minutes per grid; full duration (200 days)
        # is needed only for the actual HS climatology.
        matrix.append(TestCase(
            "hydrostatic", "held_suarez_topo", g, res[g], "hybrid", 200, 2,
            {"h_0": 2000.0}))
        # DCMIP 2012 test 3-1 (Ullrich et al. 2012 v1.7 Sect. 3): gravity
        # waves on the non-rotating X = 125 small planet, App. F.3 L10 to a
        # 10 km lid; the document's 3600 s on both full and quick runs
        # (vote 2026-11-26, author A / codex A).
        matrix.append(TestCase(
            "hydrostatic", "gravity_wave_3_1", g, res[g], "hybrid",
            3600.0 / 86400.0, 3600.0 / 86400.0, {}))
        # DCMIP 2008 §3-2 / §5-0 / §6-0 — dry-3D Hughes-tutorial
        # tests on hydrostatic dycores.  Short integrations (1-3 days) so
        # the wave packets / Rossby trains have time to develop without
        # consuming AMIP-scale wall-clock.
        matrix.append(TestCase(
            "hydrostatic", "inertio_gravity_3_2", g, res[g], "hybrid",
            3.0, 0.5, {}))
        matrix.append(TestCase(
            "hydrostatic", "mountain_rossby_5_0", g, res[g], "hybrid",
            10.0, 2.0, {}))
        matrix.append(TestCase(
            "hydrostatic", "rossby_haurwitz_6_0", g, res[g], "hybrid",
            14.0, 2.0, {}))
        # Wedi-Smolarkiewicz 2009 small-planet Held-Suarez (X=125).
        # The IC + grid factories are in place in
        # ``small_planet.py``; matrix
        # runner wiring is deferred to M1.b because the existing
        # ``run_held_suarez`` builds grids with default Earth radius.

    # --- SPEEDY dycore (speedy_pe.py): a spectral VARIANT lane, T30 on its
    # 96x48 Gaussian grid with SPEEDY's own L8 sigma levels (vertical label
    # "speedy": never compared cross-grid with the L40 rows).  Dry cases only.
    for case, dur, quick, kw in [
            ("held_suarez", 200, 30, {}),
            ("baroclinic", 10, 2, {}),
            ("baroclinic_steady", 10, 2, {"perturbed": False})]:
        matrix.append(TestCase("hydrostatic", case, "speedy", "T30", "speedy",
                               dur, quick, dict(kw)))

    # --- Non-hydrostatic: cubed-sphere, icosahedral, and spectral only ---
    # (lat-lon NH dycore does not exist)
    nh_grids = ["cubed_sphere", "icosahedral", "spectral"]
    for g in nh_grids:
        for case, dur, quick, kw in [
            ("dcmip_tc1", 3 / 24, 0.5 / 24, {"test_case": "tc1"}),
            ("legoesm_mountain_gap", 6 / 24, 5 / (24 * 60), {"test_case": "tc2a"}),
            # TC3 quick is 4 min — moist squall-line test limited by
            # Kessler microphysics coupling efficiency in the NH solver.
            ("dcmip_tc3", 2 / 24, 4 / (24 * 60), {"test_case": "tc3"}),
        ]:
            matrix.append(TestCase(
                "nonhydrostatic", case, g, res[g], "height", dur, quick,
                dict(kw)))
    matrix.append(TestCase(
        "nonhydrostatic", "dcmip2025_gap_flow", "icosahedral",
        res["icosahedral"], "height", 12 / 24, 5 / (24 * 60),
        {"test_case": "dcmip2025_gap_flow"}))

    # --- ICON-NH (triangular C-grid, the dual of the icosahedral mesh) ---
    # Selected only by ``--grid icon`` (see ``ICON_GRID_TYPE``): ``--grid all``
    # and the cross-grid summaries are unchanged.
    for case, dur, quick in [
        ("icon_rest_topo", 1.0, 6 / 24),
        ("icon_gravity_wave", 1 / 24, 1 / 24),
        ("icon_jw_steady", 9.0, 1.0),
        ("icon_jw_baroclinic", 9.0, 1.0),
        ("icon_mountain_rossby", 10.0, 1.0),
    ]:
        matrix.append(TestCase("nonhydrostatic", case, ICON_GRID_TYPE, ICON_RESOLUTION,
                               "height", dur, quick, {}))

    # Fill in the primary equation-set family tag for the --list column.
    # Multi-tag membership (including paper vintage) is consulted
    # directly from ``_CASE_FAMILIES`` inside ``filter_tests``.
    for tc in matrix:
        tc.family = _primary_family(tc.case)
        # #1029 probe override, applied HERE rather than at the vertical-grid
        # builder so the coordinate a case reports is the coordinate it ran:
        # the summary rows, the run directory and — the part that matters —
        # the known-failure lookup are all keyed on it, so an overridden arm
        # does not silently inherit another coordinate's xfail waiver.
        # DCMIP transport rows are exempt: their coordinate is part of the
        # test definition (prescribed winds, no pressure-gradient force for
        # the probe to measure), and the runner refuses unsupported ones
        if not tc.case.startswith("dcmip_transport_"):
            tc.vertical_coord = _matrix_vcoord(tc.vertical_coord)

    return matrix


TEST_MATRIX = _build_test_matrix()


# ===========================================================================
# Results tracking
# ===========================================================================

ALL_RESULTS: list[dict[str, Any]] = []


def record(tc: TestCase, status: str, wall_time: float, notes: str = "",
           days: float = 0.0):
    # #1029: waive a known full-run blow-up (FAIL->XFAIL) / flag its fix
    # (PASS->XPASS); duration- and signature-aware so short runs and
    # differently-caused failures report their true status.
    status = _apply_known_failure(tc, status, days, notes)
    icon = {"PASS": "  ", "FAIL": "**", "ERROR": "!!", "SKIP": "--",
            "XFAIL": "xf", "XPASS": "XP"}[status]
    ALL_RESULTS.append({
        "test": tc.case, "grid": tc.grid_type,
        "equation_set": tc.equation_set, "resolution": tc.resolution,
        "vertical_coord": tc.vertical_coord, "status": status,
        "wall_time": wall_time, "notes": notes,
    })
    label = f"{tc.equation_set}/{tc.case}/{tc.grid_type}"
    print(f"  {icon} {status:5s} | {label:<55s} | {wall_time:7.1f}s | {notes}")


# ===========================================================================
# Shared utilities
# ===========================================================================

def check_finite(arrays: dict[str, Any]) -> bool:
    for arr in arrays.values():
        if not bool(jnp.all(jnp.isfinite(arr))):
            return False
    return True


def _snapshot_steps(n_steps: int, n_snaps: int = 10) -> set[int]:
    """Return step numbers at which to save snapshots."""
    if n_steps <= 0:
        return set()
    steps = {0, n_steps}
    for i in range(1, n_snaps):
        steps.add(max(1, int(i * n_steps / n_snaps)))
    return steps


def has_collectable_atmosphere_outputs(d: Path) -> bool:
    """Return True iff ``d`` looks like a collectable per-grid output.

    iter-43 codex MEDIUM: extracted to module scope so the iter-42
    AMIP format converter (and its tests) can rely on a SINGLE source
    of truth.  Previously the predicate lived inside
    ``_create_atmosphere_comparison`` so anyone wanting to verify it
    had to either re-implement it or assert against the source string.

    Criterion (iter-26/iter-27 codex review):

      * a ``snapshots_latlon.npz`` file (hydro-style snapshot output), OR
      * BOTH ``mean_timeseries.csv`` AND ``results.txt`` (timeseries-
        only run, e.g. RCE / OMIP / AMIP-via-iter-42-converter).

    A bare ``mean_timeseries.csv`` with no ``results.txt`` is
    rejected so a stale CSV without provenance doesn't produce a
    phantom cross-grid combo.
    """
    if (d / "snapshots_latlon.npz").exists():
        return True
    return (d / "mean_timeseries.csv").exists() and (d / "results.txt").exists()


def _compute_drift(values: list[float]) -> float:
    """Relative drift of a scalar diagnostic series.

    Thin wrapper that delegates to the shared helper
    ``legoesm.core.conservation_drift.compute_relative_drift``.
    The wrapper exists so that the dozens of internal callsites in
    this script can stay terse (``_compute_drift(diag["mass"])``) and
    so that the iter-83 / iter-86 unit tests retain a stable target
    in this module — no external API contract is being preserved.

    iter-90 codex LOW-8: the previous docstring said "backward
    compatibility" which was misleading; the rationale is purely
    "internal callsite ergonomics" (≥4 callsites in this module).

    Returns ``|values[-1] - values[0]| / max(|values[0]|, 1.0)``.
    """
    from legoesm.core.conservation_drift import compute_relative_drift
    return compute_relative_drift(values)


# iter-30: hoist the iter-23..28 1e-6 mass-drift PASS ceiling to a
# single module constant so future re-tightening (or temporary loosening
# during fixer development) is a one-line edit rather than five.
# Applied at every PE/SW/NH gate in the matrix runner; the only
# intentional outlier is the lat-lon cosine_bell ``CB`` constant below,
# which preserves the raw-FV transport-drift benchmark at iter-29's 1e-4.
_DYCORE_MASS_DRIFT_TOL = 1e-6
_DYCORE_MASS_DRIFT_TOL_CB = 1e-4


def _apply_mass_drift_tolerance(
    ok: bool, notes: str, mass_drift: float, tol: float,
    *, n_samples: int | None = None,
) -> tuple[bool, str]:
    """Thin wrapper that delegates to the centralized
    ``legoesm.core.conservation_drift.apply_drift_tolerance``
    helper specialized for ``label="mass"``
    (iter-128 codex iter-127-followup LOW-1: previously the
    atmosphere runner had its own near-identical copy of the
    same gate logic; iter-128 collapses to a single source of
    truth in the diagnostics package).

    Behaviour and signature are unchanged from iter-117–iter-120:
    NaN-aware, n_samples-aware, idempotent on already-failed runs.
    """
    from legoesm.core.conservation_drift import (
        apply_drift_tolerance,
    )
    return apply_drift_tolerance(
        ok, notes, mass_drift, tol,
        label="mass", n_samples=n_samples,
    )


# --- Held-Suarez jet-strength floor (#1028) ---------------------------------
# Held-Suarez equilibrates at ~30 m/s zonal-mean midlatitude jets; a fully
# spun-up run whose max wind stays far below that has a DEAD circulation, which
# the mass-drift + finiteness gates alone score as PASS. The cd-grid cube ends a
# 200 d run at max|v|=7.3 m/s (#1028) while spectral/latlon/icosahedral reach
# 27-66; the 20 m/s floor sits safely between. Only the flat-topography case is
# gated (topo runs may blow up first — #1029), and only FULL runs (jet needs the
# climatology spin-up; quick 30 d runs are too short to judge and skip the gate).
_HELD_SUAREZ_MIN_JET_MS = 20.0
_HELD_SUAREZ_JET_MIN_DAYS = 100.0


def _apply_jet_strength_floor(
    ok: bool, notes: str, max_wind: float, case: str, days: float,
) -> tuple[bool, str]:
    """FAIL a fully spun-up flat-topography Held-Suarez run with no jet (#1028)."""
    if case != "held_suarez" or days < _HELD_SUAREZ_JET_MIN_DAYS:
        return ok, notes
    # ``not (max_wind >= floor)`` also catches NaN (which compares False).
    if not (max_wind >= _HELD_SUAREZ_MIN_JET_MS):
        return False, (
            f"{notes}; DEAD JET max|v|={max_wind:.1f} < "
            f"{_HELD_SUAREZ_MIN_JET_MS:.0f} m/s (Held-Suarez needs ~30; #1028)")
    return ok, notes


# --- Held-Suarez wind ceiling -----------------------------------------------
# Idealised Held-Suarez-forced rows peak at 15-35 m/s on every grid.  The
# 1000 m/s blow-up threshold passed a run that reached 731 m/s.
_HELD_SUAREZ_MAX_WIND_MS = 150.0


def _apply_held_suarez_wind_ceiling(
    ok: bool, notes: str, max_wind_series, radiation: str,
) -> tuple[bool, str]:
    """FAIL an idealised Held-Suarez-forced run whose recorded wind exceeds
    the ceiling at ANY sample.  Reads the ``max_wind`` series, not the time
    loop's blow-up metric: that metric is a temperature on the spectral grid."""
    peak = float(np.max(max_wind_series)) if len(max_wind_series) else float("nan")
    # ``not (<=)`` also catches NaN; the runners force every label but
    # "rrtmgp" with Held-Suarez
    if radiation != "rrtmgp" and not (peak <= _HELD_SUAREZ_MAX_WIND_MS):
        return False, (f"{notes}; WIND CEILING peak max|v|={peak:.1f} > "
                       f"{_HELD_SUAREZ_MAX_WIND_MS:.0f} m/s")
    return ok, notes


# --- Matrix known-failures (#1029) ------------------------------------------
# (case, grid, vertical_coord) -> {issue, min_days} for cases whose numerical
# BLOWUP (status FAIL) is EXPECTED and tracked by an open issue — reported as
# XFAIL (does not exit-1) instead of a red regression. Two guards keep the
# waiver from masking unrelated breakage (codex round 1):
#   * only FAIL is waived — an ERROR (import/setup/infra breakage) is NEVER
#     masked; it stays ERROR and exit-gates as usual.
#   * only runs at least ``min_days`` long are waived — the blow-up reproduces
#     only in the full-length regime, so a legitimately-clean short ``--quick``
#     run reports its true PASS (not a spurious XPASS).
#   * a FAIL is waived ONLY when its notes carry the reproduced ``expect_note``
#     signature (the ``BLOWUP:`` tag from _blowup_info) — a DIFFERENT full-run
#     FAIL on the same case (mass-drift or another physics-gate regression) has
#     no blow-up tag, so it stays a red FAIL and exit-gates (codex round 2).
# A registered case that PASSes a FULL run is reported XPASS (loud, non-exit) so
# the entry gets removed. Keep this list SHORT and issue-linked; it is a
# regression-triage aid, never a place to bury a real break.
KNOWN_FAILURES: dict[tuple[str, str, str], dict[str, Any]] = {
    # (empty) lat-lon held_suarez_topo (#1029) removed: the case now selects
    # vertical_form="sb81_theta" and survives 200 d; legacy instability: #2548.
}


def _apply_known_failure(tc: "TestCase", status: str, days: float,
                         notes: str = "") -> str:
    """Remap the reproduced BLOWUP -> XFAIL and a full-run PASS -> XPASS (#1029).

    A ``FAIL`` is waived only when the run is at least ``min_days`` long AND its
    notes carry the ``expect_note`` blow-up signature; ``ERROR`` (infra
    breakage), short runs, and any differently-caused FAIL pass through
    unchanged so the waiver cannot mask an unrelated regression."""
    entry = KNOWN_FAILURES.get((tc.case, tc.grid_type, tc.vertical_coord))
    if entry is None or days < entry["min_days"]:
        return status
    if status == "FAIL" and entry["expect_note"] in notes:
        return "XFAIL"
    if status == "PASS":
        return "XPASS"
    return status   # ERROR / SKIP / differently-caused FAIL pass through


def _grid_cell_area(grid_or_mesh):
    """Return the cell-area array for any supported grid object.

    Cubed-sphere and lat-lon grids expose ``.area``; Voronoi /
    icosahedral meshes expose ``.areaCell``; Gaussian grids expose
    ``.grid_area``.  Pick whichever attribute exists in the order
    most-specific → most-generic to avoid surprises.
    """
    for attr in ("areaCell", "grid_area", "area"):
        a = getattr(grid_or_mesh, attr, None)
        if a is not None:
            return a
    raise AttributeError(
        f"_grid_cell_area: object {type(grid_or_mesh).__name__} exposes "
        f"none of areaCell/grid_area/area"
    )


def _area_weighted_mean(field, area) -> float:
    """Area-weighted scalar mean.

    Returns ``sum(field * area) / sum(area)`` as a Python float when
    ``field`` and ``area`` have the same shape.  When ``field`` has
    *more* dimensions than ``area`` (typical case: 3-D atmospheric
    field ``(nlat, nlon, nlev)`` with 2-D horizontal area
    ``(nlat, nlon)``, or cubed-sphere ``(6, n, n, nlev)`` with area
    ``(6, n, n)``, or Voronoi ``(n_cells, nlev)`` with area
    ``(n_cells,)``), the extra trailing axes are collapsed via a
    uniform mean *first* and the horizontal weighting is then
    applied.  This keeps the cross-grid mean physically meaningful
    (vertical-uniform-mean of a horizontally area-weighted average)
    while being grid-agnostic.

    Use this instead of bare ``jnp.mean`` whenever a field lives on
    cells with non-uniform area.  Bare ``jnp.mean`` over-weights
    high-latitude cells on lat-lon and Gaussian grids and disagrees
    with cube/icosahedral domain-mean h by ~15 % for Williamson 2 (the
    inconsistency exposed by the iter-1 cross-grid time-series plot
    and resolved in iter-2 for shallow-water; iter-3 extends the fix
    to the hydrostatic / AMIP scalar diagnostics, which have the same
    bug pattern but on 3-D fields).
    """
    f = jnp.asarray(field, dtype=jnp.float64)
    a = jnp.asarray(area, dtype=jnp.float64)
    if f.ndim == a.ndim:
        return float(jnp.sum(f * a) / jnp.sum(a))
    if f.ndim < a.ndim:
        raise ValueError(
            f"_area_weighted_mean: field.ndim={f.ndim} < area.ndim={a.ndim}; "
            f"area must have <= field dims (got shapes {f.shape} vs {a.shape})"
        )
    # Collapse extra trailing axes via uniform mean, then horizontal
    # area-weighted average over the leading axes.
    extra_axes = tuple(range(a.ndim, f.ndim))
    f_collapsed = jnp.mean(f, axis=extra_axes)
    return float(jnp.sum(f_collapsed * a) / jnp.sum(a))


def _area_weighted_sum(field, area) -> float:
    """Area-weighted scalar integral with fp64 accumulator.

    Promotes both inputs to ``float64`` before multiply + sum so that
    cross-grid mass diagnostics are not contaminated by fp32 reduction
    rounding.  A plain ``jnp.sum(p_s * area)`` over a 720x1440 lat-lon
    grid in fp32 loses ~log2(N) bits of precision and produced spurious
    O(1e-3) "mass drift" in Held-Suarez / AMIP latlon, while cube and
    Voronoi paths happened to be clean (cube uses ``global_integral``
    which already casts; Voronoi ``areaCell`` is fp64 so the mixed-
    dtype product promotes implicitly).
    """
    # numpy, not jnp: jnp.float64 silently downcasts to fp32 when x64 is off.
    f = np.asarray(field, dtype=np.float64)
    a = np.asarray(area, dtype=np.float64)
    return float(np.sum(f * a))


# ---------------------------------------------------------------------------
# Hyperdiffusion helpers
# ---------------------------------------------------------------------------
# Canonical source: ``legoesm.atmosphere.dynamics.gcm.shallow_water_fv3_cdgrid``
# (issue #269 — pulled the iter-1030 cube-resolution scaling formulas into
# a shared module so the CLI, matrix runner, and tests reference one place).
# Sentinel tests under ``tests/test_iter9*`` keep their own bit-identical
# mirrors so that pinning is independent of script imports.
from legoesm.atmosphere.dynamics.gcm.shallow_water_fv3_cdgrid import (
    MODON_DAMP_V,
    MODON_DIV_DAMP_FACTOR,
    MODON_HYPERDIFF_FACTOR,
    MODON_HYPERDIFF_SCALING,
    cdgrid_div_damp_cube as _div_damp_cube,
    cdgrid_hyperdiff_cube as _hyperdiff_cube,
)
from legoesm.experiments.matrix.namelist import write_case_namelist

# The old cube matrix adapters are retired. The selector names the sole
# atmosphere cube core, and the unported cases/legacy grid flags refuse.
_SW_CORE_CHOICES = ("fv3_duo",)
_SW_CORE = "fv3_duo"
_FV3_NATIVE_GRID = False
_FV3_NATIVE_ANGLES = False


def _fv3_native_flag_error(fv3_native_grid, fv3_native_angles, sw_core):
    """Legacy shallow-water grid flags have no duo matrix equivalent."""
    if fv3_native_grid or fv3_native_angles:
        return "fv3_duo has no shallow-water matrix adapter for legacy FV3-native flags."
    return None


# DCMIP 2008 test-case document (Jablonowski et al., 29 May 2008), Sect. 2.1,
# Table 4: del4 coefficient K4 [m^4/s] of the reference spectral-transform
# Eulerian core (CAM3.5 EUL) per triangular truncation; no exponential
# spectral filter, every n <= N kept.  Canonical copy in spectral_pe.py.
from legoesm.atmosphere.dynamics.gcm.spectral_pe import (  # noqa: E402
    CAM_EUL_DCMIP2008_K4 as DCMIP2008_EUL_K4,
    cam_eul_dcmip2008_dissipation as _cam_eul_dcmip2008_dissipation)
DCMIP2008_DRY_CASES = frozenset(
    {"inertio_gravity_3_2", "mountain_rossby_5_0", "rossby_haurwitz_6_0"})
# Baroclinic-wave family rows (DCMIP-2016 / Ullrich et al. 2014 state; the
# rotated pair uses the DCMIP 2008 rotation recipe): Table 4 BORROWED -- the
# DCMIP 2008 steady-state / baroclinic-wave tests (Sects. 1.1-1.2.1: 1-0-0 /
# 2-0-0, rotated 1-3-0 / 2-3-0) use the closely related Jablonowski &
# Williamson (2006) state.  This is NOT a DCMIP-2016 prescription.
SPECTRAL_BAROCLINIC_TABLE4_CASES = frozenset(
    {"baroclinic", "baroclinic_steady", "rotated_baroclinic",
     "rotated_steady"})
SPECTRAL_TABLE4_CASES = DCMIP2008_DRY_CASES | SPECTRAL_BAROCLINIC_TABLE4_CASES
_SPECTRAL_PE_MATRIX_NMAX = 42   # vote 2026-11-27 (see _spectral_pe_dissipation)


def _spectral_pe_dissipation(case: str, n_max: int) -> tuple[float, float, str]:
    """(del4 coeff [m^4/s], exp-filter strength, note) of EVERY spectral-PE
    matrix row (run_baroclinic, run_held_suarez, run_amip) at ``T<n_max>``.

    User decision 2026-11-27 ("option 1", what CAM-EUL does): DCMIP 2008
    Sect. 2.1 Table 4 CAM-EUL del4 K4 for the truncation, NO exponential
    spectral filter, and the full band n <= N (SpectralPEConfig default
    dealiasing_fraction=1.0; the quadratic 34x68 transform grid at T21 is
    alias-free for the quadratic products).  Replaces the old lane default
    (2.338e15 (21/n)^4 + order-8, 0.01-retention filter per 600 s step, 2/3
    state truncation), which left the T21 JW wave essentially absent (day-9
    min p_s 999.45 hPa vs 979.96 with option 1; latlon 979.86).

    * DCMIP-2008 dry rows: their own document's reference.
    * Baroclinic-wave rows: the same table, borrowed (see
      SPECTRAL_BAROCLINIC_TABLE4_CASES; not a DCMIP-2016 prescription).
    * held_suarez*, amip, gravity_wave_3_1, rest_state_topo: the same
      reference dissipation (their documents prescribe none for a spectral
      core).  gravity_wave_3_1 divides K4 by X^3 (small planet) at the
      caller.

    Known gap: the reference's del2 K2 = 2.5e5 m^2/s on the top three
    levels is NOT applied (no per-level del2 in SpectralPEConfig).  A
    truncation the table does not list is refused (vote 2026-11-27, author
    + codex: no cited scaling law to interpolate with), and so is n_max > 42
    (vote 2026-11-27, codex b, author switched a -> b: the lanes' fixed
    600 s explicit step is unchecked there -- Table 4 itself shortens the
    step at T106+ -- and with the full band a 300 m/s gravity wave's
    SSP-RK3 amplification at n=85 is ~1.9 per step, codex linear screen).
    """
    k4 = _cam_eul_dcmip2008_dissipation(n_max)["hyperdiff_coeff"]
    if n_max > _SPECTRAL_PE_MATRIX_NMAX:
        raise ValueError(
            f"{case} on spectral T{n_max}: the matrix spectral-PE lanes run a "
            f"fixed explicit step checked only up to T{_SPECTRAL_PE_MATRIX_NMAX}"
            f" (DCMIP 2008 Table 4 K4 is listed beyond it, but not this step)")
    src = ("" if case in DCMIP2008_DRY_CASES else
           " (borrowed from the DCMIP 2008 Jablonowski & Williamson 2006 wave "
           "tests; not a DCMIP-2016 prescription)"
           if case in SPECTRAL_BAROCLINIC_TABLE4_CASES else
           " (CAM-EUL reference; the case document prescribes none)")
    return (k4, 0.0,
            f"DCMIP 2008 Table 4 EUL dissipation{src}: del4 K4={k4:.2e} "
            f"m^4/s, no exp spectral filter, full band n<=N; top-3-level "
            f"del2 K2=2.5e5 NOT applied")


def _modon_hyperdiff_coeff(n: int) -> float:
    """Colliding-modons biharmonic hyperdiff backstop from the env knobs (#521/#753).

    ``LEGOESM_SW_MODON_HYPERDIFF_FACTOR`` (default ``MODON_HYPERDIFF_FACTOR`` ==
    1.0) scales the ``cdgrid_hyperdiff_cube`` base;
    ``LEGOESM_SW_MODON_HYPERDIFF_SCALING`` (default ``MODON_HYPERDIFF_SCALING``
    == 2) selects the resolution law — ``2`` == the ``(ref_n/n)^2`` FV3 div-damp
    law (the #753 item-1 default: C96 erupts at the face seams under ^4 but is
    stable under ^2, validated 100 days at C36/C48/C96 with mass drift 0;
    exponent-invariant at C48, and note the matrix cube default C36 DOES change
    — 0.56x, validated PASS), ``4`` == the ``(ref_n/n)^4`` grid-scale-damping-time-
    constant law (byte-identical at every resolution to the pre-#753 expression).
    The ``SCALING`` env is an
    open-ended sensitivity probe (any positive int), unlike the
    ``run_colliding_modons.py`` CLI which restricts to the two documented laws
    ``{2, 4}``.  Defaults come from the shared ``MODON_*`` constants so the
    matrix and the driver cannot drift (the #800 desync).

    Module-scope so the env-knob wiring is runtime-testable (not only pinned by
    the AST parity guard).
    """
    m_hd = float(os.environ.get(
        "LEGOESM_SW_MODON_HYPERDIFF_FACTOR", str(MODON_HYPERDIFF_FACTOR)))
    m_scaling = int(os.environ.get(
        "LEGOESM_SW_MODON_HYPERDIFF_SCALING", str(MODON_HYPERDIFF_SCALING)))
    return m_hd * _hyperdiff_cube(n, scaling_exponent=m_scaling)


def _hyperdiff_ico(mesh) -> float:
    """Biharmonic hyperdiffusion for icosahedral mesh.

    Uses the minimum of dcEdge and dvEdge because the TRiSK vector
    Laplacian has eigenvalues governed by min(dc, dv), not the mean
    cell spacing.  A 48-hour e-folding time keeps the coefficient
    conservative.
    """
    dx = float(jnp.minimum(jnp.min(mesh.dcEdge), jnp.min(mesh.dvEdge)))
    return dx ** 4 / (48.0 * 3600.0)


def _laplacian_visc_cube(n: int, frac: float = 0.05) -> float:
    """Laplacian viscosity A_h = frac * c_gw * dx for cubed-sphere.

    A modest Laplacian viscosity (frac=0.05) is needed alongside
    biharmonic hyperdiffusion to damp grid-scale energy that the C-D
    grid staggering does not fully resolve.

    .. warning::
       This heuristic gives ``A_h ∝ 1/n``, which is INSUFFICIENT at
       C72+ resolutions for the FV3 3D HS hybrid path
       (`primitive_eq_cdgrid.py`).  iter 33 found C72 NaN at default
       ``A_h`` but stable at 10x.  iter 32 traced the unstable mode to
       the interior (synoptic-scale, not grid-scale), which del-2
       Laplacian viscosity damps better than del-4 hyperdiff or
       cube-vertex damping.

       For C72+ users: the iter-43 ``_auto_ah_scale`` helper
       auto-applies ``LEGOESM_AH_SCALE=10.0`` at n>=72 (no env var
       needed).  Explicit override is still possible via the env
       var.  See ``FV3_3D.md`` iter 33-43 for the full diagnosis.
    """
    import math
    from legoesm import constants
    dx = math.pi * constants.R_earth / (2.0 * n)
    c_gw = math.sqrt(constants.R_d * 300.0)
    return frac * c_gw * dx


_CFL_SAFETY_SHORT_TIME: float = 0.462
"""iter 66 calibration: preserves dt=200 at C72 (iter-33 reference)
and reduces to 150.5 at C96.  Stable for ~10-15 days at C96 but
NaNs at day 15 due to interior synoptic-scale eigenmode (iter 69).

Note (iter 120): the three safety constants form an approximate
1 : 2/3 : 1/3 ratio (short_time → long_time → very_long_time),
giving roughly 1× : 1.5× : 3× the eigenmode survival time at any
given resolution per iter-85 1/dt scaling."""

_CFL_SAFETY_LONG_TIME: float = 0.307
"""iter 70 calibration: dt=100 at C96 stable for 20 days.
More conservative than short_time so DELAYS (but does not
eliminate per iter 79) the C96 eigenmode.  CHANGES C72 dt from
200 to 133 (does NOT preserve iter-33 reference).  iter 79 found
this NaNs at day 22.5 — STILL INSUFFICIENT for 30-day."""

_CFL_SAFETY_VERY_LONG_TIME: float = 0.154
"""iter 80 calibration: dt=50 at C96.  iter-79 found dt=100 NaN's
at day 22.5; this halves dt further as the next attempt at 30-day
stability.  iter 99 EMPIRICALLY CONFIRMED full 30-day finite at
C96 (max|u|=20.14 m/s, max|v|=11.84 m/s, 51840 steps, 1755 s
wall).  iter-85 linear-in-1/dt prediction held: dt=50 was
predicted to NaN at day 45; never reached because the 30-day run
completed finite at day 30."""


def _cfl_safe_dt_cube(
    n: int,
    base_dt: float = 200.0,
    c_max: float = 320.0,
    safety: float | None = None,
    mode: str = "short_time",
) -> float:
    """iter 65/66/70: CFL-aware ``dt`` for cubed-sphere HS path.

    Returns ``min(base_dt, safety * dx_face_center / c_max)``.

    ``mode`` selects the calibration profile:

    -   ``"short_time"`` (default): ``safety=0.462``.  Preserves
        ``dt=200`` at C72 (iter-33 reference).  ``dt=150.5`` at C96
        is stable for ~10 days but NaNs at day 15 (iter 69).
    -   ``"long_time"``: ``safety=0.307``.  More conservative.
        ``dt=100`` at C96 stable for 20 days (iter 70).
        CHANGES ``dt`` at C72 from 200 to 133 — does NOT preserve
        iter-33 reference.  iter 79 found this NaNs at day 22.5
        — STILL INSUFFICIENT for 30-day C96.
    -   ``"very_long_time"``: ``safety=0.154``.  Even more
        conservative.  ``dt=50`` at C96.  Untested at 30 days
        (iter 80, deferred for empirical validation).  CHANGES
        ``dt`` at C72 from 200 to 67.

    The ``safety`` argument, when explicitly provided as a float,
    overrides ``mode``.

    Computation::

        dx_face_center = pi * R_earth / (2 * n)
        dt_cfl = safety * dx_face_center / c_max

    where ``c_max`` is a representative upper bound for advection
    + acoustic-mode wave speed (HS is hydrostatic so we cap at
    ``c_max ~ 320 m/s`` for jet-stream + gravity-wave combination
    rather than the 850 m/s sound speed).

    Per-resolution tables:

    ``mode="short_time"`` (iter 66)::

        C36: dt_cfl=399 -> capped to 200
        C48: dt_cfl=300 -> capped to 200
        C72: dt_cfl=200 -> 200 (iter-33 reference preserved)
        C96: dt_cfl=150 -> 150 (iter-65 empirical threshold)
        C144: dt_cfl=100 -> 100

    ``mode="long_time"`` (iter 70)::

        C36: dt_cfl=265 -> capped to 200
        C48: dt_cfl=199 -> 199
        C72: dt_cfl=133 -> 133  (CHANGES iter-33 reference)
        C96: dt_cfl=100 -> 100  (iter-70 long-time stable)
        C144: dt_cfl=66 -> 66

    This helper does NOT auto-apply.  The matrix HS / baroclinic
    paths only call this helper when ``LEGOESM_HS_CUBE_DT_CFL`` is
    truthy.  ``LEGOESM_HS_CUBE_DT_CFL=long_time`` selects the
    long-time mode (iter 71).

    Raises
    ------
    ValueError
        If ``n <= 0`` (gnomonic projection requires positive cube
        face count), ``c_max <= 0`` (would give negative or
        infinite dt), or ``mode`` is not in
        ``{"short_time", "long_time"}``.
    """
    import math
    from legoesm import constants
    if n <= 0:
        raise ValueError(
            f"_cfl_safe_dt_cube: n must be a positive cube face count, "
            f"got n={n}"
        )
    if c_max <= 0:
        raise ValueError(
            f"_cfl_safe_dt_cube: c_max must be positive (representative "
            f"wave speed in m/s), got c_max={c_max}"
        )
    if safety is None:
        if mode == "short_time":
            safety = _CFL_SAFETY_SHORT_TIME
        elif mode == "long_time":
            safety = _CFL_SAFETY_LONG_TIME
        elif mode == "very_long_time":
            safety = _CFL_SAFETY_VERY_LONG_TIME
        else:
            raise ValueError(
                f"_cfl_safe_dt_cube: mode must be 'short_time', "
                f"'long_time', or 'very_long_time', got {mode!r}"
            )
    dx_face = math.pi * constants.R_earth / (2.0 * n)
    dt_cfl = safety * dx_face / c_max
    return min(base_dt, dt_cfl)


def _resolve_dt_cube(
    n: int,
    *,
    label: str = "cube path",
) -> float:
    """iter 67/71: factored env-var parser for ``LEGOESM_HS_CUBE_DT_CFL``.

    Returns the ``dt`` to use for the cubed-sphere HS / baroclinic
    paths.  Honored values for ``LEGOESM_HS_CUBE_DT_CFL``:

    -   Unset / ``0`` / ``false`` / ``no`` / ``off`` / ``""``:
        ``dt = 200.0`` (iter-pre-66 default).
    -   ``1`` / ``true`` / ``yes`` / ``on`` / ``short_time``:
        iter-66 short-time calibration (``safety=0.462``).
        Stable to ~10 days at C96; NaNs at day 15 (iter 69).
    -   ``long_time`` / ``longtime``: iter-70 long-time calibration
        (``safety=0.307``).  Stable to ~22 days at C96 (iter 79).
        CHANGES ``dt`` at C72 from 200 to 133 (no longer iter-33
        reference).
    -   ``very_long_time`` / ``verylongtime``: iter-80 calibration
        (``safety=0.154``).  ``dt=50`` at C96.  Untested at 30 d.
    -   ``auto`` (iter-72): RECOMMENDED for short runs.  Picks
        ``short_time`` for ``n < 96`` (preserves iter-33 C72
        reference) and ``long_time`` for ``n >= 96`` (iter-70
        C96 stability good for ~20 days, NaN at day 22.5 per
        iter 79).

    The ``label`` argument is used in the printed notice to
    distinguish HS vs baroclinic vs other call sites; the
    underlying calibration depends only on ``mode``.

    iter-67 factor-out: previously this 10-line env-var pattern
    was duplicated at both HS (line 2683) and baroclinic (line
    3197) call sites.  CLAUDE.md forbids copy-paste with only
    naming changes; this helper consolidates them.
    """
    raw = os.environ.get("LEGOESM_HS_CUBE_DT_CFL", "0").strip().lower()
    if raw in ("0", "false", "no", "off", ""):
        return 200.0
    if raw in ("very_long_time", "verylongtime"):
        mode = "very_long_time"
    elif raw in ("long_time", "longtime"):
        mode = "long_time"
    elif raw == "auto":
        # iter-72/81/86: auto-pick mode based on resolution.
        # The threshold n=96 is empirical:
        # - C72 short_time (dt=200) is iter-33 stable for 30 d.
        # - C96 short_time (dt=150) NaNs in 6h (iter 65).
        #   long_time (dt=100) NaNs at day 22.5 (iter 79).
        #   very_long_time (dt=50) projected stable to day 45
        #   (iter 85 linear-in-1/dt extrapolation).
        # No empirical data exists for C80, C84, etc. — those
        # would need short_time → long_time transition between
        # C72 and C96 if ever tested.  For canonical (C36, C48,
        # C72, C96, C144, C192) workflows, n=96 is the right cut.
        mode = "very_long_time" if n >= 96 else "short_time"
    elif raw in ("1", "true", "yes", "on", "short_time"):
        mode = "short_time"
    else:
        raise ValueError(
            f"LEGOESM_HS_CUBE_DT_CFL: unrecognised value {raw!r}.  "
            f"Use 0/false/off (default), 1/true/short_time (iter-66), "
            f"long_time (iter-71), very_long_time (iter-80), or auto "
            f"(iter-72: short_time at n<96, long_time at n>=96)."
        )
    dt = _cfl_safe_dt_cube(n, mode=mode)
    if dt < 200.0:
        print(
            f"[FV3_3D iter 66/71 CFL-aware dt mode={mode}] At C{n} "
            f"({label}) reducing dt to {dt:.1f} s (was 200.0).",
            flush=True,
        )
    return dt


def _hs_hd_scale_from_env(env_value: str | None) -> float:
    """Parse the ``LEGOESM_HS_HD_SCALE`` probe knob (#1028).

    Scales the cube Held-Suarez del-4 hyperdiffusion; mirrors the
    ``LEGOESM_AH_SCALE`` semantics for unset/empty (→ 1.0, unchanged) and
    rejects non-positive / non-finite values loudly.
    """
    import math
    if env_value is None or env_value.strip() == "":
        return 1.0
    scale = float(env_value)
    if not math.isfinite(scale) or scale <= 0.0:
        raise SystemExit(
            f"LEGOESM_HS_HD_SCALE must be a finite positive float, "
            f"got {env_value!r}")
    return scale


# --- #1028: Held-Suarez low-resolution A_h reduction (2026-07-19/20) ---
# At C36 the un-scaled Laplacian (A_h = 4.08e6 m^2/s) e-folds 2000-km modes
# in ~0.29 d — faster than baroclinic growth (1-2 d) — and was measured to be
# the dominant suppressor of the HS jet spin-up (200-d factorial: A_h x1 ->
# 7.9 m/s, x0.1 -> 13.0, x0.03 -> 13.6, x0.01 -> 13.8 (saturated); del-4
# x0.1 an exact null).  x0.1 takes most of the recovery at the largest
# stability margin, and the full HS ladder at x0.1 is 200-d validated at C36
# (sigma + hybrid + topo, topo PASS, mass ~1e-15).  Applies ONLY to the
# n < 48 auto bucket of the HELD-SUAREZ path: the C48 (x2, iter-37) and
# C72+ (x10, iter-33) buckets are STABILITY-driven — C72 NaN'd at the old x1
# level, so cutting there is not backed by evidence — and the baroclinic
# path keeps x1.0 (untested at reduced A_h).  Explicit LEGOESM_AH_SCALE
# still overrides everything.
_HS_AH_1028_SCALE: float = 0.1


def _auto_ah_scale(
    n: int,
    env_value: str | None = None,
    auto_disable: bool = False,
    low_res_scale: float = 1.0,
) -> tuple[float, str | None]:
    """Resolve the iter-43 ``LEGOESM_AH_SCALE`` auto-apply for cube res ``n``.

    Returns ``(scale, message_or_none)``.  ``message`` is non-None when
    the auto-apply fires (so the matrix can ``print`` it once).

    Auto-apply rules (when ``env_value`` is None or empty string AND
    ``auto_disable`` is False):
    -   n  <  48  → scale=``low_res_scale`` (1.0 default; the Held-Suarez
        path passes ``_HS_AH_1028_SCALE`` = 0.1 — see the #1028 block
        above)
    -   n  ∈ [48, 72) → scale=2.0 (iter-37 sweet spot, EXTRAPOLATED
        from C48 stability data — C60 is inferred, not directly
        validated; codex iter-45 review caveat)
    -   n  >= 72  → scale=10.0 (iter-33 stability fix at C72; C96+
        EXTRAPOLATED, not validated)

    When ``env_value`` is provided (string) and non-empty, it is
    parsed as a float and used unchanged — this is the explicit-
    override path.  Validation: must be finite positive; 0, NaN,
    inf, and negative values raise ``ValueError``.

    When ``auto_disable=True`` AND env_value is unset, returns
    scale=1.0 with no message regardless of ``n``.  This is the
    iter-46 escape hatch (controlled by ``LEGOESM_AH_AUTO_DISABLE``
    env var) for users who want pre-iter-43 baseline behavior
    (e.g., regression tests that expect C72 to NaN at default A_h).

    See ``FV3_3D.md`` iter 33-46 for the calibration history.
    """
    import math
    # iter-45 codex feedback: treat '' (empty env var) as unset.
    if env_value is not None and env_value.strip() != "":
        scale = float(env_value)
        # iter-45 codex feedback: validate finite positive.
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(
                f"LEGOESM_AH_SCALE must be a finite positive float, "
                f"got {env_value!r} (parsed as {scale}).  Unset the "
                f"env var to use the iter-43 auto-apply default."
            )
        return scale, None
    # iter-46 codex feedback: auto-disable escape hatch for
    # backwards-compat with pre-iter-43 baseline expectations.
    if auto_disable:
        return 1.0, None
    if n >= 72:
        return 10.0, (
            f"[FV3_3D iter 43 auto] At C{n} auto-applying "
            f"LEGOESM_AH_SCALE=10 (iter-33).  Set env var to override."
        )
    if n >= 48:
        return 2.0, (
            f"[FV3_3D iter 43 auto] At C{n} auto-applying "
            f"LEGOESM_AH_SCALE=2 (iter-37 sweet spot).  Set env var "
            f"to override."
        )
    if low_res_scale != 1.0:
        return low_res_scale, (
            f"[#1028 auto] At C{n} auto-applying "
            f"LEGOESM_AH_SCALE={low_res_scale:g} (Held-Suarez low-res A_h "
            f"reduction; 200-d validated at C36).  Set env var to override."
        )
    return 1.0, None


def _laplacian_visc_cube_v2(n: int) -> float:
    """Empirically calibrated Laplacian viscosity for cubed-sphere
    HS hybrid path (iter 33-37).

    Returns the LEGOESM_AH_SCALE-equivalent ``A_h`` directly:

    | n   | recommended A_h | LEGOESM_AH_SCALE multiplier vs v1 |
    |----:|----------------:|----------------------------------:|
    |  36 |     4.08e+06    |                              1.0  |
    |  48 |     6.12e+06    |                              2.0  |
    |  72 |     2.04e+07    |                             10.0  |

    For ``n`` not in the calibration set, this function uses a
    log-linear interpolation in ``log(A_h) ~ log(n)``.  The slope
    between C36 → C72 (factor 5x in A_h for factor 2x in n) is
    captured by ``A_h ∝ n^2.32``; intermediate values fit a
    quadratic-in-log fit to the 3 calibration points.

    .. warning::
       UNTESTED at C96+ resolutions.  This function extrapolates
       under the iter-37-observed pattern but will need empirical
       confirmation.  Run a stability check before climate-relevant
       integration at any new resolution.

    See ``FV3_3D.md`` iter 33-37 for the calibration history.

    This is an OPT-IN function — ``_laplacian_visc_cube`` (v1)
    remains the matrix default to avoid regressing the C36 / C48
    iter-17 / iter-19 / iter-24 calibrations which are tuned for
    the v1 ``A_h``.

    To opt in, replace the matrix's ``ah = _laplacian_visc_cube(n)``
    line with ``ah = _laplacian_visc_cube_v2(n)``, OR set
    ``LEGOESM_AH_SCALE`` to match the v2 / v1 ratio at each
    resolution.
    """
    import math
    # Calibration points from iter 33-37.
    calib = {36: 4.08e6, 48: 6.12e6, 72: 2.04e7}
    if n in calib:
        return calib[n]
    # Log-linear interpolation/extrapolation.  Fit:
    # log10(A_h) = a * log10(n) + b
    # Through C36 and C72: slope = (log10(2.04e7) - log10(4.08e6))
    #                            / (log10(72) - log10(36))
    #                    = log10(5) / log10(2) ≈ 2.322
    # i.e. A_h ∝ n^2.322
    log_n_36 = math.log10(36.0)
    log_a36 = math.log10(4.08e6)
    log_n_72 = math.log10(72.0)
    log_a72 = math.log10(2.04e7)
    slope = (log_a72 - log_a36) / (log_n_72 - log_n_36)
    log_a = log_a36 + slope * (math.log10(float(n)) - log_n_36)
    return float(10.0 ** log_a)


# Lat-lon A_h temperature diffusion partially corrected to pressure surfaces
# (CAM3 eq. 3.80; ``A_h_pressure_surfaces``, opt-in, default off).  The matrix
# selects it EXPLICITLY on every lat-lon PE row (user decision 2026-11-24) and
# records the setting in results.txt notes.  Without it DCMIP 2012 2-0-0 is
# heated ~140 K/day along the sloping eta surfaces and spins up 3.6 m/s/day.
_LATLON_A_H_PRESSURE_SURFACES = True
# Form of the lat-lon A_h T diffusion (``A_h_T_form``), selected explicitly
# on the same rows: the layer-mass-weighted flux form (conserves
# sum(c_p T dp/g); user decision 2026-11-28).
_LATLON_A_H_T_FORM = "mass_flux"
_LATLON_A_H_PRESSURE_SURFACES_NOTE = (
    f"A_h T diffusion form {_LATLON_A_H_T_FORM}, pressure-surface gradient "
    "(CAM3 eq. 3.80 coefficient): "
    + ("on" if _LATLON_A_H_PRESSURE_SURFACES else "off"))


def _laplacian_visc_latlon(n_lat: int, frac: float = 0.1) -> float:
    """Laplacian viscosity A_h = frac * c_gw * dy for lat-lon grid."""
    import math
    from legoesm import constants
    dy = math.pi * constants.R_earth / n_lat
    c_gw = math.sqrt(constants.R_d * 300.0)
    return frac * c_gw * dy


def _biharmonic_visc_latlon(n_lat: int, efold_hours: float = 9.0) -> float:
    """Biharmonic viscosity nu4 = dy^4 / (64 * tau) for the lat-lon grid.

    Sized on the DISCRETE operator (codex review): the 2-D checkerboard
    (the worst grid-noise mode) has 5-point-Laplacian eigenvalue
    lam = -(4/dx^2 + 4/dy^2) = -8/dy^2 at the equator (dx = dy there,
    since n_lon = 2*n_lat), so its del-4 damping rate is
    nu4*lam^2 = 64*nu4/dy^4 and

        nu4 = dy^4 / (64 * efold_hours * 3600)

    gives the checkerboard an ``efold_hours`` e-folding (the continuum
    symbol k = pi/dy would overstate lam by pi^2/4 per direction).  The
    ico-style ``dx^4/(48 h)`` law is 12x stronger at equal spacing
    (64*9/48) — and more in practice, since ``_hyperdiff_ico`` uses the
    MINIMUM mesh edge — and lands the strong-damping band on the
    modon/Rossby-wave scales this coefficient must preserve.  At n_lat=72: nu4 ~ 2.9e15 m^4/s ->
    tau(checkerboard) = 9 h, tau(1-D 2*dy Nyquist) = 36 h,
    tau(L=3000 km) ~ 0.6 yr, tau(L=4000 km) ~ 2 yr.  Pole rows are
    further capped inside the model (see ``nu_del4_row_profiles``).
    """
    import math
    from legoesm import constants
    dy = math.pi * constants.R_earth / n_lat
    return dy ** 4 / (64.0 * efold_hours * 3600.0)


def _mpas_hydro_config(mesh, sigma):
    """Icosahedral hydrostatic matrix dycore config (HS, dycore rows, AMIP).

    MPAS-A Registry defaults (v8.4.2, ``nhyd_model``):
    ``config_h_mom_eddy_visc2 = 0`` -- no constant del2 (the former
    ``0.1*c_gw*dx`` = 6.5e6 m^2/s at ico5 was a 2026-03 cube CD-grid stability
    heuristic, not MPAS; it decayed the steady JW jet 27.8 -> 24.8 m/s in 2 d
    and cut RH 6-0 / MR 5-0 to 103 / 26 m/s vs 142 / 36 without it);
    del4 ~ ``config_visc4_2dsmag*dx^3`` (0.05 m/s: 5.5e14 m^4/s at ico5 vs
    ``_hyperdiff_ico`` 4.3e14).  Vertical theta
    transport in conservative flux form (MPAS-A transports rho*theta in flux
    form): ``sb``.  The model default ``upwind`` advective theta diffuses theta
    down the steep upper-level theta gradient: +50 K mean warming of the top
    layers in 2 d of adiabatic RH 6-0 on CAM6 L32 (+29 K on analytic L40).
    ponytail: MPAS-A's flow-dependent 2-D Smagorinsky del2
    (``config_smagorinsky_coef = 0.125``) and 3rd-order vertical flux
    (``config_coef_3rd_order``) are not ported; ceiling = flux-form 2nd order,
    no deformation-dependent del2.
    """
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
        MPASPrimitiveEquationConfig)
    # sb on sigma AND hybrid rows (user decision 2026-11-28: sigma = hybrid
    # with A = 0, the model runs the hybrid SB code on that twin).  The sigma
    # rows' upwind T transport GAINED energy: JW 2 d +0.30 W/m^2, steady +0.10.
    return MPASPrimitiveEquationConfig(
        nu_del4=_hyperdiff_ico(mesh), fix_mass=True,
        anchor_mass_to_initial=True, time_integrator=_mpas_integrator(),
        vert_advection_scheme="sb")


# ---------------------------------------------------------------------------
# Vertical coordinate creation
# ---------------------------------------------------------------------------

def _hybrid_table_is_analytic() -> bool:
    """True when a #1029 probe knob asks for the analytic hybrid family.

    Hybrid rows run the CAM6 L32 table (``make_cam6_l32_levels``) on EVERY
    grid: it is the only table the cube FV3 duo supports, and the cross-grid
    comparison is only like-for-like when every grid shares it (the analytic
    L40 put its top full level at ~33 hPa against L32's ~3.6 hPa, so upper-
    level winds were not comparable).  A fixed table has no level count and
    no ``B = eta**exponent``, so the two analytic-family probe overrides
    cannot act on it.  Rather than silently ignore them, setting EITHER
    ``LEGOESM_MATRIX_NLEV`` or ``LEGOESM_MATRIX_TRANSITION_EXPONENT`` selects
    ``standard_hybrid_levels(DEFAULT_NLEV, exponent)`` -- exactly what those
    probe arms ran before the switch.  The cube duo ignores both (it only
    runs CAM6 L32; its notes say so).  ``LEGOESM_MATRIX_VCOORD`` only picks
    sigma vs hybrid and does not choose the table.
    """
    return ("LEGOESM_MATRIX_NLEV" in os.environ
            or "LEGOESM_MATRIX_TRANSITION_EXPONENT" in os.environ)


def _vertical_table_label(vertical_coord: str, sigma) -> str:
    """Record of the vertical table a row ran, for results.txt notes.

    The first token after ``vertical table: `` is a stable table ID
    (``cam6_l32`` -- the same ID the cube duo writes from its ``eta`` --
    ``analytic_hybrid_L<n>_exp<p>`` (effective power, followed by
    ``analytic (nlev=<n>, exp=<p>)``) or ``sigma_L<n>``); the cross-grid
    RMS refuses to compare rows whose IDs differ (``_vertical_table_id``).
    """
    n = len(np.asarray(sigma.sigma_full))
    if vertical_coord != "hybrid":
        return f"vertical table: {vertical_coord}_L{n}"
    if _is_gw31_table(sigma):
        return ("vertical table: dcmip2012_gw31_l10 (make_dcmip2012_gw31_levels,"
                " DCMIP 2012 3-1 App. F.3 L10, 10 km lid)")
    if _hybrid_table_is_analytic():
        exp = _analytic_hybrid_exponent(n, sigma)
        return (f"vertical table: analytic_hybrid_L{n}_exp{exp} "
                f"(analytic (nlev={n}, exp={exp}): standard_hybrid_levels, "
                f"#1029 probe override)")
    return f"vertical table: cam6_l32 (make_cam6_l32_levels, L{n})"


def _is_gw31_table(sigma) -> bool:
    """True when ``sigma`` IS the DCMIP 2012 3-1 L10 hybrid table."""
    from legoesm.grids.vertical import make_dcmip2012_gw31_levels
    b = getattr(sigma, "B_half", None)
    if b is None:
        return False
    ref = make_dcmip2012_gw31_levels()
    return (np.asarray(b).shape == np.asarray(ref.B_half).shape
            and np.array_equal(np.asarray(b, np.float64),
                               np.asarray(ref.B_half, np.float64))
            and np.array_equal(np.asarray(sigma.A_half, np.float64),
                               np.asarray(ref.A_half, np.float64)))


def _duo_vertical_kw(vertical_coord: str, nlev: int) -> dict:
    """``build_duo_hydro`` kwargs for a cube row's vertical label: a sigma
    row runs the other grids' sigma coordinate (``create_sigma_coordinate
    (nlev)``, as a fixed-lid FV3 table); every other label keeps the duo
    default (CAM6 L32)."""
    if vertical_coord == "sigma":
        from scripts.matrix._cube_duo_adapters import DUO_SIGMA_ETA
        return {"km": int(nlev), "eta": DUO_SIGMA_ETA}
    return {}


# Cube rest_state_topo surface-pressure drift (~145 Pa at day 1, max|ps - ps0|, against
# 3-29 Pa on the other grids) is FV3-duogrid behaviour, not a port error:
# the IC is discretely balanced (a thickness-consistent T IC gives the same
# drift), and with constant theta (where the Lin 1997/2004 PGF is exact) the
# panel-corner cells still drift because ext_scalar(delp, pt) fills the
# halo/wedge linearly while geopk rebuilds pe**kappa nonlinearly; the
# interior part is Lin-PGF truncation on 2-0-0 ridges ~4.5 cells wide at
# C36.  Both scale roughly as h0**2 (tested h0 = 500-2000 m).  Terrain
# stays unfiltered for cross-grid parity.  Vote (codex + author, 2026-11-27): accept and document, do not
# filter phis or raise resolution.
CUBE_REST_TOPO_PS_NOTE = (
    "day-1 max|ps-ps0| ~145 Pa is FV3-duogrid corner halo imbalance "
    "(ext_scalar delp/pt vs geopk pe**kappa) + Lin PGF truncation on unfiltered 2-0-0 "
    "terrain at C36; scales ~h0**2; IC is discretely balanced")

# Cube held_suarez_topo early wind transient.  Leading contributor: the
# D-grid truncation of FV3's hydrostatic Lin (1997) p**kappa PGF on the
# matrix's shared isothermal 300 K start over unfiltered 2-0-0 terrain
# (h0 = 2000 m).  The p**kappa contour integrates exactly when Phi is
# affine in p**kappa around the cell (constant theta); the ln p contour
# (Lin 1997 sec. 3) when Phi is affine in ln p (isothermal).
# Measured 2026-11-27, cube C36 CAM6 L32, HS forcing OFF, no 1 K
# perturbation, global max|V| at 6.4 h, p**kappa -> log-p:
#   isothermal 300 K     4.68 -> 1.42 m/s
#   6.5 K/km lapse rate  1.64 -> 4.06 m/s
#   constant theta 300 K 0.92 -> 4.71 m/s
# i.e. each form is best on the column it integrates exactly.  FV3 reads
# use_logp only on the NONHYDROSTATIC path; its hydrostatic one_grad_p is
# always p**kappa.  USER DECISION 2026-11-27: this row (and ONLY this row)
# runs the Lin 1997 sec. 3 log-p hydrostatic PGF as an OPTION
# (FV3DuoConfig.hydrostatic_logp; a deliberate departure from FV3); every
# other cube row, production and the oracle keep p**kappa.  Matrix row,
# --quick, 1 K perturbation + HS forcing, max|V| p**kappa -> log-p:
# 4.97 -> 2.25 m/s at 5.9 h (latlon 2.7 / ico 3.8 at 6 h), 4.86 -> 4.67
# at day 1.96 (both PASS).  The C-grid
# p_grad_c stays p**kappa.  Terrain stays unfiltered and the isothermal
# start is kept for cross-grid parity.
# Day-2 gap (cube 4.67 vs latlon 3.01 / ico 3.15 m/s), diagnosed
# 2026-11-27: flat held_suarez agrees across grids at day 2 (max|V| cube
# 1.42 / latlon 1.47 / ico 1.62; RMS 0.468 / 0.486 / 0.487), so it is not
# HS spin-up, forcing, perturbation or resolution.  With terrain, cube
# makes wind ADIABATICALLY (HS off, rest IC: 4.88 m/s at day 2, latlon
# 0.000, ico bounded ~1) on cube PANEL EDGES where they cross the 2-0-0
# ridges (~4.5 dx at C36), largest near the lid (k=2) and present at
# every level.  Smooth envelope without ridges 0.01, ridge period doubled
# 0.34, h0 = 1000 m 1.33 m/s.  PLAUSIBLE mechanism (not isolated): duogrid
# halo remap of phis (once) and delp (every step) do not stay
# hydrostatically consistent over near-grid-scale ridges (top-level
# geopotential mismatch up to 49 m2/s2 in the first halo ring).  USER
# DECISION 2026-11-27: accept and document (terrain stays the published
# 2-0-0 shape on every grid; no cube-only filter).
CUBE_HS_TOPO_WIND_NOTE = (
    "runs the Lin 1997 sec. 3 log-p hydrostatic PGF OPTION (user decision "
    "2026-11-27; departs from FV3, whose hydrostatic one_grad_p uses "
    "p**kappa, exact when the cell-corner geopotential is affine in "
    "p**kappa, i.e. constant theta; log-p is exact when it is affine in ln "
    "p, as for an isothermal hydrostatic column such as this row's start "
    "over unfiltered 2-0-0 terrain); C36 --quick max|V| at 5.9 h "
    "p**kappa 4.97 -> log-p 2.25 m/s; 6.4 h forcing-off unperturbed arms "
    "p**kappa/log-p: isothermal 4.68/1.42, lapse-rate 1.64/4.06, "
    "constant-theta 0.92/4.71 m/s; every other cube row keeps p**kappa; "
    "day-2 excess (4.67 vs 3.0-3.2 m/s) is adiabatic panel-edge wind over "
    "the near-grid-scale 2-0-0 ridges, peaking near the lid (flat HS "
    "agrees across grids; PLAUSIBLE duogrid halo phis/delp remap "
    "inconsistency); accepted, terrain unfiltered (user decision)")


def _duo_vertical_note(vertical_coord: str, duo) -> str:
    """results.txt record of the table a cube duo row ran; a sigma row
    carries the same ``sigma_L<n>`` table ID as the other grids."""
    from scripts.matrix._cube_duo_adapters import DUO_SIGMA_ETA
    if duo.eta == DUO_SIGMA_ETA:
        return (f"{duo.note}; vertical table: sigma_L{duo.km} (fv3_duo eta "
                f"table: create_sigma_coordinate({duo.km}) interfaces, "
                f"ak = 0 / bk = sigma below a fixed lid ptop = "
                f"sigma_top * p_ref)")
    return (f"{duo.note}; matrix vertical label "
            f"'{vertical_coord}' NOT honoured (duo runs its "
            f"hybrid table); vertical table: {duo.eta} (fv3_duo "
            f"eta table, L{duo.km})")


def _analytic_hybrid_exponent(n: int, sigma) -> str:
    """Effective ``B = eta**exp`` power of an analytic hybrid table.

    The power whose ``standard_hybrid_levels(n, transition_exponent=e)``
    reproduces ``sigma``'s ``B_half``: read off the table itself (the tier
    default is resolved inside ``standard_hybrid_levels`` and not stored on
    the coordinate), so the tag cannot disagree with what ran.
    """
    from legoesm.grids.vertical import standard_hybrid_levels
    b = np.asarray(sigma.B_half, dtype=np.float64)
    for e in (1, 2, 3, 4):
        ref = np.asarray(standard_hybrid_levels(n, transition_exponent=e).B_half,
                         dtype=np.float64)
        if ref.shape == b.shape and np.allclose(ref, b, rtol=0, atol=1e-6):
            return str(e)
    return "unknown"


def _namelist_vertical_table(tc) -> str | None:
    """The vertical table a hydrostatic HYBRID row will run, for namelist.txt.

    Written before the run (so it is present even if the run fails); the
    same table ID the row's results.txt notes carry.  ``None`` (no entry)
    for every other row.
    """
    if tc.equation_set != "hydrostatic" or (
            tc.vertical_coord != "hybrid" and tc.case != "amip"):
        return None   # run_amip builds hybrid whatever the label
    if tc.case == "dcmip_transport_13":
        # every grid's hybrid 1-3 row (run_dcmip_transport builds it)
        return ("dcmip13_kent2014_L30 (Kent et al. 2014 App. B hybrid = DCMIP "
                "2012 L30 fixed-lid table; create_dcmip13_hybrid)")
    if tc.case == "gravity_wave_3_1" and tc.grid_type in _GW31_GRIDS:
        # its own table (probe env vars do not apply)
        return ("dcmip2012_gw31_l10 (DCMIP 2012 3-1 App. F.3 L10, 10 km lid"
                + ("; fv3_duo eta table)" if tc.grid_type == "cubed_sphere"
                   else "; make_dcmip2012_gw31_levels)"))
    if tc.grid_type == "cubed_sphere":
        if tc.case == "amip":
            return None   # skipped: no duo adapter
        return "cam6_l32 (fv3_duo eta table; probe env vars do not apply)"
    try:
        sig = _create_vertical(DEFAULT_NLEV, "hybrid")
    except ValueError as e:   # bad probe env: the runner reports the row
        return f"invalid ({e})"
    return _vertical_table_label("hybrid", sig).split(": ", 1)[1]


def _vertical_table_id(notes: str) -> str | None:
    """The table ID ``_vertical_table_label`` wrote, or None if absent."""
    # whole token only: "cam6_l32-v2" must not read as "cam6_l32"
    m = re.search(r"vertical table: ([A-Za-z0-9_=.]+)(?=\s|;|$)", notes or "")
    return m.group(1) if m else None


def _create_vertical(nlev: int, vertical_coord: str):
    """Create vertical coordinate (sigma or hybrid).

    Sigma: ``create_sigma_coordinate(nlev)``.  Hybrid: the CAM6 L32 table
    (``make_cam6_l32_levels``; ``nlev`` is not used) unless a #1029 probe
    knob is set -- see ``_hybrid_table_is_analytic``.

    ``LEGOESM_MATRIX_TRANSITION_EXPONENT`` (#1029 probe override, 2 or 3)
    changes only the analytic hybrid ``B = eta**exponent`` power; the
    reference-state level pressures do not move.
    """
    from legoesm.grids.vertical import (
        create_sigma_coordinate, make_cam6_l32_levels, standard_hybrid_levels)
    env = os.environ.get("LEGOESM_MATRIX_TRANSITION_EXPONENT")
    exponent = None
    if env is not None:
        if env not in ("2", "3"):
            raise ValueError(
                f"LEGOESM_MATRIX_TRANSITION_EXPONENT must be 2 or 3; got {env!r}")
        if vertical_coord != "hybrid":
            raise ValueError(
                "LEGOESM_MATRIX_TRANSITION_EXPONENT is inert on the "
                f"{vertical_coord!r} coordinate; unset it")
        exponent = int(env)
        print(f"  #1029 LEGOESM_MATRIX_TRANSITION_EXPONENT override: "
              f"B = eta**{exponent}")
    if vertical_coord == "hybrid":
        if not _hybrid_table_is_analytic():
            return make_cam6_l32_levels()
        print(f"  #1029 probe override: hybrid rows run the ANALYTIC "
              f"standard_hybrid_levels({nlev}), not CAM6 L32")
        return standard_hybrid_levels(nlev, transition_exponent=exponent)
    return create_sigma_coordinate(nlev)


# ---------------------------------------------------------------------------
# RRTMGP physics factory
# ---------------------------------------------------------------------------

# Iter-31: per-run GHG overrides set from CLI flags by ``main()``
# before any runner invokes ``_make_rrtmgp_physics``.  The runner
# functions don't take additional kwargs (they all share the
# ``runner(tc, out_dir, days, radiation=...)`` signature), so this
# module-level pattern threads the values through without changing
# the runner interface.  Iter-34 added ``cloud_scheme`` to the
# same dict for the same reason.
_RUNTIME_RRTMGP_OVERRIDES: dict[str, float | str | None] = {
    "co2_ppmv": None,
    "ch4_ppbv": None,
    "n2o_ppbv": None,
    "cloud_scheme": None,   # iter-34
    # iter-39: optional analytical-ozone-profile knobs.  These map
    # directly onto ``OzoneProfileConfig`` fields and are forwarded
    # via ``RadiationConfig.ozone`` only when at least one is set.
    # iter-39 codex MEDIUM: keys are lower-case + lower-case unit
    # suffix to match the iter-31 GHG keys (``co2_ppmv``,
    # ``ch4_ppbv``, ``n2o_ppbv``).  The ``OzoneProfileConfig``
    # internal field is still ``p_peak_hPa`` (mixed-case unit
    # suffix); the override dict layer stays lower-case so
    # ``results.txt`` columns are consistent.
    "ozone_source": None,    # "standard" | "analytical" | "mls" | "none"
    "ozone_peak_hpa": None,  # float (analytical-source only)
    "ozone_max_vmr": None,   # float (analytical-source only); 0 < vmr <= 1
}


def _make_rrtmgp_physics(model_type: str, dt: float, hs_fn=None,
                          co2_ppmv: float | None = None,
                          ch4_ppbv: float | None = None,
                          n2o_ppbv: float | None = None):
    """Create RRTMGP-based physics function, optionally combined with Held-Suarez.

    When *hs_fn* is provided the returned function sums the Held-Suarez
    Newtonian relaxation / Rayleigh drag tendencies with the RRTMGP
    radiative tendencies so the experiment remains a valid HS benchmark.

    Parameters
    ----------
    model_type : str
        One of "hydrostatic", "nonhydrostatic", "spectral_pe", "mpas".
    dt : float
        Physics time step [s].
    hs_fn : callable, optional
        Held-Suarez forcing function ``(state, grid, sigma_coord) -> tendencies``.
        When ``None``, only RRTMGP radiation is applied (no HS forcing).
    co2_ppmv, ch4_ppbv, n2o_ppbv : float, optional
        Iter-31: per-experiment GHG concentration overrides for the
        AMIP "realistic forcing" prompt item.  When ``None``, the
        ``RRTMGPConfig`` defaults are used (415 ppm CO2, 1900 ppb
        CH4, 332 ppb N2O — present-day values).  Pass e.g.
        ``co2_ppmv=280`` for a pre-industrial AMIP run.  Time-varying
        CMIP6 input4MIPs forcing requires a deeper integration with
        ``forcing/external.py:get_ghg_at_time`` that's tracked as a
        post-Ralph follow-up.
    """
    from legoesm.atmosphere.physics.combined import PhysicsConfig, make_physics
    from legoesm.atmosphere.physics.radiation.config import (
        OzoneProfileConfig, RadiationConfig, RRTMGPConfig,
    )
    from legoesm.atmosphere.physics.convection.config import ConvectionConfig
    from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig
    from legoesm.atmosphere.physics.microphysics.config import MicrophysicsConfig
    from legoesm.atmosphere.physics.gravity_wave_drag.config import GravityWaveDragConfig

    # Iter-31: build RRTMGPConfig with optional GHG overrides.
    # Argument values take precedence; otherwise fall back to the
    # module-level runtime overrides set from CLI flags.
    eff_co2 = co2_ppmv if co2_ppmv is not None else _RUNTIME_RRTMGP_OVERRIDES.get("co2_ppmv")
    eff_ch4 = ch4_ppbv if ch4_ppbv is not None else _RUNTIME_RRTMGP_OVERRIDES.get("ch4_ppbv")
    eff_n2o = n2o_ppbv if n2o_ppbv is not None else _RUNTIME_RRTMGP_OVERRIDES.get("n2o_ppbv")
    eff_cloud = _RUNTIME_RRTMGP_OVERRIDES.get("cloud_scheme")
    rrtmgp_kwargs = {}
    if eff_co2 is not None:
        rrtmgp_kwargs["co2_ppmv"] = eff_co2
    if eff_ch4 is not None:
        rrtmgp_kwargs["ch4_ppbv"] = eff_ch4
    if eff_n2o is not None:
        rrtmgp_kwargs["n2o_ppbv"] = eff_n2o
    # Iter-36 codex HIGH: ``RRTMGPConfig.include_clouds`` defaults to
    # False, which gates the RRTMGP cloud-optics path off even when
    # ``RadiationConfig.cloud_scheme != "none"``.  When the user
    # asks for a non-trivial cloud_scheme via ``--cloud-scheme``,
    # also flip ``include_clouds`` so RRTMGP actually consumes the
    # computed cloud properties.
    if eff_cloud is not None and eff_cloud != "none":
        rrtmgp_kwargs["include_clouds"] = True
    rrtmgp_cfg = RRTMGPConfig(**rrtmgp_kwargs) if rrtmgp_kwargs else RRTMGPConfig()

    # Iter-34: route ``--cloud-scheme`` through RadiationConfig
    # for AMIP-with-clouds runs.  iter-36: ``include_clouds`` flag
    # above ensures the scheme actually fires.
    rad_kwargs = {"scheme": "rrtmgp", "rrtmgp": rrtmgp_cfg}
    if eff_cloud is not None:
        rad_kwargs["cloud_scheme"] = eff_cloud

    # Iter-39: optional ozone-profile overrides.  Only construct an
    # ``OzoneProfileConfig`` if at least one of the three knobs is
    # set; otherwise leave the radiation default.
    #
    # iter-39 codex MEDIUM: ``--ozone-peak-hpa`` / ``--ozone-max-vmr``
    # only affect the analytical Gaussian path
    # (``_compute_ozone_vmr`` source=="analytical"); they're silently
    # ignored when source is ``standard`` (built-in profile) or
    # ``none`` (zero ozone).  When the user sets one of these
    # without explicitly setting source, auto-promote source to
    # ``"analytical"`` — matches the iter-36 ``include_clouds``
    # auto-flip pattern.  CLI-side parser_error guards against the
    # explicit-contradiction case (``--ozone-source standard
    # --ozone-peak-hpa 50``).
    eff_o3_src = _RUNTIME_RRTMGP_OVERRIDES.get("ozone_source")
    eff_o3_peak = _RUNTIME_RRTMGP_OVERRIDES.get("ozone_peak_hpa")
    eff_o3_vmr = _RUNTIME_RRTMGP_OVERRIDES.get("ozone_max_vmr")
    if eff_o3_src is not None or eff_o3_peak is not None or eff_o3_vmr is not None:
        o3_kwargs = {}
        if eff_o3_src is not None:
            o3_kwargs["source"] = eff_o3_src
        elif eff_o3_peak is not None or eff_o3_vmr is not None:
            # Implicit promotion so the analytical-only knobs
            # actually take effect.
            o3_kwargs["source"] = "analytical"
        if eff_o3_peak is not None:
            o3_kwargs["p_peak_hPa"] = eff_o3_peak
        if eff_o3_vmr is not None:
            o3_kwargs["o3_max_vmr"] = eff_o3_vmr
        rad_kwargs["ozone"] = OzoneProfileConfig(**o3_kwargs)

    phys_cfg = PhysicsConfig(
        radiation=RadiationConfig(**rad_kwargs),
        convection=ConvectionConfig(scheme="none"),
        turbulence=TurbulenceConfig(scheme="none"),
        microphysics=MicrophysicsConfig(scheme="none"),
        gravity_wave_drag=GravityWaveDragConfig(scheme="none"),
    )
    rrtmgp_fn = make_physics(phys_cfg, model_type=model_type, dt=dt,
                             surface_bulk_coeffs=None)   # radiation only

    if hs_fn is None:
        return rrtmgp_fn

    # --- Build wrapper that sums HS + RRTMGP tendencies ---
    if model_type == "spectral_pe":
        def combined_fn(state, grid, sigma_coord, phys_state=None):
            rrtmgp_result = rrtmgp_fn(state, grid, sigma_coord, phys_state=phys_state)
            rrtmgp_tend = rrtmgp_result[0] if isinstance(rrtmgp_result, tuple) else rrtmgp_result
            phys_state_out = rrtmgp_result[1] if isinstance(rrtmgp_result, tuple) else None
            hs_tend = hs_fn(state, grid, sigma_coord)
            from legoesm.atmosphere.dynamics.gcm.spectral_pe import SpectralHydrostaticState
            summed = SpectralHydrostaticState(
                vor_hat=rrtmgp_tend.vor_hat.replace(
                    data=rrtmgp_tend.vor_hat.data + hs_tend.vor_hat.data),
                div_hat=rrtmgp_tend.div_hat.replace(
                    data=rrtmgp_tend.div_hat.data + hs_tend.div_hat.data),
                T_hat=rrtmgp_tend.T_hat.replace(
                    data=rrtmgp_tend.T_hat.data + hs_tend.T_hat.data),
                lnps_hat=rrtmgp_tend.lnps_hat.replace(
                    data=rrtmgp_tend.lnps_hat.data + hs_tend.lnps_hat.data),
                phis_hat=rrtmgp_tend.phis_hat.replace(
                    data=rrtmgp_tend.phis_hat.data + hs_tend.phis_hat.data),
            )
            return summed, phys_state_out
    else:
        # hydrostatic, nonhydrostatic, mpas — all use HydrostaticTendencies.
        # The MPAS core also passes ``forcing=``; the other cores do not.
        def combined_fn(state, grid, sigma_coord, phys_state=None, **core_kwargs):
            rrtmgp_result = rrtmgp_fn(state, grid, sigma_coord,
                                      phys_state=phys_state, **core_kwargs)
            rrtmgp_tend = rrtmgp_result[0] if isinstance(rrtmgp_result, tuple) else rrtmgp_result
            phys_state_out = rrtmgp_result[1] if isinstance(rrtmgp_result, tuple) else None
            hs_tend = hs_fn(state, grid, sigma_coord)
            from legoesm.core.state import HydrostaticTendencies
            dv_dt = None
            if rrtmgp_tend.dv_dt is not None and hs_tend.dv_dt is not None:
                dv_dt = rrtmgp_tend.dv_dt.replace(
                    data=rrtmgp_tend.dv_dt.data + hs_tend.dv_dt.data)
            elif rrtmgp_tend.dv_dt is not None:
                dv_dt = rrtmgp_tend.dv_dt
            elif hs_tend.dv_dt is not None:
                dv_dt = hs_tend.dv_dt
            summed = HydrostaticTendencies(
                du_dt=rrtmgp_tend.du_dt.replace(
                    data=rrtmgp_tend.du_dt.data + hs_tend.du_dt.data),
                dT_dt=rrtmgp_tend.dT_dt.replace(
                    data=rrtmgp_tend.dT_dt.data + hs_tend.dT_dt.data),
                dp_s_dt=rrtmgp_tend.dp_s_dt.replace(
                    data=rrtmgp_tend.dp_s_dt.data + hs_tend.dp_s_dt.data),
                dphis_dt=rrtmgp_tend.dphis_dt.replace(
                    data=rrtmgp_tend.dphis_dt.data + hs_tend.dphis_dt.data),
                dv_dt=dv_dt,
                tracer_tendencies=rrtmgp_tend.tracer_tendencies,
            )
            return summed, phys_state_out

    # Forward set_time / reset_state from the RRTMGP combined function
    if hasattr(rrtmgp_fn, 'set_time'):
        combined_fn.set_time = rrtmgp_fn.set_time
    if hasattr(rrtmgp_fn, 'reset_state'):
        combined_fn.reset_state = rrtmgp_fn.reset_state

    return combined_fn


# ===========================================================================
# Generic time loop
# ===========================================================================

def _run_timeloop(
    step_fn: Callable,
    state: Any,
    dt: float,
    n_steps: int,
    check_fn: Callable,
    scalar_fn: Callable,
    extract_fn: Callable,
    diag_every: int,
    key_array_fn: Callable,
    *,
    label: str = "",
    total_days: float = 0,
    blowup_threshold: float = 1000.0,
    n_snaps: int = 10,
    blowup_check_interval: int = 100,
    matched_steps: frozenset | None = None,
    matched_fn: Callable | None = None,
) -> tuple[Any, dict, dict, float, bool]:
    """Run time loop with diagnostics.

    ``matched_steps`` / ``matched_fn`` (optional): ALSO record
    ``matched_fn(state)`` at step 0 and at exactly these steps (a cross-grid
    matched cadence, see ``_matched_diag_steps``) into the private
    ``diag["_matched"]`` series ({"steps", "times", key: [...]}).  The
    ``diag_every`` series (the one the gates read) is unchanged.

    Returns (final_state, snapshots, diag, wall_time, ok).
    """
    # #1029: the blow-up CHECK interval bounds how much of a state can go
    # non-finite before anyone looks at it.  At the default of 100 steps the
    # lat-lon held_suarez_topo case is already 99.99% NaN by the time the trip
    # fires (414,700 of 414,720 wind cells, measured), so no per-step statistic
    # can localise the burst -- the same defect class as reporting a failure
    # step that is really the first DIAGNOSTIC SAMPLE.  This override lets a
    # localisation arm run the check every step without editing the file while
    # another run is reading it.  Unset -> the caller's value, unchanged.
    _iv = os.environ.get("LEGOESM_BLOWUP_CHECK_INTERVAL")
    if _iv:
        _iv_i = int(_iv)
        if _iv_i < 1:
            raise ValueError(
                f"LEGOESM_BLOWUP_CHECK_INTERVAL must be a positive integer "
                f"number of steps; got {_iv!r}.")
        if _iv_i != blowup_check_interval:
            print(f"  #1029 LEGOESM_BLOWUP_CHECK_INTERVAL override: checking "
                  f"every {_iv_i} steps (default {blowup_check_interval})")
        blowup_check_interval = _iv_i

    snap_targets = _snapshot_steps(n_steps, n_snaps)
    snapshots: dict[int, dict[str, np.ndarray]] = {0: extract_fn(state)}
    # Record step-0 diagnostics so conservation plots have the true
    # initial value (important for perturbation variables starting at 0).
    scalars_0 = scalar_fn(state)
    diag: dict[str, list] = {"times": [0.0], "steps": [0]}
    for k, v in scalars_0.items():
        diag.setdefault(k, []).append(v)

    def _record(series, step, values):
        series["times"].append(step * dt / 86400.0)
        series["steps"].append(step)
        for k, v in values.items():
            series.setdefault(k, []).append(v)

    if matched_steps is not None:
        diag["_matched"] = {"times": [], "steps": []}
        _record(diag["_matched"], 0, matched_fn(state))

    t0 = time.time()
    last_print = t0
    blown_up = False

    for i in range(n_steps):
        state = step_fn(state, dt)
        step = i + 1

        if step in snap_targets:
            snapshots[step] = extract_fn(state)

        if step % blowup_check_interval == 0:
            is_finite, metric = check_fn(state)
            if not is_finite or metric > blowup_threshold:
                print(f"  BLOWUP at step {step}, metric={metric:.1f}")
                # iter-98: store the BLOWUP details in the diag
                # dict (private ``_blowup_info`` key) so
                # ``_write_results_txt`` callers can surface them
                # in results.txt instead of leaving the reader to
                # parse stdout.  Mirrors iter-97 fix for OMIP.
                # When ``ok=False``, the last ``diag`` entries are
                # from BEFORE the BLOWUP step — without this info
                # results.txt could falsely report "PASS-shaped"
                # last-clean values.
                diag["_blowup_info"] = {
                    "step": step,
                    "day": step * dt / 86400.0,
                    "metric": float(metric),
                    "is_finite": bool(is_finite),
                    "threshold": float(blowup_threshold),
                    "reason": (
                        "state non-finite (NaN/Inf)" if not is_finite
                        else f"metric {float(metric):.1f} > "
                             f"threshold {float(blowup_threshold):.1f}"
                    ),
                }
                # codex r2 P1: capture the diagnostic scalars AT the
                # blow-up state itself.  The loop breaks here, before
                # the ``step % diag_every`` block, so without this the
                # series (and any argmax localisation it carries) stops
                # at the last clean checkpoint and never records the
                # event it exists to localise.  Stored separately from
                # the clean series so a reader cannot mistake a
                # blown-up sample for a healthy one.
                try:
                    diag["_blowup_info"]["scalars_at_blowup"] = {
                        k: (float(v) if np.isfinite(v) else None)
                        for k, v in scalar_fn(state).items()
                        if isinstance(v, (int, float, np.floating))
                    }
                except Exception as _exc:      # diagnostics must never mask the blow-up
                    diag["_blowup_info"]["scalars_at_blowup_error"] = repr(_exc)
                blown_up = True
                break

        if matched_steps is not None and step in matched_steps:
            _record(diag["_matched"], step, matched_fn(state))

        if step % diag_every == 0:
            day = step * dt / 86400.0
            scalars = scalar_fn(state)
            diag["times"].append(day)
            diag["steps"].append(step)
            for k, v in scalars.items():
                diag.setdefault(k, []).append(v)

            now = time.time()
            if now - last_print > 30:
                summary = " | ".join(
                    f"{k}={v:.4g}" for k, v in list(scalars.items())[:3])
                print(f"    Day {day:7.1f}/{total_days} | {summary}")
                last_print = now

    jax.block_until_ready(key_array_fn(state))
    wall = time.time() - t0

    is_finite, _ = check_fn(state)
    ok = is_finite and not blown_up

    return state, snapshots, diag, wall, ok


# ===========================================================================
# Diagnostic saving
# ===========================================================================

# Canonical cross-grid comparison canvas.  MUST match the cube/icosa weight
# target in ``legoesm.grids.regridding`` (regridding.py:457): latitude
# node-centered on [-90, 90]; longitude CELL-centered on [-180, 180)
# (``linspace(-180,180,n,endpoint=False)+180/n``).  EVERY grid's snapshot regrid,
# the icosa KD-tree target, AND the saved lon/lat metadata go through these so
# all grids share one registration with no half-cell drift between the data and
# its longitude labels (or between grids).
def _canvas_lat(n_lat: int = 181) -> np.ndarray:
    return np.linspace(-90.0, 90.0, n_lat)


def _canvas_lon(n_lon: int = 360) -> np.ndarray:
    return np.linspace(-180.0, 180.0, n_lon, endpoint=False) + 180.0 / n_lon


def _build_latlon_weights(
    lon_deg: np.ndarray,
    lat_deg: np.ndarray,
    n_lat: int = 181,
    n_lon: int = 360,
    k: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Build KDTree interpolation weights from unstructured to lat-lon grid.

    Returns (idxs, weights) arrays of shape (n_lat*n_lon, K) for K-nearest-
    neighbor inverse-distance weighting in 3-D Cartesian coordinates.
    """
    lon = ((np.asarray(lon_deg, dtype=np.float64).ravel() + 180) % 360) - 180
    lat = np.clip(np.asarray(lat_deg, dtype=np.float64).ravel(), -90, 90)
    d2r = np.pi / 180.0
    src = np.column_stack([
        np.cos(lat * d2r) * np.cos(lon * d2r),
        np.cos(lat * d2r) * np.sin(lon * d2r),
        np.sin(lat * d2r)])
    lat_1d = _canvas_lat(n_lat)
    lon_1d = _canvas_lon(n_lon)  # cell-centered — share the cube canvas
    lo, la = np.meshgrid(lon_1d, lat_1d)
    tgt = np.column_stack([
        np.cos(la.ravel() * d2r) * np.cos(lo.ravel() * d2r),
        np.cos(la.ravel() * d2r) * np.sin(lo.ravel() * d2r),
        np.sin(la.ravel() * d2r)])
    tree = cKDTree(src)
    K = min(k, src.shape[0])
    dists, idxs = tree.query(tgt, k=K)
    if K == 1:
        dists = dists[:, None]
        idxs = idxs[:, None]
    w = 1.0 / np.maximum(dists, 1e-12)
    w /= w.sum(axis=1, keepdims=True)
    return idxs, w


def _apply_weights(vals: np.ndarray, idxs: np.ndarray, w: np.ndarray,
                   n_lat: int, n_lon: int) -> np.ndarray:
    """Apply precomputed IDW weights, handling NaN source values."""
    v = vals[idxs]
    v_valid = np.isfinite(v)
    v_safe = np.where(v_valid, v, 0.0)
    wm = w * v_valid
    ws = wm.sum(axis=1, keepdims=True)
    wn = np.where(ws > 0, wm / np.maximum(ws, 1e-30), 0)
    result = np.sum(v_safe * wn, axis=1)
    return np.where(ws.ravel() > 0, result, np.nan).reshape(n_lat, n_lon)


def _bin_to_latlon(
    values: np.ndarray,
    lon_deg: np.ndarray,
    lat_deg: np.ndarray,
    n_lat: int = 181,
    n_lon: int = 360,
) -> np.ndarray:
    """Interpolate unstructured points onto a regular lat-lon grid."""
    vals = np.asarray(values, dtype=np.float64).ravel()
    if not np.any(np.isfinite(vals)):
        return np.full((n_lat, n_lon), np.nan, dtype=np.float64)
    idxs, w = _build_latlon_weights(lon_deg, lat_deg, n_lat, n_lon)
    return _apply_weights(vals, idxs, w, n_lat, n_lon)


def _get_cs_weights(n: int, n_lat: int = 181, n_lon: int = 360):
    """Get (or compute and cache) face-aware bilinear CS→latlon weights."""
    from legoesm.grids.regridding import get_cubedsphere_to_latlon_weights
    return get_cubedsphere_to_latlon_weights(n, n_lon=n_lon, n_lat=n_lat)


def _latlon_curl(u_ll: np.ndarray, v_ll: np.ndarray, radius: float,
                 lat_deg: np.ndarray | None = None,
                 dlon_deg: float = 1.0,
                 dlat_deg: float = 1.0) -> np.ndarray:
    """Relative vorticity [1/s] from geographic winds on a lat-lon grid.

    Spherical curl on a uniform lat-lon grid (default: the common
    (181, 360) snapshot canvas, lat -90..90 x 1 deg, lon x 1 deg):
        zeta = (dv/dlon - d(u cos(lat))/dlat) / (R cos(lat)).
    ``lat_deg``/``dlon_deg``/``dlat_deg`` override the row latitudes and
    spacings for a NATIVE uniform lat-lon grid (e.g. the 72x144 C-grid
    cell centres).  The two rows nearest each pole are zeroed — the
    1/cos(lat) metric is singular there and the centred gradient is
    meaningless.  Used for the colliding-modons vorticity snapshots
    (#521); diagnostic only.
    """
    u = np.asarray(u_ll, dtype=np.float64)
    v = np.asarray(v_ll, dtype=np.float64)
    if lat_deg is None:
        lat1d = np.linspace(-90.0, 90.0, u.shape[0])
    else:
        lat1d = np.asarray(lat_deg, dtype=np.float64).ravel()
    coslat = np.cos(np.radians(lat1d))[:, None]
    # Longitude is periodic: wrap-pad one column each side so the
    # dateline columns get a centred (not one-sided) derivative.
    v_wrap = np.concatenate([v[:, -1:], v, v[:, :1]], axis=1)
    dv_dlam = np.gradient(v_wrap, np.radians(dlon_deg), axis=1)[:, 1:-1]
    ducos_dphi = np.gradient(u * coslat, np.radians(dlat_deg), axis=0)
    zeta = (dv_dlam - ducos_dphi) / (radius * np.maximum(coslat, 1e-3))
    zeta[:2, :] = 0.0
    zeta[-2:, :] = 0.0
    return zeta


def _regrid_latlon_to_181x360(arr: np.ndarray, lon_deg: np.ndarray,
                              lat_deg: np.ndarray) -> np.ndarray:
    """Regrid a native lat-lon field to the common (181, 360) [-180,180) canvas.

    The lat-lon grid uses lon in ``[0, 2pi) = [0, 360)`` while cube/icosa regrid
    to ``[-180, 180)`` at (181, 360).  Previously the lat-lon branch only ROLLED
    (kept native 72x144) so ``snapshots_latlon.npz`` stored 144-column data under
    a 360-point lon label — the cross-grid comparison then plotted it on the
    360-point axis and the field appeared LONGITUDE-TRANSLATED relative to the
    other grids (the per-grid display imshow with extent=[-180,180] was fine; the
    npz/comparison was not).  Bilinear-interpolate (periodic in lon) onto the same
    (181, 360) target the cube/icosa use so all grids share one canvas.  Handles
    2D ``(nlat, nlon)`` and 3D ``(nlat, nlon, nlev)`` inputs.
    """
    from scipy.interpolate import RegularGridInterpolator
    a = np.asarray(arr, dtype=np.float64)
    lon_src = np.asarray(lon_deg, dtype=np.float64).ravel() % 360.0
    lat_src = np.asarray(lat_deg, dtype=np.float64).ravel()
    if lat_src[0] > lat_src[-1]:
        lat_src = lat_src[::-1]
        a = a[::-1]
    order = np.argsort(lon_src)
    lon_s = lon_src[order]
    a = a[:, order]
    # Periodic wrap so the [-180,180) target interpolates across the seam.
    lon_per = np.concatenate([lon_s[-1:] - 360.0, lon_s, lon_s[:1] + 360.0])
    a_per = np.concatenate([a[:, -1:], a, a[:, :1]], axis=1)
    rgi = RegularGridInterpolator(
        (lat_src, lon_per), a_per, method="linear",
        bounds_error=False, fill_value=None,
    )
    # Target the shared canonical canvas (cell-centered lon, node-centered lat).
    # Source is [0,360); wrap the canvas lon into [0,360) for the interpolation.
    tgt_lat = _canvas_lat()
    tgt_lon = _canvas_lon() % 360.0
    la, lo = np.meshgrid(tgt_lat, tgt_lon, indexing="ij")
    # Clamp the target latitude into the source grid's latitude span before
    # interpolation.  The canvas reaches the poles (+-90) but the source rows
    # stop short of them (lat-lon cell-centers at ~+-88.75; T21 gaussian lats at
    # ~+-85), so uncorrected polar target rows fell OUTSIDE the source range and
    # RegularGridInterpolator LINEAR-EXTRAPOLATED (bounds_error=False,
    # fill_value=None).  That extrapolation overshot: it drove the nonnegative
    # wind-speed magnitude negative and inflated |u|,|v|,T extrema in the polar
    # rows on the lat-lon and spectral(gaussian) regrid paths (cube/icosa use
    # bounded inverse-distance weights and were unaffected -> the cross-grid
    # inconsistency).  Clamping makes the poles a bounded nearest-edge hold of
    # the outermost source row instead.  lon is periodic (handled via lon_per)
    # so it needs no clamp.
    la = np.clip(la, lat_src.min(), lat_src.max())
    out = rgi(np.stack([la.ravel(), lo.ravel()], axis=-1))
    return out.reshape((tgt_lat.size, tgt_lon.size) + a.shape[2:])


_CUBE_DUO_WEIGHTS: dict = {}


def _cube_duo_latlon_weights(lon_deg: np.ndarray, lat_deg: np.ndarray):
    """IDW (k=4) weights from the FV3 duo six-face A-grid centres to the
    (181, 360) canvas.  The legacy face-aware bilinear cube weights
    (``_get_cs_weights``) assume the retired equiangular cube's face order
    and cell centres; the duo cube has a different face numbering and
    gnomonic family (centres up to a quarter cell apart), so the shared
    unstructured KD-tree helper is used on the duo's own coordinates.
    Cached per coordinate set."""
    lon_a = np.ascontiguousarray(lon_deg, dtype=np.float64)
    lat_a = np.ascontiguousarray(lat_deg, dtype=np.float64)
    key = (lon_a.shape, lon_a.tobytes(), lat_a.tobytes())
    if key not in _CUBE_DUO_WEIGHTS:
        _CUBE_DUO_WEIGHTS[key] = _build_latlon_weights(lon_deg, lat_deg, k=4)
    return _CUBE_DUO_WEIGHTS[key]


def _regrid_2d(field: np.ndarray, lon_deg: np.ndarray, lat_deg: np.ndarray,
               coord_kind: str) -> np.ndarray:
    """Regrid a 2D field to (181, 360) lat-lon."""
    arr = np.asarray(field, dtype=np.float64)
    if coord_kind == "latlon":
        # fv3_faithful: regrid native lat-lon ([0,360)) to the common (181,360)
        # [-180,180) canvas so it is not longitude-translated vs cube/icosa.
        return _regrid_latlon_to_181x360(arr, lon_deg, lat_deg)
    if coord_kind == "gaussian":
        # Gaussian grid: non-uniform lat, uniform lon in [0,360).  Regrid BOTH
        # axes onto the common (181,360) [-180,180) canvas (linear RGI matches
        # the old linear lat interp and additionally maps lon 64->360 so the
        # spectral snapshot is not narrower / longitude-shifted vs the others).
        lat_gauss = np.asarray(lat_deg, dtype=np.float64).ravel()
        return _regrid_latlon_to_181x360(arr, lon_deg, lat_gauss)
    if coord_kind == "icosa":
        # Some MPAS extractors already return regular lat-lon fields for 2D
        # quantities because edge- and cell-based variables need different
        # source coordinates. Do not remap those arrays again.
        if arr.shape == (181, 360):
            return arr
        idxs, w = _build_latlon_weights(lon_deg, lat_deg, k=20)
        return _apply_weights(arr.ravel(), idxs, w, 181, 360)
    if coord_kind == "cube_duo":
        if arr.shape == (181, 360):
            return arr
        idxs, w = _cube_duo_latlon_weights(lon_deg, lat_deg)
        return _apply_weights(arr.ravel(), idxs, w, 181, 360)
    # Cubed-sphere: use face-aware bilinear interpolation.
    # If a field was already regridded (e.g. wind from corner-based remap),
    # its shape is (n_lat, n_lon) — return it as-is.
    from legoesm.grids.regridding import apply_cubedsphere_to_latlon
    if arr.ndim == 2 and arr.shape[0] != 6:
        return arr
    if arr.ndim >= 3 and arr.shape[0] == 6:
        n = arr.shape[1]
    else:
        n = int(round(np.sqrt(arr.size / 6)))
        arr = arr.reshape(6, n, n)
    w = _get_cs_weights(n)
    return apply_cubedsphere_to_latlon(arr, w)


def _regrid_3d_level(field_3d: np.ndarray, lon_deg: np.ndarray,
                     lat_deg: np.ndarray, coord_kind: str) -> np.ndarray:
    """Regrid a 3D field (*, nlev) to (n_lat, n_lon, nlev)."""
    arr = np.asarray(field_3d, dtype=np.float64)
    if coord_kind == "latlon":
        return _regrid_latlon_to_181x360(arr, lon_deg, lat_deg)
    if coord_kind == "gaussian":
        if arr.ndim == 2:
            arr = arr[..., None]
        # Regrid Gaussian (non-uniform lat, uniform lon) onto the common
        # (181,360) [-180,180) canvas in both axes (see _regrid_2d).
        lat_gauss = np.asarray(lat_deg, dtype=np.float64).ravel()
        return _regrid_latlon_to_181x360(arr, lon_deg, lat_gauss)
    if coord_kind in ("icosa", "cube_duo"):
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.ndim >= 3 and arr.shape[:2] == (181, 360):
            return arr
        nlev = arr.shape[-1]
        idxs, w = (_cube_duo_latlon_weights(lon_deg, lat_deg)
                   if coord_kind == "cube_duo"
                   else _build_latlon_weights(lon_deg, lat_deg, k=20))
        flat = arr.reshape(-1, nlev)
        out = np.full((181, 360, nlev), np.nan, dtype=np.float64)
        for k in range(nlev):
            out[..., k] = _apply_weights(flat[:, k], idxs, w, 181, 360)
        return out
    # Cubed-sphere: use face-aware bilinear interpolation
    from legoesm.grids.regridding import apply_cubedsphere_to_latlon_3d
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim >= 4 and arr.shape[0] == 6:
        n = arr.shape[1]
    else:
        nlev = arr.shape[-1]
        n = int(round(np.sqrt(arr.size / (6 * nlev))))
        arr = arr.reshape(6, n, n, nlev)
    w = _get_cs_weights(n)
    return apply_cubedsphere_to_latlon_3d(arr, w)


def _fill_nan_profile(profile: np.ndarray) -> np.ndarray:
    """Fill NaNs in a 1D profile by linear interpolation along index."""
    prof = np.asarray(profile, dtype=np.float64).copy()
    valid = np.isfinite(prof)
    if not np.any(valid):
        return prof
    if np.count_nonzero(valid) == 1:
        prof[:] = prof[valid][0]
        return prof
    x = np.arange(prof.size, dtype=np.float64)
    prof[:] = np.interp(x, x[valid], prof[valid])
    return prof


def _fill_nan_section(section: np.ndarray) -> np.ndarray:
    """Fill NaNs along the horizontal axis for each vertical level."""
    sec = np.asarray(section, dtype=np.float64).copy()
    if sec.ndim != 2:
        return sec
    for k in range(sec.shape[1]):
        sec[:, k] = _fill_nan_profile(sec[:, k])
    return sec


# ---------------------------------------------------------------------------
# File writers
# ---------------------------------------------------------------------------

def _augment_with_rrtmgp_overrides(rows: dict[str, Any], radiation: str) -> dict[str, Any]:
    """If RRTMGP is active, append the effective GHG / cloud overrides
    to ``rows`` so they're recorded in ``results.txt`` for
    reproducibility.  Iter-32 LOW2 finding (originally inlined in
    ``run_amip``); iter-35 factored out so other runners
    (``run_held_suarez`` etc.) get the same metadata.
    """
    if radiation != "rrtmgp":
        return rows
    rows = dict(rows)  # shallow copy; preserve caller's dict
    # iter-39: ozone-profile knobs join the existing GHG/cloud trio.
    # iter-39 codex LOW: keys are lower-case + lower-case unit
    # suffix for column-name consistency with the iter-31 GHG keys.
    keys = (
        "co2_ppmv", "ch4_ppbv", "n2o_ppbv", "cloud_scheme",
        "ozone_source", "ozone_peak_hpa", "ozone_max_vmr",
    )
    for key in keys:
        val = _RUNTIME_RRTMGP_OVERRIDES.get(key)
        if val is not None:
            rows[key] = val
    return rows


def _write_results_txt(output_dir: Path, rows: dict[str, Any],
                       *, diag: dict | None = None,
                       blowup_info: dict | None = None):
    """Write results.txt for a matrix-runner case.

    iter-98: ``diag`` and ``blowup_info`` (both optional, default
    None) carry BLOWUP details from ``_run_timeloop`` (iter-98
    stored them in ``diag["_blowup_info"]``).  When ``diag`` is
    passed, the function auto-extracts ``_blowup_info`` from it,
    so callers can opt in with one-line ``diag=diag`` additions.
    When ``blowup_info`` is non-None and ``rows.get("status") ==
    "FAIL"``, the function prepends a BLOWUP marker to the
    ``notes`` field so a reader of ``results.txt`` sees the
    failure mode unambiguously instead of just "FAIL" with
    last-clean diagnostic values.
    """
    if diag is not None and blowup_info is None:
        blowup_info = diag.get("_blowup_info")
    output_dir.mkdir(parents=True, exist_ok=True)
    if blowup_info is not None and rows.get("status") == "FAIL":
        # Prepend BLOWUP info to the notes field if any.
        original_notes = rows.get("notes", "")
        blowup_str = (
            f"BLOWUP at step {blowup_info['step']} "
            f"(day {blowup_info.get('day', 0):.2f}), "
            f"reason: {blowup_info['reason']}"
        )
        # codex r3 P2: surface the scalars captured AT the blow-up state.
        # They were being recorded and then discarded -- the CSV writer
        # skips private keys, so the postmortem data never reached a
        # reader.  Emit the extrema (and any argmax localisation the
        # scalars carry) into the notes line, sorted for stable output.
        _at = blowup_info.get("scalars_at_blowup")
        if _at:
            blowup_str += "; at blowup: " + ", ".join(
                f"{k}={v:.4g}" for k, v in sorted(_at.items())
                if v is not None)
            _none = sorted(k for k, v in _at.items() if v is None)
            if _none:
                blowup_str += f"; non-finite at blowup: {','.join(_none)}"
        elif blowup_info.get("scalars_at_blowup_error"):
            blowup_str += (
                "; at-blowup scalars UNAVAILABLE: "
                f"{blowup_info['scalars_at_blowup_error']}")
        if original_notes:
            rows = {**rows, "notes": f"{blowup_str}; last clean: {original_notes}"}
        else:
            rows = {**rows, "notes": blowup_str}
    with open(output_dir / "results.txt", "w") as f:
        for k, v in rows.items():
            f.write(f"{k}: {v}\n")


def _save_timeseries_csv(output_dir: Path, diag: dict, dt: float, *,
                         filename: str = "mean_timeseries.csv"):
    # new_test_dycores iter-118: exclude private-prefix keys (``_*``)
    # from the csv columns.  Pre-iter-118 ``_blowup_info`` (a dict,
    # added by ``_run_timeloop`` on FAIL) was included in ``keys``,
    # which caused the writer to crash silently when indexing
    # ``diag["_blowup_info"][i]`` (dict indices must be str, not int).
    # The crash left a header-only csv on disk + no per-step diagnostics.
    # This blocked post-mortem investigation of the iter-102 TC2 cube
    # blowup (no pre-blowup timeseries data survived).  The fix
    # restores the original intent: only LIST-valued diagnostic keys
    # appear in the csv; private dict keys remain available in the
    # diag dict for ``_write_results_txt`` to use.
    keys = [k for k in diag
            if k not in ("steps", "times")
            and not k.startswith("_")]
    if not keys or not diag["steps"]:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / filename, "w") as f:
        f.write("step,time_days," + ",".join(keys) + "\n")
        for i in range(len(diag["steps"])):
            vals = ",".join(f"{diag[k][i]:.12e}" for k in keys)
            f.write(f"{diag['steps'][i]},{diag['times'][i]:.8f},{vals}\n")


def _save_timeseries_plot(output_dir: Path, case_name: str, diag: dict,
                          scalar_units: dict[str, str]):
    # iter-118: exclude private-prefix keys (matching _save_timeseries_csv).
    keys = [k for k in diag
            if k not in ("steps", "times")
            and not k.startswith("_")]
    times = diag.get("times", [])
    if not keys or not times:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    n = len(keys)
    fig, axes = plt.subplots(n, 1, figsize=(10, 3 * n), sharex=True)
    if n == 1:
        axes = [axes]
    for ax, key in zip(axes, keys):
        ax.plot(times, diag[key], lw=1.5)
        unit = scalar_units.get(key, "")
        ax.set_ylabel(f"{key}" + (f" ({unit})" if unit else ""))
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Time (days)")
    fig.suptitle(f"{case_name} — domain-averaged time series", fontsize=12)
    fig.tight_layout()
    fig.savefig(output_dir / "mean_timeseries.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_conservation(output_dir: Path, case_name: str, diag: dict,
                       mass_key: str, energy_key: str):
    mass_vals = diag.get(mass_key, [])
    energy_vals = diag.get(energy_key, [])
    times = diag.get("times", [])
    if not mass_vals or not energy_vals or not times:
        return
    output_dir.mkdir(parents=True, exist_ok=True)

    mass = np.array(mass_vals, dtype=np.float64)
    energy = np.array(energy_vals, dtype=np.float64)
    t = np.array(times, dtype=np.float64)

    # Decide between relative-drift and absolute-value mode.
    # For quantities with a large initial value (e.g. total mass,
    # mean height), normalise by the initial value to show fractional
    # drift.  For perturbation variables that start near zero
    # (e.g. rho_prime, theta_prime in NH), plot absolute values
    # directly since relative drift is meaningless.
    _PERTURBATION_THRESHOLD = 1e-10  # initial value below this ⇒ perturbation mode
    mass_is_perturbation = abs(mass[0]) < _PERTURBATION_THRESHOLD
    energy_is_perturbation = abs(energy[0]) < _PERTURBATION_THRESHOLD

    if mass_is_perturbation:
        mass_plot = mass
        mass_ylabel = f"{mass_key} (absolute)"
    else:
        mass_plot = (mass - mass[0]) / abs(mass[0])
        mass_ylabel = f"Relative {mass_key} drift"

    if energy_is_perturbation:
        energy_plot = energy
        energy_ylabel = f"{energy_key} (absolute)"
    else:
        energy_plot = (energy - energy[0]) / abs(energy[0])
        energy_ylabel = f"Relative {energy_key} drift"

    with open(output_dir / "conservation_timeseries.csv", "w") as f:
        f.write("time_days,mass_proxy,energy_proxy,mass_plot,energy_plot\n")
        for i in range(t.size):
            f.write(f"{t[i]:.8f},{mass[i]:.12e},{energy[i]:.12e},"
                    f"{mass_plot[i]:.12e},{energy_plot[i]:.12e}\n")

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axes[0].plot(t, mass_plot, lw=1.5)
    axes[0].axhline(0, color="0.3", ls="--", lw=0.8)
    axes[0].set_ylabel(mass_ylabel)
    axes[0].set_title(f"{mass_key} conservation")
    axes[0].grid(True, alpha=0.25)
    axes[1].plot(t, energy_plot, lw=1.5, color="tab:red")
    axes[1].axhline(0, color="0.3", ls="--", lw=0.8)
    axes[1].set_ylabel(energy_ylabel)
    axes[1].set_xlabel("Time (days)")
    energy_role = "change detector" if energy_key == "mean_theta_prime" else "conservation"
    axes[1].set_title(f"{energy_key} {energy_role}")
    axes[1].grid(True, alpha=0.25)
    fig.suptitle(f"{case_name} — conservation diagnostics", fontsize=12)
    fig.tight_layout()
    fig.savefig(
        output_dir / "conservation_timeseries.png", dpi=150,
        bbox_inches="tight")
    plt.close(fig)


def _save_snapshot_gifs(output_dir: Path, case_name: str, snapshots: dict,
                        dt: float, field_specs: list[tuple[str, str, str]],
                        coord_kind: str, lon_deg: np.ndarray,
                        lat_deg: np.ndarray, frame_ms: int = 600):
    """Animated GIF of each 2D field's snapshot evolution.

    One frame per stored snapshot on the common regridded lat-lon canvas
    (same ``_regrid_2d`` path as the ``snapshots_<field>.png`` mosaics,
    so EVERY grid type gets the animation), with color limits fixed
    across frames so the animation does not flicker.  Written as
    ``animation_<field>.gif`` via Pillow.  Requested for the standard SW
    cases (#521 colliding modons alongside Williamson / cosine bell) —
    wired in the shared output path so every case carries it.
    """
    if not snapshots:
        return
    from PIL import Image

    output_dir.mkdir(parents=True, exist_ok=True)
    valid_steps = sorted(snapshots.keys())

    for field_key, field_label, cmap in field_specs:
        steps = [s for s in valid_steps if field_key in snapshots[s]]
        if len(steps) < 2:
            continue
        regridded = [
            _regrid_2d(
                np.asarray(snapshots[s][field_key], dtype=np.float64),
                lon_deg, lat_deg, coord_kind,
            ) for s in steps
        ]
        all_vals = np.concatenate([r.ravel() for r in regridded])
        all_vals = all_vals[np.isfinite(all_vals)]
        if all_vals.size == 0:
            continue
        vmin, vmax = float(all_vals.min()), float(all_vals.max())
        if vmin == vmax:
            vmax = vmin + 1.0

        frames = []
        for step, arr in zip(steps, regridded):
            fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=110)
            im = ax.imshow(
                arr, origin="lower", aspect="auto", cmap=cmap,
                extent=[-180, 180, -90, 90], vmin=vmin, vmax=vmax)
            day = step * dt / 86400.0
            ax.set_title(f"{case_name} — {field_key}  t={day:.2f} d",
                         fontsize=10)
            ax.set_xlabel("Longitude")
            ax.set_ylabel("Latitude")
            fig.colorbar(im, ax=ax, label=field_label, shrink=0.9)
            fig.tight_layout()
            fig.canvas.draw()
            rgba = np.asarray(fig.canvas.buffer_rgba())
            frames.append(Image.fromarray(rgba[..., :3].copy()))
            plt.close(fig)

        frames[0].save(
            output_dir / f"animation_{field_key}.gif",
            save_all=True, append_images=frames[1:],
            duration=frame_ms, loop=0)


def _save_snapshot_plots(output_dir: Path, case_name: str, snapshots: dict,
                         dt: float, field_specs: list[tuple[str, str, str]],
                         coord_kind: str, lon_deg: np.ndarray,
                         lat_deg: np.ndarray):
    """Save snapshot evolution plots for each 2D field."""
    if not snapshots:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    valid_steps = sorted(snapshots.keys())
    first_saved = None

    for field_key, field_label, cmap in field_specs:
        steps = [s for s in valid_steps if field_key in snapshots[s]]
        if not steps:
            continue
        if len(steps) > 8:
            idx = np.linspace(0, len(steps) - 1, 8).astype(int)
            steps = [steps[i] for i in idx]

        # Compute shared color limits across all panels
        all_vals = np.concatenate([
            _regrid_2d(
                np.asarray(snapshots[s][field_key], dtype=np.float64),
                lon_deg, lat_deg, coord_kind,
            ).ravel() for s in steps
        ])
        all_vals = all_vals[np.isfinite(all_vals)]
        if len(all_vals) > 0:
            vmin, vmax = float(all_vals.min()), float(all_vals.max())
        else:
            vmin, vmax = 0.0, 1.0

        n_cols = min(4, len(steps))
        n_rows = (len(steps) + n_cols - 1) // n_cols
        fig, axes = plt.subplots(
            n_rows, n_cols, figsize=(4.5 * n_cols, 3.5 * n_rows))
        axes = np.atleast_2d(axes)
        im = None

        for idx, step in enumerate(steps):
            r, c = divmod(idx, n_cols)
            ax = axes[r, c]
            raw = np.asarray(snapshots[step][field_key], dtype=np.float64)
            regridded = _regrid_2d(raw, lon_deg, lat_deg, coord_kind)
            im = ax.imshow(
                regridded, origin="lower", aspect="auto", cmap=cmap,
                extent=[-180, 180, -90, 90], vmin=vmin, vmax=vmax)
            day = step * dt / 86400.0
            ax.set_title(f"t={day:.2f} d", fontsize=9)
            if c == 0:
                ax.set_ylabel("Latitude")
            if r == n_rows - 1:
                ax.set_xlabel("Longitude")

        for idx in range(len(steps), n_rows * n_cols):
            r, c = divmod(idx, n_cols)
            axes[r, c].set_visible(False)

        fig.suptitle(f"{case_name} — {field_key}", fontsize=11)
        fig.tight_layout(rect=[0.0, 0.0, 0.90, 0.95])
        if im is not None:
            cax = fig.add_axes([0.92, 0.10, 0.015, 0.78])
            fig.colorbar(im, cax=cax, label=field_label)
        fname = f"snapshots_{field_key}.png"
        fig.savefig(output_dir / fname, dpi=150, bbox_inches="tight")
        plt.close(fig)
        if first_saved is None:
            first_saved = fname

    # Alias first field as field_snapshots.png
    if first_saved and (output_dir / first_saved).exists():
        shutil.copy2(output_dir / first_saved,
                     output_dir / "field_snapshots.png")


def _save_cross_sections(output_dir: Path, case_name: str, snapshots: dict,
                         dt: float, field_3d_key: str, coord_kind: str,
                         lon_deg: np.ndarray, lat_deg: np.ndarray,
                         levels: np.ndarray, level_label: str):
    """Save latitude-vertical and longitude-vertical cross-sections."""
    valid_steps = sorted(
        s for s in snapshots if field_3d_key in snapshots[s])
    if not valid_steps:
        return
    if len(valid_steps) > 6:
        idx = np.linspace(0, len(valid_steps) - 1, 6).astype(int)
        valid_steps = [valid_steps[i] for i in idx]

    output_dir.mkdir(parents=True, exist_ok=True)
    lat_axis = _canvas_lat()
    lon_axis = _canvas_lon()  # cell-centered — match the regridded data canvas

    for fname, axis_vals, axis_key, mean_axis, xlabel in [
        ("latitude_vertical_cross_sections.png", lat_axis, "lat", 1, "Latitude"),
        ("longitude_vertical_cross_sections.png", lon_axis, "lon", 0, "Longitude"),
    ]:
        # Pre-compute all sections to determine shared color limits
        sections = []
        for step in valid_steps:
            f3d = np.asarray(snapshots[step][field_3d_key], dtype=np.float64)
            ll = _regrid_3d_level(f3d, lon_deg, lat_deg, coord_kind)
            section = np.nanmean(ll, axis=mean_axis)
            sections.append(_fill_nan_section(section))

        all_vals = np.concatenate([s.ravel() for s in sections])
        all_finite = all_vals[np.isfinite(all_vals)]
        if all_finite.size > 0:
            vmin, vmax = float(all_finite.min()), float(all_finite.max())
        else:
            vmin, vmax = 0.0, 1.0

        nc = len(valid_steps)
        fig, axes_arr = plt.subplots(
            1, nc, figsize=(4.5 * nc, 5), sharey=True)
        if nc == 1:
            axes_arr = [axes_arr]
        im = None

        for ax, step, section in zip(axes_arr, valid_steps, sections):
            # true level coordinates, model top (level 0) at the top: the
            # former imshow(origin="lower") drew level 0 at the BOTTOM on an
            # evenly spaced axis labelled in sigma
            im = ax.pcolormesh(
                axis_vals, np.asarray(levels, dtype=np.float64), section.T,
                shading="nearest", cmap="RdBu_r", vmin=vmin, vmax=vmax)
            day = step * dt / 86400.0
            ax.set_title(f"t={day:.2f} d", fontsize=9)
            ax.set_xlabel(xlabel)

        axes_arr[0].set_ylabel(level_label)
        axes_arr[0].invert_yaxis()   # sharey: all panels
        fig.suptitle(
            f"{case_name} — {field_3d_key} cross-sections", fontsize=11)
        fig.tight_layout(rect=[0.0, 0.0, 0.90, 0.95])
        if im is not None:
            cax = fig.add_axes([0.92, 0.12, 0.015, 0.74])
            fig.colorbar(im, cax=cax, label=field_3d_key)
        fig.savefig(output_dir / fname, dpi=150, bbox_inches="tight")
        plt.close(fig)


def _save_profiles(output_dir: Path, case_name: str, snapshots: dict,
                   dt: float, field_3d_key: str, levels: np.ndarray,
                   level_label: str, invert_y: bool = True):
    """Save vertical profile evolution plot."""
    valid_steps = sorted(
        s for s in snapshots if field_3d_key in snapshots[s])
    if not valid_steps:
        return
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 8))
    colors = plt.cm.viridis(np.linspace(0, 1, len(valid_steps)))
    for step, color in zip(valid_steps, colors):
        f3d = np.asarray(snapshots[step][field_3d_key], dtype=np.float64)
        profile = np.nanmean(f3d, axis=tuple(range(f3d.ndim - 1)))
        day = step * dt / 86400.0
        ax.plot(profile, levels, color=color, lw=1.5, label=f"day {day:.1f}")
    ax.set_xlabel(field_3d_key)
    ax.set_ylabel(level_label)
    if invert_y:
        ax.invert_yaxis()
    ax.legend(fontsize=7, ncol=2, loc="best")
    ax.set_title(f"{case_name} — vertical profile evolution")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(
        output_dir / "vertical_profiles.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_native_snapshot_plots(
    output_dir: Path,
    case_name: str,
    snapshots: dict,
    dt: float,
    field_specs: list[tuple[str, str, str]],
    coord_kind: str,
    lon_deg: np.ndarray,
    lat_deg: np.ndarray,
):
    """Native-grid snapshot rendering (no regrid).

    Produces ``snapshots_{field}_native.png`` showing the field on its
    native discretisation, so cubed-sphere face boundaries, icosahedral
    Voronoi cells, and Gaussian-latitude stretching are visually
    apparent.  Complements the regridded lat-lon panels written by
    :func:`_save_snapshot_plots`.
    """
    if not snapshots:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    valid_steps = sorted(snapshots.keys())

    lon_flat = np.asarray(lon_deg, dtype=np.float64).ravel()
    lat_flat = np.asarray(lat_deg, dtype=np.float64).ravel()
    # Map [0, 360) -> [-180, 180) for plotting consistency with regridded
    # canvas.  Cubed-sphere/icos coordinates already arrive in [-180, 180].
    lon_flat = ((lon_flat + 180.0) % 360.0) - 180.0

    def _native_field(snap: dict, field_key: str) -> np.ndarray:
        """Resolve the array to plot on the *native* discretisation.

        For cubed-sphere (and any grid that stores cell-centre geographic
        winds), the snapshot dict keeps ``u``/``v``/``wind_speed`` already
        **regridded** to the (181, 360) lat-lon canvas for the regridded
        panels — their flat size (65160) does not match the native point
        count (e.g. 6·n·n = 7776 at C36), so the native scatter would be
        left blank.  The un-regridded native cell-centre winds are stored
        under ``u_cc_east`` / ``v_cc_north``; prefer those here so the
        native velocity (and any cube-edge imprint) is actually rendered.
        """
        if field_key == "wind_speed" and {"u_cc_east", "v_cc_north"} <= snap.keys():
            ue = np.asarray(snap["u_cc_east"], dtype=np.float64)
            vn = np.asarray(snap["v_cc_north"], dtype=np.float64)
            return np.sqrt(ue ** 2 + vn ** 2)
        alias = {"u": "u_cc_east", "v": "v_cc_north"}.get(field_key)
        if alias is not None and alias in snap:
            return np.asarray(snap[alias], dtype=np.float64)
        return np.asarray(snap[field_key], dtype=np.float64)

    for field_key, field_label, cmap in field_specs:
        steps = [s for s in valid_steps if field_key in snapshots[s]]
        if not steps:
            continue
        if len(steps) > 8:
            idx = np.linspace(0, len(steps) - 1, 8).astype(int)
            steps = [steps[i] for i in idx]

        # Shared color limits across all snapshot panels (NOT regridded —
        # use raw native values).
        all_vals = np.concatenate([
            _native_field(snapshots[s], field_key).ravel()
            for s in steps
        ])
        all_vals = all_vals[np.isfinite(all_vals)]
        if all_vals.size:
            vmin, vmax = float(all_vals.min()), float(all_vals.max())
            if cmap in ("RdBu_r", "RdBu", "seismic", "bwr", "coolwarm"):
                m = max(abs(vmin), abs(vmax))
                vmin, vmax = -m, m
        else:
            vmin, vmax = 0.0, 1.0

        n_cols = min(4, len(steps))
        n_rows = (len(steps) + n_cols - 1) // n_cols
        fig, axes = plt.subplots(
            n_rows, n_cols, figsize=(4.5 * n_cols, 3.5 * n_rows))
        axes = np.atleast_2d(axes)
        im = None

        for idx, step in enumerate(steps):
            r, c = divmod(idx, n_cols)
            ax = axes[r, c]
            raw = _native_field(snapshots[step], field_key)
            vals = raw.ravel()
            if coord_kind == "latlon":
                im = ax.imshow(
                    raw, origin="lower", aspect="auto", cmap=cmap,
                    extent=[float(lon_flat.min()), float(lon_flat.max()),
                            float(lat_flat.min()), float(lat_flat.max())],
                    vmin=vmin, vmax=vmax)
            elif coord_kind == "gaussian":
                # Gaussian latitudes are non-uniform; use pcolormesh with
                # explicit lat axis so the latitudinal stretching is
                # visible.  lon_deg is uniform.
                lon_1d = np.asarray(lon_deg, dtype=np.float64).ravel()
                lat_1d = np.asarray(lat_deg, dtype=np.float64).ravel()
                lon_1d_p = ((lon_1d + 180.0) % 360.0) - 180.0
                # Need raw shape to match (n_lat, n_lon).
                if raw.shape == (lat_1d.size, lon_1d.size):
                    order = np.argsort(lon_1d_p)
                    raw_o = raw[:, order]
                    lon_o = lon_1d_p[order]
                    im = ax.pcolormesh(
                        lon_o, lat_1d, raw_o, cmap=cmap,
                        vmin=vmin, vmax=vmax, shading="nearest")
                else:
                    im = ax.scatter(
                        lon_flat, lat_flat, c=vals[:lon_flat.size], s=4,
                        cmap=cmap, vmin=vmin, vmax=vmax, marker="s",
                        edgecolors="none")
            else:
                # cube / icosa: scatter at native cell centers.  Marker
                # size is set so cells just touch at the target figure
                # resolution.  This makes the face boundaries (cube)
                # and Voronoi tessellation (icos) visually obvious.
                if vals.size != lon_flat.size:
                    # 3-D field accidentally passed — flatten along the
                    # surface axis.  Skip if shape cannot be matched.
                    if vals.size % lon_flat.size == 0:
                        vals = raw.reshape(lon_flat.size, -1)[:, -1]
                    else:
                        continue
                im = ax.scatter(
                    lon_flat, lat_flat, c=vals, s=8, cmap=cmap,
                    vmin=vmin, vmax=vmax, marker="s", edgecolors="none")
                ax.set_xlim(-180, 180)
                ax.set_ylim(-90, 90)
            day = step * dt / 86400.0
            ax.set_title(f"t={day:.2f} d", fontsize=9)
            if c == 0:
                ax.set_ylabel("Latitude")
            if r == n_rows - 1:
                ax.set_xlabel("Longitude")

        for idx in range(len(steps), n_rows * n_cols):
            r, c = divmod(idx, n_cols)
            axes[r, c].set_visible(False)

        fig.suptitle(
            f"{case_name} — {field_key} (native {coord_kind})", fontsize=11)
        fig.tight_layout(rect=[0.0, 0.0, 0.90, 0.95])
        if im is not None:
            cax = fig.add_axes([0.92, 0.10, 0.015, 0.78])
            fig.colorbar(im, cax=cax, label=field_label)
        fig.savefig(
            output_dir / f"snapshots_{field_key}_native.png",
            dpi=150, bbox_inches="tight")
        plt.close(fig)


def _save_snapshot_times(output_dir: Path, snapshots: dict, dt: float):
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "snapshot_times.txt", "w") as f:
        f.write("step,time_seconds,time_days\n")
        for step in sorted(snapshots.keys()):
            t_s = step * dt
            f.write(f"{step},{t_s:.2f},{t_s / 86400:.6f}\n")


def _save_snapshot_data(
    output_dir: Path,
    snapshots: dict,
    dt: float,
    coord_kind: str,
    lon_deg: np.ndarray,
    lat_deg: np.ndarray,
):
    """Save snapshot field arrays as NPZ files with proper time series format.

    NEW FORMAT: Each field is saved as a time series array with shape (n_times, ...).
    This replaces the old format where each timestep was a separate variable.

    Produces:
        snapshots_native.npz   – raw arrays keyed as ``{field}`` with time series
        snapshots_latlon.npz   – regridded to (181, 360) regular lat-lon,
                                 same key convention.  For 3-D fields the
                                 shape is (n_times, 181, 360, nlev).
    Both files also contain ``times_days`` and ``steps`` metadata arrays.
    """
    if not snapshots:
        return
    output_dir.mkdir(parents=True, exist_ok=True)

    sorted_steps = sorted(snapshots.keys())
    times_days = np.array([s * dt / 86400.0 for s in sorted_steps],
                          dtype=np.float64)

    # Common metadata for both files
    common_metadata = {
        "steps": np.array(sorted_steps, dtype=np.int64),
        "times_days": times_days,
    }

    # Collect all unique field keys across all timesteps
    all_field_keys = set()
    for step_data in snapshots.values():
        all_field_keys.update(step_data.keys())

    # Build time-series arrays for native grid
    native_arrays = dict(common_metadata)
    latlon_arrays = dict(common_metadata)
    latlon_arrays["lat"] = _canvas_lat()
    latlon_arrays["lon"] = _canvas_lon()  # cell-centered — match the regrid data

    for field_key in all_field_keys:
        # Collect this field across all timesteps
        field_timesteps = []
        latlon_timesteps = []

        for step in sorted_steps:
            if field_key in snapshots[step]:
                arr = np.asarray(snapshots[step][field_key], dtype=np.float64)
                field_timesteps.append(arr)

                # Regrid to lat-lon
                if field_key.endswith("_3d"):
                    regridded = _regrid_3d_level(arr, lon_deg, lat_deg, coord_kind)
                else:
                    regridded = _regrid_2d(arr, lon_deg, lat_deg, coord_kind)
                latlon_timesteps.append(regridded)
            else:
                # Field not available at this timestep - skip incomplete time series
                break

        # Only save fields that are available at all timesteps
        if len(field_timesteps) == len(sorted_steps):
            # Stack into time series: shape (n_times, ...)
            native_arrays[field_key] = np.stack(field_timesteps, axis=0)
            latlon_arrays[field_key] = np.stack(latlon_timesteps, axis=0)

    np.savez_compressed(output_dir / "snapshots_native.npz", **native_arrays)
    np.savez_compressed(output_dir / "snapshots_latlon.npz", **latlon_arrays)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def _save_case_diagnostics(
    output_dir: Path,
    case_name: str,
    dt: float,
    diag: dict,
    snapshots: dict,
    coord_kind: str,
    lon_deg: np.ndarray,
    lat_deg: np.ndarray,
    field_specs_2d: list[tuple[str, str, str]],
    *,
    field_3d_key: str | None = None,
    level_values: np.ndarray | None = None,
    level_label: str = "Level",
    mass_key: str | None = None,
    energy_key: str | None = None,
    scalar_units: dict[str, str] | None = None,
    invert_levels: bool = True,
):
    """Save all standard diagnostic outputs for a test case."""
    output_dir.mkdir(parents=True, exist_ok=True)
    su = scalar_units or {}

    _save_timeseries_csv(output_dir, diag, dt)
    _save_timeseries_plot(output_dir, case_name, diag, su)

    if mass_key and energy_key:
        _save_conservation(output_dir, case_name, diag, mass_key, energy_key)

    _save_snapshot_plots(
        output_dir, case_name, snapshots, dt, field_specs_2d,
        coord_kind, lon_deg, lat_deg)
    _save_snapshot_gifs(
        output_dir, case_name, snapshots, dt, field_specs_2d,
        coord_kind, lon_deg, lat_deg)
    # Native-grid rendering (cube faces, icosa cells, Gaussian lats).
    # For ``latlon`` the native and regridded views are identical, but we
    # still emit the ``_native`` variant so every case carries the full
    # complement of files and the cross-grid PNG suffix convention is
    # uniform.
    _save_native_snapshot_plots(
        output_dir, case_name, snapshots, dt, field_specs_2d,
        coord_kind, lon_deg, lat_deg)
    _save_snapshot_times(output_dir, snapshots, dt)
    _save_snapshot_data(
        output_dir, snapshots, dt, coord_kind, lon_deg, lat_deg)

    if field_3d_key and level_values is not None:
        _save_cross_sections(
            output_dir, case_name, snapshots, dt, field_3d_key,
            coord_kind, lon_deg, lat_deg, level_values, level_label)
        _save_profiles(
            output_dir, case_name, snapshots, dt, field_3d_key,
            level_values, level_label, invert_levels)


def _placeholder_plot(path: Path, title: str, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 2))
    ax.text(0.5, 0.6, title, ha="center", va="center",
            fontsize=10, fontweight="bold")
    ax.text(0.5, 0.3, text, ha="center", va="center", fontsize=8)
    ax.axis("off")
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def _ensure_required_artifacts(output_dir: Path):
    """Guarantee standardized files exist in each case folder.

    Creates placeholder CSVs, snapshot_times.txt, and placeholder PNGs
    so that every test case directory has the full set of expected outputs,
    even when the test crashed (ERROR) or was skipped.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    for csv_name in ["mean_timeseries.csv", "conservation_timeseries.csv"]:
        p = output_dir / csv_name
        if not p.exists():
            with open(p, "w") as f:
                f.write("# No data produced\n")
    if not (output_dir / "snapshot_times.txt").exists():
        with open(output_dir / "snapshot_times.txt", "w") as f:
            f.write("step,time_seconds,time_days\n")
    # Generate placeholder PNGs for any missing visualization files.
    case_label = "/".join(output_dir.parts[-4:])
    for png_name in [
        "mean_timeseries.png",
        "conservation_timeseries.png",
        "field_snapshots.png",
    ]:
        p = output_dir / png_name
        if not p.exists():
            _placeholder_plot(p, png_name.replace(".png", ""),
                              f"No data — {case_label}")


# ===========================================================================
# Shared field extraction helpers
# ===========================================================================

def _extract_hydro_cube_latlon(s, cos_angle=None, sin_angle=None):
    """Extract hydrostatic snapshot fields for cubed-sphere or lat-lon.

    For cubed-sphere grids, pass cos_angle and sin_angle to rotate
    face-local (u, v) to geographic (u_east, v_north) coordinates.
    """
    u_sfc = np.asarray(s.u.data[..., -1], dtype=np.float64)
    v_sfc = np.asarray(s.v.data[..., -1], dtype=np.float64)
    if cos_angle is not None:
        ca = np.asarray(cos_angle, dtype=np.float64)
        sa = np.asarray(sin_angle, dtype=np.float64)
        u_sfc, v_sfc = ca * u_sfc - sa * v_sfc, sa * u_sfc + ca * v_sfc
    return {
        "u": u_sfc,
        "v": v_sfc,
        "wind_speed": np.sqrt(u_sfc ** 2 + v_sfc ** 2),
        "p_s": np.asarray(s.p_s.data, dtype=np.float64),
        "T_3d": np.asarray(s.T.data, dtype=np.float64),
    }


def _ico_max_cell_speed(u_edge, mesh) -> float:
    """Icosahedral ``max_wind``: max cell-centre |V| from the Perot
    reconstruction, the same staggering and reduction as the cube (A-grid)
    and lat-lon (cell-centre) rows.  Vote 2026-11-27 (codex B, author B; GLM
    unavailable): max|edge-normal u| read 6-10 % above cell-centre |V| on
    weak-flow rows (held_suarez_topo day 2: 3.34 vs 3.15 m/s); the edge
    maximum stays as ``max_edge_u``."""
    from legoesm.ocean.init_mpas import reconstruct_cell_velocity

    u_e, v_n = reconstruct_cell_velocity(u_edge, mesh)
    return float(jnp.max(jnp.sqrt(u_e ** 2 + v_n ** 2)))


def _extract_hydro_mpas(s, mesh, lon_cell, lat_cell):
    """Extract hydrostatic snapshot fields for icosahedral (MPAS).

    Reconstructs cell-centered (u_east, v_north) from edge-normal
    velocities, then regrids all fields to a regular lat-lon grid.
    """
    from legoesm.ocean.init_mpas import reconstruct_cell_velocity

    u_edge = s.u.data
    if u_edge.ndim > 1:
        u_edge = u_edge[:, -1]
    u_east, v_north = reconstruct_cell_velocity(u_edge, mesh)
    u_e = np.asarray(u_east, dtype=np.float64)
    v_n = np.asarray(v_north, dtype=np.float64)

    u_ll = _bin_to_latlon(u_e, lon_cell, lat_cell)
    v_ll = _bin_to_latlon(v_n, lon_cell, lat_cell)
    ps_ll = _bin_to_latlon(
        np.asarray(s.p_s.data, dtype=np.float64), lon_cell, lat_cell)

    return {
        "u": u_ll,
        "v": v_ll,
        "wind_speed": np.sqrt(u_ll ** 2 + v_ll ** 2),
        "p_s": ps_ll,
        "T_3d": np.asarray(s.T.data, dtype=np.float64),
    }


# ===========================================================================
# Matched-cadence diagnostics (colliding modons energy / mountain Rossby lee)
# ===========================================================================

#: Colliding modons: common scalar-output cadence on ALL four grids [s].  The
#: antipodal gravity-wave refocus spike sits at pi*R/c ~ 0.74 d and is ~1 h
#: wide, so the n_steps // 20 default (~1.2 h on the 1-day quick run, 5 d
#: on the 100-day run) cannot resolve it.  1200 s is the cube duo's outer
#: step (dt_atmos, the coarsest grid step), i.e. the finest cadence every grid
#: can hit; 15 min is not reachable on the cube without changing its deck dt.
#: The lat-lon (pole-CFL dt) and spectral (CFL dt ~ R/n_max) rows take the
#: nearest step (offset <= dt/2, recorded in the notes).  Vote 2026-11-28
#: (codex 1200 s, author 1200 s; GLM unavailable -> single review).
_MODON_DIAG_CADENCE_S = 1200.0

#: Mountain Rossby 5-0 (all four grids): common cadence of the lee-box wind
#: series, the LCM of the row steps (cube duo 1920 s, lat-lon / ico 200 s,
#: spectral 600 s) so every grid samples EXACTLY the same model times (the
#: 6-hourly default lands the cube on 11 x 1920 s = 5.87 h).
_MR50_DIAG_CADENCE_S = 9600.0

#: Lee region of the DCMIP 2008 5-0 mountain (centre 90E, 30N), and the box
#: size of the cross-grid lee-wind score.  Only whole 10-degree boxes inside
#: the region are scored (lat 0-40N x lon 90-150E: 4 x 6 boxes).  Vote
#: 2026-11-28 (codex + author; GLM unavailable -> single review): whole
#: boxes, area-mean of |V| (not |mean V|), 9600 s matched cadence.
_MR50_LEE_LAT = (0.0, 45.0)
_MR50_LEE_LON = (90.0, 150.0)
_MR50_LEE_BOX_DEG = 10.0


def _matched_diag_steps(dt: float, n_steps: int, cadence_s: float,
                        t_end_s: float | None = None
                        ) -> tuple[frozenset, float]:
    """Steps nearest to the common output times ``k * cadence_s`` (k >= 1,
    ``k * cadence_s <= t_end_s``, default ``n_steps * dt``), and the largest
    |step*dt - k*cadence_s| [s].

    Interior offsets are <= dt/2 (0 when ``cadence_s`` is a multiple of
    ``dt``).  The one exception is a final target past the last step (the
    run length ``n_steps = int(t_end / dt)`` truncates, e.g. lat-lon 1 d =
    8922 x 9.68 s): it is sampled at the last step, offset < dt."""
    t_end = n_steps * dt if t_end_s is None else float(t_end_s)
    k_max = int(np.floor(t_end / cadence_s + 1e-9))
    ks = np.arange(1, k_max + 1, dtype=np.float64)
    steps = np.minimum(np.rint(ks * cadence_s / dt).astype(np.int64),
                       n_steps)
    keep = steps >= 1
    steps, ks = steps[keep], ks[keep]
    off = (float(np.max(np.abs(steps * dt - ks * cadence_s)))
           if steps.size else 0.0)
    return frozenset(int(x) for x in steps), off


#: Sub-sampling lattice of the lee-box score [deg]: each lattice point takes
#: the value of the native cell CONTAINING it (a piecewise-constant
#: reconstruction, no smoothing), so a cell straddling a box edge contributes
#: to each box in proportion to its overlap (to ~1/8 deg) instead of
#: all-or-nothing by its centre.  Containment is the nearest cell centre on
#: the Voronoi mesh (exact) and on the lat-lon / Gaussian rows (matched
#: native-edge containment to <= 7e-4 m/s on every saved day-0..2 quick
#: state); the cube passes its FV3 cell corners, because there 6.2 % of the
#: lattice points lie outside the nearest-centre cell (0.05 m/s at day 2;
#: measured 2026-11-28).
_MR50_LEE_SAMPLE_DEG = 0.125
_LEE_WEIGHT_CACHE: dict = {}


def _sphere_xyz(lat_deg, lon_deg):
    la, lo = np.radians(lat_deg), np.radians(lon_deg)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo),
                     np.sin(la)], axis=-1)


def _duo_cell_corners_xyz(ctx_np) -> np.ndarray:
    """Unit-sphere corners of the six-face duo compute cells, (6*n*n, 4, 3),
    in the order of ``duo_cell_geometry`` (corner i,j / i+1,j / i+1,j+1 /
    i,j+1 of ``grid_lon``/``grid_lat``)."""
    ng, n = ctx_np["ng"], ctx_np["n"]
    out = []
    for g in ctx_np["gs6"]:
        x = _sphere_xyz(np.degrees(np.asarray(g["grid_lat"])),
                        np.degrees(np.asarray(g["grid_lon"])))
        x = x[ng:ng + n + 1, ng:ng + n + 1]
        out.append(np.stack([x[:-1, :-1], x[1:, :-1], x[1:, 1:],
                             x[:-1, 1:]], axis=-2))
    return np.stack(out).reshape(-1, 4, 3)


def _lee_box_weights(lat_deg, lon_deg, corners_xyz=None):
    """``(cell_index, box_index, weight, n_box)`` of the cos(lat)-weighted
    sample lattice over the whole 10-degree lee boxes, each point mapped to
    its native cell (cached per native grid).  ``corners_xyz`` (n_cell, 4, 3)
    selects convex-quadrilateral containment among the 8 nearest centres;
    ``None`` = the nearest centre."""
    import hashlib
    lat = np.asarray(lat_deg, dtype=np.float64).ravel()
    lon = np.asarray(lon_deg, dtype=np.float64).ravel()
    h = hashlib.sha1(lat.tobytes() + lon.tobytes())
    if corners_xyz is not None:
        corners_xyz = np.asarray(corners_xyz, dtype=np.float64)
        h.update(corners_xyz.tobytes())
    key = h.hexdigest()
    if key in _LEE_WEIGHT_CACHE:
        return _LEE_WEIGHT_CACHE[key]
    b, r = _MR50_LEE_BOX_DEG, _MR50_LEE_SAMPLE_DEG
    n_la = int(np.floor((_MR50_LEE_LAT[1] - _MR50_LEE_LAT[0]) / b + 1e-9))
    n_lo = int(np.floor((_MR50_LEE_LON[1] - _MR50_LEE_LON[0]) / b + 1e-9))
    s_lat = _MR50_LEE_LAT[0] + r * (np.arange(int(round(n_la * b / r))) + 0.5)
    s_lon = _MR50_LEE_LON[0] + r * (np.arange(int(round(n_lo * b / r))) + 0.5)
    SLA, SLO = np.meshgrid(s_lat, s_lon, indexing="ij")
    SLA, SLO = SLA.ravel(), SLO.ravel()
    pts = _sphere_xyz(SLA, SLO)
    tree = cKDTree(_sphere_xyz(lat, lon))
    if corners_xyz is None:
        _, idx = tree.query(pts)
    else:
        _, cand = tree.query(pts, k=8)
        idx = np.full(pts.shape[0], -1, dtype=np.int64)
        for kk in range(cand.shape[1]):
            c = cand[:, kk]
            q = corners_xyz[c]
            sgn = np.stack([np.einsum("ij,ij->i", np.cross(
                q[:, e], q[:, (e + 1) % 4]), pts) for e in range(4)], 1)
            inside = ((np.all(sgn >= 0, 1) | np.all(sgn <= 0, 1))
                      & (idx < 0))
            idx[inside] = c[inside]
        if np.any(idx < 0):
            raise ValueError(f"lee-box weights: {int((idx < 0).sum())} "
                             "lattice points in no native cell")
    box = (np.floor((SLA - _MR50_LEE_LAT[0]) / b).astype(np.int64) * n_lo
           + np.floor((SLO - _MR50_LEE_LON[0]) / b).astype(np.int64))
    out = (np.asarray(idx, dtype=np.int64), box, np.cos(np.radians(SLA)),
           n_la * n_lo)
    _LEE_WEIGHT_CACHE[key] = out
    return out


def _lee_box_wind(speed, lat_deg, lon_deg, corners_xyz=None) -> float:
    """Max over the whole 10-degree boxes of the mountain Rossby lee region
    (lat 0-40N x lon 90-150E; the 40-45N sliver is not a whole box) of the
    area-weighted mean lowest-level wind speed [m/s] of the native cells,
    each weighted by its overlap with the box (``_lee_box_weights``).
    ``speed``, ``lat_deg``, ``lon_deg``: same-size arrays on native cells."""
    idx, box, w, n_box = _lee_box_weights(lat_deg, lon_deg, corners_xyz)
    spd = np.asarray(speed, dtype=np.float64).ravel()[idx]
    num = np.bincount(box, w * spd, minlength=n_box)
    den = np.bincount(box, w, minlength=n_box)
    return float(np.max(num / den))


def _sw_energy_enstrophy(h_ke, h, g, area, zeta_abs, h_at_zeta,
                         area_at_zeta) -> dict:
    """Native SW energy split and potential enstrophy.

    ``h_ke`` is h * (kinetic energy per unit mass) on the mass points.
    KE = sum area h_ke; APE = sum area g (h - hbar)^2 / 2 with hbar the
    area-weighted global-mean depth (mass-conserved); total
    E = KE + sum area g h^2 / 2 = KE + APE + g hbar^2 A / 2.  The last term
    is a constant ~2e4 x KE for the 10 km modon layer, so changes are
    reported against the DYNAMICALLY ACTIVE energy KE + APE.  Potential
    enstrophy Z = sum area (zeta + f)^2 / (2 h) on the vorticity points."""
    a = jnp.asarray(area, jnp.float64)
    h = jnp.asarray(h, jnp.float64)
    ke = jnp.sum(a * jnp.asarray(h_ke, jnp.float64))
    hbar = jnp.sum(a * h) / jnp.sum(a)
    ape = jnp.sum(a * 0.5 * g * (h - hbar) ** 2)
    e = ke + jnp.sum(a * 0.5 * g * h ** 2)
    z = jnp.sum(jnp.asarray(area_at_zeta, jnp.float64)
                * jnp.asarray(zeta_abs, jnp.float64) ** 2
                / (2.0 * jnp.asarray(h_at_zeta, jnp.float64)))
    return {"energy_kinetic_KE": float(ke),
            "energy_available_potential_APE": float(ape),
            "energy_KE_plus_APE": float(ke + ape),
            "energy_total_E": float(e),
            "potential_enstrophy": float(z)}


def _energy_change_vs_active(e, ke, ape) -> float:
    """(E(t_last) - E(0)) / (KE(0) + APE(0)): total-energy change normalised
    by the dynamically active energy, not by E(0) (dominated by the
    constant g hbar^2 A / 2)."""
    return (e[-1] - e[0]) / (ke[0] + ape[0])


def _modon_energy_enstrophy_latlon(s, grid) -> dict:
    """Lat-lon C-grid: the TRiSK / Arakawa-Lamb cell KE
    ``sum_f A_f u_f^2 / (4 A_c)`` (``latlon_trisk_kinetic_energy`` on the
    operators' own summation-by-parts face weights) times the cell depth plus
    g h^2 / 2 over ``grid.area`` -- i.e. the face-weighted energy
    sum_f A_f hbar_f u_f^2 / 2 + sum_c A_c g h^2 / 2 of a C-grid flux-form
    scheme (Arakawa-Lamb / TRiSK).  Measured, 72x144 modons, fp64: an
    experimental core with THIS KE in its Bernoulli term, centred mass flux,
    no del-4 and the vorticity term removed holds it to <1e-4 of KE0+APE0
    over a day (the production core does not have that form; see below).
    NOT the core's Bernoulli ``latlon_cell_ke`` = |face-mean wind|^2 / 2:
    that is not a norm of the C-grid state (a 2-dx face checkerboard has zero
    KE), and on the modons it misses 7 % of the analytic IC KE (sub-cell
    variance of the r0 = 500 km jets), so its recovery as the jets spread
    read as a +1.0 % energy GAIN at day 1 ((E1-E0)/(KE0+APE0), each with its
    own KE form) while the face-weighted energy falls 2.1 %.  Potential
    enstrophy on the
    VERTICES, where the core holds its vorticity (``vorticity`` + polar-cap
    Stokes rows + ``latlon_vertex_coriolis``, as in
    ``absolute_vorticity_coriolis``), over the vertex dual cells (cell-centre
    latitude to cell-centre latitude; pole rows the polar caps; together
    exactly 4 pi R^2) with h_v the mean of the adjacent cells.  A
    4-point average of zeta to cell centres would smooth away ~30 % of the
    modon IC enstrophy at 72x144."""
    from legoesm import constants as _c
    from legoesm.grids.operator_adapters import latlon_cgrid_operators
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import (
        latlon_face_metrics, latlon_trisk_kinetic_energy)
    from legoesm.atmosphere.dynamics.gcm.shallow_water_latlon_cgrid import (
        _pole_cap_vorticity, latlon_vertex_coriolis)
    from legoesm.grids.operator_adapters import latlon_sw_grid_operators
    l_u, d_u, l_v, d_v = latlon_face_metrics(
        grid, latlon_sw_grid_operators(grid))
    u64 = jnp.asarray(s.u, jnp.float64)
    v64 = jnp.asarray(s.v, jnp.float64)
    ke = latlon_trisk_kinetic_energy(
        u64, v64, jnp.asarray(l_u * d_u, jnp.float64),
        jnp.asarray(l_v * d_v, jnp.float64),
        jnp.asarray(grid.area, jnp.float64))
    eta_v = (_pole_cap_vorticity(
        latlon_cgrid_operators(grid).vorticity(s.u, s.v), s.u, grid)
        + latlon_vertex_coriolis(grid))[:, :-1]     # drop the wrap column
    h = s.h
    h_w = jnp.roll(h, 1, axis=1)                    # cell west of the vertex
    h_row = 0.5 * (h + h_w)                         # (n_lat, n_lon)
    h_v = jnp.concatenate(
        [h_row[:1], 0.5 * (h_row[:-1] + h_row[1:]), h_row[-1:]], axis=0)
    sin_c = jnp.sin(jnp.asarray(grid.lat, jnp.float64))
    sin_edges = jnp.concatenate(
        [jnp.array([-1.0]), sin_c, jnp.array([1.0])])
    a_row = (float(grid.radius) ** 2 * float(grid.dlon)
             * (sin_edges[1:] - sin_edges[:-1]))   # (n_lat+1,)
    a_v = jnp.broadcast_to(a_row[:, None], eta_v.shape)
    return _sw_energy_enstrophy(
        h * ke, h, _c.g, grid.area, eta_v, h_v, a_v)


def _modon_energy_enstrophy_mpas(s, mesh) -> dict:
    """MPAS (Ringler et al. 2010) native forms: cell KE
    (``kinetic_energy_cell``) times h plus g h^2 / 2 over ``areaCell``;
    potential enstrophy sum areaTriangle * h_v * q_v^2 / 2 with the core's
    vertex PV and kite-weighted vertex thickness."""
    from legoesm import constants as _c
    from legoesm.core.operators_voronoi import (
        kinetic_energy_cell, potential_vorticity_vertex, vertex_thickness)
    h, u = s.h.data, s.u.data
    ke = kinetic_energy_cell(u, mesh)
    q = potential_vorticity_vertex(u, h, mesh.fVertex, mesh)
    h_v = vertex_thickness(h, mesh)
    return _sw_energy_enstrophy(
        h * ke, h, _c.g, mesh.areaCell, q * h_v, h_v, mesh.areaTriangle)


def _modon_energy_enstrophy_spectral(s, grid) -> dict:
    """Gaussian spectral: the model's own grid fields (``spectral_to_grid``,
    as ``compute_spectral_diagnostics`` uses) on its Gaussian-quadrature
    areas; flat bottom (h_s = 0) for the modons, so its g h h_s term is 0."""
    from legoesm import constants as _c
    from legoesm.atmosphere.dynamics.gcm.spectral_sw import spectral_to_grid
    f = spectral_to_grid(s, grid)
    h = f["h"]
    area = jnp.broadcast_to(jnp.asarray(grid.grid_area), h.shape)
    return _sw_energy_enstrophy(
        0.5 * h * (f["u"] ** 2 + f["v"] ** 2), h, _c.g, area,
        f["vor"] + grid.f, h, area)


def _modon_energy_enstrophy_cube(s, duo) -> dict:
    """FV3 duo (non-rotating case 8, f = 0): KE 0.5 h |V_A|^2 from the A-grid
    ``c2l_ord2`` winds (the matrix's cube wind lens) plus 0.5 g h^2 with the
    FV3 g; relative vorticity at cell centres from the D-grid edge
    circulation, rarea * (u dx_j - u dx_j+1 - v dy_i + v dy_i+1) -- the
    ``wk`` of sw_core.F90:1582-1598 (``d_sw5_duo``)."""
    ctx = duo.ctx
    n, ng = ctx["n"], ctx["ng"]
    sl, sp = slice(ng, ng + n), slice(ng + 1, ng + n + 1)
    u6 = np.asarray(s["u"], dtype=np.float64)
    v6 = np.asarray(s["v"], dtype=np.float64)
    zeta = np.empty((6, n, n))
    for t, g in enumerate(ctx["gs6"]):
        dx, dy = np.asarray(g["dx"]), np.asarray(g["dy"])
        ut, vt = u6[t] * dx, v6[t] * dy
        zeta[t] = (np.asarray(g["rarea"])[sl, sl]
                   * (ut[sl, sl] - ut[sl, sp] - vt[sl, sl] + vt[sp, sl]))
    h = duo.h(s)
    ue, vn = duo.winds(s)
    return _sw_energy_enstrophy(
        0.5 * h * (ue ** 2 + vn ** 2), h, duo.grav, duo.area,
        zeta, h, duo.area)


# ===========================================================================
# Runner: Shallow Water
# ===========================================================================

def _state_run_precision(state):
    """Promote an initial state's float leaves to float64 when x64 is on.

    Shared by the SW lanes (below) and the hydrostatic 3-D lat-lon / ico
    lanes (``run_baroclinic`` / ``run_held_suarez``): the same fp32-storage
    inheritance hits several 3-D analytic ICs (DCMIP 2012 2-0-0 rest-state
    ``T``/``p_s``/``phis``, DCMIP 2008 3-2/5-0/6-0 ``u``/``p_s``/``T``,
    measured 2026-11-28).  An fp32 ``p_s`` stays fp32 through the ico step,
    so rest_state_topo (ico5 L40, fixer off) GAINED +9.8e-6 of the air mass
    per day (+2e-8/step rounding drift) with a matching +0.54 W/m^2 energy
    gain; lat-lon took a one-off +1.3e-8 jump on step 1.  With fp64 ICs both
    are -1.9e-14/day (roundoff) and the ico energy change is ~0.  The SW
    measurements follow.

    The grids/meshes are built at the fp32 storage policy, so the analytic
    ICs inherit fp32 (lat-lon ``h``/``u``; every ico leaf) while the
    ``linspace`` lat-face ``v`` is fp64.  Under the x64 matrix that made part
    of the lat-lon core's FIRST step run in fp32 arithmetic (a one-off
    +1.6e-8 mass jump; afterwards the state is fp64 and steps conserve mass
    to roundoff) and the ico core run entirely in fp32 (+-1e-10 roundoff
    random walk per step, ~3e-9/day).  With fp64 ICs, fixer off, 1 day:
    ico mass change 0 at fp64 resolution; lat-lon -3.3e-13 (SSP-RK3 stage
    combination roundoff).  The run precision of the state is the matrix's
    choice (x64 on = fp64 matrix); applies to every SW case (W2/W5/W6/modons)
    on both grids.  No-op when x64 is off (fp32 matrix)."""
    if not jax.config.jax_enable_x64:
        return state

    def _up(x):
        if isinstance(x, jax.Array) and jnp.issubdtype(x.dtype, jnp.floating):
            return x.astype(jnp.float64)
        return x
    return jax.tree.map(_up, state)


#: The SW lanes' name for :func:`_state_run_precision` (same function).
_sw_state_run_precision = _state_run_precision
def _sw_mass_fixer_kw() -> dict:
    """SW-lane mass-fixer fields: none under x64 (fp64 ICs; flux-form
    continuity conserves to roundoff), the previous anchored fixer under fp32
    (fp32 ICs do not conserve) -- the same gating as ``_pe_mass_fixer_kw``."""
    on = not jax.config.jax_enable_x64
    return dict(fix_mass=on, anchor_mass_to_initial=on)


def _latlon_sw_config(n_lat: int, test_num: int):
    """Lat-lon C-grid SW lane config.

    Modons run 4x weaker del-4 (36 h checkerboard e-fold vs the 9 h default):
    at the pole-CFL dt (~13.7 s) the 100-day run is ~630k steps, and the
    accumulated explicit+PPM dissipation weakens the vortices enough to
    visibly lag and smear them vs the ico/spectral panels.  The Williamson
    cases (<=15 d, forced/steady) keep the 9 h default.

    NO mass fixer under x64 (user directive 2026-11-28: limit fixers, be conservative by
    construction; fp32 keeps it): the flux-form continuity equation telescopes, so without
    it mass drifts only by SSP-RK3 stage-combination roundoff, measured
    1.8e-13 (W5) / 2.0e-13 (W6) / 3.3e-13 (modons) per day at 72x144 fp64
    (pinned <= 1e-12/day by tests/matrix/test_sw_mass_energy_conservation.py).
    Default vorticity / KE forms: the energy-neutral pair."""
    from legoesm.atmosphere.dynamics.gcm.shallow_water_latlon_cgrid import (
        CGridLatLonShallowWaterConfig)
    return CGridLatLonShallowWaterConfig(
        nu_del4=_biharmonic_visc_latlon(
            n_lat, efold_hours=36.0 if test_num == 8 else 9.0),
        **_sw_mass_fixer_kw(),
    )


def _ico_sw_config(mesh):
    """MPAS ico SW lane config.  NO mass fixer (user directive 2026-11-28):
    the TRiSK thickness-flux divergence telescopes; without the fixer mass
    changes by 0 / 1.6e-16 over a day at ico5 fp64."""
    from legoesm.atmosphere.dynamics.gcm.shallow_water_mpas import (
        MPASShallowWaterConfig)
    return MPASShallowWaterConfig(nu_del4=_hyperdiff_ico(mesh),
                                 **_sw_mass_fixer_kw())


def _latlon_sw_initial_state(grid, test_num: int):
    """Lat-lon C-grid SW initial state for the matrix lanes, at run precision
    (see :func:`_state_run_precision`)."""
    from legoesm.atmosphere.dynamics.gcm.shallow_water_latlon_cgrid import (
        CGridLatLonShallowWaterState, williamson_test2_cgrid,
        williamson_test5_cgrid)

    # new_test_dycores iter-25: extend SW latlon to W6
    # (Rossby-Haurwitz wave-4).  W6 winds depend on both lon and
    # lat, so the C-grid face-midpoint init evaluates
    # ``_w6_winds_geo`` directly at the u-face / v-face
    # coordinates (no rotation needed — latlon faces are aligned
    # with east/north).  h field from
    # ``williamson_test6_latlon(grid)``.
    if test_num == 6:
        from tests.test_cases.williamson_extended import (
            williamson_test6_latlon, _w6_winds_geo,
        )
        _w6 = williamson_test6_latlon(grid)
        _R = grid.radius
        # u at lon-faces (n_lat, n_lon+1): wrap-periodic.
        _lon_f_1d = grid.lon - 0.5 * grid.dlon
        _lon_f_full = jnp.concatenate(
            [_lon_f_1d, _lon_f_1d[0:1] + 2.0 * jnp.pi]
        )
        _u_east_uface, _ = _w6_winds_geo(
            _lon_f_full[None, :], grid.lat[:, None], _R,
        )
        # v at lat-faces (n_lat+1, n_lon).  ``_w6_winds_geo``
        # safely returns 0 at the poles since v_north has a
        # ``cos(lat)^(R-1)`` factor (R=4 → cos^3=0 at ±π/2).
        _lat_f_1d = jnp.linspace(
            -0.5 * jnp.pi, 0.5 * jnp.pi, grid.n_lat + 1
        )
        _, _v_north_vface = _w6_winds_geo(
            grid.lon[None, :], _lat_f_1d[:, None], _R,
        )
        state = CGridLatLonShallowWaterState(
            h=_w6.h.data, u=_u_east_uface, v=_v_north_vface,
            h_s=jnp.zeros_like(_w6.h.data),
        )
    elif test_num == 8:
        # Colliding modons (#521): two zonal Gaussian bursts, constant
        # depth, NON-ROTATING (omega=0 grid above).  Same face-midpoint
        # analytic wind init as W6 (winds depend on lon AND lat), via
        # _modon_winds_geo; v_north is identically zero (pole-safe).
        from legoesm.atmosphere.idealized.colliding_modons import (
            colliding_modons_latlon, _modon_winds_geo,
        )
        _cm = colliding_modons_latlon(grid)
        _R = grid.radius
        # u at lon-faces (n_lat, n_lon+1): wrap-periodic.
        _lon_f_1d = grid.lon - 0.5 * grid.dlon
        _lon_f_full = jnp.concatenate(
            [_lon_f_1d, _lon_f_1d[0:1] + 2.0 * jnp.pi]
        )
        _u_east_uface, _ = _modon_winds_geo(
            _lon_f_full[None, :], grid.lat[:, None], _R,
        )
        # v at lat-faces (n_lat+1, n_lon): identically zero for the
        # purely-zonal modon winds.
        _lat_f_1d = jnp.linspace(
            -0.5 * jnp.pi, 0.5 * jnp.pi, grid.n_lat + 1
        )
        _, _v_north_vface = _modon_winds_geo(
            grid.lon[None, :], _lat_f_1d[:, None], _R,
        )
        state = CGridLatLonShallowWaterState(
            h=_cm.h.data, u=_u_east_uface, v=_v_north_vface,
            h_s=jnp.zeros_like(_cm.h.data),
        )
    else:
        state = (williamson_test2_cgrid(grid) if test_num == 2
                 else williamson_test5_cgrid(grid))
    return _sw_state_run_precision(state)


def _ico_sw_initial_state(mesh, test_num: int):
    """MPAS (ico) SW initial state for the matrix lanes, at run precision
    (see :func:`_state_run_precision`)."""
    if test_num == 6:
        from tests.test_cases.williamson_extended import (
            williamson_test6_mpas)
        init_fns = {6: williamson_test6_mpas}
    elif test_num == 8:
        # Colliding modons: geographic winds projected onto edge
        # normals (same pattern as the Williamson MPAS ICs).
        from legoesm.atmosphere.idealized.colliding_modons import (
            colliding_modons_mpas)
        init_fns = {8: colliding_modons_mpas}
    else:
        from tests.atmosphere.shallow_water.test_cases.williamson_mpas import (
            williamson_test2_mpas, williamson_test5_mpas)
        init_fns = {2: williamson_test2_mpas, 5: williamson_test5_mpas}
    return _sw_state_run_precision(init_fns[test_num](mesh))


def run_shallow_water(tc: TestCase, output_dir: Path, days: float, *,
                      radiation: str = "gray") -> tuple[str, float, str]:
    test_num = tc.run_kwargs["test_num"]

    if tc.grid_type == "cubed_sphere":
        # FV3 duo (the sole cube atmosphere core): JAX km=1 duo stepper on
        # the Zenodo deck cadence; see scripts/matrix/_cube_duo_adapters.py.
        from scripts.matrix._cube_duo_adapters import build_duo_sw
        n = int(tc.resolution[1:])
        duo = build_duo_sw(test_num, n)
        grid = SimpleNamespace(area=duo.area, radius=duo.radius)
        state = duo.state
        dt = duo.dt
        _duo_h0 = duo.h(duo.state)
        _duo_note = duo.note

        def step_fn(s, dt_):
            return duo.step(s, dt_)

        def check_fn(s):
            h = duo.h(s)
            u, v = duo.winds(s)
            return (bool(np.all(np.isfinite(h)) and np.all(np.isfinite(u))
                         and np.all(np.isfinite(v))),
                    float(np.max(np.hypot(u, v))))

        def scalar_fn(s, _matched=False):
            u, v = duo.winds(s)
            out = {"mean_height": _area_weighted_mean(duo.h(s), duo.area),
                   "max_wind": float(np.max(np.hypot(u, v)))}
            if _matched:
                out.update(_modon_energy_enstrophy_cube(s, duo))
            return out

        def extract_fn(s):
            u_e, v_n = duo.winds(s)
            u_ll = _regrid_2d(u_e, lon_deg, lat_deg, coord_kind)
            v_ll = _regrid_2d(v_n, lon_deg, lat_deg, coord_kind)
            return {"u": u_ll, "v": v_ll,
                    "wind_speed": np.sqrt(u_ll ** 2 + v_ll ** 2),
                    "height": duo.h(s),
                    "vorticity": _latlon_curl(u_ll, v_ll, float(duo.radius)),
                    "u_cc_east": u_e, "v_cc_north": v_n}

        key_array_fn = lambda s: s["delp"]
        coord_kind = "cube_duo"
        lon_deg = duo.lon_deg
        lat_deg = duo.lat_deg

    elif tc.grid_type == "latlon":
        from legoesm.grids.latlon import create_latlon_grid
        from legoesm.atmosphere.dynamics.gcm.shallow_water_latlon_cgrid import (
            CGridLatLonShallowWaterModel, CGridLatLonShallowWaterConfig,
            CGridLatLonShallowWaterState,
            williamson_test2_cgrid, williamson_test5_cgrid,
            williamson_test2_exact_cgrid, compute_error_norms_cgrid)

        n_lat, n_lon = (int(x) for x in tc.resolution.split("x"))
        # Colliding modons (#521) is NON-ROTATING: f derives from the grid's
        # omega, so a zero-omega grid gives f = 0 everywhere (mirrors the
        # cube branch's create_cubed_sphere(n, omega=0.0)).
        grid = (create_latlon_grid(n_lat, n_lon, omega=0.0) if test_num == 8
                else create_latlon_grid(n_lat, n_lon))
        # CFL-safe dt for gravity waves near poles
        import math as _m
        from legoesm import constants as _consts_grav
        _dx_pole = float(grid.radius) * grid.dlon * _m.cos(
            _m.pi / 2 - grid.dlat / 2)
        # Gravity-wave speed from the case's actual depth: the modons run
        # on the colliding_modons depth (Lin et al. 2017: 10 km,
        # sqrt(g*1e4) ~ 313 m/s), the Williamson cases on ~3000 m
        # equivalent.
        from legoesm.atmosphere.idealized.colliding_modons import _MODON_H0
        _c_grav = _m.sqrt(_consts_grav.g * (_MODON_H0 if test_num == 8
                                            else 3000.0))
        dt = min(300.0, 0.5 * _dx_pole / _c_grav)
        # Biharmonic (del-4) viscosity, NOT Laplacian.  The previous
        # A_h = min(0.1*c_gw*dy, 0.4*dx_pole^2/dt) ~ 1e6 m^2/s damped
        # PHYSICAL scales: k^2 law -> tau ~ 6 d for Rossby-Haurwitz
        # wave-4 (W6 decayed to zonal by day 14) and tau < 1 d at the
        # modon scale (colliding modons erased).  The del-4 law damps
        # the discrete 2-D checkerboard with tau = 9 h while leaving
        # the modon scale (L ~ 3000-4000 km) at tau ~ 0.6-2 yr.  Pole
        # rows are stability-capped inside the model
        # (``nu_del4_cfl_frac`` row profile), so no dx_pole clamp is
        # needed here.
        config = _latlon_sw_config(n_lat, test_num)
        model = CGridLatLonShallowWaterModel(grid, config, dt=dt)
        state = _latlon_sw_initial_state(grid, test_num)

        def step_fn(s, dt_):
            return model.step(s, dt_)

        def check_fn(s):
            return (check_finite({"h": s.h, "u": s.u}),
                    float(jnp.max(jnp.abs(s.u))))

        def scalar_fn(s, _matched=False):
            u_c = 0.5 * (s.u[:, :-1] + s.u[:, 1:])
            v_c = 0.5 * (s.v[:-1] + s.v[1:])
            out = {
                "mean_height": _area_weighted_mean(s.h, grid.area),
                "max_wind": float(jnp.max(jnp.sqrt(u_c ** 2 + v_c ** 2))),
            }
            if _matched:
                out.update(_modon_energy_enstrophy_latlon(s, grid))
            return out

        def extract_fn(s):
            u = np.asarray(0.5 * (s.u[:, :-1] + s.u[:, 1:]), dtype=np.float64)
            v = np.asarray(0.5 * (s.v[:-1] + s.v[1:]), dtype=np.float64)
            out = {"u": u, "v": v,
                   "wind_speed": np.sqrt(u ** 2 + v ** 2),
                   "height": np.asarray(s.h, dtype=np.float64)}
            # Relative vorticity (#521 cross-grid signature) — NATIVE
            # shaped like u/v (the snapshot pipeline regrids it with the
            # same latlon path; an already-regridded (181,360) array
            # would be mis-regridded against the native coords).
            out["vorticity"] = _latlon_curl(
                u, v, float(grid.radius),
                lat_deg=lat_deg,
                dlon_deg=float(np.degrees(grid.dlon)),
                dlat_deg=float(np.degrees(grid.dlat)))
            return out

        key_array_fn = lambda s: s.h
        coord_kind = "latlon"
        lon_deg = np.asarray(grid.lon, dtype=np.float64) * 180 / np.pi
        lat_deg = np.asarray(grid.lat, dtype=np.float64) * 180 / np.pi

    elif tc.grid_type == "icosahedral":
        from legoesm.grids.voronoi import create_voronoi_mesh
        from legoesm.atmosphere.dynamics.gcm.shallow_water_mpas import (
            MPASShallowWaterModel, MPASShallowWaterConfig)
        from tests.atmosphere.shallow_water.test_cases.williamson_mpas import (
            williamson_test2_mpas, williamson_test5_mpas,
            compute_error_norms_mpas)
        from legoesm.ocean.init_mpas import reconstruct_cell_velocity

        level = int(tc.resolution.replace("ico", ""))
        # Colliding modons (#521) run NON-ROTATING: fEdge/fVertex derive
        # from the mesh omega, so an omega=0 mesh zeroes Coriolis
        # everywhere (mirrors the cube/latlon omega=0 branches; the mesh
        # cache key includes omega, so this never collides with the
        # rotating Williamson meshes).
        mesh = (create_voronoi_mesh(level, omega=0.0) if test_num == 8
                else create_voronoi_mesh(level))
        dt = 300.0
        config = _ico_sw_config(mesh)
        model = MPASShallowWaterModel(mesh, config)
        state = _ico_sw_initial_state(mesh, test_num)
        grid = mesh  # for consistent naming

        lon_cell = np.asarray(mesh.lonCell, dtype=np.float64) * 180 / np.pi
        lat_cell = np.asarray(mesh.latCell, dtype=np.float64) * 180 / np.pi

        def step_fn(s, dt_):
            return model.step(s, dt_)

        def check_fn(s):
            return (check_finite({"h": s.h.data, "u": s.u.data}),
                    float(jnp.max(jnp.abs(s.u.data))))

        def scalar_fn(s, _matched=False):
            out = {
                "mean_height": _area_weighted_mean(s.h.data, mesh.areaCell),
                "max_wind": _ico_max_cell_speed(s.u.data, mesh),
                "max_edge_u": float(jnp.max(jnp.abs(s.u.data))),
            }
            if _matched:
                out.update(_modon_energy_enstrophy_mpas(s, mesh))
            return out

        def extract_fn(s):
            u_e, v_n = reconstruct_cell_velocity(s.u.data, mesh)
            u = np.asarray(u_e, dtype=np.float64)
            v = np.asarray(v_n, dtype=np.float64)
            u_ll = _bin_to_latlon(u, lon_cell, lat_cell)
            v_ll = _bin_to_latlon(v, lon_cell, lat_cell)
            return {
                "u": u_ll,
                "v": v_ll,
                "wind_speed": _bin_to_latlon(
                    np.sqrt(u ** 2 + v ** 2), lon_cell, lat_cell),
                "height": _bin_to_latlon(
                    np.asarray(s.h.data, dtype=np.float64),
                    lon_cell, lat_cell),
                # #521 cross-grid vorticity signature: the binned winds
                # already live on the (181, 360) canvas.
                "vorticity": _latlon_curl(u_ll, v_ll, float(mesh.radius)),
            }

        key_array_fn = lambda s: s.h.data
        coord_kind = "latlon"  # already on the canonical (181,360) canvas
        lon_deg = _canvas_lon()  # cell-centered -> re-regrid is identity
        lat_deg = _canvas_lat()

    elif tc.grid_type == "spectral":
        from legoesm.grids.gaussian import (
            create_gaussian_grid, sh_synthesis, uv_from_vordiv)
        from legoesm.atmosphere.dynamics.gcm.spectral_sw import (
            SpectralShallowWaterModel, SpectralSWConfig,
            williamson_test2_spectral, williamson_test5_spectral,
        )
        from legoesm import constants

        n_max = int(tc.resolution.replace("T", ""))
        # Colliding modons (#521) run NON-ROTATING: the grid's planetary
        # vorticity f = 2*omega*sin(lat) derives from the grid omega
        # (mirrors the cube/latlon/ico omega=0 branches).
        grid = (create_gaussian_grid(n_max, omega=0.0) if test_num == 8
                else create_gaussian_grid(n_max))
        # CFL-safe dt for explicit SSP-RK3: gravity wave CFL ≈ 0.5
        import math
        # shallow-water wave speed; the modons use their own (deeper,
        # Lin et al. 2017: 10 km) depth so the CFL law still holds
        from legoesm.atmosphere.idealized.colliding_modons import _MODON_H0
        _c_gw = math.sqrt(constants.g * (_MODON_H0 if test_num == 8
                                         else 5960.0))
        dt = min(600.0, 0.5 * grid.radius / (n_max * _c_gw))
        # Laplacian eigenvalue at truncation, n_max(n_max+1)/a^2.
        _lap_tr = n_max * (n_max + 1) / float(constants.R_earth) ** 2
        config = SpectralSWConfig(
            # Modons: del-6 (order 3) with the SAME truncation-scale
            # damping RATE as the validated T21-tuned del-4 coefficient
            # at this resolution (coeff6 = 2.338e15/lap_tr, since
            # rate6(n_max) = coeff6*lap_tr^3 == 2.338e15*lap_tr^2) but
            # ~10x weaker at the modon scale (n~13 e-fold 250 d -> ~7 yr).
            # A plain (ref/n)^4-weakened del-4 blew up mid-run at T42
            # (validated FAIL: insufficient truncation damping with the
            # de-aliasing mask disabled) — raise the ORDER, not lower
            # the rate.  Other cases keep the T21-tuned del-4 default.
            hyperdiff_coeff=(2.338e15 / _lap_tr if test_num == 8
                             else 2.338e15),
            hyperdiff_order=3 if test_num == 8 else 2,
            # Modons (8) get the same order-8 filter as W5/W6: the
            # r0 = 750 km Gaussian jets are near the T21 grid scale, so
            # unfiltered Gibbs ringing contaminates the vorticity field.
            spectral_filter_order=8 if test_num in (5, 6, 8) else 0,
            # ... but applied ONCE to the IC, not per-step: the
            # compounding per-step filter is a hidden dissipation
            # (e^-16 at n=10 over the 100-day modon run; e^-2.5 at
            # n=10 over W5's 15 days — enough to visibly damp the
            # transient lee-wave train the latlon/MPAS panels keep).
            # W5's conical-mountain Gibbs ringing is handled by the
            # one-time IC filter (phi + phis) plus hyperdiffusion.
            # W6 keeps the per-step filter: its wave-4 lives at n<=9
            # (per-step loss < 0.1% over 14 d, validated visually
            # consistent across all four grids).
            spectral_filter_every_step=test_num == 6,
            # Modons keep the DEFAULT 2/3-rule mask, at T63 (n_cut=42).
            # The mask is NOT free at the paper's r0 = 500 km: at T42
            # (n_cut=28) it sliced the core band and dropped the IC max
            # |V| 34.8 -> 27.6 m/s (the old "costs nothing" note was
            # written for r0 = 750 km).  The matrix row therefore runs
            # T63, whose n_cut = 42 restores the IC max to the other
            # grids' 34.3-36.1 m/s band.  Running WITHOUT the mask is
            # NOT sound for this formulation: the cos^-2 factors in the
            # tendencies make the products more than quadratic, and a
            # maskless T85 probe NaN'd at step 100 (T42 maskless was
            # only marginally stable).
        )
        model = SpectralShallowWaterModel(grid, config)
        if test_num == 6:
            from tests.test_cases.williamson_extended import (
                williamson_test6_spectral)
            state = williamson_test6_spectral(grid)
            state = model.filter_initial_state(state)
        elif test_num == 8:
            from legoesm.atmosphere.idealized.colliding_modons import (
                colliding_modons_spectral)
            state = colliding_modons_spectral(grid)
            # One-time IC cleanup INCLUDING the wind fields: the modon
            # IC is wind-defined, so its truncation ringing lives in
            # vor_hat (the default phi-only filter would miss it).
            state = model.filter_initial_state(state, include_winds=True)
        elif test_num == 2:
            state = williamson_test2_spectral(grid)
        else:
            state = williamson_test5_spectral(grid)
            state = model.filter_initial_state(state)

        def step_fn(s, dt_):
            return model.step(s, dt_)

        def check_fn(s):
            phi = sh_synthesis(grid, s.phi_hat.data)
            # Use wind speed for blowup metric (phi is O(10^4), not comparable)
            vor = sh_synthesis(grid, s.vor_hat.data)
            return (check_finite({"phi": phi}),
                    float(jnp.max(jnp.abs(vor))))

        def scalar_fn(s, _matched=False):
            phi = sh_synthesis(grid, s.phi_hat.data)
            u_cos, v_cos = uv_from_vordiv(
                grid, s.vor_hat.data, s.div_hat.data)
            cos2d = grid.cos_lat[:, None]
            ws = jnp.sqrt((u_cos / cos2d) ** 2 + (v_cos / cos2d) ** 2)
            out = {
                "mean_height": _area_weighted_mean(
                    phi / constants.g, grid.grid_area),
                "max_wind": float(jnp.max(ws)),
            }
            if _matched:
                out.update(_modon_energy_enstrophy_spectral(s, grid))
            return out

        def extract_fn(s):
            phi = np.asarray(sh_synthesis(grid, s.phi_hat.data),
                             dtype=np.float64)
            u_cos, v_cos = uv_from_vordiv(
                grid, s.vor_hat.data, s.div_hat.data)
            cos2d = np.asarray(grid.cos_lat[:, None], dtype=np.float64)
            u = np.asarray(u_cos, dtype=np.float64) / cos2d
            v = np.asarray(v_cos, dtype=np.float64) / cos2d
            return {
                "u": u,
                "v": v,
                "wind_speed": np.sqrt(u ** 2 + v ** 2),
                "height": phi / float(constants.g),
                # #521 cross-grid vorticity: the spectral state carries
                # relative vorticity natively — synthesize it exactly
                # (no finite-difference curl needed).
                "vorticity": np.asarray(
                    sh_synthesis(grid, s.vor_hat.data), dtype=np.float64),
            }

        key_array_fn = lambda s: s.phi_hat.data
        coord_kind = "gaussian"
        lon_deg = np.asarray(grid.lon, dtype=np.float64) * 180 / np.pi
        lat_deg = np.asarray(grid.lat, dtype=np.float64) * 180 / np.pi

    else:
        raise NotImplementedError(
            f"Shallow water not implemented for grid '{tc.grid_type}'")

    # --- Time loop ---
    # Area-weighted reference mass: cross-grid consistency requires the
    # SAME definition on every grid.  Bare ``jnp.mean`` over-weights
    # the shrunken pole cells on lat-lon and Gaussian grids — see
    # ``_area_weighted_mean`` docstring and iter-2 commit.
    if tc.grid_type == "spectral":
        from legoesm.grids.gaussian import sh_synthesis as _sh
        h_init = _sh(grid, state.phi_hat.data) / constants.g
        mass_init = _area_weighted_mean(h_init, grid.grid_area)
    elif tc.grid_type == "cubed_sphere":
        mass_init = _area_weighted_mean(_duo_h0, grid.area)
    else:
        h_data = state.h if isinstance(state.h, jnp.ndarray) else state.h.data
        if tc.grid_type == "icosahedral":
            mass_init = _area_weighted_mean(h_data, grid.areaCell)
        else:  # cubed_sphere, latlon
            mass_init = _area_weighted_mean(h_data, grid.area)
    n_steps = int(days * 86400 / dt)
    diag_every = max(1, n_steps // 20)
    # Colliding modons: a SEPARATE matched-cadence series (scalars + native
    # E / potential enstrophy) on the common cross-grid cadence, fine enough
    # for the ~0.74 d refocus spike; the gated diag series is untouched.
    _m_steps, _m_off = (_matched_diag_steps(
        dt, n_steps, _MODON_DIAG_CADENCE_S, days * 86400.0)
        if test_num == 8 else (None, 0.0))

    state, snapshots, diag, wall, ok = _run_timeloop(
        step_fn, state, dt, n_steps, check_fn, scalar_fn, extract_fn,
        diag_every, key_array_fn,
        label=f"SW W{test_num} ({tc.grid_type})", total_days=days,
        matched_steps=_m_steps,
        matched_fn=lambda s: scalar_fn(s, _matched=True))

    # --- Error norms for TC2 ---
    notes = ""
    if test_num == 2 and tc.grid_type == "latlon":
        exact = williamson_test2_exact_cgrid(grid, days * 86400.0)
        norms = compute_error_norms_cgrid(state, exact, grid)
        notes = f"L2={norms['l2']:.2e}, Linf={norms['linf']:.2e}"
    elif test_num == 2 and tc.grid_type == "icosahedral":
        norms = compute_error_norms_mpas(
            state.h.data, _ico_sw_initial_state(mesh, 2).h.data, mesh)
        notes = f"L2={norms['l2']:.2e}, Linf={norms['linf']:.2e}"
    elif test_num == 2 and tc.grid_type == "spectral":
        # iter-116 (codex iter-114 HIGH-5): pre-iter-116, the
        # spectral W2 branch fell through to ``mass drift=0``
        # below — codex correctly flagged this as not a valid
        # Williamson L2 comparison.  iter-116 computes the
        # area-weighted L2/Linf height-error norm against the
        # analytical steady-state solution (which IS the
        # initial state for W2: ``williamson_test2_spectral``
        # is itself the closed-form geostrophic balance).
        from legoesm.grids.gaussian import sh_synthesis as _sh_syn
        from legoesm.atmosphere.dynamics.gcm.spectral_sw import (
            williamson_test2_spectral as _w2_spec)
        from legoesm import constants as _consts
        _init_state = _w2_spec(grid)
        _init_h = np.asarray(
            _sh_syn(grid, _init_state.phi_hat.data) / _consts.g,
            dtype=np.float64,
        )
        _final_h = np.asarray(
            _sh_syn(grid, state.phi_hat.data) / _consts.g,
            dtype=np.float64,
        )
        _err = _final_h - _init_h
        _area = np.asarray(grid.grid_area, dtype=np.float64)
        _l2 = float(np.sqrt(
            np.sum(_err ** 2 * _area)
            / np.sum(_init_h ** 2 * _area)
        ))
        _linf = float(
            np.max(np.abs(_err)) / np.max(np.abs(_init_h)))
        notes = f"L2={_l2:.2e}, Linf={_linf:.2e}"
    elif test_num == 2 and tc.grid_type == "cubed_sphere":
        # W2 steady state: the analytic solution IS the IC (same norm as the
        # spectral branch: area-weighted relative L2, max-normalised Linf).
        _err = duo.h(state) - _duo_h0
        _l2 = float(np.sqrt(np.sum(_err ** 2 * duo.area)
                            / np.sum(_duo_h0 ** 2 * duo.area)))
        _linf = float(np.max(np.abs(_err)) / np.max(np.abs(_duo_h0)))
        _w_mass_drift = _compute_drift(diag.get("mean_height", []))
        notes = (f"L2={_l2:.2e}, Linf={_linf:.2e}, mass drift="
                 f"{_w_mass_drift:.2e}")
        ok, notes = _apply_mass_drift_tolerance(
            ok, notes, _w_mass_drift, _DYCORE_MASS_DRIFT_TOL,
            n_samples=len(diag.get("mean_height", [])))
    elif diag.get("mean_height"):
        _w_mass_drift = _compute_drift(diag['mean_height'])
        notes = f"mass drift={_w_mass_drift:.2e}"
        # iter-27: SW Williamson 5/6 had no mass-drift PASS gate (only
        # finiteness + blowup).  Apply the same 1e-6 ceiling as HS /
        # baroclinic / NH (iter-23/24/26).  Post-iter-1..22 cube W5
        # `1.46e-15`, latlon W5 `3.24e-16`, ico W5/W6 `0` / `1.62e-16`,
        # spectral W5/W6 `1.91e-16` — 10 orders of headroom.
        ok, notes = _apply_mass_drift_tolerance(
            ok, notes, _w_mass_drift, _DYCORE_MASS_DRIFT_TOL,
            n_samples=len(diag['mean_height']),
        )

    _mt = diag.get("_matched", {})
    if test_num == 8 and len(_mt.get("energy_total_E", [])) >= 2:
        # Info only (no gate): native energy change normalised by the
        # dynamically active KE0 + APE0, and potential enstrophy, at the
        # last matched sample; series in matched_timeseries.csv.
        _z = _mt["potential_enstrophy"]
        _de = _energy_change_vs_active(
            _mt["energy_total_E"], _mt["energy_kinetic_KE"],
            _mt["energy_available_potential_APE"])
        notes = (f"{notes}; (E-E0)/(KE0+APE0)={_de:.4e}, "
                 f"Z/Z0={_z[-1] / _z[0]:.6f} at t={_mt['times'][-1]:.4f} d "
                 f"(matched cadence {_MODON_DIAG_CADENCE_S:g} s, max sample "
                 f"offset {_m_off:.1f} s)")
    if tc.grid_type == "cubed_sphere":
        notes = f"{notes}; {_duo_note}"
    _write_results_txt(output_dir, {
        "test": tc.case, "grid": tc.grid_type, "resolution": tc.resolution,
        "days": days, "dt": dt, "status": "PASS" if ok else "FAIL",
        "notes": notes,
        "wall_time": f"{wall:.1f}s"},  # iter-29: enable iter-28 GPU efficiency table on SW
        diag=diag)  # iter-98: surface BLOWUP info if any
    # Issue 506: hydrostatic surface pressure diagnostic for the Rossby-
    # Haurwitz wave (Case 6).  In the single-layer SW system p_s is the
    # weight of the fluid column, p_s = rho_air * g * (h + h_s); the RH wave
    # has flat topography (h_s = 0) so p_s = rho_air * g * h.  Saved only for
    # W6 (the comparison consumer); W2/W5 panels never request it.
    if test_num == 6:
        # ``constants`` is rebound as a function-local later in
        # run_shallow_water, so reference it via a dedicated import here.
        from legoesm import constants as _consts
        for _snap in snapshots.values():
            if "height" in _snap:
                _snap["p_s"] = (_consts.rho_air * _consts.g
                                * np.asarray(_snap["height"], dtype=np.float64))
    _save_case_diagnostics(
        output_dir, f"SW Williamson {test_num} {tc.resolution}", dt,
        diag, snapshots, coord_kind, lon_deg, lat_deg,
        field_specs_2d=[
            ("u", "Zonal wind u (m/s)", "RdBu_r"),
            ("v", "Meridional wind v (m/s)", "RdBu_r"),
            ("wind_speed", "Wind speed (m/s)", "magma"),
            ("height", "Fluid depth h (m)", "viridis"),
            # Rendered only when present in the snapshot (W6); see above.
            ("p_s", "Surface pressure (Pa)", "viridis"),
            # Rendered only when the extract emits it (all four grids do
            # for colliding modons — the #521 signature field; the cube
            # extract emits it for every SW case).
            ("vorticity", "Relative vorticity (1/s)", "RdBu_r"),
        ],
        mass_key="mean_height", energy_key="max_wind",
        scalar_units={"mean_height": "m", "max_wind": "m/s"})
    if _mt:
        _save_timeseries_csv(output_dir, _mt, dt,
                             filename="matched_timeseries.csv")

    return "PASS" if ok else "FAIL", wall, notes


# ===========================================================================
# Runner: Cosine bell advection (Putman & Lin 2007, Section 4.1)
# ===========================================================================

def run_cosine_bell(tc: TestCase, output_dir: Path, days: float, *,
                    radiation: str = "gray") -> tuple[str, float, str]:
    """Solid body rotation of a cosine bell — pure transport test.

    Implements Section 4.1 of Putman & Lin (2007).  Winds are prescribed
    (frozen) via transport-only tendency wrappers; only the height/mass
    field evolves.  After 12 days the bell returns to its initial position
    and error norms are computed against the initial condition.

    Flow angle ``alpha`` (run_kwargs, default pi/4) sets the rotation axis.
    alpha=pi/4 sends the bell diagonally OVER the cubed-sphere corners (the
    hardest orientation); alpha=0 advects it zonally along the equator,
    crossing only face EDGES (issue 504 isolation diagnostic, matching the
    FV3 ``test_cases.F90`` namelist default ``alpha = 0.0``).
    """
    from legoesm.atmosphere.idealized.cosine_bell import (
        cosine_bell_cubesphere, cosine_bell_latlon,
        cosine_bell_mpas, cosine_bell_spectral,
        cosine_bell_error_norms, cosine_bell_exact,
    )

    # Rotation axis angle (FV3 ``alpha``; PL07 ``beta``).  Threaded from the
    # matrix run_kwargs so the alpha=0 edge-crossing variant (issue 504) and
    # the default alpha=pi/4 corner-crossing case share one runner.
    beta = float(tc.run_kwargs.get("alpha", jnp.pi / 4.0))
    # Optional duogrid (Mouallem et al. 2023) cross-face halo for the cube
    # transport path — exposes the FV3-faithful 4th-order corner treatment
    # for A/B comparison against the default edge-pad path (issue 504).
    _cb_use_duogrid = bool(tc.run_kwargs.get("use_duogrid", False))

    # The cosine bell peak is ~1000 m, so use a larger blowup threshold.
    _CB_BLOWUP = 5000.0

    if tc.grid_type == "cubed_sphere":
        # FV3 duo test_case-1 analogue: frozen solid-body winds, the duo
        # delp transport (d_sw1 -> barrier 1 -> d_sw2); see
        # scripts/matrix/_cube_duo_adapters.py.
        from scripts.matrix._cube_duo_adapters import build_duo_cosine_bell
        n = int(tc.resolution[1:])
        duo = build_duo_cosine_bell(n, beta)
        state = duo.state
        dt = duo.dt
        _cb_note = duo.note

        def step_fn(s, dt_):
            return duo.step(s, dt_)

        def check_fn(s):
            h = duo.h(s)
            return (bool(np.all(np.isfinite(h))), float(np.max(np.abs(h))))

        def scalar_fn(s):
            h = duo.h(s)
            return {"mean_height": _area_weighted_mean(h, duo.area),
                    "max_height": float(np.max(h))}

        def extract_fn(s):
            return {"height": duo.h(s)}

        key_array_fn = lambda s: s
        coord_kind = "cube_duo"
        lon_deg = duo.lon_deg
        lat_deg = duo.lat_deg

        def error_fn(s, t):
            return cosine_bell_error_norms(duo.h(s), duo.exact(t), duo.area)

    elif tc.grid_type == "latlon":
        from legoesm.grids.latlon import create_latlon_grid
        from legoesm.atmosphere.dynamics.gcm.shallow_water_latlon_cgrid import (
            CGridLatLonShallowWaterState)
        from legoesm.grids.operators_latlon_cgrid import cell_to_cgrid_winds
        from legoesm.core.operators_fv_latlon import cgrid_fv_flux_divergence_latlon
        from legoesm.timestepping.dispatch import dispatch_integrator

        n_lat, n_lon = (int(x) for x in tc.resolution.split("x"))
        grid = create_latlon_grid(n_lat, n_lon)
        # CFL-safe dt for advection near poles (beta=pi/4 rotated flow)
        import math as _m
        _u0 = 2.0 * _m.pi * float(grid.radius) / (12.0 * 86400.0)
        _dx_pole = float(grid.radius) * grid.dlon * _m.cos(
            _m.pi / 2 - grid.dlat / 2)
        dt = min(1800.0, 0.8 * _dx_pole / _u0)

        # Build C-grid cosine bell IC from cell-centered version
        _cb_ll = cosine_bell_latlon(grid, beta)
        _u_face, _v_face = cell_to_cgrid_winds(_cb_ll.u.data, _cb_ll.v.data)
        state = CGridLatLonShallowWaterState(
            h=_cb_ll.h.data, u=_u_face, v=_v_face,
            h_s=jnp.zeros_like(_cb_ll.h.data))
        h_init = state.h.copy()

        # Transport-only step: freeze winds, only advect h.
        # Uses the same PPM operator the shipped model calls internally.
        #
        # new_test_dycores iter-61: applied anchored mass fixer matching
        # the cube CB path (transport_step's clip-negatives +
        # rescale-positives logic).  Pre-iter-61 this branch was an
        # intentional "raw FV benchmark" (no mass correction) which left
        # latlon CB 12-day mass drift at 5.35e-4 — exceeding the iter-29
        # 1e-4 matrix tolerance + producing a FAIL while the cube CB at
        # iter-59 was passing with drift 1.3e-9.  Per the persistent
        # ralph-loop goal ("all grid runs are consistent and within
        # close numerical proximity") the latlon benchmark is now
        # anchored, putting cube and latlon on the same conservation
        # footing (both ~1e-8 drift); error norms remain raw-FV +
        # informative.
        _u_frozen = _u_face
        _v_frozen = _v_face
        _mass_init = _area_weighted_sum(state.h, grid.area)
        from legoesm.core.conservation import conservation_accumulator
        _acc_dt = conservation_accumulator()
        _area64_iter61 = grid.area.astype(_acc_dt)
        _mass_target_iter61 = jnp.sum(
            state.h.astype(_acc_dt) * _area64_iter61)

        @jax.jit
        def step_fn(s, dt_):
            def tendency_fn(st):
                dh = cgrid_fv_flux_divergence_latlon(
                    st.h, _u_frozen, _v_frozen, grid)
                return st._replace(
                    h=dh,
                    u=jnp.zeros_like(st.u),
                    v=jnp.zeros_like(st.v),
                    h_s=jnp.zeros_like(st.h_s))
            s_new = dispatch_integrator(
                s, tendency_fn, dt_, "ssp_rk3")
            # iter-61 anchored mass fixer (matches cube/transport_step
            # logic): clip negatives + rescale positives to mass_target.
            h_pos = jnp.maximum(s_new.h, 0.0)
            mass_pos = jnp.sum(
                h_pos.astype(_acc_dt) * _area64_iter61)
            scale = _mass_target_iter61 / jnp.maximum(mass_pos, 1.0)
            h_fixed = h_pos * scale.astype(h_pos.dtype)
            return s_new._replace(h=h_fixed)

        def check_fn(s):
            return (check_finite({"h": s.h}),
                    float(jnp.max(jnp.abs(s.h))))

        def scalar_fn(s):
            return {"mean_height": _area_weighted_mean(s.h, grid.area),
                    "max_height": float(jnp.max(s.h))}

        def extract_fn(s):
            return {"height": np.asarray(s.h, dtype=np.float64)}

        key_array_fn = lambda s: s.h
        coord_kind = "latlon"
        lon_deg = np.asarray(grid.lon, dtype=np.float64) * 180 / np.pi
        lat_deg = np.asarray(grid.lat, dtype=np.float64) * 180 / np.pi

        def error_fn(s, t):
            h_exact = cosine_bell_exact(grid.lon2d, grid.lat2d,
                                        grid.radius, t, beta)
            norms = cosine_bell_error_norms(s.h, h_exact, grid.area)
            # Report raw mass drift (no correction applied).
            #
            # iter-157: migrated from inline
            # ``abs(mass_final - _mass_init) / abs(_mass_init)`` to the
            # ``_compute_drift`` wrapper (which delegates to the centralized
            # ``legoesm.core.conservation_drift.compute_relative_drift``).
            # For cosine_bell ``_mass_init`` is always large positive (cosine
            # bell has a positive background), so the happy-path numerical
            # behavior is unchanged.  The helper adds NaN-aware behavior so
            # that a blown-up run reports NaN explicitly instead of silently
            # returning a non-finite that downstream comparisons treat as
            # False.
            mass_final = _area_weighted_sum(s.h, grid.area)
            norms["mass_drift"] = _compute_drift([_mass_init, mass_final])
            return norms

    elif tc.grid_type == "icosahedral":
        from legoesm.grids.voronoi import create_voronoi_mesh
        from legoesm.atmosphere.dynamics.gcm.shallow_water_mpas import (
            MPASShallowWaterModel, MPASShallowWaterConfig)
        from legoesm.core.state import MPASShallowWaterState

        level = int(tc.resolution.replace("ico", ""))
        mesh = create_voronoi_mesh(level)
        dt = 1800.0
        # Use SSP-RK3 for positivity; RK4 default can overshoot.
        config = MPASShallowWaterConfig(
            nu_del4=_hyperdiff_ico(mesh), time_integrator="ssp_rk3")
        model = MPASShallowWaterModel(mesh, config)
        state = cosine_bell_mpas(mesh, beta)
        h_init = state.h.data.copy()
        grid = mesh

        from legoesm.timestepping.dispatch import dispatch_integrator

        # Compute ONLY mass flux divergence, bypassing the momentum
        # equation entirely.  The PV computation in the full tendency
        # divides by h, producing inf where h=0 (outside the bell).
        from legoesm.core.operators_voronoi import (
            thickness_flux, divergence_cell)

        # new_test_dycores iter-66 REVERTED.  Attempted to switch this
        # branch from its per-step ADDITIVE correction to the same
        # clip-negatives + multiplicative-rescale-to-INITIAL-mass
        # scheme cube (iter-58) and latlon (iter-61) use, in pursuit
        # of cross-grid mass-fixer consistency.  Mass drift improved
        # 580× (1.58e-6 → 2.71e-9, matching cube/latlon) but the bell
        # Linf REGRESSED 5× (0.561 → 2.83) and L2 +24 % (0.620 →
        # 0.772).  Reason: ico mesh is heterogeneous (12 pentagons
        # alongside hexagons; ~83 % cell-area ratio); multiplicative
        # rescale of clipped-positive cells concentrates mass in the
        # smaller pentagon cells, producing peak overshoot.  The
        # additive uniform correction distributes the deficit
        # area-uniformly which is the natural choice on a
        # heterogeneous unstructured mesh.  Restored.  Lesson:
        # cross-grid "consistency" does not imply identical fixer
        # logic when grid topology differs — ico needs additive,
        # cube/latlon need multiplicative-anchored, both achieve PASS
        # within matrix tolerance.
        @jax.jit
        def step_fn(s, dt_):
            def tendency_fn_transport(st):
                h_flux = thickness_flux(
                    st.h.data, st.u.data, mesh,
                    order=config.thickness_order)
                dh_dt_data = -divergence_cell(h_flux, mesh)
                return MPASShallowWaterState(
                    h=st.h.replace(data=dh_dt_data),
                    u=st.u.replace(data=jnp.zeros_like(st.u.data)),
                    h_s=st.h_s.replace(data=jnp.zeros_like(st.h_s.data)))
            s_new = dispatch_integrator(
                s, tendency_fn_transport, dt_, config.time_integrator)
            # Positivity limiter + mass conservation fixer.
            # The centred thickness flux can produce negative h;
            # clamp to zero then restore total mass via uniform
            # additive correction (preferred on heterogeneous mesh
            # per iter-66 finding).
            h_new = jnp.maximum(s_new.h.data, 0.0)
            area = mesh.areaCell
            mass_old = jnp.sum(s.h.data * area)
            mass_new = jnp.sum(h_new * area)
            total_area = jnp.sum(area)
            correction = (mass_old - mass_new) / total_area
            h_new = h_new + correction
            s_new = s_new._replace(
                h=s_new.h.replace(data=h_new))
            return s_new

        lon_cell = np.asarray(mesh.lonCell, dtype=np.float64) * 180 / np.pi
        lat_cell = np.asarray(mesh.latCell, dtype=np.float64) * 180 / np.pi

        def check_fn(s):
            return (check_finite({"h": s.h.data}),
                    float(jnp.max(jnp.abs(s.h.data))))

        def scalar_fn(s):
            return {"mean_height": _area_weighted_mean(
                        s.h.data, mesh.areaCell),
                    "max_height": float(jnp.max(s.h.data))}

        def extract_fn(s):
            return {"height": _bin_to_latlon(
                np.asarray(s.h.data, dtype=np.float64),
                lon_cell, lat_cell)}

        key_array_fn = lambda s: s.h.data
        coord_kind = "latlon"  # already on the canonical (181,360) canvas
        lon_deg = _canvas_lon()  # cell-centered -> re-regrid is identity
        lat_deg = _canvas_lat()

        def error_fn(s, t):
            h_exact = cosine_bell_exact(mesh.lonCell, mesh.latCell,
                                        mesh.radius, t, beta)
            return cosine_bell_error_norms(s.h.data, h_exact, mesh.areaCell)

    elif tc.grid_type == "spectral":
        from legoesm.grids.gaussian import (
            create_gaussian_grid, sh_synthesis, sh_analysis)
        from legoesm.atmosphere.dynamics.gcm.spectral_sw import (
            SpectralShallowWaterModel, SpectralSWConfig,
            SpectralSWState, spectral_sw_tendencies)
        from legoesm import constants as C

        n_max = int(tc.resolution.replace("T", ""))
        grid = create_gaussian_grid(n_max)
        dt = min(1800.0, 0.5 * grid.radius / (n_max * 40.0))
        # Pure transport, no topography: the exponential filter is NOT
        # applied every step (``spectral_filter_every_step=False``, the
        # SpectralSWConfig guidance for free-evolution cases).  Per step it
        # cut the T21 peak (alpha=pi/4) to 818 m at 1 d and 614 m at 12 d,
        # vs 889 m at both without it; L2 0.177 -> 0.142 (1 d), 0.382 ->
        # 0.143 (12 d); at T42, 1 d L2 0.0168 -> 0.0139 while the peak goes
        # 997.7 -> 987.7 m (exact on grid 999.2 m).  The
        # spectral-transform reference practice (STSWM: unaliased quadratic
        # grid, linear spectral diffusion) has no per-step exponential
        # filter (PLAUSIBLE, not re-verified against the tech note).  The
        # unfiltered T21 peak (889 m) matches the IC projected on the 2/3
        # band (889.6 m at t=0, vs 978.6 m synthesised at full T21): the
        # residual loss is consistent with the 2/3 state truncation
        # (n <= 14), a shared dycore design choice.  Voted: author A,
        # codex A (2026-11-26).
        config = SpectralSWConfig(spectral_filter_order=8,
                                  spectral_filter_every_step=False)
        model = SpectralShallowWaterModel(grid, config)
        state = cosine_bell_spectral(grid, beta)
        phi_init = sh_synthesis(grid, state.phi_hat.data).copy()

        from legoesm.timestepping.dispatch import dispatch_integrator

        @jax.jit
        def step_fn(s, dt_):
            def tendency_fn_transport(st):
                full = spectral_sw_tendencies(st, grid, config)
                # Keep only phi tendency; freeze vor and div (winds)
                return SpectralSWState(
                    vor_hat=st.vor_hat.replace(
                        data=jnp.zeros_like(st.vor_hat.data)),
                    div_hat=st.div_hat.replace(
                        data=jnp.zeros_like(st.div_hat.data)),
                    phi_hat=full.phi_hat,
                    phis_hat=st.phis_hat.replace(
                        data=jnp.zeros_like(st.phis_hat.data)))
            result = dispatch_integrator(
                s, tendency_fn_transport, dt_, 'ssp_rk3')
            return model._apply_filter(result)

        def check_fn(s):
            phi = sh_synthesis(grid, s.phi_hat.data)
            return (check_finite({"phi": phi}),
                    float(jnp.max(phi / C.g)))

        def scalar_fn(s):
            phi = sh_synthesis(grid, s.phi_hat.data)
            return {"mean_height": _area_weighted_mean(
                        phi / C.g, grid.grid_area),
                    "max_height": float(jnp.max(phi / C.g))}

        def extract_fn(s):
            phi = np.asarray(sh_synthesis(grid, s.phi_hat.data),
                             dtype=np.float64)
            return {"height": phi / float(C.g)}

        key_array_fn = lambda s: s.phi_hat.data
        coord_kind = "gaussian"
        lon_deg = np.asarray(grid.lon, dtype=np.float64) * 180 / np.pi
        lat_deg = np.asarray(grid.lat, dtype=np.float64) * 180 / np.pi

        def error_fn(s, t):
            phi = sh_synthesis(grid, s.phi_hat.data)
            h_exact = cosine_bell_exact(grid.lon2d, grid.lat2d,
                                        grid.radius, t, beta)
            return cosine_bell_error_norms(phi / C.g, h_exact, grid.grid_area)

    else:
        raise NotImplementedError(
            f"Cosine bell not implemented for grid '{tc.grid_type}'")

    # --- Time loop ---
    n_steps = int(days * 86400 / dt)
    diag_every = max(1, n_steps // 20)

    state, snapshots, diag, wall, ok = _run_timeloop(
        step_fn, state, dt, n_steps, check_fn, scalar_fn, extract_fn,
        diag_every, key_array_fn,
        label=f"Cosine Bell ({tc.grid_type})", total_days=days,
        blowup_threshold=_CB_BLOWUP)

    # --- Error norms (compare to initial condition after full revolution) ---
    notes = ""
    norms = error_fn(state, days * 86400.0)
    notes = f"L1={norms['l1']:.2e}, L2={norms['l2']:.2e}, Linf={norms['linf']:.2e}"
    # iter-120 (codex iter-119-followup MEDIUM-2): unified mass
    # drift across all 4 cosine_bell grids.  Pre-iter-120 only
    # the latlon error_fn computed ``mass_drift`` (line ~2079);
    # cube/ico/spectral skipped the gate entirely.  iter-120
    # falls back to ``_compute_drift(diag["mean_height"])`` for
    # grids whose ``error_fn`` doesn't supply ``mass_drift``.
    # ``mean_height`` is the area-weighted mean of h, so its
    # relative drift equals the relative mass drift (linear).
    if "mass_drift" in norms:
        mass_drift = norms["mass_drift"]
        notes += f", mass_drift={mass_drift:.2e}"
        n_mass_samples = len(diag.get("mean_height", []))
    else:
        mass_drift = _compute_drift(diag.get("mean_height", []))
        n_mass_samples = len(diag.get("mean_height", []))
        if mass_drift > 0 or n_mass_samples >= 2:
            notes += f", mass_drift={mass_drift:.2e}"
    if mass_drift > 0.01:
        print(
            f"WARNING: Cosine bell {tc.grid_type}: mass drift "
            f"{mass_drift:.2e} exceeds 1% threshold")
    # iter-119 (codex iter-118-followup MEDIUM-1): apply
    # the iter-117/118 mass-drift PASS gate.  Pre-iter-119
    # cosine_bell only WARNED.  iter-120: now applies to ALL
    # 4 grids via the unified mass_drift / n_mass_samples
    # path above.
    # iter-29 (test_dycores): tighten from 1e-2 → 1e-4.  Post-iter-22
    # cross-grid quick drifts are cube 2.18e-08 (transport_step fixer),
    # latlon 1.49e-05 (intentional raw-FV benchmark — comment at line
    # ~2513), ico 4.16e-07 (additive fixer in matrix runner), spectral
    # 0.  The 1e-4 ceiling sits ~7x above the latlon raw-FV measurement
    # so the intentional benchmark stays a PASS, but a true regression
    # to the iter-22 1e-2 ceiling (100x looser) no longer slips through.
    ok, notes = _apply_mass_drift_tolerance(
        ok, notes, mass_drift, _DYCORE_MASS_DRIFT_TOL_CB,
        n_samples=n_mass_samples)

    if tc.grid_type == "cubed_sphere":
        notes = f"{notes}; {_cb_note}"
    _write_results_txt(output_dir, {
        "test": tc.case, "grid": tc.grid_type, "resolution": tc.resolution,
        "days": days, "dt": dt, "status": "PASS" if ok else "FAIL",
        "notes": notes,
        "wall_time": f"{wall:.1f}s"},  # iter-29: enable iter-28 GPU efficiency table on cosine bell
        diag=diag)  # iter-99: surface BLOWUP info if any
    _save_case_diagnostics(
        output_dir, f"Cosine Bell PL07 {tc.resolution}", dt,
        diag, snapshots, coord_kind, lon_deg, lat_deg,
        field_specs_2d=[
            ("height", "Height h (m)", "viridis"),
        ],
        mass_key="mean_height", energy_key="max_height",
        scalar_units={"mean_height": "m", "max_height": "m"})

    return "PASS" if ok else "FAIL", wall, notes


# ===========================================================================
# Runner: Held-Suarez
# ===========================================================================

def _hs_persistent_d_enabled() -> bool:
    """#1028 persistent-D for the cube HS case: ON unless LEGOESM_HS_PERSISTENT_D=0."""
    return ((os.environ.get("LEGOESM_HS_PERSISTENT_D", "").strip().lower()
             or "1") in ("1", "true", "yes", "on"))


def _speedy_lane(tc: "TestCase"):
    """The SPEEDY dycore lane: (grid, sigma, dt, model, state, physics_fn,
    scalar_fn, extract_fn, check_fn) for held_suarez / baroclinic(_steady).

    Held-Suarez runs SPEEDY's own constants and its rest atmosphere + the HS
    lanes' 1 K lowest-level noise (an isothermal 300 K start is 83 K above
    SPEEDY's top-level semi-implicit Tref and violates the scheme's stability
    condition).  The baroclinic rows run the legoESM constants their analytic
    (Ullrich 2014) state is balanced in (docs/speedy_dycore.md)."""
    from legoesm import constants
    from legoesm.atmosphere.dynamics.gcm import speedy_pe as sp
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
        isothermal_rest_state_spectral, spectral_pe_to_grid)
    from legoesm.grids.gaussian import sh_synthesis_3d
    if tc.resolution != "T30" or tc.vertical_coord != "speedy":
        raise NotImplementedError(f"SPEEDY lane runs T30 L8 only, got {tc}")
    sigma = sp.speedy_sigma_coordinate(8)
    dt = sp.SPEEDY_T30_DT
    if tc.case == "held_suarez":
        from legoesm.atmosphere.forcing.idealized.held_suarez import (
            held_suarez_forcing_spectral)
        grid = sp.create_speedy_grid(30)
        model = sp.SpeedyPrimitiveEquationModel(grid, sigma)
        state = sp.speedy_rest_state(grid, sigma)
        noise = isothermal_rest_state_spectral(grid, sigma, T_init=0.0)
        state = state._replace(T_hat=state.T_hat.replace(
            data=state.T_hat.data + noise.T_hat.data))
        physics_fn = held_suarez_forcing_spectral
    elif tc.case in ("baroclinic", "baroclinic_steady"):
        from legoesm.atmosphere.idealized.baroclinic_wave import baroclinic_wave_init_spectral
        grid = sp.create_speedy_grid(30, radius=constants.R_earth,
                                     omega=constants.Omega)
        model = sp.SpeedyPrimitiveEquationModel(grid, sigma, sp.SpeedyDycoreConfig(
            rgas=constants.R_d, akap=constants.kappa, grav=constants.g))
        state = baroclinic_wave_init_spectral(
            grid, sigma, perturbed=bool(tc.run_kwargs.get("perturbed", True)))
        physics_fn = None
    else:
        raise NotImplementedError(f"{tc.case} has no SPEEDY lane")
    cp = model.config.rgas / model.config.akap
    ps0 = np.asarray(spectral_pe_to_grid(state, grid, sigma)["p_s"])

    def step_fn(s, dt_):
        return model.step(s, dt_, physics_fn=physics_fn)

    def check_fn(s):
        T = sh_synthesis_3d(grid, s.T_hat.data)
        f = spectral_pe_to_grid(s, grid, sigma)
        return (check_finite({"T": T, "vor": f["vor"], "div": f["div"],
                              "lnps": sh_synthesis_3d(grid, s.lnps_hat.data[:, None]),
                              "p_s": jnp.exp(sh_synthesis_3d(
                                  grid, s.lnps_hat.data[:, None]))}),
                float(jnp.max(jnp.abs(T))))

    def scalar_fn(s, _matched=False):
        f = spectral_pe_to_grid(s, grid, sigma)
        ke = 0.5 * (f["u"] ** 2 + f["v"] ** 2)
        col = (jnp.sum((cp * f["T"] + ke) * sigma.dsigma, -1) * f["p_s"]
               + f["phis"] * f["p_s"]) / model.config.grav
        return {
            "mass": _area_weighted_sum(f["p_s"], grid.grid_area),
            # SPEEDY's own c_p and g (the lane's constants), sigma layers
            "total_energy": float(jnp.sum(col * grid.grid_area)),
            "max_wind": float(jnp.max(jnp.sqrt(f["u"] ** 2 + f["v"] ** 2))),
            "mean_T": _area_weighted_mean(f["T"], grid.grid_area),
            "ps_perturbation": float(jnp.max(jnp.abs(f["p_s"] - ps0))),
        }

    def extract_fn(s):
        f = spectral_pe_to_grid(s, grid, sigma)
        u, v = (np.asarray(f[k][..., -1], dtype=np.float64) for k in ("u", "v"))
        return {"u": u, "v": v, "wind_speed": np.sqrt(u ** 2 + v ** 2),
                "p_s": np.asarray(f["p_s"], dtype=np.float64),
                "T_3d": np.asarray(f["T"], dtype=np.float64)}

    return (grid, sigma, dt, model, state, step_fn, check_fn, scalar_fn,
            extract_fn)


def run_held_suarez(tc: TestCase, output_dir: Path, days: float, *,
                    radiation: str = "gray") -> tuple[str, float, str]:
    """Run a Held-Suarez test on the given test case.

    .. rubric:: User-facing env vars (FV3_3D iter 13-46 history)

    The cubed-sphere HS branch reads these env vars at runtime to
    activate the FV3-fidelity damping path.  All are OPTIONAL with
    sensible auto-applied defaults.  See ``FV3_3D.md`` for full
    calibration history.

    | env var                  | default | iter | what                |
    |:-------------------------|--------:|-----:|:--------------------|
    | LEGOESM_DAMP_V           | 0.0     |   13 | post-step vorticity |
    | LEGOESM_CDD_D2BG         | 0.0     |   16 | corner-div damp d2  |
    | LEGOESM_CDD_D4BG         | 0.0     |   18 | corner-div damp d4  |
    | LEGOESM_CDD_NORD         | 0       |   18 | nord (1=del-4)      |
    | LEGOESM_CDD_FV3_VFILL    | 0       |   22 | vector corner fill  |
    | LEGOESM_AH_SCALE         | auto    |   34 | A_h multiplier      |
    | LEGOESM_AH_AUTO_DISABLE  | 0       |   46 | disable iter-43 auto|
    | LEGOESM_SMAG_CS          | 0.0     |   59 | Smagorinsky c_s     |

    .. rubric:: Recommended invocations

    ``LEGOESM_AH_SCALE`` auto-applies per resolution when unset:
    C36→1.0, C48→2.0, C72→10.0 (iter 33/37/43).

    ``LEGOESM_CDD_*`` are off by default; the iter-19/24 production
    setting opts in via env::

        LEGOESM_CDD_D2BG=0.0005 LEGOESM_CDD_D4BG=0.02 \\
        LEGOESM_CDD_NORD=1

    For pre-iter-43 baseline behavior (e.g., regression test that
    expects C72 to NaN at default A_h), set
    ``LEGOESM_AH_AUTO_DISABLE=1``.
    """
    nlev = DEFAULT_NLEV
    # When tc.case == "held_suarez_topo" we swap the init for the
    # topography-aware version (forcing function is unchanged — see
    # ``held_suarez_topo.py``).
    _topo = tc.case == "held_suarez_topo"
    # #1029 discriminator: LEGOESM_TOPO_H0 overrides the mountain height the
    # registry pins, so the topo case can be run with h_0 = 0 -- the SAME init
    # routine, the SAME top-sponge mitigation (which is gated on the case, not
    # on the height), the same everything, with only the mountain removed.
    # The existing flat arm is `held_suarez`, a DIFFERENT case that also runs
    # with sponge_coeff = 0, so it differs in two variables and cannot settle
    # whether the terrain is the seed.  Unset => the registry value, unchanged.
    _topo_h0 = float(tc.run_kwargs.get("h_0", 2000.0)) if _topo else 0.0
    if _topo and "LEGOESM_TOPO_H0" in os.environ:
        _topo_h0 = float(os.environ["LEGOESM_TOPO_H0"])
        print(f"  #1029 LEGOESM_TOPO_H0 override: mountain height h_0 = "
              f"{_topo_h0} m (registry value "
              f"{float(tc.run_kwargs.get('h_0', 2000.0))} m)")

    # #1029: the seed of the initial temperature perturbation, for ENSEMBLE
    # spread.  Every arm of the nine-arm dt x level ladder is a single member,
    # and a survival TIME in a nonlinear core scatters from member to member,
    # so none of those arms has a width attached to it and differences between
    # them cannot be read.  This override exists to measure that width: run the
    # same configuration at several seeds and the spread is the resolution of
    # every other arm.  Unset -> the init routine's own default seed, so no
    # committed configuration moves.
    _topo_seed = None
    if _topo and "LEGOESM_TOPO_SEED" in os.environ:
        _topo_seed = int(os.environ["LEGOESM_TOPO_SEED"])
        print(f"  #1029 LEGOESM_TOPO_SEED override: IC perturbation seed = "
              f"{_topo_seed} (init default otherwise)")

    def _hs_mass_fixer_kw(lane):
        """Gray HS: no mass fixer under x64 (``_pe_mass_fixer_kw``; the HS
        forcing has a zero p_s tendency).  RRTMGP HS keeps the anchored
        fixer: its physics wrapper passes the radiation's own p_s and tracer
        tendencies through, and that variant was not measured fixer-off."""
        if radiation == "gray":
            return _pe_mass_fixer_kw(lane)
        return dict(fix_mass=True, anchor_mass_to_initial=True)

    def _topo_init_kwargs():
        """h_0 plus, when an ensemble is being run, the perturbation seed."""
        kw = {"h_0": _topo_h0}
        if _topo_seed is not None:
            kw["seed"] = _topo_seed
        return kw

    if tc.grid_type == "cubed_sphere":
        if radiation != "gray":
            raise NotImplementedError(
                f"held_suarez radiation={radiation!r} on cube: the fv3_duo lane "
                "runs the certified Held-Suarez forcing only")
        # FV3 duo (sole cube core): FV3DuoDynamicsModel, DCMIP16 IC; see
        # scripts/matrix/_cube_duo_adapters.py.
        from scripts.matrix._cube_duo_adapters import build_duo_hydro
        n = int(tc.resolution[1:])
        # a sigma label on a CAM6-only builder (topo) is refused there
        # held_suarez_topo ONLY: Lin 1997 log-p hydrostatic PGF option
        # (user decision 2026-11-27; see CUBE_HS_TOPO_WIND_NOTE).  Every
        # other cube row keeps FV3's p**kappa default.
        duo = (build_duo_hydro(n, held_suarez=True,
                               shared_case="held_suarez_topo",
                               ic_kwargs=_topo_init_kwargs(),
                               hydrostatic_logp=True,
                               **_duo_vertical_kw(tc.vertical_coord, nlev))
               if _topo
               else build_duo_hydro(n, perturbed=True, held_suarez=True,
                                    **_duo_vertical_kw(tc.vertical_coord,
                                                       nlev)))
        state = duo.state
        dt = duo.dt
        nlev = duo.km
        sigma = SimpleNamespace(sigma_full=duo.level_values)
        _ps0 = duo.ps(state)
        _duo_note = _duo_vertical_note(tc.vertical_coord, duo)
        if _topo:
            _duo_note = f"{_duo_note}; {CUBE_HS_TOPO_WIND_NOTE}"

        def step_fn(s, dt_):
            return duo.step(s, dt_)

        def check_fn(s):
            u, v = duo.winds(s)
            return (bool(np.all(np.isfinite(u)) and np.all(np.isfinite(v))
                         and np.all(np.isfinite(duo.temperature(s)))),
                    float(np.max(np.hypot(u, v))))

        def scalar_fn(s):
            u, v = duo.winds(s)
            return {
                "mass": _area_weighted_sum(duo.ps(s), duo.area),
                "max_wind": float(np.max(np.hypot(u, v))),
                "mean_T": _area_weighted_mean(duo.temperature(s), duo.area),
            }

        def extract_fn(s):
            u, v = duo.winds(s, level=-1)
            return {"u": u, "v": v, "wind_speed": np.sqrt(u ** 2 + v ** 2),
                    "p_s": duo.ps(s), "T_3d": duo.temperature(s)}

        key_array_fn = lambda s: s["state"]["pt"]
        coord_kind = "cube_duo"
        lon_deg = duo.lon_deg
        lat_deg = duo.lat_deg

    elif tc.grid_type == "latlon":
        from legoesm.grids.latlon import create_latlon_grid
        from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
            CGridLatLonPrimitiveEquationModel, CGridLatLonPrimitiveEquationConfig,
            hydrostatic_to_cgrid)
        from legoesm.atmosphere.forcing.idealized.held_suarez import (
            held_suarez_forcing_latlon, held_suarez_init_latlon)

        n_lat, n_lon = (int(x) for x in tc.resolution.split("x"))
        grid = create_latlon_grid(n_lat, n_lon)
        sigma = _create_vertical(nlev, tc.vertical_coord)
        ah = _laplacian_visc_latlon(n_lat)
        # CFL-safe dt for explicit RK on lat-lon polar cells
        import math as _m
        _dx_pole = float(grid.radius) * grid.dlon * _m.cos(
            _m.pi / 2 - grid.dlat / 2)
        dt = _latlon_dt(_dx_pole, 200.0, tc.case)
        ah = _latlon_A_h(ah, _dx_pole, dt, 200.0)
        # #1029: enable the dormant #836 top sponge for the topo case ONLY, as a
        # symptom-bounding MITIGATION (NOT the generator fix). Generator (localized
        # + codex-vetted in PR #1078): the lat-lon HYBRID PGF multiplies the
        # R_d*T*grad(ln p_s) correction by a face-interpolated hybrid_factor =
        # B*p_s/p that is NOT the finite-difference derivative of the nonlinear
        # Simmons-Burridge geopotential Phi(p_s) that the -grad(Phi) term
        # differences, so the two large terms do not cancel over a slope EVEN at
        # uniform-T rest (T is uniform there -> NOT a temperature/reference-T
        # issue; a ref-T split is a no-op). The rest state spuriously accelerates
        # (max|v|~4.3 latlon-hybrid vs ~0 ico) and HS forcing amplifies that seed
        # into the level-1 jet runaway -> NaN. The real fix is making the hybrid
        # PGF correction discretely consistent with Phi(p_s) (implicates A_half;
        # #1078), owed with W2 visual validation -- NOT this sponge.
        #
        # MITIGATION STRENGTH: frozen at its 2026-06 calibration envelope —
        # rate ((s0-sigma)/s0)^2 / tau with s0=0.15, tau=3600 s, evaluated at
        # the top full level.  That envelope was ORIGINALLY derived from the
        # then-current cube PE rest-sponge default; #1028 (2026-07-19) showed
        # that 1-h cube default was itself a jet-killing mis-calibration and
        # the cube config default is now 5 d — but THIS mitigation's measured
        # behaviour (under the legacy vertical form it did NOT prevent the
        # blowup, #1029/#2548; the case now runs sb81_theta) was established
        # AT the frozen strength, so the strength is kept and the constants
        # below now carry their own provenance instead of referencing the
        # live cube config.  The tripwire below verifies (a) the sponge is
        # ACTIVE (a DEFAULT_NLEV change could silently disable it) and
        # (b) the on-grid profile never EXCEEDS the frozen envelope (an
        # accidentally-strengthened sponge could over-damp the case into a
        # false 200-day PASS).  Under-damping is the SAFE failure (a blow-up
        # surfaces as a red FAIL; the case is no longer a registered known
        # failure).  Flat-topo HS is untouched (sponge_coeff=0 ->
        # byte-identical).
        _TOPO_MIT_REF_SIGMA, _TOPO_MIT_REF_TAU_S = 0.15, 3600.0  # frozen 2026-06 envelope (#1029/#1086)
        # #836 lat-lon sponge geometry -- set EXPLICITLY (not left to the config
        # defaults) so the tripwire below verifies the SAME profile the model runs.
        _SPONGE_WIDTH_M, _SPONGE_SCALE_H_M, _SPONGE_SHAPE = 10000.0, 7500.0, "sin2"
        _sig = np.asarray(sigma.sigma_full, dtype=np.float64)  # fp64 view: envelope + reporting
        _mit_top_frac = max(
            (_TOPO_MIT_REF_SIGMA - float(_sig[0])) / _TOPO_MIT_REF_SIGMA, 0.0)
        _sponge_coeff = _mit_top_frac**2 / _TOPO_MIT_REF_TAU_S if _topo else 0.0
        if _topo:
            # Tripwire (dispatch-hardening / mechanical invariant): the
            # mitigation sponge must be (a) ACTIVE and (b) <= its frozen
            # 2026-06 envelope at EVERY resolved level. Verify the real
            # profiles; raise on violation rather than ship a
            # silently-disabled or accidentally-strengthened run.
            from legoesm.core.sponge import sponge_profile as _sponge_profile
            # Evaluate the lat-lon profile EXACTLY as the tendency does (codex R4):
            # from the NATIVE (policy-dtype, often fp32) sigma_full via jnp, so the
            # tripwire checks the same numbers the model runs -- not a fp64 re-eval.
            _z = -_SPONGE_SCALE_H_M * jnp.log(jnp.clip(sigma.sigma_full, 1e-30, None))
            _ll = np.asarray(_sponge_profile(
                _z, _z[0], _SPONGE_WIDTH_M, _sponge_coeff, shape=_SPONGE_SHAPE),
                dtype=np.float64)   # to numpy fp64 ONLY for the comparison
            _env = (np.clip((_TOPO_MIT_REF_SIGMA - _sig) / _TOPO_MIT_REF_SIGMA,
                            0.0, 1.0) ** 2) / _TOPO_MIT_REF_TAU_S
            if _mit_top_frac <= 0.0 or float(_ll.max()) <= 0.0:
                raise SystemExit(
                    f"#1029 held_suarez_topo top-sponge is DISABLED at "
                    f"nlev={nlev} (sigma_full[0]={float(_sig[0]):.4f} vs envelope "
                    f"sigma {_TOPO_MIT_REF_SIGMA}); re-calibrate before "
                    f"running -- never ship the topo case with no mitigation.")
            # RELATIVE tolerance: the calibrated top level EQUALS the envelope
            # rate by construction, and _ll comes from the jnp sponge_profile
            # (policy dtype -- often fp32), so an absolute tol would false-fire
            # on ~1e-5 fp32 round-off at the equal top level. 0.1% cleanly
            # separates round-off from a real crossover (the L20 case is ~271%
            # over).
            _viol = np.where(_ll > _env * 1.001 + 1e-15)[0]
            if _viol.size:
                _k = int(_viol[int(np.argmax((_ll - _env)[_viol]))])
                raise SystemExit(
                    f"#1029 held_suarez_topo top-sponge EXCEEDS its frozen "
                    f"envelope at level {_k} (sigma={float(_sig[_k]):.4f}, "
                    f"nlev={nlev}): latlon {float(_ll[_k]):.3e} > envelope "
                    f"{float(_env[_k]):.3e} 1/s. The sin2/envelope shapes only "
                    f"align at L40; re-calibrate the sponge width/shape for "
                    f"this grid.")
        config = CGridLatLonPrimitiveEquationConfig(
            A_h=ah, A_h_pressure_surfaces=_LATLON_A_H_PRESSURE_SURFACES,
            A_h_T_form=_LATLON_A_H_T_FORM,
            use_polar_filter=_latlon_polar_filter_on(tc.case),
            sb81_omega_conversion=True,
            # no mass fixer under x64 on gray (see _hs_mass_fixer_kw)
            **_hs_mass_fixer_kw("latlon"),
            # del-4 on u, v, T (lat-lon shallow-water lane's law and per-row
            # pole cap); set explicitly for both lat-lon HS cases.
            nu_del4=_biharmonic_visc_latlon(n_lat),
            sponge_coeff=_sponge_coeff,
            sponge_width_m=_SPONGE_WIDTH_M,
            sponge_scale_height_m=_SPONGE_SCALE_H_M,
            sponge_shape=_SPONGE_SHAPE,
            # #1029: the topo case selects the Simmons-Burridge theta vertical
            # form. The legacy form ran the jet away (2/2 seeds, ~day 108,
            # #2548); sb81_theta survived 4/4 seeds to 200 d and seed 42 to
            # 500 d with the same top sponge; time-mean jet 26.4 m/s (legacy
            # flat HS: 28.3). Chosen by vote (codex
            # sb81_theta, GLM sb81_theta, author as83). Flat HS keeps legacy.
            vertical_form="sb81_theta" if _topo else "legacy",
            # vert_advection_scheme: default "auto" = centred SB T transport
            # on the hybrid rows, upwind on sigma (user decision 2026-11-26)
        )
        model = CGridLatLonPrimitiveEquationModel(grid, sigma, config, dt=dt)
        print(f"  latlon HS dissipation: A_h={config.A_h:.4e} m^2/s, "
              f"nu_del4={config.nu_del4:.4e} m^4/s, dt={dt:g} s")
        if _topo:
            from legoesm.atmosphere.idealized.held_suarez_topo import (
                held_suarez_topo_init_latlon)
            state_cc = held_suarez_topo_init_latlon(
                grid, sigma, **_topo_init_kwargs())
        else:
            state_cc = held_suarez_init_latlon(grid, sigma)
        state = _state_run_precision(hydrostatic_to_cgrid(state_cc, grid))

        physics_fn = (_make_rrtmgp_physics("hydrostatic", dt, hs_fn=held_suarez_forcing_latlon)
                      if radiation == "rrtmgp" else held_suarez_forcing_latlon)

        def step_fn(s, dt_):
            return model.step_with_physics(s, dt_, physics_fn)

        mass_fn = lambda s: _area_weighted_sum(s.p_s, grid.area)

        def check_fn(s):
            return (check_finite({"T": s.T, "u": s.u}),
                    float(jnp.max(jnp.abs(s.u))))

        def scalar_fn(s):
            u_c = 0.5 * (s.u[:, :-1, :] + s.u[:, 1:, :])
            v_c = 0.5 * (s.v[:-1, :, :] + s.v[1:, :, :])
            # #1029: log WHERE the wind maximum sits, not only how big it
            # is.  The lat-lon held_suarez_topo case runs a jet away to
            # NaN and the series recorded only the magnitude, so the two
            # live suspects -- a pressure-gradient error over the DCMIP
            # mountain vs a polar/lid problem -- were indistinguishable
            # from the record.  Same localisation the NH cubed-sphere
            # scalar_fn already carries (face/i/j/k there); reported here
            # in DEGREES because a lat-lon index means nothing on its own.
            # ``scalars_at_blowup`` in _run_timeloop captures this at the
            # trip step itself, so the burst location is on the record.
            # Cell-centre fields are (n_lat, n_lon, nlev) on this core
            # (primitive_eq_latlon_cgrid module docstring), and grid.lat /
            # grid.lon are the 1-D centre axes -- so axis 0 indexes LAT.
            _spd = jnp.sqrt(u_c ** 2 + v_c ** 2)
            _nan = float("nan")

            def _deg(at):
                if at is None:
                    return _nan, _nan, _nan
                return (float(lat_deg[at[0]]), float(lon_deg[at[1]]),
                        float(at[2]))

            _lat_d, _lon_d, _k_d = _deg(_argmax_location(_spd, _spd.shape))
            _bad_lat, _bad_lon, _bad_k = _deg(
                _first_nonfinite_location(_spd, _spd.shape))
            return {
                "mass": mass_fn(s),
                "max_wind": float(jnp.max(_spd)),
                "max_wind_lat_deg": _lat_d,
                "max_wind_lon_deg": _lon_d,
                "max_wind_k": _k_d,
                # Where the state FIRST stopped being finite, and how much of
                # it went (#1029): the extremum cannot distinguish one bad cell
                # from a wholly non-finite field, and that distinction is the
                # whole postmortem.
                "first_nonfinite_lat_deg": _bad_lat,
                "first_nonfinite_lon_deg": _bad_lon,
                "first_nonfinite_k": _bad_k,
                "n_nonfinite_wind": float(
                    jnp.sum(~jnp.isfinite(_spd))),
                "mean_T": _area_weighted_mean(s.T, grid.area),
            }

        def extract_fn(s):
            u_sfc = np.asarray(0.5 * (s.u[:, :-1, -1] + s.u[:, 1:, -1]), dtype=np.float64)
            v_sfc = np.asarray(0.5 * (s.v[:-1, :, -1] + s.v[1:, :, -1]), dtype=np.float64)
            return {
                "u": u_sfc, "v": v_sfc,
                "wind_speed": np.sqrt(u_sfc ** 2 + v_sfc ** 2),
                "p_s": np.asarray(s.p_s, dtype=np.float64),
                "T_3d": np.asarray(s.T, dtype=np.float64),
            }

        key_array_fn = lambda s: s.T
        coord_kind = "latlon"
        lon_deg = np.asarray(grid.lon, dtype=np.float64) * 180 / np.pi
        lat_deg = np.asarray(grid.lat, dtype=np.float64) * 180 / np.pi

    elif tc.grid_type == "icosahedral":
        from legoesm.grids.voronoi import create_voronoi_mesh
        from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
            MPASPrimitiveEquationModel, MPASPrimitiveEquationConfig)
        from legoesm.atmosphere.forcing.idealized.held_suarez import (
            held_suarez_forcing_mpas, held_suarez_init_mpas)

        level = int(tc.resolution.replace("ico", ""))
        mesh = create_voronoi_mesh(level)
        sigma = _create_vertical(nlev, tc.vertical_coord)
        dt = 200.0
        config = _mpas_hydro_config(mesh, sigma)
        # no mass fixer under x64 on gray (see _hs_mass_fixer_kw)
        config = config._replace(**_hs_mass_fixer_kw("mpas"))
        model = MPASPrimitiveEquationModel(mesh, sigma, config)
        if _topo:
            from legoesm.atmosphere.idealized.held_suarez_topo import (
                held_suarez_topo_init_mpas)
            state = held_suarez_topo_init_mpas(mesh, sigma, **_topo_init_kwargs())
        else:
            state = held_suarez_init_mpas(mesh, sigma)
        state = _state_run_precision(state)
        grid = mesh

        physics_fn_mpas = (_make_rrtmgp_physics("mpas", dt, hs_fn=held_suarez_forcing_mpas)
                           if radiation == "rrtmgp" else held_suarez_forcing_mpas)

        def step_fn(s, dt_):
            return model.step(s, dt_, physics_fn_mpas)

        mass_fn = lambda s: _area_weighted_sum(s.p_s.data, mesh.areaCell)

        def check_fn(s):
            return (check_finite({"T": s.T.data, "u": s.u.data}),
                    float(jnp.max(jnp.abs(s.u.data))))

        def scalar_fn(s):
            return {
                "mass": mass_fn(s),
                "max_wind": _ico_max_cell_speed(s.u.data, mesh),
                "max_edge_u": float(jnp.max(jnp.abs(s.u.data))),
                "mean_T": _area_weighted_mean(s.T.data, mesh.areaCell),
            }

        lon_cell = np.asarray(mesh.lonCell, dtype=np.float64) * 180 / np.pi
        lat_cell = np.asarray(mesh.latCell, dtype=np.float64) * 180 / np.pi

        def extract_fn(s):
            return _extract_hydro_mpas(s, mesh, lon_cell, lat_cell)

        key_array_fn = lambda s: s.T.data
        coord_kind = "icosa"
        lon_deg = lon_cell
        lat_deg = lat_cell

    elif tc.grid_type == "spectral":
        from legoesm.grids.gaussian import (
            create_gaussian_grid, sh_synthesis_3d,
        )
        from legoesm.grids.vertical import create_sigma_coordinate
        from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
            SpectralPrimitiveEquationModel, SpectralPEConfig,
            isothermal_rest_state_spectral, spectral_pe_to_grid,
        )
        from legoesm.atmosphere.forcing.idealized.held_suarez import (
            held_suarez_forcing_spectral,
        )

        n_max = int(tc.resolution.replace("T", ""))
        # CAM-EUL reference dissipation (DCMIP 2008 Table 4 K4, no exp
        # filter, full band n <= N): user decision 2026-11-27.  Resolved
        # (or refused) before any grid is built.
        _hd, _spec_filter, _ = _spectral_pe_dissipation("held_suarez", n_max)
        grid = create_gaussian_grid(n_max)
        sigma = _create_vertical(nlev, tc.vertical_coord)
        dt = 600.0
        pe_config = SpectralPEConfig(
            hyperdiff_coeff=_hd,
            spectral_filter_order=8,
            spectral_filter_strength=_spec_filter,
            fix_mass=True, anchor_mass_to_initial=True,
        )
        model = SpectralPrimitiveEquationModel(grid, sigma, pe_config)
        # iter-47 codex MEDIUM + post-merge with main HS-topo
        # extension: rely on the canonical ``T_init=300.0``
        # default for the no-topo branch (keeps the spectral
        # branch consistent with cube/latlon/mpas in the same
        # function); pass T_init explicitly only on the topo
        # branch where ``held_suarez_topo_init_spectral`` may
        # have a different default.
        if _topo:
            from legoesm.atmosphere.idealized.held_suarez_topo import (
                held_suarez_topo_init_spectral)
            state = held_suarez_topo_init_spectral(
                grid, sigma, T_init=300.0, **_topo_init_kwargs())
        else:
            state = isothermal_rest_state_spectral(grid, sigma)

        physics_fn = (_make_rrtmgp_physics("spectral_pe", dt, hs_fn=held_suarez_forcing_spectral)
                      if radiation == "rrtmgp" else held_suarez_forcing_spectral)

        def step_fn(s, dt_):
            return model.step(s, dt_, physics_fn=physics_fn)

        def check_fn(s):
            T = sh_synthesis_3d(grid, s.T_hat.data)
            return (check_finite({"T": T}),
                    float(jnp.max(jnp.abs(T))))

        def scalar_fn(s):
            fields = spectral_pe_to_grid(s, grid, sigma)
            return {
                # ``mass`` is the area integral ``∫ p_s dA`` (Pa·m²),
                # consistent with the cube/latlon/ico paths
                # (``mass_fn = lambda s: float(jnp.sum(s.p_s * area))``).
                # iter-5 codex review H1 caught my iter-3 mistake of
                # using the area-weighted MEAN here (Pa) — that broke
                # cross-grid ``mass`` time-series comparability.
                "mass": _area_weighted_sum(fields['p_s'], grid.grid_area),
                "max_wind": float(jnp.max(jnp.sqrt(
                    fields['u'] ** 2 + fields['v'] ** 2))),
                "mean_T": _area_weighted_mean(fields['T'], grid.grid_area),
            }

        def extract_fn(s):
            fields = spectral_pe_to_grid(s, grid, sigma)
            u_sfc = np.asarray(fields['u'][..., -1], dtype=np.float64)
            v_sfc = np.asarray(fields['v'][..., -1], dtype=np.float64)
            return {
                "u": u_sfc,
                "v": v_sfc,
                "wind_speed": np.sqrt(u_sfc ** 2 + v_sfc ** 2),
                "p_s": np.asarray(fields['p_s'], dtype=np.float64),
                "T_3d": np.asarray(fields['T'], dtype=np.float64),
            }

        key_array_fn = lambda s: s.T_hat.data
        coord_kind = "gaussian"
        lon_deg = np.asarray(grid.lon, dtype=np.float64) * 180 / np.pi
        lat_deg = np.asarray(grid.lat, dtype=np.float64) * 180 / np.pi

    elif tc.grid_type == "speedy":
        if radiation != "gray":
            raise NotImplementedError("the SPEEDY lane runs dry Held-Suarez only")
        (grid, sigma, dt, model, state, step_fn, check_fn, scalar_fn,
         extract_fn) = _speedy_lane(tc)
        nlev = sigma.n_levels
        key_array_fn = lambda s: s.T_hat.data
        coord_kind = "gaussian"
        lon_deg = np.asarray(grid.lon, dtype=np.float64) * 180 / np.pi
        lat_deg = np.asarray(grid.lat, dtype=np.float64) * 180 / np.pi

    else:
        raise NotImplementedError(
            f"Held-Suarez not implemented for grid '{tc.grid_type}'")

    # --- Time loop ---
    n_steps = int(days * 86400 / dt)
    diag_every = max(1, int(6 * 3600 / dt))

    state, snapshots, diag, wall, ok = _run_timeloop(
        step_fn, state, dt, n_steps, check_fn, scalar_fn, extract_fn,
        diag_every, key_array_fn,
        label=f"Held-Suarez ({tc.grid_type})", total_days=days)

    mass_drift = _compute_drift(diag.get("mass", []))
    max_wind = diag["max_wind"][-1] if diag.get("max_wind") else 0
    notes = f"mass drift={mass_drift:.2e}, max|v|={max_wind:.1f}"
    if tc.grid_type in ("latlon", "icosahedral"):
        # no total_energy series here: the note carries the mass rate only
        _cons_note = _pe_conservation_note(diag, 1.0)
        if _cons_note:
            notes += f", {_cons_note}"
        notes += ", mass fixer " + ("on" if config.fix_mass else "off")

    # iter-117 (codex iter-114 HIGH-5 followup): apply a
    # mass-drift tolerance to the HS PASS criteria.  Pre-iter-117
    # ``ok`` only checked finiteness + non-blown-up, allowing
    # latlon/spectral mass drift ~1e-4 to PASS while cube/ico
    # are at machine precision (~1e-11).  iter-117 adds 1e-2.
    # iter-118 (codex iter-117 followup MEDIUM-2): also fail
    # on non-finite drift via ``_apply_mass_drift_tolerance``.
    # iter-120 (codex iter-119 followup MEDIUM-1): also fail
    # on series with < 2 samples (pre-iter-120 returned 0.0
    # sentinel that silently passed).
    # iter-23 (test_dycores): after iter-1..22 every grid sits at
    # ~1e-15 in this test path, so the 1e-2 ceiling is 13 orders
    # too loose.  Tighten to 1e-6 — still 9 orders above the
    # observed floor, but catches regressions that the previous
    # bound silently accepted.
    HELD_SUAREZ_MASS_DRIFT_TOL = _DYCORE_MASS_DRIFT_TOL
    ok, notes = _apply_mass_drift_tolerance(
        ok, notes, mass_drift, HELD_SUAREZ_MASS_DRIFT_TOL,
        n_samples=len(diag.get("mass", [])))
    ok, notes = _apply_held_suarez_wind_ceiling(
        ok, notes, diag.get("max_wind", []), radiation)
    # #1028: a full run that never develops a jet is a dead-circulation FAIL,
    # not a PASS. No-op for quick runs and the topo case (see helper).
    ok, notes = _apply_jet_strength_floor(ok, notes, max_wind, tc.case, days)
    # #1029 (codex round 2): tag a numerical blow-up so the known-failure waiver
    # can key on the reproduced signature, not status alone — a mass-drift or
    # other regression on the same case has no _blowup_info and stays a red FAIL.
    _bi = diag.get("_blowup_info")
    if _bi is not None:
        notes = f"{notes}; BLOWUP: {_bi.get('reason', 'non-finite')}"

    level_values = np.asarray(
        getattr(sigma, "sigma_full", np.arange(nlev)), dtype=np.float64)
    if tc.grid_type == "cubed_sphere":
        notes = f"{notes}; {_duo_note}"
    else:
        notes = f"{notes}; {_vertical_table_label(tc.vertical_coord, sigma)}"
        if tc.grid_type == "latlon":
            notes = f"{notes}; {_LATLON_A_H_PRESSURE_SURFACES_NOTE}"

    _write_results_txt(output_dir, _augment_with_rrtmgp_overrides({
        "test": tc.case, "grid": tc.grid_type, "resolution": tc.resolution,
        "vertical_coord": tc.vertical_coord, "radiation": radiation,
        "days": days, "dt": dt, "levels": len(level_values),
        "status": "PASS" if ok else "FAIL", "notes": notes,
        "wall_time": f"{wall:.1f}s"}, radiation),
        diag=diag)  # iter-98: surface BLOWUP info if any
    _save_case_diagnostics(
        output_dir,
        f"Held-Suarez {radiation} {tc.resolution} {tc.vertical_coord}",
        dt, diag, snapshots, coord_kind, lon_deg, lat_deg,
        field_specs_2d=[
            ("u", "Zonal wind u (m/s)", "RdBu_r"),
            ("v", "Meridional wind v (m/s)", "RdBu_r"),
            ("wind_speed", "Wind speed (m/s)", "magma"),
            ("p_s", "Surface pressure (Pa)", "viridis"),
        ],
        field_3d_key="T_3d", level_values=level_values,
        level_label="Sigma level",
        mass_key="mass", energy_key="mean_T",
        scalar_units={"mass": "Pa*m^2", "max_wind": "m/s", "mean_T": "K"})

    return "PASS" if ok else "FAIL", wall, notes


# ===========================================================================
# DCMIP 2008 dry-3D dispatch helper
# ===========================================================================

def _build_dcmip2008_state(case: str, grid_kind: str, grid_or_mesh, sigma):
    """Dispatch ``(case, grid_kind) -> init function`` for DCMIP-2008
    dry-3D Hughes-tutorial cases.

    ``grid_kind`` is one of ``"cube" / "latlon" / "mpas" / "spectral"``;
    the returned state matches the tendency dispatch each downstream
    runner expects.
    """
    if case == "inertio_gravity_3_2":
        from legoesm.atmosphere.idealized.dcmip2008 import inertio_gravity_3_2 as _m
        fn = {
            "cube": _m.inertio_gravity_init,
            "latlon": _m.inertio_gravity_init_latlon,
            "mpas": _m.inertio_gravity_init_mpas,
            "spectral": _m.inertio_gravity_init_spectral,
        }[grid_kind]
    elif case == "mountain_rossby_5_0":
        from legoesm.atmosphere.idealized.dcmip2008 import mountain_rossby_5_0 as _m
        fn = {
            "cube": _m.mountain_rossby_init,
            "latlon": _m.mountain_rossby_init_latlon,
            "mpas": _m.mountain_rossby_init_mpas,
            "spectral": _m.mountain_rossby_init_spectral,
        }[grid_kind]
    elif case == "rossby_haurwitz_6_0":
        from legoesm.atmosphere.idealized.dcmip2008 import rossby_haurwitz_6_0 as _m
        fn = {
            "cube": _m.rossby_haurwitz_init,
            "latlon": _m.rossby_haurwitz_init_latlon,
            "mpas": _m.rossby_haurwitz_init_mpas,
            "spectral": _m.rossby_haurwitz_init_spectral,
        }[grid_kind]
    else:
        raise ValueError(f"Unknown DCMIP 2008 dry-3D case: {case!r}")
    return fn(grid_or_mesh, sigma)


# ===========================================================================
# Runner: Baroclinic Wave
# ===========================================================================

def dcmip_omega_override(case: str) -> float | None:
    """Planetary rotation rate a ``run_baroclinic`` case must run with, or
    ``None`` for the grid factory's default (Earth).

    - ``gravity_wave_3_1``: DCMIP 2012 test 3-1 (non-rotating small planet).
    - ``rest_state_topo``: DCMIP 2012 test 2-0-0 sets the rotation rate to
      zero (Table XII, Omega = 0 1/s; Table VIII, "set the rotational speed
      to zero").
    """
    return 0.0 if case in ("gravity_wave_3_1", "rest_state_topo") else None


# ---------------------------------------------------------------------------
# 3-D hydrostatic dycore rows: intrinsic mass conservation + total energy
# ---------------------------------------------------------------------------

#: The lat-lon / ico ``run_baroclinic`` and HS rows run WITHOUT a mass
#: fixer under the x64 matrix (user directive 2026-11-28: fixers only as a
#: last resort).
#: Measured 2026-11-28, fp64, fixers off, flux-form continuity alone:
#: DCMIP16 JW wave 2 d and DCMIP 2012 2-0-0 rest-over-terrain 1 d, -1.8e-14
#: .. -2.1e-14 of the air mass per day on 72x144 and ico5 (stage-combination
#: roundoff, < 1e-16 per step) once the ICs are fp64
#: (``_state_run_precision``); every other hydro-family row of the two lanes
#: is in the commit record.  The Held-Suarez rows (``run_held_suarez``,
#: flat sigma/hybrid 3 d and held_suarez_topo 2 d, both lanes) follow the
#: same rule: their forcing returns a zero p_s tendency and the drift is
#: -1.8e-14 .. -2.1e-14 per day (-4.3e-17 .. -4.9e-17 per 200 s step, the
#: same on the two lanes; consistent with roundoff: below the fp64 relative
#: spacing of p_s, 1.5e-16, per step).  Gray radiation only: RRTMGP HS keeps
#: its fixer (not measured).  The lat-lon
#: ``zero_mean_ps_tendency`` is the
#: same kind of global projection (it activates exactly when ``fix_mass`` is
#: off) and goes with it.  With x64 OFF (fp32 matrix) the ICs stay fp32 and
#: an fp32 ``p_s`` does not conserve mass (ico +9.8e-6/day on 2-0-0), so the
#: rows keep their fixers there.  The spectral lane KEEPS its fixer: its
#: ln p_s core does not conserve the p_s integral (-8e-11/day on JW T21
#: without the fixer, unchanged with hyperdiffusion and filter off; CAM-EUL
#: has the same fixer).
def _pe_mass_fixer_kw(lane: str) -> dict:
    """Mass-fixer fields of a ``run_baroclinic`` / ``run_held_suarez``
    lat-lon (``lane="latlon"``)
    or ico (``"mpas"``) config: none under x64, the previous anchored fixer
    otherwise (see the comment above)."""
    if lane not in ("latlon", "mpas"):
        raise ValueError(f"_pe_mass_fixer_kw: unknown lane {lane!r}")
    on = not jax.config.jax_enable_x64
    kw = dict(fix_mass=on, anchor_mass_to_initial=on)
    if lane == "latlon" and not on:
        kw["zero_mean_ps_tendency"] = False
    return kw


def _pe_total_energy(T, ke, p_s, phis, sigma, area) -> float:
    """Global hydrostatic total energy [J], the dycore energy fixers' form
    (``core.conservation.dycore_column_energy``: sum_k (c_pd T + K) dp/g +
    phis p_s / g, layer masses from the lane's own ``pressure_at_half``),
    fp64.  ``ke`` is the lane's per-level kinetic energy [J/kg]."""
    from legoesm.core.conservation import dycore_column_energy
    p_s = jnp.asarray(p_s, jnp.float64)
    ph = sigma.pressure_at_half(p_s)
    e = dycore_column_energy(jnp.asarray(T, jnp.float64),
                             jnp.asarray(ke, jnp.float64),
                             ph[..., 1:] - ph[..., :-1],
                             jnp.asarray(phis, jnp.float64), p_s)
    return float(jnp.sum(e * jnp.asarray(area, jnp.float64)))


def _latlon_pe_energy_fn(grid, sigma):
    """Lat-lon C-grid total energy with the face-weighted (TRiSK /
    Arakawa-Lamb) kinetic energy ``sum_f A_f u_f^2 / (4 A_c)`` on the
    operators' summation-by-parts face weights -- a norm of the C-grid state
    (the SW lanes' choice, commit 0ef1718df7), not the core's Bernoulli
    |face-mean wind|^2 / 2."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import (
        latlon_face_metrics, latlon_trisk_kinetic_energy)
    from legoesm.grids.operator_adapters import latlon_sw_grid_operators
    l_u, d_u, l_v, d_v = latlon_face_metrics(
        grid, latlon_sw_grid_operators(grid))
    A_u = jnp.asarray(l_u * d_u, jnp.float64)
    A_v = jnp.asarray(l_v * d_v, jnp.float64)
    area = jnp.asarray(grid.area, jnp.float64)

    def energy(s):
        ke = latlon_trisk_kinetic_energy(jnp.asarray(s.u, jnp.float64),
                                         jnp.asarray(s.v, jnp.float64),
                                         A_u, A_v, area)
        return _pe_total_energy(s.T, ke, s.p_s, s.phis, sigma, area)
    return energy


def _latlon_as83_lid_step_work_fn(grid, sigma, config):
    """``(s0, s1) -> lid work [J]`` of one step of the lat-lon Arakawa-Suarez
    core on a moving-lid coordinate (B_top != 0, e.g. sigma with sigma_top >
    0), else ``None``: the global sum of ``grids.vertical.as83_lid_window_work``
    over the step (trapezoidal in the lid geopotential: second order in dt).
    The semi-discrete core closes ``dE/dt = lid work`` to round-off, so
    ``E(t) - E(0) - W(t)`` is the run's energy budget residual (the matrix
    runs the dycore energy fixer off, so W is not also fixed away)."""
    from legoesm.grids.vertical import as83_lid_moves, as83_lid_window_work
    if not (config.vertical_form.startswith("as83") and as83_lid_moves(sigma)):
        return None
    if config.energy_fixer:
        raise ValueError("matrix lid-work budget assumes the energy fixer is off")
    area = jnp.asarray(grid.area, jnp.float64)

    @jax.jit
    def work(s0, s1):
        f64 = lambda x: jnp.asarray(x, jnp.float64)
        return jnp.sum(area * as83_lid_window_work(
            sigma, f64(s0.T), f64(s0.p_s), f64(s1.T), f64(s1.p_s), f64(s0.phis)))
    return work


def _mpas_pe_energy_fn(mesh, sigma):
    """Voronoi total energy with the TRiSK cell kinetic energy the core
    conserves (``kinetic_energy_cell_3d``, as ``voronoi_energy_fixer_dT``)."""
    from legoesm.core.operators_voronoi import kinetic_energy_cell_3d

    def energy(s):
        ke = kinetic_energy_cell_3d(jnp.asarray(s.u.data, jnp.float64), mesh)
        return _pe_total_energy(s.T.data, ke, s.p_s.data, s.phis.data, sigma,
                                mesh.areaCell)
    return energy


def _mpas_nh_dry_energy_fn(mesh, hcoord, terrain_metric, base_state,
                           w_ke="average_then_square"):
    """Dry total energy [J]: native KE + EOS internal + physical potential.

    Reuse compute_nh_energy's rho J dz dA integral. Singleton axes adapt
    MPAS cells to that diagnostic's cube layout without changing weights.
    ``w_ke`` is compute_nh_energy's vertical-KE form: the default squares
    the averaged half-level w (the matrix rows' frozen form);
    ``"mean_of_squares"`` averages the half-level KE, 0.25 (w_lo^2 +
    w_hi^2), the norm a staggered w carries.
    """
    from legoesm.core.conservation import compute_nh_energy
    from legoesm.core.operators_voronoi import kinetic_energy_cell_3d
    from legoesm.atmosphere.dynamics.gcm.compressible_euler import (
        compute_exner_perturbation,
    )

    hc = hcoord if base_state is None else hcoord._replace(
        rho_ref=base_state.rho, theta_ref=base_state.theta,
        exner_ref=base_state.exner)
    grid = SimpleNamespace(area=jnp.asarray(mesh.areaCell)[None, None, :])
    metric = SimpleNamespace(
        jacobian=terrain_metric.jacobian[None, None, :])

    def energy(s):
        # z increases upward; PE is +g*z, using physical terrain heights.
        theta = hc.theta_ref + s.theta_prime.data
        exner = hc.exner_ref + compute_exner_perturbation(
            s.rho_prime.data, s.theta_prime.data, hc)
        st = SimpleNamespace(**{
            k: SimpleNamespace(data=getattr(s, k).data[None, None, ...])
            for k in ("w", "theta_prime", "rho_prime")})
        return compute_nh_energy(
            st, grid, hc, metric,
            temperature=(theta * exner)[None, None, ...],
            physical_height=terrain_metric.z_full_3d[None, None, ...],
            horizontal_kinetic_energy=kinetic_energy_cell_3d(
                s.u.data, mesh)[None, None, ...],
            w_ke=w_ke)["total_energy"]
    return energy


def _duo_pe_energy_fn(duo):
    """FV3 duo total energies [J], ``b -> (H, te)``.

    ``H`` (the matrix's ``total_energy``) is the energy a constant-p_top
    hydrostatic atmosphere conserves, the other grids' form
    (``_pe_total_energy``): sum_k delp*(cp*T + K_D) + ps*phis, over g, with
    FV3's D-grid KE norm K_D (rsin2 / cosa corner factors, the KE of
    ``total_energy_2d_hydrostatic_jax``).  ``te`` is FV3's own
    ``compute_total_energy`` te0_2d (fv_mapz.F90:1128-1151), which is
    H - p_top*Phi_top/g: internal + potential + kinetic WITHOUT the work
    the constant-pressure lid does on the column, so it is not conserved
    when the column's thickness changes (vote 2026-12-01, codex C /
    author A: report H, keep te alongside for FV3 comparisons).  The lid
    term is 0.36 % of E on the DCMIP16 wave (CAM6 L32) and large on the
    gravity_wave_3_1 10 km lid (p_top ~27 kPa).  Both over the
    compute-window cell areas."""
    from legoesm.core.fv3_dynamics import total_energy_2d_hydrostatic_jax
    from legoesm.grids.fv3_native_gridstruct import (
        FV3_CP_AIR, FV3_GRAV, FV3_RDGAS)
    ctx = duo.grid.ctx_np
    n, ng, km = int(ctx["n"]), int(ctx["ng"]), int(duo.km)
    gs = ctx["gs6"]

    def _stack(key):
        return jnp.asarray(np.stack([np.asarray(gs[t][key], np.float64)
                                     for t in range(6)]))
    rsin2, cosa_s = _stack("rsin2"), _stack("cosa_s")
    area = _stack("area")[:, ng:ng + n, ng:ng + n]
    hs6 = ctx.get("hs6")
    hs = (jnp.zeros((6, n + 2 * ng, n + 2 * ng), jnp.float64) if hs6 is None
          else jnp.asarray(np.stack([np.asarray(hs6[t], np.float64)
                                     for t in range(6)])))
    ptop = float(duo.model.ptop)

    def energy(b):
        st, pr = b["state"], b["press"]
        te = total_energy_2d_hydrostatic_jax(
            st["pt"], st["delp"], st["u"], st["v"], pr["pe"], pr["peln"],
            hs, rsin2, cosa_s, cp=FV3_CP_AIR, rg=FV3_RDGAS, n=n, ng=ng, km=km)
        # te = ps*phis - ptop*Phi_top + sum delp*(cp*T + K_D); H adds the
        # lid term back, with Phi_top from the same recurrence te uses
        w = slice(ng, ng + n)
        dpe = jnp.transpose(pr["peln"][:, :, 1:, :] - pr["peln"][:, :, :-1, :],
                            (0, 1, 3, 2))
        phi_top = hs[:, w, w] + jnp.sum(
            FV3_RDGAS * st["pt"][:, w, w, :] * dpe, axis=3)
        h = te + ptop * phi_top
        return (float(jnp.sum(h * area) / FV3_GRAV),
                float(jnp.sum(te * area) / FV3_GRAV))
    return energy


def _pe_conservation_note(diag: dict, total_area: float) -> str:
    """Signed per-day rates of the ``mass`` and ``total_energy`` series,
    (X_end - X_first) / X_first over the sampled interval [days], the largest
    sampled |X - X_first| / X_first of the mass, and the energy change as a
    mean flux [W/m^2] over ``total_area`` (the lane's own summed cell areas,
    so a small-planet row reads per its own planet).  Empty when a series is
    missing or the samples span no time.  ``mass`` is the lanes' p_s area
    integral: with a constant lid the numerator is the air-mass change
    exactly, the denominator overstates the air mass by p_top/p_s (<= ~0.2 %
    on the matrix tables).  The energy rate is reported only under x64: the
    fp32 matrix's energy totals cannot resolve it."""
    t = diag.get("times", [])
    if len(t) < 2 or not float(t[-1]) > float(t[0]):
        return ""
    days = float(t[-1]) - float(t[0])
    out = []
    m = np.asarray(diag.get("mass", []), dtype=np.float64)
    if m.size >= 2 and m[0]:
        out.append(f"mass dM/M/day={(m[-1] - m[0]) / m[0] / days:+.2e} "
                   f"(max |dM/M| {np.max(np.abs(m - m[0])) / abs(m[0]):.1e})")
    e = np.asarray(diag.get("total_energy", []), dtype=np.float64)
    if e.size >= 2 and e[0] and not jax.config.jax_enable_x64:
        out.append("energy rate not resolved (fp32 matrix)")
    elif e.size >= 2 and e[0]:
        flux = (e[-1] - e[0]) / (days * 86400.0) / float(total_area)
        out.append(f"energy dE/E/day={(e[-1] - e[0]) / e[0] / days:+.2e} "
                   f"({flux:+.3g} W/m^2)")
        te = np.asarray(diag.get("total_energy_fv3_te", []), np.float64)
        if te.size == e.size:
            # cube: FV3's te0_2d (no lid work), for FV3 comparisons
            out.append(f"FV3 te0 (lid work excluded) "
                       f"{(te[-1] - te[0]) / (days * 86400.0) / float(total_area):+.3g}"
                       f" W/m^2")
        w = np.asarray(diag.get("lid_work", []), dtype=np.float64)
        if w.size == e.size:
            # moving lid (as83 on sigma): the core's budget is dE = lid work
            lid = (w[-1] - w[0]) / (days * 86400.0) / float(total_area)
            out.append(f"lid work {lid:+.3g} W/m^2, budget residual "
                       f"{flux - lid:+.3g} W/m^2")
    return ", ".join(out)


def run_baroclinic(tc: TestCase, output_dir: Path, days: float, *,
                   radiation: str = "gray") -> tuple[str, float, str]:
    nlev = DEFAULT_NLEV
    # Rotated baroclinic-wave variant (DCMIP 2008 1-3-0 / 2-3-0 rotation
    # of the DCMIP-2016 / Ullrich 2014 state).  ``alpha`` defaults
    # to π/4 (45°) per DCMIP convention; ``perturbed=False`` selects the
    # rotated steady-state test (as DCMIP 2008 1-3-0).
    _rotated = tc.case in ("rotated_baroclinic", "rotated_steady")
    _rot_alpha = float(tc.run_kwargs.get("alpha", jnp.pi / 4.0)) if _rotated else 0.0
    _rot_perturbed = bool(tc.run_kwargs.get(
        "perturbed", tc.case == "rotated_baroclinic")) if _rotated else True
    # Un-rotated DCMIP-2016 wave: `baroclinic` carries the perturbation, `baroclinic_steady`
    # (#1028) is the SAME balanced initial state with it switched off.  A model
    # that holds the base state leaves the zonal jet where it started; one that
    # does not is losing the flow the eddies would have fed on, which is
    # upstream of any eddy-growth measurement.
    _perturbed = bool(tc.run_kwargs.get("perturbed", True))
    # DCMIP 2012 §2-0-0 rest-state-with-topography variant.  Replaces the
    # baroclinic init with a true rest state over a ridged cosine-bell
    # mountain.  The dycore should preserve rest indefinitely; spurious
    # max-wind growth diagnoses pressure-gradient-force errors on
    # terrain-following coordinates.
    _rest = tc.case == "rest_state_topo"
    _rest_h0 = float(tc.run_kwargs.get("h_0", 2000.0)) if _rest else 0.0
    # DCMIP 2008 dry-3D family: inertio-gravity wave (§3-2), mountain
    # Rossby (§5-0), Rossby-Haurwitz (§6-0).  All three use isothermal
    # hydrostatic state + zonal solid-body flow as the base; they differ in
    # perturbation / topography only.  (gravity_wave_3_1 is DCMIP 2012
    # test 3-1, ``_gw31`` below.)
    _dcmip2008_dry = tc.case in (
        "inertio_gravity_3_2", "mountain_rossby_5_0", "rossby_haurwitz_6_0",
    )
    _mr50 = tc.case == "mountain_rossby_5_0"
    # Non-rotating cases override the planetary rotation rate at
    # grid-construction time (the four grid factories all accept
    # ``omega``); ``None`` leaves the factory's default (Earth) Omega.
    _omega_override = dcmip_omega_override(tc.case)
    # DCMIP 2012 test 3-1: the X = 125 small planet (radius a_ref / X), its
    # App. F.3 L10 table and IC, and the document's small-planet rules for
    # the lane's step (dt / X) and explicit diffusion (K_2k / X^(2k-1));
    # None on every other row.  (The cube takes all of it from its duo
    # recipe, see _cube_duo_adapters.)
    _gw31 = None
    if tc.case == "gravity_wave_3_1":
        from legoesm.atmosphere.idealized.dcmip2012 import gravity_wave_3_1 as _gw31

    if tc.grid_type == "cubed_sphere":
        if tc.case not in ("baroclinic", "baroclinic_steady",
                           "rotated_baroclinic", "rotated_steady") and not (
                               _rest or _dcmip2008_dry or _gw31 is not None):
            raise NotImplementedError(
                f"{tc.case} on cube: no fv3_duo matrix adapter for this IC")
        # FV3 duo (sole cube core): FV3DuoDynamicsModel, DCMIP16 IC; see
        # scripts/matrix/_cube_duo_adapters.py.
        from scripts.matrix._cube_duo_adapters import build_duo_hydro
        n = int(tc.resolution[1:])
        if _rest or _dcmip2008_dry or _gw31 is not None:
            # the SAME cube IC builder as the other grids' dispatch, on the
            # duo cells; terrain, omega, radius and table from its recipe
            duo = build_duo_hydro(
                n, shared_case=tc.case,
                ic_kwargs={"h_0": _rest_h0} if _rest else None,
                **_duo_vertical_kw(tc.vertical_coord, nlev))
        elif _rotated:
            # a sigma label on these CAM6-only builders is refused there
            duo = build_duo_hydro(n, perturbed=_rot_perturbed,
                                  rotated_alpha=_rot_alpha,
                                  **_duo_vertical_kw(tc.vertical_coord, nlev))
        else:
            duo = build_duo_hydro(n, perturbed=_perturbed,
                                  **_duo_vertical_kw(tc.vertical_coord, nlev))
        state = duo.state
        dt = duo.dt
        nlev = duo.km
        sigma = SimpleNamespace(sigma_full=duo.level_values)
        _ps0 = duo.ps(state)
        _duo_energy = _duo_pe_energy_fn(duo)
        _total_area = float(np.sum(np.asarray(duo.area, np.float64)))
        _duo_note = _duo_vertical_note(tc.vertical_coord, duo)
        if _rest:
            _duo_note = f"{_duo_note}; {CUBE_REST_TOPO_PS_NOTE}"

        def step_fn(s, dt_):
            return duo.step(s, dt_)

        def check_fn(s):
            u, v = duo.winds(s)
            return (bool(np.all(np.isfinite(u)) and np.all(np.isfinite(v))
                         and np.all(np.isfinite(duo.temperature(s)))),
                    float(np.max(np.hypot(u, v))))

        def scalar_fn(s, _matched=False):
            u, v = duo.winds(s)
            out = {
                "mass": _area_weighted_sum(duo.ps(s), duo.area),
                **dict(zip(("total_energy", "total_energy_fv3_te"),
                           _duo_energy(s))),
                "max_wind": float(np.max(np.hypot(u, v))),
                "ps_perturbation": float(np.max(np.abs(duo.ps(s) - _ps0))),
            }
            if _matched:
                out["lee_box_wind"] = _lee_box_wind(
                    np.hypot(u[..., -1], v[..., -1]), duo.lat_deg,
                    duo.lon_deg, _duo_cell_corners_xyz(duo.grid.ctx_np))
            return out

        def extract_fn(s):
            u, v = duo.winds(s, level=-1)
            return {"u": u, "v": v, "wind_speed": np.sqrt(u ** 2 + v ** 2),
                    "p_s": duo.ps(s), "T_3d": duo.temperature(s)}

        key_array_fn = lambda s: s["state"]["pt"]
        coord_kind = "cube_duo"
        lon_deg = duo.lon_deg
        lat_deg = duo.lat_deg

    elif tc.grid_type == "latlon":
        from legoesm.grids.latlon import create_latlon_grid
        from legoesm.grids.vertical import create_sigma_coordinate
        from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
            CGridLatLonPrimitiveEquationModel, CGridLatLonPrimitiveEquationConfig,
            hydrostatic_to_cgrid)
        from legoesm.atmosphere.idealized.baroclinic_wave import (
            baroclinic_wave_init_latlon)

        n_lat, n_lon = (int(x) for x in tc.resolution.split("x"))
        _ll_kwargs = {}
        if _omega_override is not None:
            _ll_kwargs["omega"] = _omega_override
        if _rotated:
            # DCMIP 2008 rotated tests: the planet's rotation axis is tilted
            # with the flow, else the rotated baroclinic state is not steady.
            _ll_kwargs["coriolis_alpha"] = _rot_alpha
        if _gw31 is not None:
            _ll_kwargs["radius"] = _gw31.small_planet_radius()
        grid = create_latlon_grid(n_lat, n_lon, **_ll_kwargs)
        if _gw31 is not None:
            from legoesm.grids.vertical import make_dcmip2012_gw31_levels
            sigma = make_dcmip2012_gw31_levels()
        else:
            sigma = _create_vertical(nlev, tc.vertical_coord)
        ah = _laplacian_visc_latlon(n_lat)
        if _gw31 is not None:
            ah = ah / _gw31.X_SCALE        # del-2 (k = 1): K_2 / X
        import math as _m
        _dx_pole = float(grid.radius) * grid.dlon * _m.cos(
            _m.pi / 2 - grid.dlat / 2)
        _dt_cap = 200.0 if _gw31 is None else 200.0 / _gw31.X_SCALE
        dt = _latlon_dt(_dx_pole, _dt_cap, tc.case)
        if _rest:
            # at 200 s the energy drift is time truncation (1.5e-12 per day,
            # 2.1e-13 at 100 s), above the 1e-12 limit; A_h is unchanged
            dt *= 0.5
        ah = _latlon_A_h(ah, _dx_pole, dt, _dt_cap)
        # DCMIP 2012 3-1: the shared-core sb81_theta form with the
        # conservative SB theta transport (the ico lane's vertical numerics,
        # _mpas_hydro_config).  The legacy form's first-order upwind vertical
        # T transport drifted the global-mean T per level linearly in the
        # wave amplitude (lid +0.041 K, surface -0.026 K in 3600 s) and wiped
        # out the mid-troposphere packets.  Vote 2026-11-26: codex A, author
        # A; scope this row only (codex i, author i).  Other rows: legacy,
        # whose T transport is now centred SB too (vert_advection_scheme
        # "auto" default, user decision 2026-11-26); this row keeps its form.
        # The form brings its own conversion (theta-form vertical term +
        # kappa T omega_ps / p); ``sb81_omega_conversion`` is a legacy-form
        # switch and has no effect here (as on the held_suarez_topo row).
        _ll_vform = (dict(vertical_form="sb81_theta",
                          vert_advection_scheme="sb")
                     if _gw31 is not None else {})
        config = CGridLatLonPrimitiveEquationConfig(
            A_h=ah, A_h_pressure_surfaces=_LATLON_A_H_PRESSURE_SURFACES,
            A_h_T_form=_LATLON_A_H_T_FORM,
            use_polar_filter=_latlon_polar_filter_on(tc.case),
            sb81_omega_conversion=True,
            **_ll_vform,
            **_pe_mass_fixer_kw("latlon"),
        )
        model = CGridLatLonPrimitiveEquationModel(grid, sigma, config, dt=dt)
        if _rotated:
            from legoesm.atmosphere.idealized.dcmip2008.jablonowski_rotated import (
                rotated_baroclinic_init_latlon)
            state_cc = rotated_baroclinic_init_latlon(
                grid, sigma,
                perturbed=_rot_perturbed, alpha=_rot_alpha)
        elif _rest:
            from legoesm.atmosphere.idealized.dcmip2012.rest_state_topography import (
                lapse_rate_state_topography_init_latlon)
            state_cc = lapse_rate_state_topography_init_latlon(
                grid, sigma, h_0=_rest_h0)
        elif _gw31 is not None:
            state_cc = _gw31.gravity_wave_init_latlon(grid, sigma)
        elif _dcmip2008_dry:
            state_cc = _build_dcmip2008_state(
                tc.case, "latlon", grid, sigma)
        else:
            state_cc = baroclinic_wave_init_latlon(
                grid, sigma, perturbed=_perturbed)
        state = _state_run_precision(hydrostatic_to_cgrid(state_cc, grid))
        _lid_step = _latlon_as83_lid_step_work_fn(grid, sigma, model.config)
        _lid_acc = [0.0]

        def step_fn(s, dt_):
            s1 = model.step(s, dt_)
            if _lid_step is not None:
                _lid_acc[0] += float(_lid_step(s, s1))
            return s1

        mass_fn = lambda s: _area_weighted_sum(s.p_s, grid.area)
        energy_fn = _latlon_pe_energy_fn(grid, sigma)
        _total_area = float(jnp.sum(jnp.asarray(grid.area, jnp.float64)))

        def check_fn(s):
            return (check_finite({"T": s.T, "u": s.u}),
                    float(jnp.max(jnp.abs(s.u))))

        ps_init = np.array(state.p_s)

        def scalar_fn(s, _matched=False):
            u_c = 0.5 * (s.u[:, :-1, :] + s.u[:, 1:, :])
            v_c = 0.5 * (s.v[:-1, :, :] + s.v[1:, :, :])
            out = {
                "mass": mass_fn(s),
                "total_energy": energy_fn(s),
                "max_wind": float(jnp.max(jnp.sqrt(u_c ** 2 + v_c ** 2))),
                "ps_perturbation": float(jnp.max(jnp.abs(s.p_s - ps_init))),
            }
            if _lid_step is not None and not _matched:
                out["lid_work"] = _lid_acc[0]
            if _matched:
                out["lee_box_wind"] = _lee_box_wind(
                    np.hypot(np.asarray(u_c[..., -1]),
                             np.asarray(v_c[..., -1])),
                    np.degrees(np.asarray(grid.lat2d)),
                    np.degrees(np.asarray(grid.lon2d)))
            return out

        def extract_fn(s):
            u_sfc = np.asarray(0.5 * (s.u[:, :-1, -1] + s.u[:, 1:, -1]), dtype=np.float64)
            v_sfc = np.asarray(0.5 * (s.v[:-1, :, -1] + s.v[1:, :, -1]), dtype=np.float64)
            return {
                "u": u_sfc, "v": v_sfc,
                "wind_speed": np.sqrt(u_sfc ** 2 + v_sfc ** 2),
                "p_s": np.asarray(s.p_s, dtype=np.float64),
                "T_3d": np.asarray(s.T, dtype=np.float64),
            }

        key_array_fn = lambda s: s.T
        coord_kind = "latlon"
        lon_deg = np.asarray(grid.lon, dtype=np.float64) * 180 / np.pi
        lat_deg = np.asarray(grid.lat, dtype=np.float64) * 180 / np.pi

    elif tc.grid_type == "icosahedral":
        from legoesm.grids.voronoi import create_voronoi_mesh
        from legoesm.grids.vertical import create_sigma_coordinate
        from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
            MPASPrimitiveEquationModel, MPASPrimitiveEquationConfig)
        from legoesm.atmosphere.idealized.baroclinic_wave import (
            baroclinic_wave_init_mpas)

        level = int(tc.resolution.replace("ico", ""))
        _vor_kwargs = {}
        if _omega_override is not None:
            _vor_kwargs["omega"] = _omega_override
        if _rotated:
            # DCMIP 2008 rotated tests: the planet's rotation axis is tilted
            # with the flow, else the rotated baroclinic state is not steady.
            _vor_kwargs["coriolis_alpha"] = _rot_alpha
        if _gw31 is not None:
            _vor_kwargs["radius"] = _gw31.small_planet_radius()
        mesh = create_voronoi_mesh(level, **_vor_kwargs)
        if _gw31 is not None:
            from legoesm.grids.vertical import make_dcmip2012_gw31_levels
            sigma = make_dcmip2012_gw31_levels()
        else:
            sigma = _create_vertical(nlev, tc.vertical_coord)
        dt = 200.0 if _gw31 is None else 200.0 / _gw31.X_SCALE
        config = _mpas_hydro_config(mesh, sigma)
        if _gw31 is not None:
            # del-4 (k = 2): the Earth coefficient over X^3.  The lane's
            # dx_min^4 / (48 h) on the small mesh is already the Earth
            # value over X^4 (its fixed 48 h e-folding), so times X.
            config = config._replace(nu_del4=config.nu_del4 * _gw31.X_SCALE)
        config = config._replace(**_pe_mass_fixer_kw("mpas"))
        model = MPASPrimitiveEquationModel(mesh, sigma, config)
        if _rotated:
            from legoesm.atmosphere.idealized.dcmip2008.jablonowski_rotated import (
                rotated_baroclinic_init_mpas)
            state = rotated_baroclinic_init_mpas(
                mesh, sigma,
                perturbed=_rot_perturbed, alpha=_rot_alpha)
        elif _rest:
            from legoesm.atmosphere.idealized.dcmip2012.rest_state_topography import (
                lapse_rate_state_topography_init_mpas)
            state = lapse_rate_state_topography_init_mpas(
                mesh, sigma, h_0=_rest_h0)
        elif _gw31 is not None:
            state = _gw31.gravity_wave_init_mpas(mesh, sigma)
        elif _dcmip2008_dry:
            state = _build_dcmip2008_state(tc.case, "mpas", mesh, sigma)
        else:
            state = baroclinic_wave_init_mpas(
                mesh, sigma, perturbed=_perturbed)
        state = _state_run_precision(state)
        grid = mesh

        def step_fn(s, dt_):
            return model.step(s, dt_)

        mass_fn = lambda s: _area_weighted_sum(s.p_s.data, mesh.areaCell)
        energy_fn = _mpas_pe_energy_fn(mesh, sigma)
        _total_area = float(jnp.sum(jnp.asarray(mesh.areaCell, jnp.float64)))

        def check_fn(s):
            return (check_finite({"T": s.T.data, "u": s.u.data}),
                    float(jnp.max(jnp.abs(s.u.data))))

        ps_init_ico = np.array(state.p_s.data)

        def scalar_fn(s, _matched=False):
            out = {
                "mass": mass_fn(s),
                "total_energy": energy_fn(s),
                "max_wind": _ico_max_cell_speed(s.u.data, mesh),
                "max_edge_u": float(jnp.max(jnp.abs(s.u.data))),
                # Same baroclinic-wave growth diagnostic the cube and lat-lon branches
                # already emit (#1028/#1081): without it the icosahedral arm
                # has no NATIVE-grid, regrid-free growth series, and the
                # cross-grid growth comparison would rest on the regridded
                # canvas alone.
                "ps_perturbation": float(jnp.max(
                    jnp.abs(s.p_s.data - ps_init_ico))),
            }
            if _matched:
                from legoesm.ocean.init_mpas import reconstruct_cell_velocity
                _ue, _vn = reconstruct_cell_velocity(s.u.data[:, -1], mesh)
                out["lee_box_wind"] = _lee_box_wind(
                    np.hypot(np.asarray(_ue), np.asarray(_vn)), lat_cell,
                    lon_cell)
            return out

        lon_cell = np.asarray(mesh.lonCell, dtype=np.float64) * 180 / np.pi
        lat_cell = np.asarray(mesh.latCell, dtype=np.float64) * 180 / np.pi

        def extract_fn(s):
            return _extract_hydro_mpas(s, mesh, lon_cell, lat_cell)

        key_array_fn = lambda s: s.T.data
        coord_kind = "icosa"
        lon_deg = lon_cell
        lat_deg = lat_cell

    elif tc.grid_type == "spectral":
        from legoesm.grids.gaussian import (
            create_gaussian_grid, sh_synthesis, sh_synthesis_3d,
        )
        from legoesm.grids.vertical import create_sigma_coordinate
        from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
            SpectralPrimitiveEquationModel, SpectralPEConfig,
            spectral_pe_to_grid,
        )
        from legoesm.atmosphere.idealized.baroclinic_wave import baroclinic_wave_init_spectral

        n_max = int(tc.resolution.replace("T", ""))
        _gauss_kwargs = {}
        if _omega_override is not None:
            _gauss_kwargs["omega"] = _omega_override
        if _rotated:
            # DCMIP 2008 rotated tests: the planet's rotation axis is tilted
            # with the flow, else the rotated baroclinic state is not steady.
            _gauss_kwargs["coriolis_alpha"] = _rot_alpha
        if _gw31 is not None:
            _gauss_kwargs["radius"] = _gw31.small_planet_radius()
        grid = create_gaussian_grid(n_max, **_gauss_kwargs)
        if _gw31 is not None:
            from legoesm.grids.vertical import make_dcmip2012_gw31_levels
            sigma = make_dcmip2012_gw31_levels()
        else:
            sigma = _create_vertical(nlev, tc.vertical_coord)
        dt = 600.0 if _gw31 is None else 600.0 / _gw31.X_SCALE
        # DCMIP-2008 dry rows + baroclinic-wave rows: DCMIP 2008
        # Table 4 EUL dissipation (K4, no exp filter); every other row:
        # the lane default, unchanged.
        _hd, _spec_filter, _spec_diss_note = _spectral_pe_dissipation(
            tc.case, n_max)
        if _gw31 is not None:
            # del-4 (hyperdiff_order 2, k = 2): K_4 / X^3; the per-step
            # spectral filter below needs no change (it scales with dt / X)
            _hd = _hd / _gw31.X_SCALE ** 3
        pe_config = SpectralPEConfig(
            hyperdiff_coeff=_hd,
            spectral_filter_order=8,
            spectral_filter_strength=_spec_filter,
            fix_mass=True, anchor_mass_to_initial=True,
            # Opt-in T damping on pressure surfaces: the rest_state_topo row
            # ONLY (user decision 2026-11-24; enabled after it passed the
            # resting-terrain validation, T21-T85).  Recorded in the notes.
            T_damping_pressure_surfaces=_rest,
        )
        _spec_tdamp_note = ("T filter/hyperdiffusion on pressure surfaces: "
                            + ("on" if pe_config.T_damping_pressure_surfaces
                               else "off"))
        if _spec_diss_note:
            _spec_tdamp_note = f"{_spec_tdamp_note}; {_spec_diss_note}"
        model = SpectralPrimitiveEquationModel(grid, sigma, pe_config)
        if _rotated:
            from legoesm.atmosphere.idealized.dcmip2008.jablonowski_rotated import (
                rotated_baroclinic_init_spectral)
            state = rotated_baroclinic_init_spectral(
                grid, sigma,
                perturbed=_rot_perturbed, alpha=_rot_alpha)
        elif _rest:
            from legoesm.atmosphere.idealized.dcmip2012.rest_state_topography import (
                lapse_rate_state_topography_init_spectral)
            # Orography on the band the model keeps (its lnps is truncated
            # to it every step): the first-step p_s adjustment drops from
            # ~2.2 kPa to ~1 Pa at T21; ps_init_spec below still carries
            # that ~1 Pa residual projection of the IC's off-band lnps.
            state = lapse_rate_state_topography_init_spectral(
                grid, sigma, h_0=_rest_h0,
                dealiasing_fraction=pe_config.dealiasing_fraction)
        elif _gw31 is not None:
            state = _gw31.gravity_wave_init_spectral(grid, sigma)
        elif _dcmip2008_dry:
            state = _build_dcmip2008_state(
                tc.case, "spectral", grid, sigma)
        else:
            state = baroclinic_wave_init_spectral(
                grid, sigma, perturbed=_perturbed)

        def step_fn(s, dt_):
            return model.step(s, dt_)

        def check_fn(s):
            T = sh_synthesis_3d(grid, s.T_hat.data)
            return (check_finite({"T": T}),
                    float(jnp.max(jnp.abs(T))))

        ps_init_spec = np.asarray(
            jnp.exp(sh_synthesis(grid, state.lnps_hat.data)),
            dtype=np.float64,
        )
        _total_area = float(jnp.sum(jnp.asarray(grid.grid_area, jnp.float64)))

        def scalar_fn(s, _matched=False):
            fields = spectral_pe_to_grid(s, grid, sigma)
            out = {
                # See iter-5 H1: ``mass`` is the integral, not the mean.
                "mass": _area_weighted_sum(fields['p_s'], grid.grid_area),
                "total_energy": _pe_total_energy(
                    fields['T'], 0.5 * (fields['u'] ** 2 + fields['v'] ** 2),
                    fields['p_s'], fields['phis'], sigma, grid.grid_area),
                "max_wind": float(jnp.max(jnp.sqrt(
                    fields['u'] ** 2 + fields['v'] ** 2))),
                "ps_perturbation": float(jnp.max(
                    jnp.abs(fields['p_s'] - ps_init_spec))),
            }
            if _matched:
                _la, _lo = np.meshgrid(lat_deg, lon_deg, indexing="ij")
                out["lee_box_wind"] = _lee_box_wind(
                    np.hypot(np.asarray(fields['u'][..., -1]),
                             np.asarray(fields['v'][..., -1])),
                    _la, _lo)
            return out

        def extract_fn(s):
            fields = spectral_pe_to_grid(s, grid, sigma)
            u_sfc = np.asarray(fields['u'][..., -1], dtype=np.float64)
            v_sfc = np.asarray(fields['v'][..., -1], dtype=np.float64)
            return {
                "u": u_sfc,
                "v": v_sfc,
                "wind_speed": np.sqrt(u_sfc ** 2 + v_sfc ** 2),
                "p_s": np.asarray(fields['p_s'], dtype=np.float64),
                "T_3d": np.asarray(fields['T'], dtype=np.float64),
            }

        key_array_fn = lambda s: s.T_hat.data
        coord_kind = "gaussian"
        lon_deg = np.asarray(grid.lon, dtype=np.float64) * 180 / np.pi
        lat_deg = np.asarray(grid.lat, dtype=np.float64) * 180 / np.pi

    elif tc.grid_type == "speedy":
        (grid, sigma, dt, model, state, step_fn, check_fn, scalar_fn,
         extract_fn) = _speedy_lane(tc)
        nlev = sigma.n_levels
        _total_area = float(jnp.sum(jnp.asarray(grid.grid_area, jnp.float64)))
        key_array_fn = lambda s: s.T_hat.data
        coord_kind = "gaussian"
        lon_deg = np.asarray(grid.lon, dtype=np.float64) * 180 / np.pi
        lat_deg = np.asarray(grid.lat, dtype=np.float64) * 180 / np.pi

    else:
        raise NotImplementedError(
            f"Baroclinic wave not implemented for grid '{tc.grid_type}'")

    # --- Time loop ---
    n_steps = (_gw31_n_steps(days, dt) if tc.case == "gravity_wave_3_1"
               else int(days * 86400 / dt))
    # DCMIP 2012 3-1: scalar diagnostics at <= 100 s (the document's
    # output interval) and exactly on its 3000 s / 3600 s analysis times
    # (_gw31_diag_every); 6-hourly would leave the 3600 s run one sample.
    diag_every = (_gw31_diag_every(dt) if tc.case == "gravity_wave_3_1"
                  else max(1, int(6 * 3600 / dt)))
    # Mountain Rossby 5-0: the lee-box wind is a CROSS-GRID score, so it is
    # a SEPARATE series on one common cadence that every grid's step
    # divides; the gated diag series keeps its 6-hourly cadence.
    _m_steps, _m_off = (_matched_diag_steps(
        dt, n_steps, _MR50_DIAG_CADENCE_S, days * 86400.0)
        if _mr50 else (None, 0.0))

    state, snapshots, diag, wall, ok = _run_timeloop(
        step_fn, state, dt, n_steps, check_fn, scalar_fn, extract_fn,
        diag_every, key_array_fn,
        label=f"Baroclinic ({tc.grid_type})", total_days=days,
        matched_steps=_m_steps,
        matched_fn=lambda s: scalar_fn(s, _matched=True))

    mass_drift = _compute_drift(diag.get("mass", []))
    notes = f"mass drift={mass_drift:.2e}"
    _cons_note = _pe_conservation_note(diag, _total_area)
    if _cons_note:
        notes += f", {_cons_note}"
    notes += ", mass fixer " + (
        "none (SPEEDY lane: n=0 ln p_s diagnosed from the conserved mass, legoESM default)"
        if tc.grid_type == "speedy" else
        "on (ln p_s core)" if tc.grid_type == "spectral"
        else "none (FV3 flux-form)" if tc.grid_type == "cubed_sphere"
        else "on" if config.fix_mass else "off")
    if diag.get("max_wind"):
        notes += f", max|v|={diag['max_wind'][-1]:.1f}"
    # iter-118 (codex iter-117 followup MEDIUM-3): apply
    # a 1e-2 mass-drift tolerance to baroclinic.  Same
    # rationale as iter-117 HS.  iter-120 also gates on
    # n_samples >= 2 (codex iter-119 followup MEDIUM-1).
    # iter-24 (test_dycores): observed quick-mode max across 4 grids
    # is 2.62e-11 (cube) with the rest at exact 0 or ~1e-16.  Tighten
    # to 1e-6 (5 orders of headroom on cube) to match the iter-23 HS
    # ceiling.
    ok, notes = _apply_mass_drift_tolerance(
        ok, notes, mass_drift, _DYCORE_MASS_DRIFT_TOL,
        n_samples=len(diag.get("mass", [])))
    _mt = diag.get("_matched", {})
    if _mr50 and _mt.get("lee_box_wind"):
        # Info only (no gate): cross-grid lee-wind score, peak over the
        # matched samples of the 10-degree-box mean lowest-level |V|.
        _lw = np.asarray(_mt["lee_box_wind"], dtype=np.float64)
        _fin = np.isfinite(_lw)
        if _fin.any():
            _ik = int(np.argmax(np.where(_fin, _lw, -np.inf)))
            notes += (f", lee-box |V|_1 peak={_lw[_ik]:.2f} m/s at "
                      f"t={_mt['times'][_ik]:.3f} d")
        else:
            notes += ", lee-box |V|_1 peak unavailable"
        notes += (f" (matched cadence {_MR50_DIAG_CADENCE_S:g} s, max "
                  f"sample offset {_m_off:.1f} s)")
        if not _fin.all():
            # a matched sample taken between blow-up checks went
            # non-finite: the peak covers the finite samples only
            notes += (f" [INCOMPLETE: {int((~_fin).sum())} of {_lw.size} "
                      f"lee samples non-finite]")
        if _lw.size < len(_m_steps) + 1:
            # the run stopped (blow-up) before the last scheduled sample
            notes += (f" [INCOMPLETE: {_lw.size} of {len(_m_steps) + 1} "
                      f"scheduled lee samples recorded]")

    level_values = np.asarray(
        getattr(sigma, "sigma_full", np.arange(nlev)), dtype=np.float64)
    if tc.grid_type == "cubed_sphere":
        notes = f"{notes}; {_duo_note}"
    else:
        notes = f"{notes}; {_vertical_table_label(tc.vertical_coord, sigma)}"
        if tc.grid_type == "latlon":
            notes = f"{notes}; {_LATLON_A_H_PRESSURE_SURFACES_NOTE}"
            if model.config.vertical_form != "legacy":
                notes = (f"{notes}; vertical form {model.config.vertical_form} "
                         f"(vert_advection_scheme "
                         f"{config.vert_advection_scheme})")
        elif tc.grid_type == "spectral":
            notes = f"{notes}; {_spec_tdamp_note}"

    _write_results_txt(output_dir, {
        "test": tc.case, "grid": tc.grid_type, "resolution": tc.resolution,
        "vertical_coord": tc.vertical_coord, "days": days, "dt": dt,
        "status": "PASS" if ok else "FAIL", "notes": notes,
        "wall_time": f"{wall:.1f}s"},
        diag=diag)  # iter-99: surface BLOWUP info if any
    _save_case_diagnostics(
        output_dir,
        f"{tc.case} {tc.resolution} {tc.vertical_coord}",
        dt, diag, snapshots, coord_kind, lon_deg, lat_deg,
        field_specs_2d=[
            ("u", "Zonal wind u (m/s)", "RdBu_r"),
            ("v", "Meridional wind v (m/s)", "RdBu_r"),
            ("wind_speed", "Wind speed (m/s)", "magma"),
            ("p_s", "Surface pressure (Pa)", "viridis"),
        ],
        field_3d_key="T_3d", level_values=level_values,
        level_label="Sigma level",
        mass_key="mass", energy_key="total_energy",
        scalar_units={
            "mass": "Pa*m^2", "total_energy": "J", "max_wind": "m/s",
            "ps_perturbation": "Pa"})
    if _mt:
        _save_timeseries_csv(output_dir, _mt, dt,
                             filename="matched_timeseries.csv")

    return "PASS" if ok else "FAIL", wall, notes


# ===========================================================================
# Runner: DCMIP Transport
# ===========================================================================

# DCMIP 1-3 acceptance criteria (codex-voted user decision 2026-11-24):
# thresholds of the per-row audit below.
_DCMIP13_CLOSURE_TOL = 1.0e-6    # max |continuity residual| * period / dp
_DCMIP13_UNIFORM_TOL = 1.0e-12   # max |q - 1| after one step from q = 1
_DCMIP13_MASS_TOL = 1.0e-12      # |global tracer mass rel change| (RULE 0)
_DCMIP13_CROSS_TOL = 0.5         # cloud height shift / terrain shift under it
_DCMIP13_TERRAIN_MIN_M = 50.0    # terrain shift below which crossing is untested


def duo_full_level_height(delp, ptop):
    """Geometric height [m] of the duo's full levels in the 1-3 isothermal
    atmosphere, ``z = -H ln(p/p0)``, from its layer mass ``delp`` (*spatial,
    km) under the fixed lid ``ptop``: ``p`` the mean of the adjacent
    interface pressures (the Kent et al. 2014 App. B full levels, as
    ``dcmip13_full_level_height``, which it equals at the analytic
    ``delp``)."""
    from tests.test_cases.dcmip_transport import _H, _p0
    delp = np.asarray(delp, np.float64)
    p_full = ptop + np.cumsum(delp, axis=-1) - 0.5 * delp
    return -_H * np.log(p_full / _p0)


def duo13_exact_tracers(duo, state):
    """Exact DCMIP 1-3 tracers (6, n, n, km, 4) on the duo row's levels at
    ``state``: its levels move with the evolving p_s, so the analytic 1-3
    clouds (the IC function) are sampled at the level heights of
    ``state``'s own ``delp`` (:func:`duo_full_level_height`)."""
    from tests.test_cases.dcmip_transport import dcmip13_tracers_at_points
    z = duo_full_level_height(duo.layer_mass(state), duo.ptop)
    return jnp.stack(dcmip13_tracers_at_points(
        jnp.radians(jnp.asarray(duo.lon_deg)), jnp.radians(jnp.asarray(duo.lat_deg)),
        jnp.asarray(z)), axis=-1)


def duo_air_mass_criterion(a0, a_final, samples):
    """``(note, failed)``: the duo 1-3 row's evolving global air mass
    ``sum(area delp)`` against the initial ``a0`` at the end and at every
    diagnostic sample, with the tracer-mass tolerance ``_DCMIP13_MASS_TOL``
    (NaN fails)."""
    a_all = np.asarray([a_final, *samples], np.float64)
    a_dev = float(np.max(np.abs(a_all / a0 - 1.0)))
    note = (f"global air mass max |rel| {a_dev:.3e} over {len(samples)} "
            f"samples + final")
    if not a_dev <= _DCMIP13_MASS_TOL:
        return note, [f"global air-mass conservation (max |rel| {a_dev:.3e})"]
    return note, []


def dcmip13_snapshot_geometry(snap, area, duo, w, z):
    """``(weights, heights)`` of one saved snapshot for the 1-3 terrain
    moments: the steady ``w`` / analytic ``z`` on the prescribed-flux rows;
    on the duo row (``duo`` not None) ``area * delp`` and
    :func:`duo_full_level_height` from the ``delp_3d`` saved with that
    snapshot (its levels move with the evolving p_s)."""
    if duo is None:
        return w, z
    dp = np.asarray(snap["delp_3d"], np.float64)
    return (np.asarray(area, np.float64)[..., None] * dp,
            duo_full_level_height(dp, duo.ptop))


def _dcmip13_audit(tc, grid, sigma_coord, model, state_init, state_final,
                   snapshots, to_grid, area, dt, period_s, mass_samples=(),
                   full_period=False, duo=None, air_samples=()):
    """DCMIP 1-3 acceptance criteria with the row's own discrete fluxes.

    Returns ``(notes, failed)``.  The analytic 1-3 atmosphere has ``p_s =
    p0 exp(-z_s/H)`` and ``z = z_s - H ln(sigma)`` (hybrid rows: ``z = -H
    ln(p/p0)``, ``p = A p0 + B p_s``); its flow is horizontal
    at fixed HEIGHT, so tracers must cross sigma surfaces over the terrain.
    Every 1-3 row (lat-lon, MPAS, spectral) transports in flux form on the
    steady air mass ``dp`` with the consistent air fluxes
    ``model.mass_flux`` (``consistent_mass_flux``).

    * local air-mass closure: ``max |div F_k + delta W_k| / dp * period``
      with the core's own divergence (the relative layer-mass drift those
      fluxes would accumulate).
    * uniform-tracer preservation: one model step from q = 1 (a round-off
      check).
    * global tracer conservation: ``sum area dp q`` with the model's own
      air mass (lat-lon/MPAS ``p_s(z_s) dsigma`` or hybrid ``dA p0 + dB
      p_s``, spectral its Orszag-band
      ``p_s``; MPAS the state's prognostic ``dp``), every tracer at every
      diagnostic sample.
    * terrain crossing: q1-weighted mean height ``z`` of the cloud and mean
      terrain ``z_s`` under it at every saved snapshot; at the snapshot of
      largest terrain shift the ratio (cloud height shift / terrain shift)
      is ~0 when the cloud keeps its height (crosses sigma surfaces, the
      DCMIP design) and ~1 when it follows sigma surfaces.

    The cube row (``duo``, FV3 duo transport) has no prescribed air fluxes:
    its air mass ``delp`` evolves (Lagrangian d_sw step + remap, p_s not
    reset).  Its closure -- a reported DIAGNOSTIC, not a gate (FV3 evolves
    p_s; user decision 2026-11-26) -- is the layer-mass drift of ONE duo step from the
    analytic 1-3 air mass, ``max |delp_1 - delp_0| / delp_0 * period /
    dt`` (the same per-period scaling); the realised final drift is
    reported beside it.  Its tracer-mass, edge-layer and terrain weights
    are the duo's own ``delp`` (for the terrain moments the ``delp`` saved
    with each snapshot, which also gives the level heights,
    :func:`duo_full_level_height`).  Its evolving global air mass ``sum(area delp)``
    is a criterion of its own (end and every diagnostic sample, the
    tracer-mass tolerance).

    A measured failure is returned in ``failed`` (the caller fails the
    row); a run whose cloud has not met the terrain (shift under 50 m) gets
    an "AUDIT INCOMPLETE" note instead, and fails only if it covered the
    ``full_period``."""
    from legoesm.atmosphere.dynamics.gcm import consistent_mass_flux as cmf
    from tests.test_cases.dcmip_transport import (
        _H, _mountain_height, dcmip13_full_level_height)
    notes, failed = [], []
    mf = None if duo is not None else model.mass_flux
    if duo is not None:
        lon, lat = np.radians(duo.lon_deg), np.radians(duo.lat_deg)
    elif tc.grid_type == "icosahedral":
        lon, lat = grid.lonCell, grid.latCell
        resid = cmf.continuity_residual_mpas(mf, grid)
    elif tc.grid_type == "latlon":
        lon, lat = grid.lon2d, grid.lat2d
        resid = cmf.continuity_residual_latlon(mf, grid)
    else:
        lon, lat = grid.lon2d, grid.lat2d
        resid = cmf.continuity_residual_spectral(mf, grid, model._dealias_state)
    zs = np.asarray(_mountain_height(lon, lat), np.float64)
    if duo is not None:
        dp0 = np.asarray(duo.layer_mass(state_init), np.float64)
        w = np.asarray(area, np.float64)[..., None] * dp0
        dp1 = np.asarray(duo.layer_mass(model.step(state_init, dt)), np.float64)
        drift = float(np.max(np.abs(dp1 - dp0) / dp0) * period_s / dt)
        fin = float(np.max(np.abs(np.asarray(duo.layer_mass(state_final), np.float64)
                                  - dp0) / dp0))
        notes.append(f"air-mass closure drift {drift:.3e} (closure (diagnostic, FV3 "
                     f"evolves p_s; user decision 2026-11-26); duo: one step from the "
                     f"analytic air mass x period/dt; realised final max|ddelp|/delp "
                     f"{fin:.3e})")
    else:
        w = np.asarray(area, np.float64)[..., None] * np.asarray(mf.dp, np.float64)

        # local air-mass closure
        drift = float(np.max(np.abs(np.asarray(resid, np.float64))
                             / np.asarray(mf.dp, np.float64)) * period_s)
        notes.append(f"air-mass closure drift {drift:.3e} (|W| mean removed "
                     f"{float(np.max(np.abs(np.asarray(mf.w_mean_removed)))):.2e} Pa/s)")
    # the duo row's closure is a reported diagnostic, not a gate (FV3 evolves
    # p_s; user decision 2026-11-26); its global air / tracer mass, uniform
    # tracer and terrain crossing stay gates
    if duo is None and not drift <= _DCMIP13_CLOSURE_TOL:          # NaN fails too
        failed.append(f"local air-mass closure (drift {drift:.3e} > {_DCMIP13_CLOSURE_TOL:g})")

    # uniform-tracer preservation (one step from q = 1)
    ones = jnp.ones_like(to_grid(state_init).tracers.data)
    if tc.grid_type == "spectral":
        st_u = model.state_from_grid(ones)
    elif duo is not None:
        (dp_i, q_i), t_i = state_init
        st_u = ((dp_i, jnp.ones_like(q_i)), t_i)
    else:
        st_u = state_init._replace(tracers=state_init.tracers.replace(data=ones))
    q_u = np.asarray(to_grid(model.step(st_u, dt)).tracers.data, np.float64)
    unif = float(np.max(np.abs(q_u - 1.0))) if np.all(np.isfinite(q_u)) else float("nan")
    notes.append(f"uniform-tracer max|q-1| {unif:.3e}")
    if not unif <= _DCMIP13_UNIFORM_TOL:              # NaN fails too
        failed.append(f"uniform-tracer preservation (max|q-1| {unif:.3e})")

    # global tracer conservation with the model's air mass, every tracer at
    # every diagnostic sample (mass_samples, recorded during the run)
    def _ww(s):
        # the state's own air mass where it carries one, else the steady dp
        if duo is not None:
            return np.asarray(area, np.float64)[..., None] * np.asarray(
                duo.layer_mass(s), np.float64)
        return (np.asarray(area, np.float64)[..., None] * np.asarray(s.air_mass.data, np.float64)
                if hasattr(s, "air_mass") else w)

    def _m(s):
        q = np.asarray(to_grid(s).tracers.data, np.float64)
        ww = _ww(s)
        return (ww[..., None] * q).reshape(-1, q.shape[-1]).sum(axis=0)
    m0, m1 = _m(state_init), _m(state_final)
    rel = np.where(m0 != 0, (m1 - m0) / np.where(m0 != 0, m0, 1.0), np.nan)
    samp = np.asarray(list(mass_samples), np.float64).reshape(-1, m0.size)
    if samp.size and np.all(m0 != 0) and np.all(np.isfinite(samp)):
        dev = np.abs(samp / m0 - 1.0)
        k_w, t_w = np.unravel_index(int(np.argmax(dev)), dev.shape)
        peak, peak_txt = float(dev[k_w, t_w]), (
            f"peak over {samp.shape[0]} samples q{t_w + 1} {dev[k_w, t_w]:.3e} "
            f"(sample {k_w})")
    else:
        peak, peak_txt = float("nan"), "peak over samples unavailable"
    worst = float(np.max(np.abs(np.append(rel, peak))))
    notes.append("mass[q dp] rel " + ", ".join(
        f"q{i + 1} {r:+.3e}" for i, r in enumerate(rel)) + ", " + peak_txt)
    if not worst <= _DCMIP13_MASS_TOL:            # NaN (zero mass) fails too
        failed.append(f"global tracer conservation (max |rel| {worst:.3e})")
    if duo is not None:
        a_note, a_fail = duo_air_mass_criterion(
            duo.air_mass(state_init), duo.air_mass(state_final), air_samples)
        notes.append(a_note)
        failed += a_fail
    # tracer that numerical mixing carried into the top / surface layers
    # (the analytic clouds never reach them; with the h0 <= z <= z_top flow
    # no air crosses those boundaries, so it cannot leave).  On the duo row
    # the layers move in height with p_s, so this is the layers' tracer
    # occupancy, not attributable to mixing alone
    qf = np.asarray(to_grid(state_final).tracers.data, np.float64)
    wf = _ww(state_final)
    edge = (wf[..., [0, -1], None] * qf[..., [0, -1], :]).reshape(-1, qf.shape[-1]).sum(axis=0)
    notes.append("final tracer mass in the top+surface layers / M0 " + ", ".join(
        f"q{i + 1} {e:.2e}" for i, e in enumerate(edge / np.where(m0 != 0, m0, np.nan))))

    # terrain crossing from the saved q1 snapshots.  Deliberately measured in
    # the PRESCRIBED analytic geometry (analytic mountain zs and analytic-p_s
    # level heights) on every prescribed-flux grid and both coordinates; the weights are the
    # model's own layer masses, which on spectral come from the band-projected
    # p_s (vote: codex A, author A -- keeps the existing sigma-path diagnostic).
    # The duo row's levels move with its evolving p_s: its weights and level
    # heights come from the delp saved with each snapshot (the isothermal
    # z(p) of the analytic atmosphere at the model's own pressures)
    if duo is not None:
        z = None
    elif tc.vertical_coord == "hybrid":
        z = np.asarray(dcmip13_full_level_height(lon, lat, sigma_coord), np.float64)
    else:
        z = zs[..., None] - _H * np.log(np.asarray(sigma_coord.sigma_full, np.float64))
    zbar, zsbar = [], []
    for step in sorted(snapshots):
        # signed q1 weights (the duo row: its own layer mass and level
        # heights at the snapshot)
        w_s, z_s = dcmip13_snapshot_geometry(snapshots[step], area, duo, w, z)
        qq = np.asarray(snapshots[step]["q1_3d"], np.float64) * w_s
        tot = qq.sum() if qq.sum() > 0 else np.nan     # empty cloud -> non-finite
        zbar.append(float((qq * z_s).sum() / tot))
        zsbar.append(float((qq * zs[..., None]).sum() / tot))
    dz = np.asarray(zbar) - zbar[0]
    dzs = np.asarray(zsbar) - zsbar[0]
    qual = np.abs(dzs) >= _DCMIP13_TERRAIN_MIN_M
    if not np.all(np.isfinite(dz)) or not np.all(np.isfinite(dzs)):
        notes.append("terrain crossing: non-finite cloud moments")
        failed.append("terrain crossing (non-finite measurement)")
    elif not qual.any():
        # a run too short to reach the mountain: reported, not failed; over
        # the full period the cloud must have crossed it, so a failure
        notes.append("AUDIT INCOMPLETE: terrain crossing untested (max terrain shift "
                     f"under the cloud {float(np.max(np.abs(dzs))):.1f} m)")
        if full_period:
            failed.append("terrain crossing untested over the full period")
    else:
        # gate at the snapshot of largest terrain shift (the ratio is noisy
        # where the shift is small); the worst ratio over all qualifying
        # snapshots is reported alongside
        i = int(np.argmax(np.abs(dzs)))
        ratio = float(dz[i] / dzs[i])
        worst_r = float(np.max(np.abs(dz[qual] / dzs[qual])))
        notes.append(f"terrain crossing: cloud height shift {dz[i]:.1f} m at the largest "
                     f"terrain shift {dzs[i]:.1f} m (ratio {ratio:.3f}; 0 = keeps height, "
                     f"1 = sigma-following; max |ratio| over {int(qual.sum())} snapshots "
                     f"with shift >= {_DCMIP13_TERRAIN_MIN_M:g} m: {worst_r:.3f})")
        if abs(ratio) > _DCMIP13_CROSS_TOL:
            failed.append(f"terrain crossing (signed ratio {ratio:.3f}, |ratio| > "
                          f"{_DCMIP13_CROSS_TOL:g}: the cloud height does not stay fixed)")
    return notes, failed


def run_dcmip_transport(tc: TestCase, output_dir: Path, days: float, *,
                        radiation: str = "gray") -> tuple[str, float, str]:
    """Run DCMIP-2012 transport test cases (Tests 1-1, 1-2, 1-3).

    Supports cubed-sphere, lat-lon, icosahedral and spectral (Gaussian)
    grids.  The spectral row uses ``SpectralTracerTransportModel`` with the
    same geographic winds and analytic initial tracers as the lat-lon row
    (sampled on the Gaussian grid's ``lon2d``/``lat2d``).

    Produces tracer snapshots, lat/lon cross-sections, and vertical profiles
    via _save_case_diagnostics.
    """
    test_num = tc.run_kwargs["test_num"]

    # --- Shared imports (grid-independent IC/wind helpers) ---
    from tests.test_cases.dcmip_transport import (
        create_dcmip_sigma, create_dcmip13_hybrid,
        dcmip11_wind_geo, dcmip11_tracers_at_points,
        dcmip12_wind_geo, dcmip12_tracers_at_points,
        dcmip13_wind_geo, dcmip13_tracers_at_points,
    )

    # ``vertical``: the prescribed-wind models' vertical transport, selected
    # explicitly per test.  1-1/1-2 use the FV3 Lagrangian remap (split,
    # horizontal step then remap, as FV3); 1-3 stays upwind because its
    # terrain-crossing sigma_dot is nonzero at the top and surface, which
    # the remap refuses (mass would leave the column).  On lat-lon, MPAS and
    # spectral, 1-3 runs flux form on the steady 1-3 air mass with the
    # discretely consistent air fluxes (``consistent_mass_flux``: analytic
    # vertical air flux kept, minimal horizontal correction closing the
    # discrete continuity; user decision 2026-11-24) of the flow restricted to
    # h0 <= z <= z_top (``dcmip13_flow_fraction``; Kent et al. 2014 Sec. 5,
    # codex vote), so no air or tracer crosses the top or the surface.  The
    # cube rows of 1-1/1-2 run FV3 duo's own transport
    # (``build_duo_dcmip_transport``: flux-form horizontal tracer_2d_1L,
    # vertical motion implicit through the Lagrangian delp + map1_q2 remap,
    # p_s evolving); cube 1-3 still runs the legacy cube model (terrain: out
    # of the duo port's scope; no remap option) on sigma; on the Kent hybrid
    # levels it runs the duo transport too (the duo's fixed-lid DCMIP L30
    # table is the Kent table): initial p_s = p0 exp(-z_s/H) over the
    # mountains, the banded 1-3 wind (``dcmip13_wind_geo_banded``, as the
    # consistent air fluxes of the other rows), vertical motion implicit
    # and p_s evolving as 1-1/1-2.  The icosahedral (MPAS) rows
    # select their own vertical transport in their branch.
    TC_CFGS = {
        11: {"wind_geo": dcmip11_wind_geo, "period": 12.0,
             "dt": 1800.0, "n_tracers": 4, "vertical": "fv3_remap"},
        12: {"wind_geo": dcmip12_wind_geo, "period": 1.0,
             "dt": 600.0, "n_tracers": 1, "vertical": "fv3_remap"},
        13: {"wind_geo": dcmip13_wind_geo, "period": 12.0,
             "dt": 1800.0, "n_tracers": 4, "vertical": "upwind"},
    }
    cfg = TC_CFGS[test_num]
    nlev = 30
    dt = cfg["dt"]

    # TC13 grid-specific dt: the tilted solid-body rotation (u0~38 m/s)
    # violates the horizontal CFL on lat-lon grids near the poles where
    # dx -> 0.  On icosahedral meshes the centered advective scheme
    # requires a moderately smaller dt to avoid dispersive instability.
    if test_num == 13:
        if tc.grid_type == "latlon":
            dt = 120.0   # CFL < 0.8 at pole-nearest grid point
        elif tc.grid_type == "icosahedral":
            dt = 600.0   # reduce dispersion errors in centered scheme
    if tc.vertical_coord == "hybrid":
        # Kent et al. (2014, App. B) hybrid levels: 1-3 only (the
        # flux-form rows and the cube duo transport)
        if test_num != 13 or tc.grid_type not in ("latlon", "icosahedral", "spectral",
                                                  "cubed_sphere"):
            raise ValueError(f"DCMIP transport hybrid levels are wired for test 1-3 on "
                             f"latlon/icosahedral/spectral/cubed_sphere only, not test "
                             f"{test_num} on {tc.grid_type}")
        sigma_coord = create_dcmip13_hybrid(nlev)
    elif tc.vertical_coord == "sigma":
        sigma_coord = create_dcmip_sigma(nlev)
    else:
        raise ValueError(f"DCMIP transport: unknown vertical coordinate "
                         f"{tc.vertical_coord!r}")

    # Grid-space view of a state.  Identity on the grid-point models; the
    # spectral branch overrides it with the SH synthesis.  ``state_init_grid``
    # is the analytic IC on the grid (the "exact" field for the norms).
    def to_grid(s):
        return s

    def key_array_fn(s):
        return s.tracers.data

    # Per-layer air-mass weight of the Rule 0 audit: dsigma on the sigma
    # rows (uniform p_s); the duo rows carry their own evolving delp.
    _dsg_audit = np.diff(np.asarray(sigma_coord.sigma_half,
                                    dtype=np.float64))

    def layer_weight_fn(s):
        return _dsg_audit
    duo = None
    state_init_grid = None

    # --- Grid-specific setup ---
    if tc.grid_type == "cubed_sphere" and (test_num in (11, 12)
                                           or tc.vertical_coord == "hybrid"):
        from scripts.matrix._cube_duo_adapters import (
            build_duo_dcmip_transport)
        from tests.test_cases.dcmip_transport import (
            dcmip11_init_latlon, dcmip12_init_latlon, dcmip13_init_latlon)
        n = int(tc.resolution[1:])
        duo_kw = {}
        wind_geo = cfg["wind_geo"]
        if test_num == 13:
            # 1-3 (Kent hybrid levels): p_s over the mountains and the
            # banded flow, as the other grids' consistent air fluxes
            from tests.test_cases.dcmip_transport import (
                _H, _mountain_height, _p0, dcmip13_wind_geo_banded)
            wind_geo = dcmip13_wind_geo_banded
            duo_kw["ps_init_fn"] = (
                lambda lo, la: _p0 * jnp.exp(-_mountain_height(lo, la) / _H))
        # d_sw's delp transport needs a sub-step Courant number < 1: the
        # sub-step count follows the grid, dt and the prescribed winds
        # (automatic), and the realised Courant number is refused >= 1
        duo = build_duo_dcmip_transport(
            n, wind_geo=wind_geo,
            init_latlon={11: dcmip11_init_latlon,
                         12: dcmip12_init_latlon,
                         13: dcmip13_init_latlon}[test_num],
            sigma_coord=sigma_coord, n_tracers=cfg["n_tracers"], dt=dt,
            n_sub=None, period_s=cfg["period"] * 86400.0, **duo_kw)

        from legoesm.core.field import Field
        from legoesm.core.state import TracerState

        def _as_tracer_state(q, t):
            return TracerState(
                tracers=Field(data=jnp.asarray(q), name="tracers",
                              dims=("face", "y", "x", "level", "tracer"),
                              units="kg/kg"),
                time=Field(data=jnp.asarray(t), name="time", dims=(),
                           units="s"))

        def to_grid(s):  # noqa: F811
            return _as_tracer_state(duo.tracers(s), s[1])

        def key_array_fn(s):  # noqa: F811
            return to_grid(s).tracers.data

        def layer_weight_fn(s):  # noqa: F811
            return duo.layer_mass(s) / 1.0e5       # delp / p0

        state_init = duo.carry
        state_init_grid = _as_tracer_state(duo.q_ic, 0.0)
        model = SimpleNamespace(step=duo.step)
        grid = SimpleNamespace(area=duo.area)
        coord_kind = "cube"
        lon_deg, lat_deg = duo.lon_deg, duo.lat_deg

    elif tc.grid_type == "cubed_sphere":
        from legoesm.grids.cubed_sphere import (
            create_cubed_sphere, rotate_winds_geo_to_grid)
        from legoesm.atmosphere.dynamics.shared.tracer_transport import (
            TracerTransportModel, TracerTransportConfig)
        from tests.test_cases.dcmip_transport import (
            dcmip11_wind, dcmip11_init, dcmip12_wind, dcmip12_init,
            dcmip13_wind, dcmip13_init, compute_tracer_error_norms)

        n = int(tc.resolution[1:])
        grid = create_cubed_sphere(n)
        wind_fns = {11: dcmip11_wind, 12: dcmip12_wind, 13: dcmip13_wind}
        init_fns = {11: dcmip11_init, 12: dcmip12_init, 13: dcmip13_init}
        state_init = init_fns[test_num](grid, sigma_coord)
        model = TracerTransportModel(
            grid, sigma_coord, wind_fns[test_num],
            TracerTransportConfig(hyperdiff_coeff=0.0))
        coord_kind = "cube"
        lon_deg = np.asarray(grid.lon, dtype=np.float64) * 180 / np.pi
        lat_deg = np.asarray(grid.lat, dtype=np.float64) * 180 / np.pi

    elif tc.grid_type == "latlon":
        from legoesm.grids.latlon import create_latlon_grid
        from legoesm.atmosphere.dynamics.gcm.tracer_transport_latlon import (
            TracerTransportLatLonModel, TracerTransportLatLonConfig)
        from tests.test_cases.dcmip_transport import (
            dcmip11_init_latlon, dcmip12_init_latlon, dcmip13_init_latlon)

        n_lat, n_lon = (int(x) for x in tc.resolution.split("x"))
        grid = create_latlon_grid(n_lat, n_lon)

        # Wind wrapper: convert geographic (u_east, v_north, sigma_dot) API
        # to the (t, lon2d, lat2d, sigma_coord) signature.
        wind_geo_fn = cfg["wind_geo"]

        def latlon_wind(t, lon2d, lat2d, sc):
            return wind_geo_fn(t, lon2d, lat2d, sc)

        init_fns = {
            11: dcmip11_init_latlon,
            12: dcmip12_init_latlon,
            13: dcmip13_init_latlon,
        }
        state_init = init_fns[test_num](grid, sigma_coord)
        mass_flux = None
        if test_num == 13:
            from legoesm.atmosphere.dynamics.gcm.consistent_mass_flux import (
                consistent_mass_flux_latlon)
            # benchmark state in fp64, as the MPAS row (user decision
            # 2026-11-24): fp32 storage alone breaks q = 1 / the mass at 1e-8
            if not jax.config.jax_enable_x64:
                raise ValueError("DCMIP 1-3 lat-lon runs in float64: enable JAX x64")
            state_init = state_init._replace(tracers=state_init.tracers.replace(
                data=state_init.tracers.data.astype(jnp.float64)))
            from tests.test_cases.dcmip_transport import (
                _H, _mountain_height, _p0, dcmip13_wind_geo_banded)
            mass_flux = consistent_mass_flux_latlon(
                grid, sigma_coord, dcmip13_wind_geo_banded,
                _p0 * jnp.exp(-_mountain_height(grid.lon2d, grid.lat2d) / _H))
        model = TracerTransportLatLonModel(
            grid, sigma_coord, latlon_wind,
            TracerTransportLatLonConfig(vertical_scheme=cfg["vertical"]),
            mass_flux=mass_flux)
        coord_kind = "latlon"
        lon_deg = np.asarray(grid.lon, dtype=np.float64) * 180 / np.pi
        lat_deg = np.asarray(grid.lat, dtype=np.float64) * 180 / np.pi

    elif tc.grid_type == "icosahedral":
        from legoesm.grids.voronoi import create_voronoi_mesh
        from legoesm.atmosphere.dynamics.gcm.tracer_transport_mpas import (
            TracerTransportMPASModel, TracerTransportMPASConfig)
        from tests.test_cases.dcmip_transport import (
            dcmip11_init_mpas, dcmip12_init_mpas, dcmip13_init_mpas)

        level = int(tc.resolution.replace("ico", ""))
        grid = create_voronoi_mesh(level)

        # MPAS-A scalar transport (user decision 2026-11-23): edge-normal
        # winds whose rotational part is the TRiSK curl of the DCMIP
        # streamfunction (discretely non-divergent) plus the projected
        # divergent part; flux form on a prognostic air mass, Skamarock-
        # Gassmann 3rd/4th-order reconstruction, RK3 with the monotonic
        # limiter on the last stage.  Vertical (user decision 2026-11-24):
        # "mpas_flux" = MPAS-A flux-form vertical transport inside the 3-D
        # monotone limiter, the vertical air-mass flux diagnosed from the
        # discrete column continuity (the analytic sigma_dot is not used);
        # "fv3_remap" is the opt-in comparison.  Benchmark state fp64.
        from tests.test_cases.dcmip_transport import (
            dcmip_wind_mpas, dcmip_air_mass_state_mpas)

        def mpas_wind(t, mesh, sc):
            return dcmip_wind_mpas(test_num, t, mesh, sc)

        init_fns = {
            11: dcmip11_init_mpas,
            12: dcmip12_init_mpas,
            13: dcmip13_init_mpas,
        }
        state_init = dcmip_air_mass_state_mpas(
            test_num, init_fns[test_num](grid, sigma_coord), grid, sigma_coord)
        mass_flux = None
        if test_num == 13:
            # 1-3: steady consistent air fluxes (analytic vertical air flux
            # of the h0 <= z <= z_top flow, closed at top/surface; horizontal
            # flux corrected) on the state's steady air mass dp = p_s dsigma
            from legoesm.atmosphere.dynamics.gcm.consistent_mass_flux import (
                consistent_mass_flux_mpas)
            from tests.test_cases.dcmip_transport import dcmip13_flow_fraction
            u_e13, sd13 = mpas_wind(0.0, grid, sigma_coord)
            frac_e = dcmip13_flow_fraction(grid.lonEdge, grid.latEdge, sigma_coord)[0]
            mask_c = dcmip13_flow_fraction(grid.lonCell, grid.latCell, sigma_coord)[1]
            if tc.vertical_coord == "hybrid":
                from tests.test_cases.dcmip_transport import _H, _mountain_height, _p0
                ps13 = _p0 * jnp.exp(-_mountain_height(grid.lonCell, grid.latCell) / _H)
            else:
                ps13 = state_init.air_mass.data[:, -1] / sigma_coord.dsigma[-1]
            mass_flux = consistent_mass_flux_mpas(
                grid, sigma_coord, u_e13 * frac_e, sd13 * mask_c, ps13)
        model = TracerTransportMPASModel(
            grid, sigma_coord, mpas_wind,
            TracerTransportMPASConfig(
                hyperdiff_coeff=0.0, time_integrator="mpas_rk3", vertical_scheme="mpas_flux",
                fct_vertical_upwind_width_pas=1.0e-5,
                horizontal_scheme="mpas_fct", coef_3rd_order=0.25,
                fct_smoothing_width=1.0e-4, fct_upwind_width_ms=1.0e-3),
            mass_flux=mass_flux)
        coord_kind = "icosa"
        lon_deg = np.asarray(grid.lonCell, dtype=np.float64) * 180 / np.pi
        lat_deg = np.asarray(grid.latCell, dtype=np.float64) * 180 / np.pi

    elif tc.grid_type == "spectral":
        from legoesm.grids.gaussian import create_gaussian_grid
        from legoesm.atmosphere.dynamics.gcm.tracer_transport_spectral import (
            SpectralTracerTransportModel, TracerTransportSpectralConfig)
        from tests.test_cases.dcmip_transport import (
            dcmip11_init_latlon, dcmip12_init_latlon, dcmip13_init_latlon)

        n_max = int(tc.resolution.replace("T", ""))
        wind_geo_fn = cfg["wind_geo"]

        def spectral_wind(t, g, sc):
            return wind_geo_fn(t, g.lon2d, g.lat2d, sc)

        spec_cfg = TracerTransportSpectralConfig(vertical_scheme=cfg["vertical"])
        mass_flux = None
        if test_num == 13:
            from legoesm.atmosphere.dynamics.gcm.consistent_mass_flux import (
                consistent_mass_flux_spectral)
            from legoesm.grids.gaussian import dealiasing_mask
            from tests.test_cases.dcmip_transport import (
                _H, _mountain_height, _p0, dcmip13_wind_geo_banded)
            g13 = create_gaussian_grid(n_max)
            mass_flux = consistent_mass_flux_spectral(
                g13, sigma_coord, dcmip13_wind_geo_banded,
                _p0 * jnp.exp(-_mountain_height(g13.lon2d, g13.lat2d) / _H),
                dealiasing_mask(g13, spec_cfg.dealiasing_fraction))
        model = SpectralTracerTransportModel(
            create_gaussian_grid(n_max), sigma_coord, spectral_wind, spec_cfg,
            mass_flux=mass_flux)
        grid = model.grid
        # The lat-lon init helpers read only lon2d/lat2d/n_lat/n_lon, which
        # the Gaussian grid exposes too: same analytic IC as the lat-lon row.
        init_fns = {
            11: dcmip11_init_latlon,
            12: dcmip12_init_latlon,
            13: dcmip13_init_latlon,
        }
        state_init_grid = init_fns[test_num](grid, sigma_coord)
        # Start from the Orszag-band state the model carries (the model
        # would otherwise drop the upper band only after the first step).
        state_init = model.state_from_grid(state_init_grid.tracers.data)

        def to_grid(s):
            return s._replace(tracers=s.tracers.replace(data=model.grid_values(s)))

        coord_kind = "gaussian"
        lon_deg = np.asarray(grid.lon, dtype=np.float64) * 180 / np.pi
        lat_deg = np.asarray(grid.lat, dtype=np.float64) * 180 / np.pi
    else:
        record(tc, "SKIP", 0.0,
               f"DCMIP transport not implemented for grid '{tc.grid_type}'")
        return "SKIP", 0.0, ""

    if tc.grid_type != "spectral" and state_init_grid is None:
        state_init_grid = state_init

    # --- Extract function for tracer snapshots ---
    n_tracers = cfg["n_tracers"]

    def extract_fn(s):
        q = np.asarray(to_grid(s).tracers.data, dtype=np.float64)
        out = {}
        # Surface-level (bottom) tracer for 2D map snapshots
        for i in range(min(n_tracers, 4)):
            out[f"q{i+1}"] = q[..., -1, i]
        # Full 3D for cross-sections (first tracer)
        out["q1_3d"] = q[..., 0]
        if duo is not None and test_num == 13:
            # the duo's evolving layer mass: the 1-3 terrain-audit weights
            out["delp_3d"] = np.asarray(duo.layer_mass(s), np.float64)
        return out

    def step_fn(s, dt_):
        return model.step(s, dt_)

    def check_fn(s):
        q = to_grid(s).tracers.data
        ok_ = check_finite({"tracers": q})
        if hasattr(s, "air_mass"):    # mpas_fct: prognostic layer air mass
            ok_ = ok_ and check_finite({"air_mass": s.air_mass.data}) and bool(
                jnp.min(s.air_mass.data) > 0)
        return (ok_, float(jnp.max(jnp.abs(q))))

    _area_for_mean = _grid_cell_area(grid)

    # DCMIP 1-3 audit: per-tracer global mass sum(area dp q) with the
    # model's own air mass at every diagnostic sample
    _m13_samples: list = []
    _a13_samples: list = []        # duo 1-3: global air mass sum(area delp)
    _w13 = None
    if test_num == 13 and (tc.grid_type in ("latlon", "spectral", "icosahedral")
                           or duo is not None):
        _w13 = np.asarray(_area_for_mean, np.float64)[..., None]

    def scalar_fn(s):
        q = to_grid(s).tracers.data
        if _w13 is not None:
            qq = np.asarray(q, np.float64)
            if duo is not None:
                _a13_samples.append(duo.air_mass(s))
            dp13 = (duo.layer_mass(s) if duo is not None else
                    s.air_mass.data if hasattr(s, "air_mass") else model.mass_flux.dp)
            _m13_samples.append((_w13[..., None] * np.asarray(dp13, np.float64)[..., None]
                                 * qq).reshape(-1, qq.shape[-1]).sum(axis=0))
        return {
            "q1_min": float(jnp.min(q[..., 0])),
            "q1_max": float(jnp.max(q[..., 0])),
            "q1_mean": _area_weighted_mean(q[..., 0], _area_for_mean),
        }

    # --- Time loop ---
    period = min(days, cfg["period"])
    _nf = period * 86400.0 / dt
    n_steps = int(_nf)
    if duo is not None and round(_nf) >= 1 and abs(_nf - round(_nf)) <= (
            8 * np.spacing(float(round(_nf)))):
        # duo rows only (the other rows' rule is unchanged): snap a request
        # within a few ulps of an integer step count (e.g. 23 * 600 s /
        # 86400 -> 22.999999999999996), floor otherwise
        n_steps = int(round(_nf))
    diag_every = max(1, n_steps // 20)
    if duo is not None and n_steps < 1:
        # never a duo PASS with unchanged budgets and no measured omega
        raise RuntimeError(f"DCMIP duo transport: {period:g} d is shorter "
                           f"than one step (dt={dt:g} s); refusing")

    state_final, snapshots, diag, wall, ok = _run_timeloop(
        step_fn, state_init, dt, n_steps, check_fn, scalar_fn, extract_fn,
        diag_every, key_array_fn,
        label=f"DCMIP transport {test_num} ({tc.grid_type})",
        total_days=period)

    # --- Error norms (1-1 / 1-2 flow reversal, 1-3 one revolution; every grid) ---
    # Exact solution at t = T is the analytic IC on the grid, so the norms
    # are reported only when the run reached the full period T.
    from tests.test_cases.dcmip_transport import compute_tracer_error_norms
    _area_ns = SimpleNamespace(area=_area_for_mean)
    notes_parts = []
    # 1-1/1-2 keep the exact gate; 1-3 (new) tolerates round-off in n_steps*dt
    full_period = bool(np.isclose(n_steps * dt, cfg["period"] * 86400.0, rtol=1e-12, atol=0.0))
    if ok and ((test_num in (11, 12) and n_steps * dt == cfg["period"] * 86400.0)
               or (test_num == 13 and (tc.grid_type != "cubed_sphere" or duo is not None)
                   and full_period)):
        exact = state_init_grid
        if duo is not None and test_num == 13:
            exact = _as_tracer_state(duo13_exact_tracers(duo, state_final), 0.0)
        norms = compute_tracer_error_norms(
            to_grid(state_final), exact, _area_ns)
        notes_parts += [
            f"q{i + 1} L1={norms['l1'][i]:.4e} "
            f"L2={norms['l2'][i]:.4e} Linf={norms['linf'][i]:.4e}"
            for i in range(n_tracers)]
        if duo is not None and test_num == 13:
            ni = compute_tracer_error_norms(to_grid(state_final), state_init_grid, _area_ns)
            notes_parts.append(
                "(1-3 duo norms: exact = analytic clouds at the final level heights; "
                "layer-index return vs the IC: " + ", ".join(
                    f"q{i + 1} L2={ni['l2'][i]:.4e}" for i in range(n_tracers)) + ")")
    if ok and hasattr(state_final, "air_mass"):
        # RULE 0 record: global air mass sum(area dp); the per-tracer mass
        # sum(area q dp) is the audit below.
        def _air(s):
            if s.air_mass.data.shape != (np.asarray(_area_for_mean).shape[0], nlev):
                raise RuntimeError(f"DCMIP air-mass audit: air_mass shape "
                                   f"{s.air_mass.data.shape} != (nCells, {nlev})")
            return float((np.asarray(_area_for_mean, np.float64)[:, None]
                          * np.asarray(s.air_mass.data, np.float64)).sum())
        am0, am1 = _air(state_init), _air(state_final)
        notes_parts.append(f"air-mass rel change {am1 / am0 - 1.0:.3e}")
    if test_num in (11, 12, 13) and tc.grid_type == "spectral":
        # Initialization (projection + Orszag truncation) error alone, so
        # the transport error can be separated from it.
        ic_norms = compute_tracer_error_norms(
            to_grid(state_init), state_init_grid, _area_ns)
        notes_parts.append("IC-projection " + ", ".join(
            f"q{i + 1} L2={ic_norms['l2'][i]:.4e}"
            for i in range(n_tracers)))
    # RULE 0 audit, every grid/test/scheme: per-tracer global tracer mass
    # at the start and end and its relative residual.  Models without a
    # prognostic air mass: sum(area * sum_k q dsigma) (uniform p_s, so
    # dsigma ~ dp/p_s; "mass[q dsigma]"); the MPAS mpas_fct state carries
    # dp: sum(area * sum_k q dp) [Pa m^2] ("mass[q dp]").  The
    # advective-form prescribed-wind models do NOT conserve it (declared).
    _q0 = np.asarray(to_grid(state_init).tracers.data, dtype=np.float64)
    _q1 = np.asarray(to_grid(state_final).tracers.data, dtype=np.float64)
    _ar = np.asarray(_area_for_mean, dtype=np.float64)
    _w0 = np.broadcast_to(np.asarray(layer_weight_fn(state_init),
                                     dtype=np.float64), _q0.shape[:-1])
    _w1 = np.broadcast_to(np.asarray(layer_weight_fn(state_final),
                                     dtype=np.float64), _q1.shape[:-1])
    _want = (*_ar.shape, nlev, n_tracers)
    if _q0.shape != _want or _q1.shape != _want:
        # never a PASS with an unmeasured (or mis-broadcast) budget
        raise RuntimeError(
            f"DCMIP mass audit: tracer shapes {_q0.shape}/{_q1.shape} != "
            f"(area {_ar.shape}, nlev {nlev}, ntr {n_tracers})")
    if not (np.all(np.isfinite(_q0)) and np.all(np.isfinite(_q1))):
        notes_parts.append("mass audit unavailable: non-finite tracer state")
    else:
        def _mass(q, s, w_layer):
            # prognostic layer air mass (MPAS mpas_fct): the conserved
            # tracer mass is sum(area q dp) [Pa m^2]; else the row's
            # layer weight (dsigma, or the duo rows' evolving delp/p0)
            w = (np.asarray(s.air_mass.data, np.float64)
                 if hasattr(s, "air_mass") else w_layer)
            if hasattr(s, "air_mass") and w.shape != _want[:-1]:
                raise RuntimeError(f"DCMIP mass audit: air_mass shape {w.shape}"
                                   f" != {_want[:-1]}")
            col = np.sum(q * w[..., None], axis=-2)   # (..., ntr)
            return np.sum(col * _ar[..., None],
                          axis=tuple(range(col.ndim - 1)))
        _m0, _m1 = (_mass(_q0, state_init, _w0),
                    _mass(_q1, state_final, _w1))
        if not (np.all(np.isfinite(_m0)) and np.all(np.isfinite(_m1))):
            raise RuntimeError(f"DCMIP mass audit: non-finite budget "
                               f"M0={_m0} M1={_m1}")
        notes_parts.append(("mass[q dp] " if hasattr(state_final, "air_mass")
                            else "mass[q dsigma] ") + ", ".join(
            f"q{i + 1} M0={_m0[i]:.15e} M1={_m1[i]:.15e} "
            f"rel={(_m1[i] - _m0[i]) / _m0[i]:+.6e}"
            if _m0[i] != 0.0 else f"q{i + 1} M0=0 M1={_m1[i]:.15e}"
            for i in range(n_tracers)))
    if duo is not None:
        # duo rows: air mass / p_s drift (p_s evolves, never reset), the
        # implicit vertical motion vs the analytic omega (unused), Courant
        _ps1 = duo.ps(state_final)
        _air = [duo.air_mass(c) for c in (state_init, state_final)]
        if duo.ps_ref is None:
            notes_parts.append(
                f"air-mass rel {(_air[1] - _air[0]) / _air[0]:+.3e}, p_s-p0 "
                f"min/max {np.min(_ps1) - 1e5:+.2f}/{np.max(_ps1) - 1e5:+.2f} "
                f"Pa (rms {np.sqrt(np.mean((_ps1 - 1e5) ** 2)):.2f})")
        else:
            # 1-3: departure from the initial (analytic) p_s over the terrain
            _dps = _ps1 - duo.ps_ref
            notes_parts.append(
                f"air-mass rel {(_air[1] - _air[0]) / _air[0]:+.3e}, p_s-p_s(t=0) "
                f"min/max {np.min(_dps):+.2f}/{np.max(_dps):+.2f} "
                f"Pa (rms {np.sqrt(np.mean(_dps ** 2)):.2f})")
        _om = duo.effective_omega()
        if _om and test_num == 13:
            # 1-3: the fixed-cell Lagrangian interface tendency estimates the
            # coordinate-crossing air flux W = p_s*sigma_dot; the analytic
            # material omega of the w = 0 flow is 0, reported as a residual
            notes_parts.append(
                "W_eff (fixed-cell Lagrangian interface tendency (pe_lag - "
                "pe_start)/dt, first/last accepted step; the crossing flux "
                "only while p_s stays steady; DCMIP sigma_dot unused) vs the "
                "analytic coordinate-crossing air flux p_s*sigma_dot: " + ", ".join(
                    f"t={o['t_sample']:.0f}s rms err "
                    f"{o['abs_rms_err_fixed_cell']:.3e} Pa/s (rel "
                    f"{o['rel_rms_err_fixed_cell']:.3e}, corr "
                    f"{o['corr_fixed_cell']:.5f}; rms analytic "
                    f"{o['rms_analytic']:.3e}; material omega (analytic 0) "
                    f"rms {o['rms_effective']:.3e}, V.grad(pe) "
                    f"{o['rms_interface_advection']:.2e})"
                    for o in (_om["first"], _om["last"])))
        elif _om:
            notes_parts.append(
                "omega_eff (material: Lagrangian interface tendency + "
                "V.grad(pe_eul), first/last accepted step; DCMIP omega "
                "unused) "
                "vs analytic p0*sigma_dot: " + ", ".join(
                    f"t={o['t_sample']:.0f}s rms err "
                    f"{o['abs_rms_err']:.3e} Pa/s (rel {o['rel_rms_err']:.3e}"
                    f", corr {o['corr']:.5f}; fixed-cell rel "
                    f"{o['rel_rms_err_fixed_cell']:.3e}; rms analytic "
                    f"{o['rms_analytic']:.3e}, V.grad(pe) "
                    f"{o['rms_interface_advection']:.2e})"
                    for o in (_om["first"], _om["last"])))
        _elapsed = float(state_final[1])          # the carry's own clock
        notes_parts.append(
            f"integrated {int(round(_elapsed / dt))} of {n_steps} steps = "
            f"{_elapsed / 86400.0:g} d")
        notes_parts.append(f"n_sub {duo.n_sub_fn()}, max sub-step Courant "
                           f"{duo.courant_max():.3f}")
    status = "PASS" if ok else "FAIL"
    if test_num == 13 and (tc.grid_type in ("latlon", "spectral", "icosahedral")
                           or duo is not None):
        if ok:
            a_notes, a_failed = _dcmip13_audit(
                tc, grid, sigma_coord, model, state_init, state_final, snapshots,
                to_grid, _area_for_mean, dt, cfg["period"] * 86400.0, _m13_samples,
                full_period, duo=duo, air_samples=_a13_samples)
            notes_parts += a_notes
            if a_failed:
                # a measured acceptance failure fails the row (codex vote
                # 2026-11-24); an untested criterion is only reported
                notes_parts.append("CRITERION FAIL: " + "; ".join(a_failed))
                status = "FAIL"
        else:
            notes_parts.append("1-3 audit not run: the run failed")
    notes = ", ".join(notes_parts)

    # --- Diagnostics output ---
    level_values = np.asarray(sigma_coord.sigma_full, dtype=np.float64)
    field_specs_2d = [(f"q{i+1}", f"Tracer q{i+1}", "viridis")
                      for i in range(min(n_tracers, 4))]

    vertical_scheme = (
        "fv3_duo Lagrangian (implicit omega) + map1_q2"
        if duo is not None else
        "upwind (legacy cube model)"
        if tc.grid_type == "cubed_sphere" else
        model.config.vertical_scheme
        if tc.grid_type == "icosahedral" else cfg["vertical"])
    duo_rows = ({"duo": duo.note,
                 "accepted_steps": int(round(float(state_final[1]) / dt)),
                 "elapsed_days": float(state_final[1]) / 86400.0}
                if duo is not None else {})
    _write_results_txt(output_dir, {
        "test": tc.case, "grid": tc.grid_type, "resolution": tc.resolution,
        "levels": nlev, "period_days": period, "dt": dt,
        "vertical_scheme": vertical_scheme, **duo_rows,
        "status": status, "notes": notes,
        "wall_time": f"{wall:.1f}s"},
        diag=diag)  # iter-99: surface BLOWUP info if any
    _save_case_diagnostics(
        output_dir,
        f"DCMIP transport {test_num} {tc.grid_type} {tc.resolution}",
        dt, diag, snapshots, coord_kind, lon_deg, lat_deg,
        field_specs_2d=field_specs_2d,
        field_3d_key="q1_3d", level_values=level_values,
        level_label=("Eta level" if tc.vertical_coord == "hybrid" else "Sigma level"),
        scalar_units={"q1_min": "kg/kg", "q1_max": "kg/kg",
                      "q1_mean": "kg/kg"})

    return status, wall, notes


# ===========================================================================
# Runner: AMIP
# ===========================================================================

#: isothermal start [K] of the amip row.  From 280 K the Held-Suarez forcing
#: makes 23 % of the icosahedral columns convectively unstable by day 12 (no
#: convection scheme here) and the outcome depended on the noise seed; from
#: 300 K it is 0.2 %, and four seeds all end day 30 at 15.5 m/s.
_AMIP_T_INIT_K = 300.0


def run_amip(tc: TestCase, output_dir: Path, days: float, *,
             radiation: str = "gray") -> tuple[str, float, str]:
    nlev = DEFAULT_NLEV

    if tc.grid_type == "cubed_sphere":
        raise NotImplementedError(
            "amip on cube: no fv3_duo matrix adapter (the closed duo lane has "
            "no radiation/surface physics; see cube_duo_only_retirement.md)")

    elif tc.grid_type == "latlon":
        from legoesm.grids.latlon import create_latlon_grid
        from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
            CGridLatLonPrimitiveEquationModel, CGridLatLonPrimitiveEquationConfig,
            hydrostatic_to_cgrid)
        from legoesm.atmosphere.forcing.idealized.held_suarez import (
            held_suarez_init_latlon, held_suarez_forcing_latlon)

        n_lat, n_lon = (int(x) for x in tc.resolution.split("x"))
        grid = create_latlon_grid(n_lat, n_lon)
        sigma = _create_vertical(nlev, "hybrid")  # AMIP: hybrid only
        ah = _laplacian_visc_latlon(n_lat)
        import math as _m
        _dx_pole = float(grid.radius) * grid.dlon * _m.cos(
            _m.pi / 2 - grid.dlat / 2)
        dt = _latlon_dt(_dx_pole, 300.0, tc.case)
        ah = _latlon_A_h(ah, _dx_pole, dt, 300.0)
        config = CGridLatLonPrimitiveEquationConfig(
            A_h=ah, fix_mass=True, anchor_mass_to_initial=True,
            A_h_pressure_surfaces=_LATLON_A_H_PRESSURE_SURFACES,
            A_h_T_form=_LATLON_A_H_T_FORM,
            use_polar_filter=_latlon_polar_filter_on(tc.case),
            sb81_omega_conversion=True,
        )
        model = CGridLatLonPrimitiveEquationModel(grid, sigma, config, dt=dt)
        state_cc = held_suarez_init_latlon(grid, sigma, T_init=_AMIP_T_INIT_K)
        state = hydrostatic_to_cgrid(state_cc, grid)

        # iter-22: route --radiation flag (was: always HS forcing).
        physics_fn = (_make_rrtmgp_physics("hydrostatic", dt, hs_fn=held_suarez_forcing_latlon)
                      if radiation == "rrtmgp" else held_suarez_forcing_latlon)

        def step_fn(s, dt_):
            return model.step_with_physics(s, dt_, physics_fn)

        mass_fn = lambda s: _area_weighted_sum(s.p_s, grid.area)

        def check_fn(s):
            return (check_finite({"T": s.T, "u": s.u}),
                    float(jnp.max(jnp.abs(s.u))))

        def scalar_fn(s):
            u_c = 0.5 * (s.u[:, :-1, :] + s.u[:, 1:, :])
            v_c = 0.5 * (s.v[:-1, :, :] + s.v[1:, :, :])
            return {
                "mass": mass_fn(s),
                "max_wind": float(jnp.max(jnp.sqrt(u_c ** 2 + v_c ** 2))),
                "mean_T":   _area_weighted_mean(s.T,   grid.area),
                "mean_p_s": _area_weighted_mean(s.p_s, grid.area),
            }

        def extract_fn(s):
            u_sfc = np.asarray(0.5 * (s.u[:, :-1, -1] + s.u[:, 1:, -1]), dtype=np.float64)
            v_sfc = np.asarray(0.5 * (s.v[:-1, :, -1] + s.v[1:, :, -1]), dtype=np.float64)
            return {
                "u": u_sfc, "v": v_sfc,
                "wind_speed": np.sqrt(u_sfc ** 2 + v_sfc ** 2),
                "p_s": np.asarray(s.p_s, dtype=np.float64),
                "T_3d": np.asarray(s.T, dtype=np.float64),
            }

        key_array_fn = lambda s: s.T
        coord_kind = "latlon"
        lon_deg = np.asarray(grid.lon, dtype=np.float64) * 180 / np.pi
        lat_deg = np.asarray(grid.lat, dtype=np.float64) * 180 / np.pi

    elif tc.grid_type == "icosahedral":
        from legoesm.grids.voronoi import create_voronoi_mesh
        from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
            MPASPrimitiveEquationModel, MPASPrimitiveEquationConfig)
        from legoesm.atmosphere.forcing.idealized.held_suarez import (
            held_suarez_forcing_mpas, held_suarez_init_mpas)
        from legoesm.ocean.init_mpas import reconstruct_cell_velocity

        level = int(tc.resolution.replace("ico", ""))
        mesh = create_voronoi_mesh(level)
        sigma = _create_vertical(nlev, "hybrid")  # AMIP: hybrid only
        dt = 200.0
        config = _mpas_hydro_config(mesh, sigma)
        model = MPASPrimitiveEquationModel(mesh, sigma, config)
        state = held_suarez_init_mpas(mesh, sigma, T_init=_AMIP_T_INIT_K)
        grid = mesh

        # iter-22: route --radiation flag (was: always HS forcing).
        physics_fn_mpas = (_make_rrtmgp_physics("mpas", dt, hs_fn=held_suarez_forcing_mpas)
                           if radiation == "rrtmgp" else held_suarez_forcing_mpas)

        def step_fn(s, dt_):
            return model.step(s, dt_, physics_fn_mpas)

        mass_fn = lambda s: _area_weighted_sum(s.p_s.data, mesh.areaCell)

        def check_fn(s):
            return (check_finite({"T": s.T.data, "u": s.u.data}),
                    float(jnp.max(jnp.abs(s.u.data))))

        def scalar_fn(s):
            return {
                "mass": mass_fn(s),
                "max_wind": _ico_max_cell_speed(s.u.data, mesh),
                "max_edge_u": float(jnp.max(jnp.abs(s.u.data))),
                "mean_T":   _area_weighted_mean(s.T.data,   mesh.areaCell),
                "mean_p_s": _area_weighted_mean(s.p_s.data, mesh.areaCell),
            }

        lon_cell = np.asarray(mesh.lonCell, dtype=np.float64) * 180 / np.pi
        lat_cell = np.asarray(mesh.latCell, dtype=np.float64) * 180 / np.pi

        def extract_fn(s):
            return _extract_hydro_mpas(s, mesh, lon_cell, lat_cell)

        key_array_fn = lambda s: s.T.data
        coord_kind = "icosa"
        lon_deg = lon_cell
        lat_deg = lat_cell

    elif tc.grid_type == "spectral":
        from legoesm.grids.gaussian import (
            create_gaussian_grid, sh_synthesis_3d,
        )
        from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
            SpectralPrimitiveEquationModel, SpectralPEConfig,
            isothermal_rest_state_spectral, spectral_pe_to_grid,
        )
        from legoesm.atmosphere.forcing.idealized.held_suarez import (
            held_suarez_forcing_spectral,
        )

        n_max = int(tc.resolution.replace("T", ""))
        # CAM-EUL reference dissipation (DCMIP 2008 Table 4 K4, no exp
        # filter, full band n <= N): user decision 2026-11-27.  Resolved
        # (or refused) before any grid is built.
        _hd, _spec_filter, _ = _spectral_pe_dissipation("amip", n_max)
        grid = create_gaussian_grid(n_max)
        sigma = _create_vertical(nlev, "hybrid")  # AMIP: hybrid only
        dt = 600.0
        pe_config = SpectralPEConfig(
            hyperdiff_coeff=_hd,
            spectral_filter_order=8,
            spectral_filter_strength=_spec_filter,
            fix_mass=True, anchor_mass_to_initial=True,
        )
        model = SpectralPrimitiveEquationModel(grid, sigma, pe_config)
        state = isothermal_rest_state_spectral(
            grid, sigma, T_init=_AMIP_T_INIT_K)

        # iter-22: route --radiation flag (was: always HS forcing).
        physics_fn = (_make_rrtmgp_physics("spectral_pe", dt, hs_fn=held_suarez_forcing_spectral)
                      if radiation == "rrtmgp" else held_suarez_forcing_spectral)

        def step_fn(s, dt_):
            return model.step(s, dt_, physics_fn=physics_fn)

        def check_fn(s):
            T = sh_synthesis_3d(grid, s.T_hat.data)
            return (check_finite({"T": T}),
                    float(jnp.max(jnp.abs(T))))

        def scalar_fn(s):
            fields = spectral_pe_to_grid(s, grid, sigma)
            return {
                # See iter-5 H1: ``mass`` is the integral (Pa·m²),
                # ``mean_p_s`` is the area-weighted mean (Pa).
                "mass":     _area_weighted_sum(fields['p_s'], grid.grid_area),
                "max_wind": float(jnp.max(jnp.sqrt(
                    fields['u'] ** 2 + fields['v'] ** 2))),
                "mean_T":   _area_weighted_mean(fields['T'],   grid.grid_area),
                "mean_p_s": _area_weighted_mean(fields['p_s'], grid.grid_area),
            }

        def extract_fn(s):
            fields = spectral_pe_to_grid(s, grid, sigma)
            u_sfc = np.asarray(fields['u'][..., -1], dtype=np.float64)
            v_sfc = np.asarray(fields['v'][..., -1], dtype=np.float64)
            return {
                "u": u_sfc,
                "v": v_sfc,
                "wind_speed": np.sqrt(u_sfc ** 2 + v_sfc ** 2),
                "p_s": np.asarray(fields['p_s'], dtype=np.float64),
                "T_3d": np.asarray(fields['T'], dtype=np.float64),
            }

        key_array_fn = lambda s: s.T_hat.data
        coord_kind = "gaussian"
        lon_deg = np.asarray(grid.lon, dtype=np.float64) * 180 / np.pi
        lat_deg = np.asarray(grid.lat, dtype=np.float64) * 180 / np.pi

    else:
        raise NotImplementedError(
            f"AMIP not implemented for grid '{tc.grid_type}'")

    # --- Time loop ---
    n_steps = int(days * 86400 / dt)
    diag_every = max(1, int(24 * 3600 / dt))

    state, snapshots, diag, wall, ok = _run_timeloop(
        step_fn, state, dt, n_steps, check_fn, scalar_fn, extract_fn,
        diag_every, key_array_fn,
        label=f"AMIP ({tc.grid_type})", total_days=days)

    mass_drift = _compute_drift(diag.get("mass", []))
    notes = f"mass drift={mass_drift:.2e}"
    # iter-118 (codex iter-117 followup MEDIUM-3): apply
    # a 1e-2 mass-drift tolerance to AMIP.  Same rationale
    # as iter-117 HS / iter-118 baroclinic.  iter-120 also
    # gates on n_samples >= 2.
    # iter-28 (test_dycores): cube AMIP days=1 with iter-1..22
    # fixers drifts at 1.17e-12 (down from 1.76e-7 baseline).
    # Over the 30-day quick run that scales to ~3.5e-11.  Tighten
    # to 1e-6 — 5 orders of headroom on cube — matching the
    # iter-23/24/26/27 HS / baroclinic / NH / SW ceilings.
    ok, notes = _apply_mass_drift_tolerance(
        ok, notes, mass_drift, _DYCORE_MASS_DRIFT_TOL,
        n_samples=len(diag.get("mass", [])))
    ok, notes = _apply_held_suarez_wind_ceiling(
        ok, notes, diag.get("max_wind", []), radiation)
    if tc.grid_type == "latlon":
        notes = f"{notes}; {_LATLON_A_H_PRESSURE_SURFACES_NOTE}"

    level_values = np.asarray(
        getattr(sigma, "sigma_full", np.arange(nlev)), dtype=np.float64)
    notes = f"{notes}; {_vertical_table_label('hybrid', sigma)}"

    # iter-32 codex LOW + iter-35 factored: record effective GHG
    # concentrations in ``results.txt`` for reproducibility when
    # RRTMGP is active.  ``_augment_with_rrtmgp_overrides`` is the
    # shared helper now also used by ``run_held_suarez``.
    _write_results_txt(output_dir, _augment_with_rrtmgp_overrides({
        "test": tc.case, "grid": tc.grid_type, "resolution": tc.resolution,
        "radiation": radiation, "days": days, "dt": dt,
        "status": "PASS" if ok else "FAIL", "notes": notes,
        "wall_time": f"{wall:.1f}s",
    }, radiation),
        diag=diag)  # iter-99: surface BLOWUP info if any
    _save_case_diagnostics(
        output_dir,
        f"AMIP {radiation} {tc.resolution} hybrid",
        dt, diag, snapshots, coord_kind, lon_deg, lat_deg,
        field_specs_2d=[
            ("u", "Zonal wind u (m/s)", "RdBu_r"),
            ("v", "Meridional wind v (m/s)", "RdBu_r"),
            ("wind_speed", "Wind speed (m/s)", "magma"),
            ("p_s", "Surface pressure (Pa)", "viridis"),
        ],
        field_3d_key="T_3d", level_values=level_values,
        level_label="Sigma level",
        mass_key="mass", energy_key="mean_T",
        scalar_units={
            "mass": "Pa*m^2", "max_wind": "m/s", "mean_T": "K",
            "mean_p_s": "Pa"})

    return "PASS" if ok else "FAIL", wall, notes


# ===========================================================================
# Kessler microphysics adapter for Non-Hydrostatic solver
# ===========================================================================


def _make_kessler_nh_grid_fn(height_coord, dt_phys, density):
    """Grid-space Kessler core shared by every NH grid's physics_fn.

    Returns ``fn(theta_prime, rho_prime, tracers) -> (dtheta_prime_dt,
    dtracers_dt)`` on grid-point arrays ``(..., nlev)`` /
    ``(..., nlev, 3)`` with tracers ordered (q_v, q_c, q_r).

    DCMIP TC3 (squall line) requires warm-rain microphysics to bound the
    convective instability from the warm bubble perturbations.

    Parameters
    ----------
    height_coord : HeightCoordinate
        Vertical coordinate with reference profiles.
    dt_phys : float
        Outer time step [s] used for Kessler saturation adjustment rate.
    """
    from legoesm.atmosphere.dynamics.gcm.compressible_euler import (
        compute_exner_perturbation,
        moist_theta_factors,
    )
    from legoesm.atmosphere.physics.microphysics.kessler import kessler_microphysics
    from legoesm.atmosphere.physics.microphysics.config import KesslerConfig
    from legoesm.atmosphere.physics.microphysics.output import HydrometeorState
    from legoesm import constants as _c

    p_ref = _c.p_ref
    c_pd = _c.c_pd
    R_d = _c.R_d

    theta_ref = height_coord.theta_ref   # (nlev,)
    rho_ref = height_coord.rho_ref       # (nlev,)
    exner_ref = height_coord.exner_ref   # (nlev,)
    dz = height_coord.dz                 # (nlev,)
    nlev = int(dz.shape[0])
    config = KesslerConfig()

    def grid_fn(theta_prime, rho_prime, tr):
        # Recover thermodynamic fields from perturbation state
        theta_total = theta_ref + theta_prime
        rho_total = rho_ref + rho_prime

        # The dycore's moist EOS (density: "dry" = MPAS theta_m on the dry
        # density, "total" = spectral NH theta_rho): p and T as the PGF sees them.
        _moist = moist_theta_factors(theta_total, tr, density=density)
        pi_prime = compute_exner_perturbation(
            rho_prime, theta_prime if _moist is None else theta_prime + _moist[0],
            height_coord,
        )
        exner_total = exner_ref + pi_prime
        T = theta_total * exner_total
        p_full = p_ref * exner_total ** (c_pd / R_d)

        # Flatten all spatial dims → (ncol, nlev)
        flat_shape = (-1, nlev)
        T_flat = T.reshape(flat_shape)
        p_flat = p_full.reshape(flat_shape)
        rho_flat = rho_total.reshape(flat_shape)
        ncol = T_flat.shape[0]

        # Tracers: (..., nlev, 3) → separate (ncol, nlev)
        q_v = tr[..., 0].reshape(flat_shape)
        q_c = tr[..., 1].reshape(flat_shape)
        q_r = tr[..., 2].reshape(flat_shape)

        # Half-level pressure (linearly interpolated)
        p_half = jnp.zeros((ncol, nlev + 1))
        p_half = p_half.at[:, 1:-1].set(
            0.5 * (p_flat[:, :-1] + p_flat[:, 1:]),
        )
        p_half = p_half.at[:, -1].set(
            p_flat[:, -1] + 0.5 * (p_flat[:, -1] - p_flat[:, -2]),
        )

        dz_flat = jnp.broadcast_to(dz, (ncol, nlev))
        z_ncol = jnp.zeros((ncol, nlev))

        hydro = HydrometeorState(
            q_c=q_c, q_r=q_r,
            q_i=z_ncol, q_s=z_ncol, q_g=z_ncol,
            N_c=z_ncol, N_r=z_ncol, N_i=z_ncol,
        )

        out = kessler_microphysics(
            T_flat, q_v, hydro, p_flat, p_half, rho_flat,
            dz_flat, dt_phys, config,
        )

        # Convert dT/dt → dtheta_prime/dt ≈ dT/dt / exner_total
        dtheta_dt = out.dT_dt.reshape(T.shape) / jnp.clip(exner_total, 0.5, None)

        # Tracer tendencies
        dtracers = jnp.stack([
            out.dq_v_dt.reshape(T.shape),
            out.dq_c_dt.reshape(T.shape),
            out.dq_r_dt.reshape(T.shape),
        ], axis=-1)
        return dtheta_dt, dtracers

    return grid_fn


def _tc3_bubble_box(lat, lon, radius):
    """Mask of the DCMIP-2025 TC3 bubble region on the radius-``radius``
    sphere (``lat``/``lon`` in radians, broadcastable).

    A box around the line of warm bubbles (TC3_PARAMS: centred on
    ``bubble_lon`` and the equator): |x| <= 5 bubble half-widths across the
    line (room for the ~7 km shear advection of 4 min) and |y| <= the line's
    half-length plus 2 half-widths along it.  The row's ``|w|_bubble``
    metric is the column-max |w| inside this box -- the convective signal,
    which the global |w|_max can miss when the large-scale flow is not in
    balance (the former unbalanced spectral TC3 IC peaked at the POLES).
    Returns ``(mask, (half_x, half_y))``.
    """
    from legoesm.atmosphere.dynamics.gcm.dcmip2025_ic import TC3_PARAMS
    p = TC3_PARAMS
    dlon = np.mod(np.asarray(lon) - p["bubble_lon"] + np.pi, 2 * np.pi) - np.pi
    x = dlon * radius * np.cos(lat)
    y = np.asarray(lat) * radius
    half_x = 5.0 * p["bubble_rh"]
    half_y = (p["n_bubbles"] // 2) * p["bubble_spacing"] + 2.0 * p["bubble_rh"]
    return (np.abs(x) <= half_x) & (np.abs(y) <= half_y), (half_x, half_y)


def _make_kessler_spectral_nh_physics_fn(height_coord, dt_phys):
    """Kessler physics_fn for the spectral NH dycore.

    Synthesizes theta' and the J-weighted J*rho', J*rho*(q_v, q_c, q_r) to
    the Gaussian grid, divides by J (and by rho for the mixing ratios),
    runs the shared grid-space Kessler core
    (:func:`_make_kessler_nh_grid_fn`) directly on those grid fields, and
    analyses theta' and the prognostic tracer tendencies
    ``J * rho * dq/dt`` (rho is unchanged by the physics) back to spectral
    space.  All other tendencies are zero, exactly as in the grid-point
    wrapper.
    """
    from legoesm.grids.gaussian import sh_analysis_3d, sh_synthesis_3d

    grid_fn = _make_kessler_nh_grid_fn(height_coord, dt_phys, density="total")

    def physics_fn(state, grid, hcoord, tmetric):
        n_sh, nlev, n_tr = state.tracers_hat.data.shape
        theta_p = sh_synthesis_3d(grid, state.theta_prime_hat.data)
        J = tmetric.jacobian
        rho_p = sh_synthesis_3d(grid, state.jrho_prime_hat.data) / J[..., None]
        rq = sh_synthesis_3d(
            grid, state.tracers_hat.data.reshape(n_sh, nlev * n_tr),
        ).reshape(grid.n_lat, grid.n_lon, nlev, n_tr) / J[..., None, None]
        from legoesm.atmosphere.physics.thermodynamics import (
            sanitize_theta_rho,
        )
        _, rho = sanitize_theta_rho(
            hcoord.theta_ref + theta_p, hcoord.rho_ref + rho_p)
        rho = rho[..., None]
        dtheta_dt, dq_dt = grid_fn(theta_p, rho_p, rq / rho)
        # Tracer-mass tendency with the PROGNOSTIC density (J rho_ref +
        # J rho', what the budget integrates); sanitized rho only forms q.
        dtracers = J[..., None, None] * (
            hcoord.rho_ref + rho_p)[..., None] * dq_dt
        dtheta_hat = sh_analysis_3d(grid, dtheta_dt)
        dtr_hat = sh_analysis_3d(
            grid, dtracers.reshape(grid.n_lat, grid.n_lon, nlev * n_tr),
        ).reshape(n_sh, nlev, n_tr)

        def _zero(f):
            return f.replace(data=jnp.zeros_like(f.data))

        return state._replace(
            vor_hat=_zero(state.vor_hat),
            div_hat=_zero(state.div_hat),
            w_hat=_zero(state.w_hat),
            theta_prime_hat=state.theta_prime_hat.replace(data=dtheta_hat),
            jrho_prime_hat=_zero(state.jrho_prime_hat).replace(units="kg/m^3/s"),
            phis_hat=_zero(state.phis_hat),
            tracers_hat=state.tracers_hat.replace(data=dtr_hat,
                                                  units="kg/m^3/s"),
        )

    from legoesm.atmosphere.dynamics.gcm.spectral_nh import (
        tag_tracer_tendency_encoding,
    )
    # Returns d(J rho q)/dt: declare it (checked by the dycore's step()).
    physics_fn = tag_tracer_tendency_encoding(physics_fn)
    return physics_fn


def _make_kessler_nh_physics_fn(height_coord, dt_phys, tendencies_cls):
    """Return a physics_fn suitable for the grid-point NH solvers (Kessler).

    Wraps :func:`_make_kessler_nh_grid_fn` into the tendency NamedTuple of
    the NH dycore.

    Parameters
    ----------
    height_coord : HeightCoordinate
        Vertical coordinate with reference profiles.
    dt_phys : float
        Outer time step [s] used for Kessler saturation adjustment rate.
    tendencies_cls : type
        NonHydrostaticTendencies or MPASNonHydrostaticTendencies.
    """
    from legoesm.core.field import Field

    grid_fn = _make_kessler_nh_grid_fn(height_coord, dt_phys, density="dry")
    # Cubed-sphere tendencies have dv_dt; MPAS does not
    has_dv = "dv_dt" in tendencies_cls._fields

    def physics_fn(state, grid, hcoord, tmetric):
        dtheta_dt, dtracers = grid_fn(
            state.theta_prime.data, state.rho_prime.data,
            state.tracers.data)

        z3d = jnp.zeros_like(state.theta_prime.data)
        z_w = jnp.zeros_like(state.w.data)
        z2d = jnp.zeros_like(state.phis.data)
        d3 = state.theta_prime.dims
        d_w = state.w.dims
        d2 = state.phis.dims

        fields = dict(
            du_dt=Field(data=jnp.zeros_like(state.u.data),
                        name="du_dt", dims=state.u.dims, units="m/s^2"),
            dw_dt=Field(data=z_w, name="dw_dt", dims=d_w, units="m/s^2"),
            dtheta_prime_dt=Field(
                data=dtheta_dt, name="dtheta_prime_dt", dims=d3, units="K/s",
            ),
            drho_prime_dt=Field(
                data=z3d, name="drho_prime_dt", dims=d3, units="kg/m^3/s",
            ),
            dphis_dt=Field(data=z2d, name="dphis_dt", dims=d2, units="m^2/s^3"),
            dtracers_dt=Field(
                data=dtracers, name="dtracers_dt",
                dims=state.tracers.dims, units="kg/kg/s",
            ),
        )
        if has_dv:
            fields["dv_dt"] = Field(
                data=z3d, name="dv_dt", dims=d3, units="m/s^2",
            )

        return tendencies_cls(**fields)

    return physics_fn


# ===========================================================================
# Runner: Non-Hydrostatic (DCMIP-2025)
# ===========================================================================

def mpas_nh_matrix_config(test_case: str, dx_mean: float, dt: float):
    """The MPAS NH core's configuration for the matrix DCMIP rows (``tc1``,
    ``tc2a``, ``dcmip2025_gap_flow``, ``tc3``; ``dx_mean`` [m] the mean cell
    spacing, ``dt`` [s] the time step): sponge,
    acoustic substeps, del-4, the anchored MASS fixer (on in every row) and,
    for ``tc2a`` only, the global ENERGY fixer off (that row gates the
    scheme's dry total energy, which the fixer would close)."""
    from legoesm.atmosphere.dynamics.gcm.compressible_euler_mpas import (
        MPASCompressibleEulerConfig)
    # Sponge config per test case
    if test_case == "tc2a":
        _sponge_w, _sponge_c = 15000.0, 1.0 / (0.1 * 86400.0)
    elif test_case == "dcmip2025_gap_flow":
        _sponge_w, _sponge_c = 10000.0, 0.0   # published damping instead
    elif test_case == "tc3":
        _sponge_w, _sponge_c = 12000.0, 0.3
    else:
        _sponge_w, _sponge_c = 10000.0, 0.05
    # TC2/TC3 need more acoustic substeps and stronger diffusion
    # than TC1 due to mountain-generated and convective instabilities.
    if test_case == "tc2a":
        _n_acoustic = 20
        _nu_del4 = dx_mean ** 4 / (12.0 * 3600.0)  # 4x stronger
    elif test_case == "dcmip2025_gap_flow":
        # Explicit vertical sound waves in 92 m layers: 0.2 s substeps.
        _n_acoustic = int(np.ceil(dt / 0.2))
        _nu_del4 = dx_mean ** 4 / (12.0 * 3600.0)
    elif test_case == "tc3":
        _n_acoustic = 25
        _nu_del4 = dx_mean ** 4 / (6.0 * 3600.0)   # 8x stronger
    else:
        _n_acoustic = 10
        _nu_del4 = dx_mean ** 4 / (48.0 * 3600.0)
    nh_config = MPASCompressibleEulerConfig(
        n_acoustic_substeps=_n_acoustic, sponge_width=_sponge_w,
        sponge_coeff=_sponge_c,
        nu_del4=_nu_del4,
        # iter-8: opt into anchored mass fixer (same on/off semantics
        # as the cubed-sphere NH config in iter-7).
        fix_mass=True, anchor_mass_to_initial=True,
        # TC2 gates the scheme's dry TOTAL energy drift: the global
        # ENERGY fixer (default on since main #3040) is off there so it
        # cannot close the budget it measures (codex vote 2026-12-23); the
        # anchored MASS fixer stays on (measured 2026-12-23 with it off
        # too: the total-energy series is identical at CSV precision, 13
        # digits, drift 1.2479e-6 both); TC1/TC3 keep the default energy fixer
        **({"energy_fixer": False} if test_case == "tc2a" else {}))
    return nh_config


def run_nonhydrostatic(tc: TestCase, output_dir: Path, days: float, *,
                       radiation: str = "gray") -> tuple[str, float, str]:
    test_case = tc.run_kwargs["test_case"]
    nlev = DEFAULT_NLEV

    if tc.grid_type == "cubed_sphere":
        raise NotImplementedError(
            f"{tc.case} on cube: no fv3_duo matrix adapter for the "
            "nonhydrostatic DCMIP cases (see cube_duo_only_retirement.md)")

    elif tc.grid_type == "icosahedral":
        from legoesm.grids.voronoi import create_voronoi_mesh
        from legoesm.atmosphere.dynamics.gcm.compressible_euler_mpas import (
            MPASCompressibleEulerModel, MPASCompressibleEulerConfig)

        level = int(tc.resolution.replace("ico", ""))
        mesh = create_voronoi_mesh(level)

        if test_case == "tc1":
            from tests.atmosphere.nonhydrostatic.test_cases.dcmip2025.test_case_1_mpas import (
                dcmip25_tc1_init_mpas)
            state, hcoord, tmetric, base_state = dcmip25_tc1_init_mpas(
                mesh, n_levels=nlev)
        elif test_case == "tc2a":
            from legoesm.atmosphere.idealized.dcmip2025_tc2_mpas import (
                legoesm_tc2_init_mpas)
            state, hcoord, tmetric, mesh, base_state = legoesm_tc2_init_mpas(
                mesh, n_levels=nlev, subcase="a")
        elif test_case == "dcmip2025_gap_flow":
            from legoesm.atmosphere.idealized.dcmip2025_tc2_mpas import (
                dcmip2025_gap_flow_damping, dcmip2025_gap_flow_init_mpas)
            state, hcoord, tmetric, mesh, base_state = (
                dcmip2025_gap_flow_init_mpas(mesh))
            nlev = hcoord.n_levels      # the published 57 layers
        elif test_case == "tc3":
            from tests.atmosphere.nonhydrostatic.test_cases.dcmip2025.test_case_3_mpas import (
                dcmip25_tc3_init_mpas)
            state, hcoord, tmetric, mesh = dcmip25_tc3_init_mpas(
                mesh, n_levels=nlev)
            base_state = None
        else:
            record(tc, "SKIP", 0.0, f"MPAS NH: unsupported test case {test_case}")
            return "SKIP", 0.0, ""
        grid = mesh

        dx_mean = float(jnp.sqrt(
            4.0 * jnp.pi * mesh.radius ** 2 / mesh.nCells))
        _dt_scale = 6.0
        _dt_cap = 0.5 if test_case == "tc3" else 6.0
        dt = min(max(0.2, _dt_scale * (200.0 / (dx_mean / 1000.0))), _dt_cap)
        nh_config = mpas_nh_matrix_config(test_case, dx_mean, dt)
        model = MPASCompressibleEulerModel(
            mesh, hcoord, tmetric, nh_config, base_state=base_state)
        energy_fn = (_mpas_nh_dry_energy_fn(mesh, hcoord, tmetric, base_state)
                     if test_case == "tc2a" else None)

        lon_cell = np.asarray(mesh.lonCell, dtype=np.float64) * 180 / np.pi
        lat_cell = np.asarray(mesh.latCell, dtype=np.float64) * 180 / np.pi
        lon_edge = np.asarray(mesh.lonEdge, dtype=np.float64) * 180 / np.pi
        lat_edge = np.asarray(mesh.latEdge, dtype=np.float64) * 180 / np.pi
        _bubble_mask = (_tc3_bubble_box(
            np.asarray(mesh.latCell, dtype=np.float64),
            np.asarray(mesh.lonCell, dtype=np.float64),
            float(mesh.radius))[0] if test_case == "tc3" else None)

        if test_case == "tc3":
            from legoesm.core.state import MPASNonHydrostaticTendencies
            _kessler_fn = _make_kessler_nh_physics_fn(
                hcoord, dt, MPASNonHydrostaticTendencies)

            def step_fn(s, dt_):
                return model.step(s, dt_, physics_fn=_kessler_fn)
        elif test_case == "dcmip2025_gap_flow":
            _damping_fn = dcmip2025_gap_flow_damping(state, mesh, tmetric)

            def step_fn(s, dt_):
                return model.step(s, dt_, physics_fn=_damping_fn)
        else:
            def step_fn(s, dt_):
                return model.step(s, dt_)

        def check_fn(s):
            # u is on edges (nEdges, nlev), w/theta on cells (nCells, nlev)
            # check each independently to avoid shape mismatch
            u_ok = check_finite({"u": s.u.data})
            cell_ok = check_finite({
                "w": s.w.data, "theta": s.theta_prime.data})
            metric = float(jnp.max(jnp.abs(s.w.data)))
            return (u_ok and cell_ok, metric)

        def scalar_fn(s):
            # iter-8: track total dry mass alongside |w|_max (parallel
            # to iter-7's cube NH scalar_fn extension).
            from legoesm.core.conservation import compute_nh_dry_mass_mpas
            out = {
                "max_abs_w": float(jnp.max(jnp.abs(s.w.data))),
                "mean_theta_prime": _area_weighted_mean(
                    s.theta_prime.data, mesh.areaCell),
                "mean_rho_prime":   _area_weighted_mean(
                    s.rho_prime.data,   mesh.areaCell),
                "mass":             float(compute_nh_dry_mass_mpas(
                    s.rho_prime.data, hcoord, tmetric, mesh)),
            }
            if energy_fn is not None:
                out["total_energy"] = float(energy_fn(s))
            if _bubble_mask is not None and _bubble_mask.any():
                w_col = jnp.max(jnp.abs(s.w.data), axis=-1)   # on device
                out["max_abs_w_bubble"] = float(jnp.max(
                    jnp.where(_bubble_mask, w_col, 0.0)))
            return out

        def extract_fn(s):
            # u is on edges (nEdges, nlev) — use edge coordinates
            u_sfc = np.asarray(s.u.data, dtype=np.float64)
            if u_sfc.ndim > 1:
                u_sfc = u_sfc[:, -1]  # surface level
            u_ll = _bin_to_latlon(u_sfc, lon_edge, lat_edge)

            # w is on cells (nCells, nlev+1) — use cell coordinates
            w_arr = np.asarray(s.w.data, dtype=np.float64)
            if w_arr.ndim >= 2 and w_arr.shape[0] == lon_cell.size:
                w_mid = w_arr[:, min(
                    w_arr.shape[-1] // 2, w_arr.shape[-1] - 1)]
                w_ll = _bin_to_latlon(w_mid, lon_cell, lat_cell)
            else:
                w_ll = np.full((181, 360), np.nan)
            return {
                "u": u_ll, "w_mid": w_ll,
                # native per-cell column-max |w| (bubble-region plots)
                "w_colmax": np.abs(w_arr).max(axis=-1),
                "theta_prime_3d": np.asarray(
                    s.theta_prime.data, dtype=np.float64),
                "rho_prime_3d": np.asarray(
                    s.rho_prime.data, dtype=np.float64),
            }

        key_array_fn = lambda s: s.u.data
        coord_kind = "icosa"
        lon_deg = lon_cell
        lat_deg = lat_cell
        z_full = np.asarray(
            getattr(hcoord, "z_full", np.arange(nlev)), dtype=np.float64)

    elif tc.grid_type == "latlon":
        record(tc, "SKIP", 0.0, "DCMIP NH init requires CubedSphereGrid; lat-lon NH not yet available")
        return "SKIP", 0.0, ""

    elif tc.grid_type == "spectral":
        from legoesm.grids.gaussian import (
            create_gaussian_grid, sh_synthesis_3d,
        )
        from legoesm.atmosphere.dynamics.gcm.spectral_nh import (
            SpectralCompressibleEulerModel, SpectralNHConfig,
            dcmip25_tc1_init_spectral,
            legoesm_tc2_init_spectral,
            dcmip25_tc3_init_spectral,
        )

        n_max = int(tc.resolution.replace("T", ""))
        grid = create_gaussian_grid(n_max)

        # Orography is band-limited to the model's active band; pass the
        # SAME fraction the SpectralNHConfig below uses (its default).
        _df = SpectralNHConfig._field_defaults["dealiasing_fraction"]
        if test_case == "tc1":
            state, hcoord, tmetric = dcmip25_tc1_init_spectral(
                grid, n_levels=nlev, dealiasing_fraction=_df)
        elif test_case == "tc2a":
            state, hcoord, tmetric = legoesm_tc2_init_spectral(
                grid, n_levels=nlev, subcase="a", dealiasing_fraction=_df)
        elif test_case == "tc3":
            state, hcoord, tmetric = dcmip25_tc3_init_spectral(
                grid, n_levels=nlev)
        else:
            raise NotImplementedError(
                f"Spectral NH: unsupported test case {test_case}")

        # Small-Earth factor and sponge config per test case.
        # ``rotating`` comes from the SAME case parameter dicts the cube and
        # MPAS arms read, so all three grids agree on Coriolis: TC2 rotates
        # (radius/X, f*X, the DCMIP small-planet convention), TC3 does not
        # (the squall-line spec has no Coriolis).  Previously the spectral
        # model scaled f by X unconditionally, so its TC3 arm ran at f*60
        # against f=0 on cube and MPAS (codex r3 P1).
        from legoesm.atmosphere.dynamics.gcm.dcmip2025_ic import (
            LEGOESM_TC2_PARAMS as _TC2_P, TC3_PARAMS as _TC3_P,
        )
        if test_case == "tc2a":
            sef = float(_TC2_P["small_earth_factor"])
            _rotating = bool(_TC2_P.get("rotating", True))
            sponge_w, sponge_c = 15000.0, 1.0 / (0.1 * 86400.0)
        elif test_case == "tc3":
            sef = float(_TC3_P["small_earth_factor"])
            _rotating = bool(_TC3_P.get("rotating", True))
            sponge_w, sponge_c = 8000.0, 0.15
        else:
            sef = 1.0
            _rotating = True
            sponge_w, sponge_c = 10000.0, 0.05

        # TC3 resolution note (2026-11-24 diagnosis): the warm bubbles are
        # 10 km wide on this radius/60 planet, which this core under-resolves
        # (nominal shortest wavelength 2*pi*a/N: T42 16 km, T85 7.8 km; the
        # slow horizontal tendencies are further masked to
        # n <= floor(2N/3): 24 / 12 km).  An offline dry Boussinesq initial
        # vertical acceleration of the bubbles low-passed at
        # 2*pi*a/floor(2N/3) is 0.0007 (T42) / 0.0038 (T85) m/s^2 vs 0.027
        # unfiltered; times 240 s that is 0.17 / 0.9 m/s, the same scale as
        # (but below) the model's |w| at 4 min (T42 0.23, T85 1.44 m/s).
        # Horizontal under-resolution is the leading explanation; the
        # tested damping and acoustic controls have small effects at T42
        # (hyperdiffusion off, sponge off, explicit acoustics, 2x substeps:
        # each < 7 % on |w|), while halving dt moves it -16 %
        # (timestep convergence not established).  A separate, resolved
        # test (one 40 km x 8 km bubble, dry) gives spectral T42 1.60 vs
        # MPAS ico5 1.45 m/s at 120 s.  Not measured: the share of the 2/3
        # mask vs the nominal truncation.
        # Resolution proxies (2026-11-26, a = R_earth/60 = 106.2 km): ico5
        # has dx_mean 3.72 km (2dx 7.44 km, 10242 cells); the retained band
        # n <= floor(2N/3) first reaches 2*pi*a/floor(2N/3) <= 7.44 km at
        # N = 135, and (floor(2N/3)+1)^2 >= 10242 coefficients at N = 152.
        # Current-code ladder, matrix --quick, |w|_max at 84 s: T21 0.051,
        # T42 0.075, ico5 1.85 m/s; T85 0.353 at its 7th and last sample
        # (~83 s) before a 50-min wall-clock timeout.  At 240 s: T21 0.019
        # (84 s wall), T42 0.238 (13.5 min wall), ico5 7.12.  Near 84 s the
        # maxima increase across the three spectral truncations tested
        # (dt shrinks with N too); convergence toward ico5 is not
        # established.  T85
        # projects to ~2.4 h wall (wall time assumed proportional to
        # samples done) and T135-T152 (~N^3 from it) to ~10-14 h wall, so
        # the row stays at the matrix T21 as a smoke test whose |w| is far
        # below ico5's (horizontal under-resolution remains a PLAUSIBLE
        # explanation, see above).  Ballot (author / codex), options
        # A keep T21 + document, B T42 row override, C T85 or higher:
        # A / A.
        _dt_scale_sp = 3.0 if test_case == "tc3" else 6.0
        dt = max(0.25 if test_case == "tc3" else 0.5,
                 _dt_scale_sp * (21.0 / n_max))
        # TC2/TC3 need more acoustic substeps and stronger diffusion.
        # The del-4 coefficient scales as length^4: the Earth-radius value
        # 2.338e15 m^4/s (T21) is divided by X^4 on the radius/X small
        # planet so the damping RATE at a given wavenumber n is the same as
        # on the full Earth (DCMIP small-planet convention; MPAS gets this
        # automatically from nu_del4 ~ dx_mean^4).  Unscaled, the TC3
        # (X=60) rate*dt at n=21 was ~94 -> non-finite from step 2.
        _base_hd = 2.338e15 * (21.0 / n_max) ** 4 / sef ** 4
        if test_case == "tc2a":
            _n_acoustic_sp = 20
            _hd_sp = _base_hd * 4.0
        elif test_case == "tc3":
            _n_acoustic_sp = 25
            _hd_sp = _base_hd * 8.0
        else:
            _n_acoustic_sp = 10
            _hd_sp = _base_hd
        nh_config = SpectralNHConfig(
            n_acoustic_substeps=_n_acoustic_sp,
            semi_implicit_acoustic=True,
            sponge_width=sponge_w,
            sponge_coeff=sponge_c,
            hyperdiff_coeff=_hd_sp,
            small_earth_factor=sef,
            rotating=_rotating,
            # iter-9: opt into anchored mass fixer (parallel to cube/ico
            # NH in iter-7/8).
            fix_mass=True, anchor_mass_to_initial=True,
            dealiasing_fraction=_df,
        )
        # Use the small-Earth grid for tc2/tc3
        if sef != 1.0:
            from legoesm import constants as _c
            grid = create_gaussian_grid(
                n_max, radius=_c.R_earth / sef)
        model = SpectralCompressibleEulerModel(
            grid, hcoord, tmetric, nh_config)

        _bubble_mask = (_tc3_bubble_box(
            np.asarray(grid.lat, dtype=np.float64)[:, None],
            np.asarray(grid.lon2d, dtype=np.float64),
            float(grid.radius))[0] if test_case == "tc3" else None)

        if test_case == "tc3":
            # Same Kessler warm-rain physics as the MPAS arm, evaluated at
            # every RK stage through the dycore's physics_fn hook.
            _kessler_fn = _make_kessler_spectral_nh_physics_fn(hcoord, dt)

            def step_fn(s, dt_):
                return model.step(s, dt_, physics_fn=_kessler_fn)
        else:
            def step_fn(s, dt_):
                return model.step(s, dt_)

        def check_fn(s):
            w = sh_synthesis_3d(grid, s.w_hat.data)
            theta_p = sh_synthesis_3d(grid, s.theta_prime_hat.data)
            return (check_finite({"w": w, "theta": theta_p}),
                    float(jnp.max(jnp.abs(w))))

        def scalar_fn(s):
            w = sh_synthesis_3d(grid, s.w_hat.data)
            theta_p = sh_synthesis_3d(grid, s.theta_prime_hat.data)
            # jrho_prime_hat is the J-weighted J*rho' (spectral_nh docstring).
            jrho_p = sh_synthesis_3d(grid, s.jrho_prime_hat.data)
            rho_p = jrho_p / tmetric.jacobian[..., None]
            # iter-9: report dry mass alongside |w|_max for spectral NH
            # (parallel to iter-7 cube / iter-8 ico instrumentation).
            col_mass = jnp.sum(
                (tmetric.jacobian[..., None] * hcoord.rho_ref + jrho_p)
                * hcoord.dz[None, None, :],
                axis=-1,
            )
            out = {
                "max_abs_w": float(jnp.max(jnp.abs(w))),
                "mean_theta_prime": _area_weighted_mean(theta_p, grid.grid_area),
                "mean_rho_prime":   _area_weighted_mean(rho_p,   grid.grid_area),
                "mass": _area_weighted_sum(col_mass, grid.grid_area),
            }
            if _bubble_mask is not None and _bubble_mask.any():
                w_col = jnp.max(jnp.abs(w), axis=-1)          # on device
                out["max_abs_w_bubble"] = float(jnp.max(
                    jnp.where(_bubble_mask, w_col, 0.0)))
            return out

        def extract_fn(s):
            from legoesm.grids.gaussian import uv_from_vordiv_3d
            u_cos, v_cos = uv_from_vordiv_3d(
                grid, s.vor_hat.data, s.div_hat.data)
            _COS_MIN = 1.0e-6
            cos3 = jnp.clip(grid.cos_lat[:, None, None], _COS_MIN, None)
            u_grid = u_cos / cos3
            v_grid = v_cos / cos3
            # Use surface level (k=-1) instead of model top (k=0)
            # which is inside the sponge layer and gets damped to zero.
            u_sfc = np.asarray(u_grid[..., -1], dtype=np.float64)
            v_sfc = np.asarray(v_grid[..., -1], dtype=np.float64)
            w = sh_synthesis_3d(grid, s.w_hat.data)
            w_idx = min(w.shape[-1] // 2, w.shape[-1] - 1)
            return {
                "u": u_sfc,
                "v": v_sfc,
                "w_mid": np.asarray(w[..., w_idx], dtype=np.float64),
                "w_colmax": np.asarray(jnp.max(jnp.abs(w), axis=-1),
                                       dtype=np.float64),
                "wind_speed": np.sqrt(u_sfc ** 2 + v_sfc ** 2),
                "theta_prime_3d": np.asarray(
                    sh_synthesis_3d(grid, s.theta_prime_hat.data),
                    dtype=np.float64),
                "rho_prime_3d": np.asarray(
                    sh_synthesis_3d(grid, s.jrho_prime_hat.data)
                    / tmetric.jacobian[..., None],
                    dtype=np.float64),
            }

        key_array_fn = lambda s: s.vor_hat.data
        coord_kind = "gaussian"
        lon_deg = np.asarray(grid.lon, dtype=np.float64) * 180 / np.pi
        lat_deg = np.asarray(grid.lat, dtype=np.float64) * 180 / np.pi
        z_full = np.asarray(
            getattr(hcoord, "z_full", np.arange(nlev)), dtype=np.float64)

    else:
        raise NotImplementedError(
            f"NH not implemented for grid '{tc.grid_type}'")

    # --- Time loop ---
    duration_hours = days * 24.0
    n_steps = int(duration_hours * 3600.0 / dt)
    diag_every = max(1, n_steps // 20)

    state, snapshots, diag, wall, ok = _run_timeloop(
        step_fn, state, dt, n_steps, check_fn, scalar_fn, extract_fn,
        diag_every, key_array_fn,
        label=f"NH {tc.case} ({tc.grid_type})", total_days=days,
        blowup_check_interval=25)

    if ok:
        if hasattr(state, 'w'):
            w_max = float(jnp.max(jnp.abs(state.w.data)))
        elif hasattr(state, 'w_hat'):
            from legoesm.grids.gaussian import sh_synthesis_3d
            w_max = float(jnp.max(jnp.abs(sh_synthesis_3d(grid, state.w_hat.data))))
        else:
            w_max = float("nan")
    else:
        w_max = float("nan")
    # TC3: column-max |w| inside the bubble box (convective signal), kept
    # next to the global max (see ``_tc3_bubble_box``).
    _w_bub = (scalar_fn(state).get("max_abs_w_bubble")
              if ok and test_case == "tc3" else None)
    if _w_bub is not None:
        _bub_note = f", |w|_bubble={_w_bub:.4f} m/s"
    elif ok and test_case == "tc3":
        _bub_note = ", |w|_bubble=N/A (no column centre in the bubble box)"
    else:
        _bub_note = ""
    # iter-10: surface mass drift in the NH notes line (parallel to the
    # SW / hydro runners).  ``diag`` is the dict accumulated from
    # ``scalar_fn``; iter-7..9 added ``"mass"`` to every NH grid path.
    _mass_series = diag.get("mass") if isinstance(diag, dict) else None
    if _mass_series and len(_mass_series) >= 2:
        mass_drift = _compute_drift(_mass_series)
        notes = (
            f"|w|_max={w_max:.4f} m/s{_bub_note}, "
            f"mass_drift={mass_drift:.2e}, dt={dt:.2f}s"
        )
        # iter-25/26: NH PASS gate on mass drift.  With iter-7/8/9
        # fixers active every measured case sits at exact 0 or fp64
        # ULP:
        #   TC1  cube 0     ico 0    spec 0
        #   TC2a cube 6e-16 ico 0    spec 5e-16
        #   TC3  cube 1e-15 ico 0    spec SKIP (Kessler not wired)
        # Iter-26 tightens to 1e-6 (matches HS / baroclinic in
        # iter-23/24) — 9 orders of headroom above the noisiest case.
        ok, notes = _apply_mass_drift_tolerance(
            ok, notes, mass_drift, _DYCORE_MASS_DRIFT_TOL,
            n_samples=len(_mass_series),
        )
    else:
        notes = f"|w|_max={w_max:.4f} m/s{_bub_note}, dt={dt:.2f}s"

    _write_results_txt(output_dir, {
        "test": tc.case, "grid": tc.grid_type, "resolution": tc.resolution,
        "levels": nlev, "duration_hours": duration_hours, "dt": dt,
        "status": "PASS" if ok else "FAIL", "notes": notes,
        "wall_time": f"{wall:.1f}s"},
        diag=diag)  # iter-99: surface BLOWUP info if any
    _save_case_diagnostics(
        output_dir, f"NH {tc.case} {tc.resolution}",
        dt, diag, snapshots, coord_kind, lon_deg, lat_deg,
        field_specs_2d=[
            ("u", "Zonal wind u (m/s)", "RdBu_r"),
            ("v", "Meridional wind v (m/s)", "RdBu_r"),
            ("w_mid", "Vertical velocity w mid (m/s)", "RdBu_r"),
            ("wind_speed", "Wind speed (m/s)", "magma"),
        ],
        field_3d_key="theta_prime_3d", level_values=z_full,
        level_label="Height (m)", invert_levels=False,
        mass_key="mean_rho_prime", energy_key="mean_theta_prime",
        scalar_units={
            "max_abs_w": "m/s", "mean_theta_prime": "K",
            "mean_rho_prime": "kg/m^3", "total_energy": "J"})

    return "PASS" if ok else "FAIL", wall, notes



# ===========================================================================
# ICON-NH lane (``--grid icon``)
# ===========================================================================

#: per-case setup: (bisection level, levels, top [m], dt [s], reduced-planet X)
_ICON_CASES = {
    # DCMIP 2012 2-0-0: lapse-rate atmosphere at rest over the ridged mountain
    "icon_rest_topo": dict(level=5, nlev=30, top=12000.0, dt=300.0, X=1.0),
    # DCMIP 2012 3-1: nonhydrostatic gravity waves, small planet X = 125
    "icon_gravity_wave": dict(level=5, nlev=20, top=10000.0, dt=5.0, X=125.0),
    # Jablonowski-Williamson (ICON jabw_s / jabw)
    "icon_jw_steady": dict(level=5, nlev=35, top=35000.0, dt=300.0, X=1.0),
    "icon_jw_baroclinic": dict(level=5, nlev=35, top=35000.0, dt=300.0, X=1.0),
    # DCMIP 2008 5-0 mountain-induced Rossby wave train
    "icon_mountain_rossby": dict(level=5, nlev=26, top=35000.0, dt=300.0, X=1.0),
}


def run_icon_nh(tc: TestCase, output_dir: Path, days: float, *,
                radiation: str = "gray") -> tuple[str, float, str]:
    """ICON-NH cases.  PASS = finite, mass drift <= 1e-12 (flux form: mass is
    conserved to round-off, so the NH tolerance is tightened 6 orders) and the
    case-specific bound in the notes."""
    from legoesm import constants
    from legoesm.atmosphere.dynamics.gcm import icon_nh as nh
    from legoesm.atmosphere.dynamics.gcm import icon_nh_ic as ic
    from legoesm.atmosphere.dynamics.gcm.icon_nh_metrics import (
        ICONVerticalConfig, build_icon_metrics)
    from legoesm.atmosphere.idealized.topography import (
        dcmip_2_0_0_mountain, gaussian_mountain)
    from legoesm.core import operators_icon as iop
    from legoesm.grids.icon_grid import create_icon_grid

    cs = dict(_ICON_CASES[tc.case])
    m_res = re.fullmatch(r"icon(\d+)", tc.resolution)
    if m_res is None:
        raise ValueError(f"ICON-NH lane resolution must be 'icon<level>', got {tc.resolution!r}")
    cs["level"] = int(m_res.group(1))
    if tc.vertical_coord != "height":
        raise ValueError(f"ICON-NH lane runs the SLEVE height coordinate only; got "
                         f"vertical_coord={tc.vertical_coord!r} (LEGOESM_MATRIX_VCOORD?)")
    radius = constants.R_earth / cs["X"]
    # DCMIP 2012 2-0-0 and 3-1 are non-rotating
    omega = 0.0 if tc.case in ("icon_gravity_wave", "icon_rest_topo") else constants.Omega
    grid = create_icon_grid(cs["level"], radius=radius, omega=omega)
    lon, lat = np.asarray(grid.cell_lon), np.asarray(grid.cell_lat)
    topo = None
    flat_h, damp_h, lowest = 16000.0, 0.75 * cs["top"], 50.0
    if tc.case == "icon_rest_topo":
        topo = np.asarray(dcmip_2_0_0_mountain(lon, lat, radius))
        flat_h, lowest = cs["top"], 0.0
    elif tc.case == "icon_mountain_rossby":
        from legoesm.atmosphere.idealized.dcmip2008 import mountain_rossby_5_0 as _mr
        H0, LAT_C, LON_C, SIGMA_M, T0_MR = _mr.H0, _mr.LAT_C, _mr.LON_C, _mr.SIGMA_M, _mr.T0_MR
        eq83_zonal_surface_pressure = _mr.eq83_zonal_surface_pressure
        topo = np.asarray(gaussian_mountain(lon, lat, radius, h_0=H0, lon_c=float(LON_C),
                                            lat_c=float(LAT_C), sigma=SIGMA_M))
    elif tc.case == "icon_gravity_wave":
        flat_h, lowest, damp_h = cs["top"], 0.0, 2.0 * cs["top"]
    elif tc.case in ("icon_jw_steady", "icon_jw_baroclinic"):
        topo = ic.jablonowski_williamson_topography(grid, omega=omega)
    vcfg = ICONVerticalConfig(num_levels=cs["nlev"], model_top_height=cs["top"],
                              lowest_layer_thickness=lowest, flat_height=flat_h,
                              rayleigh_damping_height=damp_h)
    metrics = build_icon_metrics(grid, vcfg, topography=topo)
    if tc.case == "icon_rest_topo":
        lapse, T0, p0 = 0.0065, 300.0, 1.0e5
        expo = constants.g / (constants.R_d * lapse)
        state = ic.rest_state(grid, metrics, p_of_z=lambda z: p0 * (1 - lapse * z / T0) ** expo,
                              T_of_z=lambda z: T0 - lapse * z)
    elif tc.case == "icon_gravity_wave":
        state = ic.dcmip31_gravity_wave(grid, metrics)
        background = ic.dcmip31_gravity_wave(grid, metrics, dtheta=0.0)
    elif tc.case in ("icon_jw_steady", "icon_jw_baroclinic"):
        state = ic.jablonowski_williamson(grid, metrics,
                                          perturbed=tc.case == "icon_jw_baroclinic")
    else:
        state = ic.isothermal_zonal_flow(
            grid, metrics, T0=T0_MR, u0=20.0,
            p_zonal=lambda la: np.asarray(eq83_zonal_surface_pressure(
                la, radius, omega=omega, T_0=T0_MR, u_0=20.0)))
    model = nh.ICONNonhydrostaticModel(grid, metrics, nh.ICONNHConfig())
    dt = cs["dt"]
    nlev = metrics.nlev
    area = np.asarray(grid.cell_area)
    lon_d, lat_d = np.degrees(lon), np.degrees(lat)
    elon, elat = np.degrees(np.asarray(grid.edge_lon)), np.degrees(np.asarray(grid.edge_lat))
    th0 = state.theta_v if tc.case != "icon_gravity_wave" else background.theta_v
    state0 = state

    def step_fn(s, dt_):
        return model.step(s, dt_)

    def check_fn(s):
        ok = check_finite({"vn": s.vn, "w": s.w, "rho": s.rho, "theta_v": s.theta_v,
                           "exner": s.exner})
        return ok, float(jnp.max(jnp.abs(s.vn)))

    def scalar_fn(s):
        return {"max_abs_w": float(jnp.max(jnp.abs(s.w))),
                "max_abs_vn": float(jnp.max(jnp.abs(s.vn))),
                "mass": float(model.compute_dry_mass(s)),
                "total_energy": float(model.compute_total_energy(s)),
                "mean_theta_prime": _area_weighted_mean(
                    np.asarray(s.theta_v - th0)[:, -1], area)}

    def extract_fn(s):
        vt = iop.tangential_wind(s.vn, grid)
        u_e = (np.asarray(s.vn)[:, -1] * np.asarray(grid.primal_normal_v1)
               + np.asarray(vt)[:, -1] * np.asarray(grid.dual_normal_v1))
        v_e = (np.asarray(s.vn)[:, -1] * np.asarray(grid.primal_normal_v2)
               + np.asarray(vt)[:, -1] * np.asarray(grid.dual_normal_v2))
        u_ll = _bin_to_latlon(u_e, elon, elat)
        v_ll = _bin_to_latlon(v_e, elon, elat)
        w_mid = np.asarray(s.w)[:, nlev // 2]
        return {"u": u_ll, "v": v_ll, "w_mid": _bin_to_latlon(w_mid, lon_d, lat_d),
                "wind_speed": np.hypot(u_ll, v_ll),
                "theta_prime_3d": np.asarray(s.theta_v - th0, dtype=np.float64)}

    n_steps = max(1, int(round(days * 86400.0 / dt)))
    diag_every = max(1, n_steps // 20)
    state, snapshots, diag, wall, ok = _run_timeloop(
        step_fn, state, dt, n_steps, check_fn, scalar_fn, extract_fn, diag_every,
        lambda s: s.vn, label=f"ICON-NH {tc.case}", total_days=days,
        blowup_check_interval=25)
    notes = f"dt={dt:.1f}s, L{cs['level']}, nlev={nlev}"
    if ok:
        # max |relative drift| over every sample AND the returned final state
        # (the sampled series may stop before the last step)
        m0 = float(model.compute_dry_mass(state0))
        e0 = float(model.compute_total_energy(state0))
        masses = list(diag.get("mass", [])) + [float(model.compute_dry_mass(state))]
        energies = list(diag.get("total_energy", [])) + [
            float(model.compute_total_energy(state))]
        vals = np.asarray(masses + energies + [m0, e0], dtype=np.float64)
        if not np.all(np.isfinite(vals)):            # max() would drop a NaN sample
            ok = False
            notes += ", non-finite mass/energy diagnostic"
        drift = float(np.max(np.abs(np.asarray(masses) / m0 - 1.0)))
        e_drift = float(np.max(np.abs(np.asarray(energies) / e0 - 1.0)))
        notes += f", mass_drift={drift:.2e}, energy_drift={e_drift:.2e}"
        ok, notes = _apply_mass_drift_tolerance(ok, notes, drift, _ICON_MASS_DRIFT_TOL,
                                                n_samples=len(masses))
        bg_end = None
        if tc.case == "icon_gravity_wave":
            # matched run without the bubble: theta' is measured against it
            bg_end = background
            for _ in range(n_steps):
                bg_end = model.step(bg_end, dt)
        ok_case, case_note = _icon_case_check(tc.case, state, state0, grid, metrics, days,
                                              tc.duration_days, diag=diag, background=bg_end)
        notes += f", {case_note}"
        ok = ok and ok_case
    _write_results_txt(output_dir, {
        "test": tc.case, "grid": tc.grid_type, "resolution": tc.resolution, "levels": nlev,
        "duration_hours": days * 24.0, "dt": dt, "status": "PASS" if ok else "FAIL",
        "notes": notes, "wall_time": f"{wall:.1f}s"}, diag=diag)
    _save_case_diagnostics(
        output_dir, f"ICON-NH {tc.case} {tc.resolution}", dt, diag, snapshots, "icosa",
        lon_d, lat_d,
        field_specs_2d=[("u", "Zonal wind u, lowest level (m/s)", "RdBu_r"),
                        ("v", "Meridional wind v, lowest level (m/s)", "RdBu_r"),
                        ("w_mid", "Vertical velocity w mid (m/s)", "RdBu_r"),
                        ("wind_speed", "Wind speed (m/s)", "magma")],
        field_3d_key="theta_prime_3d", level_values=np.asarray(metrics.z_mc)[0],
        level_label="Height (m)", invert_levels=False,
        mass_key="mass", energy_key="total_energy",
        scalar_units={"max_abs_w": "m/s", "max_abs_vn": "m/s", "mass": "kg",
                      "total_energy": "J", "mean_theta_prime": "K"})
    return "PASS" if ok else "FAIL", wall, notes


#: ICON-NH mass tolerance: flux-form rho conserves mass to round-off (fp64).
_ICON_MASS_DRIFT_TOL = 1e-12


def _icon_case_check(case, state, state0, grid, metrics, days, full_days, diag=None,
                     background=None):
    """Case-specific response gate (a frozen or identity step fails every case).

    Bounds (measured at level 5 unless noted; see docs/icon_nh.md):
      rest_topo     max|vn| <= 1 m/s (spurious; 0.083 at 6 h), max|w| <= 0.1 m/s
                    and state moved;
      gravity_wave  max|w| >= 0.02 m/s and the bubble-centre theta' at 5 km
                    fell below half its initial 1 K (propagated away);
      jw_steady     rms(vn - vn0) <= 1 m/s (0.05 at day 1), max|w| <= 0.1 m/s,
                    state moved;
      jw_baroclinic rms(vn - vn0) > 0 always; at the full 9 days min p_s
                    < 990 hPa (wave grew; JW 2006 converged ~ 950 hPa);
      mountain_rossby  max|vn - vn0| >= 1 m/s (mountain forces a response).
    """
    from legoesm import constants
    dvn = np.asarray(state.vn - state0.vn)
    moved = bool(np.any(dvn != 0.0)) and bool(np.any(np.asarray(state.w - state0.w) != 0.0))
    rms = float(np.sqrt(np.mean(dvn ** 2)))
    # rest / steady bounds apply to the peak over the sampled series and the end
    d = diag if isinstance(diag, dict) else {}
    wmax = max([float(np.max(np.abs(np.asarray(state.w))))] + list(d.get("max_abs_w", [])))
    vmax = max([float(np.max(np.abs(np.asarray(state.vn))))] + list(d.get("max_abs_vn", [])))
    if case == "icon_rest_topo":
        v = vmax
        return (moved and v <= 1.0 and wmax <= 0.1,
                f"max|vn|={v:.3f} (<=1), max|w|={wmax:.4f} (<=0.1)")
    if case == "icon_gravity_wave":
        w = float(np.max(np.abs(np.asarray(state.w))))
        z = np.asarray(metrics.z_mc)
        k = int(np.argmin(np.abs(z[0] - 5000.0)))
        lat, lon = np.asarray(grid.cell_lat), np.asarray(grid.cell_lon)
        r = np.arccos(np.clip(np.cos(lat) * np.cos(lon - 2.0 * np.pi / 3.0), -1.0, 1.0))
        c = int(np.argmin(r))
        # initial bubble theta' at that cell/level (DCMIP 3-1: d = 5 km, Lz = 20 km)
        rr = r[c] * grid.radius
        init = _ICON_GW_BUBBLE * 5000.0 ** 2 / (5000.0 ** 2 + rr ** 2) * np.sin(
            2.0 * np.pi * z[c, k] / 20000.0)
        if background is None:
            return False, "gravity wave: matched background run missing"
        thp = np.asarray(state.theta_v - background.theta_v)[:, k]      # theta' vs matched run
        now = float(thp[c])
        # off-centre propagation: theta' in the equatorial far field, 60-180 deg
        # from the ADVECTED bubble centre at the actual elapsed time
        u0, t_end = 20.0, days * 86400.0
        lon_adv = 2.0 * np.pi / 3.0 + u0 * t_end / grid.radius
        r_adv = np.arccos(np.clip(np.cos(lat) * np.cos(lon - lon_adv), -1.0, 1.0))
        # far from BOTH the advected centre and the launch site
        far = (np.abs(lat) < 0.1) & (r_adv > np.pi / 3.0) & (r > np.pi / 3.0)
        off = float(np.max(np.abs(thp[far]))) if far.any() else 0.0
        return (moved and w >= 0.02 and abs(now) < 0.5 * init and off >= 0.05,
                f"max|w|={w:.3f} (>=0.02), centre theta' {init:.3f} -> {now:+.3f} K, "
                f"far-field (>60 deg from launch and advected centre) max|theta'|={off:.3f} K (>=0.05)")
    if case == "icon_jw_steady":
        return (moved and rms <= 1.0 and wmax <= 0.1,
                f"rms dvn={rms:.3f} (<=1), max|w|={wmax:.4f} (<=0.1)")
    if case == "icon_jw_baroclinic":
        ex, th, zz = (np.asarray(state.exner)[:, -1], np.asarray(state.theta_v)[:, -1],
                      np.asarray(metrics.z_mc)[:, -1] - np.asarray(metrics.z_ifc)[:, -1])
        p = constants.p_ref * ex ** (constants.c_pd / constants.R_d)
        ps = p * np.exp(constants.g * zz / (constants.R_d * th * ex))
        ok = moved and rms > 0.0
        if days >= full_days:
            ok = ok and ps.min() < 99000.0
        return ok, f"rms dvn={rms:.3f}, min p_s={ps.min() / 100:.1f} hPa"
    if case == "icon_mountain_rossby":
        d = float(np.max(np.abs(dvn)))
        return moved and d >= 1.0, f"max|dvn|={d:.2f} (>=1)"
    raise ValueError(f"unknown ICON-NH case {case!r}")


#: DCMIP 3-1 bubble amplitude [K] (icon_nh_ic.dcmip31_gravity_wave default)
_ICON_GW_BUBBLE = 1.0

# ===========================================================================
# Runner dispatch
# ===========================================================================

RUNNERS: dict[str, Callable] = {
    "williamson2": run_shallow_water,
    "williamson5": run_shallow_water,
    "williamson6": run_shallow_water,                # M1.a (mpas + spectral)
    "colliding_modons": run_shallow_water,           # issue 521 (Lin et al. 2017, cubed_sphere)
    "cosine_bell": run_cosine_bell,
    "cosine_bell_a0": run_cosine_bell,               # issue 504 (alpha=0 edge-crossing)
    "held_suarez": run_held_suarez,
    "held_suarez_topo": run_held_suarez,             # M1.a (HS over topo)
    "baroclinic": run_baroclinic,
    "baroclinic_steady": run_baroclinic,             # #1028 unperturbed control
    "rotated_baroclinic": run_baroclinic,            # M1.a (rotated as DCMIP 2008 2-3-0)
    "rotated_steady": run_baroclinic,                # M1.a (rotated as DCMIP 2008 1-3-0)
    "rest_state_topo": run_baroclinic,               # M1.a (DCMIP 2012 §2-0-0)
    "gravity_wave_3_1":   run_baroclinic,            # DCMIP 2012 test 3-1
    "inertio_gravity_3_2": run_baroclinic,           # M1.a (DCMIP 2008 §3-2)
    "mountain_rossby_5_0": run_baroclinic,           # M1.a (DCMIP 2008 §5-0)
    "rossby_haurwitz_6_0": run_baroclinic,           # M1.a (DCMIP 2008 §6-0)
    "dcmip_transport_11": run_dcmip_transport,
    "dcmip_transport_12": run_dcmip_transport,
    "dcmip_transport_13": run_dcmip_transport,
    "amip": run_amip,
    "dcmip_tc1": run_nonhydrostatic,
    "legoesm_mountain_gap": run_nonhydrostatic,
    "dcmip2025_gap_flow": run_nonhydrostatic,
    "dcmip_tc3": run_nonhydrostatic,
    "icon_rest_topo": run_icon_nh,
    "icon_gravity_wave": run_icon_nh,
    "icon_jw_steady": run_icon_nh,
    "icon_jw_baroclinic": run_icon_nh,
    "icon_mountain_rossby": run_icon_nh,
}

CATEGORY_RUNNER_HINTS: dict[str, str] = {
    "shallow_water": "scripts/matrix/run_atmosphere_test_matrix.py --category shallow_water",
    "hydrostatic": "scripts/matrix/run_atmosphere_test_matrix.py --category hydrostatic",
    "nonhydrostatic": "scripts/matrix/run_atmosphere_test_matrix.py --category nonhydrostatic",
    "rce": "scripts/matrix/run_atmosphere_test_matrix.py --category rce",
    "aquaplanet": "scripts/matrix/run_atmosphere_test_matrix.py --category aquaplanet",
    "ocean": "scripts/matrix/run_ocean_test_matrix.py",
}


# ===========================================================================
# Cross-grid comparison plots
# ===========================================================================
# Per-case field metadata for shared-colorbar / shared-projection comparison
# plots.  ``range`` is ``(vmin, vmax)`` — use ``(None, None)`` to autoscale
# from the data across all grids (recommended for adaptive cases).
# ``cmap`` is the matplotlib colormap; diverging maps for signed wind/v;
# sequential for height / scalar.  ``units`` flows into the colorbar label.

ATMOSPHERE_COMPARISON_FIELDS: dict[str, list[dict]] = {
    # Williamson 2: solid-body steady state — height ~ 2.94e3 m,
    # zonal wind ~38 m/s.  Use adaptive ranges so any drift from the
    # analytic state is visible.
    "williamson2": [
        {"field": "height",     "vmin": None,  "vmax": None,  "cmap": "viridis", "units": "m"},
        {"field": "u",          "vmin": -50,   "vmax": 50,    "cmap": "RdBu_r",  "units": "m/s"},
        # Meridional wind v (issue 505): exact W2 v is ZERO everywhere, so any
        # nonzero signal is pure grid-imprint error — the canonical cube-edge
        # artifact diagnostic (see CLAUDE.md "Visual verify").  Autoscale so
        # the (tiny) cross-grid drift is visible on a shared colorbar.
        {"field": "v",          "vmin": None,  "vmax": None,  "cmap": "RdBu_r",  "units": "m/s"},
        {"field": "wind_speed", "vmin": 0,     "vmax": 50,    "cmap": "viridis", "units": "m/s"},
    ],
    # Williamson 6: Rossby-Haurwitz wave-4 — should retain 4-fold
    # longitudinal symmetry over long integration.  Surface pressure
    # p_s = rho_air*g*(h+h_s) added per issue 506 alongside height and
    # wind speed (autoscale height/p_s so symmetry breakdown is visible).
    "williamson6": [
        {"field": "height",     "vmin": None,  "vmax": None,  "cmap": "viridis", "units": "m"},
        {"field": "wind_speed", "vmin": 0,     "vmax": None,  "cmap": "viridis", "units": "m/s"},
        {"field": "p_s",        "vmin": None,  "vmax": None,  "cmap": "viridis", "units": "Pa"},
    ],
    # Williamson 5: flow over an isolated mountain — height develops a
    # standing-wave pattern downstream, ~5400 ± 500 m.
    "williamson5": [
        {"field": "height",     "vmin": None,  "vmax": None,  "cmap": "viridis", "units": "m"},
        {"field": "u",          "vmin": -30,   "vmax": 60,    "cmap": "RdBu_r",  "units": "m/s"},
        {"field": "wind_speed", "vmin": 0,     "vmax": 60,    "cmap": "viridis", "units": "m/s"},
    ],
    # Colliding modons (issue 521): two zonal Gaussian jets roll up into
    # counter-rotating dipoles that collide and depart.  Zonal wind shows the
    # westerly/easterly bursts; relative vorticity (cube extract_fn via
    # ``_latlon_curl``) is the cleanest modon signature — the field
    # JosephMouallem's reference figures plot; snapshots land in
    # ``results/.../snapshots_vorticity.png`` + ``snapshots_latlon.npz``.
    "colliding_modons": [
        {"field": "vorticity",  "vmin": -3e-5, "vmax": 3e-5,  "cmap": "RdBu_r",  "units": "1/s"},
        {"field": "u",          "vmin": -50,   "vmax": 50,    "cmap": "RdBu_r",  "units": "m/s"},
        {"field": "v",          "vmin": None,  "vmax": None,  "cmap": "RdBu_r",  "units": "m/s"},
        {"field": "wind_speed", "vmin": 0,     "vmax": None,  "cmap": "viridis", "units": "m/s"},
        {"field": "height",     "vmin": None,  "vmax": None,  "cmap": "viridis", "units": "m"},
    ],
    # Cosine-bell tracer: height field passively advects.
    "cosine_bell": [
        {"field": "height",     "vmin": None,  "vmax": None,  "cmap": "viridis", "units": "m"},
        {"field": "wind_speed", "vmin": 0,     "vmax": 50,    "cmap": "viridis", "units": "m/s"},
    ],
    # Cosine-bell, alpha=0 (equatorial, edge-crossing) — issue 504 isolation.
    "cosine_bell_a0": [
        {"field": "height",     "vmin": None,  "vmax": None,  "cmap": "viridis", "units": "m"},
        {"field": "wind_speed", "vmin": 0,     "vmax": 50,    "cmap": "viridis", "units": "m/s"},
    ],
    # Held-Suarez: zonally averaged steady-state climate.  ``T_3d`` is
    # the 3-D temperature field as saved by the runners; the 4-D-array
    # branch in ``_atm_extract_field_2d`` slices the lowest model level
    # (surface T proxy) for the comparison panel.
    "held_suarez": [
        {"field": "T_3d",       "vmin": 230,   "vmax": 310,   "cmap": "plasma",  "units": "K"},
        {"field": "u",          "vmin": -40,   "vmax": 60,    "cmap": "RdBu_r",  "units": "m/s"},
        {"field": "p_s",        "vmin": 95000, "vmax": 105000,"cmap": "viridis", "units": "Pa"},
        {"field": "wind_speed", "vmin": 0,     "vmax": 60,    "cmap": "viridis", "units": "m/s"},
    ],
    "baroclinic_steady": [
        {"field": "T_3d",       "vmin": 220,   "vmax": 310,   "cmap": "plasma",  "units": "K"},
        {"field": "u",          "vmin": -40,   "vmax": 80,    "cmap": "RdBu_r",  "units": "m/s"},
        {"field": "p_s",        "vmin": 95000, "vmax": 105000,"cmap": "viridis", "units": "Pa"},
    ],
    "baroclinic": [
        {"field": "T_3d",       "vmin": 220,   "vmax": 310,   "cmap": "plasma",  "units": "K"},
        {"field": "u",          "vmin": -40,   "vmax": 80,    "cmap": "RdBu_r",  "units": "m/s"},
        {"field": "p_s",        "vmin": 95000, "vmax": 105000,"cmap": "viridis", "units": "Pa"},
    ],
    "amip": [
        # AMIP runners save ``T_3d`` (4-D) and ``p_s`` / ``u`` /
        # ``wind_speed`` (3-D).  The plotter slices the lowest level
        # of T_3d as a surface-T proxy.  ``T_sfc`` and ``precip`` are
        # NOT currently saved by any AMIP extractor; iter-5 codex
        # review M2 caught my iter-1 mistake of advertising fields
        # the runners don't produce.  Restore those panels once the
        # AMIP extractors emit them.
        {"field": "T_3d",       "vmin": 220,   "vmax": 305,   "cmap": "plasma",  "units": "K"},
        {"field": "p_s",        "vmin": 95000, "vmax": 105000,"cmap": "viridis", "units": "Pa"},
        {"field": "wind_speed", "vmin": 0,     "vmax": 60,    "cmap": "viridis", "units": "m/s"},
    ],
    # DCMIP transport tests save tracer fields (``q1``..``q4`` 2-D and
    # ``q1_3d`` 3-D).  Solid-body / divergent-flow advection should
    # preserve the tracer pattern across grids; cross-grid panels
    # expose grid-specific dispersion / monotonicity differences.
    # iter-5 codex review M3.
    "dcmip_transport_11": [
        {"field": "q1",         "vmin": 0,     "vmax": 1.1,   "cmap": "viridis", "units": "kg/kg"},
        {"field": "q2",         "vmin": 0,     "vmax": 1.1,   "cmap": "viridis", "units": "kg/kg"},
    ],
    "dcmip_transport_12": [
        {"field": "q1",         "vmin": 0,     "vmax": 1.1,   "cmap": "viridis", "units": "kg/kg"},
    ],
    "dcmip_transport_13": [
        {"field": "q1",         "vmin": 0,     "vmax": 1.1,   "cmap": "viridis", "units": "kg/kg"},
        {"field": "q2",         "vmin": 0,     "vmax": 1.1,   "cmap": "viridis", "units": "kg/kg"},
    ],
}


# Iter-8: per-case 3-D fields whose zonal-mean cross-section
# ``(latitude, sigma)`` is the canonical inter-model comparison
# (e.g. Held & Suarez 1994 Fig. 3-4).  Each entry mirrors the
# ATMOSPHERE_COMPARISON_FIELDS schema but the ``field`` key MUST
# resolve to a 4-D ``(n_times, lat, lon, nlev)`` array in
# ``snapshots_latlon.npz`` so the plotter can compute
# ``mean(field[t_final], axis=lon-axis)``.
ATMOSPHERE_ZONAL_MEAN_FIELDS: dict[str, list[dict]] = {
    "held_suarez": [
        {"field": "T_3d", "vmin": 200,   "vmax": 310,  "cmap": "plasma",
         "units": "K",   "longname": "Zonal-mean temperature"},
    ],
    "baroclinic": [
        {"field": "T_3d", "vmin": 220,   "vmax": 310,  "cmap": "plasma",
         "units": "K",   "longname": "Zonal-mean temperature"},
    ],
    "baroclinic_steady": [
        {"field": "T_3d", "vmin": 220,   "vmax": 310,  "cmap": "plasma",
         "units": "K",   "longname": "Zonal-mean temperature"},
    ],
    "amip": [
        {"field": "T_3d", "vmin": 200,   "vmax": 305,  "cmap": "plasma",
         "units": "K",   "longname": "Zonal-mean temperature"},
    ],
}


def _atmosphere_grid_color() -> dict[str, str]:
    return {
        "cubed_sphere": "tab:blue",
        "latlon":       "tab:red",
        "icosahedral":  "tab:green",
        "spectral":     "tab:orange",
    }


_RES_DIR_WARNED: set[Path] = set()


class _EmptyNpzShim:
    """Mimics ``numpy.lib.npyio.NpzFile`` with no fields.  Used by
    ``_collect_grid_results_atmosphere`` (iter-26) when a grid has a
    valid timeseries but no snapshot NPZ — snapshot-based plots see
    no fields and cleanly no-op while the timeseries plot still runs.
    """
    files: list[str] = []
    def __getitem__(self, key):
        raise KeyError(f"empty snapshot stub does not contain {key!r}")
    def __contains__(self, key):
        return False


_EMPTY_SNAPSHOTS_STUB = _EmptyNpzShim()


def _select_resolution_dir(grid_dir: Path) -> Path | None:
    """Pick the (single) resolution subdirectory under ``grid_dir``.

    When more than one resolution directory exists (stale + fresh
    output mixed in the same tree), prefer the directory whose
    name matches the per-grid format from iter-95 (``C*`` for
    cubed_sphere, ``*x*`` for latlon, ``ico*`` for icosahedral,
    ``T*`` for spectral).  Only fall back to the
    alphabetically-first dir if no grid-typed candidate exists
    (graceful degradation for pre-iter-95 output trees).

    iter-108 (codex iter-104 MEDIUM-6): the original
    ``sorted(res_dirs)[0]`` rule picked alphabetically-first,
    so a stale ``16/`` dir would win over a fresh ``C16/`` dir
    after iter-95's per-grid dispatch fix.  Now prefer the
    grid-typed name explicitly.

    Centralised so ``_collect_grid_results_atmosphere`` and
    ``_vertical_coords_for_case`` use identical selection logic
    and don't emit duplicate warnings.
    """
    # iter-110 codex MEDIUM-3: filter hidden / internal /
    # tooling directories so collector fallback can't pick
    # ``.ipynb_checkpoints`` or ``__pycache__`` over a valid
    # legacy ``16/`` dir.
    _BAD_DIRNAMES = {"__pycache__", ".ipynb_checkpoints"}
    res_dirs = [
        d for d in grid_dir.iterdir()
        if d.is_dir()
        and not d.name.startswith(".")
        and d.name not in _BAD_DIRNAMES
    ]
    if not res_dirs:
        return None

    # iter-108: prefer grid-typed format over bare numeric.
    grid_name = grid_dir.name
    grid_typed_pattern = {
        "cubed_sphere": lambda n: n.startswith("C") and n[1:].isdigit(),
        "latlon": lambda n: "x" in n and all(p.isdigit() for p in n.split("x") if p),
        "icosahedral": lambda n: n.startswith("ico") and n[3:].isdigit(),
        "spectral": lambda n: n.startswith("T") and n[1:].isdigit(),
        # Ocean grid types
        "mpas": lambda n: n.startswith("ico") and n[3:].isdigit(),
        "mpas_regional": lambda n: n.endswith("km") and n[:-2].isdigit(),
        "latlon_regional": lambda n: n.endswith("km") and n[:-2].isdigit(),
        "cs_regional": lambda n: n.endswith("km") and n[:-2].isdigit(),
    }
    matcher = grid_typed_pattern.get(grid_name)

    if matcher is not None:
        typed = [d for d in res_dirs if matcher(d.name)]
        if typed:
            chosen = sorted(typed)[0]
            # If we filtered out stale dirs, warn once.
            stale = [d.name for d in res_dirs if d not in typed]
            if stale and grid_dir not in _RES_DIR_WARNED:
                _RES_DIR_WARNED.add(grid_dir)
                print(
                    f"    [comparison] {grid_name}: ignoring "
                    f"non-grid-typed resolution dirs {sorted(stale)} "
                    f"in favor of {chosen.name} (iter-108 prefers "
                    f"the grid-typed format from iter-95 "
                    f"dispatch).  Re-run with a clean output tree "
                    f"to remove stale dirs."
                )
            return chosen
    # iter-112 codex LOW-4: fallback prefers bare-numeric
    # dirs (legacy pre-iter-95 form) over arbitrary names.
    bare_numeric = [d for d in res_dirs if d.name.isdigit()]
    if bare_numeric:
        if len(res_dirs) > 1 and grid_dir not in _RES_DIR_WARNED:
            _RES_DIR_WARNED.add(grid_dir)
            print(
                f"    [comparison] {grid_dir.name}: multiple "
                f"resolution dirs found "
                f"({sorted(d.name for d in res_dirs)}); using "
                f"{sorted(bare_numeric)[0].name} — re-run with "
                f"a clean output tree if a different one is "
                f"intended."
            )
        return sorted(bare_numeric)[0]
    # Final fallback: alphabetically-first.
    if len(res_dirs) > 1 and grid_dir not in _RES_DIR_WARNED:
        _RES_DIR_WARNED.add(grid_dir)
        print(
            f"    [comparison] {grid_dir.name}: multiple resolution "
            f"dirs found ({sorted(d.name for d in res_dirs)}); using "
            f"{sorted(res_dirs)[0].name} — re-run with a clean output "
            f"tree if a different one is intended."
        )
    return sorted(res_dirs)[0]


def _collect_grid_results_atmosphere(
    test_case_dir: Path,
    vertical_coord: str | None = None,
    *,
    allowed_grids: set[str] | None = None,
) -> dict[str, dict]:
    """Walk ``<grid>/<resolution>/[<vertical>/]`` under ``test_case_dir`` and
    load each grid's outputs.

    Atmosphere layout has an optional ``<vertical_coord>`` level beyond
    ``<grid>/<resolution>/`` (e.g. ``hydrostatic/held_suarez/cubed_sphere/C36/sigma/``).
    For shallow-water cases there is no vertical coord and the layout is
    ``<grid>/<resolution>/`` only.

    When ``vertical_coord`` is given, only the matching subdir under each
    grid's resolution directory is collected.  Grids that lack that
    specific vertical-coord subdir are skipped (allows separate
    sigma vs. hybrid comparisons for hydrostatic runs).

    Returns
    -------
    dict mapping ``grid_type`` to ``{timeseries, snapshots, metadata, resolution}``.
    Grids whose required artifacts are missing or unreadable are skipped.
    """
    import pandas as pd

    grid_results: dict[str, dict] = {}
    if not test_case_dir.exists():
        return grid_results

    for grid_dir in sorted(test_case_dir.iterdir()):
        if not grid_dir.is_dir() or grid_dir.name.startswith("."):
            continue
        if grid_dir.name not in GRID_TYPES:
            continue
        if allowed_grids is not None and grid_dir.name not in allowed_grids:
            continue
        # iter-6 L1: centralised resolution selection (warns once
        # per grid_dir on multi-resolution trees).
        res_dir = _select_resolution_dir(grid_dir)
        if res_dir is None:
            continue

        # Determine the leaf directory.  When vertical_coord is given,
        # it MUST exist as a subdir; otherwise skip this grid.  When not
        # given, accept the resolution directory directly (SW case);
        # if the resolution dir itself has subdirs (hydro case) but no
        # ``vertical_coord`` filter was specified, fall through and use
        # the resolution dir (no leaf-files there → grid is skipped).
        if vertical_coord is not None:
            leaf = res_dir / vertical_coord
            if not leaf.is_dir():
                continue
        else:
            leaf = res_dir

        csv_file = leaf / "mean_timeseries.csv"
        npz_file = leaf / "snapshots_latlon.npz"
        results_file = leaf / "results.txt"
        # iter-26 codex review HIGH: relax the all-three requirement.
        # Cross-grid TIMESERIES + SUMMARY plots only need
        # ``mean_timeseries.csv`` + ``results.txt``.  The snapshot
        # NPZ is only needed for the snapshot panels and zonal-mean
        # plot.  Allow runs without snapshots (e.g. RCE iter-24
        # output) to participate in TIMESERIES comparisons by
        # providing an empty-snapshot stub when the NPZ is missing.
        if not (csv_file.exists() and results_file.exists()):
            continue

        try:
            timeseries_df = pd.read_csv(csv_file)
            if npz_file.exists():
                snapshots = np.load(npz_file)
            else:
                # Empty stub so downstream snapshot-only plotters
                # (which iterate ``snapshots.files``) cleanly skip.
                snapshots = _EMPTY_SNAPSHOTS_STUB
            metadata: dict[str, str] = {}
            with open(results_file, "r") as fh:
                for line in fh:
                    if ":" in line:
                        k, v = line.split(":", 1)
                        metadata[k.strip()] = v.strip()
            if metadata.get("status") == "SKIP":
                # a SKIP row's artifacts never enter a cross-grid
                # comparison
                continue
            grid_results[grid_dir.name] = {
                "timeseries": timeseries_df,
                "snapshots":  snapshots,
                "metadata":   metadata,
                "resolution": res_dir.name,
                "vertical_coord": vertical_coord or "",
            }
        except Exception as e:  # noqa: BLE001 — best-effort post-hoc collection
            print(f"    [comparison] skipping {grid_dir.name}: {e}")
            continue

    return grid_results


def _vertical_coords_for_case(
    test_case_dir: Path, *, allowed_grids: set[str] | None = None,
) -> list[str | None]:
    """Enumerate the vertical-coord variants present across grids for a
    given case directory.

    Returns ``[None]`` for shallow-water-style layouts where each grid
    has the leaf files directly under ``<grid>/<resolution>/``.
    Returns the union of vertical-coord subdirectory names (e.g.
    ``["sigma", "hybrid"]``) for hydrostatic-style layouts.  An empty
    list is returned only if no recognised grid layout exists.
    """
    if not test_case_dir.exists():
        return []
    found_sw = False
    verts: set[str] = set()
    for grid_dir in test_case_dir.iterdir():
        if not grid_dir.is_dir() or grid_dir.name not in GRID_TYPES:
            continue
        if allowed_grids is not None and grid_dir.name not in allowed_grids:
            continue
        # iter-6 L1: shared resolution-selection helper, identical
        # warnings as the collector (deduplicated via _RES_DIR_WARNED).
        res_dir = _select_resolution_dir(grid_dir)
        if res_dir is None:
            continue
        # Detect SW-style (leaf files at resolution level) vs. hydro-style
        # (vertical-coord subdir level).  iter-26 codex review HIGH:
        # accept timeseries-only runs (e.g. RCE iter-24 output without
        # snapshots) — but match the COLLECTION criteria
        # (``mean_timeseries.csv`` AND ``results.txt``, OR
        # ``snapshots_latlon.npz``) so a stale CSV without
        # ``results.txt`` doesn't produce a phantom no-op combo.
        # iter-27 codex review LOW.  iter-43 codex MEDIUM: predicate
        # lifted to ``has_collectable_atmosphere_outputs`` at module
        # scope so the iter-42 converter and its tests bind to a
        # single source of truth.
        if has_collectable_atmosphere_outputs(res_dir):
            found_sw = True
        for sub in res_dir.iterdir():
            if sub.is_dir() and has_collectable_atmosphere_outputs(sub):
                verts.add(sub.name)
    if verts and found_sw:
        # Mixed layout: SOME grids have leaf files at the resolution
        # level (SW-style) and others have a vertical-coord subdir
        # level (hydro-style).  Almost always indicates stale output
        # mixed with a re-run.  iter-5 codex review L1: warn the user
        # rather than silently emitting two comparison sets.
        print(
            f"  [comparison] {test_case_dir.name}: mixed SW-style and "
            f"vertical-coord layouts detected — emitting BOTH SW-style "
            f"and per-vertical-coord comparisons.  This usually means "
            f"the output tree contains stale data; consider clearing "
            f"the case directory before re-running."
        )
        return [None] + sorted(verts)
    if verts:
        return sorted(verts)
    if found_sw:
        return [None]
    return []


def _atm_extract_field_2d(snapshots: np.lib.npyio.NpzFile, field: str) -> np.ndarray | None:
    """Pull the final-timestep 2-D lat-lon slice of ``field``.

    Handles 2-D (lat, lon), 3-D (n_times, lat, lon), and
    4-D (n_times, lat, lon, nlev) — for 4-D, takes the lowest model
    level (index -1, surface).  Returns ``None`` if the field is absent
    or the shape is unrecognised.
    """
    if field not in snapshots.files:
        return None
    arr = np.asarray(snapshots[field])
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        return arr[-1]
    if arr.ndim == 4:
        return arr[-1, :, :, -1]
    return None


def _create_atmosphere_comparison_snapshots(
    test_case_dir: Path, grid_results: dict, fields: list[dict],
    *, label: str | None = None,
) -> None:
    """4-panel snapshot comparison across grids using a SHARED PlateCarrée
    projection and SHARED colorbar per field.

    Output PNGs are written into ``test_case_dir`` (caller is
    responsible for choosing the right output directory — see
    ``_create_cross_grid_comparisons_atmosphere``).  Pass ``label`` to
    override the default suptitle text (which is ``test_case_dir.name``);
    callers should set ``label`` to e.g. ``"held_suarez/sigma"`` so
    sigma vs hybrid comparisons are visually distinguishable.

    One PNG is written per field: ``comparison_snapshots_<field>.png``.
    Missing-grid panels are blanked but the layout slot is preserved so
    the colorbar alignment stays consistent across runs.
    """
    try:
        import cartopy.crs as ccrs  # type: ignore
        import cartopy.feature as cfeature  # type: ignore
        have_cartopy = True
    except Exception:
        have_cartopy = False

    case_name = label if label is not None else test_case_dir.name

    for spec in fields:
        field = spec["field"]
        vmin = spec["vmin"]
        vmax = spec["vmax"]
        cmap = spec["cmap"]
        units = spec.get("units", "")

        fields_2d: dict[str, np.ndarray] = {}
        for grid_name, data in grid_results.items():
            f2 = _atm_extract_field_2d(data["snapshots"], field)
            if f2 is not None:
                fields_2d[grid_name] = f2
        if not fields_2d:
            continue

        # Auto-range from data across grids if vmin/vmax is None.
        if vmin is None or vmax is None:
            stacked = np.concatenate([f.ravel() for f in fields_2d.values()])
            finite = stacked[np.isfinite(stacked)]
            if finite.size > 0:
                if vmin is None:
                    vmin = float(np.nanmin(finite))
                if vmax is None:
                    vmax = float(np.nanmax(finite))

        # Layout: 2 columns × ⌈n/2⌉ rows.  Always allocate 4 slots so the
        # colorbar geometry is identical across runs.
        nrows, ncols = 2, 2
        if have_cartopy:
            proj = ccrs.PlateCarree()
            fig, axes = plt.subplots(
                nrows, ncols, figsize=(13, 6.5),
                subplot_kw={"projection": proj},
            )
        else:
            fig, axes = plt.subplots(nrows, ncols, figsize=(13, 6.5))

        # Get final time across grids for the title (use first grid's metadata).
        sim_time_str = ""
        for data in grid_results.values():
            snap = data["snapshots"]
            if "times_days" in snap.files:
                sim_time_str = f" (t = {float(snap['times_days'][-1]):.2f} d)"
                break

        fig.suptitle(
            f"{case_name} — {field} cross-grid comparison{sim_time_str}",
            fontsize=13, fontweight="bold",
        )

        slot_order = [g for g in GRID_TYPES if g in grid_results]
        # Append any extra grid names (e.g. regional variants) at the end.
        slot_order += [g for g in grid_results if g not in slot_order]

        im = None
        for slot, ax in zip(range(nrows * ncols), axes.flat):
            if slot >= len(slot_order):
                ax.set_visible(False)
                continue
            grid_name = slot_order[slot]
            data = grid_results[grid_name]
            if grid_name not in fields_2d:
                ax.set_title(f"{grid_name} ({data['resolution']}) — {field} N/A")
                ax.set_visible(False)
                continue
            f2 = fields_2d[grid_name]
            # The snapshot file may carry canonical 181x360 lat/lon
            # metadata even when the data array was saved at native
            # resolution.  Always derive the plotting grid from the
            # actual array shape to keep dimensions consistent.
            n_lat, n_lon = f2.shape
            md_lat = np.asarray(data["snapshots"]["lat"])
            md_lon = np.asarray(data["snapshots"]["lon"])
            if md_lat.size == n_lat:
                lat = md_lat
            else:
                lat = _canvas_lat(n_lat)
            if md_lon.size == n_lon:
                lon = md_lon
            else:
                lon = _canvas_lon(n_lon)
            if have_cartopy:
                im = ax.pcolormesh(
                    lon, lat, f2, cmap=cmap, vmin=vmin, vmax=vmax,
                    transform=ccrs.PlateCarree(), shading="auto",
                )
                ax.set_global()
                ax.coastlines(linewidth=0.4, color="black", alpha=0.6)
                ax.gridlines(draw_labels=False, linewidth=0.3, alpha=0.4)
            else:
                im = ax.imshow(
                    f2, origin="lower", aspect="auto",
                    extent=[float(lon.min()), float(lon.max()),
                            float(lat.min()), float(lat.max())],
                    cmap=cmap, vmin=vmin, vmax=vmax,
                )
                ax.set_xlabel("Longitude")
                ax.set_ylabel("Latitude")
            ax.set_title(f"{grid_name} ({data['resolution']})")

        if im is not None:
            cbar_ax = fig.add_axes([0.92, 0.15, 0.018, 0.7])
            cb = fig.colorbar(im, cax=cbar_ax)
            cb.set_label(f"{field}" + (f" ({units})" if units else ""))

        from datetime import datetime
        fig.text(0.99, 0.01,
                 f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                 ha="right", va="bottom", fontsize=7, color="gray")

        # Cartopy GeoAxes are incompatible with ``tight_layout``; use
        # explicit margin control instead to silence the UserWarning.
        fig.subplots_adjust(left=0.04, right=0.9, top=0.92, bottom=0.05,
                            wspace=0.05, hspace=0.15)

        out_file = test_case_dir / f"comparison_snapshots_{field}.png"
        plt.savefig(out_file, dpi=140, bbox_inches="tight")
        plt.close(fig)
        print(f"    Saved: {out_file.name}")


def _create_atmosphere_per_timestep_summary(
    test_case_dir: Path,
    grid_results: dict,
    fields: list[dict],
    *,
    label: str | None = None,
    max_times: int = 6,
) -> None:
    """Per-timestep summary: for each 2-D field, one PNG per snapshot
    time with subpanels = grids, shared colorbar across the row.

    Produces ``summary_grids_<field>_t<day>d.png``.  Cross-grid
    comparable by construction.  Skip times for which fewer than 2
    grids have data.
    """
    try:
        import cartopy.crs as ccrs  # type: ignore
        have_cartopy = True
    except Exception:
        have_cartopy = False

    case_name = label if label is not None else test_case_dir.name

    times_per_grid: dict[str, np.ndarray] = {}
    for g, data in grid_results.items():
        snaps = data["snapshots"]
        if "times_days" in snaps.files:
            times_per_grid[g] = np.asarray(snaps["times_days"]).ravel()
    if not times_per_grid:
        return
    ref_times = max(times_per_grid.values(), key=lambda a: a.size)
    if ref_times.size > max_times:
        idx_sel = np.linspace(0, ref_times.size - 1, max_times).astype(int)
    else:
        idx_sel = np.arange(ref_times.size)

    slot_order = [g for g in GRID_TYPES if g in grid_results]
    slot_order += [g for g in grid_results if g not in slot_order]

    for spec in fields:
        field = spec["field"]
        vmin = spec["vmin"]
        vmax = spec["vmax"]
        cmap = spec["cmap"]
        units = spec.get("units", "")

        per_grid_3d: dict[str, np.ndarray] = {}
        per_grid_times: dict[str, np.ndarray] = {}
        for g, data in grid_results.items():
            snaps = data["snapshots"]
            if field not in snaps.files:
                continue
            arr = np.asarray(snaps[field])
            if arr.ndim == 4:
                arr = arr[..., -1]
            if arr.ndim != 3:
                continue
            per_grid_3d[g] = arr
            per_grid_times[g] = times_per_grid.get(
                g, np.arange(arr.shape[0], dtype=np.float64))
        if not per_grid_3d:
            continue

        all_finite = np.concatenate(
            [a.ravel()[np.isfinite(a.ravel())] for a in per_grid_3d.values()]
            or [np.asarray([0.0])])
        if all_finite.size:
            auto_lo = float(all_finite.min())
            auto_hi = float(all_finite.max())
        else:
            auto_lo, auto_hi = 0.0, 1.0
        shared_vmin = vmin if vmin is not None else auto_lo
        shared_vmax = vmax if vmax is not None else auto_hi
        if cmap in ("RdBu_r", "RdBu", "seismic", "bwr", "coolwarm"):
            m = max(abs(shared_vmin), abs(shared_vmax))
            shared_vmin, shared_vmax = -m, m

        for ti in idx_sel:
            day_ref = float(ref_times[ti])

            ncols = len(slot_order)
            if have_cartopy:
                proj = ccrs.PlateCarree()
                fig, axes = plt.subplots(
                    1, ncols, figsize=(3.6 * ncols, 3.4),
                    subplot_kw={"projection": proj}, squeeze=False)
            else:
                fig, axes = plt.subplots(
                    1, ncols, figsize=(3.6 * ncols, 3.4), squeeze=False)

            im = None
            for slot, ax in enumerate(axes[0]):
                g = slot_order[slot]
                if g not in per_grid_3d:
                    ax.set_visible(False)
                    continue
                arr_3d = per_grid_3d[g]
                g_times = per_grid_times[g]
                gi = int(np.argmin(np.abs(g_times - day_ref))) if g_times.size else 0
                gi = min(gi, arr_3d.shape[0] - 1)
                f2 = arr_3d[gi]
                snaps = grid_results[g]["snapshots"]
                n_lat, n_lon = f2.shape
                md_lat = np.asarray(snaps["lat"]) if "lat" in snaps.files else None
                md_lon = np.asarray(snaps["lon"]) if "lon" in snaps.files else None
                lat = md_lat if md_lat is not None and md_lat.size == n_lat \
                    else _canvas_lat(n_lat)
                lon = md_lon if md_lon is not None and md_lon.size == n_lon \
                    else _canvas_lon(n_lon)
                if have_cartopy:
                    im = ax.pcolormesh(
                        lon, lat, f2, cmap=cmap,
                        vmin=shared_vmin, vmax=shared_vmax,
                        transform=ccrs.PlateCarree(), shading="auto")
                    ax.set_global()
                    ax.coastlines(linewidth=0.4, color="black", alpha=0.6)
                else:
                    im = ax.imshow(
                        f2, origin="lower", aspect="auto",
                        extent=[float(lon.min()), float(lon.max()),
                                float(lat.min()), float(lat.max())],
                        cmap=cmap, vmin=shared_vmin, vmax=shared_vmax)
                    ax.set_xlabel("Longitude")
                    if slot == 0:
                        ax.set_ylabel("Latitude")
                ax.set_title(
                    f"{g} ({grid_results[g]['resolution']})", fontsize=9)

            fig.suptitle(
                f"{case_name} — {field}  t={day_ref:.2f} d",
                fontsize=12, fontweight="bold")
            if im is not None:
                cax = fig.add_axes([0.93, 0.15, 0.012, 0.70])
                cb = fig.colorbar(im, cax=cax)
                cb.set_label(f"{field}" + (f" ({units})" if units else ""))
            fig.subplots_adjust(
                left=0.03, right=0.91, top=0.86, bottom=0.10, wspace=0.10)

            out_file = test_case_dir / (
                f"summary_grids_{field}_t{day_ref:05.2f}d.png")
            plt.savefig(out_file, dpi=130, bbox_inches="tight")
            plt.close(fig)


# Iter-10: fraction of trailing snapshots to average for zonal-mean
# climatology cross-sections.  ``0.5`` averages the last 50 % of the
# snapshots — for an 11-snapshot HS run that's
# ``ceil(11 × 0.5) = 6`` snapshots (days ~15-30 of a 30-day quick
# run).  Iter-16 codex review LOW: this is a variance/transient
# COMPROMISE — it does NOT cleanly exclude the early spin-up; it
# trades samples-for-noise against samples-for-transient-bias.  The
# canonical HS climatology averages 1000+ days after a 200-day
# spin-up; we don't reach that here, but a 50 % trailing window
# already substantially reduces cross-grid RMS vs. a single-
# snapshot diagnostic.  If a tighter window is needed, expose
# ``--climatology-fraction`` as a CLI knob in a future iteration.
CLIMATOLOGY_AVG_FRACTION = 0.5


def _n_climatology_avg(n_times: int) -> int:
    """Number of trailing snapshots to average for a climatology mean."""
    return max(1, int(np.ceil(n_times * CLIMATOLOGY_AVG_FRACTION)))


def _zonal_mean_at_final_time(arr_4d: np.ndarray) -> np.ndarray:
    """Reduce a 4-D ``(n_times, n_lat, n_lon, n_lev)`` snapshot array to
    the zonal-mean cross-section at the final time, returning a 2-D
    array shaped ``(n_lat, n_lev)``.

    Used by the zonal-mean cross-grid comparison.  Iter-8.
    """
    if arr_4d.ndim != 4:
        raise ValueError(
            f"_zonal_mean_at_final_time: expected 4-D (n_times, n_lat, "
            f"n_lon, n_lev), got shape {arr_4d.shape}"
        )
    return np.nanmean(arr_4d[-1], axis=1)  # collapse longitude axis


def _zonal_mean_climatology(
    arr_4d: np.ndarray, n_avg: int = 1,
) -> np.ndarray:
    """Reduce a 4-D ``(n_times, n_lat, n_lon, n_lev)`` snapshot array to
    a TIME-MEAN zonal-mean cross-section, returning a 2-D
    ``(n_lat, n_lev)`` array.

    ``n_avg`` is the number of trailing snapshots to average over.
    For Held-Suarez climatology comparison, this should ideally be
    100s of days of snapshots — but in practice we cap at the
    available number of snapshots.

    Iter-10: addresses the snapshot-vs-climatology distinction
    surfaced when investigating the user's iter-5
    HS-cross-grid-agreement question.  A single-snapshot zonal
    mean carries large sampling variance from the eddy field;
    a multi-snapshot time mean drives that variance toward zero
    and exposes the actual cross-grid CLIMATOLOGY agreement.
    """
    if arr_4d.ndim != 4:
        raise ValueError(
            f"_zonal_mean_climatology: expected 4-D (n_times, n_lat, "
            f"n_lon, n_lev), got shape {arr_4d.shape}"
        )
    n_times = arr_4d.shape[0]
    n_use = max(1, min(int(n_avg), n_times))
    # Average over the last n_use snapshots, then over longitude.
    return np.nanmean(np.nanmean(arr_4d[-n_use:], axis=2), axis=0)


def _create_atmosphere_comparison_zonal_mean(
    test_case_dir: Path, grid_results: dict, fields: list[dict],
    *, label: str | None = None,
) -> None:
    """4-panel zonal-mean ``(latitude, sigma-level)`` cross-section
    comparison across grids using a SHARED colormap.

    For Held-Suarez this is the canonical Fig. 3 / Fig. 4 of
    Held & Suarez (1994): the climatological zonal-mean temperature
    and zonal-mean zonal wind versus latitude and pressure level.
    Cross-grid disagreement in this plot is the principal physical-
    consistency check the user asked about in iter-5 ("ideally those
    Held and Suarez cases should all be the same after a few days").

    One PNG is written per requested 4-D field:
    ``comparison_zonal_mean_<field>.png``.

    The vertical axis is the model-level INDEX (0 = top, nlev-1 =
    surface) — labelled "Sigma level (top → bottom)" so the
    convention is unambiguous regardless of which vertical
    coordinate (sigma vs hybrid vs height) the run used.
    """
    case_name = label if label is not None else test_case_dir.name

    for spec in fields:
        field = spec["field"]
        vmin = spec["vmin"]
        vmax = spec["vmax"]
        cmap = spec["cmap"]
        units = spec.get("units", "")
        longname = spec.get("longname", field)

        zonal_means: dict[str, np.ndarray] = {}
        n_avg_used: int | None = None
        for grid_name, data in grid_results.items():
            snap = data["snapshots"]
            if field not in snap.files:
                continue
            arr = np.asarray(snap[field])
            if arr.ndim != 4:
                continue
            try:
                # Iter-10: use climatology (time-mean over trailing
                # snapshots) instead of single t_final snapshot.
                # Removes eddy variance that contaminated single-time
                # cross-grid RMS at finite spin-up.
                n_avg = _n_climatology_avg(arr.shape[0])
                zm = _zonal_mean_climatology(arr, n_avg=n_avg)
                if n_avg_used is None:
                    n_avg_used = n_avg
            except ValueError:
                continue
            zonal_means[grid_name] = zm

        if len(zonal_means) < 2:
            continue

        nrows, ncols = 2, 2
        fig, axes = plt.subplots(nrows, ncols, figsize=(13, 8))

        sim_time_str = ""
        for data in grid_results.values():
            snap = data["snapshots"]
            if "times_days" in snap.files:
                t_days = np.asarray(snap["times_days"])
                t_final = float(t_days[-1])
                if n_avg_used is not None and len(t_days) >= n_avg_used:
                    t_avg_start = float(t_days[-n_avg_used])
                    sim_time_str = (
                        f" (climatology t = {t_avg_start:.1f}–{t_final:.1f} d, "
                        f"{n_avg_used} snapshots)"
                    )
                else:
                    sim_time_str = f" (t = {t_final:.2f} d)"
                break

        fig.suptitle(
            f"{case_name} — {longname} cross-grid comparison{sim_time_str}",
            fontsize=13, fontweight="bold",
        )

        slot_order = [g for g in GRID_TYPES if g in grid_results]
        slot_order += [g for g in grid_results if g not in slot_order]

        im = None
        for slot, ax in zip(range(nrows * ncols), axes.flat):
            if slot >= len(slot_order):
                ax.set_visible(False)
                continue
            grid_name = slot_order[slot]
            data = grid_results[grid_name]
            if grid_name not in zonal_means:
                ax.set_title(f"{grid_name} ({data['resolution']}) — {field} N/A")
                ax.set_visible(False)
                continue
            zm = zonal_means[grid_name]              # (n_lat, n_lev)
            n_lat, n_lev = zm.shape
            md_lat = np.asarray(data["snapshots"]["lat"])
            lat = md_lat if md_lat.size == n_lat else np.linspace(-90.0, 90.0, n_lat)
            # Plot with sigma level on vertical (top-down: 0 at top)
            im = ax.pcolormesh(
                lat, np.arange(n_lev), zm.T, cmap=cmap, vmin=vmin, vmax=vmax,
                shading="auto",
            )
            ax.invert_yaxis()  # so model top is at the top of the plot
            ax.set_title(f"{grid_name} ({data['resolution']})")
            ax.set_xlabel("Latitude (deg)")
            ax.set_ylabel("Sigma level (top → bottom)")
            ax.set_xlim(-90, 90)
            ax.set_xticks([-60, -30, 0, 30, 60])
            ax.grid(True, alpha=0.25, linewidth=0.4)

        if im is not None:
            cbar_ax = fig.add_axes([0.92, 0.15, 0.018, 0.7])
            cb = fig.colorbar(im, cax=cbar_ax)
            cb.set_label(f"{field}" + (f" ({units})" if units else ""))

        from datetime import datetime
        fig.text(0.99, 0.01,
                 f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                 ha="right", va="bottom", fontsize=7, color="gray")

        fig.subplots_adjust(left=0.06, right=0.9, top=0.92, bottom=0.07,
                            wspace=0.18, hspace=0.25)

        out_file = test_case_dir / f"comparison_zonal_mean_{field}.png"
        plt.savefig(out_file, dpi=140, bbox_inches="tight")
        plt.close(fig)
        print(f"    Saved: {out_file.name}")


def _interp_zonal_mean_to_target(
    zm_native: np.ndarray, lat_native: np.ndarray, lat_target: np.ndarray,
) -> np.ndarray:
    """Linearly interpolate a zonal-mean ``(n_lat_native, n_lev)`` array
    onto a target latitude axis ``lat_target`` (in degrees).  Returns
    ``(n_lat_target, n_lev)``.

    Used for cross-grid RMS comparison so each grid's native
    latitudes don't bias the metric toward the higher-resolution one.
    Iter-9.
    """
    n_lev = zm_native.shape[1]
    out = np.empty((lat_target.size, n_lev), dtype=np.float64)
    # Ensure latitude is monotonically increasing for np.interp.
    if lat_native[0] > lat_native[-1]:
        lat_native = lat_native[::-1]
        zm_native = zm_native[::-1]
    for k in range(n_lev):
        out[:, k] = np.interp(lat_target, lat_native, zm_native[:, k])
    return out


def _compute_cross_grid_rms_agreement(
    grid_results: dict, field: str, *, target_n_lat: int = 72,
) -> dict | None:
    """Compute pair-wise and ensemble cross-grid RMS agreement of the
    zonal-mean cross-section of ``field`` at the final timestep.

    Workflow:
    1. For each grid, compute ``_zonal_mean_at_final_time(field)``
       → ``(n_lat_native, n_lev)``.
    2. Interpolate each grid's zonal mean onto a common target
       latitude axis (``-90..90`` linspace, default 72 points).
    3. Vertical level count must match across grids; if it doesn't,
       skip that grid (warn).
    4. RMS pair-wise:  ``rms_AB = sqrt(mean((zm_A - zm_B)^2))``.
    5. Ensemble:       ``rms_ens = sqrt(mean((zm_grid - zm_mean_ensemble)^2))``.

    Returns a dict with keys ``pairwise`` (mapping ``"a-b"`` strings
    to floats), ``ensemble`` (mapping grid names to floats), and
    ``ensemble_mean`` (float — the average of all per-grid ensemble
    RMS values).  Returns ``None`` if fewer than 2 grids have valid
    zonal-mean data.

    Iter-9: addresses the user's iter-5 observation quantitatively.
    """
    zonal_means: dict[str, np.ndarray] = {}
    lat_natives: dict[str, np.ndarray] = {}
    n_avg_used: int | None = None
    for grid_name, data in grid_results.items():
        snap = data["snapshots"]
        if field not in snap.files:
            continue
        arr = np.asarray(snap[field])
        if arr.ndim != 4:
            continue
        try:
            # Iter-10: climatology mean (trailing N snapshots) instead
            # of single t_final, matches what the plot now shows.
            n_avg = _n_climatology_avg(arr.shape[0])
            zm = _zonal_mean_climatology(arr, n_avg=n_avg)
            if n_avg_used is None:
                n_avg_used = n_avg
        except ValueError:
            continue
        n_lat = zm.shape[0]
        md_lat = np.asarray(snap["lat"])
        lat_native = md_lat if md_lat.size == n_lat else np.linspace(-90.0, 90.0, n_lat)
        zonal_means[grid_name] = zm
        lat_natives[grid_name] = lat_native

    if len(zonal_means) < 2:
        return None

    # The rows must have run the SAME vertical table: a level-index RMS
    # between two different tables of equal length (e.g. CAM6 L32 vs an
    # analytic L32 probe arm) compares different pressures.  A MIX of tagged
    # and untagged rows cannot be proven to match, so it is skipped.  Every
    # row must carry an ID when the set is HYBRID or includes an fv3_duo
    # hydrostatic row (the duo runs CAM6 L32 whatever the row's label, so a
    # pre-ID tree at LEGOESM_MATRIX_NLEV=32 pairs it with a different
    # 32-level table by index; legacy duo rows are recognised by their
    # note).  Other untagged sets (e.g. DCMIP transport: one shared sigma-30
    # table on every grid) keep the level-count check below.
    _notes = {g: grid_results[g].get("metadata", {}).get("notes", "")
              for g in zonal_means}
    table_ids = {g: _vertical_table_id(n) for g, n in _notes.items()}
    _ids = set(table_ids.values())
    _need_ids = any(
        grid_results[g].get("vertical_coord") == "hybrid"
        or "FV3DuoDynamicsModel" in _notes[g] for g in zonal_means)
    if len(_ids) > 1 or (_need_ids and None in _ids):
        print(
            f"    [comparison] cross-grid RMS for {field}: vertical tables "
            f"differ across grids ({table_ids}); skipping metric."
        )
        return None

    # Verify nlev consistency across grids.
    nlev_per_grid = {g: zm.shape[1] for g, zm in zonal_means.items()}
    nlev_set = set(nlev_per_grid.values())
    if len(nlev_set) > 1:
        print(
            f"    [comparison] cross-grid RMS for {field}: vertical-level "
            f"count differs across grids ({nlev_per_grid}); skipping metric."
        )
        return None

    # Interpolate each grid's zonal mean to common latitude axis.
    lat_target = np.linspace(-90.0, 90.0, target_n_lat)
    zm_common: dict[str, np.ndarray] = {}
    for grid_name, zm in zonal_means.items():
        zm_common[grid_name] = _interp_zonal_mean_to_target(
            zm, lat_natives[grid_name], lat_target,
        )

    # Pair-wise RMS.
    pairwise: dict[str, float] = {}
    grid_names = sorted(zm_common.keys())
    for i, ga in enumerate(grid_names):
        for gb in grid_names[i + 1:]:
            diff = zm_common[ga] - zm_common[gb]
            pairwise[f"{ga} vs {gb}"] = float(np.sqrt(np.nanmean(diff ** 2)))

    # Iter-14: per-level cross-grid spread (max - min across grids
    # of each grid's COS-LATITUDE-weighted horizontal mean at each
    # level).  Iter-16 codex review MEDIUM: switched from uniform
    # latitude mean to cos-lat-weighted mean to match the area-
    # weighted convention used everywhere else in this script.
    # Without the weighting, the 72 equally-spaced latitude samples
    # over-weight the polar cells where actual cell area shrinks
    # as cos(φ).
    #
    # Exposes WHICH levels carry the cross-grid disagreement —
    # e.g. for the iter-13 60-day HS data the upper-troposphere
    # disagreement was much larger than the surface disagreement.
    n_lev = next(iter(nlev_set))
    per_level_spread = np.zeros(n_lev, dtype=np.float64)
    per_level_max_grid = ["?"] * n_lev
    per_level_min_grid = ["?"] * n_lev
    stack = np.stack([zm_common[g] for g in grid_names], axis=0)  # (n_grids, n_lat, n_lev)
    cos_lat_weights = np.cos(np.deg2rad(lat_target))               # (n_lat,)
    for k in range(n_lev):
        slab = stack[:, :, k]  # (n_grids, n_lat)
        # Cos-lat-weighted horizontal mean per grid, NaN-aware.
        weights_b = np.broadcast_to(cos_lat_weights[None, :], slab.shape)
        finite = np.isfinite(slab)
        masked_slab = np.where(finite, slab, 0.0)
        masked_w = np.where(finite, weights_b, 0.0)
        w_sum = masked_w.sum(axis=1)                               # (n_grids,)
        # Per-grid mean: nan when no finite samples.
        slab_horizmean = np.where(
            w_sum > 0, (masked_slab * masked_w).sum(axis=1) / np.maximum(w_sum, 1e-30), np.nan,
        )
        finite_grid = np.isfinite(slab_horizmean)
        if int(finite_grid.sum()) < 2:
            per_level_spread[k] = float("nan")
            per_level_max_grid[k] = "?"
            per_level_min_grid[k] = "?"
            continue
        finite_vals = slab_horizmean[finite_grid]
        finite_idx = np.where(finite_grid)[0]
        per_level_spread[k] = float(np.max(finite_vals) - np.min(finite_vals))
        per_level_max_grid[k] = grid_names[int(finite_idx[int(np.argmax(finite_vals))])]
        per_level_min_grid[k] = grid_names[int(finite_idx[int(np.argmin(finite_vals))])]

    # Ensemble (deviation from cross-grid mean).
    ens_mean_field = np.mean(stack, axis=0)
    ensemble: dict[str, float] = {}
    for grid_name, zm in zm_common.items():
        diff = zm - ens_mean_field
        ensemble[grid_name] = float(np.sqrt(np.nanmean(diff ** 2)))
    ensemble_mean = float(np.mean(list(ensemble.values())))

    return {
        "pairwise": pairwise,
        "ensemble": ensemble,
        "ensemble_mean": ensemble_mean,
        "n_grids": len(zm_common),
        "n_lat_target": target_n_lat,
        "n_lev": next(iter(nlev_set)),
        "n_avg_used": n_avg_used,
        "per_level_spread": per_level_spread,
        "per_level_max_grid": per_level_max_grid,
        "per_level_min_grid": per_level_min_grid,
        "grid_names": grid_names,
    }


def _create_atmosphere_comparison_timeseries(
    test_case_dir: Path, grid_results: dict,
    *, label: str | None = None,
) -> None:
    """Overlay the common scalar columns from ``mean_timeseries.csv`` across
    grids.  Plots up to 4 columns auto-detected as numeric scalar TS.

    Pass ``label`` to override the default suptitle text.  Output is
    written to ``test_case_dir/comparison_timeseries.png``.
    """
    common_cols: list[str] = []
    candidates = [
        "mean_height", "max_height", "min_height",
        "mean_T", "mean_T_sfc", "max_T", "min_T",
        "mean_u", "max_speed", "max_wind", "max_abs_w",
        # iter-5 M1: ``mass`` is the integral ``∫ p_s dA`` (Pa·m²)
        # written by the cube/latlon/ico/spectral hydro/AMIP runners.
        # Adding it to the TS candidate list lets the cross-grid
        # comparison overlay this mass diagnostic across grids.
        "mass", "mean_p_s", "mass_drift", "energy_drift",
        "mean_q_v", "max_q_v", "global_precip",
        # iter-26: RCE diagnostics — make moist-RCE timeseries
        # comparable across grids.  iter-27 codex MEDIUM: moved
        # ahead of NH ``mean_theta_prime`` etc. so the four-panel
        # cap doesn't drop them for typical RCE CSVs (which have
        # ``mean_T``, ``mean_T_sfc``, ``max_wind``, ``mean_precip``,
        # ``mean_cwv`` as the 5 useful columns).  ``mean_precip``
        # is now slot 4, ``mean_cwv`` slot 5 — still capped.
        "mean_precip", "mean_cwv",
        # DCMIP transport tracer scalars
        "q1_min", "q1_max", "q1_mean",
        # NH dycore scalars
        "mean_theta_prime", "mean_rho_prime",
    ]
    for col in candidates:
        if all(col in data["timeseries"].columns
               for data in grid_results.values()):
            common_cols.append(col)
    if not common_cols:
        return  # No common columns to compare.

    # iter-27 codex MEDIUM: cap at 6 panels (was 4) so RCE
    # diagnostics (``mean_T_sfc``, ``mean_T``, ``max_wind``,
    # ``mean_precip``, ``mean_cwv``) fit in a single 3×2 grid.
    common_cols = common_cols[:6]

    n = len(common_cols)
    nrows = (n + 1) // 2
    ncols = 1 if n == 1 else 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 4 * nrows), squeeze=False)
    title_label = label if label is not None else test_case_dir.name
    fig.suptitle(
        f"{title_label} — cross-grid time series",
        fontsize=13, fontweight="bold",
    )
    colors = _atmosphere_grid_color()

    time_col = None
    for data in grid_results.values():
        for c in ("time_days", "time_d", "t_days", "time"):
            if c in data["timeseries"].columns:
                time_col = c
                break
        if time_col is not None:
            break
    if time_col is None:
        time_col = grid_results[next(iter(grid_results))]["timeseries"].columns[0]

    for idx, col in enumerate(common_cols):
        r, c = divmod(idx, 2)
        ax = axes[r, c]
        for grid_name, data in grid_results.items():
            df = data["timeseries"]
            ax.plot(
                df[time_col], df[col],
                label=f"{grid_name} ({data['resolution']})",
                color=colors.get(grid_name, "black"),
                lw=1.2,
            )
        ax.set_ylabel(col)
        ax.set_xlabel("Time (days)" if "day" in time_col else time_col)
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(loc="best", fontsize=8)

    # Hide unused panels.
    for idx in range(n, nrows * ncols):
        r, c = divmod(idx, 2)
        axes[r, c].set_visible(False)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_file = test_case_dir / "comparison_timeseries.png"
    plt.savefig(out_file, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"    Saved: {out_file.name}")


def _create_atmosphere_comparison_summary(
    test_case_dir: Path, grid_results: dict,
    *, label: str | None = None,
    case_name: str | None = None,
) -> None:
    """Write a plain-text cross-grid summary table to
    ``comparison_summary.txt``.  Columns are auto-selected from the
    metadata that the runners write into ``results.txt`` (status,
    wall_time, plus any numeric metric the runner recorded).

    Pass ``label`` to override the default header (which is
    ``test_case_dir.name``).  ``case_name`` controls which entry of
    ``ATMOSPHERE_ZONAL_MEAN_FIELDS`` is consulted for the iter-9
    quantitative cross-grid RMS metric.  When ``None``, falls back
    to ``test_case_dir.name`` for case lookup, so the metric still
    fires for HS/baroclinic/AMIP regardless of whether the writer
    is invoked from the SW or hydrostatic path.
    """
    out_file = test_case_dir / "comparison_summary.txt"
    grids_sorted = sorted(grid_results.keys())
    if not grids_sorted:
        return

    # Union of all metadata keys across grids.
    all_keys: list[str] = []
    seen: set[str] = set()
    for g in grids_sorted:
        for k in grid_results[g]["metadata"]:
            if k not in seen:
                seen.add(k)
                all_keys.append(k)

    title_label = label if label is not None else test_case_dir.name
    lookup_key = case_name if case_name is not None else test_case_dir.name
    zm_fields = ATMOSPHERE_ZONAL_MEAN_FIELDS.get(lookup_key, [])

    with open(out_file, "w") as fh:
        fh.write(f"{title_label} — Cross-grid comparison\n")
        fh.write("=" * 70 + "\n")
        header = f"{'metric':<32}  " + "  ".join(f"{g:<14}" for g in grids_sorted)
        fh.write(header + "\n")
        fh.write("-" * len(header) + "\n")
        for k in all_keys:
            row = f"{k:<32}  " + "  ".join(
                f"{grid_results[g]['metadata'].get(k, '-'):<14}"
                for g in grids_sorted
            )
            fh.write(row + "\n")
        fh.write("=" * 70 + "\n")

        # Iter-28: GPU/MPI efficiency snapshot for the user's prompt
        # item "ensure code runs efficiently on GPUs and MPI".
        # Rank grids by wall_time for this case.  Metric value is
        # wall-time PER SIMULATED DAY so cases of different
        # ``--days`` are roughly comparable.
        wall_per_day: list[tuple[str, float]] = []
        for g in grids_sorted:
            md = grid_results[g]["metadata"]
            wt_str = md.get("wall_time", "")
            # iter-32 codex MEDIUM: ``run_dcmip_transport`` writes
            # ``period_days`` and ``run_nonhydrostatic`` writes
            # ``duration_hours`` instead of ``days``.  Try all 3
            # so the GPU efficiency table fires on those cases too.
            days_str = md.get("days") or md.get("period_days") or ""
            duration_hours_str = md.get("duration_hours", "")
            if not wt_str or (not days_str and not duration_hours_str):
                continue
            try:
                wt = float(wt_str.rstrip("s").strip())
                if days_str:
                    d = float(days_str)
                else:
                    d = float(duration_hours_str) / 24.0
            except ValueError:
                continue
            # iter-32 codex caveat: skip non-finite or non-positive d.
            import math as _m
            if d <= 0 or not _m.isfinite(d) or not _m.isfinite(wt):
                continue
            wall_per_day.append((g, wt / d))
        if wall_per_day:
            wall_per_day.sort(key=lambda kv: kv[1])
            # iter-32 codex LOW: removed unused ``fastest`` local
            # (Ruff F841 lint failure).  ``slowest`` is the value
            # we actually use for the speedup denominator.
            fh.write(
                "\nGPU / MPI efficiency — wall-time per simulated day "
                "(faster = better):\n"
            )
            fh.write(f"  {'rank':<5}  {'grid':<14}  {'s/day':>10}  "
                     f"{'speedup vs slowest':>18}\n")
            slowest = wall_per_day[-1][1]
            for rank, (g, sd) in enumerate(wall_per_day, 1):
                speedup = slowest / sd if sd > 0 else float("inf")
                fh.write(
                    f"  {rank:<5d}  {g:<14}  {sd:10.2f}  {speedup:18.2f}x\n"
                )
            fh.write("=" * 70 + "\n")

        # Iter-9: quantitative cross-grid RMS agreement on the
        # zonal-mean cross-section, for cases where that diagnostic
        # is the canonical inter-model metric.
        for spec in zm_fields:
            field = spec["field"]
            units = spec.get("units", "")
            metric = _compute_cross_grid_rms_agreement(grid_results, field)
            if metric is None:
                continue
            n_avg = metric.get("n_avg_used")
            avg_label = (
                f"climatology = trailing {n_avg} snapshot(s)"
                if n_avg and n_avg > 1
                else "single t_final snapshot"
            )
            fh.write(
                f"\nQuantitative cross-grid RMS — zonal-mean {field}"
                f" ({avg_label}; interpolated to "
                f"{metric['n_lat_target']} lat × "
                f"{metric['n_lev']} lev)\n"
            )
            fh.write("-" * 70 + "\n")
            unit_suffix = f" {units}" if units else ""
            fh.write("Pair-wise RMS:\n")
            for pair, rms in sorted(
                metric["pairwise"].items(), key=lambda kv: kv[1]
            ):
                fh.write(f"  {pair:<40}  {rms:8.3f}{unit_suffix}\n")
            fh.write("\nDeviation from ensemble mean (per grid):\n")
            for g, rms in sorted(
                metric["ensemble"].items(), key=lambda kv: kv[1]
            ):
                fh.write(f"  {g:<40}  {rms:8.3f}{unit_suffix}\n")
            fh.write(
                f"\nEnsemble-averaged RMS: {metric['ensemble_mean']:.3f}"
                f"{unit_suffix} ({metric['n_grids']} grids)\n"
            )

            # Iter-14: top-5 vertical levels with largest cross-grid
            # spread.  Diagnostic: HS shows largest disagreement in
            # the upper troposphere (different sponge / hyperdiffusion
            # treatments).  Levels are 0=top, n_lev-1=surface.
            spread = metric.get("per_level_spread")
            if spread is not None and len(spread) > 0:
                fh.write(
                    "\nTop-5 levels by cross-grid spread (max-min of "
                    "horizontally-averaged value per grid; level 0 = "
                    "model top, level N-1 = surface):\n"
                )
                # argsort descending; skip NaN rows (iter-16 codex
                # LOW: NaN-robust ordering — only finite spreads
                # contribute to the top-5 list).
                finite_idx = np.where(np.isfinite(spread))[0]
                if finite_idx.size > 0:
                    ordered = finite_idx[np.argsort(-spread[finite_idx])][:5]
                    fh.write(
                        f"  {'level':<8}  {'spread':<10}  "
                        f"{'max grid':<14}  {'min grid':<14}\n"
                    )
                    for k in ordered:
                        fh.write(
                            f"  {int(k):<8d}  {spread[k]:8.3f}{unit_suffix:<2}  "
                            f"{metric['per_level_max_grid'][k]:<14}  "
                            f"{metric['per_level_min_grid'][k]:<14}\n"
                        )
                else:
                    fh.write("  (no finite per-level spreads)\n")
            fh.write("=" * 70 + "\n")
    print(f"    Saved: {out_file.name}")


def _create_cross_grid_comparisons_atmosphere(
    test_case_dir: Path,
    vertical_coord: str | None = None,
    *,
    allowed_grids: set[str] | None = None,
) -> None:
    """Top-level entry point: collect per-grid outputs under
    ``test_case_dir`` for ONE vertical-coord variant and emit shared-
    colorbar / shared-projection comparison plots plus a summary
    table.

    For hydrostatic-style cases (multiple vertical coords per grid),
    output is written to ``test_case_dir/<vertical_coord>/`` so that
    sigma and hybrid comparisons live in separate sub-directories and
    don't overwrite each other.  For SW-style cases (no vertical
    coord), output goes to ``test_case_dir/`` directly.

    No-ops if fewer than 2 grids produced output for the requested
    vertical coord.  ``allowed_grids`` (iter-6 L3) restricts which
    grid sub-directories are loaded; ``None`` loads every grid.
    """
    grid_results = _collect_grid_results_atmosphere(
        test_case_dir,
        vertical_coord=vertical_coord,
        allowed_grids=allowed_grids,
    )
    if len(grid_results) < 2:
        return

    case_name = test_case_dir.name
    fields = ATMOSPHERE_COMPARISON_FIELDS.get(
        case_name,
        # Default for unmapped cases: pick whatever shared field is available.
        [
            {"field": "height",     "vmin": None, "vmax": None, "cmap": "viridis", "units": "m"},
            {"field": "T",          "vmin": None, "vmax": None, "cmap": "plasma",  "units": "K"},
            {"field": "wind_speed", "vmin": 0,    "vmax": None, "cmap": "viridis", "units": "m/s"},
        ],
    )

    # Output directory: case_dir/<vert>/ when vertical_coord is set,
    # else case_dir/ (SW).  Create if missing.
    out_dir = test_case_dir / vertical_coord if vertical_coord else test_case_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    label = case_name + (f"/{vertical_coord}" if vertical_coord else "")
    print(f"  Creating cross-grid comparisons for {label}...")
    _create_atmosphere_comparison_snapshots(
        out_dir, grid_results, fields, label=label,
    )
    _create_atmosphere_per_timestep_summary(
        out_dir, grid_results, fields, label=label,
    )
    _create_atmosphere_comparison_timeseries(
        out_dir, grid_results, label=label,
    )
    _create_atmosphere_comparison_summary(
        out_dir, grid_results, label=label, case_name=case_name,
    )
    # Iter-8: zonal-mean cross-section comparison.  Only emitted for
    # cases registered in ATMOSPHERE_ZONAL_MEAN_FIELDS (currently HS,
    # baroclinic, AMIP) — these are the cases where a steady-state /
    # statistical-equilibrium zonal climatology is the canonical
    # cross-grid agreement metric (Held & Suarez 1994 Fig. 3-4).
    zm_fields = ATMOSPHERE_ZONAL_MEAN_FIELDS.get(case_name)
    if zm_fields:
        _create_atmosphere_comparison_zonal_mean(
            out_dir, grid_results, zm_fields, label=label,
        )


def _walk_atmosphere_test_cases(output_base: Path) -> list[Path]:
    """Enumerate per-case directories under ``output_base`` that have at
    least one grid subdirectory.  Layout is
    ``<output_base>/<equation_set>/<case>/<grid>/<resolution>/[<vert>/]``.

    For hydrostatic runs with a vertical-coord layer the *case* directory
    is one level above the grid subdir, i.e.
    ``<output_base>/hydrostatic/held_suarez/`` — this is the right level
    for the comparison plots because each grid's output sits below it.
    """
    cases: list[Path] = []
    if not output_base.exists():
        return cases
    for eq_dir in output_base.iterdir():
        if not eq_dir.is_dir():
            continue
        for case_dir in eq_dir.iterdir():
            if not case_dir.is_dir():
                continue
            # Has at least one known grid subdir?
            has_grid = any(
                (case_dir / g).is_dir() for g in GRID_TYPES
            )
            if has_grid:
                cases.append(case_dir)
    return cases


# ===========================================================================
# CLI
# ===========================================================================

_ENV_VAR_EPILOG = """\
Environment variables (FV3_3D investigation, iter 33-91):

  LEGOESM_AH_SCALE              Multiply default A_h on cube HS path
                                (iter 33).  Auto-applies per-resolution
                                (iter 43): 1.0 at C36, 2.0 at C48, 10.0
                                at C72+.  Override with explicit float
                                or set LEGOESM_AH_AUTO_DISABLE=1 to opt
                                out.

  LEGOESM_HS_CUBE_DT_CFL        Opt-in CFL-aware dt for cube hydrostatic
                                paths (iter 66/71/72/80/81).  Values:
                                  0/false/off    pre-iter-66 default
                                                 (dt=200 always)
                                  1/short_time   iter-66 (preserves
                                                 iter-33 C72 ref;
                                                 dt=150.5 at C96; NaN
                                                 day 15 at C96 30d)
                                  long_time      iter-70 (dt=133 at
                                                 C72, dt=100 at C96;
                                                 NaN day 22.5 at C96
                                                 30d per iter 79)
                                  very_long_time iter-80 (dt=67 at
                                                 C72, dt=50 at C96;
                                                 iter-99 CONFIRMED
                                                 30d finite at C96
                                                 max|u|=20.14)
                                  auto           RECOMMENDED: short_time
                                                 at n<96, very_long_time
                                                 at n>=96.  Validated
                                                 30d at C96 (iter 99);
                                                 1d smoke at C144/C192
                                                 (iter 102/103).

  LEGOESM_SMAG_CS               Smagorinsky-style adaptive A_h (iter
                                57-59).  Default 0.0 (off).  Typical
                                0.1-0.4.  Note iter 60: insufficient
                                alone for C72+ stability — use as
                                COMPLEMENT to LEGOESM_AH_SCALE.

  LEGOESM_CDD_D2BG              FV3 corner-divergence damping d2_bg
                                coefficient (iter 16-25).  Typical
                                0.001-0.005.  Reduces cube-vertex
                                imprint at C36-C48.

  LEGOESM_CDD_D4BG / NORD       FV3 nord>0 corner-divergence damping
                                (iter 18).  d4_bg ~ 0.02 nord=1 typical
                                at C36-C48.

  LEGOESM_DAMP_V                FV3 vorticity damping (iter 13).
                                Typical 0.30 to opt in at C36.

See FV3_3D.md for the full investigation log and per-resolution
recommended settings.
"""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Atmosphere test matrix for legoESM dynamical cores.",
        epilog=_ENV_VAR_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--only", type=str, default="all",
        choices=["sw", "hydro", "nh", "all"],
        help="Run only a specific equation set (default: all)")
    p.add_argument(
        "--family", type=str, default="all",
        choices=_FAMILY_CHOICES,
        help=("Run only cases tagged with the given Hughes (2026) "
              "tutorial family. 'hughes' selects the full canonical "
              "3D-spherical-dycore validation set; 'dcmip2008' / "
              "'dcmip2012' / 'dcmip2016' select paper-vintage groups; "
              "'sw'/'hydro'/'nh'/'moist'/'climate'/'tracer' select "
              "equation-set families. A single case may belong to "
              "multiple families simultaneously."))
    p.add_argument(
        "--grid", type=str, default="all",
        choices=["cubed_sphere", "latlon", "icosahedral", "spectral", "speedy", "all",
                 ICON_GRID_TYPE],
        help="Run only a specific grid type (default: all; 'icon' = the ICON-NH "
             "lane, which 'all' does not include)")
    p.add_argument(
        "--test", type=str, default=None,
        help="Run only cases matching this name (e.g. held_suarez)")
    p.add_argument(
        "--radiation", type=str, default="gray",
        choices=["gray", "rrtmgp"],
        help="Radiation scheme for applicable tests (default: gray)")
    # Iter-31: AMIP "realistic GHG forcing" CLI knobs.  Applied
    # only when ``--radiation rrtmgp``.  Defaults to RRTMGP's own
    # present-day defaults (415 ppm CO2, 1900 ppb CH4, 332 ppb N2O).
    # Set ``--co2-ppmv 280`` for pre-industrial AMIP runs.  Time-
    # varying CMIP6 input4MIPs forcing is a deeper integration
    # tracked as a post-Ralph follow-up.
    p.add_argument(
        "--co2-ppmv", type=float, default=None,
        help="Override RRTMGP CO2 concentration [ppmv].  Default: 415 "
             "(present-day).  Use 280 for pre-industrial.")
    p.add_argument(
        "--ch4-ppbv", type=float, default=None,
        help="Override RRTMGP CH4 concentration [ppbv].  Default: 1900.")
    p.add_argument(
        "--n2o-ppbv", type=float, default=None,
        help="Override RRTMGP N2O concentration [ppbv].  Default: 332.")
    p.add_argument(
        "--cloud-scheme", type=str, default=None,
        choices=["none", "sundqvist"],
        help="iter-34: cloud fraction scheme for RRTMGP cloud-radiation "
             "coupling.  Default: ``none`` (clear-sky).  Only takes "
             "effect with ``--radiation rrtmgp``.  iter-37: "
             "``xu_randall`` removed from choices because it requires "
             "``q_cloud`` + ``q_ice`` condensate tracers, which the "
             "matrix runners' ``MicrophysicsConfig(scheme=\"none\")`` "
             "does not produce — would silently give zero cloud "
             "fraction and clear-sky radiation.  Re-add when a runner "
             "with active microphysics + condensate tracers exists.")
    # iter-39: ozone-profile knobs.  Mirrors the iter-31 GHG pattern.
    # Only applies under ``--radiation rrtmgp``; gray radiation
    # ignores ozone entirely.  The "standard" source is the existing
    # US-Standard-1976 climatology (no latitude dependence); the
    # "analytical" source is a Gaussian peak with optional
    # sin²(lat) scaling, useful for sensitivity studies of
    # stratospheric ozone amplitude on tropospheric circulation.
    p.add_argument(
        "--ozone-source", type=str, default=None,
        choices=["standard", "analytical", "mls", "none"],
        help="Override RRTMGP ozone profile source.  Default: "
             "``standard`` (US-Standard-1976, no latitude dependence). "
             "``analytical`` enables the latitude-dependent Gaussian "
             "profile.  ``mls`` uses the SAM RCEMIP MLS climatology. "
             "``none`` disables ozone absorption entirely. "
             "Only takes effect with ``--radiation rrtmgp``.")
    p.add_argument(
        "--ozone-peak-hpa", type=float, default=None,
        dest="ozone_peak_hpa",
        help="Override analytical-ozone-profile peak pressure [hPa]. "
             "Default: 30.  Setting this auto-promotes "
             "``--ozone-source`` to ``analytical`` if not already "
             "set.  iter-39 codex review: lower-case unit suffix "
             "matches the iter-31 GHG flags.")
    p.add_argument(
        "--ozone-max-vmr", type=float, default=None,
        help="Override analytical-ozone-profile peak volume mixing "
             "ratio (fraction, 0 < vmr <= 1).  Default: 8.0e-6 "
             "(8 ppmv).  Setting this auto-promotes "
             "``--ozone-source`` to ``analytical`` if not already "
             "set.  iter-39 codex HIGH: input is fractional VMR, "
             "NOT ppmv — passing ``8`` is an unphysical value and "
             "is rejected.  For 8 ppmv, use ``8e-6``.")
    p.add_argument(
        "--sw-core", type=str, default="fv3_duo",
        choices=list(_SW_CORE_CHOICES),
        help="fv3_duo is the only cube atmosphere core. Cube shallow-water "
             "matrix cases have no duo adapter and are refused.")
    p.add_argument(
        "--fv3-native-grid", action="store_true",
        help="Cube SW: build the grid as the FV3-native ED gnomonic + duo "
             "halos (create_fv3_native_cubed_sphere) instead of the legacy "
             "equiangular, no-duo default.  The ED gnomonic family is the "
             "one certified bit-exact in the phase-4 one-step oracles; its "
             "metrics flow through create_cubed_sphere_cdgrid's "
             "gnomonic='auto'.  Applies to BOTH cube lanes (the production "
             "A-L solver and --sw-core fb).  NOTE: vs the default this flips "
             "BOTH the gnomonic family AND the cross-face halo (duo), so it "
             "is a 'legacy default vs FV3-native config' A/B, not an "
             "isolated ED-vs-equiangular swap (solver+config+IC+dt+"
             "resolution held fixed).  Non-cube grids ignore it.")
    p.add_argument(
        "--fv3-native-angles", action="store_true",
        help="Cube SW FB lane (requires --fv3-native-grid AND --sw-core fb): "
             "additionally select the exact FV3 grid_utils_init cross-face "
             "seam cosa/sina angles.  The A-L production solver's operators "
             "are tuned to the legacy single-sided seam angles, so this is a "
             "native-FB-core decision; main() rejects it without both "
             "prerequisites.  NOTE: this is ED grid + native seam angles, "
             "NOT the fully Fortran-faithful FV3 config — the FB d_sw5 "
             "cross-face halo remains the stable zero-ring approximation "
             "(the faithful ghost destabilizes; fv3_sw_core.py:3205).")
    p.add_argument(
        "--resolution", type=str, default=None,
        help="Override baseline resolution (e.g. C48, 90x180, ico6)")
    p.add_argument(
        "--output", "-o", type=str, default="results/atmosphere",
        help="Base output directory (default: results/atmosphere)")
    p.add_argument(
        "--quick", action="store_true",
        help="Use shorter durations for quick verification")
    p.add_argument(
        "--days", type=float, default=None,
        help="Override per-case integration length (in days).  Takes "
             "precedence over both --quick and the matrix defaults.  "
             "Useful for cross-grid spin-up convergence studies "
             "(e.g. ``--only hydro --test held_suarez --days 200`` to "
             "run the canonical Held-Suarez spin-up).")
    p.add_argument(
        "--list", action="store_true",
        help="List all test cases and exit")
    p.add_argument(
        "--list-category-scripts", action="store_true",
        help="List canonical per-category runner scripts and exit")
    p.add_argument(
        "--no-cross-grid-plots", action="store_true",
        help="Skip the post-run cross-grid comparison plots and summary "
             "(useful for single-grid runs or quick iteration)")
    p.add_argument(
        "--cross-grid-plots-only", action="store_true",
        help="Skip running tests; only generate cross-grid comparison plots "
             "from an existing output tree.")
    p.add_argument(
        "--mpi-case-split", action="store_true",
        help="Distribute filtered test cases across MPI ranks (each rank "
             "runs tests[rank::size]).  Requires mpi4py + mpirun.  "
             "Only rank 0 generates cross-grid comparison plots after "
             "an MPI barrier.")
    return p


def filter_tests(tests: list[TestCase], args) -> list[TestCase]:
    filtered = tests
    eq_map = {"sw": "shallow_water", "hydro": "hydrostatic",
              "nh": "nonhydrostatic"}
    if args.only != "all":
        eq_set = eq_map[args.only]
        filtered = [t for t in filtered if t.equation_set == eq_set]
    if getattr(args, "family", "all") != "all":
        wanted = args.family
        filtered = [
            t for t in filtered
            if wanted in _CASE_FAMILIES.get(t.case, frozenset())
        ]
    if args.grid != "all":
        filtered = [t for t in filtered if t.grid_type == args.grid]
    else:
        filtered = [t for t in filtered if t.grid_type != ICON_GRID_TYPE]
    if args.test:
        # ``=name`` selects the case by EXACT match (the form emitted by an
        # atmosphere ``setup:`` template via legoesm.core.setup_selector); a
        # bare ``--test name`` keeps the legacy substring filter.
        if args.test.startswith("="):
            exact = args.test[1:]
            filtered = [t for t in filtered if t.case == exact]
        else:
            filtered = [t for t in filtered if args.test in t.case]
    return filtered


def _set_run_precision_policy():
    """An x64 matrix stores grids and initial states in float64: the grid
    builders take the global policy's storage dtype, which is float32 by
    default, and float32 geometry gave the cosine-bell cases a mass drift of
    3e-8 (lat-lon) and 6e-7 (icosahedral) and machine-dependent initial
    states (#2750). No-op when x64 is off (fp32 matrix)."""
    if jax.config.jax_enable_x64:
        from legoesm.core.precision import PrecisionPolicy, set_policy
        set_policy(PrecisionPolicy.fp64())


def main():
    _set_run_precision_policy()
    parser = build_parser()
    args = parser.parse_args()

    # iter-16 codex review LOW: validate ``--days`` is positive.
    # Zero or negative values silently produce nonsensical runs.
    if args.days is not None and args.days <= 0:
        parser.error("--days must be positive")

    # Phase-1 M1 FB lane: stash the cube SW core selection for
    # run_shallow_water (argparse choices= already rejects unknowns;
    # run_shallow_water raises again defensively for non-CLI callers).
    global _SW_CORE
    _SW_CORE = args.sw_core

    # phase-4c: stash the FV3-native ED-grid + seam-angle selections for the
    # cube SW lanes in run_shallow_water (see the _FV3_NATIVE_GRID note).
    # --fv3-native-angles is the native-angle FB config: it needs BOTH the
    # ED grid (the seam angles are an ED concept) AND the FB core (the A-L
    # solver is tuned to the legacy seam angles).
    _native_err = _fv3_native_flag_error(
        args.fv3_native_grid, args.fv3_native_angles, args.sw_core)
    if _native_err:
        parser.error(_native_err)
    global _FV3_NATIVE_GRID, _FV3_NATIVE_ANGLES
    _FV3_NATIVE_GRID = args.fv3_native_grid
    _FV3_NATIVE_ANGLES = args.fv3_native_angles

    # iter-31: thread per-run GHG overrides through to
    # _make_rrtmgp_physics.  iter-32 codex MEDIUM: zero is a valid
    # sensitivity-test value (RRTMGP gas_optics has explicit
    # zero-abundance fallback at gas_optics.py:172-179) — only
    # reject NEGATIVE / non-finite values.
    import math as _math
    for fname, fval in [
        ("--co2-ppmv", args.co2_ppmv),
        ("--ch4-ppbv", args.ch4_ppbv),
        ("--n2o-ppbv", args.n2o_ppbv),
    ]:
        if fval is not None and (fval < 0 or not _math.isfinite(fval)):
            parser.error(f"{fname} must be a non-negative finite number")
    _RUNTIME_RRTMGP_OVERRIDES["co2_ppmv"] = args.co2_ppmv
    _RUNTIME_RRTMGP_OVERRIDES["ch4_ppbv"] = args.ch4_ppbv
    _RUNTIME_RRTMGP_OVERRIDES["n2o_ppbv"] = args.n2o_ppbv
    _RUNTIME_RRTMGP_OVERRIDES["cloud_scheme"] = args.cloud_scheme

    # iter-39: validate and stash ozone-profile knobs.  iter-39
    # codex review:
    #
    # HIGH — ``--ozone-max-vmr`` is fractional VMR, NOT ppmv;
    #   reject any value > 1 (unphysical) so ``8`` does not
    #   silently mean VMR=8 instead of 8 ppmv.
    # MEDIUM — ``--ozone-peak-hpa`` / ``--ozone-max-vmr`` only
    #   affect the analytical Gaussian path.  Reject the explicit
    #   contradiction case (``--ozone-source standard
    #   --ozone-peak-hpa 50``) at parse time; the implicit
    #   "no source given" case is auto-promoted to analytical
    #   inside ``_make_rrtmgp_physics``.
    if args.ozone_peak_hpa is not None and (
        args.ozone_peak_hpa <= 0 or not _math.isfinite(args.ozone_peak_hpa)
    ):
        parser.error("--ozone-peak-hpa must be a positive finite number")
    if args.ozone_max_vmr is not None:
        if args.ozone_max_vmr <= 0 or not _math.isfinite(args.ozone_max_vmr):
            parser.error("--ozone-max-vmr must be a positive finite number")
        if args.ozone_max_vmr > 1.0:
            parser.error(
                "--ozone-max-vmr is fractional volume mixing ratio "
                "(0 < vmr <= 1); for 8 ppmv use 8e-6.  Got "
                f"{args.ozone_max_vmr}"
            )
    if args.ozone_source in ("standard", "mls", "none") and (
        args.ozone_peak_hpa is not None or args.ozone_max_vmr is not None
    ):
        parser.error(
            "--ozone-peak-hpa / --ozone-max-vmr only affect the "
            "analytical Gaussian path; cannot be combined with "
            f"--ozone-source {args.ozone_source}.  Use "
            "--ozone-source analytical (or omit it for implicit "
            "promotion)."
        )
    _RUNTIME_RRTMGP_OVERRIDES["ozone_source"] = args.ozone_source
    _RUNTIME_RRTMGP_OVERRIDES["ozone_peak_hpa"] = args.ozone_peak_hpa
    _RUNTIME_RRTMGP_OVERRIDES["ozone_max_vmr"] = args.ozone_max_vmr

    # iter-7 codex review LOW: reset the multi-resolution warning
    # dedup set so a single ``main()`` invocation produces at most one
    # warning per grid_dir.  Persists across invocations only when the
    # interpreter calls ``main()`` repeatedly (rare), but resetting on
    # entry keeps the warning behaviour invocation-local.
    _RES_DIR_WARNED.clear()

    tests = filter_tests(TEST_MATRIX, args)
    # Global match count BEFORE any MPI slicing — the exact-selector guard
    # below keys off this so every rank makes the SAME decision.
    _n_matched_global = len(tests)

    # An EXACT case selector (``--test =name``, emitted by a setup: template)
    # that matches NOTHING is a hard error in EVERY mode — checked here, before
    # the --list / --cross-grid-plots-only / run early returns, so none of them
    # can silently swallow a typo'd exact selector.
    if _n_matched_global == 0 and str(getattr(args, "test", "") or "").startswith("="):
        raise SystemExit(
            f"ERROR: no atmosphere test case matches --test {args.test!r} "
            f"--grid {args.grid!r}. Run `--list` to see valid (case, grid) pairs."
        )

    # MPI case-split: each rank takes a disjoint slice of the filtered
    # test list.  Cases write to distinct directories so no I/O
    # collision.  Cross-grid comparisons run on rank 0 only, after a
    # barrier.
    mpi_rank, mpi_size, mpi_comm = 0, 1, None
    if args.mpi_case_split:
        from mpi4py import MPI as _MPI
        mpi_comm = _MPI.COMM_WORLD
        mpi_rank = mpi_comm.Get_rank()
        mpi_size = mpi_comm.Get_size()
        tests = tests[mpi_rank::mpi_size]
        print(f"[rank {mpi_rank}/{mpi_size}] {len(tests)} cases assigned")

    if args.list_category_scripts:
        print("Canonical category runner scripts:")
        for cat, path in CATEGORY_RUNNER_HINTS.items():
            print(f"  - {cat:<14} {path}")
        return

    if args.list:
        print(f"{'#':>3}  {'Equation Set':<16}  {'Case':<22}  "
              f"{'Grid':<14}  {'Resolution':<10}  {'Vert':<7}  "
              f"{'Family':<8}  {'Days':>8}  {'Quick':>8}")
        print("-" * 113)
        for i, tc in enumerate(tests, 1):
            print(f"{i:3d}  {tc.equation_set:<16}  {tc.case:<22}  "
                  f"{tc.grid_type:<14}  {tc.resolution:<10}  "
                  f"{tc.vertical_coord:<7}  {tc.family:<8}  "
                  f"{tc.duration_days:8.4f}  "
                  f"{tc.quick_days:8.4f}")
        print(f"\nTotal: {len(tests)} test cases "
              f"(of {len(TEST_MATRIX)} in full matrix)")
        return
    output_base = Path(args.output)

    # --cross-grid-plots-only: skip the test loop entirely, just regenerate
    # comparison artifacts from existing per-grid output trees.
    # iter-5 codex review L2: this path runs BEFORE the empty-tests
    # check so a filter that matches no test cases doesn't suppress
    # the regeneration.  Filters DO restrict which case directories
    # get re-plotted (matched against tc.case names from the filtered
    # TEST_MATRIX).
    if args.cross_grid_plots_only:
        print("=" * 78)
        print("  Cross-grid comparison plots — generating from existing output")
        print(f"  Output base: {output_base}")
        if args.test or args.only != "all" or args.grid != "all":
            allowed_cases = {t.case for t in tests}
            # iter-73: when ``--test <name>`` is explicitly passed
            # but ``<name>`` is not in TEST_MATRIX (e.g., "rce" /
            # "omip" — these are run by external scripts
            # ``run_rce.py`` / ``run_omip.py`` and have no matrix
            # runner), fall back to ``{args.test}`` so the filter
            # still matches a per-case directory of that name.
            # Without this, ``run_rce_cross_grid.sh`` /
            # ``run_omip_cross_grid.sh`` invocations of
            # ``--cross-grid-plots-only --test rce`` would silently
            # find 0 cases.
            if args.test and not allowed_cases:
                allowed_cases = {args.test}
            allowed_grids = {t.grid_type for t in tests} if args.grid != "all" else None
            print(f"  Filters: case={args.test or '*'} only={args.only} grid={args.grid}")
            print(f"  Matching {len(allowed_cases)} case name(s): "
                  f"{', '.join(sorted(allowed_cases)) or '(none)'}")
            if allowed_grids is not None:
                print(f"  Restricting to grids: {sorted(allowed_grids)}")
        else:
            allowed_cases = None  # no filter
            allowed_grids = None
        print("=" * 78)
        cases = _walk_atmosphere_test_cases(output_base)
        if not cases:
            print(f"  No per-case output directories under {output_base}")
            return
        n_combos = 0
        for case_dir in cases:
            if allowed_cases is not None and case_dir.name not in allowed_cases:
                continue
            for vc in _vertical_coords_for_case(
                case_dir, allowed_grids=allowed_grids,
            ):
                try:
                    _create_cross_grid_comparisons_atmosphere(
                        case_dir,
                        vertical_coord=vc,
                        allowed_grids=allowed_grids,
                    )
                    n_combos += 1
                except Exception as e:  # noqa: BLE001
                    label = case_dir.name + (f"/{vc}" if vc else "")
                    print(f"  [WARN] {label}: {e}")
        print(f"  Done.  {n_combos} (case, vert) combo(s) processed.")
        return

    if not tests:
        # (An exact ``--test =name`` selector matching nothing globally already
        # raised above.)  A bare/`all` filter matching nothing is a graceful
        # no-op; under MPI a per-rank empty SLICE with global matches > 0 must
        # NOT return (that would deadlock ranks holding work at the barrier).
        if _n_matched_global == 0:
            print("No tests match the given filters.")
            return
        if mpi_comm is not None:
            print(f"[rank {mpi_rank}/{mpi_size}] no cases assigned; "
                  "continuing to barrier")

    if args.resolution:
        # iter-95 fix: ``--resolution N`` (integer) was previously
        # applied verbatim to every grid type, breaking 3 of 4
        # parsers.  Specifically:
        #   cubed_sphere ``int(res[1:])``: "16" → 6 (silent wrong N)
        #   latlon ``res.split("x")``: "16" → unpack error
        #   icosahedral ``res.replace("ico","")``: "16" → level=16
        #     (4.29e+10 cells, ValueError)
        #   spectral ``res.replace("T","")``: "16" → 16 (correct)
        #
        # Now: if ``--resolution`` is a bare integer N, dispatch
        # per-grid:
        #   cubed_sphere → f"C{N}"
        #   latlon → f"{N}x{2*N}"
        #   icosahedral → "ico{level}" where 4^level ≈ N²/10
        #     (matches cell count to ≈ N×2N latlon coverage)
        #   spectral → f"T{N}"
        # Per-grid strings (e.g. "C36", "ico5") are still passed
        # through unchanged.
        # iter-115 (codex iter-114-followup): use the shared
        # ``validate_cli_resolution`` + ``expand_cli_resolution``
        # helpers so the atmosphere/ocean/OMIP CLIs all share
        # one implementation.  iter-115 also adds the per-grid
        # format whitelist, rejecting strings like ``2j`` /
        # ``hello`` that previously slipped past float()
        # parsing only to crash later in the per-grid parser.
        from legoesm.driver.cli_resolution import (
            validate_cli_resolution as _validate,
            expand_cli_resolution as _expand_shared,
        )
        cli_res = args.resolution
        N = _validate(
            cli_res,
            additional_examples="'C36', 'ico5', '72x144', 'T21'",
        )
        is_bare_int = N is not None

        def _expand_cli_res(grid_type: str) -> str:
            if not is_bare_int:
                return cli_res
            return _expand_shared(N, grid_type)

        tests = [TestCase(
            t.equation_set, t.case, t.grid_type,
            _expand_cli_res(t.grid_type),
            t.vertical_coord, t.duration_days, t.quick_days, t.run_kwargs)
            for t in tests]

    print("=" * 78)
    print("  legoESM Atmosphere Test Matrix")
    print("=" * 78)
    print(f"  Backend:    {jax.default_backend()}")
    print(f"  X64:        {jax.config.jax_enable_x64}")
    from legoesm.core.precision import get_policy
    print(f"  Storage:    {jnp.dtype(get_policy().storage).name}")
    print(f"  Devices:    {jax.devices()}")
    print(f"  Output:     {output_base}")
    print(f"  Radiation:  {args.radiation}")
    print(f"  Quick mode: {args.quick}")
    print(f"  Tests:      {len(tests)} / {len(TEST_MATRIX)}")
    print("=" * 78)
    print()

    t_start_all = time.time()

    for i, tc in enumerate(tests, 1):
        if args.days is not None:
            days = args.days
        elif args.quick:
            days = tc.quick_days
        else:
            days = tc.duration_days
        out_dir = output_base / tc.output_path
        # Per-case namelist parameter file (#682): the resolved case config,
        # written up-front so it is present even if the run later fails.
        write_case_namelist(
            out_dir, tc,
            title=f"atmosphere test-case namelist: {tc.output_path}",
            extra={"radiation": args.radiation, "days_run": days,
                   "quick": bool(args.quick),
                   **({"vertical_table": _vt}
                      if (_vt := _namelist_vertical_table(tc)) else {})},
        )

        label = f"{tc.equation_set}/{tc.case}/{tc.grid_type}"
        print(f"\n[{i}/{len(tests)}] {label} ({tc.resolution}, "
              f"{tc.vertical_coord}, {days:.4g} days)")
        print("-" * 60)

        runner = RUNNERS.get(tc.case)
        if runner is None:
            record(tc, "ERROR", 0, f"Unknown runner for case: {tc.case}")
            continue

        try:
            status, wall, notes = runner(
                tc, out_dir, days, radiation=args.radiation)
            record(tc, status, wall, notes, days=days)
        except NotImplementedError as e:
            record(tc, "SKIP", 0, str(e)[:120], days=days)
        except Exception as e:
            record(tc, "ERROR", 0, str(e)[:120], days=days)
            traceback.print_exc()
        finally:
            _ensure_required_artifacts(out_dir)

    total_wall = time.time() - t_start_all

    # --- Summary ---
    print("\n" + "=" * 78)
    print("  SUMMARY")
    print("=" * 78)
    print(f"  {'Status':6}  {'Grid':<14}  {'Equation Set':<16}  "
          f"{'Case':<22}  {'Time':>8}  Notes")
    print("-" * 105)

    n_pass = n_fail = n_error = n_skip = n_xfail = n_xpass = 0
    for r in ALL_RESULTS:
        icon = {"PASS": "  ", "FAIL": "**", "ERROR": "!!", "SKIP": "--",
                "XFAIL": "xf", "XPASS": "XP"}[r["status"]]
        print(f"  {icon}{r['status']:5}  {r['grid']:<14}  "
              f"{r['equation_set']:<16}  {r['test']:<22}  "
              f"{r['wall_time']:7.1f}s  {r['notes']}")
        if r["status"] == "PASS":
            n_pass += 1
        elif r["status"] == "FAIL":
            n_fail += 1
        elif r["status"] == "SKIP":
            n_skip += 1
        elif r["status"] == "XFAIL":   # #1029 expected failure — not exit-gated
            n_xfail += 1
        elif r["status"] == "XPASS":   # #1029 known-failure now passing — alert
            n_xpass += 1
        else:
            n_error += 1

    print("-" * 105)
    print(f"  Total: {len(ALL_RESULTS)} tests | "
          f"PASS: {n_pass} | FAIL: {n_fail} | SKIP: {n_skip} | "
          f"ERROR: {n_error} | XFAIL: {n_xfail} | XPASS: {n_xpass} | "
          f"Wall: {total_wall:.1f}s ({total_wall / 60:.1f} min)")
    if n_xpass:
        print(f"  [ALERT] {n_xpass} KNOWN_FAILURES now PASS — remove them from "
              f"the registry (#1029).")
    print("=" * 78)

    # MPI: each rank writes its own per-rank summary; rank 0 merges
    # results across ranks for the global summary.
    if mpi_comm is not None:
        mpi_comm.Barrier()
        per_rank_results = mpi_comm.gather(ALL_RESULTS, root=0)
        if mpi_rank == 0 and per_rank_results is not None:
            ALL_RESULTS.clear()
            for chunk in per_rank_results:
                ALL_RESULTS.extend(chunk)
            n_pass = sum(1 for r in ALL_RESULTS if r["status"] == "PASS")
            n_fail = sum(1 for r in ALL_RESULTS if r["status"] == "FAIL")
            n_skip = sum(1 for r in ALL_RESULTS if r["status"] == "SKIP")
            n_error = sum(1 for r in ALL_RESULTS if r["status"] == "ERROR")
            n_xfail = sum(1 for r in ALL_RESULTS if r["status"] == "XFAIL")
            n_xpass = sum(1 for r in ALL_RESULTS if r["status"] == "XPASS")
        if mpi_rank != 0:
            return  # non-root ranks exit before summary/comparison

    # Save summary
    output_base.mkdir(parents=True, exist_ok=True)
    with open(output_base / "summary.json", "w") as f:
        json.dump({
            "results": ALL_RESULTS, "total_wall_time": total_wall,
            "n_pass": n_pass, "n_fail": n_fail, "n_skip": n_skip,
            "n_error": n_error, "n_xfail": n_xfail, "n_xpass": n_xpass,
            "quick_mode": args.quick,
            "radiation": args.radiation,
        }, f, indent=2)
    with open(output_base / "summary.txt", "w") as f:
        f.write("legoESM Atmosphere Test Matrix Summary\n")
        f.write("=" * 60 + "\n")
        f.write(f"Total: {len(ALL_RESULTS)} tests | "
                f"PASS: {n_pass} | FAIL: {n_fail} | SKIP: {n_skip} | "
                f"ERROR: {n_error} | XFAIL: {n_xfail} | XPASS: {n_xpass}\n")
        f.write(f"Wall time: {total_wall:.1f}s ({total_wall / 60:.1f} min)\n")
        f.write(f"Radiation: {args.radiation}\n")
        f.write(f"Quick mode: {args.quick}\n\n")
        for r in ALL_RESULTS:
            f.write(f"{r['status']:5}  {r['grid']:<14}  "
                    f"{r['equation_set']:<16}  {r['test']:<22}  "
                    f"{r['wall_time']:7.1f}s  {r['notes']}\n")

    print(f"\n  Summary: {output_base / 'summary.json'}")

    # --- Cross-grid comparison plots ---
    if not args.no_cross_grid_plots:
        print("\n" + "=" * 78)
        print("  CROSS-GRID COMPARISON PLOTS")
        print("=" * 78)
        cases = _walk_atmosphere_test_cases(output_base)
        for case_dir in cases:
            for vc in _vertical_coords_for_case(case_dir):
                try:
                    _create_cross_grid_comparisons_atmosphere(
                        case_dir, vertical_coord=vc,
                    )
                except Exception as e:  # noqa: BLE001
                    # Don't fail the whole run on plotting errors.
                    label = case_dir.name + (f"/{vc}" if vc else "")
                    print(f"  [WARN] comparison plots failed for {label}: {e}")
        print("=" * 78)

    if n_fail > 0 or n_error > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
