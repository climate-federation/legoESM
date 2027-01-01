"""Dycore registry of the acceptance gate (CODEOWNERS-protected).

Every dycore class -- every public class with a callable ``step`` defined in
``legoesm.atmosphere.dynamics.gcm`` / ``legoesm.ocean.dynamics`` (discovery
backstop) and every class the production driver / factories construct -- has
exactly one entry here:

* ``GATED``: the tier-1 conservation probes that step it (keyed by the
  probe's reported ``variant`` prefix when one class has several variants,
  e.g. the FV3 duo ``hydrostatic`` switch) and the tier-2 atmosphere-matrix
  grid that runs it (``None`` for ocean cores, which the atmosphere matrix
  does not cover);
* ``EXEMPT``: a category in :data:`EXEMPT_CATEGORIES` and a written reason;
* ``RETIRED_ATMOSPHERE``: a retired atmosphere solver (reason); no
  atmosphere route may build it.

STRICT moist-buoyancy rule (tier 1): every GATED entry either names, per
variant, the moist-buoyancy probe(s) that prove moisture enters its dynamics
(``moist``; ``scripts/matrix/moist_buoyancy_probes.py``) or is out of that
rule's scope by a category in :data:`MOIST_SCOPE_EXEMPT` (``moist_exempt``:
shallow-water and ocean cores only).

A new dycore is accepted only once it is GATED with ``target`` budgets
(``budgets.json``); see ``docs/dycore_acceptance.md``.
"""
from __future__ import annotations

from typing import NamedTuple

GATED = "GATED"
EXEMPT = "EXEMPT"
#: retired as an ATMOSPHERE dycore: no driver/factory/matrix route may build
#: it as the atmosphere (tests/dycore_gate/test_retired.py); may remain as
#: another component's internal code
RETIRED = "RETIRED_ATMOSPHERE"

#: the ONLY admissible exemptions
EXEMPT_CATEGORIES = {
    "tracer_only": "prescribed-wind passive-tracer transport: no dynamics, "
                   "no mass/energy of the fluid to conserve",
    "ml_emulator": "learned (ML) emulator: no discretised conservation law",
    "wrapper": "column/SPMD wrapper that steps an already-GATED core "
               "unchanged (named in `wraps`)",
    "external_adapter": "adapter to an OPTIONAL external dycore package that "
                        "legoESM does not ship or install (cannot be probed "
                        "in CI)",
    "single_column": "standalone single-column driver (atmosphere/ocean/"
                     "land/ice SCM, gray-RCE column): no horizontal grid and "
                     "no dynamical core; its column physics is gated by the "
                     "physics suites, not by this dycore gate",
}

#: the ONLY admissible exclusions from the moist-buoyancy rule (GATED
#: entries); every other GATED core is an atmosphere core with
#: thermodynamics and must have a passing moist-buoyancy probe
MOIST_SCOPE_EXEMPT = {
    "no_thermodynamics": "shallow-water core: one fluid layer of uniform "
                         "density, no temperature or water prognostic, so "
                         "there is no buoyancy for moisture to enter",
    "ocean": "ocean core: seawater buoyancy is the T/S equation of state; "
             "atmospheric moisture is not a prognostic of the core",
}

#: the discovery backstop's roots
#: the WHOLE legoesm namespace: a class with a callable ``step`` anywhere
#: (atmosphere gcm/les/crm/neural/shared, ocean, land, ice, forcing, ...)
#: must be registered; typing.Protocol contracts are skipped
DISCOVERY_ROOTS = ("legoesm",)


class Entry(NamedTuple):
    status: str
    #: variant prefix -> probe names (``""`` = any variant)
    probes: dict = {}
    #: tier-2 atmosphere-matrix grid, or None
    matrix_grid: str | None = None
    category: str | None = None
    wraps: str | None = None
    reason: str = ""
    #: GATED cores/variants the atmosphere matrix does not run: key = variant
    #: prefix ("" = whole entry), value = the reviewed reason (open debt)
    no_matrix: dict = {}
    #: variant prefix -> moist-buoyancy probe names (in-scope GATED cores)
    moist: dict = {}
    #: a MOIST_SCOPE_EXEMPT category (out-of-scope GATED cores)
    moist_exempt: str | None = None


_G = "legoesm.atmosphere.dynamics.gcm."
_N = "legoesm.atmosphere.dynamics.neural."
_O = "legoesm.ocean.dynamics."

_RETIRED_REASON = ("retired cube atmosphere solver (user decision "
                   "2026-12-01: the cube atmosphere is FV3 duo only); kept "
                   "only as the cube ocean's SW barotropic core")

_SW = "no_thermodynamics"
_OCN = "ocean"

_OCEAN_NO_MATRIX = {"": "ocean core: the atmosphere matrix does not run it; "
                        "the ocean test matrix is not gated (open debt)"}

REGISTRY: dict[str, Entry] = {
    # ---- spectral (Gaussian) -------------------------------------------
    _G + "spectral_sw.SpectralShallowWaterModel":
        Entry(GATED, {"": ("sw_spectral",)}, "spectral", moist_exempt=_SW),
    _G + "spectral_pe.SpectralPrimitiveEquationModel":
        Entry(GATED, {"": ("pe_spectral",)}, "spectral",
              moist={"": ("moist_pe_spectral",)}),
    _G + "spectral_nh.SpectralCompressibleEulerModel":
        Entry(GATED, {"": ("nh_spectral",)}, "spectral",
              moist={"": ("moist_nh_spectral",)}),
    _G + "speedy_pe.SpeedyPrimitiveEquationModel":
        Entry(GATED, {"": ("pe_speedy",)}, "speedy",
              moist={"": ("moist_pe_speedy",)},
              reason="SPEEDY dycore (Molteni 2003) with the n = 0 ln p_s "
                     "tendency kept (mass-conserving continuity, legoESM "
                     "departure) and diagnosed from the conserved mass: mass "
                     "round-off; energy is a pending-improvement target "
                     "budget (docs/speedy_dycore.md)"),
    _G + "spectral_column.SpectralColumnModel":
        Entry(EXEMPT, category="wrapper",
              wraps=_G + "spectral_pe.SpectralPrimitiveEquationModel",
              reason="column view of the spectral PE core for the driver's "
                     "column physics loop; its step runs the core's "
                     "operator-split impl (dyn.column_split_impl) with the "
                     "column physics (lane conservation: open item)"),
    _G + "tracer_transport_spectral.SpectralTracerTransportModel":
        Entry(EXEMPT, category="tracer_only",
              reason="prescribed-wind passive tracer transport (DCMIP 1-x)"),
    "legoesm.atmosphere.dynamics.shared.tracer_transport.TracerTransportModel":
        Entry(EXEMPT, category="tracer_only",
              reason="prescribed-wind passive tracer transport (cube)"),
    # ---- lat-lon C-grid ------------------------------------------------
    _G + "shallow_water_latlon_cgrid.CGridLatLonShallowWaterModel":
        Entry(GATED, {"": ("sw_latlon",)}, "latlon", moist_exempt=_SW),
    _G + "primitive_eq_latlon_cgrid.CGridLatLonPrimitiveEquationModel":
        Entry(GATED, {"": ("pe_latlon",)}, "latlon",
              moist={"": ("moist_pe_latlon",)}),
    _G + "latlon_cgrid_column.LatLonCGridColumnModel":
        Entry(EXEMPT, category="wrapper",
              wraps=_G + "primitive_eq_latlon_cgrid."
                         "CGridLatLonPrimitiveEquationModel",
              reason="column view of the lat-lon C-grid PE core for the "
                     "driver's column physics loop; its step runs the core's "
                     "dyn._step_cgrid_impl with the column physics (lane "
                     "conservation: open item)"),
    _G + "tracer_transport_latlon.TracerTransportLatLonModel":
        Entry(EXEMPT, category="tracer_only",
              reason="prescribed-wind passive tracer transport (DCMIP 1-x)"),
    # ---- MPAS / Voronoi ------------------------------------------------
    _G + "shallow_water_mpas.MPASShallowWaterModel":
        Entry(GATED, {"": ("sw_mpas",)}, "icosahedral", moist_exempt=_SW),
    _G + "primitive_eq_mpas.MPASPrimitiveEquationModel":
        Entry(GATED, {"": ("pe_mpas",)}, "icosahedral",
              moist={"": ("moist_pe_mpas",)}),
    _G + "compressible_euler_mpas.MPASCompressibleEulerModel":
        Entry(GATED, {"": ("nh_mpas",)}, "icosahedral",
              moist={"": ("moist_nh_mpas",)}),
    # ---- ICON-NH (triangular C-grid, dual of the icosahedral mesh) -----
    _G + "icon_nh.ICONNonhydrostaticModel":
        Entry(GATED, {"": ("nh_icon",)}, "icon",
              moist={"": ("moist_nh_icon",)},
              reason="ICON nonhydrostatic core (icon4py port, main #2754): "
                     "mass to round-off; energy not designed to be "
                     "conserved, a pending-improvement target budget "
                     "(docs/icon_nh.md 'Dynamics energy drift')"),
    _G + "icon_nh_column.ICONColumnModel":
        Entry(EXEMPT, category="wrapper",
              wraps=_G + "icon_nh.ICONNonhydrostaticModel",
              reason="column view of the ICON-NH core for the driver's "
                     "column physics loop; its step calls dyn.step, then "
                     "the column physics with the ICON water/energy "
                     "coupling (lane conservation: docs/icon_nh.md)"),
    _G + "icon_nh_spmd.ICONShardedStep":
        Entry(EXEMPT, category="wrapper",
              wraps=_G + "icon_nh.ICONNonhydrostaticModel",
              reason="multi-device step: the core's icon_nh_step on owned + "
                     "halo rows; serial parity in "
                     "tests/parallel/test_icon_nh_spmd_parity.py"),
    _G + "tracer_transport_mpas.TracerTransportMPASModel":
        Entry(EXEMPT, category="tracer_only",
              reason="prescribed-wind passive tracer transport (DCMIP 1-x)"),
    # ---- FV3 duo cubed sphere ------------------------------------------
    "legoesm.core.fv3_duo_stepper.advance_duo_outer_step":
        Entry(GATED, {"": ("sw_cubed_sphere",)}, "cubed_sphere",
              reason="the cube matrix's shallow-water lane (km=1 duo "
                     "stepper; a function, not a class)",
              moist_exempt=_SW),
    _G + "fv3_duo_dynamics.FV3DuoDynamicsModel":
        Entry(GATED, {"hydrostatic=True": ("pe_cubed_sphere",),
                      "hydrostatic=False": ("nh_cubed_sphere",)},
              "cubed_sphere",
              reason="one solver, a static hydrostatic switch",
              moist={"hydrostatic=True": ("moist_pe_cubed_sphere",),
                     "hydrostatic=False": ("moist_nh_cubed_sphere",)},
              no_matrix={"hydrostatic=False": "the matrix has no fv3_duo "
                         "adapter for the nonhydrostatic DCMIP cases (3 "
                         "allow-listed cube SKIPs); NH arm gated by the "
                         "nh_cubed_sphere probe only (open debt)"}),
    _G + "fv3_duo_column.FV3DuoColumnModel":
        Entry(EXEMPT, category="wrapper",
              wraps=_G + "fv3_duo_dynamics.FV3DuoDynamicsModel",
              reason="column view of the FV3 duo core for the MPAS-lane "
                     "column physics loop; its step calls dyn.step (lane "
                     "conservation: open item)"),
    # ---- RETIRED cube atmosphere solvers (user decision 2026-12-01: the
    # cube ATMOSPHERE is FV3 duo only).  The classes stay as cube-OCEAN
    # barotropic internals (SW_BAROTROPIC_REGISTRY "fv3sw"/"fv3edge", built
    # by ocean_model.py); no atmosphere route may build them.
    _G + "shallow_water_fv3_cdgrid.CDGridShallowWaterModel":
        Entry(RETIRED, reason=_RETIRED_REASON),
    _G + "shallow_water_fv3_cdgrid.FV3FBShallowWaterModel":
        Entry(RETIRED, reason=_RETIRED_REASON),
    _G + "shallow_water_fv3_cdgrid.FV3EdgeShallowWaterModel":
        Entry(RETIRED, reason=_RETIRED_REASON),
    # ---- ML emulators (driver-reachable) -------------------------------
    _N + "sfno_sw.SFNOShallowWaterModel":
        Entry(EXEMPT, category="ml_emulator", reason="SFNO shallow water"),
    _N + "sfno_pe.SFNOPrimitiveEquationModel":
        Entry(EXEMPT, category="ml_emulator", reason="SFNO primitive eqs"),
    _N + "ucast_pe.UCastPrimitiveEquationModel":
        Entry(EXEMPT, category="ml_emulator", reason="U-Net PE emulator"),
    # ---- plane CRM/LES (driver-reachable) ------------------------------
    "legoesm.atmosphere.dynamics.les.compressible_euler_plane."
    "PlaneCompressibleEulerModel":
        Entry(GATED, {"": ("nh_plane",)}, None,
              moist={"": ("moist_nh_plane",)},
              no_matrix={"": "doubly-periodic plane core: the global "
                         "atmosphere matrix has no plane grid; the LES suite "
                         "is not gated (open debt)"}),
    "legoesm.atmosphere.dynamics.les.spectral_plane."
    "SpectralPlaneCompressibleEulerModel":
        Entry(GATED, {"": ("nh_plane_spectral",)}, None,
              moist={"": ("moist_nh_plane_spectral",)},
              reason="spectral-state wrapper of the plane core that ADDS a "
                     "dealias filter / spectral hyperdiffusion: probed on its "
                     "own, not exempt as a wrapper",
              no_matrix={"": "doubly-periodic plane core: the global "
                         "atmosphere matrix has no plane grid; the LES suite "
                         "is not gated (open debt)"}),
    # ---- single-column drivers (no dycore) ------------------------------
    "legoesm.atmosphere.forcing.scm.scm.SingleColumnModel":
        Entry(EXEMPT, category="single_column",
              reason="atmosphere SCM physics driver (no horizontal dynamics)"),
    "legoesm.atmosphere.idealized.radiative_convective_column."
    "RadiativeConvectiveColumn":
        Entry(EXEMPT, category="single_column",
              reason="gray-RCE column harness (no grid, no dynamics)"),
    "legoesm.ocean.scm.OceanColumnModel":
        Entry(EXEMPT, category="single_column",
              reason="ocean SCM physics driver (vertical mixing only)"),
    "legoesm.land.scm.LandColumnModel":
        Entry(EXEMPT, category="single_column",
              reason="standalone land column driver"),
    "legoesm.ice.scm.IceColumnModel":
        Entry(EXEMPT, category="single_column",
              reason="standalone thermodynamic sea-ice column driver"),
    # ---- ocean ---------------------------------------------------------
    _O + "ocean_model.OceanModel":
        Entry(GATED, {"": ("ocean_cubed_sphere",)}, None, no_matrix=_OCEAN_NO_MATRIX,
              moist_exempt=_OCN),
    _O + "ocean_model_latlon_cgrid.LatLonCGridOceanModel":
        Entry(GATED, {"": ("ocean_latlon",)}, None, no_matrix=_OCEAN_NO_MATRIX,
              moist_exempt=_OCN),
    _O + "ocean_model_mpas.MPASOceanModel":
        Entry(GATED, {"": ("ocean_mpas",)}, None, no_matrix=_OCEAN_NO_MATRIX,
              moist_exempt=_OCN),
    _O + "ocean_model_fesom.FesomOceanModel":
        Entry(EXEMPT, category="external_adapter",
              reason="FESOM2-JAX (fesom_jax, optional, not installed with "
                     "legoESM: require_fesom_jax raises ImportError) behind "
                     "the legoESM state/grid seams; open item: a probe run "
                     "where fesom_jax is installed"),
    _O + "spectral_ocean_pe.SpectralOceanModel":
        Entry(GATED, {"": ("ocean_spectral",)}, None,
              no_matrix=_OCEAN_NO_MATRIX, moist_exempt=_OCN,
              reason="probed as an aquaplanet: with land the model is "
                     "documented unsupported (issue #99) and drifts 4e-5, "
                     "above the gate ceiling (recorded debt)"),
    "legoesm.da.control_vector.ParamModel":
        Entry(EXEMPT, category="wrapper",
              wraps=_O + "ocean_model_latlon_cgrid.LatLonCGridOceanModel",
              reason="ocean model (lat-lon, tripolar or MPAS, all GATED) whose "
                     "config takes estimated parameters from the state; its "
                     "step calls model.step unchanged"),
    _O + "sfno_ocean.SFNOOceanModel":
        Entry(EXEMPT, category="ml_emulator", reason="SFNO ocean emulator"),
}

#: every driver-supported (model_type, discretization, grid_type) row
#: (``component_factory.supported_matrix()``) -> (registry key, variant
#: prefix the factory builds)
_FV3 = _G + "fv3_duo_dynamics.FV3DuoDynamicsModel"
_SPE = _G + "spectral_pe.SpectralPrimitiveEquationModel"
_LLSW = _G + "shallow_water_latlon_cgrid.CGridLatLonShallowWaterModel"
_LLPE = _G + "primitive_eq_latlon_cgrid.CGridLatLonPrimitiveEquationModel"
DRIVER_ROWS: dict[tuple[str, str, str], tuple[str, str]] = {
    ("shallow_water", "spectral", "gaussian"):
        (_G + "spectral_sw.SpectralShallowWaterModel", ""),
    ("hydrostatic", "spectral", "gaussian"): (_SPE, ""),
    ("nonhydrostatic", "spectral", "gaussian"):
        (_G + "spectral_nh.SpectralCompressibleEulerModel", ""),
    ("hydrostatic", "speedy", "gaussian"):
        (_G + "speedy_pe.SpeedyPrimitiveEquationModel", ""),
    ("shallow_water", "finite_volume", "latlon"): (_LLSW, ""),
    ("hydrostatic", "finite_volume", "latlon"): (_LLPE, ""),
    ("shallow_water", "centered", "latlon"): (_LLSW, ""),
    ("hydrostatic", "centered", "latlon"): (_LLPE, ""),
    ("shallow_water", "latlon_cgrid", "latlon"): (_LLSW, ""),
    ("hydrostatic", "latlon_cgrid", "latlon"): (_LLPE, ""),
    ("hydrostatic", "mpas", "mpas"):
        (_G + "primitive_eq_mpas.MPASPrimitiveEquationModel", ""),
    ("nonhydrostatic", "mpas", "mpas"):
        (_G + "compressible_euler_mpas.MPASCompressibleEulerModel", ""),
    ("nonhydrostatic", "icon", "mpas"):
        (_G + "icon_nh.ICONNonhydrostaticModel", ""),
    ("hydrostatic", "fv3_duo", "cubed_sphere"): (_FV3, "hydrostatic=True"),
    ("nonhydrostatic", "fv3_duo", "cubed_sphere"): (_FV3, "hydrostatic=False"),
    ("nonhydrostatic", "plane", "plane"):
        ("legoesm.atmosphere.dynamics.les.compressible_euler_plane."
         "PlaneCompressibleEulerModel", ""),
    ("shallow_water", "sfno", "gaussian"):
        (_N + "sfno_sw.SFNOShallowWaterModel", ""),
    ("hydrostatic", "sfno", "gaussian"):
        (_N + "sfno_pe.SFNOPrimitiveEquationModel", ""),
    ("hydrostatic", "u_cast", "gaussian"):
        (_N + "ucast_pe.UCastPrimitiveEquationModel", ""),
}


#: reviewed per-(grid, case family) cores the atmosphere matrix may step,
#: read off the runners (run_shallow_water / run_cosine_bell / run_baroclinic
#: / run_held_suarez / run_amip / run_dcmip_transport / run_nonhydrostatic
#: and the cube duo adapters).  A PASS case may step ONLY its family's
#: cores, and a family with any core must step one.  An empty family = the
#: runner steps operators directly (no dycore class): its case records none.
_DUO_SW = "legoesm.core.fv3_duo_stepper.advance_duo_outer_step|"
_FV3H = _FV3 + "|hydrostatic=True"
CASE_FAMILIES: dict[str, dict[str, frozenset]] = {
    "spectral": {
        "sw": frozenset({_G + "spectral_sw.SpectralShallowWaterModel|"}),
        "cosine_bell": frozenset(),    # frozen-wind spectral transport fns
        "pe": frozenset({_SPE + "|"}),
        "transport": frozenset({_G + "tracer_transport_spectral."
                                     "SpectralTracerTransportModel|"}),
        "nh": frozenset({_G + "spectral_nh.SpectralCompressibleEulerModel|"}),
    },
    # SPEEDY variant lane (T30 96x48, SPEEDY L8 sigma): dry PE cases only
    "speedy": {
        "sw": frozenset(), "cosine_bell": frozenset(),
        "pe": frozenset({_G + "speedy_pe.SpeedyPrimitiveEquationModel|"}),
        "transport": frozenset(), "nh": frozenset(),
    },
    # ICON-NH lane (``--grid icon``): nonhydrostatic cases only
    "icon": {
        "sw": frozenset(), "cosine_bell": frozenset(), "pe": frozenset(),
        "transport": frozenset(),
        "nh": frozenset({_G + "icon_nh.ICONNonhydrostaticModel|"}),
    },
    "latlon": {
        "sw": frozenset({_LLSW + "|"}),
        "cosine_bell": frozenset(),    # frozen-wind FV flux divergence ops
        "pe": frozenset({_LLPE + "|"}),
        "transport": frozenset({_G + "tracer_transport_latlon."
                                     "TracerTransportLatLonModel|"}),
        "nh": frozenset(),
    },
    "icosahedral": {
        "sw": frozenset({_G + "shallow_water_mpas.MPASShallowWaterModel|"}),
        "cosine_bell": frozenset(),    # frozen-wind thickness_flux fns
        "pe": frozenset({_G + "primitive_eq_mpas.MPASPrimitiveEquationModel|"}),
        "transport": frozenset({_G + "tracer_transport_mpas."
                                     "TracerTransportMPASModel|"}),
        "nh": frozenset({_G + "compressible_euler_mpas."
                              "MPASCompressibleEulerModel|"}),
    },
    "cubed_sphere": {
        "sw": frozenset({_DUO_SW}),
        "cosine_bell": frozenset(),    # duo d_sw1/d_sw2 delp transport fns
        "pe": frozenset({_FV3H}),
        # all three DCMIP 2012 rows take the duo transport adapter (1-1/1-2
        # by number, 1-3 by its hybrid coordinate): tracer_2d functions
        "transport": frozenset(),
        "nh": frozenset(),             # SKIPped (no duo NH adapter)
    },
}


def case_family(equation_set: str, test: str) -> str:
    if test.startswith("cosine_bell"):
        return "cosine_bell"
    if test.startswith("dcmip_transport"):
        return "transport"
    return {"shallow_water": "sw", "hydrostatic": "pe",
            "nonhydrostatic": "nh"}[equation_set]


def short_names() -> dict[str, str]:
    """Class short name -> registry key (short names must be unique)."""
    out: dict[str, str] = {}
    for key in REGISTRY:
        short = key.rsplit(".", 1)[1]
        if short in out:
            raise ValueError(f"ambiguous registry short name {short!r}")
        out[short] = key
    return out


def resolve(key: str):
    """The object a registry key names: the longest importable module
    prefix, then attribute walk (so nested classes ``mod.Outer.Core``
    resolve).  Raises ``LookupError`` when nothing resolves."""
    import importlib
    parts = key.split(".")
    for i in range(len(parts) - 1, 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ImportError:
            continue
        try:
            for attr in parts[i:]:
                obj = getattr(obj, attr)
            return obj
        except AttributeError:
            break
    raise LookupError(key)
