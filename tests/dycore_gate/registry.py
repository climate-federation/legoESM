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
* ``EXEMPT``: a category in :data:`EXEMPT_CATEGORIES` and a written reason.

A new dycore is accepted only once it is GATED with ``target`` budgets
(``budgets.json``); see ``docs/dycore_acceptance.md``.
"""
from __future__ import annotations

from typing import NamedTuple

GATED = "GATED"
EXEMPT = "EXEMPT"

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
}

#: the discovery backstop's roots
DISCOVERY_ROOTS = ("legoesm.atmosphere.dynamics.gcm", "legoesm.ocean.dynamics")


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


_G = "legoesm.atmosphere.dynamics.gcm."
_N = "legoesm.atmosphere.dynamics.neural."
_O = "legoesm.ocean.dynamics."

_OCEAN_NO_MATRIX = {"": "ocean core: the atmosphere matrix does not run it; "
                        "the ocean test matrix is not gated (open debt)"}

REGISTRY: dict[str, Entry] = {
    # ---- spectral (Gaussian) -------------------------------------------
    _G + "spectral_sw.SpectralShallowWaterModel":
        Entry(GATED, {"": ("sw_spectral",)}, "spectral"),
    _G + "spectral_pe.SpectralPrimitiveEquationModel":
        Entry(GATED, {"": ("pe_spectral",)}, "spectral"),
    _G + "spectral_nh.SpectralCompressibleEulerModel":
        Entry(GATED, {"": ("nh_spectral",)}, "spectral"),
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
        Entry(GATED, {"": ("sw_latlon",)}, "latlon"),
    _G + "primitive_eq_latlon_cgrid.CGridLatLonPrimitiveEquationModel":
        Entry(GATED, {"": ("pe_latlon",)}, "latlon"),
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
        Entry(GATED, {"": ("sw_mpas",)}, "icosahedral"),
    _G + "primitive_eq_mpas.MPASPrimitiveEquationModel":
        Entry(GATED, {"": ("pe_mpas",)}, "icosahedral"),
    _G + "compressible_euler_mpas.MPASCompressibleEulerModel":
        Entry(GATED, {"": ("nh_mpas",)}, "icosahedral"),
    _G + "tracer_transport_mpas.TracerTransportMPASModel":
        Entry(EXEMPT, category="tracer_only",
              reason="prescribed-wind passive tracer transport (DCMIP 1-x)"),
    # ---- FV3 duo cubed sphere ------------------------------------------
    "legoesm.core.fv3_duo_stepper.advance_duo_outer_step":
        Entry(GATED, {"": ("sw_cubed_sphere",)}, "cubed_sphere",
              reason="the cube matrix's shallow-water lane (km=1 duo "
                     "stepper; a function, not a class)"),
    _G + "fv3_duo_dynamics.FV3DuoDynamicsModel":
        Entry(GATED, {"hydrostatic=True": ("pe_cubed_sphere",),
                      "hydrostatic=False": ("nh_cubed_sphere",)},
              "cubed_sphere",
              reason="one solver, a static hydrostatic switch",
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
    # legacy cube SW cores (not driver-reachable; CDGrid/Edge also build the
    # cube ocean's SW barotropic option)
    _G + "shallow_water_fv3_cdgrid.CDGridShallowWaterModel":
        Entry(GATED, {"": ("sw_cdgrid",)}, None,
              no_matrix={"": "legacy cube SW core, not driver-reachable; "
                         "the cube matrix runs the FV3 duo stepper (open "
                         "debt)"}),
    _G + "shallow_water_fv3_cdgrid.FV3FBShallowWaterModel":
        Entry(GATED, {"": ("sw_fv3fb",)}, None,
              no_matrix={"": "legacy cube SW core, not driver-reachable; "
                         "the cube matrix runs the FV3 duo stepper (open "
                         "debt)"}),
    _G + "shallow_water_fv3_cdgrid.FV3EdgeShallowWaterModel":
        Entry(GATED, {"": ("sw_fv3edge",)}, None,
              no_matrix={"": "legacy cube SW core, not driver-reachable; "
                         "the cube matrix runs the FV3 duo stepper (open "
                         "debt)"}),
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
              no_matrix={"": "doubly-periodic plane core: the global "
                         "atmosphere matrix has no plane grid; the LES suite "
                         "is not gated (open debt)"}),
    # ---- ocean ---------------------------------------------------------
    _O + "ocean_model.OceanModel":
        Entry(GATED, {"": ("ocean_cubed_sphere",)}, None, no_matrix=_OCEAN_NO_MATRIX),
    _O + "ocean_model_latlon_cgrid.LatLonCGridOceanModel":
        Entry(GATED, {"": ("ocean_latlon",)}, None, no_matrix=_OCEAN_NO_MATRIX),
    _O + "ocean_model_mpas.MPASOceanModel":
        Entry(GATED, {"": ("ocean_mpas",)}, None, no_matrix=_OCEAN_NO_MATRIX),
    _O + "ocean_model_fesom.FesomOceanModel":
        Entry(EXEMPT, category="external_adapter",
              reason="FESOM2-JAX (fesom_jax, optional, not installed with "
                     "legoESM: require_fesom_jax raises ImportError) behind "
                     "the legoESM state/grid seams; open item: a probe run "
                     "where fesom_jax is installed"),
    _O + "spectral_ocean_pe.SpectralOceanModel":
        Entry(GATED, {"": ("ocean_spectral",)}, None,
              no_matrix=_OCEAN_NO_MATRIX,
              reason="probed as an aquaplanet: with land the model is "
                     "documented unsupported (issue #99) and drifts 4e-5, "
                     "above the gate ceiling (recorded debt)"),
    _O + "sfno_ocean.SFNOOceanModel":
        Entry(EXEMPT, category="ml_emulator", reason="SFNO ocean emulator"),
}

#: driver solver names (``component_factory._DRIVER_SUPPORTED`` values) ->
#: the registry entry the factory builds for it
DRIVER_SOLVERS: dict[str, str] = {
    "spectral_shallow_water": _G + "spectral_sw.SpectralShallowWaterModel",
    "spectral_primitive_equations":
        _G + "spectral_pe.SpectralPrimitiveEquationModel",
    "spectral_compressible_euler":
        _G + "spectral_nh.SpectralCompressibleEulerModel",
    "latlon_cgrid_shallow_water":
        _G + "shallow_water_latlon_cgrid.CGridLatLonShallowWaterModel",
    "latlon_cgrid_primitive_equations":
        _G + "primitive_eq_latlon_cgrid.CGridLatLonPrimitiveEquationModel",
    "mpas_primitive_equations":
        _G + "primitive_eq_mpas.MPASPrimitiveEquationModel",
    "mpas_compressible_euler":
        _G + "compressible_euler_mpas.MPASCompressibleEulerModel",
    "fv3_duo_primitive_equations":
        _G + "fv3_duo_dynamics.FV3DuoDynamicsModel",
    "plane_compressible_euler":
        "legoesm.atmosphere.dynamics.les.compressible_euler_plane."
        "PlaneCompressibleEulerModel",
    "sfno_shallow_water": _N + "sfno_sw.SFNOShallowWaterModel",
    "sfno_primitive_equations": _N + "sfno_pe.SFNOPrimitiveEquationModel",
    "ucast_primitive_equations": _N + "ucast_pe.UCastPrimitiveEquationModel",
}


def short_names() -> dict[str, str]:
    """Class short name -> registry key (short names must be unique)."""
    out: dict[str, str] = {}
    for key in REGISTRY:
        short = key.rsplit(".", 1)[1]
        if short in out:
            raise ValueError(f"ambiguous registry short name {short!r}")
        out[short] = key
    return out
