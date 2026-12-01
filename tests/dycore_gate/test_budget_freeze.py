"""Frozen legacy conservation debt (CODEOWNERS-protected).

``FROZEN_LEGACY[probe] = (mass_rel_max, energy_rel_max, solver, variant)``: the legacy budgets
committed on 2026-12-01 (measured max drift over the run x1.25, rounded up to
2 significant digits, floor 1e-13; fp64, fixers off; two identical runs).
A ``budgets.json`` legacy entry may only LOWER these; a probe not listed here
cannot be ``legacy`` (a new core is ``target``).  Lowering a value here after
a scheme fix is welcome; raising one is a gate change needing code-owner
review.
"""
from __future__ import annotations

import json
from pathlib import Path

from tests.dycore_gate.checks import CEILING

FROZEN_LEGACY: dict[str, tuple[float, float | None, str, str]] = {
    "sw_spectral": (1e-13, 7.4e-09,
        "legoesm.atmosphere.dynamics.gcm.spectral_sw.SpectralShallowWaterModel",
        "T21 cfg=ce54118ee5"),
    "sw_latlon": (1e-13, 3.1e-10,
        "legoesm.atmosphere.dynamics.gcm.shallow_water_latlon_cgrid.CGridLatLonShallowWaterModel",
        "72x144 cfg=03e42e28dd"),
    "sw_cubed_sphere": (1e-13, 9e-07,
        "legoesm.core.fv3_duo_stepper.advance_duo_outer_step",
        "km=1 C24 cfg=a31ad29da7"),
    "sw_mpas": (1e-13, 3e-12,
        "legoesm.atmosphere.dynamics.gcm.shallow_water_mpas.MPASShallowWaterModel",
        "ico4 cfg=a001337bc9"),
    "pe_spectral": (7.5e-12, 1.3e-11,
        "legoesm.atmosphere.dynamics.gcm.spectral_pe.SpectralPrimitiveEquationModel",
        "T21L8 cfg=0bf29f67de"),
    "pe_cubed_sphere": (1e-13, 1.7e-08,
        "legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics.FV3DuoDynamicsModel",
        "hydrostatic=True km=32 eta=cam6_l32 C36 cfg=e9e3c0680e"),
    "pe_latlon": (1e-13, 1.8e-10,
        "legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid.CGridLatLonPrimitiveEquationModel",
        "36x72L8 cfg=1304efa2ad"),
    "pe_mpas": (1e-13, 8e-10,
        "legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas.MPASPrimitiveEquationModel",
        "ico4L8 cfg=05831d961c"),
    "nh_cubed_sphere": (1e-13, 1.6e-08,
        "legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics.FV3DuoDynamicsModel",
        "hydrostatic=False km=32 eta=cam6_l32 C36 cfg=32e9d7fe13"),
    "ocean_cubed_sphere": (3.2e-08, 3.2e-08,
        "legoesm.ocean.dynamics.ocean_model.OceanModel",
        "C12L8 cfg=0b181988fc"),
    "ocean_latlon": (1e-13, 1e-13,
        "legoesm.ocean.dynamics.ocean_model_latlon_cgrid.LatLonCGridOceanModel",
        "36x72L8 cfg=4d61dea64f"),
    "ocean_mpas": (1e-13, 1e-13,
        "legoesm.ocean.dynamics.ocean_model_mpas.MPASOceanModel",
        "ico3L8 cfg=b9ad1851e8"),
    "nh_spectral": (1e-13, 4.7e-06,
        "legoesm.atmosphere.dynamics.gcm.spectral_nh.SpectralCompressibleEulerModel",
        "T21L20 cfg=9205b18f38"),
    "nh_mpas": (1e-13, 3.9e-06,
        "legoesm.atmosphere.dynamics.gcm.compressible_euler_mpas.MPASCompressibleEulerModel",
        "ico4L20 cfg=d0bae3d4fe"),
    "ocean_spectral": (1e-13, 5.5e-13,
        "legoesm.ocean.dynamics.spectral_ocean_pe.SpectralOceanModel",
        "T21L8 aquaplanet cfg=6d17fa31d8"),
    "nh_plane": (3.7e-06, None,
        "legoesm.atmosphere.dynamics.les.compressible_euler_plane.PlaneCompressibleEulerModel",
        "20x4x20 cfg=d388eeb204"),
}

#: the reviewed exemptions (registry key -> category); a new exemption is a
#: gate change (code-owner review), never a registry edit alone
FROZEN_EXEMPT: dict[str, str] = {
    "legoesm.atmosphere.dynamics.gcm.spectral_column.SpectralColumnModel": "wrapper",
    "legoesm.atmosphere.dynamics.gcm.tracer_transport_spectral."
    "SpectralTracerTransportModel": "tracer_only",
    "legoesm.atmosphere.dynamics.shared.tracer_transport.TracerTransportModel": "tracer_only",
    "legoesm.atmosphere.dynamics.gcm.latlon_cgrid_column.LatLonCGridColumnModel": "wrapper",
    "legoesm.atmosphere.dynamics.gcm.tracer_transport_latlon."
    "TracerTransportLatLonModel": "tracer_only",
    "legoesm.atmosphere.dynamics.gcm.tracer_transport_mpas.TracerTransportMPASModel": "tracer_only",
    "legoesm.atmosphere.dynamics.gcm.fv3_duo_column.FV3DuoColumnModel": "wrapper",
    "legoesm.atmosphere.dynamics.neural.sfno_sw.SFNOShallowWaterModel": "ml_emulator",
    "legoesm.atmosphere.dynamics.neural.sfno_pe.SFNOPrimitiveEquationModel": "ml_emulator",
    "legoesm.atmosphere.dynamics.neural.ucast_pe.UCastPrimitiveEquationModel": "ml_emulator",
    "legoesm.ocean.dynamics.ocean_model_fesom.FesomOceanModel": "external_adapter",
    "legoesm.ocean.dynamics.sfno_ocean.SFNOOceanModel": "ml_emulator",
}

#: the reviewed matrix-coverage exceptions (registry key, variant prefix)
FROZEN_NO_MATRIX: set[tuple[str, str]] = {
    ("legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics.FV3DuoDynamicsModel", "hydrostatic=False"),
    ("legoesm.atmosphere.dynamics.les.compressible_euler_plane.PlaneCompressibleEulerModel", ""),
    ("legoesm.ocean.dynamics.ocean_model.OceanModel", ""),
    ("legoesm.ocean.dynamics.ocean_model_latlon_cgrid.LatLonCGridOceanModel", ""),
    ("legoesm.ocean.dynamics.ocean_model_mpas.MPASOceanModel", ""),
    ("legoesm.ocean.dynamics.spectral_ocean_pe.SpectralOceanModel", ""),
}


#: the reviewed per-case matrix exceptions (grid, case, kind): SKIP
#: allowances, physical-range waivers, and cases without a conservation
#: series.  A new one (e.g. auto-generated for a new case by
#: build_grid_entry) is a gate change needing code-owner review.
FROZEN_CASE_EXCEPTIONS: set[tuple[str, str, str]] = {
    ("cubed_sphere", "hydrostatic/amip/hybrid", "allowed_skip"),
    ("cubed_sphere", "hydrostatic/baroclinic/hybrid", "range_waivers"),
    ("cubed_sphere", "hydrostatic/dcmip_transport_11/sigma", "no_conservation"),
    ("cubed_sphere", "hydrostatic/dcmip_transport_12/sigma", "no_conservation"),
    ("cubed_sphere", "hydrostatic/dcmip_transport_13/hybrid", "no_conservation"),
    ("cubed_sphere", "hydrostatic/rest_state_topo/hybrid", "range_waivers"),
    ("cubed_sphere", "hydrostatic/rossby_haurwitz_6_0/hybrid", "range_waivers"),
    ("cubed_sphere", "hydrostatic/rotated_baroclinic/hybrid", "range_waivers"),
    ("cubed_sphere", "hydrostatic/rotated_steady/hybrid", "range_waivers"),
    ("cubed_sphere", "nonhydrostatic/dcmip_tc1/height", "allowed_skip"),
    ("cubed_sphere", "nonhydrostatic/dcmip_tc2/height", "allowed_skip"),
    ("cubed_sphere", "nonhydrostatic/dcmip_tc3/height", "allowed_skip"),
    ("icosahedral", "hydrostatic/baroclinic/hybrid", "range_waivers"),
    ("icosahedral", "hydrostatic/dcmip_transport_11/sigma", "no_conservation"),
    ("icosahedral", "hydrostatic/dcmip_transport_12/sigma", "no_conservation"),
    ("icosahedral", "hydrostatic/dcmip_transport_13/hybrid", "no_conservation"),
    ("icosahedral", "hydrostatic/rest_state_topo/hybrid", "range_waivers"),
    ("icosahedral", "hydrostatic/rossby_haurwitz_6_0/hybrid", "range_waivers"),
    ("icosahedral", "hydrostatic/rotated_baroclinic/hybrid", "range_waivers"),
    ("icosahedral", "hydrostatic/rotated_steady/hybrid", "range_waivers"),
    ("latlon", "hydrostatic/baroclinic/hybrid", "range_waivers"),
    ("latlon", "hydrostatic/dcmip_transport_11/sigma", "no_conservation"),
    ("latlon", "hydrostatic/dcmip_transport_12/sigma", "no_conservation"),
    ("latlon", "hydrostatic/dcmip_transport_13/hybrid", "no_conservation"),
    ("latlon", "hydrostatic/rest_state_topo/hybrid", "range_waivers"),
    ("latlon", "hydrostatic/rossby_haurwitz_6_0/hybrid", "range_waivers"),
    ("latlon", "hydrostatic/rotated_baroclinic/hybrid", "range_waivers"),
    ("latlon", "hydrostatic/rotated_steady/hybrid", "range_waivers"),
    ("spectral", "hydrostatic/baroclinic/hybrid", "range_waivers"),
    ("spectral", "hydrostatic/dcmip_transport_11/sigma", "no_conservation"),
    ("spectral", "hydrostatic/dcmip_transport_12/sigma", "no_conservation"),
    ("spectral", "hydrostatic/dcmip_transport_13/hybrid", "no_conservation"),
    ("spectral", "hydrostatic/rest_state_topo/hybrid", "range_waivers"),
    ("spectral", "hydrostatic/rossby_haurwitz_6_0/hybrid", "range_waivers"),
    ("spectral", "hydrostatic/rotated_baroclinic/hybrid", "range_waivers"),
    ("spectral", "hydrostatic/rotated_steady/hybrid", "range_waivers"),
}


def manifest_case_exceptions(manifest) -> set[tuple[str, str, str]]:
    return {(g, k, kind) for g, e in manifest["grids"].items()
            for k, c in e["cases"].items()
            for kind in ("allowed_skip", "range_waivers", "no_conservation")
            if kind in c}


def test_manifest_case_exceptions_are_the_frozen_ones():
    manifest = json.loads(
        Path(__file__).with_name("matrix_manifest.json").read_text())
    got = manifest_case_exceptions(manifest)
    assert got <= FROZEN_CASE_EXCEPTIONS, sorted(got - FROZEN_CASE_EXCEPTIONS)


def test_planted_new_case_exception_fails():
    manifest = {"grids": {"latlon": {"cases": {
        "hydrostatic/new_case/sigma": {"range_waivers": {}},
        "hydrostatic/clean/sigma": {"conservation": {}}}}}}
    got = manifest_case_exceptions(manifest)
    assert got - FROZEN_CASE_EXCEPTIONS == {
        ("latlon", "hydrostatic/new_case/sigma", "range_waivers")}


def test_registry_exemptions_are_the_frozen_ones():
    from tests.dycore_gate.registry import EXEMPT, REGISTRY
    got = {k: e.category for k, e in REGISTRY.items() if e.status == EXEMPT}
    # exemptions may only shrink (a new one is a gate change)
    assert set(got.items()) <= set(FROZEN_EXEMPT.items()), (
        set(got.items()) - set(FROZEN_EXEMPT.items()))


def test_matrix_exceptions_are_the_frozen_ones():
    from tests.dycore_gate.registry import REGISTRY
    got = {(k, v) for k, e in REGISTRY.items() for v in e.no_matrix}
    assert got <= FROZEN_NO_MATRIX, got - FROZEN_NO_MATRIX


def test_frozen_values_are_under_the_ceiling():
    for name, (m, e, _, _) in FROZEN_LEGACY.items():
        assert 0 < m <= CEILING, name
        assert e is None or 0 < e <= CEILING, name


def test_budgets_json_legacy_entries_match_the_freeze():
    """Every legacy budget is listed here and not above its frozen value
    (the policy check in test_conservation_budgets repeats this through the
    checker; this one reads the committed file directly)."""
    probes = json.loads(
        Path(__file__).with_name("budgets.json").read_text())["probes"]
    for name, b in probes.items():
        if b["kind"] != "legacy":
            continue
        assert name in FROZEN_LEGACY, f"{name}: new legacy entry"
        m, e = FROZEN_LEGACY[name][:2]
        assert b["mass_rel_max"] <= m, name
        be = b["energy_rel_max"]
        if e is not None:               # an ungated energy may become gated
            assert be is not None and be <= e, name
