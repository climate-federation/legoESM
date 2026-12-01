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
        "T21"),
    "sw_latlon": (1e-13, 3.1e-10,
        "legoesm.atmosphere.dynamics.gcm.shallow_water_latlon_cgrid.CGridLatLonShallowWaterModel",
        "72x144"),
    "sw_cubed_sphere": (1e-13, 9e-07,
        "legoesm.core.fv3_duo_stepper.advance_duo_outer_step",
        "km=1 C24"),
    "sw_mpas": (1e-13, 3e-12,
        "legoesm.atmosphere.dynamics.gcm.shallow_water_mpas.MPASShallowWaterModel",
        "ico4"),
    "pe_spectral": (7.5e-12, 1.3e-11,
        "legoesm.atmosphere.dynamics.gcm.spectral_pe.SpectralPrimitiveEquationModel",
        "T21L8"),
    "pe_cubed_sphere": (1e-13, 1.7e-08,
        "legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics.FV3DuoDynamicsModel",
        "hydrostatic=True km=32 eta=cam6_l32 C36"),
    "pe_latlon": (1e-13, 1.8e-10,
        "legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid.CGridLatLonPrimitiveEquationModel",
        "36x72L8"),
    "pe_mpas": (1e-13, 8e-10,
        "legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas.MPASPrimitiveEquationModel",
        "ico4L8"),
    "nh_cubed_sphere": (1e-13, 1.6e-08,
        "legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics.FV3DuoDynamicsModel",
        "hydrostatic=False km=32 eta=cam6_l32 C36"),
    "ocean_cubed_sphere": (1e-13, 1e-13,
        "legoesm.ocean.dynamics.ocean_model.OceanModel",
        "C12L8"),
    "ocean_latlon": (1e-13, 1e-13,
        "legoesm.ocean.dynamics.ocean_model_latlon_cgrid.LatLonCGridOceanModel",
        "36x72L8"),
    "ocean_mpas": (1e-13, 1e-13,
        "legoesm.ocean.dynamics.ocean_model_mpas.MPASOceanModel",
        "ico3L8"),
    "nh_spectral": (1e-13, 4.7e-06,
        "legoesm.atmosphere.dynamics.gcm.spectral_nh.SpectralCompressibleEulerModel",
        "T21L20 semi_implicit"),
    "nh_mpas": (1e-13, 3.9e-06,
        "legoesm.atmosphere.dynamics.gcm.compressible_euler_mpas.MPASCompressibleEulerModel",
        "ico4L20"),
    "sw_cdgrid": (4.1e-07, 3.3e-07,
        "legoesm.atmosphere.dynamics.gcm.shallow_water_fv3_cdgrid.CDGridShallowWaterModel",
        "C24"),
    "sw_fv3fb": (1e-13, 1.6e-06,
        "legoesm.atmosphere.dynamics.gcm.shallow_water_fv3_cdgrid.FV3FBShallowWaterModel",
        "C16 duogrid"),
    "sw_fv3edge": (5.5e-08, 1.1e-06,
        "legoesm.atmosphere.dynamics.gcm.shallow_water_fv3_cdgrid.FV3EdgeShallowWaterModel",
        "C24"),
    "ocean_spectral": (1e-13, 1e-13,
        "legoesm.ocean.dynamics.spectral_ocean_pe.SpectralOceanModel",
        "T21L8 aquaplanet"),
    "nh_plane": (3.7e-06, None,
        "legoesm.atmosphere.dynamics.les.compressible_euler_plane.PlaneCompressibleEulerModel",
        "20x4x20"),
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
    ("legoesm.atmosphere.dynamics.gcm.shallow_water_fv3_cdgrid.CDGridShallowWaterModel", ""),
    ("legoesm.atmosphere.dynamics.gcm.shallow_water_fv3_cdgrid.FV3FBShallowWaterModel", ""),
    ("legoesm.atmosphere.dynamics.gcm.shallow_water_fv3_cdgrid.FV3EdgeShallowWaterModel", ""),
    ("legoesm.atmosphere.dynamics.les.compressible_euler_plane.PlaneCompressibleEulerModel", ""),
    ("legoesm.ocean.dynamics.ocean_model.OceanModel", ""),
    ("legoesm.ocean.dynamics.ocean_model_latlon_cgrid.LatLonCGridOceanModel", ""),
    ("legoesm.ocean.dynamics.ocean_model_mpas.MPASOceanModel", ""),
    ("legoesm.ocean.dynamics.spectral_ocean_pe.SpectralOceanModel", ""),
}


def test_registry_exemptions_are_the_frozen_ones():
    from tests.dycore_gate.registry import EXEMPT, REGISTRY
    got = {k: e.category for k, e in REGISTRY.items() if e.status == EXEMPT}
    assert got == FROZEN_EXEMPT, set(got.items()) ^ set(FROZEN_EXEMPT.items())


def test_matrix_exceptions_are_the_frozen_ones():
    from tests.dycore_gate.registry import REGISTRY
    got = {(k, v) for k, e in REGISTRY.items() for v in e.no_matrix}
    assert got == FROZEN_NO_MATRIX, got ^ FROZEN_NO_MATRIX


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
        assert (be is None) == (e is None), name
        assert be is None or be <= e, name
