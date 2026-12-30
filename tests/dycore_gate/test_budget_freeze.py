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

#: PENDING-IMPROVEMENT targets (``pending_improvement: true`` in
#: budgets.json): a NEW core whose scheme cannot reach the target values,
#: admitted by a decision per core with a measured attribution; limits
#: may only decrease (tests/dycore_gate/checks.check_budget_table).
#: An optional 5th element freezes per-component energy limits (as in
#: FROZEN_LEGACY).  The cube ocean's total energy is round-off (3e-12); the
#: part of flow and position moves by the mixing it pays for in heat.
#: pe_speedy and nh_icon left this list on 2026-12-27: both meet the target.
FROZEN_PENDING_TARGET: dict[str, tuple] = {
    "ocean_cubed_sphere": (1e-12, 5.6e-08,
        "legoesm.ocean.dynamics.ocean_model.OceanModel",
        "C12L8 cfg=4c96cad159",
        (3e-12, 5.6e-08, 1e-13)),
}

#: all measured 2026-12-27 (budgets.json has the note of each); energy
#: components: the oceans' (E, M, salt)
FROZEN_LEGACY: dict[str, tuple] = {
    "sw_spectral": (1e-13, 5e-07,
        "legoesm.atmosphere.dynamics.gcm.spectral_sw.SpectralShallowWaterModel",
        "T21 cfg=279d74188d"),
    "sw_latlon": (1e-13, 3.1e-10,
        "legoesm.atmosphere.dynamics.gcm.shallow_water_latlon_cgrid.CGridLatLonShallowWaterModel",
        "72x144 cfg=d931086142"),
    "sw_cubed_sphere": (1e-13, 9e-07,
        "legoesm.core.fv3_duo_stepper.advance_duo_outer_step",
        "km=1 C24 cfg=24dea9231d"),
    "sw_mpas": (1e-13, 2.8e-13,
        "legoesm.atmosphere.dynamics.gcm.shallow_water_mpas.MPASShallowWaterModel",
        "ico4 cfg=f4b20bf254"),
    "pe_spectral": (1e-13, 1e-13,
        "legoesm.atmosphere.dynamics.gcm.spectral_pe.SpectralPrimitiveEquationModel",
        "T21L8 cfg=075a5f08a2"),
    "pe_cubed_sphere": (1e-13, 1e-13,
        "legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics.FV3DuoDynamicsModel",
        "hydrostatic=True km=32 eta=cam6_l32 C36 cfg=ff399b8cfc"),
    "pe_latlon": (1e-13, 2.4e-11,
        "legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid.CGridLatLonPrimitiveEquationModel",
        "36x72L8 cfg=91736502ca"),
    "pe_mpas": (1e-13, 2.1e-11,
        "legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas.MPASPrimitiveEquationModel",
        "ico4L8 cfg=4fbdec878b"),
    "nh_cubed_sphere": (1e-13, 1e-13,
        "legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics.FV3DuoDynamicsModel",
        "hydrostatic=False km=32 eta=cam6_l32 C36 cfg=a7941b4007"),
    "ocean_latlon": (1e-13, 5.6e-08,
        "legoesm.ocean.dynamics.ocean_model_latlon_cgrid.LatLonCGridOceanModel",
        "36x72L8 cfg=7674cf3c4b",
        (3e-12, 5.6e-08, 1e-13)),
    "ocean_mpas": (1e-13, 5.6e-08,
        "legoesm.ocean.dynamics.ocean_model_mpas.MPASOceanModel",
        "ico3L8 cfg=7b3e91ed4e",
        (3e-12, 5.6e-08, 1e-13)),
    "nh_spectral": (1e-13, 1e-13,
        "legoesm.atmosphere.dynamics.gcm.spectral_nh.SpectralCompressibleEulerModel",
        "T21L20 cfg=7e87343ea5"),
    "nh_mpas": (1e-13, 1e-13,
        "legoesm.atmosphere.dynamics.gcm.compressible_euler_mpas.MPASCompressibleEulerModel",
        "ico4L20 cfg=7d96a693e8"),
    "ocean_spectral": (1e-13, 5.6e-08,
        "legoesm.ocean.dynamics.spectral_ocean_pe.SpectralOceanModel",
        "T21L8 aquaplanet cfg=99dd740a97",
        (3e-12, 5.6e-08, 1e-13)),
    "nh_plane": (1e-13, 1e-13,
        "legoesm.atmosphere.dynamics.les.compressible_euler_plane.PlaneCompressibleEulerModel",
        "20x4x20 cfg=b5cc94a0d4"),
    "nh_plane_spectral": (1e-13, 1.9e-10,
        "legoesm.atmosphere.dynamics.les.spectral_plane.SpectralPlaneCompressibleEulerModel",
        "20x4x20 cfg=a925e302a6"),
}

#: the reviewed exemptions (registry key -> category); a new exemption is a
#: gate change (code-owner review), never a registry edit alone
FROZEN_EXEMPT: dict[str, str] = {
    # 2026-12-28 (main #2740): steps any gated ocean model with estimated parameters
    "legoesm.da.control_vector.ParamModel": "wrapper",
    "legoesm.atmosphere.dynamics.gcm.spectral_column.SpectralColumnModel": "wrapper",
    "legoesm.atmosphere.dynamics.gcm.tracer_transport_spectral."
    "SpectralTracerTransportModel": "tracer_only",
    "legoesm.atmosphere.dynamics.shared.tracer_transport.TracerTransportModel": "tracer_only",
    "legoesm.atmosphere.dynamics.gcm.latlon_cgrid_column.LatLonCGridColumnModel": "wrapper",
    "legoesm.atmosphere.dynamics.gcm.tracer_transport_latlon."
    "TracerTransportLatLonModel": "tracer_only",
    "legoesm.atmosphere.dynamics.gcm.tracer_transport_mpas.TracerTransportMPASModel": "tracer_only",
    "legoesm.atmosphere.dynamics.gcm.fv3_duo_column.FV3DuoColumnModel": "wrapper",
    # #2754: the ICON-NH column lane delegates its dynamics to the gated
    # ICONNonhydrostaticModel (wrapper source frozen in test_registry)
    "legoesm.atmosphere.dynamics.gcm.icon_nh_column.ICONColumnModel": "wrapper",
    # VOTED 2026-12-19 (Claude, GLM): the core's icon_nh_step on 2-8 devices;
    # its serial-parity test runs in this gate's two-device CI step
    "legoesm.atmosphere.dynamics.gcm.icon_nh_spmd.ICONShardedStep": "wrapper",
    "legoesm.atmosphere.dynamics.neural.sfno_sw.SFNOShallowWaterModel": "ml_emulator",
    "legoesm.atmosphere.dynamics.neural.sfno_pe.SFNOPrimitiveEquationModel": "ml_emulator",
    "legoesm.atmosphere.dynamics.neural.ucast_pe.UCastPrimitiveEquationModel": "ml_emulator",
    "legoesm.ocean.dynamics.ocean_model_fesom.FesomOceanModel": "external_adapter",
    "legoesm.ocean.dynamics.sfno_ocean.SFNOOceanModel": "ml_emulator",
    "legoesm.atmosphere.forcing.scm.scm.SingleColumnModel": "single_column",
    "legoesm.atmosphere.idealized.radiative_convective_column."
    "RadiativeConvectiveColumn": "single_column",
    "legoesm.ocean.scm.OceanColumnModel": "single_column",
    "legoesm.land.scm.LandColumnModel": "single_column",
    "legoesm.ice.scm.IceColumnModel": "single_column",
}

#: the reviewed matrix-coverage exceptions (registry key, variant prefix)
FROZEN_NO_MATRIX: set[tuple[str, str]] = {
    ("legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics.FV3DuoDynamicsModel", "hydrostatic=False"),
    ("legoesm.atmosphere.dynamics.les.compressible_euler_plane.PlaneCompressibleEulerModel", ""),
    ("legoesm.atmosphere.dynamics.les.spectral_plane.SpectralPlaneCompressibleEulerModel", ""),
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
    ("cubed_sphere", "nonhydrostatic/legoesm_mountain_gap/height", "allowed_skip"),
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


#: config digest (``conservation_probes.config_digest``) of each built-in
#: driver row's factory PRODUCT on the minimal decks of
#: test_factory_products.py: a factory change that selects another scheme
#: (integrator, vertical form, ...) under the same class and variant is a
#: gate change, reviewed here, not a silent switch away from what the
#: probes and the matrix exercise
# Main 9d3f5f8039 (2026-12-18): six configs add/remove fields. Projecting
# each current factory config onto its old schema reproduces the old digest
# exactly: every existing resolved field is unchanged. Additions: FV3's
# w_limiter_heat_return=True, PE MPAS's ps_del4_t_ref_K=300, SPEEDY's
# mass_diagnostic_lnps_mean=None, NH MPAS's nu_div4=0 and inactive top-sponge
# settings. Removals: NH sponge_profile_shape='sin2' (now fixed), and the
# inactive spectral NH filter fields (strength=0, order=8). Limits unchanged.
# Round 3: omit None settings (approved 3-0). Four of the six formerly
# stale pins now reproduce their originals. MPAS/plane, both FV3 rows and
# SPEEDY migrate only because pre-existing unset fields are now omitted;
# all resolved values stay fixed (metadata_merged.json in the round-3 report).
FROZEN_FACTORY_CONFIGS: dict[tuple[str, str, str], str] = {
    # eight rows re-bound 2026-12-27, fields that changed: conserve_energy and
    # conserve_momentum = True (cube, ICON), conserve_momentum = True (MPAS),
    # conserve_energy_and_momentum = True (SPEEDY), p_floor and
    # dissipative_heating gone (spectral, ICON), outer_integrator ssp_rk3 ->
    # ws_rk3 (plane); main's new MPAS transport options at their defaults
    # lat-lon + MPAS rows re-bound 2026-12-13 (codex round 3): products are
    # now built under the deck's fp64 precision policy (the process default
    # is fp32, which built fp32 grids -- and made the digest depend on test
    # order).  The ONLY changes are grid-spacing-derived diffusion floats:
    # lat-lon A_h 150352.37148972717 -> 150352.36568795177; MPAS K_h /
    # nu_del2 / nu_del4(_ps) at the 8th digit.  Spectral/cube unchanged.
    # 7 rows re-bound 2026-12-13 after #2756 (moisture in buoyancy): the
    # ONLY config change is the new water declaration -- hydrostatic
    # condensate_species=(q_c, q_r, q_i, q_s, q_g); NH condensate_slots=
    # (1..5) + water_vapour_slot=0 (the canonical configs at dd882730e5 and
    # af834478ce differ in exactly those fields)
    ('hydrostatic', 'centered', 'latlon'): "a01fa4b340",
    ('hydrostatic', 'finite_volume', 'latlon'): "a01fa4b340",
    # fv3_duo rows re-bound 2026-12-13 (b8be833c1c -> 5841569936,
    # 7d342166da -> d3bce8d068): the ONLY change is the new field
    # FV3DuoConfig.d_con = 0.0 (#2748); the canonical config with d_con
    # removed hashes to the old digests exactly
    # fv3_duo rows re-bound 2026-12-18 (dee6908a78 -> b13eb365da,
    # b1005a091d -> d2e6a44653): the ONLY change is the new consv_te,
    # consv_te_adiabatic, consv_te_include_lid fields (#2978) at their off
    # defaults; without them the config hashes to the old digests exactly
    # fv3_duo rows re-bound 2026-12-28 (a54f0171a5 -> ca44290f97,
    # 0e10370da3 -> 98b4f603a8): the ONLY change is main's new fields
    # pre_remap_diag = False and d_con_limiter_width_frac = 0.1 (read only with
    # d_con > 0); without them the config hashes to the old digests exactly
    # and 2026-12-30 (-> c52d8e2f54, -> 717812a71c): only main's new field
    # p_fac = 0.0 (no pressure floor; FV3's 0.05 gave the same bits)
    ('hydrostatic', 'fv3_duo', 'cubed_sphere'): "c52d8e2f54",
    ('hydrostatic', 'latlon_cgrid', 'latlon'): "a01fa4b340",
    # re-bound 2026-12-19 (241adf1f48 -> 6b057a8a1f): vertical_form legacy ->
    # as83 (owner decision, #2977) and the new sponge_del2_base = 0.0 (off)
    ('hydrostatic', 'mpas', 'mpas'): "77c79ff079",
    ('hydrostatic', 'sfno', 'gaussian'): "dfa63db5e0",
    ('hydrostatic', 'spectral', 'gaussian'): "2f70170225",
    ('hydrostatic', 'u_cast', 'gaussian'): "6e2027f385",
    ('nonhydrostatic', 'fv3_duo', 'cubed_sphere'): "717812a71c",
    # NH MPAS + NH spectral re-bound 2026-12-14 after merging main
    # 78192ab4e4: the ONLY config change is the new defaulted fields --
    # sponge_profile_shape='sin2' (#2879, both) and spectral_filter_order=8
    # / spectral_filter_strength=0.0 (#2882, spectral); the probes' drifts
    # are unchanged to all digits
    # re-bound 2026-12-19 (d1d933d654 -> dcc2f320fa): #2900 removed the
    # unused, off-by-default fields nu_div4 and sponge_del2_top_layers/_factor
    # re-bound 2026-12-23 (dcc2f320fa -> 009fb82861): main #3040 added
    # MPASCompressibleEulerConfig.energy_fixer (the factory forwards
    # DycoreConfig.energy_fixer; False on this deck), theta_coef_3rd_order
    # = 0.25 and theta_upwind_width_ms = 1e-3; the canonical config without
    # those three fields hashes to dcc2f320fa exactly
    # re-bound 2026-12-28: conserve_energy (both, default on) and the spectral
    # core's vertical_momentum_form default "mass_flux"
    ('nonhydrostatic', 'mpas', 'mpas'): "8a9f1008ab",
    ('nonhydrostatic', 'plane', 'plane'): "a5ec155a4b",
    ('nonhydrostatic', 'spectral', 'gaussian'): "452f181cf5",
    ('shallow_water', 'centered', 'latlon'): "69b4c595ec",
    ('shallow_water', 'finite_volume', 'latlon'): "69b4c595ec",
    ('shallow_water', 'latlon_cgrid', 'latlon'): "69b4c595ec",
    ('shallow_water', 'sfno', 'gaussian'): "8ccfce88f8",
    ('shallow_water', 'spectral', 'gaussian'): "c55dbedfa5",
    # #2755 (SPEEDY, 2026-12-13): the factory builds the default
    # SpeedyDycoreConfig (the pe_speedy probe's config).  Re-bound 2026-12-29:
    # main added tracer_cell_width = 0.0, which merges no cells
    ("hydrostatic", "speedy", "gaussian"): "92363be0ee",
    # #2754 (ICON-NH, 2026-12-14): the factory's product config is the
    # nh_icon probe's (both hash to this digest)
    ("nonhydrostatic", "icon", "mpas"): "5a3de0b3ed",
}


#: Reviewed changes against a base branch that carries the gate: probe ->
#: (old, new) identity, or a manifest path -> (old, new) value
#: (checks.check_ratchet).  Empty at the first freeze.
FROZEN_VARIANT_REBINDS: dict[str, tuple[object, object]] = {}

#: Reviewed energy-diagnostic upgrades (proxy/content -> exact), the form in
#: checks._energy_upgrade_failures.  Empty at the first freeze.
FROZEN_ENERGY_UPGRADES: dict[str, dict] = {}

FROZEN_NEW_CASE_LIMITS: dict[str, dict[str, float]] = {
    # main's DCMIP-2025 gap flow, first full run 2026-12-28.  Change detectors (mean
    # rho' and theta' of a damped flow), not conserved totals; dry mass drift 4.9e-16
    "icosahedral:nonhydrostatic/dcmip2025_gap_flow/height": {
        "mass": 0.00018, "energy": 0.00027, "mode": {"mass": 'rel', "energy": 'rel'},
        "min_samples": 26, "min_days": 0.00347222, "nonfinite_ok": False},
    # #2754 ICON-NH grid (2026-12-14): the five icon cases' first budgets,
    # from the full --grid icon shim run (5/5 PASS): mass round-off (measured
    # 0.0 -> 1e-12 floor), energy the same (conserve_energy, 2026-12-27); no non-finite artifact values
    "icon:nonhydrostatic/icon_rest_topo/height": {
        "mass": 1e-12, "energy": 1e-12, "mode": {"mass": "rel", "energy": "rel"},
        "min_samples": 25, "min_days": 0.25, "nonfinite_ok": False},
    "icon:nonhydrostatic/icon_gravity_wave/height": {
        "mass": 1e-12, "energy": 1e-12, "mode": {"mass": "rel", "energy": "rel"},
        "min_samples": 21, "min_days": 0.04166667, "nonfinite_ok": False},
    "icon:nonhydrostatic/icon_jw_steady/height": {
        "mass": 1e-12, "energy": 1e-12, "mode": {"mass": "rel", "energy": "rel"},
        "min_samples": 21, "min_days": 0.97222222, "nonfinite_ok": False},
    "icon:nonhydrostatic/icon_jw_baroclinic/height": {
        "mass": 1e-12, "energy": 1e-12, "mode": {"mass": "rel", "energy": "rel"},
        "min_samples": 21, "min_days": 0.97222222, "nonfinite_ok": False},
    "icon:nonhydrostatic/icon_mountain_rossby/height": {
        "mass": 1e-12, "energy": 1e-12, "mode": {"mass": "rel", "energy": "rel"},
        "min_samples": 21, "min_days": 0.97222222, "nonfinite_ok": False},
}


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
    for name, (m, e, *_) in FROZEN_LEGACY.items():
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


#: FV3's native energy (``fv3_te``) budgets of the cube matrix rows, frozen
#: at x1.25 of the measured drift (2026-12-27) so the
#: shrink-only rule does not depend on the base manifest already carrying
#: them: grid:case -> (max, frozen x0).  The manifest must carry exactly
#: these entries, each at or under its limit, with its frozen x0.
FROZEN_FV3_TE: dict[str, tuple[float, float]] = {
    "cubed_sphere:hydrostatic/baroclinic/sigma": (1.3e-07, 1.277357238899e+24),
    "cubed_sphere:hydrostatic/baroclinic/hybrid": (1.5e-08, 1.294165999716e+24),
    "cubed_sphere:hydrostatic/baroclinic_steady/sigma": (1.3e-07, 1.277357172049e+24),
    "cubed_sphere:hydrostatic/rotated_baroclinic/hybrid": (5.5e-09, 1.294630852911e+24),
    "cubed_sphere:hydrostatic/rotated_steady/hybrid": (5.7e-09, 1.294630785408e+24),
    "cubed_sphere:hydrostatic/rest_state_topo/hybrid": (9e-09, 1.27162350105e+24),
    "cubed_sphere:hydrostatic/gravity_wave_3_1/hybrid": (9.7e-08, 5.688651266162e+19),
    "cubed_sphere:hydrostatic/inertio_gravity_3_2/hybrid": (2.3e-09, 1.558075568373e+24),
    "cubed_sphere:hydrostatic/mountain_rossby_5_0/hybrid": (1.1e-09, 1.499777155636e+24),
    "cubed_sphere:hydrostatic/rossby_haurwitz_6_0/hybrid": (8.7e-09, 1.272366338266e+24),
}


def fv3_te_freeze_failures(manifest: dict, frozen=FROZEN_FV3_TE) -> list[str]:
    got = {f"{g}:{k}": c["fv3_te"]
           for g, e in manifest["grids"].items()
           for k, c in e["cases"].items() if "fv3_te" in c}
    errs = [f"{k}: fv3_te budget removed" for k in sorted(set(frozen) - set(got))]
    errs += [f"{k}: unreviewed fv3_te budget" for k in sorted(set(got) - set(frozen))]
    for k in sorted(set(got) & set(frozen)):
        mx, x0 = frozen[k]
        if not got[k].get("max", float("inf")) <= mx:
            errs.append(f"{k}: fv3_te limit {got[k].get('max')!r} raised over {mx!r}")
        if got[k].get("x0") != x0:
            errs.append(f"{k}: fv3_te x0 changed")
    return errs


def test_fv3_te_budgets_are_the_frozen_ones():
    m = json.loads((Path(__file__).parent / "matrix_manifest.json").read_text())
    errs = fv3_te_freeze_failures(m)
    assert not errs, "\n".join(errs)


def test_planted_fv3_te_freeze_failures():
    k = next(iter(FROZEN_FV3_TE))
    g, case = k.split(":", 1)
    mx, x0 = FROZEN_FV3_TE[k]
    base = {"grids": {g: {"cases": {case: {"fv3_te": {"max": mx, "x0": x0}}}}}}
    fz = {k: (mx, x0)}
    assert fv3_te_freeze_failures(base, fz) == []
    for mut, expect in (
            (lambda c: c["fv3_te"].update(max=2 * mx), "raised"),
            (lambda c: c.pop("fv3_te"), "removed"),
            (lambda c: c["fv3_te"].update(x0=2 * x0), "x0 changed")):
        h = json.loads(json.dumps(base))
        mut(h["grids"][g]["cases"][case])
        assert any(expect in e for e in fv3_te_freeze_failures(h, fz)), expect
    h = json.loads(json.dumps(base))
    h["grids"][g]["cases"]["new"] = {"fv3_te": {"max": 1.0, "x0": 1.0}}
    assert any("unreviewed" in e for e in fv3_te_freeze_failures(h, fz))


# Reviewed dry TC2 energy, ico5/L40, dt=6 s, 300 s. The independent
# tc2_energy_1 probe and shared diagnostic agree to fp64 roundoff.
# Round 3: canonical build_grid_entry CSV statistics after #3028.
# The exact x1.25 independent true-energy gate remains mandatory.
# 2026-12-23: re-frozen fixers-OFF (main #3040 made the MPAS NH energy
# fixer default-on; it closed this budget to ~4e-10): 1.589e-6 -> 1.248e-6.
# 2026-12-26: top sponge on w only, its energy returned: 1.248e-6 -> 3.95e-8.
# 2026-12-28: closed cell by cell, and counted with the scheme's own vertical KE
# (mean of the half levels' w^2): constant to the CSV's 13 digits.
FROZEN_TC2_TOTAL_ENERGY = (0.0, 1e-12, 3.118526869771e+21)


def test_tc2_total_energy_and_theta_detector_contract():
    import json
    from pathlib import Path
    manifest = json.loads(Path(__file__).with_name("matrix_manifest.json").read_text())
    case = manifest["grids"]["icosahedral"]["cases"]["nonhydrostatic/legoesm_mountain_gap/height"]
    energy = case["nh_total_energy"]
    measured, maximum, initial = FROZEN_TC2_TOTAL_ENERGY
    assert energy["column"] == "total_energy" and energy["mode"] == "rel"
    assert energy["measured"] == measured
    assert energy["max"] == maximum == max(1.25 * measured, 1e-12)
    assert energy["x0"] == initial
    theta = case["conservation"]["energy"]
    assert theta["quantity"] == "mean_theta_prime"
    assert theta["units"] == "K" and theta["role"] == "change_detector"


def test_moving_lid_raw_energy_cap_is_frozen_and_ratchets():
    from tests.dycore_gate.checks import check_ratchet

    budget = json.loads(Path(__file__).with_name("budgets.json").read_text())
    raw = budget["probes"]["pe_latlon"]["energy_raw_rel_max"]
    # The pre-work-accounting budget remains an independent backstop.
    assert 0 < raw <= 1.8e-10
    base = {"probes": {"pe_latlon": {"energy_raw_rel_max": 1.8e-10}}}
    assert not check_ratchet(base, base, "raw energy")
    raised = {"probes": {"pe_latlon": {"energy_raw_rel_max": 3.6e-10}}}
    assert check_ratchet(base, raised, "raw energy")
    assert check_ratchet(base, {"probes": {"pe_latlon": {}}}, "raw energy")


def test_energy_upgrades_match_the_budgets_and_the_freeze():
    """Each reviewed energy-diagnostic upgrade is what budgets.json carries
    (exact diagnostic, the reviewed energy0, limits at or under the reviewed
    ones) and what FROZEN_LEGACY / FROZEN_PENDING_TARGET froze (same energy and component limits)."""
    import math
    probes = json.loads(
        Path(__file__).with_name("budgets.json").read_text())["probes"]
    for name, rev in FROZEN_ENERGY_UPGRADES.items():
        b = probes[name]
        assert b["energy_diagnostic"] == "exact", name
        assert b["deck"]["mass0"] == rev["mass0"]["head"], name
        e0 = b["deck"]["energy0"]
        assert len(e0) == len(rev["energy0"]) and all(
            x == y
            for x, y in zip(e0, rev["energy0"])), name
        assert b["energy_rel_max"] <= rev["energy_rel_max"], name
        frz = FROZEN_LEGACY.get(name) or FROZEN_PENDING_TARGET[name]
        assert frz[1] == rev["energy_rel_max"], name
        if rev["energy_component_rel_max"] is None:
            assert len(frz) == 4 and "energy_component_rel_max" not in b
            continue
        assert all(x <= y for x, y in zip(b["energy_component_rel_max"],
                                          rev["energy_component_rel_max"]))
        assert list(frz[4]) == rev["energy_component_rel_max"], name


def test_mpas_nh_rows_close_energy_in_the_scheme():
    """The configurations the matrix hands the MPAS NH core close energy cell by
    cell, never by the uniform global heating, with the anchored MASS fixer on."""
    from scripts.matrix.run_atmosphere_test_matrix import (
        mpas_nh_matrix_config)
    for case in ("tc1", "tc2a", "dcmip2025_gap_flow", "tc3"):
        c = mpas_nh_matrix_config(case, 240e3, 6.0)
        assert c.conserve_energy is True, case
        assert c.fix_mass is True and c.anchor_mass_to_initial is True, case


def test_tc2_total_energy_budget_rejects_planted_violations():
    """The frozen TC2 dry-total-energy budget, through the gate's own
    scalar check: the frozen measurement passes; the drift of the scheme
    without its cell-by-cell closure (1.2479e-6), a drift above the limit, and
    a changed initial integral each fail."""
    import json
    from pathlib import Path

    from scripts.matrix.dycore_gate import scalar_budget_failures
    case = json.loads(Path(__file__).with_name("matrix_manifest.json")
                      .read_text())["grids"]["icosahedral"]["cases"][
        "nonhydrostatic/legoesm_mountain_gap/height"]
    frozen = case["nh_total_energy"]

    def got(mx, x0=frozen["x0"]):
        return {"max": mx, "mode": "rel", "x0": x0,
                "times": list(frozen["times_days"])}

    def check(g):
        return scalar_budget_failures(frozen, g, label="dry total energy",
                                      column="total_energy")
    assert check(got(frozen["measured"])) == []
    for drift in (1.2479e-6, 1.01 * frozen["max"]):
        assert any("exceeds its budget" in e for e in check(got(drift)))
    assert any("initial integral" in e
               for e in check(got(frozen["measured"], 2 * frozen["x0"])))


def test_tc2_runner_hands_the_model_the_matrix_config(
        monkeypatch, tmp_path):
    """WIRING: the matrix's own TC2 runner (run_nonhydrostatic, icosahedral)
    builds the MPAS NH model from that config -- the model class is spied,
    the run stops at construction (ico3 to keep it cheap)."""
    import legoesm.atmosphere.dynamics.gcm.compressible_euler_mpas as cem
    import scripts.matrix.run_atmosphere_test_matrix as ratm
    seen = []

    class Stop(Exception):
        pass

    def spy(mesh, hcoord, tmetric, config, *a, **k):
        seen.append(config)
        raise Stop
    monkeypatch.setattr(cem, "MPASCompressibleEulerModel", spy)
    tc = ratm.TestCase("nonhydrostatic", "legoesm_mountain_gap", "icosahedral", "ico3",
                       "height", 300 / 86400, 300 / 86400,
                       {"test_case": "tc2a"})
    try:
        ratm.run_nonhydrostatic(tc, tmp_path, 300 / 86400)
    except Stop:
        pass
    assert len(seen) == 1, seen
    c = seen[0]
    assert c.conserve_energy is True
    assert c.fix_mass is True and c.anchor_mass_to_initial is True
    assert c.n_acoustic_substeps == 24 and c.sponge_width == 15000.0
