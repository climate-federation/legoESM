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
#: admitted by a user decision per core with a measured attribution; limits
#: may only decrease (tests/dycore_gate/checks.check_budget_table).
#: pe_speedy: user decision 2026-12-01 (docs/speedy_dycore.md, "treated
#: like ICON-NH"); energy only since 2026-12-19: main #2823 made its mass
#: round-off (2.9e-15; it was 1.18e-9), so mass is at the 1e-12 target.
#: Energy (proxy) measured 5.025443540e-10 (was 6.786227545e-10), x1.25
#: rounded up to 2 significant digits
#: an optional 5th element freezes per-component energy limits (as in
#: FROZEN_LEGACY)
FROZEN_PENDING_TARGET: dict[str, tuple] = {
    "pe_speedy": (1e-12, 6.3e-10,
        "legoesm.atmosphere.dynamics.gcm.speedy_pe.SpeedyPrimitiveEquationModel",
        "T30L8 cfg=220dc53251"),
    # ICON-NH (main #2754): energy only; mass meets the 1e-12 target
    "nh_icon": (1e-12, 2.7e-06,
        "legoesm.atmosphere.dynamics.gcm.icon_nh.ICONNonhydrostaticModel",
        "icon3L20 cfg=ff009a9a51"),
    # Cube ocean on the FV3 duo barotropic core (main, 2026-12): a new core,
    # so its legacy entry is gone. VOTED 2026-12-19 (Claude, GLM): mass at the
    # 1e-12 target; heat/salt content drift held at measured x1.25.
    # Re-frozen 2026-12-23 on its EXACT energy (FROZEN_ENERGY_UPGRADES):
    # components (E, heat, salt), E x1.25 of its measurement (2.02e-8),
    # heat and salt at their previous frozen 4.3e-11.
    "ocean_cubed_sphere": (1e-12, 2.6e-08,
        "legoesm.ocean.dynamics.ocean_model.OceanModel",
        "C12L8 cfg=9c26f917bd",
        (2.6e-08, 4.3e-11, 4.3e-11)),
}

FROZEN_LEGACY: dict[str, tuple[float, float | None, str, str]] = {
    "sw_spectral": (1e-13, 7.4e-09,
        "legoesm.atmosphere.dynamics.gcm.spectral_sw.SpectralShallowWaterModel",
        "T21 cfg=aaa87a59c0"),
    "sw_latlon": (1e-13, 3.1e-10,
        "legoesm.atmosphere.dynamics.gcm.shallow_water_latlon_cgrid.CGridLatLonShallowWaterModel",
        "72x144 cfg=d805ee2eea"),
    "sw_cubed_sphere": (1e-13, 9e-07,
        "legoesm.core.fv3_duo_stepper.advance_duo_outer_step",
        "km=1 C24 cfg=a916a96e4b"),
    # energy lowered 3e-12 -> 2.8e-13 2026-12-22: probe dt halved (the old
    # deck measured time truncation)
    "sw_mpas": (1e-13, 2.8e-13,
        "legoesm.atmosphere.dynamics.gcm.shallow_water_mpas.MPASShallowWaterModel",
        "ico4 cfg=3923a554c4"),
    "pe_spectral": (7.5e-12, 1.3e-11,
        "legoesm.atmosphere.dynamics.gcm.spectral_pe.SpectralPrimitiveEquationModel",
        "T21L8 cfg=c46a2c38f9"),
    # pe/nh_cubed_sphere variants re-bound 2026-12-02 (696756b95b ->
    # 81052a85e3, f44f6f72b4 -> 0c3199cbbb): #2748 added FV3DuoConfig.d_con
    # (and its step code), so the digest moved; at the probe's d_con = 0 the
    # run is BITWISE the frozen one (mass and energy max drift identical to
    # every digit: 1.6096006808988932e-16 / 1.2880113400840255e-08 and
    # 3.2192013617977865e-16 / 1.2769071499750496e-08).  Limits unchanged.
    # 2026-12-13 merge of upstream/main b8b5ffc843 re-bound 12 more digests
    # (nh_mpas, nh_spectral, ocean_latlon/mpas/spectral, pe_latlon/mpas/
    # spectral, sw_cubed_sphere/latlon/mpas/spectral): main added reachable
    # defaults/helpers (acoustic-scan ``unroll=1``, static-terrain pinning
    # #2704, sharded-step options), so the code digest moved; every probe's
    # max mass AND energy drift is identical to the frozen ``measured``
    # value to every printed digit (fp64, fixers off).  Limits unchanged.
    # 2026-12-13 merge of main 967e59df9f (#2756, moisture in buoyancy)
    # re-bound pe_latlon/mpas/spectral and nh_mpas/spectral again (the moist
    # T_rho / theta_m helpers are reachable from the step); with no water
    # the dry path is bitwise: every drift identical to all digits.
    # pe/nh_cubed_sphere re-frozen 2026-12-13 on the (H, te0_2d) energy
    # pair (H = te + p_top*Phi_top, the constant-lid conserved form; codex
    # round 1 of 2026-12-13): max drift 2.504e-08 / 2.460e-08 (H), te alone
    # 1.29e-08 / 1.28e-08 as before.  Each component keeps its own limit
    # (H, te0_2d): H frozen x1.25 from its first measurement, te0_2d at
    # its PREVIOUS frozen limit (1.7e-08 / 1.6e-08), so the new H bound
    # cannot loosen te0_2d (codex round 2)
    "pe_cubed_sphere": (1e-13, 3.2e-08,
        "legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics.FV3DuoDynamicsModel",
        "hydrostatic=True km=32 eta=cam6_l32 C36 cfg=f5faf43daa",
        (3.2e-08, 1.7e-08)),
    "pe_latlon": (1e-13, 2.4e-11,
        "legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid.CGridLatLonPrimitiveEquationModel",
        "36x72L8 cfg=389d8ab43e"),
    "pe_mpas": (1e-13, 8e-10,
        "legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas.MPASPrimitiveEquationModel",
        "ico4L8 cfg=e3c938ee60"),
    # nh_cubed_sphere and the ocean probes re-frozen on their EXACT energy
    # (FROZEN_ENERGY_UPGRADES below; the proxy/content limits measured
    # another quantity): the energy limit is the max of the component
    # limits, each x1.25 of its measurement (ocean heat and salt at their
    # previous frozen limit)
    "nh_cubed_sphere": (1e-13, 3.3e-08,
        "legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics.FV3DuoDynamicsModel",
        "hydrostatic=False km=32 eta=cam6_l32 C36 cfg=134499f602",
        (3.3e-08, 1.8e-08)),
    "ocean_latlon": (1e-13, 2.5e-08,
        "legoesm.ocean.dynamics.ocean_model_latlon_cgrid.LatLonCGridOceanModel",
        "36x72L8 cfg=3be5ff9140",
        (2.5e-08, 1e-13, 1e-13)),
    # re-bound 2026-12-13 (main 7092460cda: shared (T,S) vertical-mixing
    # factorization); mass/heat-salt drifts identical to all 17 digits
    "ocean_mpas": (1e-13, 2.6e-08,
        "legoesm.ocean.dynamics.ocean_model_mpas.MPASOceanModel",
        "ico3L8 cfg=958d37bea2",
        (2.6e-08, 1e-13, 1e-13)),
    "nh_spectral": (1e-13, 8e-13,
        "legoesm.atmosphere.dynamics.gcm.spectral_nh.SpectralCompressibleEulerModel",
        "T21L20 cfg=5b0a9e9734"),
    "nh_mpas": (1e-13, 2.1e-11,
        "legoesm.atmosphere.dynamics.gcm.compressible_euler_mpas.MPASCompressibleEulerModel",
        "ico4L20 cfg=17da14de07"),
    "ocean_spectral": (1e-13, 5.7e-08,
        "legoesm.ocean.dynamics.spectral_ocean_pe.SpectralOceanModel",
        "T21L8 aquaplanet cfg=339c2bba63",
        (5.7e-08, 5.5e-13, 5.5e-13)),
    "nh_plane": (1e-13, 3.1e-08,
        "legoesm.atmosphere.dynamics.les.compressible_euler_plane.PlaneCompressibleEulerModel",
        "20x4x20 cfg=aa1751d8e7"),
    "nh_plane_spectral": (1e-13, 3.1e-08,
        "legoesm.atmosphere.dynamics.les.spectral_plane.SpectralPlaneCompressibleEulerModel",
        "20x4x20 cfg=98ab60e457"),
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
    ('hydrostatic', 'fv3_duo', 'cubed_sphere'): "f1a4b7fcef",
    ('hydrostatic', 'latlon_cgrid', 'latlon'): "a01fa4b340",
    # re-bound 2026-12-19 (241adf1f48 -> 6b057a8a1f): vertical_form legacy ->
    # as83 (owner decision, #2977) and the new sponge_del2_base = 0.0 (off)
    ('hydrostatic', 'mpas', 'mpas'): "4874acf7ec",
    ('hydrostatic', 'sfno', 'gaussian'): "bf81360359",
    ('hydrostatic', 'spectral', 'gaussian'): "ee9ce05418",
    ('hydrostatic', 'u_cast', 'gaussian'): "6e2027f385",
    ('nonhydrostatic', 'fv3_duo', 'cubed_sphere'): "c8d4aa93fd",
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
    ('nonhydrostatic', 'mpas', 'mpas'): "371053e263",
    ('nonhydrostatic', 'plane', 'plane'): "45f3752a4c",
    ('nonhydrostatic', 'spectral', 'gaussian'): "801196228c",
    ('shallow_water', 'centered', 'latlon'): "69b4c595ec",
    ('shallow_water', 'finite_volume', 'latlon'): "69b4c595ec",
    ('shallow_water', 'latlon_cgrid', 'latlon'): "69b4c595ec",
    ('shallow_water', 'sfno', 'gaussian'): "d1b3abea02",
    ('shallow_water', 'spectral', 'gaussian'): "c55dbedfa5",
    # #2755 (SPEEDY, 2026-12-13): the factory builds the default
    # SpeedyDycoreConfig (the pe_speedy probe's config)
    ("hydrostatic", "speedy", "gaussian"): "bb89dfb10e",
    # #2754 (ICON-NH, 2026-12-14): the factory's product config is the
    # nh_icon probe's (both hash to this digest)
    ("nonhydrostatic", "icon", "mpas"): "dd3a426c3a",
}


#: reviewed entry for a matrix case's FIRST conservation budget,
#: ``"grid:case_key" -> {"mass": max, "energy": max, "mode": {"mass": "rel",
#: "energy": "rel"}, "min_samples": n, "min_days": d, "nonfinite_ok": bool}``:
#: the manifest limit (derived from the candidate's own run) may not exceed
#: it, and the run may not be shorter or use another drift mode
# Exact previous-head -> current identity re-binds (2026-12-18): reviewed
# 8c3056a69e plus main 9d3f5f8039, Python 3.11 / JAX 0.10.0, pytest imports.
# Code-constant fingerprints vary with CPython folding and import-time dtype
# defaults: even unchanged reviewed source did not reproduce its unversioned
# old pins in the available 3.11/3.14 environments. Both source revisions were
# therefore stepped on the original decks and checked against EVERY original
# numerical/deck/component bound before this refresh: 19/19 per revision.
# No limits, IC/deck contracts, solver classes or legacy eligibility changed.
# Main's delegate changes include FV3 heat-return forwarding, MPAS NH's base/
# terrain interface, removal of inactive NH filtering, and shared PE helpers.
# The preceding a642c7dd07 -> 78192ab4e4 lineage remains in commit 8c3056a69e;
# these pairs apply only to the current previous-head -> candidate migration.
# 2026-12-19, main 9d3f5f8039 -> dd80ec00fe: six pairs (nh_icon, nh_mpas,
# ocean_mpas, pe_mpas, sw_cubed_sphere, sw_mpas). Both trees were stepped:
# drifts and initial integrals are identical to every digit. What changed:
# mesh field tofd_sgh30 = None, sponge_del2_base = 0 (off), terrain-drag and
# land diagnostic names, ICON's halo hook (None), the batched duo lane (off).
# 2026-12-19, main dd80ec00fe -> bb64ca2248 (#2975 equal-value refactor and
# #2900): seven pairs (nh_mpas, ocean_latlon, ocean_mpas, pe_latlon, pe_mpas,
# pe_spectral, sw_mpas). All 19 probes were stepped in both trees: every
# drift and initial integral is identical to every digit. Limits unchanged.
# 2026-12-22 round 2: reviewed source 50963910df and the merged tree
# stepped all 19 original decks. All 2,644 raw state arrays and every finite
# diagnostic integral are identical. The 18 exact prior-pin -> current-pin
# pairs supersede historical migrations; NH cube stays held. No numeric,
# component or deck bound changes. NH-cube's historical stored energy maximum
# differs from BOTH controlled reruns by 2.0677494346153102e-16; its pin and
# stored payload were retained in round 2. Round 3 explicitly rebinds the pin
# while retaining that payload; source-paired NH-cube raw states still match.
# The delegate scanner now uses minimum-depth traversal, keeping depth4
# and cap400; four-seed and canonical pytest controls verify the identities.
# budgets.json identity_context is HISTORICAL provenance of the stored
# numeric payloads, intentionally retained. Current rebind evidence uses the
# supplied CPython3.14.6 environment; Python3.11 CI portability is UNMEASURED.
# No CI runtime/config change is made. Full provenance is in the rebind
# commit message and its round-2 report.
# Pending-improvement targets use this same exact-pair check, as legacy does.
# Round 3: all 19 probes rechecked with FP64 set before construction.
# Five cores changed numerically within existing limits (#3028, #3021); all
# numerical payloads remain historical. See docs/dycore_gate_round3.md.
FROZEN_VARIANT_REBINDS: dict[str, tuple[object, object]] = {
    # Round 3 explicitly includes NH cube; stored numbers and limits stay fixed.
    'nh_cubed_sphere': ('hydrostatic=False km=32 eta=cam6_l32 C36 cfg=87f0d68e7d', 'hydrostatic=False km=32 eta=cam6_l32 C36 cfg=134499f602'),
    'nh_icon': ('icon3L20 cfg=895335f212', 'icon3L20 cfg=ff009a9a51'),
    # 2026-12-23 (true-energy re-land on 33ca35548c): main #3040 added a
    # default-on MPAS NH energy_fixer (the probe now steps it OFF) and moved
    # the TC1 initial mass by 9.3e-11 relative; main #2888 withdrew three
    # spectral NH config fields.  Stored limits stay fixed.
    'nh_mpas': ('ico4L20 cfg=f93b80305b', 'ico4L20 cfg=17da14de07'),
    '/probes/nh_mpas/deck/mass0': (5.276444089604028e+18,
                                   5.276444090093085e+18),
    'nh_plane': ('20x4x20 cfg=ce5ee51073', '20x4x20 cfg=aa1751d8e7'),
    'nh_spectral': ('T21L20 cfg=27b858e4c7', 'T21L20 cfg=5b0a9e9734'),
    'ocean_latlon': ('36x72L8 cfg=a42c9527a5', '36x72L8 cfg=3be5ff9140'),
    'ocean_mpas': ('ico3L8 cfg=131f57e7f8', 'ico3L8 cfg=958d37bea2'),
    'ocean_spectral': ('T21L8 aquaplanet cfg=c8aed49648', 'T21L8 aquaplanet cfg=339c2bba63'),
    'pe_cubed_sphere': ('hydrostatic=True km=32 eta=cam6_l32 C36 cfg=d18e268768', 'hydrostatic=True km=32 eta=cam6_l32 C36 cfg=f5faf43daa'),
    'pe_latlon': ('36x72L8 cfg=68c509e705', '36x72L8 cfg=389d8ab43e'),
    'pe_mpas': ('ico4L8 cfg=48a8f4fa03', 'ico4L8 cfg=e3c938ee60'),
    'pe_spectral': ('T21L8 cfg=f495d94890', 'T21L8 cfg=c46a2c38f9'),
    'sw_cubed_sphere': ('km=1 C24 cfg=565084eb8a', 'km=1 C24 cfg=a916a96e4b'),
    'sw_latlon': ('72x144 cfg=256667f17e', '72x144 cfg=d805ee2eea'),
    'sw_mpas': ('ico4 cfg=315f4dddfb', 'ico4 cfg=3923a554c4'),
    'sw_spectral': ('T21 cfg=fd80938fb0', 'T21 cfg=aaa87a59c0'),
    '/grids/icosahedral/cases/nonhydrostatic/dcmip_tc2/height/conservation/energy': (
        {'max': 0.0068,
         'measured': 0.005406433340839,
         'min': 0.0027032166704195,
         'mode': 'abs',
         'quantity': 'mean_theta_prime',
         'role': 'change_detector',
         'units': 'K',
         'x0': 0.0},
        {'max': 0.0069,
         'measured': 0.005490077301308,
         'min': 0.002745038650654,
         'mode': 'abs',
         'quantity': 'mean_theta_prime',
         'role': 'change_detector',
         'units': 'K',
         'x0': 0.0},
    ),
    '/grids/icosahedral/cases/nonhydrostatic/dcmip_tc2/height/artifacts/mean_timeseries.csv/columns': (
        ['step', 'time_days', 'max_abs_w', 'mean_theta_prime', 'mean_rho_prime', 'mass'],
        ['step',
         'time_days',
         'max_abs_w',
         'mean_theta_prime',
         'mean_rho_prime',
         'mass',
         'total_energy'],
    ),
    'nh_plane_spectral': ('20x4x20 cfg=a0c4838dd2', '20x4x20 cfg=98ab60e457'),
    'ocean_cubed_sphere': ('C12L8 cfg=c9ee5ce388', 'C12L8 cfg=9c26f917bd'),
    'pe_speedy': ('T30L8 cfg=c169a3fd7b', 'T30L8 cfg=220dc53251'),
}

#: REVIEWED energy-diagnostic upgrades (proxy/content -> exact), 2026-12-23
#: (``base``: the reviewed SOURCE energy fields on the ratchet base; an
#: upgrade whose base differs -- e.g. a later tightening -- is not admitted;
#: ``schedule`` / ``identity``: the deck n_steps/dt both sides must run and
#: the head's measured solver/variant the limits were calibrated on;
#: ``mass0``: the base and head decks' initial mass, exactly):
#: the exact energy is another quantity, so its limits and deck energy0
#: re-freeze (checks._energy_upgrade_failures admits exactly these against
#: the ratchet base).  energy0 = the probe's initial (component) integrals;
#: limits measured x1.25, rounded up to 2 significant digits (2 identical
#: fp64 CPU runs; ocean heat/salt at their previous limit).  Measured:
#: nh_cubed_sphere (H, te) 2.6385910995e-08 / 1.4132487263e-08 (NH form;
#: hydrostatic-form proxy 2.46e-08 / 1.28e-08); ocean E 1.9707336117e-08
#: (lat-lon), 2.0308780801e-08 (MPAS), 4.5152074515e-08 (spectral),
#: 2.0217722436e-08 (cube, a pending-improvement target).  nh_spectral is
#: upgraded with UNCHANGED energy0 and limit (pi' = 0 at the TC1 IC), so it
#: needs no entry; nh_mpas (3.1160469474e-06) keeps its limit but its
#: energy0 moved with main's initializer.
FROZEN_ENERGY_UPGRADES: dict[str, dict] = {
    "nh_cubed_sphere": {
        "schedule": {"n_steps": 12, "dt": 1920.0},
        "mass0": {"base": 5.089461067713464e+19, "head": 5.089461067713464e+19},
        "identity": ["legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics.FV3DuoDynamicsModel",
                     "hydrostatic=False km=32 eta=cam6_l32 C36 cfg=134499f602"],
        "base": {"energy_diagnostic": "proxy", "energy_rel_max": 3.1e-08,
                 "energy_component_rel_max": [3.1e-08, 1.6e-08],
                 "energy0": [1.2982010895023112e+24, 1.2941659997155587e+24]},
        "energy0": [1.298940215370745e+24, 1.2949051255839953e+24],
        "energy_rel_max": 3.3e-08,
        "energy_component_rel_max": [3.3e-08, 1.8e-08]},
    "ocean_latlon": {
        "schedule": {"n_steps": 20, "dt": 600.0},
        "mass0": {"base": 2.762934689169492e+18, "head": 2.762934689169492e+18},
        "identity": ["legoesm.ocean.dynamics.ocean_model_latlon_cgrid.LatLonCGridOceanModel",
                     "36x72L8 cfg=3be5ff9140"],
        "base": {"energy_diagnostic": "content", "energy_rel_max": 1e-13,
                 "energy_component_rel_max": None,
                 "energy0": [1.761059515822075e+19, 9.670333113640403e+19]},
        "energy0": [-8.260798170703629e+23, 1.761059515822075e+19,
                    9.670333113640403e+19],
        "energy_rel_max": 2.5e-08,
        "energy_component_rel_max": [2.5e-08, 1e-13, 1e-13]},
    "ocean_mpas": {
        "schedule": {"n_steps": 20, "dt": 600.0},
        "mass0": {"base": 2.743293481222204e+18, "head": 2.743293481222204e+18},
        "identity": ["legoesm.ocean.dynamics.ocean_model_mpas.MPASOceanModel",
                     "ico3L8 cfg=958d37bea2"],
        "base": {"energy_diagnostic": "content", "energy_rel_max": 1e-13,
                 "energy_component_rel_max": None,
                 "energy0": [1.748540459076583e+19, 9.601588886277964e+19]},
        "energy0": [-8.202074537796967e+23, 1.748540459076583e+19,
                    9.601588886277964e+19],
        "energy_rel_max": 2.6e-08,
        "energy_component_rel_max": [2.6e-08, 1e-13, 1e-13]},
    "ocean_spectral": {
        "schedule": {"n_steps": 20, "dt": 600.0},
        "mass0": {"base": 2.0404056830232146e+18, "head": 2.0404056830232146e+18},
        "identity": ["legoesm.ocean.dynamics.spectral_ocean_pe.SpectralOceanModel",
                     "T21L8 aquaplanet cfg=339c2bba63"],
        "base": {"energy_diagnostic": "content", "energy_rel_max": 5.5e-13,
                 "energy_component_rel_max": None,
                 "energy0": [1.3005286944750633e+19, 7.141464778830568e+19]},
        "energy0": [-3.5473251188548476e+23, 1.3005286944750633e+19,
                    7.141464778830568e+19],
        "energy_rel_max": 5.7e-08,
        "energy_component_rel_max": [5.7e-08, 5.5e-13, 5.5e-13]},
    "ocean_cubed_sphere": {
        "schedule": {"n_steps": 20, "dt": 600.0},
        "mass0": {"base": 2.7684866585948365e+18, "head": 2.7684866585948365e+18},
        "identity": ["legoesm.ocean.dynamics.ocean_model.OceanModel",
                     "C12L8 cfg=9c26f917bd"],
        "base": {"energy_diagnostic": "content", "energy_rel_max": 4.3e-11,
                 "energy_component_rel_max": None,
                 "energy0": [1.7645982706925363e+19, 9.689765095471676e+19]},
        "energy0": [-8.277397730429873e+23, 1.7645982706925363e+19,
                    9.689765095471677e+19],
        "energy_rel_max": 2.6e-08,
        "energy_component_rel_max": [2.6e-08, 4.3e-11, 4.3e-11]},
    # the deck energy0 moved with main's MPAS NH initializer (#3040/#3053);
    # the limit is unchanged and there are no components
    "nh_mpas": {
        "schedule": {"n_steps": 20, "dt": 2.689321114384813},
        "mass0": {"base": 5.276444089604028e+18, "head": 5.276444090093085e+18},
        "identity": ["legoesm.atmosphere.dynamics.gcm.compressible_euler_mpas.MPASCompressibleEulerModel",
                     "ico4L20 cfg=17da14de07"],
        "base": {"energy_diagnostic": "proxy", "energy_rel_max": 3.9e-06,
                 "energy_component_rel_max": None,
                 "energy0": [1.4088053193839196e+24]},
        "energy0": [1.4088053195155042e+24],
        "energy_rel_max": 2.1e-11,
        "energy_component_rel_max": None},
    "nh_plane": {
        "schedule": {"n_steps": 20, "dt": 0.5},
        "mass0": {"base": 12118982150.93695, "head": 12118982150.93695},
        "identity": ["legoesm.atmosphere.dynamics.les.compressible_euler_plane.PlaneCompressibleEulerModel",
                     "20x4x20 cfg=aa1751d8e7"],
        "base": {"energy_diagnostic": "none", "energy_rel_max": None,
                 "energy_component_rel_max": None,
                 "energy0": [2636354471450911.5]},
        "energy0": [2636353029738413.5],
        "energy_rel_max": 3.1e-08,
        "energy_component_rel_max": None},
    "nh_plane_spectral": {
        "schedule": {"n_steps": 20, "dt": 0.5},
        "mass0": {"base": 12118982150.93695, "head": 12118982150.93695},
        "identity": ["legoesm.atmosphere.dynamics.les.spectral_plane.SpectralPlaneCompressibleEulerModel",
                     "20x4x20 cfg=98ab60e457"],
        "base": {"energy_diagnostic": "none", "energy_rel_max": None,
                 "energy_component_rel_max": None,
                 "energy0": [0.0]},
        "energy0": [2636353029738413.5],
        "energy_rel_max": 3.1e-08,
        "energy_component_rel_max": None},
}

FROZEN_NEW_CASE_LIMITS: dict[str, dict[str, float]] = {
    # #2754 ICON-NH grid (2026-12-14): the five icon cases' first budgets,
    # from the full --grid icon shim run (5/5 PASS): mass round-off (measured
    # 0.0 -> 1e-12 floor), energy measured x1.25 (ICON is not designed to
    # conserve energy, docs/icon_nh.md); no non-finite artifact values
    "icon:nonhydrostatic/icon_rest_topo/height": {
        "mass": 1e-12, "energy": 1.1e-07, "mode": {"mass": "rel", "energy": "rel"},
        "min_samples": 25, "min_days": 0.25, "nonfinite_ok": False},
    "icon:nonhydrostatic/icon_gravity_wave/height": {
        "mass": 1e-12, "energy": 6.5e-07, "mode": {"mass": "rel", "energy": "rel"},
        "min_samples": 21, "min_days": 0.04166667, "nonfinite_ok": False},
    "icon:nonhydrostatic/icon_jw_steady/height": {
        "mass": 1e-12, "energy": 2.7e-07, "mode": {"mass": "rel", "energy": "rel"},
        "min_samples": 21, "min_days": 0.97222222, "nonfinite_ok": False},
    "icon:nonhydrostatic/icon_jw_baroclinic/height": {
        "mass": 1e-12, "energy": 2.7e-07, "mode": {"mass": "rel", "energy": "rel"},
        "min_samples": 21, "min_days": 0.97222222, "nonfinite_ok": False},
    "icon:nonhydrostatic/icon_mountain_rossby/height": {
        "mass": 1e-12, "energy": 1.8e-07, "mode": {"mass": "rel", "energy": "rel"},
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
#: at their first freeze (2026-12-14, x1.25 of the measured drift) so the
#: shrink-only rule does not depend on the base manifest already carrying
#: them: grid:case -> (max, frozen x0).  The manifest must carry exactly
#: these entries, each at or under its limit, with its frozen x0.
FROZEN_FV3_TE: dict[str, tuple[float, float]] = {
    "cubed_sphere:hydrostatic/baroclinic/sigma": (2.3e-07, 1.277357238899e+24),
    "cubed_sphere:hydrostatic/baroclinic/hybrid": (3.3e-07, 1.294165999716e+24),
    "cubed_sphere:hydrostatic/baroclinic_steady/sigma": (2.3e-07, 1.277357172049e+24),
    "cubed_sphere:hydrostatic/rotated_baroclinic/hybrid": (4.7e-07, 1.294630852911e+24),
    "cubed_sphere:hydrostatic/rotated_steady/hybrid": (4.7e-07, 1.294630785408e+24),
    "cubed_sphere:hydrostatic/rest_state_topo/hybrid": (2.9e-06, 1.27162350105e+24),
    "cubed_sphere:hydrostatic/gravity_wave_3_1/hybrid": (3e-07, 5.688651266162e+19),
    "cubed_sphere:hydrostatic/inertio_gravity_3_2/hybrid": (4.9e-08, 1.558075568373e+24),
    "cubed_sphere:hydrostatic/mountain_rossby_5_0/hybrid": (8.2e-08, 1.499777155636e+24),
    "cubed_sphere:hydrostatic/rossby_haurwitz_6_0/hybrid": (1.6e-06, 1.272366338266e+24),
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
FROZEN_TC2_TOTAL_ENERGY = (3.952026231344949e-08, 4.940032789181186e-08,
                           3.118526868342e+21)


def test_tc2_total_energy_and_theta_detector_contract():
    import json
    from pathlib import Path
    manifest = json.loads(Path(__file__).with_name("matrix_manifest.json").read_text())
    case = manifest["grids"]["icosahedral"]["cases"]["nonhydrostatic/dcmip_tc2/height"]
    energy = case["nh_total_energy"]
    measured, maximum, initial = FROZEN_TC2_TOTAL_ENERGY
    assert energy["column"] == "total_energy" and energy["mode"] == "rel"
    assert energy["measured"] == measured
    assert energy["max"] == maximum == 1.25 * measured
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


def test_tc2_row_runs_energy_fixer_off_mass_fixer_on():
    """The configuration the matrix hands the MPAS NH core: TC2 (which
    gates the dry total energy) runs with the ENERGY fixer off and the
    anchored MASS fixer on; TC1 / TC3 keep the default (energy fixer on).
    A model built from it carries the same flags."""
    from legoesm.atmosphere.dynamics.gcm.compressible_euler_mpas import (
        MPASCompressibleEulerConfig)
    from scripts.matrix.run_atmosphere_test_matrix import (
        mpas_nh_matrix_config)
    default = MPASCompressibleEulerConfig().energy_fixer
    assert default is True          # main #3040: default-on
    dx = 240e3
    tc2 = mpas_nh_matrix_config("tc2a", dx)
    assert tc2.energy_fixer is False
    assert tc2.fix_mass is True and tc2.anchor_mass_to_initial is True
    for case in ("tc1", "tc3"):
        c = mpas_nh_matrix_config(case, dx)
        assert c.energy_fixer is default and c.fix_mass is True, case


def test_tc2_total_energy_budget_rejects_planted_violations():
    """The frozen TC2 dry-total-energy budget, through the gate's own
    scalar check: the frozen measurement passes; a fixer-closed drift
    (4.5e-10, what the energy fixer gave), a drift above 1.25 x, and a
    changed initial integral each fail."""
    import json
    from pathlib import Path

    from scripts.matrix.dycore_gate import scalar_budget_failures
    case = json.loads(Path(__file__).with_name("matrix_manifest.json")
                      .read_text())["grids"]["icosahedral"]["cases"][
        "nonhydrostatic/dcmip_tc2/height"]
    frozen = case["nh_total_energy"]

    def got(mx, x0=frozen["x0"]):
        return {"max": mx, "mode": "rel", "x0": x0,
                "times": list(frozen["times_days"])}

    def check(g):
        return scalar_budget_failures(frozen, g, label="dry total energy",
                                      column="total_energy")
    assert check(got(frozen["measured"])) == []
    assert any("below the evolution floor" in e for e in check(got(4.5e-10)))
    assert any("exceeds its budget" in e
               for e in check(got(1.01 * frozen["max"])))
    assert any("initial integral" in e
               for e in check(got(frozen["measured"], 2 * frozen["x0"])))


def test_tc2_runner_hands_the_model_the_energy_fixer_off_config(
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
    tc = ratm.TestCase("nonhydrostatic", "dcmip_tc2", "icosahedral", "ico3",
                       "height", 300 / 86400, 300 / 86400,
                       {"test_case": "tc2a"})
    try:
        ratm.run_nonhydrostatic(tc, tmp_path, 300 / 86400)
    except Stop:
        pass
    assert len(seen) == 1, seen
    c = seen[0]
    assert c.energy_fixer is False
    assert c.fix_mass is True and c.anchor_mass_to_initial is True
    assert c.n_acoustic_substeps == 20 and c.sponge_width == 15000.0
