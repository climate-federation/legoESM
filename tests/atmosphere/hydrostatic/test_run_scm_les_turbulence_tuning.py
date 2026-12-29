"""Direct tests for the LES-vs-SCM turbulence tuning driver.

Covers the things that make the comparison controlled (arms identical outside
turbulence, every scheme actually tunable, confounded cases refused) without
running a rollout, which needs a real LES reference and a GPU.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

jax = pytest.importorskip("jax")

_ROOT = Path(__file__).resolve().parents[3]


def _load_driver():
    path = _ROOT / "scripts" / "run" / "run_scm_les_turbulence_tuning.py"
    spec = importlib.util.spec_from_file_location("scm_les_tuning", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["scm_les_tuning"] = mod
    spec.loader.exec_module(mod)
    return mod


drv = _load_driver()


# --- scheme coverage --------------------------------------------------------

def test_scheme_list_matches_the_dispatch():
    """Every selectable closure except 'none', the untunable WRF ports 'tke' (MYJ)
    and 'ysu' (WRF YSU, R4 vote X17), and the retired clubb_lite is a candidate."""
    import inspect

    from legoesm.atmosphere.physics.turbulence import integration
    src = inspect.getsource(integration.get_turbulence_fn)
    for scheme in drv.TURBULENCE_SCHEMES:
        assert f'"{scheme}"' in src, f"{scheme} not in get_turbulence_fn"
    assert "none" not in drv.TURBULENCE_SCHEMES and "ysu" not in drv.TURBULENCE_SCHEMES
    # mynn25 dropped in R3 (WRF port: no SCM-LES inputs, no tunables)
    assert "tke" not in drv.TURBULENCE_SCHEMES
    assert "clubb_lite" not in drv.TURBULENCE_SCHEMES
    assert len(drv.TURBULENCE_SCHEMES) == 5


@pytest.mark.parametrize("scheme", drv.TURBULENCE_SCHEMES)
def test_every_scheme_builds_a_config(scheme):
    """Only turbulence varies. Microphysics is ON -- and identical across arms.

    This used to assert microphysics was "none" along with everything else.
    That was the old default, and it meant the single column could not
    condense: no liquid, no condensation buoyancy, and no cloud for the
    stratocumulus cases' longwave to cool from. What the comparison actually
    requires is that the non-turbulence components do not VARY between arms,
    not that they are switched off, so that is what is asserted.
    """
    cfg = drv.build_physics_config(scheme, prescribed_fluxes=False)
    assert cfg.turbulence.scheme == scheme
    for other in ("radiation", "convection", "gravity_wave_drag"):
        assert getattr(cfg, other).scheme == "none"
    assert cfg.microphysics.scheme == "morrison", (
        "condensation must be on by default; a dry column is a different "
        "regime from the LES it is scored against")
    reference = drv.build_physics_config(drv.TURBULENCE_SCHEMES[0],
                                         prescribed_fluxes=False)
    assert cfg.microphysics == reference.microphysics, (
        "microphysics must not depend on the turbulence scheme")


@pytest.mark.parametrize("scheme", drv.TURBULENCE_SCHEMES)
def test_every_scheme_exposes_tunable_parameters(scheme):
    """A scheme with no registered __param_spec__ cannot be tuned at all."""
    keys = drv._scheme_keys_for(scheme)
    assert keys, scheme
    params = drv._initial_params(scheme, "extended")
    assert params.constraints, f"{scheme} has no tier<=2 tunable params"


def test_unknown_scheme_raises():
    with pytest.raises(ValueError, match="Unknown turbulence scheme"):
        drv.build_physics_config("louie", prescribed_fluxes=False)


# --- the control the whole comparison rests on ------------------------------

def test_icon_kessler_variant_reaches_the_scm_tuning_config():
    args = drv.parse_args(["--microphysics", "kessler", "--kessler-variant", "icon"])
    config = drv.build_physics_config(
        "louis", prescribed_fluxes=False,
        microphysics=args.microphysics, kessler_variant=args.kessler_variant)
    assert config.microphysics.kessler.variant == "icon"


def test_arms_differ_only_in_turbulence():
    configs = {s: drv.build_physics_config(s, prescribed_fluxes=False)
               for s in drv.TURBULENCE_SCHEMES}
    drv._assert_arms_differ_only_in_turbulence(configs)   # must not raise


def test_arm_check_catches_a_non_turbulence_difference():
    configs = {s: drv.build_physics_config(s, prescribed_fluxes=False)
               for s in ("louis", "holtslag_boville")}
    bad = configs["holtslag_boville"]
    configs["holtslag_boville"] = bad._replace(
        radiation=bad.radiation._replace(scheme="gray")
    )
    with pytest.raises(RuntimeError, match="would not be controlled"):
        drv._assert_arms_differ_only_in_turbulence(configs)


@pytest.mark.parametrize("scheme", drv.TURBULENCE_SCHEMES)
def test_prescribed_fluxes_zero_the_bulk_heat_coefficient(scheme):
    """Otherwise the SCM double-counts the deck's prescribed SHF."""
    cfg = drv.build_physics_config(scheme, prescribed_fluxes=True)
    sub = getattr(cfg.turbulence, scheme)
    assert sub.surface.Ch_neutral == 0.0
    plain = drv.build_physics_config(scheme, prescribed_fluxes=False)
    assert getattr(plain.turbulence, scheme).surface.Ch_neutral != 0.0


# --- confounded cases are refused, not silently scored ----------------------

def test_dycoms_is_matched_by_simple_lw_rather_than_refused():
    """DYCOMS WAS refused; it is not any more, and the reason must be real.

    Both stratocumulus decks set ``dolongwave = .true., doradsimple = .true.``
    and the SCM now selects the same Stevens (2005) kernel, so the case is
    matched instead of confounded and ``_RADIATION_MISMATCH`` is empty. The
    old test asserted the refusal and went red when that landed; asserting the
    RESOLUTION is what keeps it honest -- deleting `simple_lw` from the arm
    config would put a radiation confound back without the refusal to catch it.
    """
    assert drv._RADIATION_MISMATCH == {}
    # RF02's prm sets doradsimple too, so it joins its RF01 sibling here; if it
    # did not, its SCM arm would run a different longwave from its LES.
    assert {"dycoms", "rf02", "astex"} <= drv._SIMPLE_LW_CASES
    for case in ("dycoms", "rf02", "astex"):
        cfg = drv.build_physics_config(
            "louis", prescribed_fluxes=True, simple_lw=True)
        assert cfg.radiation.scheme == "simple_lw", (
            f"{case} needs the LES's own longwave on the SCM side")
    assert drv.build_physics_config(
        "louis", prescribed_fluxes=True).radiation.scheme != "simple_lw", (
        "a case that does NOT set doradsimple must not get the kernel")


def test_the_radiation_refusal_still_works_for_the_next_case(monkeypatch,
                                                             tmp_path):
    """The mechanism outlived its only instance, so it is tested with one.

    The NEXT case whose LES applies a forcing the SCM cannot reproduce must be
    refused rather than scored, and ``--allow-radiation-mismatch`` must change
    the failure mode rather than being a no-op.
    """
    monkeypatch.setitem(drv._RADIATION_MISMATCH, "bomex", "SYNTHETIC mismatch")
    with pytest.raises(SystemExit, match="SYNTHETIC mismatch"):
        drv.main(["--case", "bomex", "--les-dir", "/nonexistent"])
    with pytest.raises(Exception) as excinfo:
        drv.main(["--case", "bomex", "--les-dir", str(tmp_path),
                  "--allow-radiation-mismatch"])
    assert "SYNTHETIC mismatch" not in str(excinfo.value), (
        "the override must get past the refusal and fail on the missing "
        "reference instead")


def test_unknown_scheme_on_the_cli_is_a_hard_error():
    with pytest.raises(SystemExit, match="unknown scheme"):
        drv.main(["--case", "bomex", "--les-dir", "/nonexistent",
                  "--schemes", "nope"])


# --- parameter plumbing -----------------------------------------------------

def test_clubb_targets_the_nested_params_tuple():
    """Full CLUBB's tunable leaves live in .params, not on CLUBBConfig."""
    keys = drv._scheme_keys_for("clubb")
    assert any("CLUBBParams" in k or "clubb" in k.lower() for k in keys)
    cfg = drv.build_physics_config("clubb", prescribed_fluxes=False)
    assert cfg.turbulence.clubb is not None


@pytest.mark.parametrize("scheme", ["louis", "holtslag_boville", "clubb"])
def test_apply_trainable_params_actually_moves_a_parameter(scheme):
    """Non-vacuous: a no-op _apply_trainable_params must FAIL this.

    The previous version only reasserted the scheme name and the radiation
    config, both of which survive a no-op, so it proved nothing.
    """
    import jax.numpy as jnp
    from legoesm.training.trainable_params import TrainablePhysicsParams

    cfg = drv.build_physics_config(scheme, prescribed_fluxes=False)
    params = drv._initial_params(scheme, "extended")
    c = params.constraints[0]
    # perturb one raw leaf well away from its default
    bumped = TrainablePhysicsParams(
        raw_values={**params.raw_values,
                    c.name: params.raw_values[c.name] + jnp.asarray(1.5)},
        constraints=params.constraints,
    )
    out = drv._apply_trainable_params(cfg, bumped)

    def _target(config):
        sub = getattr(config.turbulence, scheme)
        return sub.params if scheme == "clubb" else sub

    before = float(getattr(_target(cfg), c.field))
    after = float(getattr(_target(out), c.field))
    assert after != before, (
        f"{scheme}.{c.field} unchanged ({before}); overrides were not applied"
    )
    assert out.turbulence.scheme == scheme
    assert out.radiation == cfg.radiation


@pytest.mark.parametrize("scheme", ["louis", "holtslag_boville"])
def test_bounds_hold_at_initialization(scheme):
    drv._assert_strict_bounds(drv._initial_params(scheme, "extended"))


def test_strict_bounds_reject_an_escaped_value():
    import jax.numpy as jnp
    from legoesm.training.trainable_params import TrainablePhysicsParams
    params = drv._initial_params("louis", "core")
    c = params.constraints[0]
    # a huge raw value saturates sigmoid to the bound => must be caught
    bad = TrainablePhysicsParams(
        raw_values={**params.raw_values,
                    c.name: jnp.asarray(1.0e9, dtype=jnp.float64)},
        constraints=params.constraints,
    )
    with pytest.raises(RuntimeError, match="escaped strict bounds"):
        drv._assert_strict_bounds(bad)


# --- CLI --------------------------------------------------------------------

def test_parse_args_defaults():
    args = drv.parse_args(["--case", "bomex", "--les-dir", "x"])
    assert args.schemes == "all"
    assert args.tier == "extended"
    assert args.optimizer == "muon"
    assert args.analysis_hours == drv.DEFAULT_ANALYSIS_HOURS


def test_scored_variables_exclude_fluxes():
    from legoesm.training.les_reference import SCORED_VARIABLES
    assert "wth" not in SCORED_VARIABLES and "wqv" not in SCORED_VARIABLES
    assert set(SCORED_VARIABLES) == {"theta", "qv", "u", "v"}


# --- adversarial-review fixes ----------------------------------------------

def test_scored_variables_default_excludes_the_wind():
    """The SCM uses a constant-Cd drag against the LES's z0 log-law wall model,
    so tuning against u/v would absorb a surface-drag mismatch into the
    turbulence parameters. Heat and moisture fluxes ARE matched."""
    args = drv.parse_args(["--case", "bomex", "--les-dir", "x"])
    # "" means PER-CASE: a dry case has no q_v and a neutral case has no usable
    # theta, so a single global pair cannot be right for every case.
    assert args.score_variables == ""
    assert drv.case_scored("bomex", None) == ("theta", "qv")
    assert drv.case_scored("ekman", None) == ("u", "v")
    assert drv.case_scored("cbl", None) == ("theta",)


def test_unknown_scored_variable_is_a_hard_error():
    with pytest.raises(SystemExit, match="unknown scored variable"):
        drv.main(["--case", "bomex", "--les-dir", "/nonexistent",
                  "--score-variables", "theta,notavar"])


def test_empty_scored_variable_selection_is_a_hard_error():
    with pytest.raises(SystemExit, match="selected nothing"):
        drv.main(["--case", "bomex", "--les-dir", "/nonexistent",
                  "--score-variables", " , "])


def test_mismatched_hours_is_refused_as_a_window_confound(tmp_path, monkeypatch):
    """A user --hours that does not end where the LES reference ends would
    compare different time windows (e.g. SCM 4-6 h vs LES 21-23 h)."""
    import types

    fake_ref = types.SimpleNamespace(
        source_dir=str(tmp_path), window_hours=(21.0, 23.0), n_frames=5,
        mask=__import__("numpy").ones(4, dtype=bool),
        weights=__import__("numpy").full(4, 0.25),
        scored_variables=lambda: ("theta", "qv"),
    )
    monkeypatch.setattr(drv, "load_les_reference", lambda *a, **k: fake_ref)
    monkeypatch.setattr(drv, "load_case",
                        lambda *a, **k: types.SimpleNamespace(
                            nlev=4, dt=60.0, p_s=1.0e5, sigma_top=0.7,
                            spec=types.SimpleNamespace(
                                les_z0_m=1e-4, bulk_ch=None, bulk_ce=None),
                            z_full=__import__("numpy").linspace(3000, 20, 4),
                            p_full=__import__("numpy").linspace(7e4, 1e5, 4),
                            les_domain_top_m=3000.0,
                            forcing=types.SimpleNamespace(prescribe="fluxes")))
    monkeypatch.setattr(
        drv, "build_surface_config",
        lambda c, **k: types.SimpleNamespace(
            z0=1e-4, z_ref=20.0, Cd_neutral=1.07e-3, Ch_neutral=0.0,
            bulk_scheme="constant"))
    with pytest.raises(SystemExit, match="different windows"):
        drv.main(["--case", "bomex", "--les-dir", str(tmp_path),
                  "--hours", "6"])


# --- the rollout actually runs (would have caught the lax.cond shape bug) ---

def _bomex_available() -> bool:
    try:
        from legoesm.atmosphere.forcing.scm.sam_case_scm import (
            SAM_SCM_CASES, resolve_sam_case_dir,
        )
        resolve_sam_case_dir(SAM_SCM_CASES["bomex"].gsam_dir)
    except Exception:
        return False
    return True


@pytest.mark.skipif(not _bomex_available(), reason="BOMEX gSAM deck not cached")
def test_rollout_runs_and_padding_shapes_match():
    """Integrate a few steps on CPU with a chunk count that FORCES padding.

    The first pipeline run failed with

        cond branches must have equal output types ... float64[1] vs float64[]

    because p_s.data is (1, 1, 1) so [0, 0] left a shape-(1,) entry while
    masked_step's padding was scalar. nsteps=5 with chunk_steps=4 pads the
    last chunk, so this exercises the lax.cond branch that mismatched.
    """
    import jax
    jax.config.update("jax_enable_x64", True)
    from legoesm.atmosphere.forcing.scm.sam_case_scm import load_sam_scm_case

    case = load_sam_scm_case("bomex", nlev=16, dt=60.0)
    cfg = drv.build_physics_config("louis", prescribed_fluxes=True)
    hours = 5 * 60.0 / 3600.0                      # exactly 5 steps
    means, ps_hist = drv._rollout_means(
        None, base_cfg=cfg, case=case, dt=60.0, hours=hours,
        analysis_hours=hours, chunk_steps=4,        # 2 chunks => 3 padded steps
    )
    import numpy as _np
    assert ps_hist.shape == (5,), f"padding not sliced off: {ps_hist.shape}"
    for name in ("T", "qv", "u", "v"):
        arr = _np.asarray(means[name])
        assert arr.shape == (16,), (name, arr.shape)
        assert _np.all(_np.isfinite(arr)), name
    # padding is zeros; if it leaked into the mean p_s would be far from p_s
    drv._assert_surface_pressure_static(ps_hist, case.p_s)


@pytest.mark.skipif(not _bomex_available(), reason="BOMEX gSAM deck not cached")
def test_padding_would_be_caught_by_the_pressure_assert():
    """The p_s drift assert must actually fire on a bad history."""
    import numpy as _np
    with pytest.raises(RuntimeError, match="surface pressure drifted"):
        drv._assert_surface_pressure_static(_np.zeros(5), 1.015e5)


# --- registry namespace: class names collide across components -------------

@pytest.mark.parametrize("scheme", drv.TURBULENCE_SCHEMES)
def test_collected_params_are_fields_of_the_target_config(scheme):
    """Non-vacuous version of the earlier 'has tunable params' check.

    The registry's class names are NOT unique: the ocean's vertical mixing also
    registers a TKEConfig, so a name-only lookup collected ocean parameters and
    apply_param_overrides then raised mid-rollout with "TKEConfig has no
    field(s) ['Prandtl_tke0', 'lc_coeff', ...]". Assert every collected field
    actually exists on the config the overrides are spliced into.
    """
    cfg = drv.build_physics_config(scheme, prescribed_fluxes=False)
    sub = getattr(cfg.turbulence, scheme)
    target = sub.params if scheme == "clubb" else sub
    fields = set(type(target)._fields)
    params = drv._initial_params(scheme, "extended")
    assert params.constraints, scheme
    for c in params.constraints:
        assert c.field in fields, (
            f"{scheme}: collected {c.field!r} which is not a field of "
            f"{type(target).__name__}"
        )


def test_scheme_keys_are_all_atmospheric():
    for scheme in drv.TURBULENCE_SCHEMES:
        for key in drv._scheme_keys_for(scheme):
            assert key.startswith("atm.turb."), (scheme, key)


# --- CLUBB: prognostic path makes most parameters live ----------------------

def test_clubb_defaults_to_the_prognostic_path():
    """The diagnostic default reads only 6 CLUBBParams fields and just 4 have a
    live gradient, so tuning it exercises almost nothing."""
    cfg = drv.build_physics_config("clubb", prescribed_fluxes=False)
    assert cfg.turbulence.clubb is not None
    assert cfg.turbulence.clubb.prognostic is True


def test_clubb_prognostic_can_be_disabled():
    cfg = drv.build_physics_config("clubb", prescribed_fluxes=False,
                                   clubb_prognostic=False)
    assert cfg.turbulence.clubb.prognostic is False


def test_unimplemented_clubb_params_are_derived_and_real():
    """The dead set is DERIVED from the module now, not listed.

    The hardcoded tuple this replaced named 13 of CLUBB's 29 dead tunables, so
    16 reached the optimizer wired to nothing.

    The FIRST derived version was itself inert: it stripped only the field
    declaration, and ``__param_spec__`` names all 102 parameters in the same
    file, so every one read as live and the set came back EMPTY. Hence the
    non-emptiness assertion below -- an empty set is the exact failure this
    check has already had once.
    """
    from legoesm.atmosphere.physics.turbulence.clubb import CLUBBParams

    dead = drv._dead_params_for("clubb")
    assert len(dead) > 30, (
        f"only {len(dead)} dead CLUBB parameters; the registry lists ~43, and "
        "an empty or tiny set means the consumer scan is matching the spec "
        "dict or the declaration again")
    assert dead <= set(CLUBBParams._fields)


def test_the_derived_set_catches_what_the_old_list_missed():
    """NON-VACUITY, and the reason for the change.

    These five are among the sixteen the hardcoded tuple omitted; the live
    five must NOT be swept up, or the check would silently shrink the search
    space instead of widening it.
    """
    dead = drv._dead_params_for("clubb")
    for name in ("C_invrs_tau_wpxp_Ri", "z_displace", "xp3_coef_base",
                 "C13", "omicron"):
        assert name in dead, f"{name} should be detected as dead"
    for name in ("beta", "c_K", "gamma_coef", "mu", "C8"):
        assert name not in dead, f"{name} IS used by clubb.py"


def test_the_dead_check_covers_every_scheme_not_just_clubb():
    """It is not CLUBB-specific.  (Its MYNN-2.5 surrogate example -- dead
    ``C4``/``tke_min`` -- went with the surrogate in R3; mynn25 is now the WRF
    port and no longer a tuner scheme.)
    """
    from legoesm.atmosphere.physics.turbulence import config as turb_config

    # Schemes whose every field is consumed must come back EMPTY -- the
    # assertion that fails loudly if the resolver ever returns everything,
    # which would silently freeze the whole model.
    for scheme in ("louis", "edmf", "holtslag_boville",
                   "smagorinsky"):
        got = drv._dead_params_for(scheme)
        assert got == frozenset(), f"{scheme}: unexpected dead fields {got}"
        assert turb_config is not None


# --- surface layer: one derived config, identical on every arm --------------

def _bomex_case(nlev=32):
    from legoesm.atmosphere.forcing.scm.sam_case_scm import load_sam_scm_case
    return load_sam_scm_case("bomex", nlev=nlev, dt=60.0)


@pytest.mark.skipif(not _bomex_available(), reason="BOMEX gSAM deck not cached")
def test_surface_cd_is_the_neutral_log_law_at_the_les_roughness():
    """The SCM default Cd=1.5e-3 gives u*=0.339 m/s at BOMEX's 8.75 m/s trade
    wind; the LES wall model at z0=1e-4 gives 0.287. Derive it instead."""
    import math
    from legoesm import constants
    case = _bomex_case()
    surf = drv.build_surface_config(case)
    expect = (constants.kappa_von_karman / math.log(surf.z_ref / surf.z0)) ** 2
    assert surf.Cd_neutral == pytest.approx(expect, rel=1e-12)
    assert surf.z0 == pytest.approx(case.spec.les_z0_m)
    # z_ref must be the level whose wind the flux routine is handed
    assert surf.z_ref == pytest.approx(float(case.z_full[-1]))
    assert surf.Cd_neutral < 1.5e-3, "should be below the generic SCM default"
    u_ref = float(abs(case.u_profile[-1]))
    ustar = surf.Cd_neutral ** 0.5 * u_ref
    assert 0.24 < ustar < 0.33, f"u*={ustar} far from the LES 0.287 m/s"


@pytest.mark.skipif(not _bomex_available(), reason="BOMEX gSAM deck not cached")
def test_prescribed_flux_case_zeroes_the_heat_coefficient():
    case = _bomex_case()
    assert case.forcing.prescribe == "fluxes"
    assert drv.build_surface_config(case).Ch_neutral == 0.0


@pytest.mark.skipif(not _bomex_available(), reason="BOMEX gSAM deck not cached")
def test_most_is_refused_when_the_heat_flux_is_prescribed():
    """The MOST path derives heat from its own scaling and ignores Ch_neutral,
    so combining it with a prescribed flux double-counts."""
    case = _bomex_case()
    with pytest.raises(ValueError, match="counted twice"):
        drv.build_surface_config(case, bulk_scheme="most")


@pytest.mark.skipif(not _bomex_available(), reason="BOMEX gSAM deck not cached")
def test_every_arm_gets_the_identical_surface_config():
    """The surface boundary must not be a per-scheme degree of freedom."""
    case = _bomex_case()
    surf = drv.build_surface_config(case)
    seen = {}
    for scheme in drv.TURBULENCE_SCHEMES:
        cfg = drv.build_physics_config(
            scheme, prescribed_fluxes=True, surface=surf,
        )
        sub = getattr(cfg.turbulence, scheme)
        seen[scheme] = sub.surface
    first = seen[drv.TURBULENCE_SCHEMES[0]]
    for scheme, s in seen.items():
        assert s == first, f"{scheme} has a different surface config"
        assert s == surf


@pytest.mark.skipif(not _bomex_available(), reason="BOMEX gSAM deck not cached")
def test_surface_config_rejects_an_unknown_bulk_scheme():
    with pytest.raises(ValueError, match="not supported here"):
        drv.build_surface_config(_bomex_case(), bulk_scheme="nonsense")


def test_scm_refuses_most_with_a_prescribed_heat_flux():
    """Regression for a gap in the SCM's own guard.

    surface_layer.compute_surface_fluxes routes ("most", "coare3",
    "large_yeager") to the SAME compute_most_fluxes path, which ignores
    Ch_neutral, but _validate_prescribed_fluxes_no_double_count only listed
    coare3 and large_yeager -- so prescribe="fluxes" + bulk_scheme="most"
    silently double-counted the prescribed surface heat flux. The Ch_neutral
    check below it cannot catch that, because under MOST Ch_neutral is inert
    and is legitimately 0.
    """
    import jax.numpy as jnp
    from legoesm.atmosphere.forcing.scm.scm import SingleColumnModel
    from legoesm.atmosphere.forcing.scm.scm_forcing import SCMForcing
    from legoesm.atmosphere.physics.turbulence.config import SurfaceLayerConfig

    forcing = SCMForcing(prescribe="fluxes",
                         w_th_s=lambda _t: jnp.asarray(0.01))
    for bad in ("most", "coare3", "large_yeager"):
        cfg = drv.build_physics_config(
            "louis", prescribed_fluxes=True,
            surface=SurfaceLayerConfig(bulk_scheme=bad, Ch_neutral=0.0),
        )
        with pytest.raises(ValueError, match="double-count"):
            SingleColumnModel._validate_prescribed_fluxes_no_double_count(
                cfg, forcing,
            )
    # the constant path with Ch_neutral=0 remains allowed
    ok = drv.build_physics_config(
        "louis", prescribed_fluxes=True,
        surface=SurfaceLayerConfig(bulk_scheme="constant", Ch_neutral=0.0),
    )
    SingleColumnModel._validate_prescribed_fluxes_no_double_count(ok, forcing)


def test_main_exits_nonzero_when_an_arm_fails(tmp_path, monkeypatch):
    """A campaign whose arms all failed must not look like a clean sweep.

    Per-arm exceptions are caught deliberately, so without this the exit code
    was 0 no matter how many arms died -- which is exactly how a V100S run with
    a faulting arm was first mistaken for a success.
    """
    import types
    import numpy as _np

    fake_ref = types.SimpleNamespace(
        source_dir=str(tmp_path), window_hours=(4.0, 6.0), n_frames=13,
        mask=_np.ones(4, dtype=bool), weights=_np.full(4, 0.25),
        z_les=_np.linspace(20.0, 3000.0, 8), profiles={}, profiles_les={},
        scored_variables=lambda: ("theta", "qv"),
        window_label="4.00-6.00 h (13 frames)",
    )
    fake_case = types.SimpleNamespace(
        nlev=4, dt=60.0, p_s=1.0e5, sigma_top=0.7,
        spec=types.SimpleNamespace(
            les_z0_m=1e-4, bulk_ch=None, bulk_ce=None),
        z_full=_np.linspace(3000.0, 20.0, 4),
        p_full=_np.linspace(7e4, 1e5, 4),
        u_profile=_np.full(4, -8.0), v_profile=_np.zeros(4),
        les_domain_top_m=3000.0,
        forcing=types.SimpleNamespace(prescribe="fluxes"),
    )
    monkeypatch.setattr(drv, "load_les_reference", lambda *a, **k: fake_ref)
    monkeypatch.setattr(drv, "load_case", lambda *a, **k: fake_case)
    monkeypatch.setattr(drv, "_half_pressures",
                        lambda case: _np.linspace(7e4, 1e5, 5))
    monkeypatch.setattr(
        drv, "build_surface_config",
        lambda c, **k: types.SimpleNamespace(
            z0=1e-4, z_ref=20.0, Cd_neutral=1.07e-3, Ch_neutral=0.0,
            bulk_scheme="constant"))

    def _boom(*_a, **_k):
        raise RuntimeError("simulated CUDA fault")

    monkeypatch.setattr(drv, "joint_score", _boom)

    rc = drv.main(["--case", "bomex", "--les-dir", str(tmp_path),
                   "--outdir", str(tmp_path / "out"),
                   "--schemes", "louis", "--skip-tuning"])
    assert rc == 1, "a failed arm must produce a nonzero exit code"


# --- shared helpers, not re-derived formulas --------------------------------

def test_neutral_drag_matches_the_in_loop_log_law():
    """The helper must equal the solver's own neutral limit.

    compute_most_fluxes initialises u* = kappa*U/ln(z_ref/z0); the neutral drag
    is sqrt(Cd)*U. Two spellings of one formula can drift, so pin them.
    """
    import jax.numpy as jnp
    from legoesm import constants
    from legoesm.core.bulk_flux import neutral_drag_coefficient

    for z_ref, z0, u in ((20.0, 1e-4, 8.75), (10.0, 0.1, 5.0), (30.0, 1e-3, 12.0)):
        cd = float(neutral_drag_coefficient(z_ref, z0))
        in_loop_ustar = constants.kappa_von_karman * u / max(
            float(jnp.log(z_ref / z0)), 0.5)
        assert cd ** 0.5 * u == pytest.approx(in_loop_ustar, rel=1e-12), (
            z_ref, z0)


def test_no_inline_exner_or_virtual_temperature_in_this_stack():
    """These formulas have canonical homes; a local copy is how the SCM, the
    global model and the CRM drift apart."""
    import re
    from pathlib import Path
    targets = [
        "scripts/run/run_scm_les_turbulence_tuning.py",
        "packages/atmosphere/legoesm/atmosphere/forcing/scm/sam_case_scm.py",
        "packages/ml/legoesm/training/les_reference.py",
        "tests/atmosphere/hydrostatic/unit/test_sam_case_scm.py",
    ]
    exner = re.compile(r"p_ref\s*\)\s*\*\*\s*constants\.kappa")
    virt = re.compile(r"1\.0\s*/\s*constants\.epsilon\s*-\s*1\.0")
    for rel in targets:
        src = Path(rel).read_text()
        assert not exner.search(src), f"{rel}: inline Exner; use exner_function"
        assert not virt.search(src), (
            f"{rel}: inline virtual-T coefficient; use virtual_temperature")


# --- round-3 review fixes ---------------------------------------------------

def test_only_arms_with_a_valid_score_are_ranked():
    """An arm is rankable exactly when its score is a real measurement.

    Asserts on the SET, not on a source string: an inspect.getsource() check
    passes while proving nothing about what the code does.

    "no_reducing_step" and friends ARE ranked -- their default score is a
    genuine measurement and the status column says it was not improved.
    Excluding them deleted closures whose default was good but which the fixed
    line-search scales could not move. What must never rank is an arm that
    RAISED or whose rollout went non-finite: safe_sqrt(NaN) is 0.0, the
    perfect score, so such an arm would rank FIRST.
    """
    rankable = drv._RANKABLE
    for status in ("ok", "tuned", "no_reducing_step", "no_active_gradient",
                   "no_tunable_params"):
        assert status in rankable, f"{status} has a valid score; rank it"
    # The status production actually assigns to a blown-up arm is
    # "nonfinite_rollout" (_write_outputs rewrites the status when
    # _penalised(r) is true). Asserting on "nonfinite" tested a string the
    # code never produces, so adding the REAL status to _RANKABLE would have
    # let blown-up arms rank while this test still passed.
    import inspect
    assigned = inspect.getsource(drv._write_outputs)
    assert '"nonfinite_rollout"' in assigned, (
        "the penalised status was renamed; update this test to the new name")
    for status in ("failed", "tune_failed", "nonfinite_rollout"):
        assert status not in rankable, (
            f"{status} has no valid score; ranking it can put a blown-up "
            "arm first")


def test_a_penalty_valued_candidate_is_never_accepted():
    """A non-finite candidate must lose even when the current loss is larger.

    score_against_les maps a non-finite rollout to exactly NONFINITE_PENALTY.
    A near-uniform reference divided by the spread floor gives a legitimately
    FINITE score above that, so a bare `cand_loss < loss_val` test adopted a
    blown-up parameter set as an improvement. Guards the >= penalty reject.
    """
    import inspect
    src = inspect.getsource(drv.tune_scheme_multicase)
    # Anchored on the symbols that RUN today. The earlier anchor was the
    # string `cand_loss = float(loss_fn(cand))`, which the per-case rewrite
    # deleted -- so the test raised ValueError on a missing substring instead
    # of checking anything, which is a red gate that proves nothing.
    reject = src.index("NONFINITE_PENALTY")
    improve = src.index("cand_loss < loss_val")
    assert reject < improve, (
        "the line search must reject a candidate at or above the penalty "
        "BEFORE the improvement test; otherwise a NaN rollout is accepted "
        "whenever the current loss exceeds the sentinel")
    # PER CASE, not on the aggregate: the objective is a mean over cases, so
    # one blown case among eight contributes ~1/8 of the penalty and never
    # trips a test on the aggregate.
    assert "cand_per_case.values()" in src[reject - 200:improve], (
        "the penalty test must look at the per-case scores")


def test_tuned_nonfinite_flag_reaches_the_result():
    """An arm whose TUNED parameters blow up must not stay rankable.

    nonfinite_cases was written only after the DEFAULT evaluation, so a tuned
    blow-up kept the clean default flag and _penalised() never fired.
    """
    import inspect
    src = inspect.getsource(drv.tune_scheme_multicase)
    assert "result.nonfinite_cases" in src, (
        "the tuned evaluation must record its own non-finite flag")
    assert "last_nonfinite" in src.split("result.components_tuned")[1][:600], (
        "the tuned flag must come from the tuned joint_score call")


@pytest.mark.skipif(not _bomex_available(), reason="BOMEX gSAM deck not cached")
def test_surface_config_actually_reaches_the_kernel():
    """Non-vacuous: assert the surface config CHANGES the integration.

    The earlier tests checked registry entries and NamedTuple replacement, so a
    surface parameter that never reached the flux consumer (as bulk_ce did not)
    passed them all. Perturbing Cd must move the answer.
    """
    import jax
    import numpy as _np
    jax.config.update("jax_enable_x64", True)
    from legoesm.atmosphere.forcing.scm.sam_case_scm import load_sam_scm_case

    case = load_sam_scm_case("bomex", nlev=16, dt=60.0)
    surf = drv.build_surface_config(case)
    hours = 5 * 60.0 / 3600.0

    def _run(surface):
        cfg = drv.build_physics_config("louis", prescribed_fluxes=True,
                                       surface=surface)
        means, _ps = drv._rollout_means(
            None, base_cfg=cfg, case=case, dt=60.0, hours=hours,
            analysis_hours=hours, chunk_steps=5)
        return _np.asarray(means["u"])

    base = _run(surf)
    bumped = _run(surf._replace(Cd_neutral=surf.Cd_neutral * 3.0))
    assert not _np.allclose(base, bumped), (
        "tripling Cd_neutral did not change the wind profile; the surface "
        "config is not reaching the flux consumer")


@pytest.mark.skipif(not _bomex_available(), reason="BOMEX gSAM deck not cached")
def test_dt_must_divide_the_analysis_window(tmp_path, monkeypatch):
    """Otherwise the two sides average different spans while the report claims
    one window."""
    import types
    import numpy as _np
    fake_ref = types.SimpleNamespace(
        source_dir=str(tmp_path), window_hours=(4.0, 6.0), n_frames=13,
        mask=_np.ones(4, dtype=bool), weights=_np.full(4, 0.25),
        z_les=_np.linspace(20.0, 3000.0, 8),
        profiles={"theta": _np.linspace(300.0, 303.0, 4),
                  "qv": _np.full(4, 1e-2)},
        profiles_les={}, scored_variables=lambda: ("theta", "qv"),
        window_label="4.00-6.00 h",
    )
    monkeypatch.setattr(drv, "load_les_reference", lambda *a, **k: fake_ref)
    monkeypatch.setattr(drv, "_half_pressures",
                        lambda case: _np.linspace(7e4, 1e5, 5))
    monkeypatch.setattr(drv, "load_case", lambda *a, **k: types.SimpleNamespace(
        nlev=4, dt=60.0, p_s=1.0e5, sigma_top=0.7,
        spec=types.SimpleNamespace(les_z0_m=1e-4, bulk_ch=None, bulk_ce=None),
        z_full=_np.linspace(3000.0, 20.0, 4),
        p_full=_np.linspace(7e4, 1e5, 4),
        u_profile=_np.full(4, -8.0), v_profile=_np.zeros(4),
        les_domain_top_m=3000.0,
        forcing=types.SimpleNamespace(prescribe="fluxes")))
    monkeypatch.setattr(
        drv, "build_surface_config",
        lambda c, **k: types.SimpleNamespace(
            z0=1e-4, z_ref=20.0, Cd_neutral=1.07e-3, Ch_neutral=0.0,
            bulk_scheme="constant"))
    # a 7000 s step cannot land on a 2 h window within half a step
    with pytest.raises(SystemExit, match="cannot"):
        drv.main(["--case", "bomex", "--les-dir", str(tmp_path),
                  "--outdir", str(tmp_path / "o"), "--dt", "7000",
                  "--nlev", "16", "--schemes", "louis", "--skip-tuning"])


# --- a blown-up rollout must score WORST, not best -------------------------

def test_nonfinite_prediction_scores_worst_not_best():
    """safe_sqrt(NaN) is 0.0 and 0 is the PERFECT score, so a scheme that blows
    up would rank first. Observed live: an mynn25 CBL arm went non-finite and
    scored 0.000 against louis's 1.938.
    """
    import types
    import jax.numpy as jnp
    import numpy as _np

    nlev = 6
    ref = types.SimpleNamespace(
        mask=_np.ones(nlev, dtype=bool),
        weights=_np.full(nlev, 1.0 / nlev),
        profiles={"theta": _np.linspace(300.0, 303.0, nlev)},
        scored_variables=lambda: ("theta",),
    )
    p_full = _np.linspace(9.0e4, 1.0e5, nlev)

    good = {"T": jnp.asarray(_np.linspace(300.0, 303.0, nlev)),
            "qv": jnp.zeros(nlev), "u": jnp.zeros(nlev), "v": jnp.zeros(nlev)}
    bad = {**good, "T": jnp.full(nlev, jnp.nan)}

    _c, s_good, bad_good = drv.score_against_les(
        good, reference=ref, p_full=p_full, scored=("theta",))
    _c, s_bad, bad_bad = drv.score_against_les(
        bad, reference=ref, p_full=p_full, scored=("theta",))
    # The FLAG is the contract, not the magnitude: a near-uniform reference
    # over the spread floor makes a legitimately huge finite score.
    assert not bool(bad_good) and bool(bad_bad)
    s_good, s_bad = float(s_good), float(s_bad)
    assert _np.isfinite(s_bad), "penalty must be finite so the line search works"
    assert s_bad >= drv.NONFINITE_PENALTY * 0.99, s_bad
    assert s_bad > s_good, (
        f"a non-finite rollout scored {s_bad} against a good {s_good}; "
        "it must lose, not win")


def test_safe_sqrt_still_returns_zero_for_nan():
    """Documents WHY the penalty lives at the scoring boundary: safe_sqrt's
    NaN->0 behaviour is deliberate (finite gradient at a perfect fit) and is
    shared with the RCE campaign, so it is not changed here."""
    import jax.numpy as jnp
    from legoesm.training.scm_rce_metrics import safe_sqrt
    assert float(safe_sqrt(jnp.asarray(float("nan")))) == 0.0


# --- profile capture: DEFAULT and TUNED both reach the npz ------------------

def _profiles_arm(nlev: int = 5):
    """The minimum CaseArm surface `_write_case_profiles` reads."""
    import types
    import numpy as _np
    ref = types.SimpleNamespace(
        mask=_np.ones(nlev, dtype=bool),
        weights=_np.full(nlev, 1.0 / nlev),
        z_les=_np.linspace(20.0, 3000.0, 8),
        window_hours=(4.0, 6.0),
        profiles={"theta": _np.linspace(300.0, 303.0, nlev)},
        profiles_les={"theta": _np.linspace(300.0, 303.0, 8)},
    )
    case = types.SimpleNamespace(
        z_full=_np.linspace(3000.0, 20.0, nlev),
        p_full=_np.linspace(7.0e4, 1.0e5, nlev),
    )
    return types.SimpleNamespace(
        name="bomex", case=case, reference=ref, scored=("theta",))


def test_write_case_profiles_carries_both_parameter_states(tmp_path):
    """The npz must hold the tuned profiles as well as the default ones.

    Without the tuned family the per-case figure can only draw the STARTING
    point of the fit, which is what made the earlier figure carry default
    curves under a tuned legend order.
    """
    import numpy as _np
    nlev = 5
    arm = _profiles_arm(nlev)
    default = {"louis": {"theta": _np.full(nlev, 300.0),
                         "qv": _np.zeros(nlev), "u": _np.zeros(nlev),
                         "v": _np.zeros(nlev)}}
    tuned = {"louis": {"theta": _np.full(nlev, 301.0),
                       "qv": _np.zeros(nlev), "u": _np.zeros(nlev),
                       "v": _np.zeros(nlev)}}
    drv._write_case_profiles(tmp_path, arm, default, tuned)

    data = _np.load(tmp_path / "profiles_bomex.npz", allow_pickle=True)
    assert "scm_louis_theta" in data.files
    assert "scm_louis_tuned_theta" in data.files
    # Distinguishable, so a plot cannot draw one and label it the other.
    assert float(data["scm_louis_theta"][0]) == 300.0
    assert float(data["scm_louis_tuned_theta"][0]) == 301.0


def test_an_untuned_scheme_contributes_no_tuned_keys(tmp_path):
    """An excluded/failed arm has no tuned rollout; the npz must say so by
    OMITTING the key rather than by duplicating its default profile, which a
    plotter would draw as 'tuning changed nothing'."""
    import numpy as _np
    nlev = 5
    arm = _profiles_arm(nlev)
    default = {"mynn25": {"theta": _np.full(nlev, 300.0),
                          "qv": _np.zeros(nlev), "u": _np.zeros(nlev),
                          "v": _np.zeros(nlev)}}
    drv._write_case_profiles(tmp_path, arm, default, {})
    data = _np.load(tmp_path / "profiles_bomex.npz", allow_pickle=True)
    assert "scm_mynn25_theta" in data.files
    assert "scm_mynn25_tuned_theta" not in data.files


def test_scheme_result_declares_the_tuned_profile_slot():
    """`main` copies this field off the tuning result; a rename that misses
    one side would silently drop every tuned profile."""
    import dataclasses
    fields = {f.name for f in dataclasses.fields(drv.SchemeResult)}
    assert "profiles_tuned" in fields


# --- the report names the parameter VALUES, prior and tuned -----------------

def _minimal_arm_for_report():
    import types
    import numpy as _np
    ref = types.SimpleNamespace(
        window_label="4.00-6.00 h (13 frames)", window_hours=(4.0, 6.0),
        n_frames=13, mask=_np.ones(4, dtype=bool),
    )
    case = types.SimpleNamespace(
        nlev=4, p_s=1.0e5,
        spec=types.SimpleNamespace(bulk_ch=None, bulk_ce=None),
        forcing=types.SimpleNamespace(prescribe="fluxes"),
    )
    return types.SimpleNamespace(
        name="bomex", case=case, reference=ref, scored=("theta",),
        les_dir="/nowhere", dt=60.0, prescribed_fluxes=True,
        surface=types.SimpleNamespace(Cd_neutral=1.07e-3, Ch_neutral=0.0,
                                      z0=1e-4, z_ref=20.0),
    )


def _report_args(tmp_path):
    import types
    return types.SimpleNamespace(
        case=None, radiation_confound=None, nlev=4, tier="extended",
        optimizer="muon", lr=0.1, steps=2, joint_aggregation="mean",
        relative_norm_floor=0.05, microphysics="none", seed=0, init_jitter=0.0,
        kessler_variant=None, smag_stability_form="lilly",
    )


def test_summary_lists_the_prior_and_tuned_value_of_every_trained_param(
        tmp_path):
    """A score says the fit helped; only the values say what it DID.

    They were previously reachable only by reading tuned_parameters.json by
    hand, which is not a report.
    """
    arm = _minimal_arm_for_report()
    res = drv.SchemeResult(scheme="louis", status="tuned")
    res.score_default, res.score_tuned = 0.48, 0.43
    res.frozen = {"atm.turb.LouisConfig.b_unstable": "|grad| <= 1e-14"}
    res.parameters = [
        {"name": "atm.turb.LouisConfig.b_stable", "units": "1",
         "default": 5.0, "tuned": 6.25, "lower": 1.0, "upper": 20.0,
         "trained": True, "frozen_reason": None},
        {"name": "atm.turb.LouisConfig.b_unstable", "units": "1",
         "default": 7.5, "tuned": None, "lower": 1.0, "upper": 20.0,
         "trained": False,
         "frozen_reason": "|grad| <= 1e-14 in preflight"},
    ]
    drv._write_outputs(tmp_path, _report_args(tmp_path), [arm], [res])
    text = (tmp_path / "summary.md").read_text()

    assert "## Parameters, prior and tuned" in text
    assert "b_stable" in text
    assert "5" in text and "6.25" in text
    assert "+25.0%" in text, "the report must say how far each parameter moved"
    # The frozen one is COUNTED but not listed: with 48 leaves and 15 frozen,
    # listing them buries the ones that moved.
    assert "1 trained, 1 frozen" in text
    assert "b_unstable" not in text


def test_a_zero_prior_does_not_print_an_infinite_change(tmp_path):
    """`(tuned - 0)/|0|` is inf, which renders as a percentage and reads as a
    real number."""
    arm = _minimal_arm_for_report()
    res = drv.SchemeResult(scheme="tke", status="tuned")
    res.score_default, res.score_tuned = 0.8, 0.7
    res.parameters = [
        {"name": "atm.turb.TKEConfig.some_offset", "units": "1",
         "default": 0.0, "tuned": 0.25, "lower": -1.0, "upper": 1.0,
         "trained": True, "frozen_reason": None},
    ]
    drv._write_outputs(tmp_path, _report_args(tmp_path), [arm], [res])
    text = (tmp_path / "summary.md").read_text()
    assert "inf" not in text.lower()
    assert "+0.25 (prior 0)" in text


def test_a_scheme_with_nothing_trained_says_so(tmp_path):
    arm = _minimal_arm_for_report()
    res = drv.SchemeResult(scheme="mynn25", status="no_active_gradient")
    res.score_default = 1.2
    res.frozen = {"a": "x", "b": "y"}
    drv._write_outputs(tmp_path, _report_args(tmp_path), [arm], [res])
    text = (tmp_path / "summary.md").read_text()
    assert "no trained parameters (no_active_gradient; 2 frozen)" in text


def test_the_multicase_report_is_titled_with_its_regimes(tmp_path):
    """args.case is None under --cases, which titled every multi-case report
    'vs LES - None'."""
    arm = _minimal_arm_for_report()
    res = drv.SchemeResult(scheme="louis", status="ok", score_default=0.5)
    drv._write_outputs(tmp_path, _report_args(tmp_path), [arm], [res])
    head = (tmp_path / "summary.md").read_text().splitlines()[0]
    assert "None" not in head and "bomex" in head


# --- the tuned non-finite flag, and partial reports --------------------------

def test_a_tuned_blowup_reaches_the_report_and_loses_its_rank(tmp_path,
                                                              monkeypatch):
    """An arm whose TUNED parameters blow up must not stay rankable.

    `tune_scheme_multicase` computes the tuned evaluation's non-finite flag on
    its OWN fresh SchemeResult, and `main`'s handoff list omitted it, so the
    flag was computed and dropped -- a scheme that blew up only after tuning
    kept the clean flag from its default evaluation and could be ranked first.
    Exercises the HANDOFF, which a source search of the tuning function cannot.
    """
    arm = _minimal_arm_for_report()
    res = drv.SchemeResult(scheme="louis", status="tuned")
    res.score_default, res.score_tuned = 0.48, 0.20    # "best" on score alone
    res.nonfinite_cases = ["bomex"]                    # ... but it blew up
    clean = drv.SchemeResult(scheme="tke", status="tuned")
    clean.score_default, clean.score_tuned = 0.9, 0.8

    drv._write_outputs(tmp_path, _report_args(tmp_path), [arm], [res, clean])
    rows = (tmp_path / "ranking.csv").read_text().splitlines()
    by_scheme = {r.split(",")[1]: r.split(",")[0] for r in rows[1:]}
    assert by_scheme["louis"] == "EXCLUDED", (
        "an arm with a non-finite case must not be ranked, however good its "
        f"score; got rank {by_scheme['louis']}")
    assert by_scheme["tke"] == "1"
    assert "nonfinite_rollout" in (tmp_path / "summary.md").read_text()


def test_main_unions_the_default_and_tuned_nonfinite_flags():
    """A plain copy would OVERWRITE the default flag with the tuned one, so
    an arm that blew up before tuning and not after would come back clean."""
    import inspect
    src = inspect.getsource(drv.main)
    # Anchored on the TUNED side, not on the first `res.nonfinite_cases` --
    # that one is the DEFAULT evaluation's assignment and matching it made the
    # window miss the handoff entirely.
    i = src.index("set(tuned.nonfinite_cases or [])")
    window = src[max(0, i - 200):i + 60]
    assert "set(res.nonfinite_cases or [])" in window and "|" in window, (
        "the handoff must UNION the default and tuned flags; a copy would "
        "overwrite the default one")


def test_a_partial_report_says_so(tmp_path):
    """The report is rewritten after every scheme so a killed campaign still
    yields what finished. Without a completeness marker that partial report is
    indistinguishable from a full one, and its own prose describes a finished
    comparison."""
    import json
    arm = _minimal_arm_for_report()
    args = _report_args(tmp_path)
    args.resolved_schemes = ["louis", "tke", "ysu"]
    args.run_complete = False
    res = drv.SchemeResult(scheme="louis", status="tuned")
    res.score_default, res.score_tuned = 0.48, 0.43

    drv._write_outputs(tmp_path, args, [arm], [res])
    text = (tmp_path / "summary.md").read_text()
    assert "PARTIAL" in text and "1 of 3" in text
    assert "tke" in text and "ysu" in text, "must name what is still missing"
    payload = json.loads((tmp_path / "tuned_parameters.json").read_text())
    assert payload["run_complete"] is False
    assert payload["schemes_missing"] == ["tke", "ysu"]


def test_a_finished_report_carries_no_partial_banner(tmp_path):
    import json
    arm = _minimal_arm_for_report()
    args = _report_args(tmp_path)
    args.resolved_schemes = ["louis"]
    args.run_complete = True
    res = drv.SchemeResult(scheme="louis", status="tuned")
    res.score_default, res.score_tuned = 0.48, 0.43

    drv._write_outputs(tmp_path, args, [arm], [res])
    assert "PARTIAL" not in (tmp_path / "summary.md").read_text()
    payload = json.loads((tmp_path / "tuned_parameters.json").read_text())
    assert payload["run_complete"] is True
    assert payload["schemes_missing"] == []


# --- a time-varying flux is never frozen into the closure's scalar ----------

def test_a_time_varying_flux_is_not_handed_to_the_closures_scalar():
    """SurfaceLayerConfig carries ONE scalar. Handing Wangara's diurnal cycle
    to it froze the 09:00 value for all 8 h AND switched the SCMForcing
    channel off, so the SCM ran a constant 113.4 W/m^2 against an LES driven
    by the cycle. Every closure then scored ~9x the LES profile's own spread
    there -- scheme-independent, i.e. the arm, not the closures.

    Declining the SCALAR is now a route SELECTION, not the end of the handover:
    such a case goes through ``SCMForcing.flux_to_closure`` instead (below).
    """
    from legoesm.atmosphere.forcing.scm.analytic_scm_case import (
        load_analytic_scm_case,
    )
    wangara = load_analytic_scm_case("wangara", nlev=16, dt=10.0)
    assert wangara.forcing.prescribe == "fluxes"
    assert drv.surface_flux_varies_in_time(wangara)
    assert drv.deck_surface_scalar_fluxes(wangara) is None, (
        "a case whose flux varies in time must decline the SCALAR route")

    surface = drv.build_surface_config(wangara, flux_to_closure=True)
    assert surface.prescribed_shflx_w_m2 is None
    assert surface.prescribed_lhflx_w_m2 is None
    # ...and the closure's own heat exchange stays zeroed, so the per-step
    # override is the ONLY source of the surface heat flux (no double count).
    assert surface.Ch_neutral == 0.0


def test_the_time_varying_route_keeps_the_forcing_channel_live():
    """The two routes differ in WHERE the flux is applied, not whether.

    The steady route switches ``prescribe`` off and writes a config scalar;
    the time-varying route leaves ``prescribe='fluxes'`` and ``w_th_s`` intact
    and flips ``flux_to_closure``, which redirects the same callable from a
    column tendency to the closure's boundary condition. Getting these
    backwards -- switching the channel off without a scalar to replace it --
    is what silently gave the closure a surface heat flux of zero.
    """
    import dataclasses

    from legoesm.atmosphere.forcing.scm.analytic_scm_case import (
        load_analytic_scm_case,
    )
    from legoesm.atmosphere.forcing.scm.scm_forcing import validate_forcing

    wangara = load_analytic_scm_case("wangara", nlev=16, dt=10.0)
    routed = dataclasses.replace(
        wangara, forcing=wangara.forcing._replace(flux_to_closure=True))
    validate_forcing(routed.forcing)
    assert routed.forcing.prescribe == "fluxes"
    assert routed.forcing.w_th_s is not None
    # The cycle is real: the flux at 09:00 is not the flux four hours later.
    # (t is seconds since the run start; the case adds its own t_start_s.)
    early = float(routed.forcing.w_th_s(0.0))
    later = float(routed.forcing.w_th_s(4.0 * 3600.0))
    assert abs(later - early) > 0.01, (
        f"Wangara's surface flux must vary over the run: {early} -> {later}")


def test_a_steady_case_does_not_take_the_time_varying_route():
    """NON-VACUITY for the predicate that selects between the two routes."""
    from legoesm.atmosphere.forcing.scm.analytic_scm_case import (
        load_analytic_scm_case,
    )
    for name in ("cbl", "gabls1", "ekman"):
        case = load_analytic_scm_case(name, nlev=16, dt=10.0)
        assert not drv.surface_flux_varies_in_time(case), name


@pytest.mark.parametrize("case_name", ["cbl", "gabls1"])
def test_a_steady_flux_is_still_handed_over(case_name):
    """NON-VACUOUS: the refusal must be specific to the time-varying case, or
    it has silently disabled the flag everywhere."""
    from legoesm.atmosphere.forcing.scm.analytic_scm_case import (
        load_analytic_scm_case,
    )
    case = load_analytic_scm_case(case_name, nlev=16, dt=10.0)
    got = drv.deck_surface_scalar_fluxes(case)
    assert got is not None, case_name
    shf, lhf = got
    assert abs(shf) > 1.0 and lhf == 0.0, (case_name, shf, lhf)
    surface = drv.build_surface_config(case, flux_to_closure=True)
    assert surface.prescribed_shflx_w_m2 == pytest.approx(shf)


# --- line search: stalled-fit verdict ---------------------------------------

def test_line_search_verdict_branches():
    """Accept wins outright; an uphill direction earns exactly ONE retry."""
    v = drv.line_search_verdict
    # Accepted -> nothing else matters, including an uphill dL (the scale that
    # was accepted is the evidence, not the sign of the full-length step).
    assert v(accepted=True, restarted=False, dir_deriv=+1.0) == "accept"
    assert v(accepted=True, restarted=True, dir_deriv=-1.0) == "accept"
    # Rejected and DESCENT: shrinking the same direction is all the ladder can
    # do and it already failed, so the fit has genuinely stalled.
    assert v(accepted=False, restarted=False, dir_deriv=-1.0) == "stop"
    assert v(accepted=False, restarted=False, dir_deriv=0.0) == "stop"
    # Rejected and UPHILL: retry once without the momentum buffer...
    assert v(accepted=False, restarted=False, dir_deriv=+1.0) == "restart"
    # ...but only once, or a persistently uphill step loops forever.
    assert v(accepted=False, restarted=True, dir_deriv=+1.0) == "stop"


def test_stale_momentum_really_can_point_uphill():
    """NON-VACUOUS premise check for the retry above.

    The retry only pays for itself if Adam's update can genuinely disagree in
    SIGN with the current gradient. Feed the optimizer a large gradient and
    then its opposite: the momentum average still points the old way, so
    ``sum(grad . update) > 0`` -- an uphill direction that no line-search scale
    can rescue. Re-initialising the state (what the driver does on a stall)
    must restore a descent direction on the SAME gradient.
    """
    import jax.numpy as jnp
    import optax

    opt = optax.adam(learning_rate=1e-2)
    params = jnp.array([1.0])
    state = opt.init(params)

    for _ in range(6):                      # build momentum pointing one way
        updates, state = opt.update(jnp.array([+1.0]), state, params)
    g_now = jnp.array([-1.0])               # gradient reverses
    updates, _ = opt.update(g_now, state, params)
    assert float(jnp.sum(g_now * updates)) > 0.0, "premise: no uphill step"

    updates_fresh, _ = opt.update(g_now, opt.init(params), params)
    assert float(jnp.sum(g_now * updates_fresh)) < 0.0, (
        "a freshly initialised optimizer must descend on the current gradient")


# --- DYCOMS-II RF02 SCM arm -------------------------------------------------

def _rf02_available() -> bool:
    try:
        from legoesm.atmosphere.forcing.scm.sam_case_scm import (
            SAM_SCM_CASES, resolve_sam_case_dir,
        )
        return Path(
            resolve_sam_case_dir(SAM_SCM_CASES["rf02"].gsam_dir)).is_dir()
    except Exception:
        return False


@pytest.mark.skipif(not _rf02_available(),
                    reason="DYCOMS_RF02 gSAM deck not cached")
def test_rf02_is_a_selectable_case_with_a_running_column():
    """The new case must reach the tuner's own entry points, not just the
    registry: a case that loads but cannot be integrated is not a case."""
    jax.config.update("jax_enable_x64", True)
    import numpy as _np

    assert "rf02" in drv.ALL_CASES
    case = drv.load_case("rf02", nlev=16, dt=30.0)
    assert case.name == "rf02"

    cfg = drv.build_physics_config("louis", prescribed_fluxes=True,
                                   simple_lw=True)
    assert cfg.radiation.scheme == "simple_lw"
    hours = 5 * 30.0 / 3600.0                      # exactly 5 steps
    means, ps_hist = drv._rollout_means(
        None, base_cfg=cfg, case=case, dt=30.0, hours=hours,
        analysis_hours=hours, chunk_steps=4,
    )
    assert ps_hist.shape == (5,)
    for name in ("T", "qv", "u", "v"):
        arr = _np.asarray(means[name])
        assert arr.shape == (16,), (name, arr.shape)
        assert _np.all(_np.isfinite(arr)), name
    drv._assert_surface_pressure_static(ps_hist, case.p_s)


@pytest.mark.skipif(not _rf02_available(),
                    reason="DYCOMS_RF02 gSAM deck not cached")
def test_rf02_scm_arm_takes_the_deck_prescribed_fluxes():
    """RF02's deck fixes SHF/LHF (SFC_FLX_FXD), so the SCM must not also run a
    bulk heat exchange on top of them."""
    case = drv.load_case("rf02", nlev=16, dt=30.0)
    fluxes = drv.deck_surface_scalar_fluxes(case)
    assert fluxes is not None
    assert case.forcing.prescribe == "fluxes"


@pytest.mark.skipif(not _rf02_available(),
                    reason="DYCOMS_RF02 gSAM deck not cached")
def test_simple_lw_sees_no_cloud_on_the_scm_side_without_microphysics():
    """What switching condensation OFF costs, kept as a live demonstration.

    `--microphysics none` leaves the column carrying q_v and nothing else. The
    Stevens (2005) kernel's optical depth is an integral of LIQUID, so it
    collapses to its clear-sky term while the LES runs Morrison and holds real
    liquid -- the stratocumulus cases lose their entire energy source. This was
    the DEFAULT until the default became the LES's own scheme; it is pinned
    here so the cost of choosing it stays visible.
    """
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    case = drv.load_case("rf02", nlev=32, dt=30.0)
    cfg = drv.build_physics_config("louis", prescribed_fluxes=True,
                                   simple_lw=True, microphysics="none")
    scm = drv._create_scm(cfg, case, 30.0)
    step = drv._make_step_once(scm, 30.0)
    carry = (scm.state, scm.phys_state)
    for k in range(5):
        carry, _ = step(carry, jnp.asarray(k))
    state, _ = carry
    assert set(state.tracers) == {"q_v"}, (
        "a condensate tracer appeared; the shared-longwave caveat needs "
        f"revisiting. tracers={sorted(state.tracers)}")


@pytest.mark.skipif(not _rf02_available(),
                    reason="DYCOMS_RF02 gSAM deck not cached")
def test_default_arm_condenses_and_carries_the_case_droplet_number():
    """The default single-column arm forms liquid, at the LES's droplet number.

    Two things have to hold for a stratocumulus closure to be scored against
    its LES at all: the column must actually condense (otherwise the shared
    longwave has no cloud and the case has no cloud-top cooling), and it must
    condense with the droplet concentration the LES prescribes (otherwise the
    two sides drizzle at different rates). RF02's 55 cm^-3 against RF01's 140
    is a factor 5 in autoconversion, so a library default of 1e8 here would be
    a real mis-forcing, not a detail.
    """
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import numpy as _np

    case = drv.load_case("rf02", nlev=32, dt=30.0)
    cfg = drv.build_physics_config(
        "louis", prescribed_fluxes=True, simple_lw=True,
        n_c_m3=case.spec.les_n_c_m3)
    assert cfg.microphysics.scheme == "morrison"
    assert cfg.microphysics.morrison.Nc_0 == pytest.approx(55.0e6)

    scm = drv._create_scm(cfg, case, 30.0)
    step = drv._make_step_once(scm, 30.0)
    carry = (scm.state, scm.phys_state)
    for k in range(10):
        carry, _ = step(carry, jnp.asarray(k))
    state, _ = carry
    assert "q_c" in state.tracers, "the default arm must be able to condense"
    q_c = _np.asarray(state.tracers["q_c"].data)
    assert _np.all(_np.isfinite(q_c))
    assert float(q_c.max()) > 1.0e-5, (
        f"RF02's saturated sub-inversion layer must form liquid; got "
        f"max q_c={float(q_c.max()):.3e} kg/kg")


def test_droplet_number_default_is_not_silently_the_library_value():
    """The guard above is only meaningful if 55e6 differs from the default."""
    from legoesm.atmosphere.physics.microphysics.config import MorrisonConfig
    assert MorrisonConfig().Nc_0 != pytest.approx(55.0e6)
    plain = drv.build_physics_config("louis", prescribed_fluxes=True)
    assert plain.microphysics.morrison.Nc_0 == pytest.approx(
        MorrisonConfig().Nc_0), (
        "a case that prescribes no droplet number must keep the scheme default")


@pytest.mark.parametrize("case_name,n_c", [("dycoms", 140.0e6),
                                           ("rf02", 55.0e6),
                                           ("astex", 100.0e6)])
def test_scm_droplet_number_matches_the_les_driver(case_name, n_c):
    """The two arms must prescribe the SAME droplet concentration.

    The LES driver and the single-column spec hold the number separately, so
    this is the same drift guard the Coriolis parameter already has.
    """
    import importlib.util as _ilu
    from legoesm.atmosphere.forcing.scm.sam_case_scm import SAM_SCM_CASES
    path = _ROOT / "scripts" / "run" / "run_dycoms_les.py"
    spec = _ilu.spec_from_file_location("_strato_les_nc", path)
    mod = _ilu.module_from_spec(spec)
    sys.modules["_strato_les_nc"] = mod
    spec.loader.exec_module(mod)
    assert mod._STRATOCUMULUS_CASES[case_name]["n_c_m3"] == pytest.approx(n_c)
    assert SAM_SCM_CASES[case_name].les_n_c_m3 == pytest.approx(n_c)


@pytest.mark.skipif(not _rf02_available(),
                    reason="DYCOMS_RF02 gSAM deck not cached")
@pytest.mark.parametrize("scheme", ["kessler", "morrison"])
@pytest.mark.parametrize("substeps", [1, 2])
def test_tracer_set_is_invariant_under_a_compiled_scan(scheme, substeps):
    """The exact failure the q_g pre-allocation fixed, pinned at its own level.

    The SCM used to pre-allocate q_c/q_r/q_i/q_s always but q_g only when
    substepping was on. Both schemes return a q_g tendency on their first call
    regardless, so the tracer dict gained a key after step 1, the carry pytree
    changed between iterations, and every scanned rollout died with "cond
    branch outputs must have the same pytree structure". Stepping eagerly does
    NOT reproduce that -- only a compiled scan does -- so this runs one.
    """
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from jax import lax

    case = drv.load_case("rf02", nlev=16, dt=30.0)
    cfg = drv.build_physics_config("louis", prescribed_fluxes=True,
                                   simple_lw=True, microphysics=scheme,
                                   n_c_m3=case.spec.les_n_c_m3)
    scm = case.create_scm(physics_config=cfg, dt=30.0,
                          microphysics_substeps=substeps)
    before = sorted(scm.state.tracers)
    assert "q_g" in before, "graupel must be allocated before the first step"
    step = drv._make_step_once(scm, 30.0)
    (state, _), _ = lax.scan(jax.jit(step), (scm.state, scm.phys_state),
                             jnp.arange(6))
    assert sorted(state.tracers) == before


@pytest.mark.skipif(not _rf02_available(),
                    reason="DYCOMS_RF02 gSAM deck not cached")
def test_kessler_allocates_graupel_but_never_makes_any():
    """The pre-allocation is bookkeeping, not a new hydrometeor.

    Kessler is a warm-rain scheme with no frozen category, so a non-zero q_g
    under it would be a wiring bug rather than a harmless zero field. Measured
    here rather than argued.
    """
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import numpy as _np
    from jax import lax

    case = drv.load_case("rf02", nlev=16, dt=30.0)
    cfg = drv.build_physics_config("louis", prescribed_fluxes=True,
                                   simple_lw=True, microphysics="kessler")
    scm = drv._create_scm(cfg, case, 30.0)
    step = drv._make_step_once(scm, 30.0)
    (state, _), _ = lax.scan(jax.jit(step), (scm.state, scm.phys_state),
                             jnp.arange(6))
    q_g = _np.asarray(state.tracers["q_g"].data)
    assert _np.max(_np.abs(q_g)) == 0.0, _np.max(_np.abs(q_g))
    # and the field it DOES make is not zero, or the check above is vacuous
    assert float(_np.max(_np.asarray(state.tracers["q_c"].data))) > 1.0e-5


@pytest.mark.skipif(not _rf02_available(),
                    reason="DYCOMS_RF02 gSAM deck not cached")
def test_the_arm_actually_receives_the_case_droplet_number():
    """Not "the two tables agree" -- what the arm the driver builds ends up with.

    A table can be right while the value never reaches the config that runs.
    """
    case = drv.load_case("rf02", nlev=16, dt=30.0)
    arm = type("Arm", (), {"case": case, "name": "rf02",
                           "prescribed_fluxes": True, "surface": None})()
    args = type("Args", (), {"microphysics": "morrison",
                             "clubb_prognostic": True})()
    cfg = drv._arm_config("louis", arm, args)
    assert cfg.microphysics.scheme == "morrison"
    assert cfg.microphysics.morrison.Nc_0 == pytest.approx(55.0e6), (
        "the arm must run RF02's 55 cm^-3, not the library default")


def test_the_les_drivers_still_run_the_scm_default_scheme():
    """The single-column default is Morrison because that is what the LES runs.

    Nothing derives it: the default is a literal. That is fine only while every
    LES driver actually runs Morrison, so this asserts exactly that, and goes
    red the day one of them changes -- at which point the comparison has
    stopped being like-for-like and the default has to follow or become
    per case.
    """
    for script in ("run_dycoms_les.py", "run_bomex_les.py", "run_rico_les.py"):
        src = (_ROOT / "scripts" / "run" / script).read_text()
        assert '"--microphysics", default="morrison"' in src \
            or "'--microphysics', default='morrison'" in src, (
            f"{script} no longer defaults to morrison; the SCM arm's default "
            "is now a different scheme from its LES")


# --- the column carries what its scheme needs -------------------------------

@pytest.mark.skipif(not _rf02_available(),
                    reason="DYCOMS_RF02 gSAM deck not cached")
def test_two_moment_scheme_gets_its_number_tracers():
    """The column used to carry six water masses and nothing else.

    The physics bridge substitutes zeros for absent tracers, so a two-moment
    scheme ran with rain and ice number pinned at zero every step -- measured,
    that switches graupel formation off outright and moves the rain tendency by
    2.8x. Names, order and units now come from the same registry the global
    model uses.
    """
    from legoesm.core.tracers import make_full_moisture_registry

    case = drv.load_case("rf02", nlev=16, dt=30.0)
    cfg = drv.build_physics_config("louis", prescribed_fluxes=True,
                                   simple_lw=True, microphysics="morrison",
                                   n_c_m3=case.spec.les_n_c_m3)
    scm = drv._create_scm(cfg, case, 30.0)
    registry = make_full_moisture_registry()
    assert set(scm.state.tracers) == set(registry.names), sorted(scm.state.tracers)
    for name, field in scm.state.tracers.items():
        want = next(t for t in registry.tracers if t.name == name)
        assert field.units == want.units, (name, field.units, want.units)


@pytest.mark.skipif(not _rf02_available(),
                    reason="DYCOMS_RF02 gSAM deck not cached")
def test_single_moment_scheme_gets_no_number_tracers():
    """Kessler needs no number variables, and must still get every water MASS.

    Sizing the allocation purely by what the scheme declares would give Kessler
    only vapour, cloud and rain -- and the bridge's tendency dictionary carries
    all six masses for every scheme, so ice and snow would reappear at step 1.
    That is the tracer-set growth the allocation exists to prevent.
    """
    case = drv.load_case("rf02", nlev=16, dt=30.0)
    cfg = drv.build_physics_config("louis", prescribed_fluxes=True,
                                   simple_lw=True, microphysics="kessler")
    tracers = drv._create_scm(cfg, case, 30.0).state.tracers
    assert set(tracers) == {"q_v", "q_c", "q_r", "q_i", "q_s", "q_g"}


@pytest.mark.skipif(not _rf02_available(),
                    reason="DYCOMS_RF02 gSAM deck not cached")
def test_number_tracers_start_empty_which_the_optics_read_as_specified():
    """Zero droplet number is the DOCUMENTED signal, not a gap.

    The cloud optics read a droplet number at or below 1 as "this scheme does
    not predict droplet number", substitute their own specified value, and
    reconstruct in-cloud condensate as q_c / cloud_fraction so a specified
    IN-CLOUD number is paired with in-cloud water. Seeding a large number
    instead takes the prognostic branch and pairs that in-cloud number with
    GRID-MEAN water: droplets too small by cf^(1/3), optical depth too large by
    cf^(-1/3), a brightening that grows without bound as a layer breaks up.
    Pinned because seeding it looks like the safer choice and is not.

    Rain and ice number are likewise empty: the model grows them.
    """
    import numpy as _np

    case = drv.load_case("rf02", nlev=16, dt=30.0)
    cfg = drv.build_physics_config("louis", prescribed_fluxes=True,
                                   simple_lw=True, microphysics="morrison",
                                   n_c_m3=case.spec.les_n_c_m3)
    tracers = drv._create_scm(cfg, case, 30.0).state.tracers
    for name in ("N_c", "N_r", "N_i"):
        got = _np.asarray(tracers[name].data)
        assert _np.all(got == 0.0), (name, got.max())


def test_slot_count_uses_the_scheme_config_not_just_its_name():
    """SDM needs two slots for condensation and EIGHT with coalescence.

    Passing only the scheme's name silently gives the coalescence
    configuration six mass slots and no number slots, so its cloud- and
    rain-number tendencies would be dropped -- the same silent zero-fill this
    change exists to remove, one config flag deeper.
    """
    from legoesm.atmosphere.physics import MicrophysicsConfig
    from legoesm.atmosphere.physics.microphysics.integration import (
        min_tracer_slots,
    )

    base = MicrophysicsConfig(scheme="sdm")
    plain = min_tracer_slots("sdm", base.sdm)
    coalescing = min_tracer_slots(
        "sdm", base.sdm._replace(column_do_coalescence=True))
    assert coalescing > plain, (plain, coalescing)
    assert min_tracer_slots("sdm") == plain, (
        "if the name-only lookup already matched the coalescing case this "
        "test would be vacuous")


@pytest.mark.parametrize("scheme", ["kessler", "morrison", "seifert_beheng",
                                    "thompson", "p3", "fast_sbm"])
def test_every_shipped_scheme_can_be_built_in_the_column(scheme):
    """A scheme that cannot be constructed is a scheme nobody can run.

    fast_sbm and p3 declare the full nine-slot layout but express their droplet
    closure differently from Morrison; an allocation that insisted on reading a
    Morrison-style droplet concentration refused them outright.
    """
    import jax.numpy as jnp
    from legoesm.atmosphere.forcing.scm.scm import SingleColumnModel

    cfg = drv.build_physics_config("louis", prescribed_fluxes=False,
                                   microphysics=scheme)
    scm = SingleColumnModel.create(
        physics_config=cfg, nlev=8, dt=60.0,
        T_profile=jnp.linspace(230.0, 290.0, 8),
        q_v_profile=jnp.full((8,), 1.0e-3))
    assert "q_g" in scm.state.tracers, scheme


def test_clubb_routec_inversion_flag_reaches_clubb_config_and_refuses_inert():
    assert drv.parse_args(["--clubb-routec-inversion"]).clubb_routec_inversion is True
    assert drv.parse_args([]).clubb_routec_inversion is False
    cfg = drv.build_physics_config("clubb", prescribed_fluxes=False,
                                   clubb_routec_inversion=True)
    assert cfg.turbulence.clubb_routec_inversion is True
    assert drv.build_physics_config("clubb", prescribed_fluxes=False
                                    ).turbulence.clubb_routec_inversion is False
    with pytest.raises(ValueError, match="silently inert"):
        drv.build_physics_config("clubb", prescribed_fluxes=False,
                                 clubb_prognostic=False, clubb_routec_inversion=True)
    with pytest.raises(ValueError, match="silently inert"):
        drv.build_physics_config("smagorinsky", prescribed_fluxes=False,
                                 clubb_routec_inversion=True)
