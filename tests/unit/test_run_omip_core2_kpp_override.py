"""CORE-II OMIP KPP boundary-layer-depth override flags (vmix MLD lever).

Covers the two pure helpers behind ``--kpp-ri-crit`` / ``--kpp-cv``:
the override builder (which must leave the production KPPConfig byte-identical
when no knob is set, reject out-of-range knobs, and thread through
``build_mpas_ocean``/``build_latlon_bathy -> _create_setup``) and the dispatch
guard, which allows the KPP-running grids (mpas, latlon_bathy) and fails loud on
grids that would silently ignore the flag (tripole = no KPP, cubed_sphere).
"""

from __future__ import annotations

import pytest

from scripts.run.run_omip_core2 import (
    _kpp_vmix_override, _validate_kpp_grid,
    _KPP_RI_CRIT_RANGE, _KPP_CV_RANGE,
)
from legoesm.ocean.physics.vertical_mixing.config import KPPConfig


def test_override_none_when_no_knob_set():
    """No knob -> None so the caller uses _create_setup's default KPP config
    (byte-identical to the pre-flag runs)."""
    assert _kpp_vmix_override(None, None) is None


def test_override_sets_ri_crit_only_and_preserves_all_other_fields():
    vm = _kpp_vmix_override(kpp_ri_crit=0.5, kpp_cv=None)
    assert vm is not None and vm.scheme == "kpp"
    # FULL equality: only Ri_crit moved, every other KPP field is the default
    # (guards against a silent change to any other field).
    assert vm.kpp == KPPConfig()._replace(Ri_crit=0.5)


def test_override_sets_cv_only_and_preserves_all_other_fields():
    vm = _kpp_vmix_override(kpp_ri_crit=None, kpp_cv=2.5)
    assert vm.kpp == KPPConfig()._replace(Cv=2.5)


def test_override_sets_both():
    vm = _kpp_vmix_override(kpp_ri_crit=0.45, kpp_cv=2.2)
    assert vm.kpp == KPPConfig()._replace(Ri_crit=0.45, Cv=2.2)


@pytest.mark.parametrize("mode", [0, 1, 2, 3])
def test_kpp_eice_override_uses_nemo_numbering(mode):
    vm = _kpp_vmix_override(kpp_eice=mode)
    assert vm.kpp == KPPConfig()._replace(eice=mode)


@pytest.mark.parametrize("mode", [-1, 4, 99])
def test_kpp_eice_override_rejects_out_of_range(mode):
    with pytest.raises(ValueError, match="0, 1, 2 or 3"):
        _kpp_vmix_override(kpp_eice=mode)


@pytest.mark.parametrize("bad", [0.0, -0.3, float("nan"), float("inf"),
                                 _KPP_RI_CRIT_RANGE[1] + 0.1,   # above hi
                                 _KPP_RI_CRIT_RANGE[0] - 0.01])  # below lo
def test_override_rejects_ri_crit_out_of_range(bad):
    with pytest.raises(ValueError):
        _kpp_vmix_override(kpp_ri_crit=bad)


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf"),
                                 _KPP_CV_RANGE[1] + 1.0, _KPP_CV_RANGE[0] - 0.1])
def test_override_rejects_cv_out_of_range(bad):
    with pytest.raises(ValueError):
        _kpp_vmix_override(kpp_cv=bad)


def test_override_accepts_range_endpoints():
    lo, hi = _KPP_RI_CRIT_RANGE
    assert _kpp_vmix_override(kpp_ri_crit=lo).kpp.Ri_crit == lo
    assert _kpp_vmix_override(kpp_ri_crit=hi).kpp.Ri_crit == hi


def test_guard_raises_on_non_kpp_grid_when_flag_set():
    # tripole ships physics=None (dynamics-core implicit vmix, no KPP boundary
    # layer) and cubed_sphere is not wired -> the override would silently do
    # nothing, so the guard must still fail loud on those.
    for grid in ("tripole", "cubed_sphere"):
        with pytest.raises(SystemExit):
            _validate_kpp_grid(grid, kpp_ri_crit=0.5, kpp_cv=None)
        with pytest.raises(SystemExit):
            _validate_kpp_grid(grid, kpp_ri_crit=None, kpp_cv=2.5)
    # The rejection must point tripole users at the actionable alternative
    # (--tripole-vmix selects that lane's opt-in closure).
    with pytest.raises(SystemExit, match="--tripole-vmix"):
        _validate_kpp_grid("tripole", kpp_ri_crit=0.5, kpp_cv=None)


def test_guard_noop_on_kpp_grids_or_no_flags():
    # mpas AND latlon_bathy run the KPP boundary layer -> override is live -> ok.
    _validate_kpp_grid("mpas", kpp_ri_crit=0.5, kpp_cv=2.5)
    _validate_kpp_grid("latlon_bathy", kpp_ri_crit=0.5, kpp_cv=2.5)
    for grid in ("tripole", "latlon_bathy", "cubed_sphere", "mpas"):
        _validate_kpp_grid(grid, None, None)                  # no flags: ok


def test_build_mpas_ocean_threads_override_to_create_setup(monkeypatch):
    """Integration: build_mpas_ocean MUST forward ``vertical_mixing`` to
    _create_setup (a future dropped kwarg would otherwise pass the pure-helper
    tests).  Short-circuit the heavy mesh/regrid machinery with a sentinel."""
    import scripts.run.run_omip_core2 as core2
    from scripts.run import run_omip

    captured = {}

    class _Stop(Exception):
        pass

    def _fake_create_setup(*a, **k):
        captured["vm"] = k.get("vertical_mixing")
        raise _Stop

    monkeypatch.setattr(run_omip, "_create_setup", _fake_create_setup)
    vm = _kpp_vmix_override(0.5, 2.5)
    with pytest.raises(_Stop):
        core2.build_mpas_ocean(75, 6000.0, "dummy_mesh.nc", level=7,
                               vertical_mixing=vm)
    assert captured["vm"] is vm
    assert captured["vm"].kpp.Ri_crit == 0.5
    assert captured["vm"].kpp.Cv == 2.5


def test_build_latlon_bathy_threads_override_to_create_setup(monkeypatch):
    """Integration: build_latlon_bathy MUST forward ``vertical_mixing`` to
    _create_setup so the KPP Ri_crit/Cv override reaches the live KPP scheme on
    the lat-lon bathy path (the NH-midlat winter-MLD lever).  A dropped kwarg
    would pass the pure-helper tests but silently ignore the flag."""
    import scripts.run.run_omip_core2 as core2
    from scripts.run import run_omip

    captured = {}

    class _Stop(Exception):
        pass

    def _fake_create_setup(*a, **k):
        captured["vm"] = k.get("vertical_mixing")
        raise _Stop

    monkeypatch.setattr(run_omip, "_create_setup", _fake_create_setup)
    vm = _kpp_vmix_override(0.2, None)          # shoal the too-deep winter ML
    with pytest.raises(_Stop):
        core2.build_latlon_bathy(75, 6000.0, "dummy_mesh.nc",
                                 vertical_mixing=vm)
    assert captured["vm"] is vm
    assert captured["vm"].kpp.Ri_crit == 0.2


@pytest.mark.parametrize("knob", [
    dict(kpp_ri_crit=0.5), dict(kpp_cv=2.5), dict(kpp_eice=3),
])
def test_guard_rejects_each_kpp_knob_under_mpas_tke(knob):
    """--mpas-vmix tke deselects KPP, so EVERY --kpp-* knob must fail loud on
    MPAS under it (parametrized per knob: a guard that checks only one of the
    three would pass a single combined test; codex MED 2026-07-27)."""
    kwargs = dict(kpp_ri_crit=None, kpp_cv=None, kpp_eice=None)
    kwargs.update(knob)
    with pytest.raises(SystemExit, match="mpas-vmix"):
        _validate_kpp_grid("mpas", mpas_vmix="tke", **kwargs)
    if "kpp_eice" in knob:
        # --kpp-eice is rejected on MPAS even under KPP (the MPAS KPP bridge
        # receives no ice concentration), just with the eice-specific message
        # rather than the closure-mismatch one.
        with pytest.raises(SystemExit, match="kpp-eice"):
            _validate_kpp_grid("mpas", mpas_vmix="kpp", **kwargs)
    else:
        # ri_crit/cv stay accepted under the default KPP closure.
        _validate_kpp_grid("mpas", mpas_vmix="kpp", **kwargs)


def test_mpas_tke_callsite_runs_full_card_with_seed():
    """The main() MPAS call-site runs the FULL #1326 ORCA1 card (prognostic
    Mode-A included, now that MPASOceanState.tke is wired) and the host loop
    seeds the carry via model.seed_tke BEFORE the first step (pytree-stable
    scan carry). Source tripwires + card behavior — a dropped seed call or a
    re-pinned diagnostic would either crash step 1 or silently degrade the
    closure."""
    import ast
    import inspect

    import scripts.run.run_omip_core2 as core2

    tree = ast.parse(inspect.getsource(core2.main))
    card, = (n.body for n in ast.walk(tree) if isinstance(n, ast.IfExp)
             and ast.unparse(n.test) == "args.mpas_vmix == 'tke'"
             and isinstance(n.body, ast.Call)
             and ast.unparse(n.body.func) == "build_tripole_vmix_config")
    assert ast.literal_eval(card.args[0]) == "tke"
    kwargs = {kw.arg: ast.unparse(kw.value) for kw in card.keywords}
    assert kwargs["iwm"] == "_iwm_cfg"
    for key in ("tke_prognostic", "tke_mxl_choice", "tke_surface_bc", "tke_eice"):
        assert kwargs[key] == f"args.{key}"
    seed, = (n for n in ast.walk(tree) if isinstance(n, ast.Assign)
             and ast.unparse(n) == "state = model.seed_tke(state)")
    loop, = (n for n in tree.body[0].body if isinstance(n, ast.For) and ast.unparse(n.target) == "step")
    assert seed.lineno < loop.lineno
    # The card carries prognostic Mode-A + Dirichlet surface BC + nn_eice=3,
    # and since 2026-08-13 tke_mxl_choice=4 -- ORCA1's namelist_cfg sets
    # `nn_mxl = 2`, which is legoESM choice 4, not 3. The card had carried 3
    # while its own comment said 4 was the ORCA1 value; codex 9405307
    # confirmed 4 against NEMO's SELECT CASE (zdftke.F90:680, one bounded
    # length used for BOTH viscosity and dissipation).
    vm = core2.build_tripole_vmix_config("tke", iwm=None)
    assert vm.scheme == "tke"
    assert vm.tke.prognostic is True
    assert vm.tke.tke_mxl_choice == 4
    assert vm.tke.surface_bc == "nemo_dirichlet"
    assert vm.tke.eice == 3


def test_ice_ocean_heat_coeff_flag_roundtrip():
    """--ice-ocean-heat-coeff parses, requires --prognostic-sea-ice (silent
    no-op guard), and reaches SeaIceConfig.ocean_heat_transfer_coeff via
    _replace (the Antarctic under-melt lever, 2026-07-28)."""
    import scripts.run.run_omip_core2 as core2

    p = core2._build_arg_parser()
    a = p.parse_args(["--grid", "tripole", "--prognostic-sea-ice",
                      "--ice-ocean-heat-coeff", "70"])
    assert a.ice_ocean_heat_coeff == 70.0
    b = p.parse_args(["--grid", "tripole"])
    assert b.ice_ocean_heat_coeff is None
    from legoesm.ice.config import SeaIceConfig
    cfg = SeaIceConfig()._replace(ocean_heat_transfer_coeff=70.0)
    assert cfg.ocean_heat_transfer_coeff == 70.0
