"""Every E&M2009 deck in config/esoteric/ builds through run_coupled."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rc = _load("_run_coupled_esoteric", "scripts/run/run_coupled.py")
mg = _load("_make_geography_esoteric", "scripts/data/make_geography.py")
DECKS = sorted((REPO / "config" / "esoteric").glob("em2009_*.yaml"))
CASES = [p for p in DECKS if p.name != "em2009_base.yaml"]


def test_four_cases():
    assert [p.stem for p in CASES] == ["em2009_aquaplanet", "em2009_drake",
                                       "em2009_eqpas", "em2009_ridge"]


@pytest.mark.parametrize("deck", CASES, ids=lambda p: p.stem)
def test_deck_builds(deck, tmp_path):
    shape = deck.stem.split("_")[1]
    geo = str(tmp_path / f"{shape}.nc")
    mg.idealized(shape, barrier_lon=None if shape == "aquaplanet" else 0.0).to_netcdf(geo)
    d = rc.main(["--config", str(deck), "--geography", geo, "--output",
                 str(tmp_path / "run"), "--days", "1"], build_only=True)
    a, c = d._atm.config, d.coupled_cfg
    assert a.geography == geo and a.grid.resolution == 5 and a.dycore.dt == 225.0
    assert c.atm_owns_surface and c.land_mode == "none" and c.ocean_mode == "dynamic"
    assert a.use_multilayer_land == (shape != "aquaplanet") and a.gravity_wave_drag == "none" and not a.unfused_radiation
    assert a.zm_land_fraction == ("none" if shape == "aquaplanet" else "required")
    assert a.ic == "standard" and a.T_init == 300.0
    assert c.ocean_vertical_mixing == "tke"
    assert c.mpas_normalize_freshwater is False    # the ocean keeps its water (#3438)
    r = c.ocean_tracer_dt_level_ratio
    if shape == "ridge":
        r = np.asarray(r)
        assert r.shape == (20,) and r[:8].tolist() == [1.0] * 8 and r[-1] == 20.0
        np.testing.assert_allclose(r[8:], 20.0 ** ((np.arange(8, 20) - 7) / 12),
                                   rtol=1e-4)
    else:
        assert r is None
    assert a.sponge_enabled and a.sponge_coeff_per_day == 0.2 and a.sponge_sigma_top == 0.0471
    assert not a.dycore.column_lane   # the column-lane validator refuses the sponge
    a.validate_strict()      # the run validates the resolved config; so must the deck


def test_atmosphere_owned_land_keeps_its_rows_and_mesh_alias_is_eligible(tmp_path):
    from legoesm.driver.config import land_stress_eligibility, ocean_flux_surface_eligibility
    geo = str(tmp_path / "ridge.nc")
    mg.idealized("ridge", barrier_lon=0.0).to_netcdf(geo)
    d = rc.main(["--config", str(REPO / "config/esoteric/em2009_ridge.yaml"),
                 "--geography", geo, "--output", str(tmp_path / "run"), "--days", "1"],
                build_only=True)
    a = d._atm.config
    assert a.snow_albedo_feedback          # production row survives atm_owns_surface
    v = a._replace(grid=a.grid._replace(grid_type="voronoi"))
    assert ocean_flux_surface_eligibility(v)[0] and land_stress_eligibility(v)[0]


def test_ocean_vertical_mixing_flag_defaults_unset_and_refuses_other_lanes(tmp_path):
    assert rc.build_parser().parse_args([]).ocean_vertical_mixing is None
    with pytest.raises(SystemExit, match="MPAS dynamic ocean only"):
        rc.main(["--ocean-vertical-mixing", "tke", "--ocean", "slab",
                 "--output", str(tmp_path / "run"), "--days", "1"], build_only=True)


def test_tracer_dt_ratio_flag_defaults_unset_and_refuses_other_lanes(tmp_path):
    p = rc.build_parser()
    assert p.parse_args([]).ocean_tracer_dt_level_ratio is None
    assert p.parse_args(["--ocean-tracer-dt-level-ratio", "1", "2.5"]
                        ).ocean_tracer_dt_level_ratio == [1.0, 2.5]
    with pytest.raises(SystemExit, match="MPAS dynamic ocean only"):
        rc.main(["--ocean-tracer-dt-level-ratio", "1", "2", "--ocean", "slab",
                 "--output", str(tmp_path / "run"), "--days", "1"], build_only=True)


# sha256 of the Ridge deck's atmosphere start (p_s, T, q_v) built by the code
# BEFORE ic='standard' learned MPAS terrain (5aa12a42a0): the flat-ground path
# must stay bitwise identical.  A regenerated mesh is not bitwise portable
# across machines, so the pin holds only on the mesh it was taken on.
_RIDGE_MESH_SHA = "675118e5bc1fa9a0787f6edb7f0ff1663cc453a820d95fa203329b6cd9263f25"
_RIDGE_START_SHA = {
    "p_s": "d873abffbd3e8986a6df5f22b3f5499628b8edd430d9dfdc90115c5a3a352094",
    "T": "36a7425e242c37ff43deff4b3ec23845c68f53cfe929f40423d1f97861e998e0",
    "q_v": "538763adb8c90c4765c321096b2868cc6f728117e0f1269c170e2d01c76a1c6c"}


def ridge_start_sha(tmp_path):
    import hashlib
    geo = str(tmp_path / "ridge.nc")
    mg.idealized("ridge", barrier_lon=0.0).to_netcdf(geo)
    d = rc.main(["--config", str(REPO / "config/esoteric/em2009_ridge.yaml"),
                 "--geography", geo, "--output", str(tmp_path / "run"), "--days", "1"],
                build_only=True)
    d._atm.setup()
    a = d._atm
    assert not np.any(np.asarray(a.state.phis.data))     # E&M ridge is flat
    return {k: hashlib.sha256(np.ascontiguousarray(np.asarray(v)).tobytes()).hexdigest()
            for k, v in (("p_s", a.state.p_s.data), ("T", a.state.T.data),
                         ("q_v", a.tracers["q_v"]),
                         ("mesh", np.stack([np.asarray(a.grid.latCell),
                                            np.asarray(a.grid.lonCell)])))}


@pytest.fixture
def _restore_precision():
    """setup() sets the global precision policy; restore it (as test_geography)."""
    import jax
    from legoesm.core import precision
    pol, ovr = precision.get_policy(), precision.get_module_overrides()
    x64 = jax.config.read("jax_enable_x64")
    yield
    precision.set_policy(pol)
    precision.clear_module_overrides()
    for mod, roles in ovr.items():
        precision.set_module_override(mod, **{r: d for r, d in roles.items() if d is not None})
    jax.config.update("jax_enable_x64", x64)    # last: the policy can set it


def test_flat_deck_start_is_bitwise_unchanged(tmp_path, _restore_precision):
    import os
    if (os.environ.get("JAX_PLATFORMS"), os.environ.get("JAX_ENABLE_X64")) != ("cpu", "1"):
        pytest.skip("pinned with JAX_PLATFORMS=cpu JAX_ENABLE_X64=1")
    got = ridge_start_sha(tmp_path)
    if got.pop("mesh") != _RIDGE_MESH_SHA:
        pytest.skip("regenerated MPAS mesh differs from the pinned one on this machine")
    assert got == _RIDGE_START_SHA


@pytest.mark.parametrize("co2", [1400.0, 280.0])
def test_deepmip_eocene_decks_build(co2, tmp_path):
    deck = REPO / "config" / "esoteric" / f"deepmip_eocene_{int(co2 // 280)}x.yaml"
    geo = str(tmp_path / "box.nc")
    mg.idealized("box", box=(-30.0, 30.0, 60.0, 150.0)).to_netcdf(geo)
    d = rc.main(["--config", str(deck), "--geography", geo, "--output",
                 str(tmp_path / "run"), "--days", "1"], build_only=True)
    a, c = d._atm.config, d.coupled_cfg
    f = a
    assert (f.co2_ppmv, f.ch4_ppbv, f.n2o_ppbv) == (co2, 800.0, 273.02105713)
    assert f.ozone_file.endswith("_clim1850-1850.nc") and f.aerosol_file.endswith("_clim1850-1850.nc")
    assert f.aerosol_ccn_file == f.aerosol_file
    assert (f.hcfc22_pptv, f.ccl4_pptv, f.cf4_pptv) == (0.0, 0.02500043, 34.04999924)
    assert (f.cfc11_pptv, f.cfc12_pptv) == (0.0, 0.0)
    assert c.ocean_ic == "deepmip_eocene"
    assert c.mpas_normalize_freshwater is False    # from em2009_base (#3438)
    assert (a.geography_regrid, a.topo_smoothing) == ("binned_max", 0)
    assert a.gravity_wave_drag == "mcfarlane" and a.mcfarlane_effgw_oro == 0.125
    assert a.subgrid_orography_path.endswith("deepmip_eocene_sso_2deg.nc")
    assert c.ocean_H_max_m == 6100.0 and c.ocean_nlev == 20 and c.ocean_tracer_dt_level_ratio is None
    # the production deck's balanced p_s del4 reaches the Eocene runs, on the shared core
    assert (a.dycore.mpas_ps_del4_t_ref_K, a.dycore.vertical_form) == (300.0, "as83")
    a.validate_strict()


def test_deepmip_eocene_ocean_start_survives_the_geography_rebuild(tmp_path, _restore_precision):
    """The Lunt 2026 Sect. 2.4 start (T at the reference level centres, S 34.7)
    is what the ocean holds after the geography's partial-cell rebuild."""
    from legoesm.ocean.init_mpas import deepmip_eocene_temperature_C
    from legoesm.ocean.vertical import create_ocean_z_star
    geo = str(tmp_path / "box.nc")
    mg.idealized("box", box=(-30.0, 30.0, 60.0, 150.0)).to_netcdf(geo)
    d = rc.main(["--config", str(REPO / "config/esoteric/deepmip_eocene_5x.yaml"),
                 "--geography", geo, "--output", str(tmp_path / "run"), "--days", "1"],
                build_only=True)
    f = d._atm.config
    site = (f.subgrid_orography_path, f.ozone_file, f.aerosol_file)
    if not all(Path(p).exists() for p in site):
        pytest.skip("the Eocene deck's site forcing files are not on this machine")
    d._atm.setup()
    d._init_ocean()
    c, st = d.coupled_cfg, d._ocean_state
    wet = np.asarray(st.land_mask.data) > 0.5
    assert wet.any() and not wet.all()
    depth = -np.asarray(create_ocean_z_star(c.ocean_nlev, H_max=c.ocean_H_max_m).z_full_ref)
    T, S = np.asarray(st.T.data), np.asarray(st.S.data)
    want = deepmip_eocene_temperature_C(np.asarray(d._ocean_grid.latCell), depth)
    np.testing.assert_array_equal(T[wet], want.astype(T.dtype)[wet])
    assert np.all(S[wet] == np.asarray(34.7, dtype=S.dtype))
