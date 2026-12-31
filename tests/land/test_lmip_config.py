"""Unit tests for the LMIP experiment config schema + override system."""

import pytest
import yaml

from legoesm.land.lmip_config import apply_overrides, validate_config


def _minimal():
    """Smallest legal config — every required field present."""
    return {
        "grid": {"type": "latlon", "resolution": 4},
        "physics": {"land_mode": "multilayer",
                    "surface_scheme": "simple_seb",
                    "bulk_scheme": "constant"},
        "forcing": {"source": "synthetic", "year_start": 2000, "year_end": 2000},
        "surfdata": {"path": "/tmp/sd.nc"},
        "time": {"dt": 3600.0, "n_steps": 4, "start_doy": 0.0},
        "output": {"tapes": [{"name": "step", "freq": "step",
                              "average": "inst", "vars": ["T_sfc"]}]},
    }


def test_minimal_config_validates():
    cfg = validate_config(_minimal())
    assert cfg.grid["type"] == "latlon"
    assert cfg.forcing["k_neighbors"] == 4                # default applied
    assert cfg.restart["from"] == ""                       # default applied
    assert cfg.land_frac_min == 0.0                        # default: any surfdata land (no arbitrary cutoff)


def test_the_first_longitude_lies_in_the_first_cell_of_a_latlon_grid():
    assert validate_config(_minimal()).grid["lon_start"] == 0.0                    # default applied
    size = _minimal()["grid"]
    half = {**size, "resolution": 360, "lon_start": 0.25}
    assert validate_config({**_minimal(), "grid": half}).grid["lon_start"] == 0.25
    for bad in ({**half, "lon_start": 0.5}, {**half, "lon_start": -0.25}, {**half, "lon_start": float("nan")}, {**half, "type": "gaussian"}):
        with pytest.raises(ValueError, match="lon_start"):
            validate_config({**_minimal(), "grid": bad})


def test_land_south_of_a_latitude_can_be_left_out():
    assert validate_config(_minimal()).land_lat_min == -90.0                       # default applied: no land is left out
    assert validate_config({**_minimal(), "land_lat_min": -60}).land_lat_min == -60.0
    for bad in (-90.5, 90.0, float("nan")):
        with pytest.raises(ValueError, match="land_lat_min must be a latitude"):
            validate_config({**_minimal(), "land_lat_min": bad})


def test_snow_layers_are_chosen_by_name_and_need_the_multilayer_land():
    assert validate_config(_minimal()).physics["snow_scheme"] == "single"          # default applied
    layered = _minimal()
    layered["physics"]["snow_scheme"] = "layered"
    assert validate_config(layered).physics["snow_scheme"] == "layered"
    for wrong in ({"snow_scheme": "five"}, {"snow_scheme": "layered", "land_mode": "slab"}):
        bad = _minimal()
        bad["physics"].update(wrong)
        with pytest.raises(ValueError, match="snow_scheme"):
            validate_config(bad)


@pytest.mark.parametrize("name, off, on, typo", [
    ("interception", False, True, "yes"), ("ground_exchange", "sellers", "clm5", "clm4")])
def test_rain_on_leaves_and_dry_ground_are_off_unless_chosen_and_need_the_two_leaf_canopy(name, off, on, typo):
    assert validate_config(_minimal()).physics[name] == off
    canopy = {"land_mode": "multilayer", "surface_scheme": "two_leaf_canopy", "bulk_scheme": "most", name: on}
    chosen = _minimal()
    chosen["physics"].update(canopy)
    assert validate_config(chosen).physics[name] == on
    for wrong in ({name: typo}, {"surface_scheme": "simple_seb"}, {"land_mode": "slab", "surface_scheme": "simple_seb"}):
        bad = _minimal()
        bad["physics"].update(canopy | wrong)
        with pytest.raises(ValueError, match=f"physics.{name}"):
            validate_config(bad)


def test_share_of_the_leaves_is_fixed_unless_chosen_and_needs_prognostic_carbon():
    assert validate_config(_minimal()).physics["leaf_allocation"] == "fixed"
    carbon = {"land_mode": "multilayer", "surface_scheme": "two_leaf_canopy", "bulk_scheme": "most",
              "stomata_enabled": True, "carbon_prognostic": True, "leaf_allocation": "by_leaf_area"}
    chosen = _minimal()
    chosen["physics"].update(carbon)
    assert validate_config(chosen).physics["leaf_allocation"] == "by_leaf_area"
    for wrong in ({"leaf_allocation": "by_leaves"}, {"carbon_prognostic": False}):
        bad = _minimal()
        bad["physics"].update(carbon | wrong)
        with pytest.raises(ValueError, match="physics.leaf_allocation"):
            validate_config(bad)


def test_missing_required_field_raises():
    bad = _minimal()
    del bad["grid"]["resolution"]
    with pytest.raises(ValueError, match="grid.resolution"):
        validate_config(bad)


def test_bad_grid_type_raises():
    bad = _minimal()
    bad["grid"]["type"] = "octahedral_reduced_gaussian"
    with pytest.raises(ValueError, match="grid.type"):
        validate_config(bad)


@pytest.mark.parametrize(
    "alias", ["voronoi", "icosahedral", "ico", "mpas", "mpas_voronoi"])
def test_voronoi_aliases_accepted(alias):
    """The SCVT mesh is a legal spin-up target, under every alias it goes by.

    A coupled run on that mesh needs its land state spun up on the SAME mesh:
    the restart loader compares column counts and refuses a mismatch rather
    than interpolating, so a spin-up on any other grid produces a state that
    run cannot load.  The driver has always been able to BUILD the mesh; this
    schema was the only thing refusing to ask for it.
    """
    cfg = _minimal()
    cfg["grid"]["type"] = alias
    assert validate_config(cfg).grid["type"] == alias


def test_simple_seb_plus_most_now_accepted():
    # land/stable fixed SimpleSEB cold-start stability (amip_sota runs this
    # pairing), so the prior blanket rejection is gone.  (main re-adds a
    # rejection each sync; this branch keeps the pairing accepted — see the
    # merge note.  LMIP production uses two_leaf_canopy+most, unaffected either way.)
    cfg_in = _minimal()
    cfg_in["physics"]["bulk_scheme"] = "most"        # simple_seb + most
    cfg = validate_config(cfg_in)
    assert cfg.physics["bulk_scheme"] == "most"


def test_physics_knob_defaults():
    cfg = validate_config(_minimal())
    p = cfg.physics
    assert p["stomatal_model"] == "ball_berry"       # canopy leaf conductance model
    assert p["stomata_enabled"] is False             # SimpleSEB Jarvis off (amip_sota)
    assert p["snow_albedo_feedback"] is True
    assert p.get("vc_max25") is None                 # None -> per-PFT / land default


def test_freeze_thaw_defaults_off():
    # Off by default = bit-identical sensible-only soil heat (no behaviour change
    # for existing configs that don't mention it).
    cfg = validate_config(_minimal())
    assert cfg.physics["enable_freeze_thaw"] is False


def test_freeze_thaw_override_on():
    ok = _minimal()
    ok["physics"]["enable_freeze_thaw"] = True
    cfg = validate_config(ok)
    assert cfg.physics["enable_freeze_thaw"] is True


def test_soil_ice_impedance_exponent_range():
    ok = _minimal()
    ok["physics"]["soil_ice_impedance_exponent"] = 6.0
    assert validate_config(ok).physics["soil_ice_impedance_exponent"] == 6.0
    for bad_v in (-1.0, 11.0, "6", True):
        bad = _minimal()
        bad["physics"]["soil_ice_impedance_exponent"] = bad_v
        with pytest.raises(ValueError, match="soil_ice_impedance_exponent"):
            validate_config(bad)


def test_freeze_thaw_decks_state_the_ice_impedance_exponent():
    """User 2026-09-28: every LMIP deck running freeze/thaw states e explicitly."""
    import pathlib
    import yaml
    root = pathlib.Path(__file__).resolve().parents[2] / "config" / "lmip"
    n = 0
    for p in sorted(root.glob("*.yaml")):
        phys = (yaml.safe_load(p.read_text()) or {}).get("physics") or {}
        if phys.get("enable_freeze_thaw") is True:
            n += 1
            assert phys.get("soil_ice_impedance_exponent") == 6.0, p.name
    assert n >= 3


def test_land_cover_dataset_defaults_to_clm5():
    cfg = validate_config(_minimal())
    assert cfg.surfdata["land_cover_dataset"] == "clm5"     # default applied


def test_bad_land_cover_dataset_raises():
    bad = _minimal()
    bad["surfdata"]["land_cover_dataset"] = "not_a_dataset"
    with pytest.raises(ValueError, match="land_cover_dataset"):
        validate_config(bad)


def test_land_use_change_bookkeeping_accepted():
    ok = _minimal()
    ok["land_use_change"] = {"scheme": "bookkeeping"}
    validate_config(ok)                                    # no raise


def test_bad_land_use_change_scheme_raises():
    bad = _minimal()
    bad["land_use_change"] = {"scheme": "bogus"}
    with pytest.raises(ValueError, match="land_use_change.scheme"):
        validate_config(bad)


def test_land_use_change_unknown_key_raises():
    # A typo'd knob must be a hard error (else it is silently dropped -> defaults).
    bad = _minimal()
    bad["land_use_change"] = {"scheme": "bookkeeping", "clear_brun_frac": 0.9}
    with pytest.raises(ValueError, match="unknown key"):
        validate_config(bad)


def test_freeze_thaw_non_bool_raises():
    bad = _minimal()
    bad["physics"]["enable_freeze_thaw"] = "yes"     # must be a real bool
    with pytest.raises(ValueError, match="enable_freeze_thaw"):
        validate_config(bad)


def test_bad_stomatal_model_raises():
    bad = _minimal()
    bad["physics"]["stomatal_model"] = "jarvis"      # not a canopy leaf model
    with pytest.raises(ValueError, match="stomatal_model"):
        validate_config(bad)


@pytest.mark.parametrize("key, value", [("photoperiod_capacity", True), ("stems_in_canopy", True),
                                        ("plant_mixture", True), ("growth_temperature", True),
                                        ("stomatal_model", "ball_berry_clm"),
                                        ("vcmax25_scale_per_pft", [1.0] * 16 + [0.7])])
def test_canopy_options_need_the_two_leaf_canopy(key, value):
    cfg = _minimal()                                 # simple_seb: the option would do nothing there
    cfg["physics"][key] = value
    with pytest.raises(ValueError, match=key):
        validate_config(cfg)
    cfg["physics"]["surface_scheme"] = "two_leaf_canopy"
    assert validate_config(cfg).physics[key] == value
    if value is True:
        cfg["physics"][key] = "yes"                  # must be a real bool
        with pytest.raises(ValueError, match=key):
            validate_config(cfg)
        assert validate_config(_minimal()).physics[key] is False


@pytest.mark.parametrize("key", ["photoperiod_capacity", "growth_temperature"])
def test_options_the_slab_step_cannot_pass_on_are_refused(key):
    cfg = _minimal()
    cfg["physics"].update(surface_scheme="two_leaf_canopy", land_mode="slab", **{key: True})
    with pytest.raises(ValueError, match=key):
        validate_config(cfg)


def test_capacity_factors_default_to_the_table_and_are_checked():
    assert validate_config(_minimal()).physics["vcmax25_scale_per_pft"] is None
    cfg = _minimal()
    cfg["physics"].update(surface_scheme="two_leaf_canopy", vcmax25_scale_per_pft=[1.0] * 16)
    with pytest.raises(ValueError, match="vcmax25_scale_per_pft"):
        validate_config(cfg)


def test_stomatal_calibration_bounds():
    bad = _minimal()
    bad["physics"]["vc_max25"] = 1000.0              # absurd
    with pytest.raises(ValueError, match="vc_max25"):
        validate_config(bad)
    ok = _minimal()
    ok["physics"].update(vc_max25=60.0, g1=9.0, gs_max=0.3)
    cfg = validate_config(ok)
    assert cfg.physics["vc_max25"] == 60.0


def test_source_cru_jra_requires_data_dir():
    # source and data_dir must agree — the driver picks real-vs-synthetic from
    # data_dir, so source='cru_jra' with an empty data_dir would silently run
    # synthetic forcing instead of the reanalysis the user asked for.
    bad = _minimal()
    bad["forcing"]["source"] = "cru_jra"          # but no data_dir
    with pytest.raises(ValueError, match="data_dir"):
        validate_config(bad)


def test_source_synthetic_rejects_data_dir():
    bad = _minimal()
    bad["forcing"]["data_dir"] = "/glade/forcing"  # contradicts source='synthetic'
    with pytest.raises(ValueError, match="synthetic"):
        validate_config(bad)


def test_source_cru_jra_with_data_dir_ok():
    good = _minimal()
    good["forcing"]["source"] = "cru_jra"
    good["forcing"]["data_dir"] = "/glade/forcing"
    cfg = validate_config(good)
    assert cfg.forcing["source"] == "cru_jra"


def test_year_end_before_year_start_rejected():
    bad = _minimal()
    bad["forcing"]["year_start"] = 2005
    bad["forcing"]["year_end"] = 2000
    with pytest.raises(ValueError, match="year_end"):
        validate_config(bad)


def test_missing_output_tapes_rejected():
    bad = _minimal()
    bad["output"] = {"tapes": []}
    with pytest.raises(ValueError, match="output.tapes"):
        validate_config(bad)


def test_apply_overrides_creates_nested_paths():
    base = _minimal()
    merged = apply_overrides(base, [
        "forcing.year_start=1980",
        "forcing.year_end=1984",
        "physics.bulk_scheme=constant",
        "time.n_steps=8760",
    ])
    assert merged["forcing"]["year_start"] == 1980
    assert merged["forcing"]["year_end"] == 1984
    assert merged["time"]["n_steps"] == 8760
    validate_config(merged)                                # still legal


def test_apply_overrides_yaml_parses_bools_and_lists():
    base = _minimal()
    merged = apply_overrides(base, [
        "output.tapes=[{name: monthly, freq: monthly, average: mean, vars: [T_sfc]}]",
    ])
    assert merged["output"]["tapes"][0]["freq"] == "monthly"


def test_apply_overrides_rejects_malformed_spec():
    with pytest.raises(ValueError, match="expected"):
        apply_overrides(_minimal(), ["forcing.year_start-1980"])   # missing '='


def test_apply_overrides_creates_new_key():
    base = _minimal()
    merged = apply_overrides(base, ["restart.from=/tmp/prev.npz"])
    assert merged["restart"]["from"] == "/tmp/prev.npz"


# --------------------------------------------------------------------------
# Surface albedo values (generic names, config-supplied)
# --------------------------------------------------------------------------
def test_albedo_defaults_to_an_empty_block():
    """No albedo block = the uncalibrated LandAlbedoConfig defaults, so an
    EXISTING config reproduces its baseline byte-for-byte."""
    p = validate_config(_minimal()).physics
    assert p["albedo"] == {}
    assert p["glacier_albedo_vis"] is None and p["glacier_albedo_nir"] is None


def test_albedo_accepts_landalbedoconfig_field_values():
    cfg_in = _minimal()
    cfg_in["physics"]["albedo"] = {"alpha_snow_max": 0.8077,
                                   "snow_depth_crit": 15.4229}
    p = validate_config(cfg_in).physics
    assert p["albedo"]["alpha_snow_max"] == 0.8077


def test_albedo_rejects_unknown_field():
    """Dispatch hardening: a typo'd field name must raise, never be silently
    dropped — the run would carry DIFFERENT physics than the config declares."""
    bad = _minimal()
    bad["physics"]["albedo"] = {"alpha_snow_mx": 0.8}      # plausible typo
    with pytest.raises(ValueError, match="unknown field"):
        validate_config(bad)


def test_albedo_rejects_nonfinite_value():
    bad = _minimal()
    bad["physics"]["albedo"] = {"alpha_snow_max": float("nan")}
    with pytest.raises(ValueError, match="finite"):
        validate_config(bad)


def test_glacier_pair_must_come_together_and_be_a_fraction():
    half = _minimal()
    half["physics"]["glacier_albedo_vis"] = 0.8
    with pytest.raises(ValueError, match="together"):
        validate_config(half)
    bad = _minimal()
    bad["physics"].update(glacier_albedo_vis=1.5, glacier_albedo_nir=0.6)
    with pytest.raises(ValueError, match="glacier_albedo_vis"):
        validate_config(bad)
    ok = _minimal()
    ok["physics"].update(glacier_albedo_vis=0.8178, glacier_albedo_nir=0.6178)
    p = validate_config(ok).physics
    assert (p["glacier_albedo_vis"], p["glacier_albedo_nir"]) == (0.8178, 0.6178)


def test_retired_selector_keys_fail_loudly():
    """An old config carrying the retired 2026-08 selector keys must raise —
    silently ignoring them would run it uncalibrated."""
    for key in ("albedo_calibration", "root_calibration"):
        bad = _minimal()
        bad["physics"][key] = "amip_multilayer"
        with pytest.raises(ValueError, match="retired"):
            validate_config(bad)


# --------------------------------------------------------------------------
# Vertical soil grid
# --------------------------------------------------------------------------
def test_soil_grid_defaults_match_soilgridconfig():
    """Schema defaults must track SoilGridConfig() so a config with no soil keys
    reproduces the 8-layer / 6.375 m baseline exactly."""
    from legoesm.land.soil_grid import SoilGridConfig
    p = validate_config(_minimal()).physics
    assert p["soil_n_layers"] == SoilGridConfig().n_layers
    assert p["soil_depth_m"] == SoilGridConfig().total_depth
    assert p["soil_growth_factor"] == SoilGridConfig().growth_factor


def test_soil_grid_amip_parity_accepted():
    cfg_in = _minimal()
    cfg_in["physics"].update(soil_n_layers=10, soil_depth_m=3.0)
    p = validate_config(cfg_in).physics
    assert (p["soil_n_layers"], p["soil_depth_m"]) == (10, 3.0)


@pytest.mark.parametrize("key,bad", [
    ("soil_n_layers", 0),          # a zero-layer column is not a column
    ("soil_n_layers", 500),        # absurd
    ("soil_n_layers", True),       # bool is not an int layer count
    ("soil_n_layers", 8.5),        # non-integer
    ("soil_depth_m", -1.0),        # negative depth
    ("soil_depth_m", 0.05),        # implausibly shallow (0 means "default")
    ("soil_growth_factor", 0.5),   # shrinking layers with depth
    ("soil_growth_factor", 9.0),   # out of range
])
def test_soil_grid_rejects_nonsense(key, bad):
    cfg_in = _minimal()
    cfg_in["physics"][key] = bad
    with pytest.raises(ValueError, match=key):
        validate_config(cfg_in)


def test_pft_root_lists_default_to_absent():
    """No lists = the scalar MultiLayerLandConfig values, bit-identical to the
    pre-existing behaviour."""
    p = validate_config(_minimal()).physics
    assert all(p[k] is None for k in
               ("root_depth_per_pft", "theta_wp_per_pft", "theta_fc_per_pft"))


def _root_lists():
    n = 17
    return {"root_depth_per_pft": [0.1 + 0.1 * i for i in range(n)],
            "theta_wp_per_pft": [0.05 + 0.003 * i for i in range(n)],
            "theta_fc_per_pft": [0.17 + 0.006 * i for i in range(n)]}


def test_pft_root_lists_accepted_together():
    cfg_in = _minimal()
    cfg_in["physics"].update(_root_lists())
    p = validate_config(cfg_in).physics
    assert len(p["root_depth_per_pft"]) == 17


def test_pft_root_lists_rejected_when_partial():
    """The builders gather all three tables at the dominant PFT — a partial
    specification silently mixing per-PFT and scalar values must raise."""
    bad = _minimal()
    bad["physics"]["root_depth_per_pft"] = _root_lists()["root_depth_per_pft"]
    with pytest.raises(ValueError, match="together"):
        validate_config(bad)


@pytest.mark.parametrize("mutate,match", [
    (lambda r: r["root_depth_per_pft"].pop(), "17"),            # wrong length
    (lambda r: r["root_depth_per_pft"].__setitem__(0, 50.0), "root_depth"),
    (lambda r: r["theta_wp_per_pft"].__setitem__(0, 0.5), "wp"),  # wp >= fc
])
def test_pft_root_lists_reject_nonsense(mutate, match):
    bad = _minimal()
    r = _root_lists()
    mutate(r)
    bad["physics"].update(r)
    with pytest.raises(ValueError, match=match):
        validate_config(bad)


# --- prognostic carbon (opt-in) --------------------------------------------
def _carbon_cfg(**physics):
    """Minimal valid config with a physics-block override."""
    d = _minimal()
    d.setdefault("physics", {}).update(physics)
    return d


def test_carbon_prognostic_defaults_false_and_is_a_bool():
    from legoesm.land.lmip_config import validate_config
    cfg = validate_config(_carbon_cfg())
    assert cfg.physics["carbon_prognostic"] is False
    with pytest.raises(ValueError, match="carbon_prognostic must be a bool"):
        validate_config(_carbon_cfg(carbon_prognostic="yes"))


def test_carbon_ic_requires_prognostic_pools():
    """A seed with prescribed pools would be overwritten every step -> reject."""
    from legoesm.land.lmip_config import validate_config
    d = _carbon_cfg(stomata_enabled=True)
    d["restart"] = {"from": "", "carbon_ic": "/tmp/global_carbon_ic.npz"}
    with pytest.raises(ValueError, match="carbon_prognostic is false"):
        validate_config(d)
    d["physics"]["carbon_prognostic"] = True
    cfg = validate_config(d)
    assert cfg.restart["carbon_ic"].endswith("global_carbon_ic.npz")


def test_carbon_ic_defaults_empty():
    from legoesm.land.lmip_config import validate_config
    assert validate_config(_carbon_cfg()).restart["carbon_ic"] == ""


def test_carbon_prognostic_requires_stomata_enabled():
    """The pools only step on the interactive-stomata path — caught at LOAD,
    not after the driver has staged a year of forcing (codex P2)."""
    from legoesm.land.lmip_config import validate_config
    with pytest.raises(ValueError, match="requires stomata_enabled"):
        validate_config(_carbon_cfg(carbon_prognostic=True))
    cfg = validate_config(_carbon_cfg(carbon_prognostic=True, stomata_enabled=True))
    assert cfg.physics["carbon_prognostic"] is True


def test_carbon_prognostic_rejects_slab():
    from legoesm.land.lmip_config import validate_config
    with pytest.raises(ValueError, match="requires land_mode 'multilayer'"):
        validate_config(_carbon_cfg(carbon_prognostic=True, stomata_enabled=True,
                                    land_mode="slab"))


def _v4(**forcing):
    cfg = _minimal()
    cfg["forcing"] = {"source": "crujra_v4_trendy", "year_start": 1901, "year_end": 1905,
                      "data_dir": "/gcb/forcing", "cache_dir": "/scratch/cache", **forcing}
    return cfg


def test_crujra_v4_trendy_source_accepted():
    cfg = validate_config(_v4(co2_fixed_ppm=277.58))
    assert cfg.forcing["cache_dir"] == "/scratch/cache"
    assert cfg.forcing["co2_fixed_ppm"] == 277.58


def test_co2_fixed_ppm_and_co2_file_are_exclusive():
    with pytest.raises(ValueError, match="exclusive"):
        validate_config(_v4(co2_fixed_ppm=277.58, co2_file="/x/co2.txt"))


def test_co2_fixed_ppm_must_be_positive():
    with pytest.raises(ValueError, match="> 0"):
        validate_config(_v4(co2_fixed_ppm=0.0))


def test_recycled_weather_is_a_pair_of_years():
    forcing = validate_config(_v4(recycled_weather=[1901, 1920], recycled_until=1900)).forcing
    assert (forcing["recycled_weather"], forcing["recycled_until"]) == ([1901, 1920], 1900)
    assert validate_config(_v4()).forcing["recycled_weather"] is None
    for bad in ([1920, 1901], [1901], 1901, [1901.0, 1920], [True, 1920]):
        with pytest.raises(ValueError, match="recycled_weather"):
            validate_config(_v4(recycled_weather=bad))
    with pytest.raises(ValueError, match="recycled_until needs"):
        validate_config(_v4(recycled_until=1900))


def test_cache_dir_only_for_crujra_v4():
    bad = _v4()
    del bad["forcing"]["cache_dir"]
    with pytest.raises(ValueError, match="cache_dir"):
        validate_config(bad)
    bad = _minimal()
    bad["forcing"]["cache_dir"] = "/scratch/cache"
    with pytest.raises(ValueError, match="cache_dir"):
        validate_config(bad)


def test_prepared_columns_need_their_folder_and_no_cache():
    forcing = {"source": "prepared_columns", "data_dir": "/ready", "year_start": 2026, "year_end": 2027}
    assert validate_config({**_minimal(), "forcing": dict(forcing)}).forcing["source"] == "prepared_columns"
    with pytest.raises(ValueError, match="data_dir"):
        validate_config({**_minimal(), "forcing": {**forcing, "data_dir": ""}})
    with pytest.raises(ValueError, match="cache_dir"):
        validate_config({**_minimal(), "forcing": {**forcing, "cache_dir": "/scratch/cache"}})


def test_committed_trendy_spinup_config_validates():
    from pathlib import Path
    path = Path(__file__).resolve().parents[2] / "config/lmip/gcb2026_trendy_spinup.yaml"
    cfg = validate_config(yaml.safe_load(path.read_text()))
    assert cfg.forcing["source"] == "crujra_v4_trendy"
    assert cfg.forcing["co2_fixed_ppm"] == 277.58 and cfg.forcing["co2_file"] == ""
    assert (cfg.forcing["year_start"], cfg.forcing["year_end"]) == (1901, 1905)
    assert cfg.time["n_steps"] * cfg.time["dt"] == 5 * 365 * 86400
    assert (cfg.physics["compact_batch_size"], cfg.physics["compact_initial_passes"]) == (1024, 3)


def test_gcb2026_spinup_and_start_states_share_one_physics():
    from pathlib import Path
    folder = Path(__file__).resolve().parents[2] / "config/lmip"
    spinup, starts = (dict(validate_config(yaml.safe_load((folder / f"gcb2026_{n}.yaml").read_text())).physics)
                      for n in ("trendy_spinup", "lai_restart_library"))
    assert spinup == starts and spinup["use_prognostic_lai"] is True
    assert spinup["plant_mixture"] is spinup["growth_temperature"] is True
    assert spinup["snow_scheme"] == "layered" and spinup["leaf_allocation"] == "by_leaf_area"
    assert spinup["interception"] is True and spinup["ground_exchange"] == "clm5"
    assert len(spinup["vcmax25_scale_per_pft"]) == 17
    # Boreal conifer, larch, boreal deciduous, boreal shrub, arctic grass: roots above the frozen soil.
    assert max(spinup["root_depth_per_pft"][k] for k in (2, 3, 8, 11, 12)) < 0.45


def test_the_forecast_spinup_has_the_physics_of_the_budget_runs():
    from pathlib import Path
    folder = Path(__file__).resolve().parents[2] / "config/lmip"
    budget, forecast = (validate_config(yaml.safe_load((folder / f"{n}.yaml").read_text())) for n in ("gcb2026_trendy_spinup", "elnino_forecast_spinup"))
    assert dict(forecast.physics) == {**budget.physics, "carbon_parameters": forecast.physics["carbon_parameters"]}
    assert forecast.time["dt"] == budget.time["dt"] and forecast.raw["land_use_change"]["scheme"] == budget.raw["land_use_change"]["scheme"] == "clearing"
    assert forecast.physics["carbon_parameters"] and forecast.raw["land_use_change"]["harvest_file"]
    assert (forecast.land_frac_min, forecast.land_lat_min) == (budget.land_frac_min, budget.land_lat_min) == (0.0, -60.0)
    f = forecast.forcing
    assert (f["source"], f["recycled_weather"], f["co2_fixed_ppm"], f["co2_file"]) == ("prepared_columns", [1960, 1969], 316.67, "")
    assert (f["year_start"], f["year_end"], forecast.time["n_steps"], forecast.surfdata["cover_year"]) == (1940, 1959, 20 * 8760, 2010)


def _canopy(**physics):
    cfg = _minimal()
    cfg["physics"].update(surface_scheme="two_leaf_canopy", bulk_scheme="most", **physics)
    return cfg


@pytest.mark.parametrize("size,passes", [(1024, 3), (1024, 0), (0, 0)])
def test_canopy_compaction_accepted(size, passes):
    p = validate_config(_canopy(compact_batch_size=size, compact_initial_passes=passes)).physics
    assert (p["compact_batch_size"], p["compact_initial_passes"]) == (size, passes)


@pytest.mark.parametrize("physics", [
    dict(compact_batch_size=1024),
    dict(compact_initial_passes=3),
    dict(compact_batch_size=0, compact_initial_passes=3),
    dict(compact_batch_size=-1, compact_initial_passes=3),
    dict(compact_batch_size=True, compact_initial_passes=3),
    dict(compact_batch_size=1e3, compact_initial_passes=3),
    dict(compact_batch_size=1024, compact_initial_passes=3, surface_scheme="simple_seb"),
    dict(compact_batch_size=1024, compact_initial_passes=3, land_mode="slab"),
])
def test_canopy_compaction_rejects_bad_or_inert_settings(physics):
    cfg = _canopy()
    cfg["physics"].update(physics)
    with pytest.raises(ValueError, match="compact_"):
        validate_config(cfg)


def test_prognostic_lai_defaults_off_and_test_config():
    from pathlib import Path
    from legoesm.land.lmip_config import load_config
    assert validate_config(_minimal()).physics['use_prognostic_lai'] is False
    cfg = load_config(Path(__file__).resolve().parents[2] /
                      'config/lmip/test_prognostic_lai.yaml')
    assert cfg.physics['use_prognostic_lai'] is True


@pytest.mark.parametrize('value', [0, 1, 'true', None, [], {}])
def test_prognostic_lai_boolean_only(value):
    cfg = _canopy(use_prognostic_lai=value)
    with pytest.raises(ValueError, match='use_prognostic_lai must be a bool'):
        validate_config(cfg)


@pytest.mark.parametrize('change,missing', [
    ({'carbon_prognostic': False}, 'carbon_prognostic'),
    ({'stomata_enabled': False}, 'stomata_enabled'),
    ({'land_mode': 'slab'}, 'land_mode'),
    ({'surface_scheme': 'simple_seb'}, 'surface_scheme'),
])
def test_prognostic_lai_requires_real_driver_dependencies(change, missing):
    cfg = _canopy(use_prognostic_lai=True, carbon_prognostic=True, stomata_enabled=True)
    cfg['physics'].update(change)
    with pytest.raises(ValueError, match='needs physics.' + missing):
        validate_config(cfg)
