"""Multilayer (Richards) land state must survive a checkpoint round-trip (#730).

Chain-enable for the C48 SOTA-multilayer year: the prognostic soil/snow/carbon
columns ride ``carry_aux`` (namespaced ``land_ml_*``) exactly like the
double-moment tracers, so a ``--restart-from`` resumes the deep-soil spin-up
instead of cold-starting.  Guards both halves — the save-side pack in
``_checkpoint_carry_aux`` and the load-side rebuild in
``_restore_land_ml_from_carry_aux`` — across a real npz write.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from legoesm import constants
from legoesm.driver.model_driver import ModelDriver
from legoesm.land.state import MultiLayerLandState

DEEP_ICE = SimpleNamespace(land_ice_sheet_firn_density_kg_m3=None)


def _state(scale: float) -> MultiLayerLandState:
    # 9 distinct arrays so a dropped/swapped field is caught, not masked.
    return MultiLayerLandState(*[
        scale * (i + 1) * np.ones((4, 6) if i < 3 else (4,), dtype=np.float32)
        for i in range(9)
    ])


def test_land_ml_survives_carry_aux_npz_roundtrip(tmp_path):
    saved = _state(1.0)
    src = SimpleNamespace(
        state=SimpleNamespace(),   # _checkpoint_carry_aux probes the dycore state
        _carry_aux={}, _land_ml_state=saved,
        _double_moment_step_inputs=lambda: {},
        _land_soil_dz=lambda: np.zeros(6, dtype=np.float64),
        config=SimpleNamespace(convection="none"),
    )

    aux = ModelDriver._checkpoint_carry_aux(src)
    assert aux is not None and any(k.startswith("land_ml_") for k in aux)

    # Actually go through the disk the restart chain uses.
    np.savez(tmp_path / "c.npz", **aux)
    loaded = dict(np.load(tmp_path / "c.npz"))

    # Restart lands on the cold-start state; restore must overwrite it.
    dst = SimpleNamespace(config=DEEP_ICE, _check_land_soil_dz=lambda dz: None,
                          _carry_aux=loaded, _land_ml_state=_state(99.0))
    ModelDriver._restore_land_ml_from_carry_aux(dst)

    for f in MultiLayerLandState._fields:
        want = getattr(saved, f)
        if want is None:  # optional fields (TgC-style) unset here
            assert getattr(dst._land_ml_state, f) is None
            continue
        np.testing.assert_allclose(getattr(dst._land_ml_state, f), want)
    # land_ml_* popped, not left to re-save as junk.
    assert not any(k.startswith("land_ml_") for k in dst._carry_aux)


def test_none_optional_fields_survive_roundtrip(tmp_path):
    """The PRODUCTION shape: driver setup passes no TgC_init, so TgC is None
    (state.py Optional field). np.asarray(None) would pickle a 0-d object
    array into the npz and crash the load-side jnp.asarray — None fields must
    be skipped on save and left untouched on restore."""
    saved = _state(1.0)._replace(TgC=None)
    src = SimpleNamespace(
        state=SimpleNamespace(),   # _checkpoint_carry_aux probes the dycore state
        _carry_aux={}, _land_ml_state=saved,
        _double_moment_step_inputs=lambda: {},
        _land_soil_dz=lambda: np.zeros(6, dtype=np.float64),
        config=SimpleNamespace(convection="none"),
    )
    aux = ModelDriver._checkpoint_carry_aux(src)
    assert "land_ml_TgC" not in aux          # None never serialized
    np.savez(tmp_path / "c.npz", **aux)      # must not need allow_pickle
    loaded = dict(np.load(tmp_path / "c.npz"))

    dst = SimpleNamespace(config=DEEP_ICE, _check_land_soil_dz=lambda dz: None,
                          _carry_aux=loaded,
                          _land_ml_state=_state(99.0)._replace(TgC=None))
    ModelDriver._restore_land_ml_from_carry_aux(dst)
    assert dst._land_ml_state.TgC is None    # stays None, not resurrected
    np.testing.assert_allclose(dst._land_ml_state.T_soil, saved.T_soil)


def test_restore_is_noop_for_slab_land():
    # Slab run (_land_ml_state None) must ignore any stray land_ml_* keys AND
    # strip them, so they never leak forward into the next slab checkpoint.
    dst = SimpleNamespace(
        config=DEEP_ICE, _check_land_soil_dz=lambda dz: None,
        _carry_aux={"land_ml_T_soil": np.ones(3)}, _land_ml_state=None)
    ModelDriver._restore_land_ml_from_carry_aux(dst)
    assert dst._land_ml_state is None
    assert "land_ml_T_soil" not in dst._carry_aux   # popped, not left to re-save


def test_partial_checkpoint_raises(tmp_path):
    # A truncated / version-skewed checkpoint (a saved field missing) must fail
    # loud — restoring only the present fields would leave the rest silently at
    # cold-start values (a mixed restart), exactly what #730 exists to prevent.
    saved = _state(1.0)
    src = SimpleNamespace(
        state=SimpleNamespace(),   # _checkpoint_carry_aux probes the dycore state
        _carry_aux={}, _land_ml_state=saved,
        _double_moment_step_inputs=lambda: {},
        _land_soil_dz=lambda: np.zeros(6, dtype=np.float64),
        config=SimpleNamespace(convection="none"),
    )
    aux = ModelDriver._checkpoint_carry_aux(src)
    del aux["land_ml_snow_depth"]                    # simulate a dropped column
    dst = SimpleNamespace(config=DEEP_ICE, _check_land_soil_dz=lambda dz: None,
                          _carry_aux=dict(aux), _land_ml_state=_state(99.0))
    with pytest.raises(ValueError, match="does not match"):
        ModelDriver._restore_land_ml_from_carry_aux(dst)


def test_unknown_field_raises():
    dst = SimpleNamespace(
        config=DEEP_ICE, _check_land_soil_dz=lambda dz: None,
        _carry_aux={f"land_ml_{f}": np.ones((4, 6) if i < 3 else (4,),
                                            dtype=np.float32)
                    for i, f in enumerate(MultiLayerLandState._fields[:7])}
        | {"land_ml_bogus": np.ones(4, dtype=np.float32)},
        _land_ml_state=_state(99.0)._replace(TgC=None, surface_water=None))
    with pytest.raises(ValueError, match="unknown field"):
        ModelDriver._restore_land_ml_from_carry_aux(dst)


def test_shape_mismatch_raises():
    # A checkpoint at a different soil-layer count / resolution must be refused,
    # not broadcast into a wrong-shaped restart column.
    good = {f"land_ml_{f}": np.ones((4, 6) if i < 3 else (4,), dtype=np.float32)
            for i, f in enumerate(MultiLayerLandState._fields[:7])}
    good["land_ml_T_soil"] = np.ones((4, 8), dtype=np.float32)   # 8 != 6 layers
    dst = SimpleNamespace(
        config=DEEP_ICE, _check_land_soil_dz=lambda dz: None,
        _carry_aux=good,
        _land_ml_state=_state(99.0)._replace(TgC=None, surface_water=None))
    with pytest.raises(ValueError, match="shape"):
        ModelDriver._restore_land_ml_from_carry_aux(dst)


if __name__ == "__main__":
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        from pathlib import Path
        test_land_ml_survives_carry_aux_npz_roundtrip(Path(d))
    test_restore_is_noop_for_slab_land()
    print("ok")


def test_canopy_warm_start_cache_is_not_a_checkpoint_field(tmp_path):
    """``canopy_x`` is a numerical cache: never written, never required.

    A checkpoint written before the field existed must still restart a
    two-leaf run whose template allocates the cache (it simply cold-starts),
    and a checkpoint from this code must not carry a key an older reader would
    refuse as unknown."""
    cache = np.full((4, 6), np.nan, dtype=np.float32)
    saved = _state(1.0)._replace(canopy_x=cache)
    src = SimpleNamespace(
        state=SimpleNamespace(),   # _checkpoint_carry_aux probes the dycore state
        _carry_aux={}, _land_ml_state=saved,
        _double_moment_step_inputs=lambda: {},
        _land_soil_dz=lambda: np.zeros(6, dtype=np.float64),
        config=SimpleNamespace(convection="none"))
    aux = ModelDriver._checkpoint_carry_aux(src)
    assert "land_ml_canopy_x" not in aux

    np.savez(tmp_path / "c.npz", **aux)
    loaded = dict(np.load(tmp_path / "c.npz"))
    dst = SimpleNamespace(config=DEEP_ICE, _check_land_soil_dz=lambda dz: None,
                          _carry_aux=loaded,
                          _land_ml_state=_state(99.0)._replace(canopy_x=cache))
    ModelDriver._restore_land_ml_from_carry_aux(dst)   # must not raise
    for f in MultiLayerLandState._fields:
        if f == "canopy_x":
            assert np.isnan(dst._land_ml_state.canopy_x).all()  # template kept
            continue
        want = getattr(saved, f)
        if want is None:
            assert getattr(dst._land_ml_state, f) is None
            continue
        np.testing.assert_allclose(getattr(dst._land_ml_state, f), want)


def test_canopy_cache_of_another_number_of_plant_types_cold_starts():
    """An older checkpoint that carries the cache of one plant type restarts a run with
    five, or a run without a canopy cache; of the right shape it is taken."""
    old = {f"land_ml_{f}": np.asarray(v) for f, v in _state(1.0)._asdict().items() if v is not None}
    old["land_ml_canopy_x"] = np.full((4, 6), 7.0, np.float32)
    for template, want in ((np.full((4, 30), np.nan, np.float32), np.nan), (None, None),
                           (np.full((4, 6), np.nan, np.float32), 7.0)):
        dst = SimpleNamespace(config=DEEP_ICE, _check_land_soil_dz=lambda dz: None, _carry_aux=dict(old),
                              _land_ml_state=_state(99.0)._replace(canopy_x=template))
        ModelDriver._restore_land_ml_from_carry_aux(dst)
        got = dst._land_ml_state.canopy_x
        assert got is None if want is None else got.shape == template.shape
        if want is not None:
            np.testing.assert_array_equal(np.asarray(got), np.full(template.shape, want, np.float32))
        np.testing.assert_allclose(dst._land_ml_state.T_soil, _state(1.0).T_soil)


def test_snow_node_initialised_when_checkpoint_lacks_it(tmp_path):
    """A run with the snow thermal node restarting from a checkpoint written
    without it: the restore initialises T_snow (top soil, capped at freezing
    under snow) instead of refusing; any OTHER missing field still refuses."""
    saved = _state(1.0)          # T_snow None: an older / switch-off checkpoint
    saved = saved._replace(T_soil=np.full((4, 6), 280.0, np.float32),
                           snow_depth=np.array([0, 5, 0, 5], np.float32))
    src = SimpleNamespace(
        state=SimpleNamespace(),   # _checkpoint_carry_aux probes the dycore state
        _carry_aux={}, _land_ml_state=saved,
        _double_moment_step_inputs=lambda: {},
        _land_soil_dz=lambda: np.zeros(6, dtype=np.float64),
        config=SimpleNamespace(convection="none"),
    )
    aux = ModelDriver._checkpoint_carry_aux(src)
    assert "land_ml_T_snow" not in aux
    np.savez(tmp_path / "c.npz", **aux)
    loaded = dict(np.load(tmp_path / "c.npz"))
    tmpl = _state(99.0)._replace(T_snow=np.zeros(4, np.float32))
    dst = SimpleNamespace(config=DEEP_ICE, _check_land_soil_dz=lambda dz: None,
                          _carry_aux=dict(loaded), _land_ml_state=tmpl)
    ModelDriver._restore_land_ml_from_carry_aux(dst)
    tf = constants.T_freeze
    np.testing.assert_allclose(np.asarray(dst._land_ml_state.T_snow),
                               [280.0, tf, 280.0, tf], rtol=1e-6)
    # Other prognostic fields are still mandatory.
    short = {k: v for k, v in loaded.items() if k != "land_ml_snow_age"}
    dst2 = SimpleNamespace(config=DEEP_ICE, _check_land_soil_dz=lambda dz: None,
                           _carry_aux=short, _land_ml_state=tmpl)
    with pytest.raises(ValueError, match="snow_age"):
        ModelDriver._restore_land_ml_from_carry_aux(dst2)


def test_growth_temperature_starts_at_the_soils_when_checkpoint_lacks_it():
    """CLM5's plants restarting from a checkpoint without the growth temperature: it is that
    of the restored soil 0.3 m deep; with other plants the restore refuses as before."""
    from legoesm.land.config import MultiLayerLandConfig
    from legoesm.land.soil_grid import SoilGridConfig, make_soil_grid
    from legoesm.land.surface_scheme import TwoLeafCanopyConfig
    other = MultiLayerLandConfig(soil_grid=SoilGridConfig(n_layers=6))
    cfg = other._replace(surface_scheme=TwoLeafCanopyConfig(plant_constants="clm5"))
    saved = _state(1.0)._replace(T_soil=280.0 + np.arange(24, dtype=np.float32).reshape(4, 6), TgC=None)
    src = SimpleNamespace(state=SimpleNamespace(), _carry_aux={}, _land_ml_state=saved,
                          _double_moment_step_inputs=lambda: {},
                          _land_soil_dz=lambda: np.zeros(6, dtype=np.float64),
                          config=SimpleNamespace(convection="none"))
    aux = ModelDriver._checkpoint_carry_aux(src)
    assert "land_ml_TgC" not in aux
    new = lambda **k: SimpleNamespace(  # noqa: E731
        config=DEEP_ICE, _check_land_soil_dz=lambda dz: None, _carry_aux=dict(aux),
        _land_ml_state=_state(99.0)._replace(TgC=np.zeros(4, np.float32)), **k)
    dst = new(physics=SimpleNamespace(land_ml_cfg=cfg))
    ModelDriver._restore_land_ml_from_carry_aux(dst)
    layer = int(np.argmin(np.abs(np.asarray(make_soil_grid(cfg.soil_grid).z_node) - 0.3)))
    np.testing.assert_allclose(np.asarray(dst._land_ml_state.TgC),
                               saved.T_soil[:, layer] - constants.T_freeze, rtol=1e-5)
    for refused in (new(), new(physics=SimpleNamespace(land_ml_cfg=other))):
        with pytest.raises(ValueError, match="TgC"):
            ModelDriver._restore_land_ml_from_carry_aux(refused)


def test_canopy_snow_store_starts_empty_when_checkpoint_lacks_it(tmp_path):
    """Canopy snow on, restarting from a checkpoint written without the store:
    the restore keeps the template's empty store (no mass, vote 2026-11-22);
    a checkpoint CARRYING the store into a run without it still refuses."""
    saved = _state(1.0)
    src = SimpleNamespace(
        state=SimpleNamespace(), _carry_aux={}, _land_ml_state=saved,
        _double_moment_step_inputs=lambda: {},
        _land_soil_dz=lambda: np.zeros(6, dtype=np.float64),
        config=SimpleNamespace(convection="none"),
    )
    aux = ModelDriver._checkpoint_carry_aux(src)
    assert "land_ml_W_canopy_snow" not in aux
    np.savez(tmp_path / "c.npz", **aux)
    loaded = dict(np.load(tmp_path / "c.npz"))
    tmpl = _state(99.0)._replace(W_canopy_snow=np.zeros(4, np.float32))
    dst = SimpleNamespace(config=DEEP_ICE, _check_land_soil_dz=lambda dz: None,
                          _carry_aux=dict(loaded), _land_ml_state=tmpl)
    ModelDriver._restore_land_ml_from_carry_aux(dst)
    np.testing.assert_array_equal(np.asarray(dst._land_ml_state.W_canopy_snow), 0.0)
    np.testing.assert_allclose(dst._land_ml_state.snow_depth, saved.snow_depth)
    with_store = _state(1.0)._replace(W_canopy_snow=np.full(4, 2.0, np.float32))
    src.__dict__["_land_ml_state"] = with_store
    aux2 = ModelDriver._checkpoint_carry_aux(src)
    assert "land_ml_W_canopy_snow" in aux2
    dst2 = SimpleNamespace(config=DEEP_ICE, _check_land_soil_dz=lambda dz: None,
                           _carry_aux=dict(aux2), _land_ml_state=_state(99.0))
    with pytest.raises(ValueError, match="W_canopy_snow"):
        ModelDriver._restore_land_ml_from_carry_aux(dst2)


@pytest.mark.parametrize("wrote, runs, warns", [(None, None, False), (400.0, 400.0, False), (None, 400.0, True),
                                                (400.0, None, True), (350.0, 400.0, True),
                                                (np.float32(400.1), 400.1, False), (400.1, 400.2, True)])
def test_restart_with_other_ice_sheets_is_announced(wrote, runs, warns, caplog):
    """The state stores temperatures; other heat values of the ice sheets change the stored heat at the restart."""
    src = SimpleNamespace(
        state=SimpleNamespace(), _carry_aux={}, _land_ml_state=_state(1.0), _double_moment_step_inputs=lambda: {},
        _land_soil_dz=lambda: np.zeros(6), config=SimpleNamespace(
            convection="none", land_ice_sheet_firn_density_kg_m3=wrote))
    aux = ModelDriver._checkpoint_carry_aux(src)
    assert ("land_ice_sheet_firn" in aux) is (wrote is not None)      # other checkpoints keep their contents
    dst = SimpleNamespace(config=SimpleNamespace(land_ice_sheet_firn_density_kg_m3=runs),
                          _check_land_soil_dz=lambda dz: None, _carry_aux=dict(aux), _land_ml_state=_state(9.0))
    with caplog.at_level("WARNING"):
        ModelDriver._restore_land_ml_from_carry_aux(dst)
    assert ("heat stored in the ice" in caplog.text) is warns
    assert "land_ice_sheet_firn" not in dst._carry_aux


@pytest.mark.parametrize("wrote, runs, warns", [
    ("calibrated", "calibrated", False), ("calibrated_organic", "calibrated_organic", False),
    ("calibrated", "calibrated_organic", True), ("calibrated_organic", "calibrated", True),
    ("calibrated_organic", "clm5", True), ("clm5", "clm5", False),
    ("calibrated_organic", "ours", True), ("ours", "calibrated_organic", True), ("ours", "ours", False)])
def test_restart_with_other_organic_matter_is_announced(wrote, runs, warns, caplog):
    """The state stores temperatures; organic matter that comes or goes changes the stored heat at the restart.
    A checkpoint without the entry is one without organic matter on the calibrated minerals (#3455)."""
    soil = lambda name: dict(  # noqa: E731     "ours" = calibrated_organic with our own map
        land_ice_sheet_firn_density_kg_m3=None, land_soil_heat_scheme=name.replace("ours", "calibrated_organic"),
        land_soil_organic_source="surfdata" if name == "ours" else "clm_surfdata")
    src = SimpleNamespace(
        state=SimpleNamespace(), _carry_aux={}, _land_ml_state=_state(1.0), _double_moment_step_inputs=lambda: {},
        _land_soil_dz=lambda: np.zeros(6), config=SimpleNamespace(
            convection="none", **soil(wrote)))
    aux = ModelDriver._checkpoint_carry_aux(src)
    assert ("land_soil_organic_heat" in aux) is (wrote in ("calibrated_organic", "ours"))   # others keep their contents
    dst = SimpleNamespace(
        config=SimpleNamespace(**soil(runs)),
        _check_land_soil_dz=lambda dz: None, _carry_aux=dict(aux), _land_ml_state=_state(9.0))
    with caplog.at_level("WARNING"):
        ModelDriver._restore_land_ml_from_carry_aux(dst)
    assert ("heat stored in the soil changes" in caplog.text) is warns
    assert "land_soil_organic_heat" not in dst._carry_aux
    np.testing.assert_array_equal(dst._land_ml_state.T_soil, src._land_ml_state.T_soil)
