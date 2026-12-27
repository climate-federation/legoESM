"""Lat-lon 'finite_volume' and 'centered' build the same C-grid solver as
'latlon_cgrid', so they carry the face winds between steps too (and are
refused where that lane is refused); before, they silently re-projected the
winds every step."""
from __future__ import annotations

import numpy as np
import pytest

from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
    LatLonFaceWindState)
from legoesm.driver.component_factory import driver_solver_name
from legoesm.driver.config import (
    DycoreConfig, ExperimentConfig, GridConfig, OutputConfig)
from legoesm.driver.model_driver import ModelDriver


def _cfg(out, disc):
    return ExperimentConfig(
        grid=GridConfig(grid_type="latlon", resolution=8, nlev=4),
        dycore=DycoreConfig(model_type="hydrostatic", discretization=disc,
                            dt=600.0, fix_mass=True),
        output=OutputConfig(output_dir=str(out), diag_days=0),
        days=1, dataset="analytical", held_suarez_forcing=True,
        turbulence="none", radiation="none", convection="none",
        microphysics="none", gravity_wave_drag="none", cloud_scheme="none",
        fix_moisture=True, distributed=False, n_devices=1,
        surface_bulk_scheme="none")


@pytest.mark.parametrize("disc", ["finite_volume", "centered", "latlon_cgrid"])
def test_every_spelling_of_the_cgrid_solver_carries_face_winds(tmp_path, disc):
    cfg = _cfg(tmp_path / disc, disc)
    assert driver_solver_name(cfg) == "latlon_cgrid_primitive_equations"
    d = ModelDriver(cfg)
    d.setup()
    assert d.run(compiled=True) == "COMPLETED"
    assert isinstance(d.state, LatLonFaceWindState)
    assert d._persistent_cgrid_active()


@pytest.mark.parametrize("disc", ["finite_volume", "centered", "latlon_cgrid"])
def test_training_segment_takes_the_production_steps(tmp_path, disc):
    """The differentiable segment carries the face winds and lands on the
    state a production run reaches from the same start."""
    n = 6
    cfg = _cfg(tmp_path / disc, disc)
    cfg = cfg._replace(days=n * cfg.dycore.dt / 86400.0, precision="fp64")
    trn = ModelDriver(cfg)
    trn.setup()
    run_segment, carry0, forcing = trn.build_training_segment(n)
    assert isinstance(trn.state, LatLonFaceWindState)
    end = run_segment(carry0, n, forcing)

    prod = ModelDriver(cfg)
    prod.setup()
    assert prod.run(compiled=True) == "COMPLETED"
    for name, got, want in (
            ("u", end.u, prod.state.u_f.data), ("v", end.v, prod.state.v_f.data),
            ("T", end.T, prod.state.T.data), ("p_s", end.p_s, prod.state.p_s.data)):
        want = np.asarray(want, np.float64)
        assert np.ptp(want) > 0, name
        np.testing.assert_allclose(np.asarray(got, np.float64), want, rtol=0,
                                   atol=1e-10 * np.abs(want).max(), err_msg=name)


def test_training_segment_refuses_the_column_lane(tmp_path, monkeypatch):
    d = ModelDriver(_cfg(tmp_path, "latlon_cgrid"))
    d.setup()
    monkeypatch.setattr(d, "_latlon_column_model", lambda: object())
    with pytest.raises(NotImplementedError, match="column"):
        d.build_training_segment(1)


def test_alias_restart_resumes_the_saved_face_winds(tmp_path):
    import glob
    c1 = _cfg(tmp_path / "a", "finite_volume")
    c1 = c1._replace(output=c1.output._replace(checkpoint_days=1))
    a = ModelDriver(c1)
    a.setup()
    assert a.run(compiled=True) == "COMPLETED"
    ckpt = sorted(glob.glob(str(tmp_path / "a" / "checkpoint_day_*.npz")))[-1]
    c2 = _cfg(tmp_path / "b", "finite_volume")
    b = ModelDriver(c2._replace(days=2))
    b.setup()
    b.load_checkpoint(ckpt)
    b._enter_persistent_cgrid()
    assert isinstance(b.state, LatLonFaceWindState)
    for f in ("u_f", "v_f"):
        np.testing.assert_array_equal(np.asarray(getattr(a.state, f).data),
                                      np.asarray(getattr(b.state, f).data))
