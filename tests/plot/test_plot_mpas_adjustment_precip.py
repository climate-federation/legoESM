"""Direct test of scripts/plot/plot_mpas_adjustment_precip.py (#2855): the
area-weighted column water and the before/after figure."""
import importlib.util
import json
import pathlib
import types

import numpy as np

from legoesm import constants

_PATH = pathlib.Path(__file__).resolve().parents[2] / "scripts/plot/plot_mpas_adjustment_precip.py"
_spec = importlib.util.spec_from_file_location("plot_mpas_adjustment_precip", _PATH)
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def _fake_driver(qc):
    f = types.SimpleNamespace
    dp = np.array([[4.0e4, 6.0e4], [4.0e4, 6.0e4]])
    sigma = f(layer_thickness_dp=lambda ps: dp)
    state = f(p_s=f(data=np.array([1.0e5, 1.0e5])),
              tracers={"q_v": f(data=np.full((2, 2), 1e-2)),
                       "q_c": f(data=np.array([[qc, 0.0], [0.0, 0.0]]))})
    return f(state=state, grid=f(areaCell=np.array([1.0, 3.0])), sigma=sigma)


def test_column_water_is_area_weighted():
    w = mod._column_water(_fake_driver(1e-3))
    np.testing.assert_allclose(w["q_v"], 1e-2 * 1e5 / constants.g)
    np.testing.assert_allclose(w["q_c"], 0.25 * 1e-3 * 4e4 / constants.g)
    assert w["p_s"] == 1.0e5


def test_plot_writes_png(tmp_path):
    for arm, pr in (("b", np.full(3, np.nan)), ("a", np.full(3, 3e-5))):
        d = tmp_path / arm
        d.mkdir()
        np.savez(d / "timeseries.npz", days=np.arange(1.0, 4.0),
                 dry_mass_ps=1e5 + np.arange(3.0), precip=pr, evspsbl=np.full(3, 2e-5))
        json.dump({"start": {"p_s": 1e5, "q_c": 0.0}, "end": {"p_s": 1e5, "q_c": 1.0}},
                  open(d / "column_water.json", "w"))
    png = tmp_path / "f.png"
    mod.plot(str(tmp_path / "b"), str(tmp_path / "a"), str(png))
    assert png.stat().st_size > 0


def test_derived_precip_recovers_a_known_rain_rate():
    """P = E - dW/dt: a column losing (P - E) at a steady rate gives back P."""
    days = np.arange(1.0, 21.0)
    rain, evap = 3.0e-5, 2.0e-5
    p_s = 1.0e5 + constants.g * (evap - rain) * days * 86400.0
    mid, p = mod.derived_precip(days, p_s, np.full_like(days, evap))
    np.testing.assert_allclose(mid, days[:-1] + 0.5)
    np.testing.assert_allclose(p, rain, rtol=1e-9)
