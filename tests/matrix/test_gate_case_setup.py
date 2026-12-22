"""Start temperature of the amip rows and time step of the lat-lon rest-state
row, read at the time loop's entry (no model step is taken)."""
import pytest

from scripts.matrix import run_atmosphere_test_matrix as mm


class _Entered(Exception):
    pass


def _enter(monkeypatch, tmp_path, runner, case, grid):
    def stop(step_fn, state, dt, n_steps, check_fn, scalar_fn, *a, **k):
        raise _Entered(state, dt, n_steps, scalar_fn)
    monkeypatch.setattr(mm, "_run_timeloop", stop)
    tc = next(t for t in mm._build_test_matrix()
              if t.case == case and t.grid_type == grid)
    with pytest.raises(_Entered) as got:
        getattr(mm, runner)(tc, tmp_path, 1.0)
    return got.value.args


@pytest.mark.parametrize("grid", ["latlon", "icosahedral", "spectral"])
def test_amip_row_starts_at_300_k(monkeypatch, tmp_path, grid):
    state, _dt, _n, scalar_fn = _enter(monkeypatch, tmp_path, "run_amip",
                                       "amip", grid)
    assert scalar_fn(state)["mean_T"] == pytest.approx(300.0, abs=0.01)


def test_latlon_rest_state_runs_at_half_step_with_unchanged_viscosity(
        monkeypatch, tmp_path):
    seen = []
    real = mm._latlon_A_h
    monkeypatch.setattr(mm, "_latlon_A_h",
                        lambda *a: seen.append(real(*a)) or seen[-1])
    dts = {case: _enter(monkeypatch, tmp_path, "run_baroclinic", case,
                        "latlon")[1:3]
           for case in ("baroclinic", "rest_state_topo")}
    assert dts["rest_state_topo"][0] == pytest.approx(
        0.5 * dts["baroclinic"][0])
    assert dts["rest_state_topo"][1] == 2 * dts["baroclinic"][1]
    assert seen[0] == seen[1]
