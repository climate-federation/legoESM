"""The standalone land column driver runs the land brick independent of the coupler."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from legoesm.land.scm import LandColumnModel, constant_land_forcing

_NCOL = 4
_DT = 3600.0
_NSTEPS = 24


def test_constant_forcing_shape() -> None:
    f = constant_land_forcing(ncol=_NCOL)
    assert f.sw_down.shape == (_NCOL,)
    assert jnp.all(jnp.isfinite(f.T_lowest))


def test_slab_land_spins_up_standalone() -> None:
    """A slab-land column integrates on its own and advances soil state."""
    from legoesm.land import LandConfig

    scm = LandColumnModel.create(
        config=LandConfig(), ncol=_NCOL, dt=_DT,
        forcing=constant_land_forcing(ncol=_NCOL),
        T_soil_init=280.0,
    )
    final_state, history = scm.run(_NSTEPS, save_every=6)

    nsaved = history.T_soil_surface.shape[0]
    assert history.T_soil_surface.shape == (nsaved, _NCOL)
    assert history.shflx.shape == (nsaved, _NCOL)
    assert jnp.all(jnp.isfinite(history.T_soil_surface))
    assert jnp.all(jnp.isfinite(history.shflx)) and jnp.all(jnp.isfinite(history.lhflx))
    # The brick actually integrated: soil temperature moved from its init value.
    assert jnp.max(jnp.abs(final_state.T_soil.data - 280.0)) > 1e-6


def test_multilayer_land_spins_up_standalone() -> None:
    """A multi-layer Richards column integrates on its own."""
    from legoesm.land import MultiLayerLandConfig

    scm = LandColumnModel.create(
        config=MultiLayerLandConfig(), ncol=_NCOL, dt=_DT,
        forcing=constant_land_forcing(ncol=_NCOL),
        T_soil_init=280.0,
    )
    final_state, history = scm.run(_NSTEPS, save_every=6)

    nsaved = history.T_soil_surface.shape[0]
    assert history.T_soil_surface.shape == (nsaved, _NCOL)
    assert jnp.all(jnp.isfinite(history.T_soil_surface))
    assert final_state.T_soil.shape[0] == _NCOL
    # top-layer soil temperature advanced under the forcing
    assert jnp.max(jnp.abs(final_state.T_soil[:, 0] - 280.0)) > 1e-6


def test_callable_forcing_advances_with_time_and_step_matches_run() -> None:
    """Time-varying forcing is applied at the right elapsed time, and a manual
    step() loop equals run() exactly (shared clock — no t=0 freeze)."""
    from legoesm.land import LandConfig

    base = constant_land_forcing(ncol=_NCOL)

    def forcing(t: float):
        # shortwave ramps with elapsed time -> the trajectory depends on the clock
        return base._replace(sw_down=base.sw_down * (1.0 + t / 86400.0))

    n = 8
    scm_run = LandColumnModel.create(
        config=LandConfig(), ncol=_NCOL, dt=_DT, forcing=forcing
    )
    final_run, _ = scm_run.run(n)

    # Repeated step() must reproduce run() exactly (both advance the same clock).
    scm_step = LandColumnModel.create(
        config=LandConfig(), ncol=_NCOL, dt=_DT, forcing=forcing
    )
    for _ in range(n):
        scm_step.step()
    assert jnp.allclose(final_run.T_soil.data, scm_step.state.T_soil.data)

    # And the time-varying forcing actually changed the outcome vs a constant run
    # (proving the ramp is applied at the right t, not frozen at t=0).
    scm_const = LandColumnModel.create(
        config=LandConfig(), ncol=_NCOL, dt=_DT, forcing=base
    )
    final_const, _ = scm_const.run(n)
    assert not jnp.allclose(final_run.T_soil.data, final_const.T_soil.data)


@pytest.mark.parametrize("config_name", ["LandConfig", "MultiLayerLandConfig"])
def test_repeated_steps_do_not_recompile(config_name, caplog) -> None:
    """Every eager recompile adds memory maps until the process aborts."""
    import legoesm.land as land

    scm = LandColumnModel.create(
        config=getattr(land, config_name)(), ncol=_NCOL, dt=_DT,
        forcing=constant_land_forcing(ncol=_NCOL),
    )
    # The second step may retrace once: the first returns strongly typed state.
    scm.step()
    scm.step()
    with jax.log_compiles(True), caplog.at_level("WARNING", logger="jax"):
        jax.jit(lambda x: x + 1.0)(1.0)  # control: a new function must be logged
        assert "Finished XLA compilation" in caplog.text
        caplog.clear()
        scm.step()
    assert "Finished XLA compilation" not in caplog.text


def test_clm_ml_columns_step_from_a_cold_start() -> None:
    """CLM-ML's first step reads concrete values, so it must not be compiled."""
    from legoesm.land import CLMMLCanopyConfig, MultiLayerLandConfig

    with jax.enable_x64(True):  # its energy checks abort in float32
        scm = LandColumnModel.create(
            config=MultiLayerLandConfig(surface_scheme=CLMMLCanopyConfig()), ncol=2,
            dt=_DT, forcing=constant_land_forcing(ncol=2), start_day_of_year=180.0,
        )
        for _ in range(2):
            response = scm.step()
            assert jnp.all(jnp.isfinite(response.shflx))
            assert jnp.all(jnp.isfinite(response.lhflx))


@pytest.mark.parametrize("name", ["dt", "config"])
def test_compiled_in_settings_are_read_only(name) -> None:
    """A change after construction would not reach the compiled step."""
    scm = LandColumnModel.create(forcing=constant_land_forcing())
    with pytest.raises(AttributeError):
        setattr(scm, name, getattr(scm, name))


@pytest.mark.parametrize("bad", [{"nsteps": 0}, {"nsteps": 4, "save_every": 0}])
def test_run_rejects_nonpositive_steps(bad) -> None:
    """run() validates nsteps/save_every rather than stacking empty history."""
    from legoesm.land import LandConfig

    scm = LandColumnModel.create(config=LandConfig(), forcing=constant_land_forcing())
    nsteps = bad.pop("nsteps")
    with pytest.raises(ValueError):
        scm.run(nsteps, **bad)


def test_unknown_config_type_raises() -> None:
    with pytest.raises(TypeError):
        LandColumnModel.create(config=object(), forcing=constant_land_forcing())
