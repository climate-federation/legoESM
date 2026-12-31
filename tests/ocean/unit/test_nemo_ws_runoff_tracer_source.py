"""NEMO's river-runoff tracer source, as the WS-RK3 stage ladder deposits it.

``trasbc.F90``'s river-runoff block adds ``rnf_tsc * zdep`` to the tracer
right-hand side on levels ``1..nk_rnf``, with ``zdep = 1/h_rnf`` formed FIRST.
The block sits OUTSIDE ``SELECT CASE( kstg )``, so unlike the EMP/QNS block
above it, it runs at ALL THREE Runge-Kutta stages.  With neither
``ln_rnf_depth`` nor ``ln_rnf_depth_ini`` selected -- ORCA2's resolved case --
``sbcrnf.F90``'s surface arm sets ``nk_rnf = 1`` and ``h_rnf`` to the LIVE
top-cell thickness, so the whole content lands in the top cell.

These are the controls for that statement, on the small lock-exchange card,
read through the per-stage tracer exposure hook.  The reciprocal-first
spelling is NOT checked here: the stage helper maps the source rate into the
state through the quasi-Eulerian weights, so a one-representable-value
difference in the rate is not recoverable from the stage state.  What carries
that claim is the round-12 runoff gate, which compares the production RATE
bitwise against ``rnf_tsc * (1/h_rnf)`` on every cell and reports how many
cells can tell the two spellings apart at all.
"""

import numpy as np
import pytest

import legoesm.ocean.dynamics.ocean_model_latlon_cgrid as model_module
from legoesm.core.precision import PrecisionPolicy, set_policy
from legoesm.ocean.fidelity.nemo_testcase_recipe import (
    build_lock_exchange_zco_card,
)
from legoesm.ocean.freshwater import FreshwaterForcing
from legoesm.ocean.state import OceanSurfaceForcing
from legoesm.ocean.vertical import compute_layer_thickness

from tests.ocean.unit.test_nemo_ws_tracer_rk3 import _lock_model


def _content(shape, seed=3):
    """A runoff content field with a few active river mouths."""
    rng = np.random.default_rng(seed)
    field = np.zeros(shape, dtype=np.float64)
    flat = field.reshape(-1)
    flat[rng.choice(flat.size, size=max(3, flat.size // 7), replace=False)] = (
        rng.uniform(1.0e-6, 4.0e-5, size=max(3, flat.size // 7)))
    return field


def _stage_state(stage, content_pair):
    set_policy(PrecisionPolicy.fp64())
    card = build_lock_exchange_zco_card()
    model = _lock_model(model_module._NEMOWSRK3TestHooks(
        expose_tracer_stage=stage))
    surface = (None if content_pair is None
               else OceanSurfaceForcing(runoff_tracer_content=content_pair))
    return card, model.step(card.recipe.initial_state, dt=card.dt_s,
                            surface_forcing=surface)


@pytest.fixture(scope="module")
def arms():
    card = build_lock_exchange_zco_card()
    shape = np.asarray(card.recipe.initial_state.eta.data).shape
    content = (_content(shape), _content(shape, seed=11))
    return {
        "content": content,
        **{stage: (_stage_state(stage, content)[1],
                   _stage_state(stage, None)[1])
           for stage in (1, 2, 3)},
    }


@pytest.mark.parametrize("stage", (1, 2, 3))
def test_the_channel_moves_every_stage(arms, stage):
    """Non-vacuity: reverting the deposit makes the two arms identical.

    The deposit runs at every stage because NEMO's runoff block is outside
    the stage switch -- a transcription that put it in the stage-3 arm alone
    would leave stages 1 and 2 unmoved here.
    """
    on, off = arms[stage]
    for name in ("T", "S"):
        delta = np.abs(np.asarray(getattr(on, name).data)
                       - np.asarray(getattr(off, name).data))
        assert float(delta.max()) > 0.0, f"stage {stage} {name} did not move"


def test_the_deposit_reaches_only_the_top_cell(arms):
    """nk_rnf = 1: the deposit itself enters the top cell and no other.

    Scored at stage 1 ONLY, and that is not a weakening.  By stage 2 the
    stage-1 tracer field has already been advected, so the deposit has
    legitimately reached level 1 (measured: 1.3e-12 on this card) and by
    stage 3 ``tra_zdf`` mixes it down as well.  Testing a later stage would
    be testing transport, not this statement.
    """
    stage = 1
    on, off = arms[stage]
    for name in ("T", "S"):
        delta = (np.asarray(getattr(on, name).data)
                 - np.asarray(getattr(off, name).data))
        np.testing.assert_array_equal(
            delta[..., 1:], np.zeros_like(delta[..., 1:]))
        assert float(np.abs(delta[..., 0]).max()) > 0.0


def test_no_content_leaves_the_step_bit_identical():
    """The scoping claim GYRE's landing rests on.

    Not "close" -- BIT-identical, including on a cell holding a negative zero,
    which is why the deposit is skipped rather than added as a zero array.
    """
    set_policy(PrecisionPolicy.fp64())
    card = build_lock_exchange_zco_card()
    state = card.recipe.initial_state
    plain = _lock_model().step(state, dt=card.dt_s)
    channel_none = _lock_model().step(
        state, dt=card.dt_s,
        surface_forcing=OceanSurfaceForcing(runoff_tracer_content=None))
    for name in ("T", "S", "u", "v", "eta"):
        np.testing.assert_array_equal(
            np.asarray(getattr(plain, name).data),
            np.asarray(getattr(channel_none, name).data))


def test_a_malformed_content_pair_raises():
    set_policy(PrecisionPolicy.fp64())
    card = build_lock_exchange_zco_card()
    state = card.recipe.initial_state
    shape = np.asarray(state.eta.data).shape
    with pytest.raises(ValueError, match="runoff_tracer_content"):
        _lock_model().step(
            state, dt=card.dt_s,
            surface_forcing=OceanSurfaceForcing(
                runoff_tracer_content=(np.zeros(shape),)))


@pytest.mark.parametrize("solve", [False, True])
@pytest.mark.parametrize("closure", ["virtual_salt_flux", "real_freshwater"])
def test_the_river_water_brings_its_heat_once(closure, solve):
    """``runoff_tracer_content`` is the heat of the river water: with both given it enters once,
    and without it the water brings its heat alone, also through the implicit solve, which
    starts from the content of the stages (#3497).  The water brings no salt."""
    set_policy(PrecisionPolicy.fp64())
    card = build_lock_exchange_zco_card()
    recipe, state = card.recipe, card.recipe.initial_state
    config = recipe.model_config._replace(freshwater_closure=closure,
                                          implicit_vertical_mixing=solve)
    model = model_module.LatLonCGridOceanModel(
        recipe.grid, recipe.z_coord, config,
        _nemo_ws_test_hooks=model_module._NEMOWSRK3TestHooks())
    weight = np.asarray(recipe.grid.area_T) * np.asarray(state.land_mask.data)
    zero = np.zeros(weight.shape)
    runoff = zero + 1.0e-3
    content = runoff * np.asarray(state.T.data)[..., 0] / config.rho_0

    def content_of(x, name="T"):
        h = compute_layer_thickness(x.eta.data, x.H_bathy.data, recipe.z_coord,
                                    min_water_column_m=config.min_water_column_m)
        return np.sum(weight[..., None] * np.asarray(getattr(x, name).data) * np.asarray(h))

    def gain(**forcing):
        new = model.step(state, dt=card.dt_s, **forcing)
        water = np.sum(weight * np.asarray(new.eta.data - state.eta.data))
        assert water == pytest.approx(card.dt_s * np.sum(weight * runoff) / config.rho_0, rel=1e-9)
        assert abs(content_of(new, "S") - content_of(state, "S")) < 1e-13 * content_of(state, "S")
        return content_of(new) - content_of(state)

    given = card.dt_s * np.sum(weight * content)
    rivers = FreshwaterForcing(zero, zero, runoff, zero)
    carried = OceanSurfaceForcing(runoff_tracer_content=(content, zero))
    round_off = 1e-13 * content_of(state)
    assert round_off < 1e-3 * given
    assert abs(gain(freshwater=rivers) - given) < round_off      # the water brings it alone
    assert abs(gain(freshwater=rivers, surface_forcing=carried) - given) < round_off


def test_the_solve_keeps_the_heat_of_rivers_and_of_the_water_the_normalisation_takes():
    """A river in the warm half of the tank, the same volume taken from everywhere at the local
    temperature: with and without the implicit solve the same heat arrives."""
    set_policy(PrecisionPolicy.fp64())
    card = build_lock_exchange_zco_card()
    recipe, state = card.recipe, card.recipe.initial_state
    weight = np.asarray(recipe.grid.area_T) * np.asarray(state.land_mask.data)
    top = np.asarray(state.T.data)[..., 0]
    runoff = 1.0e-3 * (top > np.sum(weight * top) / np.sum(weight)) * np.asarray(state.land_mask.data)
    zero = np.zeros(weight.shape)

    def heat(solve):
        config = recipe.model_config._replace(
            freshwater_closure="real_freshwater", normalize_freshwater=True,
            implicit_vertical_mixing=solve)
        model = model_module.LatLonCGridOceanModel(
            recipe.grid, recipe.z_coord, config,
            _nemo_ws_test_hooks=model_module._NEMOWSRK3TestHooks())
        new = model.step(state, dt=card.dt_s, freshwater=FreshwaterForcing(zero, zero, runoff, zero))
        return [np.sum(weight[..., None] * np.asarray(x.T.data) * np.asarray(compute_layer_thickness(
            x.eta.data, x.H_bathy.data, recipe.z_coord,
            min_water_column_m=config.min_water_column_m))) for x in (state, new)]

    mean = np.sum(weight * runoff) / np.sum(weight)
    given = card.dt_s * np.sum(weight * (runoff - mean) * top) / recipe.model_config.rho_0
    assert given > 0
    for solve in (False, True):
        old, new = heat(solve)
        assert abs(new - old - given) < 1e-13 * old + 1e-6 * given, solve


@pytest.mark.parametrize("solve", [False, True])
@pytest.mark.parametrize("water", ["precip", "runoff"])
def test_water_on_a_fixed_volume_reaches_the_solve_as_salt_and_heat(water, solve):
    """Where the volume cannot take the water, salt goes for it, and for rain the heat its
    flux carries: -S_ref F and -T F, with and without the implicit solve."""
    set_policy(PrecisionPolicy.fp64())
    card = build_lock_exchange_zco_card()
    recipe, state = card.recipe, card.recipe.initial_state
    config = recipe.model_config._replace(implicit_vertical_mixing=solve, prescribed_flow="zero")
    model = model_module.LatLonCGridOceanModel(
        recipe.grid, recipe.z_coord, config,
        _nemo_ws_test_hooks=model_module._NEMOWSRK3TestHooks())
    weight = np.asarray(recipe.grid.area_T) * np.asarray(state.land_mask.data)
    layers = weight[..., None] * np.asarray(compute_layer_thickness(
        0.0 * state.eta.data, state.H_bathy.data, recipe.z_coord,
        min_water_column_m=config.min_water_column_m))
    zero = np.zeros(weight.shape)
    flux = dict(precip=zero, evap=zero, runoff=zero, ice_fw=zero)
    flux[water] = zero + 1.0e-3
    dry = model.step(state, dt=card.dt_s, freshwater=FreshwaterForcing(zero, zero, zero, zero))
    wet = model.step(state, dt=card.dt_s, freshwater=FreshwaterForcing(**flux))
    came = card.dt_s * np.sum(weight * flux[water]) / config.rho_0
    warm = card.dt_s * np.sum(weight * flux[water] * np.asarray(state.T.data)[..., 0]) / config.rho_0
    for name, want in (("S", -config.S_ref * came), ("T", -warm if water == "precip" else 0.0)):
        got = np.sum(layers * (np.asarray(getattr(wet, name).data) - np.asarray(getattr(dry, name).data)))
        assert abs(got - want) < 1e-5 * abs(config.S_ref * came), name


@pytest.mark.parametrize("name", ["surface_forcing_implicit", "sponge_forcing_implicit"])
def test_sources_this_solve_would_drop_are_refused(name):
    config = build_lock_exchange_zco_card().recipe.model_config
    with pytest.raises(ValueError, match="would drop it"):
        model_module.LatLonCGridOceanModel._validate_config(config._replace(**{name: True}))


@pytest.mark.parametrize("solve", [False, True])
def test_fresh_water_dilutes_the_top_cell_and_not_the_column(solve):
    """Uniform salinity, no mixing: rain lowers the salinity of the top cell by S F dt / (rho_0 h)
    and of no other, with and without the implicit solve."""
    set_policy(PrecisionPolicy.fp64())
    card = build_lock_exchange_zco_card()
    recipe, state = card.recipe, card.recipe.initial_state
    wet = np.asarray(state.land_mask.data) > 0.5
    state = state._replace(S=state.S.replace(data=0.0 * state.S.data + 35.0 * wet[..., None]))
    config = recipe.model_config._replace(
        freshwater_closure="real_freshwater", implicit_vertical_mixing=solve)
    model = model_module.LatLonCGridOceanModel(
        recipe.grid, recipe.z_coord, config,
        _nemo_ws_test_hooks=model_module._NEMOWSRK3TestHooks())
    zero = np.zeros(wet.shape)
    new = model.step(state, dt=card.dt_s,
                     freshwater=FreshwaterForcing(zero + 1.0e-3, zero, zero, zero))
    top = np.asarray(compute_layer_thickness(
        state.eta.data, state.H_bathy.data, recipe.z_coord,
        min_water_column_m=config.min_water_column_m))[..., 0]
    want = np.zeros(state.S.data.shape)
    want[..., 0] = np.where(wet, 35.0 * 1.0e-3 * card.dt_s / (config.rho_0 * np.where(wet, top, 1.0)), 0.0)
    fell = np.where(wet[..., None], 35.0 - np.asarray(new.S.data), 0.0)
    np.testing.assert_allclose(fell, want, rtol=0, atol=1e-3 * want.max())


def _with_nemo_continuity(**change):
    set_policy(PrecisionPolicy.fp64())
    card = build_lock_exchange_zco_card()
    recipe = card.recipe
    model = model_module.LatLonCGridOceanModel(
        recipe.grid, recipe.z_coord,
        recipe.model_config._replace(freshwater_closure="real_freshwater", **change),
        _nemo_ws_test_hooks=model_module._NEMOWSRK3TestHooks(literal_stage_wzv=True))
    return card, recipe, model


@pytest.mark.parametrize("change", [
    {"implicit_vertical_mixing": False}, {"zdf_implicit_solver_evaluation": "shared_thomas"}])
def test_nemo_continuity_takes_water_only_with_its_own_solve(change):
    """Its stages already keep the water at the surface: a second dilution is refused."""
    card, recipe, model = _with_nemo_continuity(**change)
    zero = np.zeros(recipe.initial_state.eta.data.shape)
    with pytest.raises(ValueError, match="a second time"):
        model.step(recipe.initial_state, dt=card.dt_s,
                   freshwater=FreshwaterForcing(zero, zero, zero, zero))


def test_nemo_continuity_keeps_river_heat_with_the_river_water_in_the_top_cell():
    """Also when the configuration spreads rivers over depth, which this continuity does not."""
    card, recipe, model = _with_nemo_continuity(runoff_depth_spread_m=100.0)
    state = recipe.initial_state
    wet = np.asarray(state.land_mask.data) > 0.5
    state = state._replace(T=state.T.replace(data=0.0 * state.T.data + 20.0 * wet[..., None]))
    zero = np.zeros(wet.shape)
    dry, river = (model.step(state, dt=card.dt_s, freshwater=FreshwaterForcing(zero, zero, r, zero))
                  for r in (zero, zero + 1.0e-3))
    # the river water has the temperature of the water it enters: nothing changes, at no level
    change = np.abs(np.asarray(river.T.data) - np.asarray(dry.T.data))[wet]
    warm = 1.0e-3 * card.dt_s / recipe.model_config.rho_0 * 20.0
    top = np.asarray(compute_layer_thickness(
        state.eta.data, state.H_bathy.data, recipe.z_coord,
        min_water_column_m=recipe.model_config.min_water_column_m))[..., 0][wet].max()
    assert change.max() < 1e-3 * warm / top, (change.max(axis=0) * top / warm)
