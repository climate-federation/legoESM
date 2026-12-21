"""MPAS driver auto selects AS83; explicit forms retain their meaning."""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.driver.component_factory import create_atmosphere_dycore, resolve_vertical_form
from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig
from legoesm.grids.vertical import standard_hybrid_levels
from legoesm.grids.voronoi import create_voronoi_mesh


@pytest.fixture(autouse=True)
def fp64_policy():
    previous = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(previous)


def test_mpas_driver_model_resolves_form_and_executes():
    """Auto changes the real driver model; explicit compatibility controls stay."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import mpas_model_tendencies
    from legoesm.atmosphere.idealized.held_suarez_topo import held_suarez_topo_init_mpas
    mesh = create_voronoi_mesh(1)
    coord = standard_hybrid_levels(10)
    state = held_suarez_topo_init_mpas(mesh, coord)
    for form, expected in [('auto', 'as83'), ('legacy', 'legacy'), ('as83', 'as83')]:
        cfg = ExperimentConfig(
            grid=GridConfig(grid_type='mpas', resolution=1, nlev=10, vertical_coord='hybrid'),
            dycore=DycoreConfig(discretization='mpas', model_type='hydrostatic',
                               vertical_form=form, energy_fixer=False))
        assert resolve_vertical_form(cfg) == expected
        model = create_atmosphere_dycore(cfg, mesh, coord)
        assert model.config.vertical_form == expected
        actual = mpas_model_tendencies(state, mesh, coord, model.config)
        assert bool(jnp.all(jnp.isfinite(actual.dT_dt.data)))
        if form == 'auto':
            # Driver → factory → resolved model → real jitted integration.
            out = model.step(state, 15.0)  # existing #2832 short-step duration
            assert bool(jnp.all(jnp.isfinite(out.T.data)))


def test_pressure_work_probe_matches_analytic_and_detects_missing_compensation():
    """Directly exercises the production probe on a small synthetic terrain state."""
    from scripts.validate.mpas_pressure_filter_budget import pressure_filter_budget
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import MPASPrimitiveEquationConfig
    from legoesm.atmosphere.idealized.held_suarez_topo import held_suarez_topo_init_mpas
    from legoesm.core.field import Field
    mesh = create_voronoi_mesh(1)
    coord = standard_hybrid_levels(10)
    state = held_suarez_topo_init_mpas(mesh, coord)
    rng = np.random.default_rng(2832)
    ps = state.p_s.data * (1 + jnp.asarray(rng.normal(0, .01, mesh.nCells)))
    T = state.T.data + jnp.asarray(rng.normal(0, 1, state.T.data.shape))
    q = jnp.asarray(rng.uniform(1e-6, 1e-2, T.shape))
    state = state._replace(p_s=state.p_s.replace(data=ps), T=state.T.replace(data=T),
                           tracers={'q_v': Field(q, name='q_v', dims=('nCells', 'nlev'))})
    cfg = MPASPrimitiveEquationConfig(vertical_form='as83', nu_del4_ps=1e18,
                                     fix_mass=False, energy_fixer=False)
    rows = pressure_filter_budget(state, mesh, coord, cfg)
    assert rows[0]['energy_W_m2'] == rows[0]['water_kg_m2_s'] == 0
    for row in rows[1:]:
        np.testing.assert_allclose(row['energy_W_m2'], row['analytic_W_m2'],
                                   rtol=1e-12, atol=1e-15)
        assert abs(row['energy_W_m2']) > 1e-12
        assert abs(row['water_kg_m2_s']) <= 1e-12 * row['gross_water_kg_m2_s']
        # Planted violation: dropping the tracer compensation fails this same gate.
        assert abs(row['uncompensated_water_kg_m2_s']) > 1e-12 * row['gross_water_kg_m2_s']
    np.testing.assert_allclose(rows[1]['energy_W_m2'], .5 * rows[2]['energy_W_m2'],
                               rtol=1e-12, atol=1e-15)


def test_budget_plot_renders_both_censuses(tmp_path):
    import json
    from scripts.plot.mpas_pressure_filter_budget import render
    rows = [{'scale': scale, 'energy_W_m2': -scale} for scale in (0., .5, 1.)]
    prod = tmp_path / 'production.json'
    prod.write_text(json.dumps(dict(rows=rows, checkpoint_day=5,
                                   resolved_config=dict(nu_del4_ps=1e16))))
    synth = tmp_path / 'synthetic.json'
    synth.write_text(json.dumps([dict(rows=rows, form='as83')]))
    output = tmp_path / 'budget.png'
    render(prod, synth, output)
    assert output.read_bytes().startswith(b'\x89PNG')


def test_validate_auto_mpas_sigma_matches_explicit_as83():
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="mpas", resolution=1, nlev=10, vertical_coord="sigma"),
        dycore=DycoreConfig(discretization="mpas", model_type="hydrostatic",
                            energy_fixer=False))
    assert cfg.dycore.vertical_form == "auto"
    assert resolve_vertical_form(cfg) == "as83"
    explicit = cfg._replace(dycore=cfg.dycore._replace(vertical_form="as83"))
    with pytest.raises(ValueError, match="needs a hybrid vertical coordinate on MPAS") as exc:
        explicit.validate_strict()
    with pytest.raises(ValueError) as auto:
        cfg.validate_strict()
    assert str(auto.value) == str(exc.value)

    # The lat-lon C-grid supports AS83 on sigma through its hybrid view.
    latlon = cfg._replace(
        grid=cfg.grid._replace(grid_type="latlon", resolution=24),
        dycore=cfg.dycore._replace(discretization="latlon_cgrid"))
    assert resolve_vertical_form(latlon) == "as83"
    latlon.validate_strict()


def test_auto_mpas_sigma_deck_uses_existing_as83_refusal():
    """Historical sigma decks change selection; they do not get a hidden fallback."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import mpas_model_tendencies
    from legoesm.atmosphere.idealized.held_suarez_topo import held_suarez_topo_init_mpas
    from legoesm.grids.vertical import create_sigma_coordinate
    mesh = create_voronoi_mesh(1)
    coord = create_sigma_coordinate(10)
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type='mpas', resolution=1, nlev=10, vertical_coord='sigma'),
        dycore=DycoreConfig(discretization='mpas', model_type='hydrostatic', energy_fixer=False))
    model = create_atmosphere_dycore(cfg, mesh, coord)
    state = held_suarez_topo_init_mpas(mesh, coord)
    with pytest.raises(ValueError, match='needs a hybrid coordinate'):
        mpas_model_tendencies(state, mesh, coord, model.config)
