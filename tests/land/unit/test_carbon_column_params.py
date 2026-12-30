"""Per-column forward contract; fixtures shared with scalar carbon tests."""
from __future__ import annotations

import json

import jax
import jax.numpy as jnp
from jax.test_util import check_grads
import numpy as np
import pytest

from legoesm.land.carbon.config import PER_COLUMN_FIELDS, CarbonConfig, __param_spec__
from legoesm.land.carbon.carbon_cycle import step_carbon
from tests.land.unit.test_carbon_cycle import _make_carbon_state
from tests.land.integration.test_prognostic_lai_interception import fp64_policy

FIELDS = (
    'f_fol', 'f_root', 'f_lab', 'leaf_lifespan', 'tor_wood', 'tor_root',
    'tor_litter', 'decomp_rate', 'tor_som_active', 'tor_som_slow',
    'tor_som_passive', 'Q10_het_exp', 'moisture_factor', 'LCMA', 'Bday',
    'Fday', 'clab_release_period', 'leaf_fall_period',
)
# They act instead of f_fol and f_lab where the share of the leaves follows the leaf area.
BY_LEAF_AREA = ('leaf_share_lai', 'reserve_share')
NCOL = 3
DT = 3600.0


def test_every_field_offered_per_column_is_tested_here():
    # The two leaf traits act in the canopy, not in the carbon step: test_leaf_trait_scales.py.
    assert set(PER_COLUMN_FIELDS) == {*FIELDS, *BY_LEAF_AREA, 'leaf_capacity_scale', 'stomatal_slope_scale'}


def column_values(name):
    lo, hi = __param_spec__['CarbonConfig']['params'][name]['bounds']
    return lo + (hi - lo) * jnp.array([0.25, 0.5, 0.75])


def carbon_step(state, cfg, doy):
    return step_carbon(
        state, jnp.full(NCOL, 700.0), jnp.full(NCOL, 290.0),
        jnp.full(NCOL, 420.0), jnp.full(NCOL, 0.8),
        jnp.array([-0.5, 0.0, 0.5]), doy,
        jnp.full(NCOL, cfg.precip_ref * 1.2), cfg, DT,
        return_diagnostics=True,
    )


@pytest.mark.parametrize('evergreen', [False, True])
def test_year_scalar_array_parity(evergreen):
    """All states/fluxes/diagnostics at every hour, independently and together."""
    cfg = CarbonConfig(scheme='differland', evergreen=evergreen)
    state = _make_carbon_state((NCOL,))

    def trajectory(values):
        cc = cfg._replace(**values)

        def hour(c, k):
            out = carbon_step(c, cc, 1.0 + k / 24.0)
            return out[0], out

        return jax.lax.scan(hour, state, jnp.arange(8766))[1]

    # 365.25 days includes the full phenology period, not only a 365-day year.
    run = jax.jit(trajectory)
    reference = run({})
    output_names = ([f'state.{n}' for n in state._fields] + ['co2_flux']
                    + [f'diagnostics.{n}' for n in reference[2]._fields])
    differences = {}
    close = True
    for name in (*FIELDS, 'ALL'):
        names = FIELDS if name == 'ALL' else (name,)
        result = run({n: jnp.full(NCOL, getattr(cfg, n)) for n in names})
        diffs = []
        bitwise = []
        for a, b in zip(jax.tree.leaves(reference), jax.tree.leaves(result)):
            assert a.dtype == b.dtype == jnp.float64
            diffs.append(float(jnp.max(jnp.abs(a - b))))
            bitwise.append(np.array_equal(np.asarray(a).view(np.uint64),
                                          np.asarray(b).view(np.uint64)))
            close = close and np.allclose(a, b, rtol=1e-12, atol=1e-14)
        differences[name] = max(diffs)
        print(f'YEAR habit={evergreen} parameter={name} max_abs={max(diffs):.17g} bitwise={all(bitwise)}', flush=True)
        print(f'YEAR_OUTPUT habit={evergreen} parameter={name} '
              f'max_abs_by_output={json.dumps(dict(zip(output_names, diffs)))} '
              f'bitwise_by_output={json.dumps(dict(zip(output_names, bitwise)))}', flush=True)
    assert close, differences


def test_heterogeneous_budget():
    """Check every column at every hour with all 18 parameters heterogeneous."""
    cfg = CarbonConfig(scheme='differland')._replace(
        **{n: column_values(n) for n in FIELDS})
    state = _make_carbon_state((NCOL,))

    def run(values):
        cc = cfg._replace(**values)

        def hour(c, k):
            cn, flux, diag = carbon_step(c, cc, 1.0 + k / 24.0)
            # Pool differences before the sum avoid large-stock cancellation.
            dc = sum(a - b for a, b in zip(cn, c))
            separate = []
            for i in range(NCOL):
                ci = jax.tree.map(lambda a: a[i:i+1], c)
                scalar_cfg = cc._replace(**{n: getattr(cc, n)[i] for n in FIELDS})
                separate.append(step_carbon(
                    ci, jnp.full(1, 700.0), jnp.full(1, 290.0),
                    jnp.full(1, 420.0), jnp.full(1, 0.8),
                    jnp.array([-0.5, 0.0, 0.5])[i:i+1], 1.0 + k / 24.0,
                    jnp.full(1, cfg.precip_ref * 1.2), scalar_cfg, DT,
                    return_diagnostics=True))
            scalar_out = jax.tree.map(lambda *a: jnp.concatenate(a), *separate)
            error = jnp.max(jnp.stack([
                jnp.max(jnp.abs(a - b) / (1.0 + jnp.abs(a)))
                for a, b in zip(jax.tree.leaves((cn, flux, diag)),
                                jax.tree.leaves(scalar_out))]))
            gross = (diag.gpp + diag.r_auto + diag.r_het) * DT / 86400.0
            stock = sum(jnp.abs(a) for a in c)
            residual = dc + flux * DT / ((44.0 / 12.0) * 1e-3)
            return cn, (residual, jnp.abs(residual) / jnp.maximum(gross, stock), error)

        return jax.lax.scan(hour, state, jnp.arange(8766))[1]

    residual, relative, column_error = jax.jit(run)({n: getattr(cfg, n) for n in FIELDS})
    assert np.all(np.isfinite(relative))
    assert np.max(column_error) <= 64 * np.finfo(np.float64).eps, (
        'batch must equal independent scalar columns to round-off', column_error)
    assert np.all(np.max(np.asarray(relative), axis=0) <= 1e-12)
    print(f'BUDGET max_abs_per_column={np.max(np.abs(residual), axis=0)} '
          f'max_relative_per_column={np.max(relative, axis=0)} '
          f'scalar_column_max_scaled_error={np.max(column_error)}', flush=True)


@pytest.mark.parametrize('name, allocation', [(n, 'fixed') for n in FIELDS] + [(n, 'by_leaf_area') for n in (*BY_LEAF_AREA, 'LCMA', 'f_root')])
def test_active_parameter_gradient(name, allocation):
    """Both AD modes, default x64 check_grads tolerance, every column active."""
    cfg = CarbonConfig(scheme='differland', leaf_allocation=allocation)
    state = _make_carbon_state((NCOL,))
    values = column_values(name)
    # Put all columns near a seasonal pulse, rather than in Gaussian tails.
    if name in ('Fday', 'leaf_fall_period', 'leaf_lifespan'):
        date = cfg.Fday if name != 'Fday' else values
    else:
        date = cfg.Bday if name != 'Bday' else values

    @jax.jit
    def observable(x):
        cn, _, diag = carbon_step(state, cfg._replace(**{name: x}), date)
        # Include all pools so pure internal transfers are observable. Rates
        # avoid subtracting nearly equal large stocks in finite differences.
        return jnp.stack(tuple(diag) + tuple((a - b) / DT for a, b in zip(cn, state)))

    # Default eps=1e-4 crosses zero for these metadata-interior turnover
    # rates; the local 1e-8 stencil avoids that clip. Tolerances stay default.
    options = {'eps': 1e-8} if name in ('tor_wood', 'tor_som_slow', 'tor_som_passive') else {}
    check_grads(observable, (values,), order=1, modes=['fwd', 'rev'], **options)
    jac = jax.jacfwd(observable)(values)
    norm = np.max(np.abs(np.asarray(jac)), axis=(0, 1))
    assert np.all(np.isfinite(jac)) and np.all(norm > 0)
    assert np.all(np.max(np.abs(np.asarray(jac)[-len(state):]), axis=(0, 1)) > 0)
    print(f'GRAD parameter={name} max_abs_per_input_column={norm}', flush=True)


@pytest.mark.parametrize('kind, allocation', [('numpy', 'fixed'), ('jax', 'fixed'), ('jax', 'by_leaf_area')])
def test_concrete_target_arrays(kind, allocation):
    cfg = CarbonConfig(scheme='differland', leaf_allocation=allocation)
    values = {n: column_values(n) for n in FIELDS + BY_LEAF_AREA}
    if kind == 'numpy':
        values = {n: np.asarray(v) for n, v in values.items()}
    state = _make_carbon_state((NCOL,))
    direct = carbon_step(state, cfg._replace(**values), 180.0)
    compiled = jax.jit(lambda v: carbon_step(state, cfg._replace(**v), 180.0))(values)
    for a, b in zip(jax.tree.leaves(direct), jax.tree.leaves(compiled)):
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-14)
    # Concrete per-column config must produce independent columns as well.
    for i in range(NCOL):
        cc = cfg._replace(**{n: float(v[i]) for n, v in values.items()})
        ci = jax.tree.map(lambda a: a[i:i+1], state)
        one = step_carbon(
            ci, jnp.full(1, 700.0), jnp.full(1, 290.0), jnp.full(1, 420.0),
            jnp.full(1, 0.8), jnp.array([-0.5, 0.0, 0.5])[i:i+1], 180.0,
            jnp.full(1, cfg.precip_ref * 1.2), cc, DT, return_diagnostics=True)
        for a, b in zip(jax.tree.leaves(direct), jax.tree.leaves(one)):
            np.testing.assert_allclose(a[i:i+1], b, rtol=1e-12, atol=1e-14)
