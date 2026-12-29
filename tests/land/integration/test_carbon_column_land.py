"""Per-column carbon parameters through the actual hourly diagnostics driver."""
import jax
import jax.numpy as jnp
from jax.test_util import check_grads
import numpy as np

from legoesm.land.canopy import solver as canopy_solver
from legoesm.land.carbon_diagnostics import multilayer_step_carbon_diagnostics
from legoesm.land.multilayer_land import (
    init_multilayer_land_state, step_multilayer_land_with_diagnostics,
)
from legoesm.land.surface_params import default_land_surface_params
from legoesm.land.stomata_utils import compute_effective_beta
from legoesm.land.surface_scheme.two_leaf_canopy import compute_prognostic_lai
from tests.land.integration.test_canopy_carbon_coupling import (
    _make_forcing, _canopy_params, _make_canopy_carbon_cfg,
)
from tests.land.unit.test_carbon_cycle import _make_carbon_state
from tests.land.integration.test_prognostic_lai_interception import fp64_policy
from tests.land.unit.test_carbon_column_params import FIELDS, column_values, NCOL


def _hourly_case():
    cfg = _make_canopy_carbon_cfg()
    cfg = cfg._replace(stomata=cfg.stomata._replace(enabled=True))
    cfg = cfg._replace(surface_scheme=cfg.surface_scheme._replace(max_iters=50))
    state = init_multilayer_land_state(NCOL, cfg, T_init=290.0, TgC_init=20.0)
    carbon = _make_carbon_state((NCOL,))
    forcing = _make_forcing(NCOL, 700.0, 0.8)
    params = _canopy_params(NCOL)

    def advance(values):
        cc = cfg._replace(carbon=cfg.carbon._replace(**values))
        return step_multilayer_land_with_diagnostics(
            state, forcing, cc, 1.0, 3600.0, lat=jnp.zeros(NCOL),
            carbon_state=carbon, doy=180.0, land_params=params)

    return cfg, carbon, forcing, params, advance


def test_hourly_driver_array_parameters():
    cfg, carbon, forcing, params, advance = _hourly_case()
    run = jax.jit(advance)
    scalar = run({})
    filled = run({n: jnp.full(NCOL, getattr(cfg.carbon, n)) for n in FIELDS})
    differences = {}
    for (path, a), b in zip(jax.tree_util.tree_flatten_with_path(scalar)[0],
                            jax.tree.leaves(filled)):
        diff = np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float)))
        if diff:
            differences[jax.tree_util.keystr(path)] = float(diff)
    print(f'LAND_PARITY max_abs_by_output={differences}', flush=True)
    energy_scale = max(1.0, float(jnp.max(jnp.abs(filled[3].Rn_ext))),
                       float(jnp.max(jnp.abs(filled[3].Rn_int))))
    for (path, a), b in zip(jax.tree_util.tree_flatten_with_path(scalar)[0],
                            jax.tree.leaves(filled)):
        # These subtract O(100 W/m2) terms to zero: scale round-off to
        # radiation, rather than to the residual's zero-valued reference.
        residual = jax.tree_util.keystr(path) in (
            '[3].residual_int', '[3].residual_ext')
        atol = 64 * np.finfo(np.float64).eps * energy_scale if residual else 1e-14
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=atol)
    values = {n: column_values(n) for n in FIELDS}
    hetero = run(values)
    assert np.all(hetero[3].converged) and not np.any(hetero[3].held)
    for leaf in jax.tree.leaves(hetero):
        assert np.all(np.isfinite(leaf))
    cc = cfg._replace(carbon=cfg.carbon._replace(**values))
    diagnostic = jax.jit(lambda: multilayer_step_carbon_diagnostics(
        hetero[0], forcing, carbon, cc, params, jnp.zeros(NCOL), 180.0, 3600.0,
        gpp_override=hetero[3].gpp))()
    expected_slow = (cc.carbon.f_active_to_slow * diagnostic.som_active_loss
                     - diagnostic.som_slow_loss) * 3600.0 / 86400.0
    expected_passive = (cc.carbon.f_slow_to_passive * diagnostic.som_slow_loss
                        - diagnostic.som_passive_loss) * 3600.0 / 86400.0
    np.testing.assert_allclose(hetero[2].C_som_slow - carbon.C_som_slow,
                               expected_slow, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(hetero[2].C_som_passive - carbon.C_som_passive,
                               expected_passive, rtol=1e-9, atol=1e-12)
    cnew, response = hetero[2], hetero[1]
    dc = sum(a - b for a, b in zip(cnew, carbon))
    residual = dc + response.co2_flux * 3600.0 / ((44.0 / 12.0) * 1e-3)
    relative = np.abs(residual) / np.asarray(sum(carbon))
    assert np.all(relative <= 1e-12)
    print(f'LAND filled_arrays=x64_roundoff converged=True budget_relative={relative}', flush=True)


def test_hourly_driver_lcma_gradient(monkeypatch):
    """The canopy adjoint is exact AT the root, so solve closely enough to compare.

    At the production stopping rule the root error alone makes finite differences
    disagree by up to 1 % per column (measured 2026-12-25); the reverse gradient
    itself then moves by at most 0.15 %.
    """
    monkeypatch.setattr(canopy_solver, '_LM_RTOL', 1e-22)
    monkeypatch.setattr(canopy_solver, '_LM_ATOL', 1e-28)
    _, _, _, _, advance = _hourly_case()
    x = column_values('LCMA')
    loss = jax.jit(lambda lcma: advance({'LCMA': lcma})[1].lhflx)
    grad = jax.grad(lambda lcma: jnp.sum(loss(lcma)))(x)
    assert np.all(np.isfinite(grad)) and np.all(np.asarray(grad) != 0)
    print(f'LAND LCMA latent_heat_gradient={grad}', flush=True)
    # The custom reverse-mode derivative has no forward JVP.
    check_grads(loss, (x,), order=1, modes=['rev'])


def test_lcma_auxiliary_consumers():
    cfg = _make_canopy_carbon_cfg()
    cfg = cfg._replace(stomata=cfg.stomata._replace(enabled=True))
    carbon = _make_carbon_state((NCOL,))
    x = column_values('LCMA')

    @jax.jit
    def consumers(lcma):
        cc = cfg._replace(carbon=cfg.carbon._replace(LCMA=lcma))
        lp = default_land_surface_params(NCOL, cc)
        lai = compute_prognostic_lai(carbon, cc, cc.surface_scheme)
        forcing = _make_forcing(NCOL, 700.0, 0.8)
        fallback = compute_effective_beta(
            forcing.T_lowest, forcing, jnp.full(NCOL, 0.8), cc, carbon, 3600.0)
        spatial_result = compute_effective_beta(
            forcing.T_lowest, forcing, jnp.full(NCOL, 0.8), cc, carbon, 3600.0,
            land_params=lp)
        return lp.LCMA, lai, fallback[:2], spatial_result[:2]

    spatial, lai, fallback, prescribed = consumers(x)
    np.testing.assert_array_equal(spatial, x)
    np.testing.assert_array_equal(lai, carbon.C_fol / x)
    for a, b in zip(fallback, prescribed):
        np.testing.assert_array_equal(a, b)
    assert np.all(np.asarray(fallback[1]) > 0)
    check_grads(lambda a: consumers(a)[1], (x,), order=1, modes=['fwd', 'rev'])
