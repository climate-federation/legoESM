"""The driver's slow-pool tapes reproduce the step's own SOM pool changes."""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.land.carbon.carbon_cycle import init_carbon_state
from legoesm.land.carbon.config import FireParams, som_total
from legoesm.land.carbon.fire import Burning
from legoesm.land.carbon_diagnostics import multilayer_step_carbon_diagnostics
from legoesm.land.lmip_forcing import make_synthetic_lmip_forcing
from legoesm.land.multilayer_land import (
    init_multilayer_land_state, step_multilayer_land_with_diagnostics)

jax.config.update("jax_enable_x64", True)

_HARNESS = Path(__file__).resolve().parents[3] / "scripts/validate/land_carbon_equilibrium.py"


def _cfg():
    spec = importlib.util.spec_from_file_location("lce", _HARNESS)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["lce"] = mod
    spec.loader.exec_module(mod)
    return mod.build_pixel_config("broadleaf_deciduous_temperate", "loam", False, 6, 2.0,
                                  "temperate_forest")


@pytest.mark.parametrize("burning", [None, Burning(jnp.asarray([0.4]), 1.0 / 744)], ids=["no fire", "fire"])
def test_som_fluxes_close_the_step_pool_change(burning):
    cfg = _cfg()
    if burning is not None:
        cfg = cfg._replace(carbon=cfg.carbon._replace(fire=FireParams(*(0.05 * (i + 1) for i in range(11)))))
    state = init_multilayer_land_state(1, cfg, T_init=290.0)
    # per-column land params, as the driver passes them
    theta = float(state.theta_soil[0, 0])
    lp = SimpleNamespace(theta_wp=jnp.asarray([0.8 * theta]),
                         theta_fc=jnp.asarray([1.3 * theta]),
                         root_depth=jnp.asarray([0.3]))
    carbon = init_carbon_state((1,), cfg.carbon)
    lat, doy, dt = jnp.asarray([0.8]), jnp.asarray(180.0), 3600.0
    forcing = make_synthetic_lmip_forcing(0.8, 0.0, doy, jnp.asarray(12.0))
    new_state, _resp, carbon_new, surf = step_multilayer_land_with_diagnostics(
        state, forcing, cfg, 1.0, dt, lat=lat, carbon_state=carbon, doy=doy,
        land_params=lp, burning=burning)
    d = multilayer_step_carbon_diagnostics(new_state, forcing, carbon, cfg, lp, lat, doy, dt,
                                           gpp_override=surf.gpp, burning=burning)
    days = dt / 86400.0
    c = cfg.carbon
    got = {k: float((getattr(carbon_new, k) - getattr(carbon, k))[0]) / days
           for k in ("C_som_active", "C_som_slow", "C_som_passive")}
    want = {"C_som_active": d.lit_to_som + d.wood_to_som - d.som_active_loss + d.som_active_fire,
            "C_som_slow": c.f_active_to_slow * d.som_active_loss - d.som_slow_loss,
            "C_som_passive": c.f_slow_to_passive * d.som_slow_loss - d.som_passive_loss}
    assert float(d.som_active_loss[0]) > 0.0
    for k in got:
        np.testing.assert_allclose(got[k], float(want[k][0]), rtol=1e-9, atol=1e-12, err_msg=k)
    # The whole column: what photosynthesis brought minus what respiration and fire took.
    column = lambda s: float((s.C_lab + s.C_fol + s.C_root + s.C_wood + s.C_lit + som_total(s))[0])
    budget = d.gpp - (d.r_auto - d.unmet_npp_deficit) - d.r_het - d.fire
    np.testing.assert_allclose((column(carbon_new) - column(carbon)) / days, float(budget[0]), rtol=1e-8)
    assert float(d.fire[0]) > 1.0 if burning is not None else float(d.fire[0]) == 0.0
