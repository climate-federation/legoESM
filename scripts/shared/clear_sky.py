"""RFMIP clear-sky comparison inputs."""
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.atmosphere.physics.radiation.config import RRTMGPConfig
from legoesm.atmosphere.physics.radiation.ecrad_ifs import ecrad, gas_optics as go
from legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp import RRTMGP

_FIX = Path(__file__).resolve().parents[2] / "tests/atmosphere" / "oracle_fixtures" / "rrtmgp_rte_clear.npz"


def clear_sky_inputs():
    """ecRad's and the RRTMGP solve's arguments for the RFMIP columns, and the latter's result."""
    z = np.load(_FIX)
    ghg = json.loads(str(z["ghg"]))
    a = lambda k: jnp.asarray(z[k])  # noqa: E731
    ph, t, q, o3 = a("p_half"), a("T"), a("q"), a("o3")
    pf = 0.5 * (ph[:, 1:] + ph[:, :-1])
    th = jnp.concatenate([t[:, :1], 0.5 * (t[:, 1:] + t[:, :-1]), a("tsfc")[:, None]], axis=1)
    tf = 0.5 * (th[:, 1:] + th[:, :-1])
    cfg = RRTMGPConfig(S_0=float(z["s0"]), include_clouds=False, overhead_layer=False,
                       gpoint_batch_size=0, gpoint_checkpoint=False, use_optimal_angle=False,
                       use_scan=True, co2_ppmv=ghg["co2"] * 1e6, ch4_ppbv=ghg["ch4"] * 1e9,
                       n2o_ppbv=ghg["n2o"] * 1e9)
    ref = RRTMGP.from_legoesm_config(cfg).solve_columns(
        T=tf, p_full=pf, p_half=ph, sfc_temperature=a("tsfc"), q_v=q, cos_zenith=a("mu0"),
        sfc_albedo=a("alb"), sfc_emissivity=a("emis"), o3_vmr=o3, ghg_vmr_override=ghg)
    gas = jnp.zeros(q.shape + (12,))
    h2o_vmr = q / (1.0 - q) * (constants.M_dry / constants.M_h2o)
    for name, i, value in (("h2o", go.IH2O, h2o_vmr), ("o3", go.IO3, o3), ("co2", go.ICO2, ghg["co2"]),
                           ("n2o", go.IN2O, ghg["n2o"]), ("ch4", go.ICH4, ghg["ch4"])):
        gas = gas.at[..., i].set(value * go._MOLAR_MASS[name][1] / go._AIR_MOLAR_MASS)
    ncol, nlev = q.shape
    zero = jnp.zeros_like(q)
    ulw, usw = ecrad.draw_uniforms(jnp.arange(ncol), nlev)
    args = dict(
        pressure_hl=ph, temperature_hl=th, gas_mmr=gas, skin_temperature=a("tsfc"), cos_sza=a("mu0"),
        solar_irradiance=float(z["s0"]), sw_albedo=jnp.tile(a("alb")[:, None], (1, 6)),
        sw_albedo_direct=jnp.tile(a("alb")[:, None], (1, 6)),
        lw_emissivity=jnp.tile(a("emis")[:, None], (1, 2)), cloud_fraction=zero, q_liquid=zero,
        q_ice=zero, re_liquid=zero + 1e-5, re_ice=zero + 4e-5,
        overlap_param=jnp.ones((ncol, nlev - 1)), fractional_std=zero,
        uniforms_lw=ulw, uniforms_sw=usw, sharpness=np.inf)
    return args, ref
