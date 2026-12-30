"""CLM5's water table above bedrock and its lateral drainage (legoesm.land.water_table)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm.land.soil_grid import CLM5_SOIL_LAYERS, SoilGridConfig, above_bedrock, make_soil_grid
from legoesm.land.soil_hydraulics import SoilHydraulicsConfig
from legoesm.land.water_table import bedrock_layers, lateral_drainage, water_table_depth

GRID = make_soil_grid(SoilGridConfig(layers="clm5"))
ZI, Z, DZ = (np.asarray(x) for x in (GRID.z_interface, GRID.z_node, GRID.dz))
DT = 1800.0


def _case(seed=0, ncol=400):
    rng = np.random.default_rng(seed)
    soil = SoilHydraulicsConfig(
        retention_curve="clapp_hornberger", theta_r=0.0, theta_sat=jnp.asarray(rng.uniform(0.35, 0.6, (ncol, 25))),
        psi_sat=jnp.asarray(-rng.uniform(0.05, 0.6, (ncol, 25))), b_ch=jnp.asarray(rng.uniform(3.0, 12.0, (ncol, 25))),
        K_sat=1e-6)
    rock = bedrock_layers(rng.uniform(0.35, 20.0, ncol), GRID.z_interface)
    start = rng.uniform(0.0, 1.2, (ncol, 1))
    filled = np.clip(start + np.cumsum(rng.normal(0.02, 0.12, (ncol, 25)), 1), 0.05, 1.0)
    frozen = np.clip(rng.uniform(-1.0, 1.0, (ncol, 1)) * np.exp(-Z), 0.0, 0.9)
    ice = jnp.asarray(filled * frozen) * soil.theta_sat
    return soil, rock, jnp.asarray(filled) * soil.theta_sat - ice, ice, jnp.asarray(rng.uniform(0.0, 12.0, ncol))


def _clm5(liquid, ice, pores, psi, b, last, slope):
    """ThetaBasedWaterTable and the drainage part of LateralFlowPowerLaw, line by line, one column;
    1-based layers as there.  Returns the depth of the table and the water [mm] of each layer."""
    s = np.r_[0.0, (liquid + ice) / pores]
    z, zi = np.r_[0.0, Z], ZI
    k_zwt, sat = last, True
    for k in range(last, 0, -1):
        if s[k] <= 0.9:
            k_zwt, sat = k, False
            break
    if sat:
        k_zwt = 1
    if k_zwt == 1:
        zwt = zi[1]
    elif k_zwt < last:
        m = (z[k_zwt + 1] - z[k_zwt]) / (s[k_zwt + 1] - s[k_zwt])
        zwt = max(0.0, m * 0.9 + z[k_zwt + 1] - m * s[k_zwt + 1])
    else:
        zwt = zi[last]
    table, n = zwt, CLM5_SOIL_LAYERS
    jwt = next((j - 1 for j in range(1, n + 1) if zwt <= zi[j]), n)
    share = np.r_[0.0, np.where(np.arange(1, 26) <= last, np.minimum(1.0, ice / pores), 0.0)]
    top = max(jwt, 1)
    mean = sum(share[j] * DZ[j - 1] for j in range(top, n + 1)) / sum(DZ[j - 1] for j in range(top, n + 1))
    flow = 10.0 ** (-6.0 * mean) * 0.001 * np.tan(np.pi / 180.0 * max(slope, 0.2)) * (zi[last] - zwt)     # mm/s
    left, taken = -flow * DT, np.zeros(25)
    for j in range(jwt + 1, last + 1):
        s_y = max(pores[j - 1] * (1.0 - (1.0 + zwt / -psi[j - 1]) ** (-1.0 / b[j - 1])), 0.02)
        layer = min(max(left, -(s_y * (zi[j] - zwt) * 1e3)), 0.0)
        taken[j - 1] = -layer
        left -= layer
        if left >= 0.0:
            break
        zwt = zi[j]
    return table, taken


def _both(case, smoothing):
    soil, rock, liquid, ice, slope = case
    out, table = lateral_drainage(liquid, ice, rock, soil, GRID, slope, 6.0, DT, smoothing)
    hand = [_clm5(*(np.asarray(x)[c] for x in (liquid, ice, soil.theta_sat, soil.psi_sat, soil.b_ch)),
                  int((~np.asarray(rock)[c]).sum()), float(slope[c])) for c in range(len(slope))]
    return np.asarray(out) * DZ * DT * 1e3, np.asarray(table), np.stack([h[1] for h in hand]), np.array([h[0] for h in hand])


def test_column_is_clm5s():
    np.testing.assert_allclose(ZI[[1, 4, 8, 13, 20, 25]], [0.02, 0.20, 0.92, 2.72, 8.60, 49.556], atol=1e-3)
    assert GRID.n_layers == 25
    rock = np.asarray(bedrock_layers(np.array([0.1, 0.45, 1.0, 8.6, 50.0]), GRID.z_interface))
    np.testing.assert_array_equal((~rock).sum(1), [20, 6, 9, 20, 20])     # layers with soil
    with pytest.raises(ValueError, match="unknown SoilGridConfig.layers"):
        make_soil_grid(SoilGridConfig(layers="clm4"))


def test_hard_limit_is_clm5s():
    """400 columns, water tables from the top to bedrock, a third of them frozen on top."""
    case = _case()
    ours, table, theirs, theirs_table = _both(case, 0.0)
    np.testing.assert_allclose(table, theirs_table, atol=1e-12)
    liquid = np.asarray(case[2]) * DZ * 1e3
    room = (theirs <= 0.02 * liquid).all(1)              # columns whose layers have the water: no borrowing
    assert room.mean() > 0.8 and (theirs.sum(1) > 0.01).mean() > 0.3
    np.testing.assert_allclose(ours[room], theirs[room], atol=1e-10)


def test_roots_stay_above_bedrock():
    rock = bedrock_layers(np.array([0.5, 3.0, 50.0]), GRID.z_interface)
    even = jnp.full((3, 25), 0.04)
    out = np.asarray(above_bedrock(even, rock))
    np.testing.assert_allclose(out.sum(1), 1.0, rtol=1e-14)
    assert (out[np.asarray(rock)] == 0.0).all()
    np.testing.assert_allclose(out[0, :7], 1.0 / 7.0, rtol=1e-14)
    assert above_bedrock(even, None) is even


def test_smooth_default_takes_no_more_than_there_is_and_has_derivatives():
    soil, rock, liquid, ice, slope = _case(1)
    out, table = lateral_drainage(liquid, ice, rock, soil, GRID, slope, 6.0, DT, 0.1)
    assert (out >= -1e-20).all() and (out * DT <= liquid).all() and (out[rock] == 0.0).all()
    hard = _both((soil, rock, liquid, ice, slope), 0.0)
    gap = np.asarray((out * DZ * DT * 1e3).sum(1)) - hard[0].sum(1)
    print("GAP", repr(gap[:24].tolist()), np.abs(gap).max(), np.abs(gap).mean(), hard[0].sum(1).mean(), np.abs(np.asarray(table) - hard[1]).max(), np.sort(np.abs(np.asarray(table) - hard[1]))[-8:])
    f = lambda x: lateral_drainage(x, ice, rock, soil, GRID, slope, 6.0, DT, 0.1)[0].sum(1) * 1e6  # noqa: E731
    slopes = jax.jacrev(lambda x: f(x).sum())(liquid)
    drains = hard[2].sum(1) > 1e-6
    assert jnp.isfinite(slopes).all() and drains.mean() > 0.3 and (jnp.abs(slopes).max(1) > 0.0)[drains].mean() > 0.6
    pick = lambda x: jax.tree.map(lambda v: v[:6] if jnp.ndim(v) else v, x)                       # noqa: E731
    s6 = pick(soil)
    check_grads(lambda x: lateral_drainage(x, ice[:6], rock[:6], s6, GRID, slope[:6], 6.0, DT, 0.1)[0] * 1e8,
                (liquid[:6],), order=1, modes=("rev",), eps=1e-7, rtol=1e-3)
