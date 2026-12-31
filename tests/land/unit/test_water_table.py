"""CLM5's water table above bedrock and its lateral drainage (legoesm.land.water_table)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm.land.richards import RichardsConfig, dry_floor, solve_richards
from legoesm.land.soil_grid import CLM5_GRID, CLM5_SOIL_LAYERS, SoilGridConfig, above_bedrock, make_soil_grid
from legoesm.land.soil_hydraulics import (
    SoilHydraulicsConfig, hydraulics_beside_ice, least_liquid, psi_from_theta, theta_from_psi)
from legoesm.land.water_table import bedrock_layers, lateral_drainage, refuse_water_in_rock

GRID = make_soil_grid(CLM5_GRID)
ZI, Z, DZ = (np.asarray(x) for x in (GRID.z_interface, GRID.z_node, GRID.dz))
DT = 1800.0
# Where the smooth default (0.1) drains more or less than CLM5's hard switches, of 400 columns [mm
# in a step of 1800 s; the mean drainage is 0.45]
_GAP_COLUMNS = np.array([3, 19, 20, 22, 24, 26, 33, 83, 98, 102, 114, 122, 139, 159, 170, 199, 209, 337, 358, 385, 388])
_GAP_MM = np.array([
    2.7835311e-07, 0.00287668361, 0.000863797088, 0.000213212496, -0.00204029003, 9.96142433e-05, 0.0955613741,
    -0.0139996915, 0.000130240893, 0.000157467676, 0.000729109626, -0.0274784326, 4.25147771e-05, 0.164648059,
    -0.0176161124, -0.000256192824, 0.00503205386, -0.0146819321, -0.00105671853, 1.33644207e-07, 0.00321836852])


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
    with pytest.raises(ValueError, match="use CLM5_GRID"):
        make_soil_grid(SoilGridConfig(layers="clm5"))
    with pytest.raises(ValueError, match="unknown SoilGridConfig.layers"):
        make_soil_grid(SoilGridConfig(layers="clm4"))


def test_hard_limit_is_clm5s():
    """400 columns, water tables from the top to bedrock, a third of them frozen on top."""
    case = _case()
    ours, table, theirs, theirs_table = _both(case, 0.0)
    np.testing.assert_allclose(table, theirs_table, atol=1e-12)
    can_give = 0.5 * np.maximum(np.asarray(case[2] - least_liquid(case[0])), 0.0) * DZ * 1e3
    room = (theirs <= can_give).all(1)              # columns whose layers have the water: no borrowing
    assert room.mean() > 0.8 and (theirs.sum(1) > 0.01).mean() > 0.3
    np.testing.assert_allclose(ours[room], theirs[room], atol=1e-10)
    # where a layer lacks the water CLM5 borrows from below: other layers give it, the total is the same
    assert 0 < (~room).sum() < 40
    np.testing.assert_allclose(ours.sum(1), theirs.sum(1), rtol=0, atol=1e-10)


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
    gap = np.asarray((out * DZ * DT * 1e3).sum(1)) - hard[0].sum(1)                     # mm in the step
    np.testing.assert_allclose(gap[_GAP_COLUMNS], _GAP_MM, rtol=1e-6, atol=1e-12)
    assert np.abs(np.delete(gap, _GAP_COLUMNS)).max() < 1e-12
    f = lambda x: lateral_drainage(x, ice, rock, soil, GRID, slope, 6.0, DT, 0.1)[0].sum(1) * 1e6  # noqa: E731
    slopes = jax.jacrev(lambda x: f(x).sum())(liquid)
    drains = hard[2].sum(1) > 1e-6
    assert jnp.isfinite(slopes).all() and drains.mean() > 0.3 and (jnp.abs(slopes).max(1) > 0.0)[drains].mean() > 0.6
    pick = lambda x: jax.tree.map(lambda v: v[:6] if jnp.ndim(v) else v, x)                       # noqa: E731
    s6 = pick(soil)
    check_grads(lambda x: lateral_drainage(x, ice[:6], rock[:6], s6, GRID, slope[:6], 6.0, DT, 0.1)[0] * 1e8,
                (liquid[:6],), order=1, modes=("rev",), eps=1e-7, rtol=1e-3)


def _step(liquid, ice, soil, rock, slope, rain, roots, within):
    """One water step on CLM5's column: drainage drawn within the solve (as the land step does), or
    taken out before it."""
    out, _ = lateral_drainage(liquid, ice, rock, soil, GRID, slope, 6.0, DT, 0.1, roots)
    start = liquid if within else liquid - out * DT
    log_k = jnp.where(rock, -600.0, -6.0 * np.log(10.0) * jnp.minimum(ice / soil.theta_sat, 1.0))
    new = solve_richards(psi_from_theta(start, hydraulics_beside_ice(soil, ice, 0.1)), start, GRID, soil,
                         RichardsConfig(interface_conductivity="mean_wetness", bottom_bc="zero_flux", pond_max=jnp.inf),
                         rain, roots + (out if within else 0.0), DT, surface_water=jnp.zeros_like(rain),
                         log_impedance=log_k, ice_volume=ice)
    return new, out


def test_drawing_within_the_solve_is_draining_before_it():
    """Ten days, no ice, 2 mm/d of rain, roots in the upper metre: total drainage and the water of
    every layer against the split form, CLM5's order."""
    soil, rock, liquid, _, slope = _case(2, 40)
    soil = soil._replace(K_sat=jnp.full((40, 25), 3e-6))
    roots = jnp.where(GRID.z_node < 1.0, 1.5e-3 / 86400.0, 0.0) / jnp.sum(jnp.where(GRID.z_node < 1.0, GRID.dz, 0.0)) * jnp.ones((40, 25))
    none, rain = jnp.zeros_like(liquid), jnp.full(40, 2e-3 / 86400.0)

    def run(within):
        def one(theta, _):
            new, out = _step(theta, none, soil, rock, slope, rain, roots, within)
            return new.theta_new, jnp.sum(out * GRID.dz, 1) * DT
        return jax.lax.scan(one, liquid, None, length=480)
    (ours, gone), (split, left) = (jax.jit(run, static_argnums=0)(w) for w in (True, False))
    gone, left = np.asarray(gone.sum(0)) * 1e3, np.asarray(left.sum(0)) * 1e3                       # mm
    assert left.mean() > 100.0
    np.testing.assert_allclose(gone, left, atol=1e-3)
    assert (jnp.abs(ours - split) * GRID.dz).sum(1).max() * 1e3 < 5e-3


def test_drainage_leaves_hard_frozen_soil_its_last_liquid():
    """Full of ice, liquid just above what cannot freeze, steep ground, roots that draw or not: the
    solver refills nothing on account of the drainage, and what is reported as runoff left the soil."""
    soil, rock, _, _, _ = _case(3, 30)
    least = least_liquid(soil)
    for above in (1e-6, 1e-3):
        liquid = jnp.where(rock, theta_from_psi(jnp.asarray(-1e6), soil), least + above)
        ice = jnp.where(rock, 0.0, soil.theta_sat - liquid)
        for pull in (0.0, 0.7 * above / DT):           # roots take 70 % of what there is: 15 % is left to drain
            roots = jnp.where(rock, 0.0, pull)
            new, out = _step(liquid, ice, soil, rock, jnp.full(30, 60.0), jnp.zeros(30), roots, True)
            bare, _ = _step(liquid, ice, soil, rock, jnp.full(30, 60.0), jnp.zeros(30), roots, False)
            lost = jnp.sum((liquid - new.theta_new) * GRID.dz, 1) - new.surface_water
            assert (new.refill <= bare.refill).all() and (jnp.sum(out * GRID.dz, 1) > 0.0).any()
            np.testing.assert_allclose(lost, DT * jnp.sum((out + roots) * GRID.dz, 1), rtol=0, atol=1e-15)


@pytest.mark.parametrize("rain_mm, wet", [(5.0, 1.0), (0.05, 0.0)], ids=["heavy rain", "drizzle on dust"])
def test_a_step_that_does_not_settle_leaves_rock_alone(rain_mm, wet):
    """Too few rounds: what the solve lost goes to the soil or the ground, what it created or took too
    much from the ground comes from the soil; without the mask rock (here half full) gains or loses.
    The water adds up either way."""
    soil, rock, liquid, ice, _ = _case(5, 200)
    assert not rock[:, :5].any()                                          # no column is all rock
    soil = soil._replace(theta_sat=jnp.where(rock, 0.02, soil.theta_sat), b_ch=jnp.where(rock, 1.0, soil.b_ch))
    dry = dry_floor(soil)[1]
    start = jnp.where(rock, 0.01, jnp.clip(wet * (liquid + ice), dry, 0.98 * soil.theta_sat))
    rain, none = jnp.full(200, 1e-3 * rain_mm / DT), jnp.zeros_like(start)
    change = {}
    for name, mask in (("without", None), ("with", rock)):
        for rounds in (1, 2, 4) if wet else (1, 2):                       # drizzle settles in 4
            new = solve_richards(psi_from_theta(start, soil), start, GRID, soil, RichardsConfig(
                interface_conductivity="mean_wetness", bottom_bc="zero_flux", pond_max=jnp.inf, max_iter=rounds),
                rain, none, DT, surface_water=jnp.zeros(200), log_impedance=jnp.where(rock, -600.0, 0.0), rock=mask)
            stored = jnp.sum((new.theta_new - start) * GRID.dz, 1) + new.surface_water
            np.testing.assert_allclose(stored, rain * DT + new.water_created + new.refill, rtol=0, atol=1e-13)
            assert not new.converged.all(), (name, rounds)
            gain = jnp.where(rock, new.theta_new - start, 0.0) * GRID.dz
            gain = jnp.abs(gain) if mask is not None else gain if wet else -gain
            change[name] = max(change.get(name, 0.0), float(gain.max()))
    assert change["with"] == 0.0 and change["without"] > 1e-12, change


def test_a_start_file_with_water_in_the_rock_is_refused():
    rock = bedrock_layers(np.array([1.0, 1.0, 0.0]), GRID.z_interface)
    floor = np.full(rock.shape, 1e-6)
    dry = np.where(rock, floor, 0.3)
    refuse_water_in_rock(dry, rock, floor, GRID.dz, np.array([True] * 3), "f")
    wet = np.where(np.arange(3)[:, None] == 1, 0.3, dry)
    refuse_water_in_rock(wet, rock, floor, GRID.dz, np.array([True, False, True]), "f")          # sea
    with pytest.raises(ValueError, match="bedrock of 1 land columns"):
        refuse_water_in_rock(wet, rock, floor, GRID.dz, np.array([True] * 3), "f")
