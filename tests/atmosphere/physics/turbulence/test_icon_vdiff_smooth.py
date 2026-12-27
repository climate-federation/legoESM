"""RULE 5 smooth gap and derivative checks on the standalone column API."""
import json

import jax
import jax.numpy as jnp
from jax.test_util import check_grads
import numpy as np
import pytest

from test_icon_vdiff import oracle, vdiff
from vdiff.port.smooth_gaps import GAPS, measure


@pytest.mark.parametrize("name", oracle.CASES)
def test_banked_smooth_gaps(name):
    expected = json.loads(GAPS.read_text())[name]
    actual = measure(name)
    assert actual.keys() == expected.keys()
    for width, fields in actual.items():
        assert fields.keys() == expected[width].keys()
        for key, gap in fields.items():
            np.testing.assert_allclose(gap, expected[width][key], rtol=1e-6, atol=1e-12,
                                       err_msg=f"{name}/{width}/{key}")


def _exchange(column, params, options, cfg):
    ground = column.z_half[-1:]
    return vdiff.atm_exchange_coeff(
        column, column.z_full - ground, column.z_half - ground, params["dt"], cfg,
        **oracle.closure_options(params, options),
    )


def _gradient_probe(width):
    name = {
        "limiter_rel_width": "stable10", "ri_width": "bands47",
        "temperature_width_K": "bands47", "cbl_energy_width": "bands47",
        "cbl_height_width_m": "height47", "presence_width": "bands10",
    }[width]
    bank = oracle.banked(name)
    col, surf, tile, bc, p, o, cfg = oracle.inputs(bank, vdiff.IconVdiffConfig())

    if width == "limiter_rel_width":
        # Centre the cap's relative band on an interior, uncapped stable cell.
        level = 4
        target = bank["interior"][level, 9]

        def probe(x, c):
            return _exchange(col, p, o, c._replace(lmix_max=target + x)).mixlen[level]
    elif width == "ri_width":
        def probe(x, c):
            field = col._replace(temperature=col.temperature.at[4].add(x * 1e-3))
            return _exchange(field, p, o, c).km[4]
    elif width == "temperature_width_K":
        level = np.argmin(np.abs(np.asarray(col.temperature) - vdiff.constants.T_freeze))

        def probe(x, c):
            field = col._replace(temperature=col.temperature.at[level].add(x * 0.01))
            return _exchange(field, p, o, c).kh[level - 1]
    elif width == "cbl_energy_width":
        level = np.argmin(np.abs(np.asarray(bank["heat"][:-1]) - bank["heat"][-1]))

        def probe(x, c):
            field = col._replace(geopotential=col.geopotential.at[level].add(0.1 * x))
            return _exchange(field, p, o, c).cbl_height
    elif width == "cbl_height_width_m":
        level = np.argmin(np.abs(np.asarray(col.z_full[:-1] - col.z_half[-1]) - 0.5 * bank["scalar"][0]))
        cbl_index = np.flatnonzero(bank["heat"][:-1] > bank["heat"][-1])[-1]

        def probe(x, c):
            field = col._replace(geopotential=col.geopotential.at[cbl_index].add(x))
            return _exchange(field, p, o, c).kh[level]
    else:
        solution = jnp.asarray(bank["solution"])
        heat = jnp.asarray(bank["heat"])
        tte, thvar = jnp.asarray(bank["down"][:, 2]), jnp.asarray(bank["down"][:, 3])

        def probe(x, c):
            fractions = tile["fraction"].at[0].add(x * cfg.presence_width)
            return vdiff.vdiff_tendencies(
                col, heat, tte, thvar, solution, p["dt"], tile["km_tile"], fractions,
                bc["ocean_u"], bc["ocean_v"], tile["wstar_tile"], tile["roughness_tile"], c,
                idx_water=0,
            ).roughness_tile[0]
    return probe, cfg


@pytest.mark.parametrize("width", oracle.WIDTHS)
def test_default_switch_gradients(width):
    probe, config = _gradient_probe(width)
    x = jnp.asarray(0.0, dtype=jnp.float64)

    def soft(x):
        return probe(x, config)

    with jax.disable_jit():
        check_grads(soft, (x,), order=1, modes=["fwd", "rev"], eps=1e-5, rtol=2e-4, atol=2e-8)
        smooth = float(jax.grad(soft)(x))
        comparison = float(jax.grad(lambda a: probe(a, config._replace(**{width: 0.0})))(x))
    assert np.isfinite(smooth) and smooth != 0.0
    assert abs(smooth - comparison) > 1e-6 * abs(smooth), (width, smooth, comparison)


def test_neutral_kinetic_partition_gradients():
    cfg = vdiff.IconVdiffConfig()
    tte = jnp.array([0.9, 0.25, 0.65])
    ri = jnp.array([-0.003, 0.0, 0.003])

    def probe(ri):
        return vdiff.vdiff_get_tke(tte, ri, cfg)

    check_grads(probe, (ri,), order=1, modes=["fwd", "rev"], eps=1e-5, rtol=2e-4, atol=2e-8)
    derivative = jax.jacfwd(probe)(ri)
    assert float(derivative[2, 1]) == 0.0
    assert float(derivative[1, 0]) > 0.0
    assert float(derivative[3, 2]) < 0.0


def test_no_dry_cbl_crossing_is_finite_and_inactive():
    bank = oracle.banked("stable10")
    col, _, _, _, p, o, cfg = oracle.inputs(bank, vdiff.IconVdiffConfig())
    # This is outside the defined Fortran interpolation domain. Set the dry
    # static energy below the bottom value at every interior level.
    bottom_heat = bank["heat"][-1]
    geof = (bottom_heat - jnp.linspace(200.0, 0.0, col.mass.shape[-1])
            - col.temperature * vdiff.constants.c_pd)
    for config in (cfg, vdiff.ICON_VDIFF_HARD_LIMIT):
        exchange = _exchange(col._replace(geopotential=geof), p, o, config)
        assert float(exchange.cbl_height) == 0.0
        assert np.isfinite(exchange.km).all()


def test_zero_drag_roughness_limit():
    bank = oracle.banked("extended10")
    col, _, tile, bc, params, _, cfg = oracle.inputs(bank, vdiff.IconVdiffConfig())
    heat = jnp.asarray(bank["heat"])
    tte, thvar = jnp.asarray(bank["down"][:, 2]), jnp.asarray(bank["down"][:, 3])
    solution = jnp.asarray(bank["solution"])

    def roughness(drag):
        exchange = jnp.concatenate((drag[None], tile["km_tile"][1:]))
        return vdiff.vdiff_tendencies(
            col, heat, tte, thvar, solution, params["dt"], exchange, tile["fraction"],
            bc["ocean_u"], bc["ocean_v"], tile["wstar_tile"], tile["roughness_tile"], cfg,
            idx_water=0,
        ).roughness_tile[0]

    zero, small = jnp.asarray(0.0), jnp.asarray(1e-8)
    value, slope = jax.value_and_grad(roughness)(zero)
    np.testing.assert_allclose(slope, jax.grad(roughness)(small), rtol=1e-12)
    np.testing.assert_allclose(roughness(small), value + slope * small, rtol=1e-12)


def test_jitted_column_reverse_mode():
    bank = oracle.banked("bands10")
    col, sfc, tile, bc, params, flags, cfg = oracle.inputs(bank, vdiff.IconVdiffConfig())

    def loss(u, temperature):
        outputs = oracle.stages(col._replace(u=u, temperature=temperature), sfc, tile, bc, params, flags, cfg)
        return jnp.sum(outputs["tendency"][:, :2]**2) + outputs["diagnostics"][0]

    gradients = jax.jit(jax.grad(loss, argnums=(0, 1)))(col.u, col.temperature)
    for gradient in gradients:
        assert np.isfinite(gradient).all()
        assert np.any(gradient != 0.0)
