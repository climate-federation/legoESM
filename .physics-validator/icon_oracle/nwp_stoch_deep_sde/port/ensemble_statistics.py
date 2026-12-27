"""What the smooth default of the stochastic deep convection port does to the ensemble, against ICON's hard form.

    JAX_ENABLE_X64=1 python ensemble_statistics.py draw        one Poisson count over 400000 equally spaced uniform numbers
    JAX_ENABLE_X64=1 python ensemble_statistics.py step        one step, averaged over the two numbers that decide the counts
    JAX_ENABLE_X64=1 python ensemble_statistics.py loop AREA   state fed back, 4000 cells of AREA m2, bulk flux 0.02 kg/m2/s
    JAX_ENABLE_X64=1 python ensemble_statistics.py path        derivative of the ensemble mean through 40 steps

``step`` compares with ICON's expected value: the sum of the hard form over all pairs of counts below 80 with their Poisson
probabilities, and its derivative with respect to the bulk flux.  In ``loop`` every arm gets the same random numbers.
``path``: 4000 cells start without clouds; derivative of their mean state after 40 steps with respect to the constant bulk flux, for
the default by jax.jvp through all steps, for ICON as the difference quotient between two bulk fluxes with the same random numbers.
The numbers quoted in RULES.md and in the docstring of the port come from this script.
"""
import math
import sys

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics.convection import icon_stoch_deep as sd

HARD = sd.ICON_NWP_STOCH_DEEP_SDE_HARD_LIMIT
ARMS = {"ICON": HARD, "default": {}, "count_width alone": {**HARD, "count_width": 1.0}, "count_width .1": {"count_width": 0.1},
        "count_width .01": {"count_width": 0.01}}
DT, N_U = 600.0, 626
CELLS, STEPS, SPIN = 4000, 1000, 200
GRID, COUNTS = 1000, 80


def draw():
    n = 400_000
    u = (jnp.arange(n) + 0.5) / n
    for mean in (0.01, 0.1, 0.5, 1.0, 3.0, 10.0, 100.0, 1000.0):
        hard = sd.icon_poisson(jnp.full(n, mean), u)
        print(f"DRAW mean {mean:7.2f} ICON: average/mean {float(hard.mean()) / mean:.6f}, variance/mean {float(hard.var()) / mean:.4f}")
        for width in (1.0, 0.1, 0.01):
            c, dc = jax.jvp(lambda m, w=width: sd.icon_poisson(m, u, w), (jnp.full(n, mean),), (jnp.ones(n),))
            print(f"DRAW mean {mean:7.2f} width {width:4.2f}: average/mean {float(c.mean()) / mean:.6f}, variance/mean {float(c.var()) / mean:.4f}; "
                  f"derivative: average {float(dc.mean()):.4f}, rms {float(jnp.sqrt((dc**2).mean())):.3f}, smallest {float(dc.min()):.1e}, "
                  f"0 in {float((dc == 0).mean()):.3f} of the draws; count minus ICON's: rms {float(jnp.sqrt(((c - hard)**2).mean())):.4f}, "
                  f"largest {float(jnp.abs(c - hard).max()):.3f}", flush=True)


def loop(area):
    bulk, key = 0.02, jax.random.PRNGKey(3)
    n0 = bulk * area / sd.IconStochDeepConfig().mean_cloud_mass_flux

    def run(config):
        def step(carry, i):
            number, flux, total = carry
            u = jax.random.uniform(jax.random.fold_in(key, i), (CELLS, N_U), jnp.float64)
            o = sd.icon_deep_stoch_sde(bulk, 1, area, number, flux, u, DT, config)
            n, f = o.cloud_number * area / n0, o.mass_flux / bulk
            now = jnp.stack([n.mean(), (n**2).mean(), f.mean(), (f**2).mean(), (n * n0 <= 0.9).mean()])
            return (o.cloud_number, o.cloud_mass_flux, total + jnp.where(i >= SPIN, now, 0.0)), None
        zero = jnp.zeros(CELLS)
        return jax.lax.scan(step, (zero, zero, jnp.zeros(5)), jnp.arange(STEPS))[0][2] / (STEPS - SPIN)

    for name, widths in ARMS.items():
        n, n2, f, f2, few = np.asarray(jax.jit(lambda c=sd.IconStochDeepConfig(**widths): run(c))())
        print(f"LOOP {n0:6.2f} expected clouds, {name:17s}: clouds {n:.4f} of it, std {math.sqrt(n2 - n * n):.4f}; flux {f:.4f} of the bulk flux, "
              f"std {math.sqrt(f2 - f * f):.4f}; at most 0.9 clouds in {few:.4f} of the cells", flush=True)


def expected_step(area, clouds, flux, u):
    """``f(bulk flux)``: ICON's expected value of STEP_OUTPUTS over the two numbers that decide the counts."""
    b, d = np.repeat(np.arange(COUNTS), COUNTS), np.tile(np.arange(COUNTS), COUNTS)
    log_factorial = jnp.array([math.lgamma(k + 1.0) for k in range(COUNTS)])
    config, icon_poisson = sd.IconStochDeepConfig(**HARD), sd.icon_poisson

    def f(bulk):
        one = sd.icon_deep_stoch_sde(bulk, 1, area, clouds / area, flux, u, DT, config)
        sd.icon_poisson = lambda mean, x, width=0.0: jnp.where(x == u[0], b, d).astype(float)       # every pair of counts
        try:
            o = sd.icon_deep_stoch_sde(jnp.full(b.size, bulk), 1, area, clouds / area, flux, jnp.broadcast_to(u, (b.size, u.size)), DT, config)
        finally:
            sd.icon_poisson = icon_poisson
        p = 1.0
        for mean, k in ((one.birth_mean, b), (one.death_mean, d)):
            p = p * jnp.exp(k * jnp.log(mean) - mean - log_factorial[k])
        return (step_outputs(o, area) * p).sum(axis=1)
    return f


STEP_OUTPUTS = ("clouds", "flux", "flux born", "flux died", "births", "deaths")


def step_outputs(o, area):
    return jnp.stack([o.cloud_number * area, o.mass_flux, o.mass_flux_born, o.mass_flux_died, o.births, o.deaths])


def averaged_step(area, clouds, flux, u, widths, grid=GRID):
    """``f(bulk flux)``: the average over a grid of the two numbers."""
    g = (jnp.arange(grid) + 0.5) / grid
    ub, ud = (x.ravel() for x in jnp.meshgrid(g, g))
    u = jnp.broadcast_to(u, (grid * grid, u.size)).at[:, 0].set(ub).at[:, 49].set(ud)
    config = sd.IconStochDeepConfig(**widths)
    return lambda bulk: step_outputs(sd.icon_deep_stoch_sde(bulk, 1, area, clouds / area, flux, u, DT, config), area).mean(axis=1)


def step():
    u = jax.random.uniform(jax.random.PRNGKey(5), (N_U,), jnp.float64)
    print("STEP " + ", ".join(STEP_OUTPUTS))
    for area, clouds, flux, bulk in ((4.0e8, 0.0, 0.0, 0.02), (4.0e8, 1.0, 0.06, 0.02), (4.0e8, 2.0, 0.09, 0.05), (2.5e9, 4.0, 0.03, 0.03),
                                     (1.0e10, 25.0, 0.05, 0.05)):
        print(f"STEP area {area:.1e} m2, {clouds} clouds, flux {flux}, bulk flux {bulk} kg/m2/s")
        fs = {"ICON expected": expected_step(area, clouds, flux, u),
              **{k: averaged_step(area, clouds, flux, u, ARMS[k]) for k in ("default", "count_width alone", "count_width .1")}}
        for name, f in fs.items():
            v, dv = jax.jvp(f, (bulk,), (1.0,))
            print(f"STEP   {name:17s} " + " ".join(f"{x:.6f}" for x in np.asarray(v)) + " | d/d bulk " + " ".join(f"{x:.5f}" for x in np.asarray(dv)), flush=True)


def path(steps=40, seeds=6):
    def state(bulk, area, config, key):
        def step(c, i):
            u = jax.random.uniform(jax.random.fold_in(key, i), (CELLS, N_U), jnp.float64)
            return sd.icon_deep_stoch_sde(bulk, 1, area, *c, u, DT, config)[:2], None
        number, flux = jax.lax.scan(step, (jnp.zeros(CELLS),) * 2, jnp.arange(steps))[0]
        return jnp.stack([number.mean() * area, flux.mean()])

    hard, keys = sd.IconStochDeepConfig(**HARD), jax.random.split(jax.random.PRNGKey(7), seeds)
    for area in (4.0e8, 2.5e9):
        at = jax.jit(lambda b, k, a=area: state(b, a, hard, k))
        slope = jax.jit(lambda k, a=area: jax.jvp(lambda b: state(b, a, sd.IconStochDeepConfig(), k), (0.02,), (1.0,))[1])
        for name, x in (("default", [slope(k) for k in keys]), ("ICON", [(at(0.03, k) - at(0.01, k)) / 0.02 for k in keys])):
            x = np.array(x)
            mean, err = x.mean(axis=0), x.std(axis=0, ddof=1) / math.sqrt(seeds)
            print(f"PATH area {area:.1e} m2, {name:7s}: d clouds / d bulk {mean[0]:.2f} +- {err[0]:.2f}, d flux / d bulk {mean[1]:.4f} +- {err[1]:.4f}", flush=True)


if __name__ == "__main__":
    assert jax.config.jax_enable_x64, "run with JAX_ENABLE_X64=1"
    dict(draw=draw, step=step, path=path, loop=lambda: loop(float(sys.argv[2])))[sys.argv[1]]()
