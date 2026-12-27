"""What the smooth default of the stochastic shallow convection port does to the ensemble, against ICON's hard form.

    JAX_ENABLE_X64=1 python ensemble_statistics.py step        one step, averaged over the numbers that decide the counts
    JAX_ENABLE_X64=1 python ensemble_statistics.py loop AREA   state fed back, 4000 cells of AREA m2, bulk flux 0.05 kg/m2/s
    JAX_ENABLE_X64=1 python ensemble_statistics.py path AREA   derivative of the fed-back state with respect to that bulk flux

``step`` compares with ICON's expected value: the sum of the hard form over all sets of four counts below 14 with their Poisson
probabilities, and its derivative with respect to the bulk flux; the average is taken over 400000 points of a lattice.  In a spin-up
the four counts are the first clouds and the births (no cloud dies in that step).  In ``loop`` every arm gets the same random
numbers.  ``path``: ``jax.jvp`` through all steps, 4000 cells x 8 keys; for ICON the quotient of two ensembles with 0.9 and 1.1 of the
bulk flux.  (What one smooth count does: ``ensemble_statistics.py draw`` of nwp_stoch_deep_sde.)  "ICON" is everywhere the port's hard
form with XLA's own functions, not a run of the Fortran.  The numbers quoted in RULES.md and in the docstring of the port come from
this script.
"""
import math
import sys

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics.convection import icon_stoch_shallow as ss

HARD = ss.ICON_NWP_STOCH_SHALLOW_SDE_HARD_LIMIT
ARMS = {"ICON": HARD, "default": {}, "count_width alone": {**HARD, "count_width": ss.IconStochShallowConfig().count_width},
        **{f"count_width {w}": {"count_width": w} for w in (0.5, 0.3, 0.1)}}
SURFACE = dict(sensible_heat_flux=-20.0, latent_heat_flux=-150.0, temperature=295.0, geopotential_base=9.0e3, mse_excess=1.0e4)
DT, N_U = 300.0, 400
CELLS, STEPS, SPIN = 4000, 1000, 200
POINTS, BLOCKS, COUNTS = 100_000, 4, 14
DECIDE = {False: (1, 50, 100, 150), True: (200, 201, 1, 100)}                    # rn_u(k) of the four counts of ``step``


def scheme(bulk, area, clouds, flux, u, config, spinup=False):
    """``clouds``, ``flux``: [2, cell], clouds per cell and flux in kg/m2/s."""
    return ss.icon_shallow_stoch_sde(bulk, 2, area, *SURFACE.values(), clouds / area, flux, u, DT, config, spinup=spinup)


def mean_flux_per_cloud():
    """kg/s, active and passive (:181-206)."""
    c = ss.IconStochShallowConfig()
    o = scheme(0.05, 1.0e6, jnp.zeros((2, 1)), jnp.zeros((2, 1)), jnp.full((1, N_U), 0.5), c)
    return o.born_scale * math.gamma(1.0 + 1.0 / c.weibull_shape)


def loop(area):
    bulk, key, config = 0.05, jax.random.PRNGKey(3), ss.IconStochShallowConfig()
    share = jnp.array([[config.active_fraction], [1.0 - config.active_fraction]])
    n0 = share * bulk * area / mean_flux_per_cloud()

    def run(config):
        def step(carry, i):
            clouds, flux, total = carry
            u = jax.random.uniform(jax.random.fold_in(key, i), (CELLS, N_U), jnp.float64)
            o = scheme(bulk, area, clouds, flux, u, config)
            n, f, ft = o.cloud_number * area, o.cloud_mass_flux / (share * bulk), o.mass_flux / bulk
            now = jnp.stack([*(n / n0).mean(1), *((n / n0)**2).mean(1), *f.mean(1), ft.mean(), (ft**2).mean(), (n <= 0.9).mean()])
            return (n, o.cloud_mass_flux, total + jnp.where(i >= SPIN, now, 0.0)), None
        zero = jnp.zeros((2, CELLS))
        return jax.lax.scan(step, (zero, zero, jnp.zeros(9)), jnp.arange(STEPS))[0][2] / (STEPS - SPIN)

    for name, widths in ARMS.items():
        na, np_, na2, np2, fa, fp, f, f2, few = np.asarray(jax.jit(lambda c=config._replace(**widths): run(c))())
        print(f"LOOP {float(n0[0, 0]):5.2f} active, {float(n0[1, 0]):5.2f} passive clouds expected, {name:17s}: active clouds {na:.4f} of it, std "
              f"{math.sqrt(na2 - na * na):.4f}; passive {np_:.4f}, std {math.sqrt(np2 - np_ * np_):.4f}; flux active {fa:.4f}, passive {fp:.4f} of "
              f"their shares, together {f:.4f} of the bulk flux, std {math.sqrt(f2 - f * f):.4f}; no cloud of a kind in {few:.4f}", flush=True)


def fed_back(ln_bulk, area, config, key, steps, bulk=0.05):
    """Cells without clouds after ``steps`` steps with the bulk flux ``bulk * exp(ln_bulk)``: ``[4, cell]``, active and passive clouds,
    their fluxes in units of ``bulk``."""
    def step(state, i):
        u = jax.random.uniform(jax.random.fold_in(key, i), (CELLS, N_U), jnp.float64)
        o = scheme(bulk * jnp.exp(ln_bulk), area, state[0] * area, state[1], u, config)
        return (o.cloud_number, o.cloud_mass_flux), None
    number, flux = jax.lax.scan(step, (jnp.zeros((2, CELLS)),) * 2, jnp.arange(steps))[0]
    return jnp.concatenate([number * area, flux / bulk])


def icon_slope(area, key, steps):
    """The derivative of the mean over the cells, for ICON: a quotient."""
    f = jax.jit(lambda x: fed_back(x, area, ss.IconStochShallowConfig(**HARD), key, steps).mean(axis=1))
    return (np.asarray(f(math.log(1.1))) - np.asarray(f(math.log(0.9)))) / math.log(1.1 / 0.9)


def slope(area, config, key, steps):
    """``[4, cell]``: the derivative of :func:`fed_back` with respect to ``ln_bulk``."""
    return np.asarray(jax.jit(lambda x: jax.jvp(lambda x: fed_back(x, area, config, key, steps), (x,), (1.0,))[1])(0.0))


def path(area):
    keys = [jax.random.PRNGKey(k) for k in range(8)]
    print("PATH d/d(ln bulk flux) of: active clouds, passive clouds, their fluxes in units of the bulk flux")
    for steps in (40, 160):
        for name, widths in ARMS.items():
            if name == "ICON":
                v = np.array([icon_slope(area, k, steps) for k in keys])
                mean, error, cells = v.mean(0), v.std(0) / len(keys) ** 0.5, ""
            else:
                v = np.concatenate([slope(area, ss.IconStochShallowConfig(**widths), k, steps) for k in keys], axis=1)
                mean, error = v.mean(1), v.std(1) / v.shape[1] ** 0.5
                squares = np.sort(v[3] ** 2)[::-1]
                cells = (f"; one cell: rms {np.sqrt((v ** 2).mean(1)).round(2)}, share of the ten largest passive fluxes in the sum of squares "
                         f"{squares[:10].sum() / squares.sum():.2f}")
            print(f"PATH {area:.2e} m2, {steps:3d} steps, {name:17s}: {mean.round(4)} +- {error.round(4)}{cells}", flush=True)


STEP_OUTPUTS = ("clouds a", "clouds p", "flux a", "flux p", "births a", "births p", "deaths a", "deaths p", "died a", "died p")


def step_outputs(o, area):
    return jnp.concatenate([o.cloud_number * area, o.cloud_mass_flux, o.births, o.deaths, o.mass_flux_died])


def expected_step(area, clouds, flux, u, spinup):
    """``f(bulk flux)``: ICON's expected value of STEP_OUTPUTS over the four numbers that decide the counts."""
    n = np.array(np.meshgrid(*[np.arange(COUNTS)] * 4)).reshape(4, -1).astype(float)
    log_factorial = jnp.array([math.lgamma(k + 1.0) for k in range(COUNTS)])
    config, icon_poisson = ss.IconStochShallowConfig(**HARD), ss.icon_poisson
    share = jnp.array([config.active_fraction, 1.0 - config.active_fraction])

    def f(bulk):
        o = scheme(bulk, area, clouds, flux, u, config)
        if spinup:                                                               # counts: first clouds a, p, births a, p
            means = jnp.concatenate([share * bulk * area / mean_flux_per_cloud()[:, 0], o.birth_mean[:, 0]])
            draws = iter([n[2:], 0.0 * n[:2], n[:2]])                            # births, deaths, first clouds
        else:                                                                    # births a, deaths a, births p, deaths p
            means = jnp.stack([o.birth_mean[0, 0], o.death_mean[0, 0], o.birth_mean[1, 0], o.death_mean[1, 0]])
            draws = iter([n[::2], n[1::2]])
        ss.icon_poisson = lambda mean, x, width=0.0: jnp.asarray(next(draws))                       # every set of counts
        try:
            o = scheme(bulk, area, jnp.broadcast_to(clouds, (2, n.shape[1])), jnp.broadcast_to(flux, (2, n.shape[1])),
                       jnp.broadcast_to(u, (n.shape[1], N_U)), config, spinup)
        finally:
            ss.icon_poisson = icon_poisson
        k = n.astype(int)
        p = jnp.exp((jnp.where(means[:, None] > 0.0, k * jnp.log(jnp.where(means > 0.0, means, 1.0))[:, None], jnp.where(k > 0, -jnp.inf, 0.0))
                     - means[:, None] - log_factorial[k]).sum(0))
        return (step_outputs(o, area) * p).sum(axis=1)
    return f


def averaged_step(area, clouds, flux, u, widths, spinup, block):
    """``f(bulk flux)``: the average over one block of a lattice of the four numbers."""
    i = jnp.arange(POINTS) + block * POINTS + 0.5
    config = ss.IconStochShallowConfig(**widths)
    many = jnp.broadcast_to(u, (POINTS, N_U))
    for k, root in zip(DECIDE[spinup], (2.0, 3.0, 5.0, 7.0), strict=True):
        many = many.at[:, k - 1].set(jnp.mod(i * math.sqrt(root), 1.0))
    args = area, jnp.broadcast_to(clouds, (2, POINTS)), jnp.broadcast_to(flux, (2, POINTS)), many, config, spinup
    return lambda bulk: step_outputs(scheme(bulk, *args), area).mean(axis=1)


CASES = {                                                                        # area, clouds, flux [kg/s] per cloud, bulk flux, spin-up
    "one and two clouds": (1.0e6, (1.0, 2.0), (9.0e4, 5.0e4), 0.05, False),
    "no active cloud": (4.0e6, (0.0, 3.0), (0.0, 3.0e4), 0.05, False),
    "five and four clouds, short lived": (4.0e6, (5.0, 4.0), (2.0e4, 1.5e4), 0.02, False),
    "spin-up": (1.0e6, (0.0, 0.0), (0.0, 0.0), 0.05, True),
}


def step():
    u = jax.random.uniform(jax.random.PRNGKey(5), (1, N_U), jnp.float64)
    print("STEP " + ", ".join(STEP_OUTPUTS))
    for name, (area, clouds, per_cloud, bulk, spinup) in CASES.items():
        clouds = jnp.array(clouds)[:, None]
        flux = clouds * jnp.array(per_cloud)[:, None] / area
        print(f"STEP {name}: area {area:.1e} m2, bulk flux {bulk} kg/m2/s")

        def show(label, v, dv):
            print(f"STEP   {label:17s} " + " ".join(f"{x:.6f}" for x in np.asarray(v)) + " | d/d bulk "
                  + " ".join(f"{x:.4f}" for x in np.asarray(dv)), flush=True)

        icon = jax.jvp(expected_step(area, clouds, flux, u, spinup), (bulk,), (1.0,))
        show("ICON expected", *icon)
        for arm in ("default", "count_width alone", "count_width 0.1"):
            blocks = [jax.jit(lambda b, k=k, w=ARMS[arm]: jax.jvp(averaged_step(area, clouds, flux, u, w, spinup, k), (b,), (1.0,)))(bulk)
                      for k in range(BLOCKS)]
            v, dv = (np.mean([np.asarray(b[j]) for b in blocks], axis=0) for j in (0, 1))
            show(arm, v, dv)
            unit = np.array([bulk if o.startswith(("flux", "died")) else 1.0 for o in STEP_OUTPUTS])
            worst = [(np.abs(a - np.asarray(b)) / unit * f).max() for a, b, f in zip((v, dv), icon, (1.0, bulk), strict=True)]
            print(f"STEP   {arm:17s} largest difference from ICON's expected value {worst[0]:.1e} clouds or bulk fluxes, of its derivative with "
                  f"respect to the logarithm of the bulk flux {worst[1]:.1e}", flush=True)


if __name__ == "__main__":
    assert jax.config.jax_enable_x64, "run with JAX_ENABLE_X64=1"
    dict(step=step, loop=lambda: loop(float(sys.argv[2])), path=lambda: path(float(sys.argv[2])))[sys.argv[1]]()
