"""How far the smooth default is from ICON where many levels lie inside one smoothing band at once (RULES.md, "Many levels in one band").

    JAX_ENABLE_X64=1 python many_levels.py

ICON = the port's hard limit (bitwise on the bank, compare_port.py).  First designed columns, then a search over cover profiles: random ones,
and a climb from them that keeps every change that widens the gap.  Prints numbers, no pass or fail."""
import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.atmosphere.physics import icon_nwp_diagnosis as nd  # noqa: E402

DEFAULT = nd.IconNwpDiagnosisConfig()
HARD = DEFAULT._replace(**nd.ICON_NWP_DIAGNOSIS_HARD_LIMIT)
TM = nd.constants.T_freeze


def overlap(n, dz, calib=True):
    """exp(-dz / decorrelation length) between a layer and the one above; the length shrinks near the ground with the calibration only."""
    zf = dz * (np.arange(n, 0, -1.0) - 0.5)
    return np.exp(-dz / (2000.0 * np.where((zf < 3000.0) & calib, (800.0 + 0.4 * zf) * 5e-4, 1.0)))


def total_cover(cfg, calib, c, dz, land=0.0):
    """Total cover of the columns ``c`` ``[ncol, nlev]`` on layers of ``dz`` metres; all but the two uppermost levels are low cloud."""
    cfg, (m, n) = cfg._replace(lcalib_clcov=calib), c.shape
    zi = dz * jnp.arange(n, -1, -1.0)
    z = jnp.tile(0.5 * (zi[1:] + zi[:-1]), (m, 1))
    return nd.cloud_cover(cfg, c, z, jnp.zeros(m), nd.overlap_height_factor(cfg, zi, n), jnp.full(m, 2), jnp.full(m, 3), jnp.zeros(m) + land,
                          jnp.zeros(m)).clct


def show(what, f):
    print(f"{what}: ICON {float(f(HARD)[0]):.4f}, default {float(f(DEFAULT)[0]):.4f}")


def designed():
    for n, dz, top, slope in ((90, 25.0, 1.0, -1e-3), (90, 25.0, 0.9, -1e-3), (90, 25.0, 0.6, 1e-3), (90, 10.0, 0.5, 0.0), (90, 5.0, 0.9, 0.0)):
        for calib in (False, True):
            c = jnp.asarray(top + slope * np.arange(n))[None]
            show(f"total cover, {n} layers of {dz} m, cover {top} at the top, {slope:+} per layer, calibration {calib}",
                 lambda cfg: total_cover(cfg, calib, c, dz))
    zero_c = lambda T, dz: lambda cfg: nd.freezing_level(  # noqa: E731
        cfg, jnp.asarray(T)[None], dz * jnp.arange(len(T), 0, -1.0)[None], dz * (jnp.arange(len(T), -1, -1.0) + 0.5)[None])
    for d in (0.05, 0.01):
        z = 50.0 * np.arange(60, 0, -1.0)
        T = np.where(z > 1500.0, TM - d - 0.0065 * (z - 1500.0), np.where(z > 1000.0, TM - d, TM + 0.0065 * (1000.0 - z)))
        show(f"0 C level [m], melting layer from 1000 to 1500 m {d} K below 0 C, 10 levels", zero_c(T, 50.0))
        show(f"0 C level [m], 20 levels of 25 m, all {d} K below 0 C", zero_c(np.full(20, TM - d), 25.0))
    p = jnp.linspace(7.0e4, 9.25e4, 10)[None]
    show("modified cover, ten layers of cover 0.495", lambda cfg: nd.modified_cloud_cover(cfg, jnp.full((1, 10), 0.495), p, jnp.array([9.5e4])))


def profiles(rng, m, n, dz):
    """Slow ramps, random walks, growth at the rate at which the overlap decays, nearly overcast, scattered layers."""
    out, growth = [], -np.cumsum(np.log(overlap(n, dz)))
    for i in range(m):
        top, slope = rng.uniform(0.02, 1.0), rng.choice([1e-4, 3e-4, 1e-3, 2e-3, 3e-3, 5e-3])
        c = [top - slope * np.arange(n), top - slope * np.arange(n)[::-1], top + np.cumsum(rng.normal(0.0, slope, n)),
             top * np.exp(growth - growth[-1]), 1.0 - rng.uniform(0.0, 5.0 * slope, n), rng.uniform(0.0, 1.0, n) ** 3 * (rng.uniform(size=n) < 0.3)][i % 6]
        first, last = np.sort(rng.integers(0, n, 2))
        out.append(np.clip(c, 0.0, 1.0) * (1.0 if i % 2 else (np.arange(n) >= first) & (np.arange(n) <= last + 2)))
    return np.array(out)


def search(m=4000, n=90, steps=400):
    for dz in (100.0, 25.0):
        for calib in (False, True):
            rng = np.random.default_rng(0)
            c0, land = profiles(rng, m, n, dz), jnp.asarray(rng.integers(0, 2, m) * 1.0)
            gap = jax.jit(lambda c: total_cover(DEFAULT, calib, c, dz, land) - total_cover(HARD, calib, c, dz, land))
            g0, ends = np.asarray(gap(jnp.asarray(c0))), []
            for sign in (-1.0, 1.0):
                c, best = c0, sign * g0
                for _ in range(steps):
                    size, at, reach = rng.choice([1e-4, 1e-3, 1e-2, 1e-1], (m, 1)), rng.integers(0, n, (m, 1)), rng.choice([1, 5, 90], (m, 1))
                    k = np.arange(n)[None]
                    step = size * (rng.normal(size=(m, n)) * (np.abs(k - at) < reach) + rng.normal(size=(m, 1)) * (k >= at))
                    t = np.clip(c + step, 0.0, 1.0)
                    g = sign * np.asarray(gap(jnp.asarray(t)))
                    better = (g > best)[:, None]
                    c, best = np.where(better, t, c), np.maximum(best, g)
                w, e = c[best.argmax()], overlap(n, dz, calib)[1:]
                ratio = w[:-1] / np.maximum(1e-7, w[1:])
                ends.append(f"{sign * best.max():+.4f} (ratio of the covers inside the band at {((ratio < e) & (e - ratio < 0.01 * (e + ratio))).sum()} "
                            f"of {n - 1} pairs of layers)")
            print(f"search, total cover, {n} layers of {dz} m, calibration {calib}: gap of {m} random profiles {g0.min():+.4f} to {g0.max():+.4f}, "
                  f"after {steps} steps of climbing {ends[0]} to {ends[1]}")


if __name__ == "__main__":
    designed()
    search()
