"""Control of the RULE 5 tests: every planted change of the smooth form must make a test fail.

    python smooth_mutants.py

One changed source span per run, which must occur exactly once; each run is one process of
``pytest -x tests/atmosphere/test_icon_hail_radar_diagnostics_smooth.py`` with the changed module in ``sys.modules``, four at a
time.  The gap test is left out (it measures in a process of its own, which would not see the change), so a change that only it
could notice is not caught.  CAUGHT = the first failure is a failed assertion, or an expected exception that did not come; any other
exception (a crash of the changed code) proves nothing and is an error.  Exit 0 = the unchanged source passes and every change is
caught; the first failing test and its reason are printed.  Verdict lines start with RESULT."""
import importlib
import importlib.util
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PACKAGE = "legoesm.atmosphere.physics.microphysics"
MODULE, SETUP = "icon_hail_radar_diagnostics", "_icon_2mom_setup_ext"
TESTS = Path(__file__).resolve().parents[4] / "tests/atmosphere/test_icon_hail_radar_diagnostics_smooth.py"

# label: (module, source span, replacement)
MUTANTS = {
    "unchanged": (MODULE, "", ""),
    "thresholds_hard": (MODULE, 'sw.le("comparison_rel_width", x >= limit, limit - x, limit + jnp.abs(x))', "jnp.asarray(x >= limit, x.dtype)"),
    "threshold_band_above": (MODULE, "limit - x, limit + jnp.abs(x)), x)", "1.001 * limit - x, limit + jnp.abs(x)), x)"),
    "cold_hard": (MODULE, "sw.tle(temp <= _T_COLD, temp - _T_COLD)", "jnp.asarray(temp <= _T_COLD, temp.dtype)"),
    "stored_kinked": (MODULE, "if_(rises, new, stored))", "jnp.maximum(stored, new))"),
    "stored_symmetric": (MODULE, "if_(rises, new, stored))",
                         "__import__('legoesm.core.smooth', fromlist=['x']).max_rel(stored, new, sw.w['limiter_rel_width']))"),
    "zero_tie_to_stored": (MODULE, "(scale == 0.0) | jnp.isnan(new)", "jnp.isnan(new)"),
    "levels_outside_count_as_zero": (MODULE, "inside, dbz3d_lin, -jnp.finfo(dbz3d_lin.dtype).max)", "inside, dbz3d_lin, 0.0)"),
    "one_default_is_hard": (MODULE, 'config: IconHailRadarConfig = IconHailRadarConfig()):\n    """Largest reflectivity',
                            'config: IconHailRadarConfig = IconHailRadarConfig(**ICON_HAIL_RADAR_HARD_LIMIT)):\n    """Largest reflectivity'),
    "nan_dropped_in_maximum": (MODULE, "(scale == 0.0) | jnp.isnan(new)", "(scale == 0.0)"),
    "nan_dropped_in_weight": (MODULE, "jnp.where(jnp.isnan(x), x, weight)", "weight"),
    "no_bridge_at_zero_echo": (MODULE, "    b = width * threshold\n", "    b = 1.0e-12 * threshold\n"),
    "bridge_slope": (MODULE, "(3.0 - power + (power - 2.0) * t)", "(2.0 - t)"),
    "level_above_hard": (MODULE, "between, divide = not_(reached[..., first - 1:-1]), high < rate", "between, divide = high < rate, high < rate"),
    "level_itself_kinked": (MODULE, "low = max_c1(low, rate, 1.0 / (width * rate))", "low = jnp.maximum(low, rate)"),
    "level_itself_extrapolated": (MODULE, "            low = max_c1(low, rate, 1.0 / (width * rate))\n", ""),
    "unused_arm_extrapolates": (MODULE, "jnp.where(divide, rate - low, 0.0)", "(rate - low)"),
    "levels_below_count_too": (MODULE, "share = reached * jnp.concatenate([jnp.ones_like(reached[..., :1]), not_yet[..., :-1]], axis=-1)", "share = reached"),
    "only_the_level_just_above": (MODULE, "not_yet = jnp.cumprod(1.0 - reached, axis=-1)", "not_yet = 1.0 - reached"),
    "weights_not_normalised": (MODULE, "    share = stable_div(share, jnp.where(total > 0.0, total, 1.0)[..., None])\n", ""),
    "missing_mixed": (MODULE, "jnp.where(missing & nonzero(found), top, if_(found, best, stored))", "if_(found, jnp.where(missing, top, best), stored)"),
    "stored_replaced_at_once": (MODULE, "if_(found, best, stored))", "jnp.where(nonzero(found), best, stored))"),
    "hail_weights_or": (MODULE, "_at_least(sw, kef_hail_s, config.kefthresh))", "jnp.ones_like(kef_hail_s))"),
    "downdraught_hard": (MODULE, "-positive_part_c1(-w, 1.0 / width)", "jnp.minimum(w, 0.0)"),
    "root_of_zero": (MODULE, "_TUNE_V_H * safe_sqrt_nan(u * u + v * v)", "_TUNE_V_H * jnp.sqrt(u * u + v * v)"),
    "spread_of_zero": (MODULE, "safe_sqrt_nan(_ordered_sum(deviation * deviation) / (n - 1))", "jnp.sqrt(_ordered_sum(deviation * deviation) / (n - 1))"),
    "no_slope_by_vapour": (MODULE, "max(kstart_moist, kstart)) + qv", "max(kstart_moist, kstart)) + jax.lax.stop_gradient(qv)"),
    "no_slope_by_thickness": (MODULE, "(rho * q * dz)[", "(rho * q * jax.lax.stop_gradient(dz))["),
    "no_slope_by_condensate": (MODULE, "_add(0.0, *condensates)", "jax.lax.stop_gradient(_add(0.0, *condensates))"),
    "no_slope_by_rain": (MODULE, "_from_level(_add(qr, qs, qg, qh), kstart_moist)", "_from_level(_add(jax.lax.stop_gradient(qr), qs, qg, qh), kstart_moist)"),
    "no_slope_at_850_hPa": (MODULE, "_at(dbz3d_lin, k850)", "_at(jax.lax.stop_gradient(dbz3d_lin), k850)"),
    "no_slope_of_the_mean": (MODULE, "mean = _ordered_sum(dhail) / n", "mean = jax.lax.stop_gradient(_ordered_sum(dhail) / n)"),
    "no_slope_by_number": (MODULE, "_mean_diameter(particle, q, n, config), kstart_moist", "_mean_diameter(particle, q, jax.lax.stop_gradient(n), config), kstart_moist"),
    "widths_above_one": (MODULE, "v > 1.0", "v > 2.0"),
    "mass_limits_kinked": (SETUP, 'x = sw.min(sw.max(stable_div(q, divisor), p["x_min"]), p["x_max"])',
                           'x = jnp.minimum(jnp.maximum(stable_div(q, divisor), p["x_min"]), p["x_max"])'),
    "number_jump": (SETUP, 'if_(sw.le("limiter_rel_width", number >= 0.0, -number, few), at_zero, x)', "x"),
    "number_jump_wrong_way": (SETUP, "jnp.where(q > 0.0,", "jnp.where(q < 0.0,"),
    "quotient_unbounded": (SETUP, "    x = sw.min(sw.max(stable_div(q, divisor),", "    x = sw.min(sw.max(q / number,"),
}


def run(label):
    """In a process of its own: the tests on the changed module; exit status of pytest."""
    import pytest
    package = importlib.import_module(PACKAGE)
    name, old, new = MUTANTS[label]
    spec = importlib.util.find_spec(f"{PACKAGE}.{name}")
    source = Path(spec.origin).read_text()
    if old:
        if source.count(old) != 1:
            print(f"SPAN the span occurs {source.count(old)} times, not once")
            return 9
        source = source.replace(old, new)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    exec(compile(source, spec.origin, "exec"), module.__dict__)  # noqa: S102 (own source, one span changed)
    setattr(package, name, module)
    return pytest.main(["-x", "-q", "-p", "no:cacheprovider", "--no-header", "-k", "not test_gap_per_number", str(TESTS)])


def one(label):
    r = subprocess.run([sys.executable, __file__, label], capture_output=True, text=True, env=dict(os.environ, COLUMNS="500"))
    lines = r.stdout.splitlines()
    first = next((ln for ln in lines if ln.startswith(("FAILED", "ERROR", "SPAN"))), lines[-1] if lines else r.stderr[-300:])
    return label, r.returncode, first.replace(f"{TESTS.name}::", "")[:230]


def main():
    if len(sys.argv) == 2:
        return run(sys.argv[1])
    wrong = []
    with ThreadPoolExecutor(4) as pool:
        for label, status, first in pool.map(one, MUTANTS):
            failed = first.startswith("FAILED") and any(f" - {why}" in first for why in ("assert ", "AssertionError", "Failed: DID NOT RAISE"))
            ok = status == 0 if label == "unchanged" else status == 1 and failed
            wrong += [] if ok else [label]
            word = "PASSES" if status == 0 else "CAUGHT" if ok else f"STATUS {status}"
            print(f"RESULT {label}: {word}: {first}", flush=True)
    print(f"RESULT smooth mutants: {len(MUTANTS) - 1} planted changes, wrong: {wrong or 'none'}")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
