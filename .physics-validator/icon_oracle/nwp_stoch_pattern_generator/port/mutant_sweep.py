"""Which one-operation changes of the port does the bank see?  (RULES.md, audit records of stage B)

    JAX_ENABLE_X64=1 python mutant_sweep.py          # all, four at a time, each compare_port.py in its own process
    JAX_ENABLE_X64=1 python mutant_sweep.py NAME     # one, with the full report

Changes beyond the eight that the test keeps (compare_port.MUTANTS).  Exit 0 if exactly the changes of
NOT_SEEN leave every array bitwise.
"""
import importlib.util
import os
import pathlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
# dt * nstep / tau rounds to the same single; the bank holds no case for pi8 * (kappa * k2); -(x / 2) = (-x) / 2
NOT_SEEN = {"phi_step_order", "fou_sum_exponent_order", "sigma_half"}
SWEEP = {
    "two_products_signs": ("_times", "return r * real - 0.0 * imag, r * imag + 0.0 * real", "return r * real, r * imag"),
    "fsum_vectorised": ("_ordered_sum", "return jax.lax.scan(lambda total, v: (total + v, None), jnp.zeros((), x.dtype), x)[0]", "return jnp.sum(x)"),
    "kappa_half_first": ("_scale_parameters", "_sp(ratio * ratio) * _sp(0.5)", "_sp(ratio) * _sp(ratio) * _sp(0.5)"),
    "phi_init_double": ("_scale_parameters", "_exp(-(_sp(dtime) / tau * nstep))", "_sp(_exp(-(_wp(dtime) / _wp(tau) * nstep)))"),
    "phi_order": ("_scale_parameters", "_sp(dtime) / tau * nstep", "_sp(dtime) * nstep / tau"),
    "phi_step_order": ("icon_stoch_pattern_spectrum", "_wp(setup.dtime_s) / _wp(tau) * setup.nstep", "_wp(setup.dtime_s) * setup.nstep / _wp(tau)"),
    "fzero_sph_order": ("_degree_spectrum", "stable_div(_sp(variance) * (1 - phi * phi), 2 * total)", "_sp(variance) / (2 * total) * (1 - phi * phi)"),
    "sigma_half": ("_degree_spectrum", "return fzero * _exp(-(kappa * n * (n + 1) / 2))", "return fzero * _exp(-(kappa * n * (n + 1)) / 2)"),
    "sigma_exponent_order": ("_degree_spectrum", "return fzero * _exp(-(kappa * n * (n + 1) / 2))", "return fzero * _exp(-(kappa * (n * (n + 1) / 2)))"),
    "fzero_fou_order": ("_fourier_spectrum", "8 * total * _PI2 * _PI2", "8 * (_PI2 * _PI2) * total"),
    "g_exponent_order": ("_fourier_spectrum", "return fzero * _exp(-(_PI4 * kappa * k2))", "return fzero * _exp(-(_PI4 * (kappa * k2)))"),
    "fou_sum_exponent_order": ("_fourier_spectrum", "_exp(-(_PI8 * kappa * k2))", "_exp(-(_PI8 * (kappa * k2)))"),
    "fou_nm_swapped": ("_fourier_spectrum", "(square[:, None] + square)", "(square + square[:, None])[::-1, ::-1]"),
    "first_order": ("icon_stoch_pattern_spectrum", "1 / jnp.sqrt(1 - phi * phi) * amplitude", "amplitude / jnp.sqrt(1 - phi * phi)"),
    "bm_radius": ("icon_box_muller", "jnp.sqrt(-2 * _log(first))", "jnp.sqrt(-_log(first)) * jnp.sqrt(jnp.float32(2.0))"),
    "threshold_ge": ("icon_stoch_pattern_synthesis", "(real > _SKIP_THRESHOLD) | (imag > _SKIP_THRESHOLD)", "(real > _SKIP_THRESHOLD) & (imag > _SKIP_THRESHOLD)"),
    "no_skip": ("icon_stoch_pattern_synthesis", "(real > _SKIP_THRESHOLD) | (imag > _SKIP_THRESHOLD)", "jnp.ones_like(real, dtype=bool)"),
    "sign_imag_sph": ("icon_stoch_pattern_synthesis", "wave = real * basis.cos_lon[m] - imag * basis.sin_lon[m]\n", "wave = real * basis.cos_lon[m] + imag * basis.sin_lon[m]\n"),
    "fou_product_order": ("icon_stoch_pattern_synthesis", "real * basis.cos_lon[m] * basis.cos_lat[n]", "real * (basis.cos_lon[m] * basis.cos_lat[n])"),
    "sum_single": ("icon_stoch_pattern_synthesis", "basis.legendre[icon_plm_index(n, m)] * _wp(wave)", "_wp(_sp(basis.legendre[icon_plm_index(n, m)]) * wave)"),
    "lon_reduced_double": ("icon_stoch_pattern_basis", "x_lon = wave * _sp(lon)", "x_lon = _sp(np.asarray(wave, np.float64) * lon)"),
    "sin_lat_argument": ("icon_stoch_pattern_basis", "lat * _RPI_2", "np.clip(np.sin(lat), -1, 1)"),
    "fou_coord_order": ("icon_stoch_pattern_basis", "wave * (_PI2 * _sp((lat - lat_ctr) / lat_len))", "wave * _PI2 * _sp((lat - lat_ctr) / lat_len)"),
    "plm_f2": ("icon_plmon", "sqr[2 * n + 1] * sqr[n - m - 1] * sqr[n + m - 1] / sqr[2 * n - 3] / sqr[n + m] / sqr[n - m]", "sqr[2 * n + 1] / sqr[2 * n - 3] * sqr[n - m - 1] * sqr[n + m - 1] / sqr[n + m] / sqr[n - m]"),
    "plm_f1_m0": ("icon_plmon", "f1 = sqr[2 * n - 1] * sqr[2 * n + 1] / n\n", "f1 = sqr[2 * n - 1] / n * sqr[2 * n + 1]\n"),
    "plm_f2_m0": ("icon_plmon", "f2 = (n - 1) * sqr[2 * n + 1] / sqr[2 * n - 3] / n\n", "f2 = (n - 1) * sqr[2 * n + 1] / n / sqr[2 * n - 3]\n"),
    "plm_u": ("icon_plmon", "np.sqrt((1.0 - z) * (1.0 + z))", "np.sqrt(1.0 - z * z)"),
    "plm_pmm": ("icon_plmon", "pmm = csphase * pmm * sqr[2 * m + 1] / sqr[2 * m]", "pmm = csphase * pmm * (sqr[2 * m + 1] / sqr[2 * m])"),
    "plm_pm1": ("icon_plmon", "pm2, pm1 = pmm, z * sqr[2 * m + 3] * pmm", "pm2, pm1 = pmm, z * (sqr[2 * m + 3] * pmm)"),
    "plm_rescale": ("icon_plmon", "pm2, pm1 = pm1, z * f1 * pm1 - f2 * pm2", "pm2, pm1 = pm1, z * (f1 * pm1) - f2 * pm2"),
}


def one(name):
    spec = importlib.util.spec_from_file_location("stoch_pattern_compare_port", HERE / "compare_port.py")
    cp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cp)
    cp.MUTANTS.update(SWEEP)
    sys.argv = ["compare_port.py", str(HERE.parent / "banked"), "--mutant", name]
    cp.main()


def run(name):
    env = dict(os.environ, XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp")
    r = subprocess.run([sys.executable, __file__, name], env=env, capture_output=True, text=True)
    if r.returncode not in (0, 4) or "RESULT port-vs-oracle" not in r.stdout:
        return name, None, r.stderr[-500:]
    differ = [line.split(": DIFF")[0] for line in r.stdout.splitlines() if ": DIFF" in line]
    return name, len(differ), " ".join(sorted({tag.split("/")[0] for tag in differ}))


def main():
    if len(sys.argv) > 1:
        return one(sys.argv[1])
    seen = {}
    with ThreadPoolExecutor(4) as pool:
        for name, n, cases in pool.map(run, SWEEP):
            seen[name] = n
            print(f"SWEEP {name}: {'ERROR' if n is None else n} arrays differ; {cases}", flush=True)
    ok = None not in seen.values() and {k for k, n in seen.items() if n == 0} == NOT_SEEN
    print(f"RESULT mutant_sweep: {len(seen)} changes, {sum(bool(n) for n in seen.values())} seen: {'OK' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
