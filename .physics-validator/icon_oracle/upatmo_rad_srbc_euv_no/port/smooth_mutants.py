"""Can the tests of the smooth default fail?  One change of the port at a time, in a THROWAWAY tree.

    MUTANT=1 JAX_ENABLE_X64=1 python smooth_mutants.py      # from the root of the throwaway tree

Each mutant replaces one text of radiation/icon_upatmo_heating.py (every smooth form made ICON's in turn, then single changes of
the smooth forms, the derivatives and the checks) and must fail in every test of test_icon_upatmo_heating_smooth.py named with it;
only those are run.  The file is restored.  compare_port.py --mutants is the same control for the hard form.
Exit status 0 only if every mutant is seen as recorded.
"""
import os
import pathlib
import re
import subprocess
import sys

MODULE = pathlib.Path("packages/atmosphere/legoesm/atmosphere/physics/radiation/icon_upatmo_heating.py")
TESTS = "tests/atmosphere/test_icon_upatmo_heating_smooth.py"
EXACT = "test_values_and_derivatives_against_100_digits"


def hard(field, *sites):
    return [f"test_gap_to_icon_per_column_is_the_recorded_one[{field}-probe]", *(f"test_gradients_inside_every_switch_band[{s}]" for s in sites)]


def exact(*points, dtype="float64"):
    return [f"{EXACT}[{p}-{dtype}]" for p in points]


# name: (text that occurs once, its replacement, tests that must fail)
MUTANTS = {
    "hard at 1 Pa": ("sw.cgt(pressure > _P_EFF_HIGH, pressure, _P_EFF_HIGH)", "pressure > _P_EFF_HIGH",
                     hard("comparison_rel_width", "efficiency_1Pa")),
    "hard at 0.01 Pa": ("sw.cgt(pressure > _P_EFF_LOW, pressure, _P_EFF_LOW)", "pressure > _P_EFF_LOW",
                        hard("comparison_rel_width", "efficiency_0.01Pa")),
    "hard bands": ("sw.cgt(n2 > _SRB_N2, n2, _SRB_N2)", "n2 > _SRB_N2", hard("comparison_rel_width", "bands_1e18")),
    "hard mu0 floor": ("_MU0_MIN, width) if width else", "_MU0_MIN, width) if False else", hard("limiter_rel_width", "mu0_floor")),
    "hard sunrise": ('sw.gt("cos_zenith_width", cos_zenith > 0.0, cos_zenith, 1.0)', "cos_zenith > 0.0",
                     [*hard("cos_zenith_width", "sunrise_srbc", "sunrise_euv"), "test_sunrise[srbc]", "test_sunrise[euv]"]),
    "ICON's continuum": ("if config.continuum_expm1:", "if False:",
                         ["test_icons_form_of_the_continuum_cancels_and_the_default_does_not", *exact("O2 column 0e+00", "O2 column 1e+08"),
                          *exact("O2 column 1e+12", dtype="float32")]),
    "sunrise twice as wide": ("cos_zenith > 0.0, cos_zenith, 1.0)", "cos_zenith > 0.0, cos_zenith, 2.0)",
                              ["test_sunrise[srbc]", "test_sunrise[euv]", *exact("srbc cos_zenith 0.001", "euv cos_zenith 0.001")]),
    "ramp in spite of a mask": (" if sunlit is None else sunlit", "", ["test_sunrise[srbc]", "test_sunrise[euv]"]),
    "step at 1 Pa on ICON's other side": ("pressure, _P_EFF_HIGH)", "pressure, 0.99 * _P_EFF_HIGH)", exact("pressure 1.0")),
    "blended results swapped": ("_EFF_HIGH, if_(\n", "_EFF_LOW, if_(\n", exact("pressure 50.0", "pressure 1.01")),
    "continuum: sign of a term": ("- _SRC2_COEF * f3 * s1", "+ _SRC2_COEF * f3 * s1", exact("O2 column 1e+16")),
    "coefficient after the derivative": (
        "(_SRC2_COEF * _SRC2_WEIGHT * f2 * s3 * _phi(s3 * n2) - _SRC2_COEF * f3 * s1 * _phi(s1 * n2)\n"
        "                - _SRC2_COEF * (_SRC2_WEIGHT * f2 - f3) * s2 * _phi(s2 * n2))",
        "_SRC2_COEF * (_SRC2_WEIGHT * f2 * s3 * _phi(s3 * n2) - f3 * s1 * _phi(s1 * n2) - (_SRC2_WEIGHT * f2 - f3) * s2 * _phi(s2 * n2))",
        exact("O2 column 1e+19", dtype="float32")),
    "series: a wrong factor": ("1.0 - s / 4", "1.0 - s / 5", exact("phi join below")),
    "no series": ("small = x < _PHI_SERIES", "small = x == 0.0", exact("O2 column 1e+08")),
    "series of a huge argument": ("jnp.where(small, x, 0.0)", "x", ["test_slope_of_phi_is_finite_at_any_size"]),
    "quotient at 0": ("jnp.where(small, 1.0, x)", "x", exact("O2 column 0e+00")),
    "square root at 0": ("thick = fmax_gf10(n2, _SRB_N2)", "thick = n2", exact("O2 column 0e+00")),
    "slope of the slant column not cut": ("jax.lax.stop_gradient(inv_mu0))", "inv_mu0)", ["test_float32_values_and_forward_derivatives_are_finite[srbc_edges/norm]"]),
    "slope of the slant column cut in float64 too": ("jnp.finfo(slope.dtype)", "jnp.finfo(jnp.float32)", ["test_slope_of_a_huge_slant_column"]),
    "slope with the column cut too": ("n2 = column_o2 * inv_mu0", "n2 = jnp.where(slope < 1e32, column_o2, jax.lax.stop_gradient(column_o2)) * inv_mu0",
                                      ["test_slope_of_a_huge_slant_column"]),
    "pressure detached": ("_log10(fmax_gf10(pressure,", "_log10(fmax_gf10(jax.lax.stop_gradient(pressure),", exact("pressure 0.0103")),
    "logarithm of a pressure of 0": ("_log10(fmax_gf10(pressure, _P_EFF_LOW))", "_log10(pressure)", exact("pressure 0")),
    "MAX band half as wide": ("max_rel(cos_zenith, _MU0_MIN, width)", "max_rel(cos_zenith, _MU0_MIN, 0.5 * width)", exact("listed cos_zenith 9.950e-11")),
    "sun height detached": ("1.0 / mu0)", "1.0 / jax.lax.stop_gradient(mu0))", exact("slant column 1.0300e+18")),
    "air mass detached": ("(cos_zenith * cos_zenith)", "jax.lax.stop_gradient(cos_zenith * cos_zenith)", exact("euv")),
    "distance detached": ("(dist_sun * dist_sun)", "jax.lax.stop_gradient(dist_sun * dist_sun)", exact("euv")),
    "temperature detached": ("inv_t = 1.0 / temperature", "inv_t = 1.0 / jax.lax.stop_gradient(temperature)", exact("no")),
    "cycle detached": ("_sin(_CYCLE_OMEGA * seconds)", "jax.lax.stop_gradient(_sin(_CYCLE_OMEGA * seconds))",
                       ["test_flux_and_efficiency_are_differentiable"]),
    "another default": ("cos_zenith_width: float = 1.0e-3", "cos_zenith_width: float = 1.0e-2",
                        ["test_defaults_and_hard_limit", *hard("cos_zenith_width")]),
    "widths not checked": ('        validate_smoothing_width(f"IconUpatmoHeatingConfig.{k}", getattr(cfg, k))\n', "        pass\n",
                           ["test_illegal_widths_are_refused[comparison_rel_width--0.01]", "test_illegal_widths_are_refused[cos_zenith_width-True]"]),
    "wide MAX band allowed": ("if cfg.limiter_rel_width >= 2.0:", "if False:", ["test_illegal_widths_are_refused[limiter_rel_width-2.0]"]),
}


def main():
    if os.environ.get("MUTANT") != "1":
        raise SystemExit("this script edits the port: run it with MUTANT=1 in a throwaway tree")
    source, bad = MODULE.read_text(), 0
    try:
        for name, (old, new, expected) in MUTANTS.items():
            if source.count(old) != 1:
                raise SystemExit(f"mutant {name}: {old!r} occurs {source.count(old)} times")
            MODULE.write_text(source.replace(old, new))
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *(f"{TESTS}::{t}" for t in expected)],
                               capture_output=True, text=True)
            failed = re.findall(r"^FAILED \S+?::(.+?)(?: - .*)?$", r.stdout, re.M)
            missed = [t for t in expected if t not in failed]
            bad += bool(missed)
            print(f"RESULT mutant {name}: {'SEEN' if not missed else f'NOT SEEN by {missed}'}; {len(failed)} of {len(expected)} fail", flush=True)
            if missed:
                print(r.stdout[-1500:] + r.stderr[-500:], flush=True)
    finally:
        MODULE.write_text(source)
    print(f"RESULT smooth mutants: {len(MUTANTS) - bad} of {len(MUTANTS)} seen as recorded")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
