"""Can the tests of the smooth default fail?  One change of the port at a time, in a THROWAWAY tree.

    MUTANT=1 JAX_ENABLE_X64=1 python smooth_mutants.py      # from the root of the throwaway tree

Each mutant replaces one text of radiation/icon_kinne_aerosol.py, runs
tests/atmosphere/test_icon_kinne_aerosol_smooth.py without the gap table (whose own failures would hide
which gradient test sees the change) and must fail in every test named with it.  The file is restored.
Exit status 0 only if every mutant is seen as recorded.
"""
import os
import pathlib
import re
import subprocess
import sys

MODULE = pathlib.Path("packages/atmosphere/legoesm/atmosphere/physics/radiation/icon_kinne_aerosol.py")
TESTS = "tests/atmosphere/test_icon_kinne_aerosol_smooth.py"
RAMP = "test_gradient_inside_each_ramp_at_the_default"
FINITE = "test_gradients_are_finite_on_every_banked_case"
ENDS = "test_float32_keeps_a_small_share_at_the_ends_of_a_lookup_ramp"
TINY = "test_derivatives_at_a_tiny_float32_divisor"

# name: (text that occurs once, its replacement, tests that must fail)
MUTANTS = {
    "hard_lookup": ("if level_width != 0:", "if False:", [f"{RAMP}[level]", f"{RAMP}[table_top]"]),
    "table_not_padded": ("padded = jnp.concatenate([profile, jnp.zeros_like(profile[:, :1])], axis=1)",
                         "padded = jnp.concatenate([profile, profile[:, -1:]], axis=1)", [f"{RAMP}[table_top]"]),
    "share_added_to_the_level": ("+ smoothstep_quintic(t) *", "+ ((lower + smoothstep_quintic(t)) - lower) *",
                                 [f"{ENDS}[start]"]),
    "lower_share_by_difference": ("return (smoothstep_quintic(1.0 - t) *", "return ((1.0 - smoothstep_quintic(t)) *",
                                  [f"{ENDS}[end]"]),
    "hard_integral": ("if ramp is not None:", "if False:", [f"{RAMP}[overlap]"]),
    "ramp_in_profile_units": ("positive[:, None], ramp[:, None]", "positive[:, None], jnp.ones_like(ramp)[:, None]",
                              ["test_the_unit_of_the_profiles_cancels"]),
    "ramp_overflows_first": ("overlap_rel_width * dz_clim * jnp.sum(profile, axis=1)",
                             "overlap_rel_width * (dz_clim * jnp.sum(profile, axis=1))",
                             ["test_a_profile_near_the_float32_limit_changes_nothing"]),
    "kink_at_a_zero_entry": ("jnp.sum(profile, axis=1)", "jnp.sum(jnp.abs(profile), axis=1)",
                             ["test_no_kink_where_a_profile_entry_is_zero"]),
    "step_times_quotient": ("return fade * stable_div(x, divisor)",
                            "return t * step_over_t(t) * stable_div(x, jnp.where(y == 0.0, 1.0, y))",
                            [f"{TINY}[integral]", f"{TINY}[depth-black]", f"{TINY}[depth-bright]"]),
    "step_divided_by_t": ("    return t * (3.0 - 2.0 * t)\n",
                          "    return stable_div(t * t * (3.0 - 2.0 * t), jnp.where(t > 0.0, t, 1.0))\n",
                          [f"{TINY}[scattering]"]),
    "no_slope_at_zero": ("fade = jnp.where(no_ramp, 0.0, step_over_t(t))", "fade = jnp.where(y == 0.0, 0.0, step_over_t(t))",
                         ["test_optical_depths_of_opposite_sign_that_cancel"]),
    "nan_scale_ignored": ("inside = ~(jnp.abs(y) >= width)", "inside = jnp.abs(y) < width",
                          ["test_nan_in_a_profile_entry_no_layer_sees_gives_nan"]),
    "hard_ratios": ("if tau_width != 0:", "if False:",
                    [f"{RAMP}[tau_albedo]", f"{RAMP}[tau_asymmetry]", f"{FINITE}[nan_piz0-float64]"]),
    "hard_asymmetry": ("in_ramp = jnp.abs(scattering) < tau_width", "in_ramp = scattering == 0.0",
                       [f"{RAMP}[tau_asymmetry]"]),
    "albedo_divisor_unguarded": ("albedo = jnp.where(in_ramp, 1.0, stable_div(scattering, den))",
                                 "albedo = stable_div(scattering, den)", [f"{FINITE}[nan_piz0-float64]"]),
    "asymmetry_of_a_black_aerosol": ("return piz, jnp.where(\n            in_ramp,",
                                     "return piz, jnp.where((scattering == 0.0) & nonzero, 0.75, 0.0) + jnp.where(\n"
                                     "            in_ramp,", ["test_asymmetry_is_zero_where_icon_divides_zero_by_zero"]),
    "widths_not_checked": ("    _validate_config(config)\n", "", ["test_illegal_widths_are_refused"]),
}


def main():
    if os.environ.get("MUTANT") != "1":
        raise SystemExit("this script edits the port: run it with MUTANT=1 in a throwaway tree")
    source = MODULE.read_text()
    bad = 0
    try:
        for name, (old, new, expected) in MUTANTS.items():
            if source.count(old) != 1:
                raise SystemExit(f"mutant {name}: {old!r} occurs {source.count(old)} times")
            MODULE.write_text(source.replace(old, new))
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", TESTS,
                                "-k", "not test_gap_to_icon"], capture_output=True, text=True)
            failed = re.findall(r"^FAILED \S+?::(\S+)", r.stdout, re.M)
            missed = [t for t in expected if not any(f.startswith(t) for f in failed)]
            bad += bool(missed)
            print(f"RESULT mutant {name}: {'SEEN' if not missed else f'NOT SEEN by {missed}'}; "
                  f"{len(failed)} failed: {', '.join(failed)}", flush=True)
    finally:
        MODULE.write_text(source)
    print(f"RESULT smooth mutants: {len(MUTANTS) - bad} of {len(MUTANTS)} seen as recorded")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
