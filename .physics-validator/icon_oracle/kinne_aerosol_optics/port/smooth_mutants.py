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

# name: (text that occurs once, its replacement, tests that must fail)
MUTANTS = {
    "hard_lookup": ("if level_width != 0:", "if False:", [f"{RAMP}[level]", f"{RAMP}[table_top]"]),
    "table_not_padded": ("padded = jnp.concatenate([profile, jnp.zeros_like(profile[:, :1])], axis=1)",
                         "padded = jnp.concatenate([profile, profile[:, -1:]], axis=1)", [f"{RAMP}[table_top]"]),
    "hard_integral": ("if overlap_rel_width != 0:", "if False:", [f"{RAMP}[overlap]"]),
    "icon_arm_kept_in_ramp": ("return step[:, None] * stable_div(amount, divisor)",
                              "return step[:, None] * stable_div(amount, divisor) + (1.0 - step[:, None]) * amount",
                              ["test_the_unit_of_the_profiles_cancels"]),
    "hard_ratios": ("if tau_width != 0:", "if False:",
                    [f"{RAMP}[tau_albedo]", f"{RAMP}[tau_asymmetry]", f"{FINITE}[nan_piz0-float64]"]),
    "asymmetry_step_in_tau": ("cg_step = step_rel(jnp.abs(scattering), 1.0, tau_width)",
                              "cg_step = piz_step", [f"{RAMP}[tau_asymmetry]"]),
    "albedo_divisor_unguarded": ("jnp.where(ratio != 0.0, ratio, 1.0)", "ratio", [f"{FINITE}[nan_piz0-float64]"]),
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
