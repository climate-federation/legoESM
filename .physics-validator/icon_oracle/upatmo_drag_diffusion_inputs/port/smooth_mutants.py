"""Can the tests of the smooth default fail?  One change of the port at a time, in a THROWAWAY tree.

    MUTANT=1 JAX_ENABLE_X64=1 python smooth_mutants.py      # from the root of the throwaway tree

Each mutant replaces one text of physics/icon_upatmo_drag_diffusion.py (every smooth form made ICON's in turn, then single changes
of the smooth forms, the derivatives and the checks) and must fail in every test of test_icon_upatmo_drag_diffusion_smooth.py named
with it; only those are run.  The file is restored.  compare_port.py --mutants is the same control for the hard form.
Exit status 0 only if every mutant is seen as recorded.
"""
import os
import pathlib
import re
import subprocess
import sys

MODULE = pathlib.Path("packages/atmosphere/legoesm/atmosphere/physics/icon_upatmo_drag_diffusion.py")
TESTS = "tests/atmosphere/test_icon_upatmo_drag_diffusion_smooth.py"


def hard(field, *sites):
    return [f"test_gap_to_icon_per_column_is_the_recorded_one[{field}-probe]", *(f"test_gradients_inside_every_switch_band[{s}]" for s in sites)]


def exact(*points, dtype="float64"):
    return [f"test_values_and_derivatives_against_60_digits[{p}-{dtype}]" for p in points]


# name: (text that occurs once, its replacement, tests that must fail)
MUTANTS = {
    "hard ramp": ("if width else fmin_gf10(", "if False else fmin_gf10(", [*hard("efficiency_ramp_width", "ramp_70km", "ramp_80km"),
                                                                           "test_efficiency_of_the_default"]),
    "hard lower corner": ("smooth_max_c1(x, 0.0, width)", "fmax_gf10(x, 0.0)", hard("efficiency_ramp_width", "ramp_70km")),
    "hard upper corner": ("smooth_min_c1(smooth_max_c1(x, 0.0, width), 1.0, width)", "fmin_gf10(smooth_max_c1(x, 0.0, width), 1.0)",
                          hard("efficiency_ramp_width", "ramp_80km")),
    "ramp band twice as wide": ("config.efficiency_ramp_width\n", "2.0 * config.efficiency_ramp_width\n",
                                ["test_outside_the_bands_the_default_is_icon", *exact("height 69950.0", "height 70040.0")]),
    "hard clip": ("if config.positive_part_rel_width:", "if False:", [*hard("positive_part_rel_width", "clip", "clip_conserving"), "test_what_a_layer_keeps"]),
    "clip band twice as wide": ('Switches({"positive_part_rel_width": config.positive_part_rel_width})',
                                'Switches({"positive_part_rel_width": 2.0 * config.positive_part_rel_width})',
                                ["test_outside_the_bands_the_default_is_icon", "test_what_a_layer_keeps", *exact("clip -0.98", "clip -0.995")]),
    "clip measured against the vapour alone": ("jnp.abs(m) + jnp.abs(dm)", "jnp.abs(m)", exact("clip -0.985", "clip -0.995")),
    "sign of the clipped part": ("created = left - kept", "created = kept - left", exact("clip -0.995", "clip -1.5")),
    "smooth clip not in the column sum": ("- created_k", "- jnp.where(created_k < 0.0, created_k, 0.0)",
                                          ["test_water_budget_of_the_default", *exact("clip -0.995", "conserving, in the band")]),
    "change after the clip as ICON's": ("-m, dm - created)", "-m, dm)", ["test_water_budget_of_the_default", *exact("clip -0.995")]),
    "empty layer to rounding": ("jnp.where((left <= 0.0) & (size > 0.0), -m, dm - created)", "dm - created", ["test_outside_the_bands_the_default_is_icon"]),
    "dry layer without a derivative": ("(left <= 0.0) & (size > 0.0)", "left <= 0.0", ["test_a_dry_layer_can_gain_vapour"]),
    "hard floor": ("max_rel(total_m, _VAPOUR_FLOOR, width) if width", "max_rel(total_m, _VAPOUR_FLOOR, width) if False",
                   hard("limiter_rel_width", "column_floor")),
    "floor band twice as wide": ("width = config.limiter_rel_width\n", "width = 2.0 * config.limiter_rel_width\n",
                                 ["test_outside_the_bands_the_default_is_icon", *exact("column at 0.985 floors", "column at 1 floors")]),
    "floor detached": ("max_rel(total_m, _VAPOUR_FLOOR, width) if width", "max_rel(jax.lax.stop_gradient(total_m), _VAPOUR_FLOOR, width) if width",
                       exact("column at 1 floors", "column at 1.5 floors")),
    "ICON's Hall term": ("if config.hall_expm1:", "if False:",
                         ["test_55_km", *exact("55 km +0e+00 m2/s2"), "test_values_and_vjp_are_finite_in_every_banked_column[iondrag_55km-float64]",
                          "test_values_and_vjp_are_finite_in_every_banked_column[iondrag_edges-float32]"]),
    "Hall term: 0/0 in the derivative": ("z_or_1 = jnp.where(at_base, 1.0, z)", "z_or_1 = z", exact("55 km +0e+00 m2/s2")),
    "Hall term: linear in height": ("* (x * x) * ratio", "* x * ratio", [*exact("55 km +1e+04 m2/s2", "55 km -1e+04 m2/s2"),
                                                                                *exact("ion drag at 25 km", dtype="float32")]),
    "Hall term: exp for expm1": ("jnp.expm1(z_or_1)", "jnp.exp(z_or_1)", exact("55 km +1e+04 m2/s2", "55 km +1e+06 m2/s2")),
    "Hall term detached": ("* (x * x) * ratio", "* jax.lax.stop_gradient(x * x * ratio)", exact("55 km +1e+04 m2/s2")),
    "viscosity detached": ("_log(1.0 / constants.T_freeze * mean(temperature))", "_log(jax.lax.stop_gradient(1.0 / constants.T_freeze * mean(temperature)))",
                           ["test_gradient_of_the_composed_step", "test_check_grads_of_every_function[vdfmol_options-]"]),
    "another default": ("efficiency_ramp_width: float = 0.01", "efficiency_ramp_width: float = 0.02",
                        ["test_defaults_and_hard_limit", *hard("efficiency_ramp_width")]),
    "widths not checked": ('        validate_smoothing_width(f"IconUpatmoDragConfig.{name}", width)\n', "",
                           [t for f in ("efficiency_ramp_width", "positive_part_rel_width", "limiter_rel_width")
                            for t in (f"test_illegal_widths_are_refused[{f}--0.01]", f"test_a_traced_width_is_refused[{f}]")]),
    "wide bands allowed": ("if width > 1.0:", "if False:", ["test_illegal_widths_are_refused[efficiency_ramp_width-1.01]"]),
    "vapour update does not check": ('``limiter_rel_width``)."""\n    validate_config(config)\n', '``limiter_rel_width``)."""\n',
                                     ["test_illegal_widths_are_refused[efficiency_ramp_width-1.01]"]),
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
