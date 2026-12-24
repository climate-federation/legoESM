"""Can the tests of the smooth default fail?  One change of the port at a time, in a THROWAWAY tree.

    MUTANT=1 JAX_ENABLE_X64=1 python smooth_mutants.py      # from the root of the throwaway tree

Each mutant replaces one text of radiation/icon_tegen_aerosol.py (every switch made hard in turn, then single changes of
the smooth forms) and must fail in every test of tests/atmosphere/test_icon_tegen_aerosol_smooth.py named with it (only
those are run; "[-0.01" stands for every test whose name starts so).
The file is restored.  Exit status 0 only if every mutant is seen as recorded.
"""
import os
import pathlib
import re
import subprocess
import sys

MODULE = pathlib.Path("packages/atmosphere/legoesm/atmosphere/physics/radiation/icon_tegen_aerosol.py")
TESTS = "tests/atmosphere/test_icon_tegen_aerosol_smooth.py"
GAP = "test_gap_to_icon_per_column_is_the_recorded_one"
SLOPE = "test_gradient_inside_the_band_at_the_default"
FINITE = "test_optical_depths_and_all_derivatives_are_finite"
ILLEGAL = "test_illegal_widths_are_refused"


def hard(switch, *points):
    return [f"{GAP}[{switch}]", f"{GAP}[all_default]", *(f"{SLOPE}[{p}]" for p in points or (switch,))]


# name: (text that occurs once, its replacement, tests that must fail)
MUTANTS = {
    **{f"hard {s}": (f'width["{s}"])', "0)", hard(s))
       for s in ("reference_pressure", "stability_cap", "saturation", "growth_cap", "background", "stratosphere")},
    "hard stability_floor": ('if width["stability_floor"] == 0:', "if True:", hard("stability_floor")),
    "hard tropopause": ('if width["tropopause"] == 0:', "if True:", hard("tropopause")),
    "hard cams_level": ("if width == 0:\n        return out", "if True:\n        return out",
                        [*hard("cams_level", "cams_level:first", "cams_level:inner", "cams_level:last"),
                         "test_cams_slope_is_continuous_at_a_level"]),
    "arc not tangent": ("/ (4.0 * h)", "/ (2.0 * h)",
                        [f"{GAP}[cams_level]", "test_cams_slope_is_continuous_at_a_level"]),
    "arc over the thicker layer": ("jnp.minimum(layer", "jnp.maximum(layer", [f"{GAP}[cams_level]"]),
    "0/0 at k850 = nlev-1": ("jnp.where(same_level, 1.0, p_850 - p_low)", "(p_850 - p_low)",
                             [f"{FINITE}[tegen_nan_probe-float64]", f"{FINITE}[tegen_nan_probe-float32]"]),
    "0 for a NaN pressure": ("0.0 if width == 0 else jnp.nan", "0.0", ["test_nan_inputs_give_nan_at_the_default"]),
    "widths not checked": ('        validate_smoothing_width(f"IconTegenAerosolConfig.{name}", width)\n', "",
                           [f"{ILLEGAL}[-0.01", f"{ILLEGAL}[nan", f"{ILLEGAL}[True"]),
    "wide arcs allowed": ("if width > 1.0:", "if False:", [f"{ILLEGAL}[1.01"]),
    "another default": ("level_rel_width: float = 0.01", "level_rel_width: float = 0.02",
                        ["test_default_widths", f"{GAP}[cams_level]"]),
    "dust strength detached": ("config.tune_dust_abs * _DUST_FAC",
                               "jax.lax.stop_gradient(config.tune_dust_abs) * _DUST_FAC",
                               ["test_gradients_of_the_kernels_without_switches"]),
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
            ids = sorted({f"{TESTS}::{t if t.endswith(']') else t.split('[')[0]}" for t in expected})
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *ids],
                               capture_output=True, text=True)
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
