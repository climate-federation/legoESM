"""Can the tests of the smooth default fail?  One change of the port at a time, in a THROWAWAY tree.

    MUTANT=1 JAX_ENABLE_X64=1 python smooth_mutants.py      # from the root of the throwaway tree

Each mutant replaces one text of radiation/icon_tegen_aerosol.py (every switch made hard in turn, then single changes of
the smooth forms, the derivatives and the input checks) and must fail in every test of
tests/atmosphere/test_icon_tegen_aerosol_{smooth,oracle}.py named with it (only those are run; "[-0.01" stands for every
test whose name starts so).
The file is restored.  Exit status 0 only if every mutant is seen as recorded.
"""
import os
import pathlib
import re
import subprocess
import sys

MODULE = pathlib.Path("packages/atmosphere/legoesm/atmosphere/physics/radiation/icon_tegen_aerosol.py")
TESTS = "tests/atmosphere/test_icon_tegen_aerosol_{}.py"
GAP = "test_gap_to_icon_per_column_is_the_recorded_one"
SLOPE = "test_gradient_inside_the_band_at_the_default"
FINITE = "test_optical_depths_and_all_derivatives_are_finite"
ILLEGAL = "test_illegal_widths_are_refused"
EVERY = "test_derivative_with_respect_to_every_state_input"
WIDER = "test_gap_grows_with_the_width"
INOUT = "test_each_inout_array_keeps_its_own_values"
OPTIONS = "test_options_default_to_icons_namelist"
PLAIN = "test_climatology_needs_neither_options_nor_inout_arrays"
DUST_NAN = "test_nan_latitude_and_longitude_of_the_dust_factor"
SPECIES = "test_wrong_number_of_species_raises"
SIZES = "test_unsupported_sizes_raise"
IN_ORACLE_FILE = (INOUT, OPTIONS, PLAIN, DUST_NAN, SPECIES, SIZES)   # all others are in the smooth test file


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
    "arc at the end levels not tangent": (
        "(scaled[:, 1:] - scaled[:, :-1]), ((0, 0), (1, 1)))",
        "(scaled[:, 1:] - scaled[:, :-1]), ((0, 0), (1, 1)), mode=\"edge\")",
        [f"{GAP}[cams_level]", *(f"test_cams_slope_is_continuous_at_a_level[{k}]" for k in (0, 20))]),
    "arc over the thicker layer": ("jnp.minimum(layer", "jnp.maximum(layer", [f"{GAP}[cams_level]"]),
    "0/0 at k850 = nlev-1": ("jnp.where(same_level, 1.0, p_850 - p_low)", "(p_850 - p_low)",
                             [f"{FINITE}[tegen_nan_probe-float64]", f"{FINITE}[tegen_nan_probe-float32]"]),
    "0 for a NaN pressure": ("0.0 if width == 0 else jnp.nan", "0.0", ["test_nan_inputs_give_nan_at_the_default"]),
    "widths not checked": ('        validate_smoothing_width(f"IconTegenAerosolConfig.{name}", width)\n', "",
                           [f"{ILLEGAL}[-0.01", f"{ILLEGAL}[nan", f"{ILLEGAL}[True", f"{ILLEGAL}[False"]),
    "wide arcs allowed": ("if width > 1.0:", "if False:", [f"{ILLEGAL}[1.01"]),
    "another default": ("level_rel_width: float = 0.01", "level_rel_width: float = 0.02",
                        ["test_default_widths", f"{GAP}[cams_level]"]),
    "dust strength detached": ("config.tune_dust_abs * _DUST_FAC",
                               "jax.lax.stop_gradient(config.tune_dust_abs) * _DUST_FAC",
                               ["test_gradients_of_the_kernels_without_switches"]),
    "aerosol detached": ("ss, org, bc, so4, du = (aerosol[", "ss, org, bc, so4, du = (jax.lax.stop_gradient(aerosol)[",
                         [f"{EVERY}[tegen-aerosol]", f"{EVERY}[tegen-aer_mo1]", f"{EVERY}[tegen-aer_mo2]"]),
    "rescaling detached": ("rescale = (sfcpres / (cams_pres_in[:, -1] * sigmasfc))[:, None]",
                           "rescale = jax.lax.stop_gradient(sfcpres / (cams_pres_in[:, -1] * sigmasfc))[:, None]",
                           [f"{EVERY}[vinterp-pres_sfc]", f"{EVERY}[vinterp-cams_pres]"]),
    "stability detached": ("stability = jnp.where(same_level, 0.0, zdtdz",
                           "stability = jnp.where(same_level, 0.0, jax.lax.stop_gradient(zdtdz)",
                           [f"{EVERY}[tegen-temp]", f"{EVERY}[tegen-pres]"]),
    "plain humidity quotient": ("stable_div(qv * pres, (c[\"rdv\"] + c[\"one_m_rdv\"] * qv) * e_sat)",
                                "qv * pres / ((c[\"rdv\"] + c[\"one_m_rdv\"] * qv) * e_sat)",
                                ["test_dry_air_near_the_mesopause_has_finite_derivatives_in_single_precision"]),
    "the other INOUT array": ("jnp.where(prognostic, climatology, aercl)",
                              "jnp.where(prognostic, climatology, aerosol)",
                              [f"{INOUT}[i2daero_{s}-species{i}]" for i, s in enumerate(("dust", "seas", "anthro"), 1)]),
    "aercl lost without a switch": ("        aerosol = climatology\n", "        aerosol, aercl = climatology, aerosol\n",
                                    [f"{INOUT}[None-species0]"]),
    "INOUT arrays always required": ("    if not prognostic.any():", "    if not prognostic.any() and aerosol is not None:",
                                     [PLAIN]),
    "hard by default": ("= IconTegenAerosolConfig()) -> IconTegenAerosol:",
                        "= IconTegenAerosolConfig(**ICON_TEGEN_AEROSOL_HARD_LIMIT)) -> IconTegenAerosol:", [OPTIONS]),
    "CAMS width of its own": (
        "def vinterp_cams(pres, sfcpres, cams_pres_in, cams, *, config: IconTegenAerosolConfig = IconTegenAerosolConfig()",
        "def vinterp_cams(pres, sfcpres, cams_pres_in, cams, *, config=IconTegenAerosolConfig(level_rel_width=0.02)",
        [OPTIONS]),
    "width of the config ignored": (
        "return {switch: getattr(config, field) for", "return {switch: 0.01 * bool(getattr(config, field)) for",
        [f"{WIDER}[{p}]" for p in ("reference_pressure", "tropopause", "cams_level:inner")]),
    "switch on another width": ('"tropopause": "positive_part_rel_width"', '"tropopause": "limiter_rel_width"',
                                ["test_default_widths"]),
    "dust latitude, MIN order": ("fmin_gf10(fourth_power((_RAD2DEG * lat - _DUST_LAT0) / _DUST_DLAT), 1.0)",
                                 "fmin_gf10(1.0, fourth_power((_RAD2DEG * lat - _DUST_LAT0) / _DUST_DLAT))", [DUST_NAN]),
    "dust longitude, MIN order": ("fmin_gf10(1.0, fourth_power((_RAD2DEG * lon - _DUST_LON0) / _DUST_DLON))",
                                  "fmin_gf10(fourth_power((_RAD2DEG * lon - _DUST_LON0) / _DUST_DLON), 1.0)", [DUST_NAN]),
    "dust factor on by default": ("tune_dust_abs: float = 0.0", "tune_dust_abs: float = 1.0", [OPTIONS]),
    "six species accepted": ("x.shape[-1] != _NSPECIES", "x.shape[-1] < _NSPECIES",
                             [f"{SPECIES}[{k}]" for k in ("aer_mo1", "aer_mo2", "aerosol", "aercl")]),
    "more bands accepted": ("(n_bands_lw, n_bands_sw) != (_JPBAND, _JPSW)",
                            "(n_bands_lw or 0) < _JPBAND or (n_bands_sw or 0) < _JPSW", [SIZES]),
    "fewer mapping rows accepted": ("mapping.shape[0] != rows.stop - rows.start",
                                    "mapping.shape[0] > rows.stop - rows.start", [SIZES]),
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
            ids = sorted({f"{TESTS.format('oracle' if t.startswith(IN_ORACLE_FILE) else 'smooth')}::"
                          f"{t if t.endswith(']') else t.split('[')[0]}" for t in expected})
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
