"""Control of the RULE 5 tests: each mutant of the port must fail tests/atmosphere/test_icon_aes_rad_host_smooth.py.

    MUTANT=1 python smooth_mutants.py [NAME ...]        (in a THROWAWAY tree: the module file is rewritten there, then restored)

Compare_port.py --mutants is the same control for the hard form.  Exit status 4 = a mutant passed every test.
"""
import inspect
import os
import re
import subprocess
import sys
from pathlib import Path

from legoesm.atmosphere.physics.radiation import icon_aes_rad_host as host

ROOT = Path(__file__).resolve().parents[4]
TEST = "tests/atmosphere/test_icon_aes_rad_host_smooth.py"
_RADII, _BLEND = "prepare_cloud_particle_size_for_optics", "modify_hydrometeor_conc_by_inhomogeneity"
# name -> (function, text, replacement)
MUTANTS = {
    # one smooth form replaced by ICON's hard one
    "plev_floor_hard": ("clamp_pressure", "if floor == 0:", "if True:"),
    "pressure_cap_hard": ("clamp_pressure", "if cap else", "if False else"),
    "temperature_hard": ("clamp_temperature", "if w == 0:", "if True:"),
    "mu0_hard": ("limit_cos_zenith", "if w == 0:", "if True:"),
    "day_night_hard": ("solar_source", '_switches(cfg).gt("cos_zenith_width", cos_zenith > 0.0, cos_zenith, 1.0)',
                       "cos_zenith > 0.0"),
    "cloud_mask_hard": ("cloud_profiles", 'sw.le("presence_width", q_cloud >= cfg.cqx, cfg.cqx - q_cloud, 1.0)',
                        "q_cloud >= cfg.cqx"),
    "cloud_floor_hard": ("cloud_profiles", "sw.pos(fmax_gf10(0.0, x), x, jnp.abs(q_cloud * m_air * frad))", "fmax_gf10(0.0, x)"),
    "gas_floor_hard": ("gas_profiles", "if from_state and width else", "if False else"),
    "gas_floor_hard_in_ozone_modes_5_6": ("gas_profiles", "irad in (1, 4, 5, 6)", "irad in (1, 4)"),
    "path_threshold_hard": ("prepare_cloud_mass_for_optics", "sw.cgt(xm > _CCWMIN, xm, _CCWMIN)", "xm > _CCWMIN"),
    "ice_gate_hard": (_RADII, 'sw.gt("comparison_rel_width", ziwp > 0.0, ziwp, _CCWMIN * _G_PER_KG)', "ziwp > 0.0"),
    "radius_limits_hard": (_RADII, "if width else hard", "if False else hard"),
    # a band moved or widened
    "cloud_mask_band_above_cqx": ("cloud_profiles", "cfg.cqx - q_cloud, 1.0", "1.1 * cfg.cqx - q_cloud, 1.0"),
    "mu0_floor_band_doubled": ("limit_cos_zenith", "_MU0_MIN, 1.0 / w)", "_MU0_MIN, 0.5 / w)"),
    # a table limit passed in the last bits
    "pressure_cap_two_bits_high": ("clamp_pressure", "jnp.asarray(high - ", "jnp.asarray(high * (1.0 + 4e-16) - "),
    # a guard removed
    "droplet_power_unmasked": (_RADII, "_pow(jnp.where(positive, ratio, 1.0), _THIRD)", "_pow(ratio, _THIRD)"),
    "droplet_underflow_unmasked": (_RADII, "liquid & (ratio != 0.0)", "liquid"),
    "droplet_underflow_hides_number_zero": (_RADII, "liquid & infinite, relmax", "positive & infinite, relmax"),
    "droplet_number_unmasked": (_RADII, "jnp.where(liquid & ~infinite, cdnc, 1.0)", "jnp.where(infinite, 1.0, cdnc)"),
    "droplet_number_zero": (_RADII, "infinite = cdnc == 0.0", "infinite = jnp.zeros(cdnc.shape, bool)"),
    "close_pressure_limits_accepted": ("clamp_pressure", "(floor if low == 0.0 else cap * lowest) + cap * high", "cap * (lowest + high)"),
    "level_offsets_not_in_the_check": ("clamp_pressure", "\"pressure\", lowest, high,", "\"pressure\", low, high,"),
    "level_offsets_not_in_the_band": ("clamp_pressure", "cap * lowest", "cap * low"),
    "level_offsets_counted_twice": ("clamp_pressure", "\"pressure\", lowest, high,", "\"pressure\", lowest, high - (n - 1) * eps,"),
    "zenith_bands_overlap_accepted": ("limit_cos_zenith", "2.0 * w", "0.0 * w"),
    "close_limits_accepted": ("_check_limits", "if band and", "if False and"),
    "invalid_droplet_number_hidden": (_RADII, "ratio != 0.0", "ratio > 0.0"),
    "nan_zenith_in_the_flux": ("solar_source", "as_weight(day, cos_zenith.dtype)[:, None]",
                               "(as_weight(day, cos_zenith.dtype) + 0.0 * cos_zenith)[:, None]"),
    "step_blend_accepted": (_BLEND, "and _switches(cfg).diff", "and False"),
    "negative_level_accepted": (_BLEND, "if k_lts < 0:", "if False:"),
    # a derivative lost
    "half_level_derivative": ("calculate_temperature_pressure", "(T_full[:, :-1] * p0", "(jax.lax.stop_gradient(T_full)[:, :-1] * p0"),
    "half_level_derivative_in_the_chain": ("icon_aes_radiation_inputs", "clamp_temperature(cfg, T_half,",
                                           "clamp_temperature(cfg, jax.lax.stop_gradient(T_half),"),
    "tanh_derivative": ("tanh_profile", "_log(pressure / vpp[1])", "_log(jax.lax.stop_gradient(pressure) / vpp[1])"),
    "blend_derivative": (_BLEND, "lts - cfg.cinhoml_del2)", "jax.lax.stop_gradient(lts) - cfg.cinhoml_del2)"),
    "partition_derivative": ("surface_flux_partition", "weight[:, None, None] * flux", "weight[:, None, None] * jax.lax.stop_gradient(flux)"),
}


def main():
    if os.environ.get("MUTANT") != "1":
        raise SystemExit("rewrites the module: run it with MUTANT=1 in a throwaway tree")
    path = Path(host.__file__)
    assert path.is_relative_to(ROOT), path
    original, missed, names = path.read_text(), [], sys.argv[1:] or list(MUTANTS)
    bodies = {fn: inspect.getsource(getattr(host, fn)) for fn, _, _ in MUTANTS.values()}       # before the file changes
    try:
        for name in names:
            fn, old, new = MUTANTS[name]
            body = bodies[fn]
            if body.count(old) != 1 or original.count(body) != 1:
                raise SystemExit(f"mutant {name}: {old!r} is not unique in {fn}")
            path.write_text(original.replace(body, body.replace(old, new)))
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rf", "--tb=no", "--maxfail=3", "-p", "no:cacheprovider", TEST],
                               cwd=ROOT, capture_output=True, text=True)
            failed = re.findall(r"^FAILED \S+?::(\S+)", r.stdout, re.M)
            print(f"SMOOTH MUTANT {name}: {'fails ' + ', '.join(failed) if failed else 'NOT CAUGHT'}", flush=True)
            if r.returncode != 1 or not failed:
                missed.append(name)
                print(r.stdout[-800:] + r.stderr[-800:], flush=True)
    finally:
        path.write_text(original)
    print(f"RESULT smooth mutants: {len(names) - len(missed)}/{len(names)} caught; missed: {missed or 'none'}")
    return 4 if missed else 0


if __name__ == "__main__":
    raise SystemExit(main())
