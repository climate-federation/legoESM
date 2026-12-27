"""RULE 5 gaps of radiation/icon_aes_rad_host.py: smooth default minus ICON's hard form.

    python smooth_gaps.py FIXTURE_DIR OUT.json        (run by tests/atmosphere/conftest.py icon_gaps.measure)

``{arm: {case: {output: {column: gap}}}}`` with only non-zero gaps stored.  Arms: every width field alone at its
default (the others 0) and ``all``.  A column's gap is max|default - hard| / max|hard| over its levels (or
g-points), the plain difference where the hard column is 0 (vote V37).  Cases: the banked oracle fixtures (whole
driver and leaves; there the hard form is bitwise ICON with glibc's functions and the fixed XLA flags, except one subnormal cell, compare_port.py;
here XLA's own functions run, with which, under the fixed XLA flags, the tanh gas profiles differ by up to 2.1e-14
relative) and ``probe_*``, the switches of SWITCHES at four points inside their band, one point per column, where the
reference is the hard form of the port.
"""
import importlib.util
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics.radiation import icon_aes_rad_host as host

_spec = importlib.util.spec_from_file_location("rad_host_compare_port", Path(__file__).with_name("compare_port.py"))
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)

DEFAULT = host.IconAesRadHostConfig()
ARMS = {k: {**cp.HARD, k: getattr(DEFAULT, k)} for k in host.WIDTH_FIELDS}
ARMS["all"] = {k: getattr(DEFAULT, k) for k in host.WIDTH_FIELDS}
SMOOTHED_LEAVES = ("clamp_", "cloud_mass", "particle_size", "cloud_profiles")
POINTS = np.array([0.2, 0.4, 0.6, 0.8])            # position inside the band, 0 and 1 = its joins

PLAY = (1.005183574463, 109663.31584284606)        # Pa, limits of ICON's gas table (chain_inputs.npz spec_*)
TEMP = (100.0, 355.0)                              # K
RADII = (2.5, 21.5, 10.0, 180.0)                   # micron
_M_AIR = 100.0                                     # kg/m^2
_Q = 1.0e-4                                        # kg/kg


def _radii(cfg, zlwp=20.0, ziwp=20.0, cdnc=1.0e8, reff_ice=4.0e-5):
    a = [jnp.broadcast_to(jnp.asarray(v), (POINTS.size, 1)) for v in (zlwp, ziwp, cdnc, reff_ice, 500.0)]
    no = jnp.zeros(POINTS.size, bool)
    return host.prepare_cloud_particle_size_for_optics(cfg, RADII, *a, no, no)


def _droplet_path(radius):
    """Liquid water path [g/m^2] that gives this droplet radius over sea (dz 500 m, 1e8 droplets/m^3)."""
    return (radius / (host._DROPLET_PREFACTOR * host._ZKAP_MRTM)) ** 3 * 500.0 * 1.0e8


def _gas(gas, cfg, vmr):
    p, q = jnp.full_like(vmr, 5.0e4), vmr / host._MMR2VMR.get(gas, 1.0)
    if gas == "ozone_input":
        return host.gas_profiles(cfg._replace(irad_o3=4), p, p, o3_vmr=vmr)["o3"]
    return host.gas_profiles(cfg._replace(irad_co2=1, irad_o3=1), p, q, q_co2=q, q_o3=q)[gas]


def _source(cfg, mu):
    lims = np.stack([np.arange(12.0), np.arange(12.0) + 1.0]) * 3000.0
    spec = host.IconAesSpectral(lims, np.stack([np.arange(1, 13)] * 2), np.ones(12), 1, *PLAY, *TEMP, RADII, RADII)
    return host.solar_source(cfg, spec, jnp.full(12, 100.0), mu[:, 0])


# switch -> (width field, lower join, upper join, function(cfg, x)); x has one band point per column
_HALF = 0.5 * DEFAULT.limiter_rel_width            # max_rel / min_rel: |a - b| < width (|a| + |b|) / 2
UP, DOWN = (1 + _HALF) / (1 - _HALF), (1 - _HALF) / (1 + _HALF)     # joins relative to the limit
CMP = DEFAULT.comparison_rel_width
SWITCHES = {
    "plev_floor": ("pressure_width_Pa", 0.0, 0.01, lambda c, x: host.clamp_pressure(c, x, 0.0, 1.0e6)),
    "plev_cap": ("limiter_rel_width", 1.0e6 * DOWN, 1.0e6 * UP,
                 lambda c, x: host.clamp_pressure(c, x, 0.0, 1.0e6)),
    "play_floor": ("limiter_rel_width", PLAY[0] * DOWN, PLAY[0] * UP,
                   lambda c, x: host.clamp_pressure(c, x, *PLAY)),
    "play_cap": ("limiter_rel_width", PLAY[1] * DOWN, PLAY[1] * UP,
                 lambda c, x: host.clamp_pressure(c, x, *PLAY)),
    "temperature_floor": ("temperature_width_K", 99.95, 100.05, lambda c, x: host.clamp_temperature(c, x, *TEMP)),
    "temperature_cap": ("temperature_width_K", 354.95, 355.05, lambda c, x: host.clamp_temperature(c, x, *TEMP)),
    "mu0_floor": ("cos_zenith_width", 1.0e-10, 1.0e-3, lambda c, x: host.limit_cos_zenith(c, x)),
    "mu0_cap": ("cos_zenith_width", 0.999, 1.0, lambda c, x: host.limit_cos_zenith(c, x)),
    "day_night": ("cos_zenith_width", 0.0, 1.0e-3, _source),
    "cloud_mask": ("presence_width", 9.0e-9, 1.0e-8, lambda c, x: host.cloud_profiles(
        c, x, jnp.zeros_like(x), jnp.full_like(x, _M_AIR), 0)[0]),
    "liquid_floor": ("positive_part_rel_width", 0.0, 0.01 * _Q, lambda c, x: host.cloud_profiles(
        c, x, _Q - x, jnp.full_like(x, _M_AIR), 0)[0]),
    "ice_floor": ("positive_part_rel_width", 0.0, 0.01 * _Q, lambda c, x: host.cloud_profiles(
        c, _Q - x, x, jnp.full_like(x, _M_AIR), 0)[1]),
    "vapour_floor": ("vmr_width", 0.0, 1.0e-9, lambda c, x: _gas("h2o", c, x)),
    "co2_tracer_floor": ("vmr_width", 0.0, 1.0e-9, lambda c, x: _gas("co2", c, x)),
    "o3_tracer_floor": ("vmr_width", 0.0, 1.0e-9, lambda c, x: _gas("o3", c, x)),
    "o3_input_floor": ("vmr_width", 0.0, 1.0e-9, lambda c, x: _gas("ozone_input", c, x)),
    "path_threshold": ("comparison_rel_width", 1.0e-7, 1.0e-7 * (1 + CMP) / (1 - CMP),
                       lambda c, x: host.prepare_cloud_mass_for_optics(c, x, x)[0]),
    "ice_radius_gate": ("comparison_rel_width", 0.0, CMP * 1.0e-4, lambda c, x: _radii(c, ziwp=x)[1]),
    "ice_radius_floor": ("limiter_rel_width", 1.0e-5 * DOWN, 1.0e-5 * UP, lambda c, x: _radii(c, reff_ice=x)[1]),
    "ice_radius_cap": ("limiter_rel_width", 1.8e-4 * DOWN, 1.8e-4 * UP, lambda c, x: _radii(c, reff_ice=x)[1]),
    "droplet_radius_floor": ("limiter_rel_width", _droplet_path(2.5 * DOWN), _droplet_path(2.5 * UP),
                             lambda c, x: _radii(c, zlwp=x)[0]),
    "droplet_radius_cap": ("limiter_rel_width", _droplet_path(21.5 * DOWN), _droplet_path(21.5 * UP),
                           lambda c, x: _radii(c, zlwp=x)[0]),
}


def band_points(name, t=POINTS):
    _, lo, hi, _ = SWITCHES[name]
    return lo + jnp.asarray(t)[:, None] * (hi - lo)


def chain_outputs(z, widths):
    a, static = cp.chain_arguments(z)
    i = host.icon_aes_radiation_inputs(cp.config(z, widths), cp.spectral(z), **a, **static)
    out = {f"vmr_{g}": v for g, v in i.vmr.items()} | {k: getattr(i, k) for k in ("play", "plev", "tlay", "tlev", "mu0", "toa_flux")}
    for band, cloud in (("lw", i.lw_cloud), ("sw", i.sw_cloud)):
        out |= {f"{band}_{k}": v for k, v in cloud._asdict().items()}
    return out


def cases(fixdir):
    """``(case, function(widths) -> {output: (column, ...)})``."""
    for name in cp.chain_names(fixdir):
        z = cp.load_case(fixdir, name)
        yield name, lambda w, z=z: chain_outputs(z, w)
    for name in ("leaf_default", "leaf_edge"):
        for tag, (i, dim, _) in cp.leaf_fixtures(dict(np.load(Path(fixdir) / f"{name}.npz"))).items():
            if tag.startswith(SMOOTHED_LEAVES):
                yield f"{name}/{tag}", lambda w, tag=tag, i=i, dim=dim: cp.run_leaf(
                    tag, i, dim, host.IconAesRadHostConfig(**w), lambda f: f)
    for name, (_, _, _, fn) in SWITCHES.items():
        yield f"probe_{name}", lambda w, name=name, fn=fn: {"value": fn(host.IconAesRadHostConfig(**w), band_points(name))}


def column_gap(smooth, hard):
    smooth, hard = (np.asarray(x).reshape(np.shape(x)[0], -1) for x in (smooth, hard))
    if not (np.isfinite(smooth).all() and np.isfinite(hard).all()):
        raise SystemExit("non-finite value in a gap measurement")
    gap, peak = np.abs(smooth - hard).max(axis=1), np.abs(hard).max(axis=1)
    return np.divide(gap, peak, out=gap.copy(), where=peak > 0)


def gaps(fixdir):
    out = {arm: {} for arm in ARMS}
    for name, run in cases(fixdir):
        hard = run(cp.HARD)
        for arm, widths in ARMS.items():
            smooth = run(widths)
            found = {k: {str(c): float(g) for c, g in enumerate(column_gap(smooth[k], hard[k])) if g != 0.0} for k in hard}
            out[arm][name] = {k: v for k, v in found.items() if v}
    return out


def report(g):
    for arm, by_case in g.items():
        for kind in ("chain_", "leaf_", "probe_"):
            worst = {}
            for case, outs in by_case.items():
                if case.startswith(kind):
                    for k, cols in outs.items():
                        name = f"{case[6:]}" if kind == "probe_" else k
                        worst[name] = max(worst.get(name, 0.0), *cols.values())
            print(f"GAP {arm} {kind[:-1]}: " + (", ".join(f"{k} {v:.3e}" for k, v in sorted(worst.items())) or "none"))


def main():
    fixdir, out = sys.argv[1:]
    assert jax.config.jax_enable_x64, "run with JAX_ENABLE_X64=1"
    g = gaps(fixdir)
    report(g)
    Path(out).write_text(json.dumps(g, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
