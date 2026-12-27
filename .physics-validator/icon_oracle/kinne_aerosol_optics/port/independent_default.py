"""The smooth default (radiation/icon_kinne_aerosol.py) against a second implementation, and scans of its ramps.

    JAX_ENABLE_X64=1 python independent_default.py BANK_DIR

1. ``reference``: plain numpy loops written from the Fortran and from the switch table of RULES.md, not from the
   port's code; compared with the port at its default widths on every date and column of the bank.
2. ``scan``: one height, one column or one optical depth moved through a ramp in 4000 steps, at the default and
   in the hard limit.  The largest step of a function without a jump halves with the spacing.
3. ``float32_lookup``: slope of a layer's optical depth in height at every float32 height of one lookup ramp.

It prints numbers and judges nothing: exit status 0 unless a result is not finite.
"""
import argparse
import importlib.util
import math
import pathlib

import jax
import jax.numpy as jnp
import numpy as np

_spec = importlib.util.spec_from_file_location("icon_kinne_compare_port",
                                               pathlib.Path(__file__).with_name("compare_port.py"))
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)

PORT = cp.load_port()
DEFAULT = PORT.IconKinneConfig()
HARD = PORT.IconKinneConfig(**PORT.ICON_KINNE_HARD_LIMIT)


def quintic(t):
    return 0.0 if t <= 0 else 1.0 if t >= 1 else t**3 * (t * (6 * t - 15) + 10)


def cubic(t):
    return 0.0 if t <= 0 else 1.0 if t >= 1 else t * t * (3 - 2 * t)


def layer_weights(profile, zf, dz, dz_clim):
    """One column, one mode: share of the column optical depth in each layer, lowest layer first."""
    def table(level):
        return 0.0 if level > 40 else profile[max(level, 1) - 1]

    seen = []
    for z in zf[::-1]:
        below = math.floor(z / dz_clim)  # the edge to level below + 1 lies at below + 1/2
        share = quintic((z / dz_clim - (below + 0.5)) / DEFAULT.level_width + 0.5)
        seen.append((1 - share) * table(below) + share * table(below + 1))
    thickness = dz[::-1]
    integral = sum(p * t for p, t in zip(seen, thickness, strict=True))
    if integral <= 0:
        return [0.0] * len(seen)
    whole = dz_clim * profile.sum()
    fade = quintic(integral / (DEFAULT.overlap_rel_width * whole)) if whole > 0 else 1.0
    return [fade * t * p / integral for p, t in zip(seen, thickness, strict=True)]


def reference(z, d):
    """The four results of date ``d`` of a banked case."""
    first = int(z["out_state_month_beg"])
    m1, m2 = (int(z[f"out_tiw_month{i}_index"][d]) - first for i in (1, 2))
    w1, w2 = (float(z[f"out_tiw_weight{i}"][d]) for i in (1, 2))
    coupler = int(z["set_from_coupler"]) == 1
    t = {}
    for name in PORT.IconKinneTables._fields:
        x = z[f"out_tab_{name}"]
        t[name] = x[..., 0] if coupler else w1 * x[..., m1] + w2 * x[..., m2]
    dz_clim = float(z["out_dz_clim"])
    q_c, q_f = (np.array([layer_weights(p, zf, dz, dz_clim) for p, zf, dz in
                          zip(t[f"z_km_aer_{mode}_mo"], z["in_zf"], z["in_dz"], strict=True)])[..., None]
                for mode in "cf")
    band = {name: x[:, None, :] for name, x in t.items()}
    tau_c, tau_f = band["aod_c_s"] * q_c, band["aod_f_s"] * q_f
    tau = tau_c + tau_f
    scattering = tau_c * band["ssa_c_s"] + tau_f * band["ssa_f_s"]
    asymmetry = tau_c * band["ssa_c_s"] * band["asy_c_s"] + tau_f * band["ssa_f_s"] * band["asy_f_s"]
    piz, cg = np.ones_like(tau), np.zeros_like(tau)
    for i in np.ndindex(tau.shape):
        if tau[i] != 0:
            fade = cubic(abs(tau[i]) / DEFAULT.tau_width)
            piz[i] = 1 - fade + fade * scattering[i] / tau[i]
        if scattering[i] != 0:
            cg[i] = cubic(abs(scattering[i]) / DEFAULT.tau_width) * asymmetry[i] / scattering[i]
    return {"tau_sw": tau, "piz_sw": piz, "cg_sw": cg, "tau_lw": q_c * (1 - band["ssa_c_f"]) * band["aod_c_f"]}


def compare_with_reference(bank):
    worst = {}
    for case, z in bank.items():
        dates = range(z["out_tau_sw"].shape[0])
        got = cp.run_port(PORT, z, dates, widths=DEFAULT._asdict())
        for d in dates:
            for name, ref in reference(z, d).items():
                if not (np.isfinite(ref).all() and np.isfinite(got[name][d]).all()):
                    cp.refuse(f"{case} {name}: not finite at the default")
                error = np.abs(got[name][d] - ref).max() / np.abs(ref).max()
                worst[case, name] = max(worst.get((case, name), 0.0), error)
    for (case, name), error in sorted(worst.items(), key=lambda kv: -kv[1])[:4]:
        print(f"reference {case} {name}: largest difference {error:.3e} of the field's maximum")
    print(f"RESULT independent default: worst {max(worst.values()):.3e} over {len(worst)} case-quantity pairs")


def scan(name, f, start, stop):
    u = jnp.linspace(start, stop, 4001)
    for label, config in (("default", DEFAULT), ("hard", HARD)):
        def g(x, config=config):
            return f(x, config)
        value, slope = np.asarray(jax.vmap(g)(u)), np.asarray(jax.vmap(jax.grad(g))(u))
        step, step2 = (np.abs(np.diff(value[::n])).max() for n in (1, 2))
        kink, kink2 = (np.abs(np.diff(slope[::n])).max() for n in (1, 2))
        print(f"RESULT scan {name}, {label}: range {value.min():.4g}..{value.max():.4g}, largest step {step:.3e} "
              f"({step2:.3e} at twice the spacing), of the slope {kink:.3e} ({kink2:.3e})")


def scans(z):
    first = int(z["out_state_month_beg"])
    tables = PORT.IconKinneTables(*(jnp.asarray(z[f"out_tab_{f}"]) for f in PORT.IconKinneTables._fields))
    date = (float(z["out_dz_clim"]), *(int(z[f"out_tiw_month{i}_index"][0]) - first for i in (1, 2)),
            *(float(z[f"out_tiw_weight{i}"][0]) for i in (1, 2)))
    zf, dz = jnp.asarray(z["in_zf"]), jnp.asarray(z["in_dz"])

    def run(col, config, zf=zf, **moved):
        one = PORT.IconKinneTables(*(x[col:col + 1] for x in tables))
        one = one._replace(**{k: jnp.full_like(getattr(one, k), v) for k, v in moved.items()})
        return PORT.set_bc_aeropt_kinne(zf[col:col + 1], dz[col:col + 1], one, *date, from_coupler=False, config=config)

    def layer_at(height, config, level=5):
        out = run(0, config, zf=zf.at[0, level].set(height))
        return jnp.sum(out.tau_sw_vr[0, zf.shape[1] - 1 - level])

    scan("optical depth of a layer across the edge at 3250 m", layer_at, 3245.0, 3255.0)
    scan("optical depth of a layer across the table top, 20250 m", layer_at, 20245.0, 20255.0)
    scan("optical depth of a layer below the first edge", layer_at, -600.0, 700.0)
    scan("optical depth of column 2 lifted through the table top",
         lambda x, config: jnp.sum(run(2, config, zf=zf + x).tau_sw_vr), -600.0, 300.0)
    for name in ("piz_sw_vr", "cg_sw_vr"):
        scan(f"{name} against the column optical depth",
             lambda x, config, name=name: getattr(run(3, config, aod_c_s=x, aod_f_s=x), name)[0, 10, 0], 0.0, 1e-4)


def float32_lookup():
    """The ramp at 39.5 levels of 512 m: the upper of two layers moves, the profile fills levels 38 and 39."""
    def depth(height, dtype):
        def band(value):
            return jnp.full((1, 1, 1), value, dtype)
        profile = jnp.zeros((1, 40, 1), dtype).at[0, 37:39].set(1.0)
        tables = PORT.IconKinneTables(band(1.0), band(0.9), band(0.7), band(0.0), band(0.9), band(0.6), band(0.1),
                                      band(0.4), profile, profile)
        zf = jnp.stack([height, jnp.asarray(19714.5546875, dtype)])[None]
        return PORT.set_bc_aeropt_kinne(zf, jnp.full((1, 2), 512.0, dtype), tables, 512.0, 0, 0, 1.0, 0.0,
                                        from_coupler=False).tau_sw_vr[0, 1, 0]

    heights = np.unique(np.linspace(20221.0, 20227.0, 20000).astype(np.float32))

    def slope(dtype):
        return np.asarray(jax.vmap(jax.grad(lambda x: depth(x, dtype)))(jnp.asarray(heights, dtype)), np.float64)

    slope32, slope64 = slope(jnp.float32), slope(jnp.float64)
    error, peak = np.abs(slope32 - slope64).max(), np.abs(slope64).max()
    print(f"RESULT float32 lookup ramp: {heights.size} heights, peak slope {peak:.4g} per m, largest float32 "
          f"slope error {error:.3g} per m = {error / peak:.2g} of the peak")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bank", type=pathlib.Path)
    args = parser.parse_args()
    if not jax.config.read("jax_enable_x64"):
        cp.refuse("JAX_ENABLE_X64=1 is required: the oracle is real(8)")
    bank = cp.load_bank(args.bank)
    compare_with_reference(bank)
    scans(bank["ramps"])
    float32_lookup()


if __name__ == "__main__":
    main()
