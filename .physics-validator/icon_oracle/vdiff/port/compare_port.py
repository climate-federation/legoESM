"""Stage-by-stage comparison with the banked, compiled ICON column oracle."""
import argparse
from contextlib import contextmanager
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.atmosphere.physics.turbulence import icon_vdiff as vdiff

ORACLE = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ORACLE.parent))
from vdiff.fixtures import BOUNDARY, CASES, FC, FULL, HALF, IAES, OPTIONS, PARAMS, SURFACE, TILE  # noqa: E402

# Reuse the AES oracle's libm callbacks and ordered ULP metric.
AES_COMPARE = ORACLE.parent / "aes_muphys" / "port" / "compare_port.py"
spec = spec_from_file_location("aes_compare", AES_COMPARE)
aes_compare = module_from_spec(spec)
spec.loader.exec_module(aes_compare)

WIDTHS = (
    "limiter_rel_width", "ri_width", "temperature_width_K", "cbl_energy_width",
    "cbl_height_width_m", "presence_width",
)
MISMATCH_EXIT = 4


def unpack(a, keys):
    return dict(zip(keys, jnp.moveaxis(jnp.asarray(a), -1, 0)))


def inputs(data, cfg):
    col = vdiff.IconVdiffColumn(
        **unpack(data["full"], FULL), **unpack(data["half"], HALF), **unpack(data["fc"], FC),
        tracers=jnp.asarray(data["tracers"]), tracer_emissions=jnp.asarray(data["emissions"]),
    )
    tile = unpack(data["tile"], TILE)
    surface = vdiff.IconVdiffSurface(**unpack(data["sfc"], SURFACE), kh_tile=tile["kh_tile"])
    boundary = unpack(data["boundary"], BOUNDARY)
    params = dict(zip(PARAMS, map(float, data["params"])))
    options = dict(zip(OPTIONS, map(int, data["options"])))
    cfg = cfg._replace(lmix_max=params["lmix_max"])
    return col, surface, tile, boundary, params, options, cfg


def closure_options(params, options):
    iaes = options["iforcing"] == IAES
    isrfc_type = options["isrfc_type"]
    return dict(
        iaes=iaes, isrfc_type=isrfc_type, ufric=params["ufric"] if isrfc_type == 1 else None,
        angular_velocity=params["angular_velocity"], top_height=params["top_height"] if iaes else None,
    )


def stages(column, surface, tile, boundary, params, options, cfg):
    dt = params["dt"]
    down = vdiff.vdiff_down(column, surface, dt, cfg, **closure_options(params, options))
    x = down.exchange
    rhs_setup, rhs_bottom = vdiff.rhs_setup(
        column, x.heat, down.tte, down.thvar, down.matrix,
        1.0 / column.mass, dt, tile["kh_tile"].shape[-1],
    )
    fixed_fluxes = options["isrfc_type"] == 1
    e, f, a_richt, b_richt = vdiff.matrix_to_richtmyer_coeff(
        down.matrix, down.rhs, dt, boundary["delz"], down.matrix_bottom, down.rhs_bottom,
        isrfc_type=options["isrfc_type"], idx_land=options["land"] - 1 if options["land"] else None,
        pcair=boundary["pcair"], pcsat=boundary["pcsat"],
        shflx=params["fixed_shflx"] if fixed_fluxes else None,
        lhflx=params["fixed_lhflx"] if fixed_fluxes else None,
    )
    em, fu, fv = vdiff.vdiff_get_richtmyer_coeff_momentum(
        down.matrix, down.rhs, down.factor_surface, tile["km_tile"], column.mass,
    )
    flux = vdiff.vdiff_surface_flux(dt, down.factor_surface, tile["km_tile"], em, fu, tile["surface_u"])
    rhs = vdiff.vdiff_update_boundary(
        dt, column.mass[..., -1], boundary["heat_flux"], boundary["qv_flux"], down.matrix,
        down.matrix_bottom, x.heat[..., -1], column.qv[..., -1], down.rhs,
        uflx=boundary["u_flux"] if options["has_u_flux"] else None,
        vflx=boundary["v_flux"] if options["has_v_flux"] else None,
    )
    idx_water = options["water"] - 1
    solution, tend = vdiff.vdiff_up(
        column, down, rhs, dt, tile["km_tile"], tile["fraction"], boundary["ocean_u"],
        boundary["ocean_v"], tile["wstar_tile"], tile["roughness_tile"], cfg,
        idx_water=idx_water if idx_water < tile["fraction"].shape[-1] else None,
    )
    tke = vdiff.vdiff_get_tke(tend.tte, down.ri, cfg)
    mixed = vdiff.vdiff_mixed_time_value(column.v, column.u)
    return {
        "interior": jnp.stack((x.thvar, x.tte, x.km, x.kh, x.kv, x.kte, x.kth, x.factor,
                               x.ri, x.mixlen), axis=-1),
        "scalar": jnp.stack((x.cbl_height, x.theta_bottom, x.thetav_bottom, x.thetal_bottom,
                             x.qsat_bottom, x.latent_heat_bottom, down.factor_surface), axis=-1),
        "heat": x.heat,
        "down": jnp.stack((down.ri, down.mixlen, down.tte, down.thvar), axis=-1),
        "a": down.matrix, "a_bottom": down.matrix_bottom, "b_setup": rhs_setup, "b_bottom": rhs_bottom,
        "b": down.rhs, "ab_richt": a_richt, "bb_richt": b_richt,
        "richt": jnp.stack((e[..., 0], f[..., 0], e[..., 1], f[..., 1]), axis=-1),
        "momentum": jnp.stack((em, fu, fv), axis=-1), "flux": flux, "b_boundary": rhs,
        "solution": solution,
        "tendency": jnp.stack((tend.u, tend.v, tend.heat, tend.qv, tend.ql, tend.qi, tend.qvar,
                               tend.tte, tend.thvar), axis=-1),
        "tr_tendency": tend.tracers, "diagnostics": jnp.stack((tend.kinetic_dissipation, tend.roughness), axis=-1),
        "z0tile": tend.roughness_tile, "tke": tke,
        "times": jnp.stack((mixed, vdiff.vdiff_new_time_value(mixed, column.u),
                            vdiff.vdiff_new_time_value(solution[..., 0], column.u, scaled=True)), axis=-1),
    }


def run_port(data, cfg, *, jit=False):
    column, surface, tile, boundary, params, options, cfg = inputs(data, cfg)

    def evaluate(column, surface, tile, boundary):
        return stages(column, surface, tile, boundary, params, options, cfg)

    if jit:
        return jax.jit(evaluate)(column, surface, tile, boundary)
    with jax.disable_jit():
        return evaluate(column, surface, tile, boundary)


# Output fields are split by entry point, with the intermediate stages of
# both composites compared as well as their final outputs.
def routine_outputs(data):
    tendency = tuple(data[key] for key in ("tendency", "tr_tendency", "diagnostics", "z0tile"))
    return {
        "atm_exchange_coeff": (data["interior"], data["scalar"][:6], data["heat"]),
        "vdiff_down": (data["scalar"][6:], data["down"], data["a"], data["a_bottom"], data["b"], data["b_bottom"]),
        "matrix_setup_elim": (data["a"], data["a_bottom"]),
        "rhs_setup": (data["b_setup"], data["b_bottom"]),
        "rhs_elim": (data["b"],),
        "matrix_to_richtmyer_coeff": (data["ab_richt"], data["bb_richt"], data["richt"]),
        "vdiff_get_richtmyer_coeff_momentum": (data["momentum"],),
        "vdiff_surface_flux": (data["flux"],),
        "vdiff_update_boundary": (data["b_boundary"],),
        "rhs_bksub": (data["solution"],),
        "vdiff_tendencies": tendency,
        "vdiff_up": (data["solution"], *tendency),
        "vdiff_get_tke": (data["tke"],),
        "vdiff_mixed_time_value": (data["times"][..., 0],),
        "vdiff_new_time_value": (data["times"][..., 1:],),
    }


def banked(name):
    with np.load(ORACLE / "banked" / f"{name}.npz", allow_pickle=False) as z:
        return dict(z)


@contextmanager
def mode(libm, mutant):
    originals = vdiff._exp, vdiff._log, vdiff._pow, vdiff._CB
    try:
        if libm:
            vdiff._exp, vdiff._log, vdiff._pow = (
                aes_compare.glibc_hook(name, nargs)
                for name, nargs in (("exp", 1), ("log", 1), ("pow", 2))
            )
        if mutant:
            vdiff._CB *= 1.001
        yield
    finally:
        vdiff._exp, vdiff._log, vdiff._pow, vdiff._CB = originals


def compare(names, *, libm=True, mutant=False, detail=False):
    totals = {}
    with mode(libm, mutant):
        for name in names:
            bank = banked(name)
            port = {k: np.asarray(v) for k, v in run_port(bank, vdiff.ICON_VDIFF_HARD_LIMIT).items()}
            actual = routine_outputs(port)
            expected = routine_outputs(bank)
            for routine, arrays in actual.items():
                pairs = zip(arrays, expected[routine])
                stats = [aes_compare.stats(a, b) for a, b in pairs]
                mismatch = sum(s["n_not_bitwise"] for s in stats)
                ulp = max(s["max_ulp"] for s in stats)
                totals[routine] = (totals.get(routine, (0, 0))[0] + mismatch,
                                   max(totals.get(routine, (0, 0))[1], ulp))
            if detail:
                for key, a in port.items():
                    b = bank[key]
                    diff = np.argwhere(a.view(np.uint64) != b.view(np.uint64))
                    if diff.size:
                        i = tuple(diff[0])
                        print(f"{name}/{key}: {len(diff)} values; first {i}: {a[i]:.17g} != {b[i]:.17g}")
    for routine, (mismatch, ulp) in totals.items():
        print(f"RESULT {routine} max ULP = {ulp}, differing bits = {mismatch}")
    return all(n == 0 for n, _ in totals.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", action="store_true", help="Use native JAX exp/log/pow.")
    parser.add_argument("--mutant", action="store_true", help="Perturb the port's Louis coefficient by 0.1%.")
    parser.add_argument("--detail", action="store_true")
    parser.add_argument("cases", nargs="*", default=list(CASES))
    args = parser.parse_args()
    ok = compare(args.cases, libm=not args.native, mutant=args.mutant, detail=args.detail)
    print(f"RESULT {'mutant' if args.mutant else 'hard limit'} {'PASS' if ok else 'FAIL'} ({len(args.cases)} columns)")
    sys.exit(0 if ok else MISMATCH_EXIT)
