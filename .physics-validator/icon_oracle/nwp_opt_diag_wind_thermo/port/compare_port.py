"""JAX port (atmosphere/physics/icon_wind_thermo_diagnostics.py) vs the banked outputs of the compiled ICON routines.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python compare_port.py BANKED_DIR [--no-libm] [--cases CASE ...] [--mutants [SITE ...]]

Every output of every case, eager and under jit, with glibc ``exp`` / ``log`` / ``sin`` / ``asin`` / ``pow`` swapped in
(``--no-libm``: XLA's own).  BITWISE means NaN at the same places and every other value equal bit for bit, the sign of zero
included.  Exit 0 only if everything is bitwise, else 4.

``--mutants``: change ONE operation of the port at a time (MUTANTS; all of them, or the sites named), run the case that
can see it, and print which outputs stop being bitwise.  Exit 4 if every site was noticed, 5 if one was not; the unchanged
port must be bitwise on those cases first.
"""
import argparse
import importlib.util
import inspect
import os
import pathlib
import platform
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics import icon_cape_parcel as cp
from legoesm.atmosphere.physics import icon_wind_thermo_diagnostics as wt

MISMATCH_EXIT, SURVIVED_EXIT = 4, 5
CASES = ("alt", "calm_wind", "free_random", "low_start", "smooth_bands", "soundings", "thresholds")


def _sibling(scheme):
    """The comparison script of another ICON port."""
    path = pathlib.Path(__file__).resolve().parents[2] / scheme / "port" / "compare_port.py"
    spec = importlib.util.spec_from_file_location(f"{scheme}_compare_port", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cape = _sibling("nwp_cape_parcel")             # glibc_hook, bitwise, describe

# site -> (port function, the operation, its replacement, the case that sees it).  *_tie: the other side of an exact
# tie; *_order: the same formula evaluated in another order
MUTANTS = {
    "omega_sign": ("icon_omega", "-(rho", "(rho", "soundings"),
    "omega_order": ("icon_omega", "rho * _GRAV * _to_full(w)", "rho * (_GRAV * _to_full(w))", "soundings"),
    # lightning potential index
    "lpi_warm_tie": ("icon_lpi_column", "temp <= _TMELT", "temp < _TMELT", "thresholds"),
    "lpi_cold_tie": ("icon_lpi_column", "temp >= _TMELT", "temp > _TMELT", "thresholds"),
    "lpi_updraft_tie": ("icon_lpi_column", "w_c >= _LPI_W_MIN", "w_c > _LPI_W_MIN", "thresholds"),
    "lpi_first_level": ("icon_lpi_column", "_from(kstart, temp.shape[-1])", "_from(0, temp.shape[-1])", "low_start"),
    "lpi_ice_cut": ("icon_lpi_column", "fmax_gf10(0.0, qi)", "jnp.abs(qi)", "soundings"),
    "lpi_hail": ("icon_lpi_column", "qg if qh is None else qg + qh", "qg", "soundings"),
    "lpi_liquid_after_cut": ("icon_lpi_column", "q_g = _max(sw, fmax_gf10(0.0, q_g), 0.0, q_g, jnp.abs(q_g) + qgl + qhl) + qgl + qhl",
                             "q_g = fmax_gf10(0.0, q_g + qgl + qhl)", "free_random"),
    "lpi_order": ("icon_lpi_column", "w_c * w_c * charge * dz * graupel", "w_c * w_c * charge * graupel * dz", "soundings"),
    "lpi_sum_order": ("icon_lpi_column", "jnp.zeros_like(terms[0]), terms)", "jnp.zeros_like(terms[0]), terms, reverse=True)",
                      "soundings"),
    "lpi_fraction_tie": ("icon_lpi_environment", "updraft_fraction < ", "updraft_fraction <= ", "soundings"),
    # ceiling, shallow convection
    "ceiling_tie": ("icon_ceiling", "cover > _CLC_BASE", "cover >= _CLC_BASE", "thresholds"),
    "ceiling_accumulated": ("icon_ceiling", "_accumulated_cover(sw, clc, z_mc), z_sfc", "clc, z_sfc", "thresholds"),
    "ceiling_overlap": ("_accumulated_cover", "clc[..., 1:] / _max", "clc[..., :-1] / _max", "soundings"),
    "ceiling_first_level": ("icon_ceiling", "_from(kstart, clc.shape[-1])", "_from(0, clc.shape[-1])", "low_start"),
    "ceiling_highest": ("_lowest", "hit.shape[-1] - 1 - jnp.argmax(hit[..., ::-1], axis=-1)", "jnp.argmax(hit, axis=-1)",
                        "soundings"),
    "shallow_type": ("icon_shallow_convection_height", "ktype == _KTYPE_SHALLOW", "ktype >= _KTYPE_SHALLOW", "soundings"),
    # cell tracks
    "uh_lift": ("icon_updraft_helicity_max", "z_low < _UH_LIFT", "z_low <= _UH_LIFT", "alt"),
    "uh_top": ("icon_updraft_helicity_max", "bottom + z_high - z_low", "0.0 * bottom + z_high", "soundings"),
    "uh_downdraft": ("icon_updraft_helicity_max", "fmax_gf10(_to_full(w), 0.0)", "_to_full(w)", "soundings"),
    "magnitude_tie": ("_larger_magnitude", "jnp.abs(new) > jnp.abs(old)", "jnp.abs(new) >= jnp.abs(old)", "thresholds"),
    "vorw_depth": ("icon_vorticity_ctmax", "fmax_gf10(_VORW_TOP_MSL, ground + _VORW_DEPTH)", "ground + _VORW_TOP_MSL",
                   "soundings"),
    "w_ctmax_tie": ("icon_w_ctmax", "z_mc <= _W_CTMAX_TOP", "z_mc < _W_CTMAX_TOP", "thresholds"),
    "w_ctmax_level": ("icon_w_ctmax", "jnp.moveaxis(w[..., :-1]", "jnp.moveaxis(w[..., 1:]", "soundings"),
    "updraft_tie": ("icon_updraft_duration", ">= _W_UPDRAFT", "> _W_UPDRAFT", "thresholds"),
    "updraft_whole_seconds": ("icon_updraft_duration", "float(math.trunc(dt))", "dt", "alt"),
    "updraft_neighbors": ("icon_updraft_duration", "or_(or_(now, updraft), _any(updraft_neighbors))", "or_(now, updraft)", "soundings"),
    # sunshine
    "sun_dark_tie": ("icon_sunshine_duration", "cosmu0 > _COSMU0_DARK", "cosmu0 >= _COSMU0_DARK", "thresholds"),
    "sun_flux_tie": ("icon_sunshine_duration", "sw_net_sfc > _SUN_FLUX_MIN", "sw_net_sfc >= _SUN_FLUX_MIN", "thresholds"),
    "sun_width": ("icon_sunshine_duration", "(threshold_width / math.pi)", "(threshold_width * math.pi)", "thresholds"),
    "sun_upward_flux": ("icon_sunshine_duration", "sw_net_sfc + sw_up_sfc", "sw_net_sfc - sw_up_sfc", "soundings"),
    "sun_ratio_kept": ("icon_sunshine_duration", "percent(dursun_r)", "percent(0.0 * dursun_r)", "soundings"),
    # profiles
    "shear_lower_tie": ("icon_wind_shear", "(lower <= z) & (z < upper)", "(lower < z) & (z <= upper)", "thresholds"),
    "shear_order": ("icon_wind_shear", "wind[..., 1:] + slope * (z - lower) - wind[..., -1:]",
                    "wind[..., 1:] + (slope * (z - lower) - wind[..., -1:])", "soundings"),
    "lapse_tie": ("icon_lapse_rate", "(p_above < p) & (p <= p_below)", "(p_above <= p) & (p < p_below)", "thresholds"),
    "lapse_limit": ("icon_lapse_rate", "pres[..., -3:-2]", "pres[..., -2:-1]", "alt"),
    "lapse_linear": ("icon_lapse_rate", "_log(p_above), _log(p_below)", "p_above, p_below", "soundings"),
    "srh_right_mover": ("icon_storm_relative_helicity", "+ if_(sheared, _BUNKERS", "- if_(sheared, _BUNKERS", "soundings"),
    "srh_sign": ("icon_storm_relative_helicity", "* across(u) - (u", "* across(u) + (u", "soundings"),
    "srh_shear_order": ("icon_storm_relative_helicity", "_BUNKERS_SPEED * u_shear / speed", "_BUNKERS_SPEED * (u_shear / speed)",
                        "soundings"),
    # visibility, inversion
    "vis_rh_low_tie": ("_haze_visibility", "r <= _VIS_RH_LOW", "r < _VIS_RH_LOW", "thresholds"),
    "vis_rh_high_tie": ("_haze_visibility", "r <= _VIS_RH_HIGH", "r < _VIS_RH_HIGH", "thresholds"),
    "vis_power_order": ("_haze_visibility", "a * (r * (square * square))", "a * (r * square * square)", "soundings"),
    "vis_level_950": ("_haze_visibility", "_at(theta_v, k950)", "_at(theta_v, k950 - 1)", "soundings"),
    "vis_undo_graupel": ("icon_visibility", "ice = without(ice, qg, qi_grid)", "pass", "free_random"),
    "vis_double_log": ("icon_visibility", "_LOG_CONTRAST / (extinction", "-math.log(0.02) / (extinction", "free_random"),
    "vis_snow": ("icon_visibility", "_EXT_SNOW_DRY * (1.0 - melting) + _EXT_SNOW_WET * melting",
                 "_EXT_SNOW_DRY * melting + _EXT_SNOW_WET * (1.0 - melting)", "thresholds"),
    "vis_levels": ("icon_visibility", "for k in range(_VIS_LEVELS)", "for k in range(1, _VIS_LEVELS)", "free_random"),
    "vis_shear": ("icon_visibility", "u[..., -3] - u[..., -1]", "u[..., -2] - u[..., -1]", "free_random"),
    "vis_twilight": ("icon_visibility", "(1.0 - sun) * night", "(1.0 - sun) * day", "soundings"),
    "vis_coefficients": ("icon_visibility", "itype_satpres=config.itype_satpres", "itype_satpres=1", "alt"),
    "inversion_edge": ("icon_inversion_height", "weight * z_ifc[..., :-1]", "weight * z_ifc[..., 1:]", "soundings"),
    "inversion_first_level": ("icon_inversion_height", "jktop=kstart + 1", "jktop=1", "low_start"),
}


def use_libm():
    hooks = {"_exp": ("exp",), "_log": ("log",), "_sin": ("sin",), "_asin": ("asin",), "_pow": ("pow", 2)}
    for name, args in hooks.items():
        setattr(wt, name, cape.glibc_hook(*args))
    cp._exp = wt._exp                              # the saturation pressure


def load(banked, name):
    """Inputs and settings, and ICON's outputs, of one case.  Every banked file must be one of CASES."""
    found = sorted(p.stem for p in pathlib.Path(banked).glob("*.npz"))
    if found != list(CASES):
        raise SystemExit(f"{banked} holds {found}, expected {CASES}")
    with np.load(pathlib.Path(banked) / f"{name}.npz") as z:
        fx = {k.split("_", 1)[1]: z[k] for k in z.files if k.startswith(("in_", "set_"))}
        ref = {k.removeprefix("out_"): z[k] for k in z.files if k.startswith("out_")}
    return fx, ref


def updraft_fraction(updraft, fx):
    """The neighbour average that ICON makes inside compute_field_lpi (:1347-1500), not part of the port: the share of cells
    with an updraft among the four children of the neighbouring parents that count (area above 1e-7)."""
    child, counts = fx["child_idx"] - 1, jnp.asarray(fx["area_norm"] > 1.0e-7)
    per_parent = jnp.sum(updraft[child], axis=1)
    share = jnp.sum(jnp.where(counts, per_parent[fx["environ_idx"] - 1], 0), axis=1) / (4 * jnp.sum(counts, axis=1))
    return jnp.zeros(updraft.shape).at[child].set(share[:, None])


def configuration(widths, **settings):
    """ICON's hard form, but for the smoothing ``widths`` given."""
    return wt.IconWindThermoDiagConfig(**{**wt.ICON_WIND_THERMO_DIAG_HARD_LIMIT, **widths, **settings})


def routines(fx, **widths):
    """``(output names, port function of arrays only, names of its arguments)``, ICON's 1-based numbers made 0-based."""
    s = {k: fx[k].tolist() for k in ("lpi", "ceiling", "uh_layers", "dursun", "wshear_heights", "lapserate", "srh_heights",
                                     "srh_layers", "vis", "omega_lev")}
    cfg = configuration(widths, itype_satpres=int(fx["itype"]))
    top, dt, dt_phy, sun = int(fx["kstart_moist"]) - 1, float(fx["dtime"]), float(fx["dt_phy"]), float(fx["zsct"])

    def omega(w, rho):
        full, lev = wt.icon_omega(w, rho), np.arange(rho.shape[1])
        first, last = s["omega_lev"]               # ICON leaves the other levels unwritten: NaN in the bank
        return full, jnp.where((lev >= first - 1) & (lev < lev.size + last), full, jnp.nan)

    def lpi(temp, w, dz, qc, qr, qi, qs, qg, qh, qgl, qhl):
        column, environment = [], []
        for scheme, two_moment in s["lpi"]:
            value, updraft = wt.icon_lpi_column(
                temp, w, dz, qc, qr, qi, qs, qg, qh if two_moment else None, *((qgl, qhl) if scheme == 7 else ()), kstart=top,
                config=cfg)
            column.append(value)
            environment.append(wt.icon_lpi_environment(value, updraft_fraction(updraft, fx), cfg))
        return jnp.stack(column, axis=1), jnp.stack(environment, axis=1)

    def ceiling(clc, z_mc, z_ifc):
        return (jnp.stack([wt.icon_ceiling(clc, z_mc, z_ifc[:, -1], top, cfg._replace(itune_ceiling_diag=i))
                           for i in s["ceiling"]], axis=1),)

    def helicity(z_ifc, w, vor, old):
        return (jnp.stack([wt.icon_updraft_helicity_max(z_ifc, w, vor, *layer, old[:, j], cfg)
                           for j, layer in enumerate(s["uh_layers"])], axis=1),)

    def sunshine(*arrays):
        rows = [wt.icon_sunshine_duration(*arrays, dt_phy, sun, threshold, width, cfg._replace(tune_dursun_scaling=scaling))
                for scaling, threshold, width in s["dursun"]]
        return tuple(jnp.stack(x, axis=1) for x in zip(*rows, strict=True))

    def updraft_duration(w, wdur, mask, neighbor):
        duration, updraft = wt.icon_updraft_duration(w, wdur, mask == 1, wdur[neighbor - 1], mask[neighbor - 1] == 1, dt, cfg)
        return duration, updraft.astype(jnp.int32) if updraft.dtype == bool else updraft

    def visibility(temp, pres, qv, qc, qi, qr, qs, qg, rho, u, v, mu, qc_grid, qi_grid, theta_v, k950):
        rows = []
        for variant, graupel, coupling, reff in s["vis"]:
            undo = dict(qc_grid=qc_grid, qi_grid=qi_grid) if coupling == 1 and reff != 101 else {}
            more = dict(theta_v=theta_v, k950=k950 - 1) if variant == 3 else {}
            rows.append(wt.icon_visibility(temp, pres, qv, qc, qi, qr, qs, qg if graupel else None, rho, u, v, mu, **undo, **more,
                                           config=cfg._replace(itune_vis_diag=variant)))
        return (jnp.stack(rows, axis=1),)

    def shear(z_mc, z_ifc, wind):
        return (wt.icon_wind_shear(z_mc, z_ifc[:, -1], wind, s["wshear_heights"]),)

    def shallow(z_mc, k, ktype):
        return (wt.icon_shallow_convection_height(z_mc, k - 1, ktype),)

    return [
        (("omega", "omega_sub"), omega, "w rho"),
        (("lpi", "lpi_env"), lpi, "temp w ddqz_z_full qc qr qi qs qg qh qgl qhl"),
        (("ceiling",), ceiling, "clc z_mc z_ifc"),
        (("hbas_sc",), shallow, "z_mc mbas_con ktype"),
        (("htop_sc",), shallow, "z_mc mtop_con ktype"),
        (("uh_max",), helicity, "z_ifc w vor inc_uh_max"),
        (("vorw_ctmax",), lambda *a: (wt.icon_vorticity_ctmax(*a, cfg),), "z_ifc vor inc_vorw_ctmax"),
        (("w_ctmax",), lambda *a: (wt.icon_w_ctmax(*a, cfg),), "z_mc w inc_w_ctmax"),
        (("dursun", "dursun_m", "dursun_r"), lambda *a: sunshine(*a[:-2], a[-2][:, -1], a[-1]),
         "inc_dursun inc_dursun_m inc_dursun_r swflxsfc swflx_up_sfc swflx_dn_sfc_diff cosmu0 pres twater"),
        (("wdur", "wup_mask"), updraft_duration, "w inc_wdur inc_wup_mask neighbor_idx"),
        (("wshear_u",), shear, "z_mc z_ifc u"),
        (("wshear_v",), shear, "z_mc z_ifc v"),
        (("lapserate",), lambda *a: (wt.icon_lapse_rate(*a, *s["lapserate"], cfg),), "temp pres z_mc"),
        (("srh",), lambda *a: (wt.icon_storm_relative_helicity(*a, s["srh_heights"], *s["srh_layers"], cfg),), "z_ifc z_mc u v"),
        (("vis",), visibility, "temp pres tot_qv tot_qc tot_qi qr qs qg rho u v cosmu0 qc qi theta_v k950"),
        (("inv_height", "low_ent_zone"), lambda *a: wt.icon_inversion_height(*a, top, cfg), "z_mc z_ifc qc temp exner"),
    ]


def port_arrays(fx, jit, **widths):
    """Every banked output of a case, computed by the port: ICON's hard form, but for the smoothing ``widths`` given."""
    out = {}
    for names, fn, args in routines(fx, **widths):
        got = (jax.jit(fn) if jit else fn)(*(jnp.asarray(fx[k]) for k in args.split()))
        out.update({k: np.asarray(x) for k, x in zip(names, got, strict=True)})
    return out


def compare(banked, cases, modes=("eager", "jit"), quiet=False):
    """Number of arrays compared, and the names of those that are not bitwise (``case/array mode``)."""
    n, bad = 0, []
    for name in cases:
        fx, ref = load(banked, name)
        for mode in modes:
            start = time.time()
            got = port_arrays(fx, mode == "jit")
            if got.keys() != ref.keys():
                raise SystemExit(f"{name}: arrays {sorted(got.keys() ^ ref.keys())} are on one side only")
            wrong = {k: same for k in sorted(ref) if not (same := cape.bitwise(got[k], ref[k])).all()}
            n += len(ref)
            bad += [f"{name}/{k} {mode}" for k in wrong]
            if not quiet:
                for k, same in wrong.items():
                    print(f"{name}/{k} {mode}: {cape.describe(k, got[k], ref[k], same, fx['label'])}")
                print(f"{name} {mode}: {len(ref) - len(wrong)} of {len(ref)} arrays BITWISE ({len(fx['label'])} columns, "
                      f"{sum(int(np.isnan(x).sum()) for x in ref.values() if x.dtype.kind == 'f')} NaN) "
                      f"[{time.time() - start:.0f} s]", flush=True)
    return n, bad


def run_mutant(banked, site):
    """The arrays that notice the changed operation, as ``case, names``."""
    fn, old, new, case = MUTANTS[site]
    original = getattr(wt, fn)
    src = inspect.getsource(original)
    if src.count(old) != 1:
        raise SystemExit(f"mutant {site}: {old!r} occurs {src.count(old)} times in {fn}")
    exec(compile(src.replace(old, new), f"<mutant {site}>", "exec"), vars(wt))
    try:
        return case, [k.split("/")[1].split()[0] for k in compare(banked, (case,), ("jit",), quiet=True)[1]]
    finally:
        setattr(wt, fn, original)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("banked")
    ap.add_argument("--no-libm", action="store_true")
    ap.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    ap.add_argument("--mutants", nargs="*", metavar="SITE")
    a = ap.parse_args()
    if not jax.config.jax_enable_x64:
        raise SystemExit("run with JAX_ENABLE_X64=1")
    if not a.no_libm:
        use_libm()
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                         cwd=pathlib.Path(__file__).parent).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} "
          f"node {platform.node()}")
    if a.mutants is not None:
        sites = a.mutants or list(MUTANTS)
        n, bad = compare(a.banked, sorted({MUTANTS[site][3] for site in sites}), ("jit",))
        if bad:
            raise SystemExit("the unchanged port is not bitwise: a mutant would prove nothing")
        survived = []
        for site in sites:
            case, moved = run_mutant(a.banked, site)
            survived += [] if moved else [site]
            print(f"MUTANT {site} on {case}: {'not bitwise: ' + ' '.join(moved) if moved else 'SURVIVED'}", flush=True)
        print(f"RESULT mutants: {len(sites) - len(survived)} of {len(sites)} noticed; survived {survived}")
        raise SystemExit(SURVIVED_EXIT if survived else MISMATCH_EXIT)
    n, bad = compare(a.banked, a.cases)
    print(f"RESULT port-vs-oracle (hard, libm={not a.no_libm}): {len(a.cases)} cases, {n} arrays, {n - len(bad)} BITWISE, "
          f"{len(bad)} differ")
    raise SystemExit(MISMATCH_EXIT if bad or not n else 0)


if __name__ == "__main__":
    main()
