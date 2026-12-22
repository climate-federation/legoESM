"""Ocean heat-storage change: day-0 (rebuilt Qobs IC) vs day-N MPAS ocean checkpoint.

Two storage rates. LIVE z-star thickness with SSH (sum h1*T1 - h0*T0) is the
h*T the model conserves, so globally it is what the net surface heat flux must
match while ocean volume is unchanged (mean SSH is printed; where volume
changes the number depends on the 0 degC reference). FIXED day-0 thickness
(sum h0*dT) is the temperature change alone and omits heat moved with volume.
MEASURED on the day-30 ridge TKE run: atmosphere net surface flux 30.4 W/m2
(global, 1 % land), live 31.0, fixed 25.6. A band's rate is STORAGE change: it
includes lateral ocean transport, not only the surface flux. Usage: ocean_heat.py run_out_dir mesh_level day [day_from]
With day_from (0 < day_from < day) the reference is that day's checkpoint.
For runs with geography, the model rebuilds partial cells from checkpoint
bathymetry. Omit day_from to rebuild the flat-bottom Qobs IC.
"""
import sys

import numpy as np

from _common import BANDS, apply_run_precision, band_mask, find_key, load_manifest

LEVELS_SHOWN = (0, 1, 2, 3, 5, 8, 12)


def storage_rate(T0, h0, T1, h1, area, days):
    """Mean heat-storage rate [W/m2] over the given cells: rho*c*sum(h1*T1 - h0*T0)/area/time."""
    from legoesm import constants

    dQ = constants.rho_ocean * constants.c_sw * np.sum(h1 * T1 - h0 * T0, axis=1)
    return float(np.sum(dQ * area) / area.sum() / (days * 86400.0))


def check_flat_bottom(H_wet, H_max):
    """Require full-depth columns for the pure z-star diagnostic."""
    if not np.allclose(H_wet, H_max):
        raise ValueError(f"wet depths span {H_wet.min():.0f}-{H_wet.max():.0f} m, not flat {H_max:.0f} m "
                         "(partial-cell geometry is not rebuilt here)")


def check_supported(ocean_ic, H_wet, H_max, *, geography=None):
    """The day-0 rebuild supports only flat, idealized Qobs runs."""
    if ocean_ic != "qobs":
        raise ValueError(f"day-0 rebuild supports ocean_ic='qobs' only, run used {ocean_ic!r}")
    if geography:
        raise ValueError("day-0 rebuild does not support geography (partial-cell geometry)")
    check_flat_bottom(H_wet, H_max)


def check_ocean_day(ocean_ck, atm_ck, day):
    """The ocean checkpoint must pair with the atmosphere checkpoint of the
    requested day: same atmosphere step, and that file's own day stamp is
    ``day``.  (The manifest's dt is the INPUT dt; setup can reduce it for CFL.)"""
    s_o, s_a, d_a = int(ocean_ck["_atm_step"]), int(atm_ck["step"]), float(atm_ck["day"])
    if s_o != s_a or d_a != float(day):
        raise ValueError(f"ocean checkpoint stamped at atmosphere step {s_o}; the "
                         f"atmosphere checkpoint is step {s_a}, day {d_a:g}; requested day {day}")


def _ckpt_field(ck, name):
    return np.asarray(ck[f"ocean3d_.{name}.[<flat index 0>]"])


def ocean_fields(ck, day, ncell, nlev):
    """T, S, eta, H_bathy, wet mask of an ocean checkpoint; refused unless each has the mesh shape."""
    f = {n: _ckpt_field(ck, n) for n in ("T", "S", "eta", "H_bathy", "land_mask")}
    bad = {n: a.shape for n, a in f.items() if a.shape != ((ncell, nlev) if n in ("T", "S") else (ncell,))}
    if bad:
        raise ValueError(f"bad ocean shapes day{day}: {bad}, mesh nCells {ncell} nlev {nlev}")
    if not np.all((f["land_mask"] == 0) | (f["land_mask"] == 1)):
        raise ValueError(f"land_mask day{day} holds values other than 0/1")
    return f["T"], f["S"], f["eta"], f["H_bathy"], f["land_mask"] > 0.5


def main(argv):
    from legoesm.forcing.analytical import qobs_sst_C
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.ocean.init_mpas import REST_T_DEEP_C, rest_state_mpas_ocean
    from legoesm.ocean.vertical import (
        compute_layer_thickness, create_ocean_z_star, create_partial_cell_coordinate,
    )

    out, lev, day = argv[0], int(argv[1]), int(argv[2])
    day_from = int(argv[3]) if len(argv) > 3 else 0
    if len(argv) > 3 and not 0 < day_from < day:
        raise ValueError(f"day_from {day_from} must lie in (0, {day}); omit it for the rebuilt IC")
    man = load_manifest(out)
    geography = find_key(man, "geography")
    prec = apply_run_precision(man)
    nlev, Hmax = int(find_key(man, "ocean_nlev")), float(find_key(man, "ocean_H_max_m"))
    mesh = create_voronoi_mesh(lev)
    z = create_ocean_z_star(nlev, H_max=Hmax)
    lat = np.degrees(np.asarray(mesh.latCell)); area = np.asarray(mesh.areaCell)
    ck = np.load(f"{out}/coupled_day_{day:04d}.npz", allow_pickle=True)
    check_ocean_day(ck, np.load(f"{out}/checkpoint_day_{day:04d}.npz"), day)
    T1, S1, eta1, H, wet = ocean_fields(ck, day, area.size, nlev)
    min_water_column_m = None
    if not day_from:
        check_supported(find_key(man, "ocean_ic"), H[wet], Hmax, geography=geography)
        Ts = qobs_sst_C(lat)
        s0 = rest_state_mpas_ocean(mesh, z, T_water_init_C=Ts, T_deep=np.minimum(REST_T_DEEP_C, Ts),
                                   H_max=Hmax, land_lat_threshold=90.0)
        T0, S0, eta0 = (np.asarray(f.data) for f in (s0.T, s0.S, s0.eta))
    else:
        ck0 = np.load(f"{out}/coupled_day_{day_from:04d}.npz", allow_pickle=True)
        check_ocean_day(ck0, np.load(f"{out}/checkpoint_day_{day_from:04d}.npz"), day_from)
        T0, S0, eta0, H0, wet0 = ocean_fields(ck0, day_from, area.size, nlev)
        if not (np.array_equal(H0, H) and np.array_equal(wet0, wet)):
            raise ValueError(f"bathymetry or wet mask differs between day {day_from} and day {day}")
        if geography:
            # The coupled MPAS driver selects partial cells for geography
            # and stores the already-snapped bathymetry in H_bathy.
            if not np.all(np.isfinite(H[wet]) & (H[wet] > 0)):
                raise ValueError("partial-cell bathymetry must be finite and positive in wet cells")
            z = create_partial_cell_coordinate(z, H)
            # VOTED raise (GLM, Claude) vs default fallback (codex): an unrecorded value cannot be mirrored
            min_water_column_m = man["config"]["resolved_physics"]["ocean"]["min_water_column_m"]
        else:
            check_flat_bottom(H[wet], Hmax)
    if T0.shape != T1.shape or S0.shape != S1.shape or eta0.shape != eta1.shape:
        raise ValueError(f"bad ocean shapes: rebuilt IC T {T0.shape} S {S0.shape} eta {eta0.shape}, "
                         f"day{day} {T1.shape} {S1.shape} {eta1.shape}")
    finite = [bool(np.all(np.isfinite(a[wet]))) for a in (T0, S0, eta0, T1, S1, eta1)]
    if not all(finite):
        raise ValueError(f"bad ocean state: all wet values finite (T, S, eta) day{day_from} {finite[:3]} "
                         f"day{day} {finite[3:]}")
    h0 = np.asarray(compute_layer_thickness(eta0, H, z, min_water_column_m=min_water_column_m))
    h1 = np.asarray(compute_layer_thickness(eta1, H, z, min_water_column_m=min_water_column_m))
    aw = area[wet]
    wmean = lambda x: np.sum(x[wet] * aw) / aw.sum()   # wet cells only: dry-cell values never enter
    levels = [k for k in LEVELS_SHOWN if k < nlev]
    print(f"precision {prec}; nlev {nlev} H_max {Hmax}; wet cells {wet.sum()} of {wet.size}")
    print(f"eta day{day_from} mean {wmean(eta0):+.3f} m, day{day} mean {wmean(eta1):+.3f} m")
    print(f"SST area mean day{day_from} {wmean(T0[:, 0]):.3f} C, day{day} {wmean(T1[:, 0]):.3f} C")
    g = (T0[wet], h0[wet], T1[wet]); w = area[wet]
    span = day - day_from
    print(f"global ocean heat-storage rate W/m2 over days {day_from}-{day}: fixed thickness {storage_rate(*g, h0[wet], w, span):+.2f} (temperature change only), "
          f"live thickness {storage_rate(*g, h1[wet], w, span):+.2f} (model-conserved h*T: compare with net surface heat flux)")
    print("band | dSST K | storage rate W/m2 fixed / live (incl. lateral transport) | dT by level k="
          + ",".join(map(str, levels)))
    for a, b in BANDS:
        m = wet & band_mask(lat, a, b); w = area[m]
        if not m.any():
            print(f"{a:4d}..{b:3d} | no wet cells")
            continue
        lw = area[m, None] * (h0[m] > 0)   # partial cells: levels below the seabed hold no water
        lv = [f"{np.sum((T1[m, k] - T0[m, k]) * lw[:, k]) / lw[:, k].sum():+6.2f}" if lw[:, k].any() else "   dry"
              for k in levels]
        rf, rl = (storage_rate(T0[m], h0[m], T1[m], hh[m], w, span) for hh in (h0, h1))
        print(f"{a:4d}..{b:3d} | {lv[0]} | {rf:+8.1f} / {rl:+8.1f} | " + " ".join(lv))
    vmean = lambda S, h: np.sum(S[wet] * h[wet] * aw[:, None]) / np.sum(h[wet] * aw[:, None])
    print(f"SSS area mean day{day} {wmean(S1[:, 0]):.4f}; volume-mean S day{day_from} "
          f"{vmean(S0, h0):.5f} day{day} {vmean(S1, h1):.5f}")


if __name__ == "__main__":
    main(sys.argv[1:])
