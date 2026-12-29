"""Fixture of tests/atmosphere/test_clubb_levels_cesm21.py from an original CESM 2.1 run.

Usage: make_fixture.py H4.nc H5.nc OUT.npz

Input: one day (every 30-min physics step) of a CESM 2.1 FHIST f09 L32 run of the unchanged Fortran at 126 land
columns, recorded as for ../clubb_rcm_supersat/make_fixture.py: the state after each stage of the physics step
(``STG_*``; stage 5 leaves deep convection, stage 6 enters the first of the three CLUBB calls, stage 7 leaves it), the
physics buffer at the start of the step (``PBI_*``) and in front of each call (``PBC_*``: the second call finds what the
first one left) and the surface fluxes (``SFI_*``).

Sixteen cases without deep convection.  0-7, stable air (sensible heat flux below -5 W/m2): in four latitude bands the
states at the 50th and 90th percentile of the downward heat flux the original leaves between its two lowest layers.
8-15, fog: of the columns whose lowest layer holds more than 50 mg/kg cloud water after the call, each at its largest
gain, eight evenly spread over that gain.
"""
import sys

import netCDF4
import numpy as np

h4, h5 = (netCDF4.Dataset(f) for f in sys.argv[1:3])


def field(d, name, at=None):
    x = np.ma.filled(d[name][:].astype(float), np.nan)
    x = x if at is None else x[:, at]
    return np.moveaxis(x, -1, 1).reshape(-1, x.shape[1]) if x.ndim == 3 else x.ravel()


def stage(name, s):
    return field(h4, "STG_" + name, s - 1)


up = lambda x: x[:, ::-1]                                                   # noqa: E731  interfaces, ascending
zt = lambda x: np.concatenate([up(x[:, :32]), np.zeros((len(x), 1))], 1)    # noqa: E731  layers, ascending, padded
moments = np.stack(
    [zt(field(h4, "PBI_" + n)) for n in ("RTM", "THLM", "UM", "VM")]
    + [up(field(h4, "PBI_WP2_nadv")), zt(field(h4, "PBI_WP3_nadv"))]
    + [up(field(h4, "PBI_" + n)) for n in ("UP2_nadv", "VP2_nadv", "WPRTP_nadv", "WPTHLP_nadv", "UPWP", "VPWP",
                                           "RTP2_nadv", "THLP2_nadv", "RTPTHLP_nadv")], 1)
p_top = float(h4["hyai"][0]) * float(h4["P0"][...])
dp = stage("PDEL", 6)
n_col = h4["lat"].size
out = dict(moments=moments, p_half=np.concatenate([np.full((len(dp), 1), p_top), p_top + np.cumsum(dp, 1)], 1),
           omega=field(h5, "OMEGA"), lat=np.radians(np.tile(np.ma.filled(h4["lat"][:], np.nan), len(dp) // n_col)),
           wpthlp_after=up(field(h4, "PBC_WPTHLP_nadv", 1)), wprtp_after=up(field(h4, "PBC_WPRTP_nadv", 1)))
for ours, cam in (("T", "T"), ("q_v", "Q"), ("q_c", "CLDLIQ"), ("u", "U"), ("v", "V")):
    out[ours] = stage(cam, 6)
    if ours in ("T", "q_v", "q_c"):
        out[ours + "_after"] = stage(cam, 7)
for ours, cam in (("tau_x", "TAUX"), ("tau_y", "TAUY"), ("shf", "SHF"), ("lhf", "LHF"), ("evap", "QFLX"), ("T_sfc", "TS")):
    out[ours] = field(h4, "SFI_" + cam)
dry = ~(stage("T", 5) != stage("T", 4)).any(1) & np.isfinite(out["T_after"]).all(1)
deg, flux, column = np.degrees(out["lat"]), out["wpthlp_after"][:, 1], np.arange(len(dp)) % n_col
cases = []
for lo, hi in ((-90, -60), (-60, 30), (30, 60), (60, 90)):
    i = np.flatnonzero((deg > lo) & (deg < hi) & dry & (out["shf"] < -5.0) & (flux < 0.0))
    order = i[np.argsort(-flux[i])]
    cases += [order[int(q * (len(order) - 1))] for q in (0.5, 0.9)]
fog, gain = out["q_c_after"][:, -1], (out["q_c_after"] - out["q_c"])[:, -1]
i = np.flatnonzero(dry & (fog > 5.0e-5) & (gain > 0.0))
best = np.array([max(i[column[i] == c], key=lambda k: gain[k]) for c in np.unique(column[i])])
best = best[np.argsort(gain[best])]
cases += [best[k] for k in np.linspace(0, len(best) - 1, 8).round().astype(int)]
np.savez_compressed(sys.argv[3], **{k: v[cases] for k, v in out.items()})
print("time step, column, latitude, shf W/m2, w'thl' above the lowest layer K m/s, fog water after the call and its gain mg/kg")
for c in cases:
    print(f"{c // n_col:3d} {column[c]:4d} {deg[c]:6.1f} {out['shf'][c]:7.1f} {flux[c]:9.5f} {1e6 * fog[c]:7.1f} {1e6 * gain[c]:7.1f}")
