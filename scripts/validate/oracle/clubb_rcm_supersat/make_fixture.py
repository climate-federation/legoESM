"""Fixtures of tests/atmosphere/test_clubb_{rcm_supersat_cesm21,hydrometeor_mixing}.py from an original CESM 2.1 run.

Usage: make_fixture.py H4.nc H5.nc OUT.npz [H6.nc MIXING_OUT.npz]

Input: one day (1 January 1979, every 30-min physics step) of a CESM 2.1 FHIST f09 L32 run of the unchanged Fortran,
with the model state recorded after each stage of the physics step (``STG_*``, (time, stage, lev, ncol)), the physics
buffer at the start of the step (``PBI_*``, moments on interfaces, layer fields with CLUBB's ghost value last) and the
surface fluxes (``SFI_*``) at 124 ocean columns.  Stage 6 is the state handed to the first of the three CLUBB calls,
stage 7 the state after it (with deep convection's detrained condensate; cases with any are not used).

Eight cases: in four latitude bands the states at the 75th and 95th percentile of the column cloud water that the
original gains in that call.  The mixing fixture has the same inputs plus cloud ice, rain, snow and their numbers before
and after the call, in columns into which deep convection detrains nothing (H6: process rates): for each of the three
masses the column at the 75th percentile and the one with the largest change.
"""
import sys

import netCDF4
import numpy as np

from legoesm import constants

h4, h5 = (netCDF4.Dataset(f) for f in sys.argv[1:3])


def field(d, name, lev=True):
    x = np.ma.filled(d[name][:].astype(float), np.nan)
    return np.moveaxis(x, -1, 1).reshape(-1, x.shape[1]) if lev else x.ravel()


def stage(name, s):
    x = np.ma.filled(h4["STG_" + name][:, s - 1].astype(float), np.nan)
    return np.moveaxis(x, -1, 1).reshape(-1, x.shape[1])


up = lambda x: x[:, ::-1]                                                   # noqa: E731  interfaces, ascending
zt = lambda x: np.concatenate([up(x[:, :32]), np.zeros((len(x), 1))], 1)    # noqa: E731  layers, ascending, padded
layers = ("RTM", "THLM", "UM", "VM")
moments = np.stack(
    [zt(field(h4, "PBI_" + n)) for n in layers] + [up(field(h4, "PBI_WP2_nadv")), zt(field(h4, "PBI_WP3_nadv"))]
    + [up(field(h4, "PBI_" + n)) for n in ("UP2_nadv", "VP2_nadv", "WPRTP_nadv", "WPTHLP_nadv", "UPWP", "VPWP",
                                           "RTP2_nadv", "THLP2_nadv", "RTPTHLP_nadv")], 1)
p_top = float(h4["hyai"][0]) * float(h4["P0"][...])
dp = stage("PDEL", 6)
out = dict(moments=moments, p_half=np.concatenate([np.full((len(dp), 1), p_top), p_top + np.cumsum(dp, 1)], 1),
           omega=field(h5, "OMEGA"), lat=np.radians(np.tile(np.ma.filled(h4["lat"][:], np.nan), h4["STG_T"].shape[0])))
for ours, cam in (("T", "T"), ("q_v", "Q"), ("q_c", "CLDLIQ"), ("u", "U"), ("v", "V")):
    out[ours] = stage(cam, 6)
    if ours in ("T", "q_v", "q_c"):
        out[ours + "_after"] = stage(cam, 7)
for ours, cam in (("tau_x", "TAUX"), ("tau_y", "TAUY"), ("shf", "SHF"), ("lhf", "LHF"), ("evap", "QFLX"), ("T_sfc", "TS")):
    out[ours] = field(h4, "SFI_" + cam, lev=False)
gain = ((out["q_c_after"] - out["q_c"]) * dp).sum(1)
water = (np.abs((out["q_c_after"] + out["q_v_after"] - out["q_c"] - out["q_v"]) * dp)).sum(1)
detrained = (stage("CLDICE", 7) - stage("CLDICE", 6)).max(1) > 1e-12       # detrained ice marks deep convection
deg = np.degrees(out["lat"])
cases = []
for lo, hi in ((-90, -40), (34, 90), (12, 34), (-12, 12)):
    i = np.flatnonzero((deg > lo) & (deg < hi) & ~detrained & np.isfinite(gain) & (water > 0))
    order = i[np.argsort(gain[i])]
    cases += [order[int(q * (len(order) - 1))] for q in (0.75, 0.95)]
np.savez_compressed(sys.argv[3], **{k: v[cases] for k, v in out.items()})
print("cases (time step, column, latitude, gain g/m2):",
      [(int(c // h4["lat"].size), int(c % h4["lat"].size), round(float(deg[c]), 1), round(float(gain[c] / constants.g * 1e3), 2))
       for c in cases])

if len(sys.argv) > 4:
    h6 = netCDF4.Dataset(sys.argv[4])
    quiet = np.flatnonzero(((field(h6, "DPDLFICE") == 0) & (field(h6, "DPDLFLIQ") == 0)).all(1))
    cases = []
    for ours, cam in (("q_i", "CLDICE"), ("q_r", "RAINQM"), ("q_s", "SNOWQM"),
                      ("N_i", "NUMICE"), ("N_r", "NUMRAI"), ("N_s", "NUMSNO")):
        out[ours], out[ours + "_after"] = stage(cam, 6), stage(cam, 7)
        if ours[0] == "q":
            change = (np.abs(out[ours + "_after"] - out[ours]) * dp).sum(1)[quiet]
            order = quiet[np.argsort(change)]
            cases += [order[int(0.75 * (len(order) - 1))], order[-1]]
    np.savez_compressed(sys.argv[5], **{k: v[cases] for k, v in out.items()})
    print("mixing cases (time step, column, latitude):",
          [(int(c // h4["lat"].size), int(c % h4["lat"].size), round(float(deg[c]), 1)) for c in cases])
