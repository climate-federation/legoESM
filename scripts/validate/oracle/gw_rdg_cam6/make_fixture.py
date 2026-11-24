"""Generate tests/atmosphere/oracle_fixtures/gw_rdg_cam6.npz by RUNNING the
CAM6 beta-ridge orographic gravity-wave-drag oracle (ESCOMP/CAM
cam_cesm2_1_rel_60 ``gw_prof`` + ``gw_rdg_calc`` = ``gw_rdg_src`` +
``gw_rdg_belowpeak`` + ``gw_rdg_break_trap`` + ``gw_drag_prof(kwvrdg)`` with
gw vertical diffusion, compiled unmodified by ``build.sh``; driver
``driver.F90``; gw_rdg_nl from ``gw_rdg_nl_cam6.nl``).

Columns: the 14 CAM6 L32 columns of the gw_oro_cam6 oracle (its
``build_columns``, reused unchanged), each given the 16 ridges of one box of
CAM's 1.9x2.5 topography file (``--topo``, pinned by SHA-256; GBXAR
converted to km^2 with ``constants.R_earth`` as CAM's gw_init does with
rearth), the box picked nearest (great circle) a location listed in
``BOXES`` among the boxes with at least ``MIN_RIDGES`` ridges of height
above orohmin (most FV boxes carry 0-2 ridges), except the ocean column,
which takes its nearest box (no ridges: the no-drag case).  The real
ridges are almost never in CAM's blocked regime (m2src <= orom2min needs
ridge half-widths below ~1 km), so the Antarctic column's first
``N_BLOCKED`` ridges are given a synthetic half-width ``BLOCKED_HWDTH_KM``
to exercise it.  The oracle
runs with legoESM's g, R_d, c_pd and the CAM6 namelist values
effgw_rdg_beta 1, effgw_rdg_beta_max 1, rdg_beta_cd_llb 1, gw_prndl 0.5,
trpd_leewv_rdg_beta .false., n_rdg_beta 10; dt = 1800 s; one constituent.

    bash build.sh /path/to/CAM /tmp/gwrdg_build
    python make_fixture.py --drv /tmp/gwrdg_build/gw_rdg_oracle \\
        --topo data/orography/cam6/fv_1.9x2.5_nc3000_Nsw084_Nrs016_Co120_Fi001_ZR_GRNL_031819.nc \\
        --out tests/atmosphere/oracle_fixtures/gw_rdg_cam6.npz
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import xarray as xr

from legoesm import constants
from legoesm.atmosphere.physics.gravity_wave_drag.ridge_beta import N_RDG_BETA

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "gw_oro_cam6_make_fixture", HERE.parent / "gw_oro_cam6" / "make_fixture.py")
_oro = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_oro)

CAM_TAG, CAM_SHA = _oro.CAM_TAG, _oro.CAM_SHA
DT = _oro.DT
EFFGW_RDG_BETA = 1.0       # build-namelist cam6 effgw_rdg_beta
EFFGW_RDG_BETA_MAX = 1.0   # build-namelist cam6 effgw_rdg_beta_max
RDG_BETA_CD_LLB = 1.0      # build-namelist cam6 rdg_beta_cd_llb
PRNDL = 0.5                # build-namelist: gw_prndl 0.5 with the ridge scheme
TOPO_SHA256 = "eab6b7ba73ddbfdbdfa9f9c77bfe69adc53a7acda22e709386df5041f59155ae"
TOPO_URL = ("https://svn-ccsm-inputdata.cgd.ucar.edu/trunk/inputdata/atm/cam/topo/"
            "fv_1.9x2.5_nc3000_Nsw084_Nrs016_Co120_Fi001_ZR_GRNL_031819.nc")
RIDGE_VARS = ("MXDIS", "ANGLL", "ANIXY", "HWDTH", "CLNGT")
# (lat, lon) [deg] of the topography box given to each gw_oro_cam6 column.
BOXES = [(40.0, 252.5), (32.0, 90.0), (-15.0, 290.0), (-78.0, 100.0),
         (62.0, 7.5), (5.0, 200.0), (25.0, 80.0), (45.0, 5.0), (46.0, 10.0),
         (44.0, 7.5), (48.0, 12.5), (38.0, 70.0), (-33.0, 290.0), (55.0, 240.0)]
MIN_RIDGES = 4
BLOCKED_COL, N_BLOCKED, BLOCKED_HWDTH_KM = 3, 4, 0.02
OCEAN_COL = 5            # ocean_zero_sgh keeps its (ridge-free) nearest box
FIELDS = ("utgw", "vtgw", "ttgw", "taurx", "taury", "qtgw1")


def ridge_columns(topo_path):
    if hashlib.sha256(Path(topo_path).read_bytes()).hexdigest() != TOPO_SHA256:
        raise ValueError("topography file checksum mismatch")
    with xr.open_dataset(topo_path) as ds:
        lat, lon = np.asarray(ds.lat), np.asarray(ds.lon)
        out = np.zeros((len(BOXES), 6, ds.sizes["nrdg"]))
        rich = (np.asarray(ds.MXDIS) > 0.01).sum(0) >= MIN_RIDGES
        la2, lo2 = np.meshgrid(np.deg2rad(lat), np.deg2rad(lon), indexing="ij")
        for c, (la, lo) in enumerate(BOXES):
            la, lo = np.deg2rad(la), np.deg2rad(lo)
            cosd = (np.sin(la) * np.sin(la2)
                    + np.cos(la) * np.cos(la2) * np.cos(lo2 - lo))
            cosd = np.where(rich | (c == OCEAN_COL), cosd, -2.0)
            i, j = np.unravel_index(int(np.argmax(cosd)), cosd.shape)
            for r, v in enumerate(RIDGE_VARS):
                out[c, r] = np.asarray(ds[v][:, i, j])
            out[c, 5] = float(ds.GBXAR[i, j]) * (constants.R_earth / 1000.0) ** 2
    out[BLOCKED_COL, 3, :N_BLOCKED] = BLOCKED_HWDTH_KM
    return out


def write_input(path, d, ridge):
    f = lambda a: " ".join(f"{x:.17e}" for x in np.ravel(a))
    ncol, nlev = d["T"].shape
    with open(path, "w") as fh:
        fh.write(f"{ncol} {nlev} 1 {N_RDG_BETA}\n{f((constants.g, constants.R_d, constants.c_pd))}\n")
        fh.write(f"{DT!r} {EFFGW_RDG_BETA!r} {EFFGW_RDG_BETA_MAX!r} {RDG_BETA_CD_LLB!r} {PRNDL!r} 0\n")
        for i in range(ncol):
            fh.write(f"{float(ridge[i, 5, 0])!r}\n")
            for r in range(5):
                fh.write(f(ridge[i, r, :N_RDG_BETA]) + "\n")
            for k in ("p_half", "T", "u", "v", "z_full", "z_half", "q"):
                fh.write(f(d[k][i]) + "\n")


def parse_output(path, ncol):
    cols = [dict() for _ in range(ncol)]
    rdg = {}
    cur = None
    for line in open(path):
        if line.startswith("#"):
            continue
        tok = line.split()
        if tok[0] == "rdg":
            i, nn = int(tok[1]) - 1, int(tok[2]) - 1
            rdg[(i, nn)] = np.array([float(x) for x in tok[3:]])
        elif tok[0] in ("tauin", "tauout"):
            i, nn = int(tok[1]) - 1, int(tok[2]) - 1
            rdg[(tok[0], i, nn)] = np.array(tok[3:], float)
        elif tok[0] == "col":
            cur = cols[int(tok[1]) - 1]
        else:
            cur[tok[0]] = np.array(tok[1:], float)
    out = {k: np.stack([c[k] for c in cols]) for k in cols[0]}
    nr = N_RDG_BETA
    out["rdg_diag"] = np.stack([[rdg[(i, n)] for n in range(nr)] for i in range(ncol)])
    out["tau_ridge_in"] = np.stack([[rdg[("tauin", i, n)] for n in range(nr)] for i in range(ncol)])
    out["tau_ridge"] = np.stack([[rdg[("tauout", i, n)] for n in range(nr)] for i in range(ncol)])
    return out


def run_oracle(drv, d, ridge):
    with tempfile.TemporaryDirectory() as td:
        fin, fout = Path(td) / "in.txt", Path(td) / "out.txt"
        write_input(fin, d, ridge)
        r = subprocess.run([drv, str(fin), str(fout), str(HERE / "gw_rdg_nl_cam6.nl")],
                           capture_output=True, text=True)
        if r.returncode != 0 or "ORACLE_OK" not in r.stdout:
            raise RuntimeError(f"oracle failed ({r.returncode}):\n{r.stdout}\n{r.stderr}")
        return parse_output(fout, d["T"].shape[0])


# rdg_diag columns (driver.F90 'rdg' line)
_D = {k: i for i, k in enumerate(("src0", "src", "tlb_level", "effgw", "kwv", "xv", "yv",
                                  "U", "N", "rho", "m2src", "tlb", "bwv", "wbr",
                                  "tauoro", "taudsw", "phs_x"))}
# Synthetic SWITCH ridges: each places one RULE 5 smoothed test of the port
# inside its default band, so every width's gap test is non-vacuous.  A switch
# ridge copies ridge 0 of its column (angle, anisotropy, half-width, length)
# into an empty slot and sets the controlling parameter, solved with the
# ORACLE's own diagnostics in the loop (the port is never consulted):
#   height   MXDIS = zi(k) + 0.4 m (source-layer inclusion, band 1 m);
#   m2       HWDTH so that m2src = orom2min + 0.005 (band 0.01);
#   froude   MXDIS so that Frx = Frx1 - 0.005 (divided-streamline clip, band 0.01);
#   phase    MXDIS (in the Frx0..Frx1 regime, where tlb moves with it) so
#            that the WKB phase at the breaking interface exceeds 3pi/2 by
#            0.005 +- 0.002 rad (band 0.01 rad);
#   taumin   HWDTH 200 km and MXDIS so that tauoro = 1.5e-10 Pa (taumin
#            zeroing, band 1e-10 Pa).
SWITCH_CASES = (("height", 8, 9), ("m2", 9, 9), ("froude", 8, 8),
                ("phase", 1, 9), ("taumin", 9, 8))
ORO_M2MIN, FRX1, PHASE_TARGET, TAUMIN_TARGET = 0.1, 3.0, 0.005, 1.5e-10


def add_switch_ridges(drv, d, ridge):
    ridge = ridge.copy()
    for name, c, n in SWITCH_CASES:
        assert ridge[c, 0, n] == 0.0, f"slot {c},{n} must be free"
        ridge[c, :, n] = ridge[c, :, 0]
        dg = lambda: run_oracle(drv, d, ridge)["rdg_diag"][c, n]
        if name == "height":
            k = int(np.argmin(np.abs(d["z_half"][c] - ridge[c, 0, 0])))
            ridge[c, 0, n] = d["z_half"][c, k] + 0.4
        elif name == "m2":
            g = dg()
            nq = g[_D["N"]] / (g[_D["U"]] + 0.01)
            kwv = nq * np.sqrt(1.0 - (ORO_M2MIN + 0.005))
            ridge[c, 3, n] = 0.001 / kwv - 0.001
        elif name == "froude":
            for _ in range(20):
                g = dg()
                ridge[c, 0, n] = (FRX1 - 0.005) * g[_D["U"]] / g[_D["N"]]
        elif name == "taumin":
            ridge[c, 3, n] = 200.0        # wide ridge: small kwv keeps MXDIS above orohmin
            ridge[c, 0, n] = 1.0
            for _ in range(20):
                g = dg()
                ridge[c, 0, n] *= np.sqrt(TAUMIN_TARGET / g[_D["tauoro"]])
        elif name == "phase":
            # In the Frx0 < Frx < Frx1 regime tlb moves with MXDIS, so along a
            # run of heights breaking at the SAME interface the phase excess
            # falls continuously to 0+, where the breaking level jumps up.
            # Scan for that jump, then bisect inside the segment to the target.
            br = None
            prev = None
            for m in np.linspace(20.0, 4000.0, 800):
                ridge[c, 0, n] = m
                g = dg()
                cur = (m, g[_D["phs_x"]], g[_D["wbr"]])
                if (prev is not None and prev[2] > 0 and prev[1] > PHASE_TARGET
                        and cur[2] != prev[2]):
                    br = (prev, cur)
                    break
                prev = cur
            assert br is not None, "no breaking-level jump found"
            (a, _, w0), (b, _, _) = br
            for _ in range(100):
                ridge[c, 0, n] = 0.5 * (a + b)
                g = dg()
                x = g[_D["phs_x"]]
                if g[_D["wbr"]] == w0 and abs(x - PHASE_TARGET) < 0.002:
                    break
                if g[_D["wbr"]] == w0 and x > PHASE_TARGET:
                    a = ridge[c, 0, n]
                else:
                    b = ridge[c, 0, n]
            assert g[_D["wbr"]] == w0 and abs(x - PHASE_TARGET) < 0.002, (x, w0)
        g = dg()
        print(f"switch {name:7s} col {c} ridge {n}: mxdis={ridge[c, 0, n]:.6g} "
              f"hwdth={ridge[c, 3, n]:.6g} m2src={g[_D['m2src']]:.6g} "
              f"Frx={ridge[c, 0, n] * g[_D['N']] / g[_D['U']]:.6g} "
              f"wbr={g[_D['wbr']]:.6g} phs_x={g[_D['phs_x']]:.4g} tauoro={g[_D['tauoro']]:.4g}")
    return ridge


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drv", required=True)
    ap.add_argument("--topo", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = _oro.build_columns()
    assert np.all(d["z_half"][:, -1] == 0.0), "zi(pver+1) must be 0 (height above surface)"
    ridge = add_switch_ridges(a.drv, d, ridge_columns(a.topo))
    o = run_oracle(a.drv, d, ridge)
    meta = (f"oracle=ESCOMP/CAM {CAM_TAG} sha={CAM_SHA} (gw_prof+gw_rdg_calc: gw_rdg_src+"
            f"gw_rdg_belowpeak+gw_rdg_break_trap+gw_drag_prof(kwvrdg, satfac 1, vdiff on)); "
            f"gw_rdg_nl gw_rdg_nl_cam6.nl; dt={DT} effgw_rdg_beta={EFFGW_RDG_BETA} "
            f"effgw_rdg_beta_max={EFFGW_RDG_BETA_MAX} rdg_beta_cd_llb={RDG_BETA_CD_LLB} "
            f"prndl={PRNDL} n_rdg_beta={N_RDG_BETA}; topo {TOPO_URL} sha256={TOPO_SHA256} "
            f"boxes={BOXES} min_ridges={MIN_RIDGES} synthetic blocked col {BLOCKED_COL} "
            f"ridges<{N_BLOCKED} hwdth={BLOCKED_HWDTH_KM} km; switch ridges {SWITCH_CASES}; constants legoESM g={constants.g} R_d={constants.R_d} "
            f"c_pd={constants.c_pd} R_earth={constants.R_earth}; generator "
            "scripts/validate/oracle/gw_rdg_cam6/{build.sh,make_fixture.py}")
    np.savez_compressed(
        a.out, meta=np.array(meta), dt=DT, ridge=ridge,
        **{k: d[k] for k in ("names", "T", "q", "u", "v", "lat", "p_half",
                             "p_full", "z_full", "z_half", "rho")},
        **{f"oracle_{k}": o[k] for k in FIELDS + ("rdg_diag", "tau_ridge", "tau_ridge_in")})
    print("FIXTURE_OK", a.out, Path(a.out).stat().st_size, "bytes")
    dg = o["rdg_diag"]
    frx = ridge[:, 0, :N_RDG_BETA] * dg[:, :, 8] / dg[:, :, 7]
    live = ridge[:, 0, :N_RDG_BETA] >= 0.01
    print("coverage (live ridges): wave", int(((dg[:, :, 10] > 0.1) & live).sum()),
          "blocked", int(((dg[:, :, 10] <= 0.1) & live).sum()),
          "broken", int((dg[:, :, 13] > 0).sum()),
          "Frx<=2", int(((frx <= 2) & live).sum()), "2<Frx<=3", int(((frx > 2) & (frx <= 3) & live).sum()),
          "Frx>3", int(((frx > 3) & live).sum()))
    for i, n in enumerate(d["names"]):
        dg = o["rdg_diag"][i]
        print(f"  {n:30s} max|utgw|={np.abs(o['utgw'][i]).max():.3e} "
              f"max|ttgw|={np.abs(o['ttgw'][i]).max():.3e} "
              f"wave={int((dg[:, 10] > 0.1).sum())} blocked={int((dg[:, 10] <= 0.1).sum())} "
              f"broken={int((dg[:, 13] > 0).sum())} moved_src={int((dg[:, 0] != dg[:, 1]).sum())}")


if __name__ == "__main__":
    main()
