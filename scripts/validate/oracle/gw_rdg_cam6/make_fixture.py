"""Generate tests/atmosphere/oracle_fixtures/gw_rdg_cam6.npz by RUNNING the
CAM6 ridge gravity-wave-drag oracle (ESCOMP/CAM cam_cesm2_1_rel_60
``gw_rdg_src`` + ``gw_rdg_belowpeak`` + ``gw_rdg_break_trap`` +
``gw_drag_prof(kwvrdg, satfac_in=1)`` + ``energy_change``, compiled
unmodified by ``build.sh``; driver ``driver.F90`` reproduces
``gw_rdg_calc``).

Columns: the 14 soundings of the gw_oro fixture (``gw_oro_cam6/make_fixture
.build_columns``: CAM6 L32, constructed and real T/q/p, winds, production
heights), each with N_RDG = 10 ridges drawn once from a fixed-seed generator
and then overwritten in places so every regime is present: no ridge (height
0 with the file's missing angle -9000), a ridge below orohmin, low / ramp /
high Frx, zero anisotropy, a very narrow ridge (m2src < orom2min), a ridge
taller than several model layers, efficiency above the cap.  CAM6 f09
namelist values; dt = 1800 s; one constituent (q_v); legoESM g, R_d, c_pd.

    bash build.sh /path/to/CAM /tmp/gwrdg_build
    python make_fixture.py --drv /tmp/gwrdg_build/gw_rdg_oracle \
        --md5 /tmp/gwrdg_build/cam_md5.txt \
        --out tests/atmosphere/oracle_fixtures/gw_rdg_cam6.npz
"""
from __future__ import annotations

import argparse
import importlib.util
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from legoesm import constants
from legoesm.atmosphere.physics.gravity_wave_drag.config import CAM6RidgeConfig

CAM_TAG = "cam_cesm2_1_rel_60"
DT = 1800.0            # CAM6 physics step
N_RDG = 10             # build-namelist n_rdg_beta
NLEV = 32
CFG = CAM6RidgeConfig()
FIELDS = ("utgw", "vtgw", "ttgw", "taux", "tauy", "qtgw1")
DIAG = ("m2src", "frx", "tlb", "bwv", "wbr", "tauoro", "taudsw", "fr2")
_ORO = Path(__file__).resolve().parents[1] / "gw_oro_cam6" / "make_fixture.py"


def _oro_columns():
    spec = importlib.util.spec_from_file_location("gw_oro_make_fixture", _ORO)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_columns()


def build_ridges(ncol: int) -> np.ndarray:
    """(ncol, N_RDG, 5): mxdis [m], angll [deg], anixy, hwdth [km], area fraction."""
    rng = np.random.default_rng(20261125)
    r = np.empty((ncol, N_RDG, 5))
    r[..., 0] = 10.0 ** rng.uniform(1.0, 3.3, (ncol, N_RDG))        # 10 m .. 2 km
    r[..., 1] = rng.uniform(-180.0, 180.0, (ncol, N_RDG))
    r[..., 2] = rng.uniform(0.0, 0.98, (ncol, N_RDG))
    r[..., 3] = rng.uniform(4.0, 120.0, (ncol, N_RDG))
    r[..., 4] = rng.uniform(0.02, 0.6, (ncol, N_RDG))
    r[:, 9] = (0.0, -9000.0, 0.0, 0.0, 0.0)          # no ridge (file's fill)
    r[:, 8, 0] = 0.005                               # below orohmin
    r[:, 7, 2] = 0.0                                 # isotropic: Fr2 = Fr1
    r[:, 6, 3] = 0.03                                # 30 m wide: m2src < orom2min
    r[:, 5, 0] = 3300.0                              # taller than many layers
    r[:, 4, 4] = 1.7                                 # efficiency above the cap
    r[:, 3, 0] = 60.0                                # low Frx
    r[::2, 2, 0] = 900.0
    r[1::2, 2, 0] = 350.0
    return r


def write_input(path, d, rdg):
    f = lambda a: " ".join(f"{x:.17e}" for x in np.ravel(a))
    ncol = d["T"].shape[0]
    with open(path, "w") as fh:
        fh.write(f"{ncol} {NLEV} 1 {N_RDG}\n{f((constants.g, constants.R_d, constants.c_pd))}\n")
        fh.write(f((DT, CFG.effgw_rdg, CFG.effgw_rdg_max, CFG.cd_llb, CFG.prndl)) + "\n")
        fh.write(f((CFG.c_gammamax, CFG.frx0, CFG.frx1, CFG.fr_c, CFG.orohmin_m,
                    CFG.orostratmin, CFG.orom2min)) + "\n")
        for i in range(ncol):
            for j in range(5):
                fh.write(f(rdg[i, :, j]) + "\n")
            for k in ("p_half", "T", "u", "v", "z_full", "z_half", "q"):
                fh.write(f(d[k][i]) + "\n")


def parse_output(path):
    cols = []
    for line in open(path):
        if line.startswith("#"):
            continue
        tok = line.split()
        if tok[0] == "col":
            cur = dict(flx_heat=float(tok[2]))
            cols.append(cur)
        elif tok[0] == "src":
            cur["src_level"] = np.array(tok[1:], int)
        elif tok[0].startswith("diag"):
            cur[DIAG[int(tok[0][4:]) - 1]] = np.array(tok[1:], float)
        else:
            cur[tok[0]] = np.array(tok[1:], float)
    return {k: np.stack([c[k] for c in cols]) for k in cols[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drv", required=True)
    ap.add_argument("--md5", required=True, help="cam_md5.txt written by build.sh")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = _oro_columns()
    rdg = build_ridges(d["T"].shape[0])
    with tempfile.TemporaryDirectory() as td:
        fin, fout = Path(td) / "in.txt", Path(td) / "out.txt"
        write_input(fin, d, rdg)
        r = subprocess.run([a.drv, str(fin), str(fout)], capture_output=True, text=True)
        if r.returncode != 0 or "ORACLE_OK" not in r.stdout:
            raise RuntimeError(f"oracle failed ({r.returncode}):\n{r.stdout}\n{r.stderr}")
        o = parse_output(fout)
    md5 = " ".join(Path(a.md5).read_text().split())
    meta = (f"oracle=ESCOMP/CAM {CAM_TAG} (gw_rdg_src+gw_rdg_belowpeak+gw_rdg_break_trap+"
            f"gw_drag_prof kwvrdg satfac=1 vdiff on+energy_change; CAM6 f09 gw_rdg_nl); "
            f"dt={DT} n_rdg={N_RDG} cfg={CFG._asdict()}; constants legoESM g={constants.g} "
            f"R_d={constants.R_d} c_pd={constants.c_pd}; oracle_ttgw is CAM ttgw/cpair [K/s]; "
            f"CAM source md5: {md5}; generator "
            "scripts/validate/oracle/gw_rdg_cam6/{build.sh,make_fixture.py}")
    np.savez_compressed(
        a.out, meta=np.array(meta), dt=DT, ridges=rdg,
        **{k: d[k] for k in ("names", "T", "q", "u", "v", "lat", "p_half", "p_full",
                             "z_full", "z_half", "rho")},
        **{f"oracle_{k}": o[k] for k in FIELDS + DIAG + ("src_level", "flx_heat")})
    print("FIXTURE_OK", a.out, Path(a.out).stat().st_size, "bytes")
    for i, n in enumerate(d["names"]):
        print(f"  {n:30s} max|utgw|={np.abs(o['utgw'][i]).max():.3e} wbr>0: "
              f"{int((o['wbr'][i] > 0).sum())} m2<min: {int((o['m2src'][i] < CFG.orom2min).sum())} "
              f"frx range {o['frx'][i].min():.2f}-{o['frx'][i].max():.2f} flx_heat={o['flx_heat'][i]:.3e}")


if __name__ == "__main__":
    main()
