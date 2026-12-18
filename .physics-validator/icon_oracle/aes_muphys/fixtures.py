"""Fixtures for the ICON AES muphys graupel oracle.

The column states are the NWP graupel oracle's synthetic fixtures
(``../graupel_1mom/fixtures.py``), reused unchanged: they already place exact
hits on every temperature the AES scheme compares against (tfrz_hom 236.15,
tfrz_het2 248.15, tfrz_het1 267.15, tfrz_rain 271.15, tmelt) and on its mass
floors (qmin 1e-15, qmin_ac 1e-6, qs_crit = qs_lim 1e-7).  Only the
graupel_run arguments differ: no qnc3d/zninc/tendency arrays, a pflx and
pre_gsp output, the cia scalar.
"""
import importlib.util
from pathlib import Path

import numpy as np

from oracle import AES_CLOUD_NUM

NWP_DIR = Path(__file__).resolve().parents[1] / "graupel_1mom"


def load_nwp(name):
    """A module of the NWP graupel oracle harness, by file (its names clash with ours)."""
    spec = importlib.util.spec_from_file_location(f"nwp_{name}", NWP_DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


nwp_fx = load_nwp("fixtures")


def synthetic():
    a = nwp_fx.synthetic()
    ncol, ke = a["t"].shape
    out = {k: a[k] for k in ("dz", "t", "p", "rho", "qv", "qc", "qi", "qr", "qs", "qg")}
    out["qnc"] = np.full(ncol, AES_CLOUD_NUM, order="F")
    out["qnc_varying"] = a["qnc"]       # graupel_run reads only qnc(ivstart)
    for k in ("prr_gsp", "pri_gsp", "prs_gsp", "prg_gsp", "pre_gsp"):
        out[k] = np.zeros(ncol, order="F")
    out["pflx"] = np.zeros((ncol, ke), order="F")
    return out


def variants(ncol):
    """(name, graupel_run options) -- one change per variant vs base."""
    base = dict(ivstart=1, ivend=ncol, kstart=1, dt=30.0, cia=1.0, qnc="qnc")
    v = [("base", {}),
         ("dt180", dict(dt=180.0)),
         ("cia_half", dict(cia=0.5)),
         ("subdomain", dict(ivstart=3, ivend=ncol - 2, kstart=4)),
         ("qnc_varying", dict(qnc="qnc_varying", ivstart=2))]
    return base, v
