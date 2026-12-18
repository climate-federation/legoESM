"""Synthetic column fixtures + option variants for the ICON graupel oracle.

Fixture values are test inputs chosen to reach branches (see coverage.json
produced by run_oracle.py for which arms they reach); they are not model
configuration.  States are drawn per level independently (graupel couples
levels only through sedimentation from k-1 and the cloud-top distance), with
deliberate exact hits on every temperature / mass threshold the scheme
compares against.
"""
import numpy as np

from legoesm import constants

SEED = 20261214
NCOL, KE = 300, 12
# thresholds the scheme compares T against (gscp_data / gscp_graupel)
T_EDGES = [236.15, 248.15, 250.15, 267.15, 271.15, constants.T_freeze]
# hydrometeor mass edges: zqmin=1e-15 (and around it), qc 1e-6 (SB2001), qs 1e-7
Q_EDGES = [0.5e-15, 1.0e-15, 2.0e-15, 1.0e-7, 1.0e-6]


def _q(rng, shape, p_zero=0.35, p_edge=0.10, lo=1e-9, hi=5e-3):
    u = rng.random(shape)
    q = 10.0 ** rng.uniform(np.log10(lo), np.log10(hi), shape)
    q[u < p_zero] = 0.0
    edge = (u >= p_zero) & (u < p_zero + p_edge)
    q[edge] = rng.choice(Q_EDGES, size=int(edge.sum()))
    return q


def synthetic(ncol=NCOL, ke=KE, seed=SEED):
    rng = np.random.default_rng(seed)
    shp = (ncol, ke)
    t = rng.uniform(195.0, 310.0, shp)
    snap = rng.random(shp) < 0.15
    t[snap] = rng.choice(T_EDGES, size=int(snap.sum()))
    p = np.linspace(15000.0, 101000.0, ke)[None, :] * rng.uniform(0.9, 1.05, shp)
    qv = 10.0 ** rng.uniform(-7.0, np.log10(3e-2), shp)
    qv[rng.random(shp) < 0.03] = 0.0
    rho = p / (constants.R_d * t * (1.0 + (constants.R_v / constants.R_d - 1.0) * qv))
    a = dict(t=t, p=p, rho=rho, qv=qv, qc=_q(rng, shp), qi=_q(rng, shp), qr=_q(rng, shp),
             qs=_q(rng, shp), qg=_q(rng, shp), dz=rng.uniform(50.0, 800.0, shp))
    qnc = np.where(rng.random(ncol) < 0.3, 100.0, 10.0 ** rng.uniform(7.0, 8.7, ncol))
    a.update(qnc=qnc, qnc3d=10.0 ** rng.uniform(7.0, 8.7, shp), zninc=10.0 ** rng.uniform(2.0, 6.0, shp))
    z1, z2 = np.zeros(ncol), np.zeros(shp)
    a.update(prr_gsp=z1.copy(), prs_gsp=z1.copy(), pri_gsp=z1.copy(), prg_gsp=z1.copy(), qrsflux=z2.copy())
    for k in ("ddt_tend_t", "ddt_tend_qv", "ddt_tend_qc", "ddt_tend_qi", "ddt_tend_qr", "ddt_tend_qs"):
        a[k] = z2.copy()
    a["w_half"] = rng.uniform(-2.0, 5.0, (ncol, ke + 1))  # satad only
    return {k: np.asarray(v, dtype=np.float64, order="F") for k, v in a.items()}


def variants(ncol=NCOL):
    """(name, init kwargs overrides, graupel option overrides) -- one change per variant vs base."""
    base_opts = dict(ivstart=1, ivend=ncol, kstart=1, idbg=5, zdt=30.0, qi0=0.0, qc0=0.0,
                     use3dcdnc=0, l_cv=1, ldass_lhn=0, ldiag_ttend=1, ldiag_qtend=1, ithermo_water=1)
    v = [("base", {}, {}),
         ("l_cv_off", {}, dict(l_cv=0)),
         ("ithermo_water_0", {}, dict(ithermo_water=0)),
         ("ldass_lhn", {}, dict(ldass_lhn=1)),
         ("no_diag", {}, dict(ldiag_ttend=0, ldiag_qtend=0)),
         ("use3dcdnc", {}, dict(use3dcdnc=1)),
         ("qc0_qi0", {}, dict(qc0=1e-4, qi0=1e-5)),
         ("var_rain_n0", dict(lvariable_rain_n0=1, tune_rain_n0_factor=0.1), {}),
         ("satpres_ifs", dict(itype_satpres=2), {}),
         ("subdomain", {}, dict(ivstart=3, ivend=ncol - 2, kstart=4)),
         ("dt180", {}, dict(zdt=180.0)),
         ("tunes", dict(tune_mu_rain=0.5, tune_v0snow=25.0, tune_zceff_min=0.075,
                        tune_icesedi_exp=0.33, tune_zvz0i=0.85, tune_zcsg=0.3), {}),
         ("verbose", {}, dict(idbg=100))]
    return base_opts, v


# (name, satad scalars, input overrides) ; maxiter/tol of the first = ICON's call in mo_nwp_gscp_interface
SATAD_VARIANTS = [("satad_icon", dict(maxiter=10, tol=1e-3, supsat_limfac=0.0), {}),
                  ("satad_supsat", dict(maxiter=10, tol=1e-3, supsat_limfac=2.0), {}),
                  ("satad_maxiter1", dict(maxiter=1, tol=1e-3, supsat_limfac=0.0), {}),
                  ("satad_all_subsat", dict(maxiter=10, tol=1e-3, supsat_limfac=0.0), dict(qve=1e-9, qce=0.0))]
