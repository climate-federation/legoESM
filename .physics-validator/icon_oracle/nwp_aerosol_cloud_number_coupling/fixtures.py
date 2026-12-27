"""Synthetic inputs of the ICON aerosol / cloud-droplet-number oracle (design: RULES.md, vote A6).

``cases()`` returns ``(name, entry, kwargs, tags)``: one compiled call each (oracle.py ENTRIES).
``tags["sp"]`` names the outputs that pass through one of ICON's unsuffixed single-precision
literals (RULES.md L1); the plain ``-fdefault-real-8`` control must differ in exactly those arrays.
The inputs are synthetic (seeded); pressure, density and height profiles are smooth made-up
functions, not a model atmosphere: the routines take them as independent arguments."""
import numpy as np

SENT = -999.0   # pre-call content of buffers ICON may leave unwritten (vote A5)
NCAMS = 11      # n_camsaermr (checked against the compiled value by oracle.py)
IE, KE = 16, 12
# Axes of ICON's 4-D table (mo_cpl_aerosol_microphys.f90:233-238), used only to PLACE inputs on nodes.
R2_NODES = [0.02, 0.03, 0.04]
LSIGS_NODES = [0.1, 0.2, 0.3, 0.4, 0.5]
NCN_NODES = [5e7, 1e8, 2e8, 4e8, 8e8, 1.6e9, 3.2e9, 6.4e9]
W_NODES = [0.5 * j for j in range(11)]
ZSFC = [0.0, 0.0, 500.0, 500.0, 1500.0, 2900.0, 2900.0, 3000.0, 3000.0, 4500.0, 4500.0, 100.0, 2000.0, 3500.0,
        0.0, 2900.0]
# full-level pressure / surface pressure: both sides of 0.1 and 0.8 (wfac limits) and of 0.925 (inversion gate)
SIGMA = [0.02, 0.06, 0.099, 0.1, 0.4, 0.79, 0.8, 0.9, 0.925, 0.95, 0.975, 0.997]
KC_INV = [9, 10, 11, 12, 8, 10, 11, 10, 10, 10, 11, 7, 10, 11, 12, 10]            # 1-based, 12 = nlev = none
EIS = [9.0, 9.0, 12.0, 15.0, 20.0, 6.9, 7.0, 7.1, -3.0, 2.0, 25.0, 30.0, 1000.0, 1500.0, 8.0, 7.5]
CLOUD_NUM = [5e6, 10e6, 49e6, 50e6, 51e6, 200e6, 800e6, 1.7e9, 200e6, 175e6, 300e6, 50e6, 400e6, 250e6, 120e6, 60e6]


def columns():
    """Heights, density, vertical wind, cloud water, Tegen optical depths and CAMS mixing ratios."""
    rng = np.random.default_rng(20261223)
    eta = np.linspace(1.0, 0.0, KE + 1) ** 1.6                 # 1 at the top interface, 0 at the surface
    zsfc = np.array(ZSFC)
    ztop = rng.uniform(16000.0, 20000.0, IE)
    hhl = zsfc[:, None] + (ztop - zsfc)[:, None] * eta[None, :]
    hhl[15, KE - 1:] = [3100.0, 2900.0]                        # lowest layer mid-height == z0 = 3000 exactly
    z = 0.5 * (hhl[:, :-1] + hhl[:, 1:])
    rho = 1.2 * np.exp(-z / 9000.0) * rng.uniform(0.95, 1.05, (IE, KE))
    w = rng.uniform(-1.0, 7.0, (IE, KE + 1))
    w[0], w[1], w[2] = 0.05, 5.0, 0.0                          # wcb_min tie, upper table end, calm
    qc = np.where(rng.uniform(size=(IE, KE)) > 0.5, 10.0 ** rng.uniform(-7.0, -3.0, (IE, KE)), 0.0)
    aer = {k: rng.uniform(0.0, hi, IE) for k, hi in
           (("aer_ss", 0.3), ("aer_so4", 0.3), ("aer_org", 0.3), ("aer_dust", 0.5))}
    for k in aer:
        aer[k][14] = 0.0                                       # no aerosol at all: N_CN = 0, LOG(0) in the lookup
        if k != "aer_ss":
            aer[k][1] = 0.0                                    # sea salt only
        if k != "aer_so4":
            aer[k][11] = 0.0                                   # sulfate only
    cams = 10.0 ** rng.uniform(-13.0, -8.0, (IE, KE, NCAMS))
    cams[3] = 0.0                                              # a column without CAMS aerosol
    cams[5, :, 10] = 0.0                                       # no sulfate
    cams[:, 2, :] *= rng.uniform(size=(IE, NCAMS)) > 0.5       # scattered exact zeros in one level
    return dict(hhl=hhl, rho=rho, w=w, qc=qc, ncn=cams, **aer)


def cdnc_arrays():
    rng = np.random.default_rng(7)
    pres_sfc = rng.uniform(6.0e4, 1.03e5, IE)
    pres_sfc[0] = 100000.0
    pres = pres_sfc[:, None] * np.array(SIGMA)[None, :]
    pres[0, 8] = 92500.0                                       # pres / pres_sfc == 0.925 exactly (kc_inv[0] = 9)
    pres[0, 3], pres[0, 6] = 10000.0, 80000.0                  # 0.8 pres_sfc / pres == 8 and == 1 exactly
    pres[14, KE - 1] = pres_sfc[14]                            # lowest level == surface pressure: pres >= pinv tie
    return dict(pres_sfc=pres_sfc, pres=pres, kc_inv=np.array(KC_INV, np.int32), eis=np.array(EIS),
                cloud_num=np.array(CLOUD_NUM))


def interp_points():
    rng = np.random.default_rng(11)
    n = 600
    rnd = dict(r2=rng.uniform(0.01, 0.05, n), lsigs=rng.uniform(0.05, 0.6, n),
               ncn=10.0 ** rng.uniform(5.0, 11.0, n), wcb=rng.uniform(-1.0, 7.0, n))
    g = np.meshgrid(R2_NODES, LSIGS_NODES, NCN_NODES, W_NODES, indexing="ij")
    nodes = dict(zip(("r2", "lsigs", "ncn", "wcb"), (a.ravel() for a in g)))
    na = np.nextafter
    ncn_e = [0.0, 1e-18, 0.5, 1.0, 2.0, 4.9e7, na(5e7, 0.0), na(5e7, 1e9), 6.4e9, na(6.4e9, 1e10), 1e12]
    wcb_e = [-2.0, 0.0, 1e-9, 0.05, 0.25, na(0.5, 0.0), na(0.5, 1.0), 4.5, na(5.0, 0.0), 5.0, 5.5, 9.0]
    r2_e = [0.005, 0.02, na(0.03, 0.0), 0.03, na(0.03, 1.0), 0.04, 0.0355, 0.2]
    ls_e = [0.01, 0.1, na(0.2, 0.0), 0.2, na(0.3, 1.0), 0.3, 0.5, 0.9]
    ge = np.meshgrid(np.arange(8), ncn_e, wcb_e, indexing="ij")
    edges = dict(r2=np.array(r2_e)[ge[0].ravel()], lsigs=np.array(ls_e)[ge[0].ravel()],
                 ncn=ge[1].ravel(), wcb=ge[2].ravel())
    g2 = np.meshgrid(NCN_NODES + ncn_e, W_NODES + wcb_e, indexing="ij")
    grid2 = dict(ncn=g2[0].ravel(), wcb=g2[1].ravel())
    return rnd, nodes, edges, grid2


def _sent(*shape):
    return np.full(shape, SENT)


def band_cases():
    """Stage C (vote C1): exact ties the first 43 cases do not discriminate, and inputs inside every band of the
    port's smooth default.  Yields the arguments of ``add``; its own generator, so the first cases do not move."""
    rng, na = np.random.default_rng(20261224), np.nextafter
    pairs = lambda n, w: tuple(a.ravel() for a in np.meshgrid(n, w, indexing="ij"))  # noqa: E731
    # tiny: the reset (nccn < 2e-8) and the clamp of LOG(ncn) at ncn = 1; the largest result is about 1
    a = pairs([5e-9, 1e-8, 1.5e-8, na(2e-8, 0.0), 2e-8, 2.005e-8, 2.01e-8, 2.02e-8, 2.03e-8, 2.04e-8, 2.05e-8, 3e-8], [1.0])
    b = pairs([0.995, 1.0, 1.0005, 1.001, 1.003, 1.005, 1.0069, 1.008, 1.01], [0.006, 0.04])
    tiny = [np.concatenate(v) for v in zip(a, b)]
    # bands: updraft just above the lower table end; nccn within 1 % of ncn (full activation)
    a = pairs([1e8, 1e9], [0.0, 1e-4, 1e-3, 2.5e-3, 4e-3, 4.9e-3, 5e-3, 6e-3])
    b = pairs(np.geomspace(5e7, 4e8, 13), [3.0, 4.0, 6.0])
    bands = [np.concatenate(v) for v in zip(a, b)]
    for nm, (ncn, wcb), note in (("tiny", tiny, "ties and band of the reset nccn < 2e-8 and of MAX(LOG(ncn), 0)"),
                                 ("bands", bands, "updraft 0..6 mm/s; nccn within 1 % of ncn")):
        n = ncn.size
        yield (f"interp4d_{nm}", "interp4d", (), note, dict(
            n=n, r2=np.full(n, 0.0355), lsigs=np.full(n, 0.301), ncn=ncn, wcb=wcb, nccn=_sent(n)))
        yield (f"interp2d_{nm}", "interp2d", (), note, dict(
            n=n, mode=0, lsigs=0.0, r2=0.0, ncn=ncn, wcb=wcb, nccn=_sent(n)))
    yield ("specccn_simple_bands", "specccn_simple", (), "activated number within 2 % of the 10e6 floor", dict(
        ie=64, istart=1, iend=64, ncn=np.geomspace(2.15e7, 2.27e7, 64), cloud_num=_sent(64)))

    c = columns()
    cams = np.zeros((IE, KE, NCAMS))
    w = np.full((IE, KE + 1), 5.0)
    rho = c["rho"].copy()
    # columns 1-6: sulfate only, fully activated, number per kg within 2 % of the 10e6 floor
    cams[:6, :, 10] = 1.0e7 * 2.87254232e-18 * (1.0 + np.linspace(-0.015, 0.015, KE) + np.linspace(-0.004, 0.004, 6)[:, None])
    # columns 7-11: updraft within 1.2 % of 0.05 m/s; columns 12-16: levels within 1 % of each other
    cams[6:11] = 10.0 ** rng.uniform(-11.0, -9.0, (5, KE, NCAMS))
    w[6:11] = 0.05 * (1.0 + np.linspace(-0.012, 0.012, KE + 1))
    cams[11:] = 10.0 ** rng.uniform(-11.0, -9.0, (5, 1, NCAMS)) * (1.0 + rng.uniform(-0.004, 0.004, (5, KE, 1)))
    w[11:], rho[11:] = 2.0, 1.0
    rest = dict(ie=IE, ke=KE, istart=1, iend=IE, qc=c["qc"], hhl=c["hhl"], qnc=_sent(IE, KE), cloud_num=_sent(IE))
    yield ("specccn_cams_bands", "specccn_cams", ("qnc", "cloud_num"),
           "number at the floor, updraft at 0.05 m/s, levels of nearly equal number", dict(kend=KE, ncn=cams, w=w, rho=rho, **rest))
    yield ("specccn_cams_floor", "specccn_cams", (), "no aerosol, kend = 2: every cell on the floor", dict(
        kend=2, ncn=np.zeros((IE, KE, NCAMS)), w=w, rho=c["rho"], **rest))

    ratio = np.array([0.925, 0.926, 0.93, 0.935, 0.94, 0.943, 0.944, 0.95] + 5 * [0.95] + [0.93, 0.95, 0.95] + 4 * [0.9])
    eis = np.array(8 * [9.0] + [7.0, 7.01, 7.05, 7.1, 7.15, 7.05] + 6 * [9.0])
    cloud_num = np.array(15 * [200e6] + [50.1e6, 49.8e6, 50e6, 50.2e6, 50.6e6])
    kc_inv = np.where(np.arange(20) == 14, 12, 9).astype(np.int32)
    sigma = np.tile([0.02, 0.0997, 0.1, 0.1002, 0.4, 0.7985, 0.8, 0.8015, 0.0, 0.96, 0.98, 0.997], (20, 1))
    sigma[:, 8] = ratio
    pres = 1.0e5 * sigma
    pres[0, 8] = 92500.0                                       # pres / pres_sfc == 0.925 exactly
    yield ("cdnc_bands", "cdnc", (), "inversion gate at and just above 0.925 and tune_sc_eis, kc_inv = nlev under a strong "
           "inversion, both wfac limits, cloud_num at 50e6", dict(
               ie=20, nlev=KE, istart=1, iend=20, tune_sc_eis=7.0, acdnc=_sent(20, KE), pres_sfc=np.full(20, 1.0e5),
               pres=pres, kc_inv=kc_inv, eis=eis, cloud_num=cloud_num))

    zs = np.linspace(2500.0, 2990.0, IE)
    hhl = 4000.0 + np.repeat(1000.0 * np.arange(KE, -1.0, -1.0)[None, :], IE, axis=0)
    hhl[:, KE], hhl[:, KE - 1] = zs, 6000.0 - zs               # lowest layer mid-height == z0 = 3000 in every column
    yield ("ncn_tegen_tie", "ncn_tegen", ("ncn",), "lowest layer mid-height exactly z0 = 3000 m", dict(
        ie=IE, ke=KE, istart=1, iend=IE, kstart=1, kend=KE, hhl=hhl, ncn=_sent(IE, KE),
        **{k: rng.uniform(0.01, 0.3, IE) for k in ("aer_ss", "aer_so4", "aer_org", "aer_dust")}))


def cases():
    out = []

    def add(name, entry, sp=(), note="", **kw):
        out.append((name, entry, kw, dict(sp=list(sp), note=note)))

    tab2 = dict(nn2=np.zeros(2, np.int32), y1=_sent(8), y2=_sent(11), d2=_sent(4), tab2=_sent(8, 11))
    add("tables", "lookupcreate", note="lookupcreate_segalkhain: 4-D table and the 2-D table for r2_fix, lsigs_fix",
        nn4=np.zeros(4, np.int32), x1=_sent(3), x2=_sent(5), x3=_sent(8), x4=_sent(11), d4=_sent(8),
        tab4=_sent(3, 5, 8, 11), **tab2)
    for i, (ls, r2) in enumerate([(0.1, 0.02), (0.5, 0.04), (0.37, 0.026), (0.05, 0.01), (0.7, 0.06)]):
        add(f"create2d_{i}", "create2d", note="nccn_lookupcreate_segalkhain_2D for another (lsigs, r2)",
            lsigs=ls, r2=r2, **tab2)

    rnd, nodes, edges, grid2 = interp_points()
    for nm, p in (("random", rnd), ("nodes", nodes), ("edges", edges)):
        add(f"interp4d_{nm}", "interp4d", n=p["ncn"].size, nccn=_sent(p["ncn"].size), **p)
    add("interp2d_random", "interp2d", n=600, mode=0, lsigs=0.0, r2=0.0, ncn=rnd["ncn"], wcb=rnd["wcb"],
        nccn=_sent(600))
    add("interp2d_grid", "interp2d", n=grid2["ncn"].size, mode=0, lsigs=0.0, r2=0.0, nccn=_sent(grid2["ncn"].size),
        note="table nodes and edge values", **grid2)
    add("interp2d_custom", "interp2d", n=600, mode=1, lsigs=0.37, r2=0.026, ncn=rnd["ncn"], wcb=rnd["wcb"],
        nccn=_sent(600), note="table built for (lsigs, r2) = (0.37, 0.026)")

    rng = np.random.default_rng(3)
    ncn1 = np.concatenate([10.0 ** rng.uniform(5.0, 11.0, 50), NCN_NODES, [0.0, 0.5, 1.0, 1e6, 3e7, 1e12]])
    for nm, (i0, i1) in (("full", (1, 64)), ("sub", (5, 40))):
        add(f"specccn_simple_{nm}", "specccn_simple", ie=64, istart=i0, iend=i1, ncn=ncn1, cloud_num=_sent(64))

    c = columns()
    aer = {k: c[k] for k in ("aer_ss", "aer_so4", "aer_org", "aer_dust")}
    for nm, (i0, i1, k0, k1) in (("full", (1, IE, 1, KE)), ("lowest", (1, IE, KE, KE)), ("sub", (3, 13, 4, 9))):
        add(f"ncn_tegen_{nm}", "ncn_tegen", sp=["ncn"], ie=IE, ke=KE, istart=i0, iend=i1, kstart=k0, kend=k1,
            hhl=c["hhl"], ncn=_sent(IE, KE), **aer)
    atm = {k: c[k] for k in ("ncn", "w", "qc", "rho", "hhl")}
    for nm, (i0, i1, k1) in (("full", (1, IE, KE)), ("sub", (3, 12, 8))):
        add(f"specccn_cams_{nm}", "specccn_cams", sp=["qnc", "cloud_num"], ie=IE, ke=KE, istart=i0, iend=i1,
            kend=k1, qnc=_sent(IE, KE), cloud_num=_sent(IE), **atm)
    one = np.zeros((NCAMS + 1, KE, NCAMS))                     # column j: species j only; last column: none
    for j in range(NCAMS):
        one[j, :, j] = 10.0 ** np.random.default_rng(100 + j).uniform(-11.0, -8.0, KE)
    add("specccn_cams_single", "specccn_cams", sp=["qnc", "cloud_num"], note="one CAMS species per column",
        ie=NCAMS + 1, ke=KE, istart=1, iend=NCAMS + 1, kend=KE, ncn=one, qnc=_sent(NCAMS + 1, KE),
        cloud_num=_sent(NCAMS + 1), **{k: c[k][:NCAMS + 1] for k in ("w", "qc", "rho", "hhl")})

    d = cdnc_arrays()
    for nm, (i0, i1, tune) in (("default", (1, IE, 1000.0)), ("sc7", (1, IE, 7.0)), ("sc7_sub", (4, 11, 7.0))):
        add(f"cdnc_{nm}", "cdnc", ie=IE, nlev=KE, istart=i0, iend=i1, tune_sc_eis=tune, acdnc=_sent(IE, KE), **d)

    arms = {(1, 0): "tegen", (1, 1): "tegen", (0, 1): "tegen", (2, 0): "cams", (2, 1): "cams", (0, 0): "const",
            (3, 0): "none", (3, 1): "none"}
    for (gscp, conv), arm in arms.items():
        add(f"init_g{gscp}_c{conv}", "init_cloud_num_cdnc", note=f"arm: {arm}",
            sp=dict(tegen=["cloud_num"], cams=["cdnc", "cloud_num"]).get(arm, ()),
            icpl_aero_gscp=gscp, icpl_aero_conv=conv, form=2 if arm == "cams" else 1, ie=IE, ke=KE, istart=2,
            iend=15, kend=KE, cdnc=_sent(IE, KE), cloud_num=_sent(IE), **atm, **aer)
    for nm, (i0, i1) in (("full", (1, IE)), ("sub", (2, 15))):
        add(f"update_cloud_num_{nm}", "update_cloud_num", sp=["cloud_num"], ie=IE, ke=KE, istart=i0, iend=i1, kend=KE,
            hhl=c["hhl"], cloud_num=np.full(IE, 200.0e6), **aer)
    for gscp, arm in ((1, "cdnc"), (2, "cams"), (0, "none"), (3, "none")):
        add(f"calc_g{gscp}", "calc_cloud_num_cdnc", sp=["cdnc", "cloud_num"] if arm == "cams" else (),
            note=f"arm: {arm}", icpl_aero_gscp=gscp,
            ie=IE, ke=KE, istart=2, iend=15, kend=KE, tune_sc_eis=7.0, cdnc=_sent(IE, KE), **atm, **d)

    t = np.concatenate([rng.uniform(180.0, 300.0, 63), [273.15]])
    add("cooper", "cooper", n=64, t=t, znin=_sent(64))
    aerncn = np.concatenate([10.0 ** rng.uniform(2.0, 9.0, 60), [0.0, 1.0, 1e12, 1e15]])
    add("demott", "demott", n=64, t=t, aerncn=aerncn, znin=_sent(64))
    hu, hl = c["hhl"][:, :-1].ravel(), c["hhl"][:, 1:].ravel()
    dust = np.concatenate([10.0 ** rng.uniform(-5.0, np.log10(0.5), hu.size - IE), np.zeros(IE)])
    add("dust", "dust", sp=["ncn_dust"], n=hu.size, hhl=hu, hhl1=hl, aer_dust=dust, ncn_dust=_sent(hu.size))
    add("dust_inverted", "dust", sp=["ncn_dust"], n=hu.size, hhl=hl, hhl1=hu, aer_dust=dust, ncn_dust=_sent(hu.size),
        note="hhl1 > hhl: outside ICON's call domain, executes the z > z0 arm (vote A9)")

    nd = {k: 10.0 ** rng.uniform(lo, hi, (IE, KE)) for k, (lo, hi) in
          (("ndusta", (4.0, 8.0)), ("ndustb", (3.0, 7.0)), ("ndustc", (1.0, 5.0)))}
    aod = rng.uniform(0.0, 0.5, IE)
    aod[0] = 0.2                                               # == aod_crit: the ">" gate is false
    for nm, (i0, i1, k0) in (("full", (1, IE, 1)), ("sub", (3, 14, 4))):
        add(f"inas_dust_{nm}", "inas_dust", ie=IE, ke=KE, istart=i0, iend=i1, kstart=k0, kend=KE, rho=c["rho"],
            aod=aod, aod_crit=0.2, ndust=_sent(IE, KE), sdust=_sent(IE, KE), **nd)
    for name, entry, sp, note, kw in band_cases():
        add(name, entry, sp=sp, note=note, **kw)
    return out
