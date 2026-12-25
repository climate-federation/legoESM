"""Seeded synthetic inputs for the ICON 3-D LES turbulence oracle (votes Q4, Q6-Q8).

ICON ships no reference data for this scheme, so the inputs are synthetic but physical: an 800 m sphere with the
repository's 80-cell icosahedral grid (triangle edges of about 450 m), eight terrain-following levels below 2.4 km,
hills with slopes up to a few tenths, a convective layer below a stable one.  Arrays are [cell|edge|vertex, level],
level 0 = model top.  Everything the oracle and the port read is banked, so neither regenerates it.
"""
import numpy as np

NLEV, RADIUS, ZTOP = 8, 800.0, 2400.0
G, RD, CPD, P0 = 9.80665, 287.04, 1004.64, 1.0e5         # only to build plausible inputs
SMAG, IPROG = 5, 4                                       # ICON inwp_turb (mo_impl_constants ismag, iprog)
EXPLICIT, IMPLICIT = 1, 2                                # ICON vert_scheme_type

# ICON's namelist defaults (mo_les_nml.f90:99-114): turb_prandtl 0.33333333333, km_min 0.001, implicit, moist
DEFAULT = dict(inwp_turb=SMAG, vert_scheme_type=IMPLICIT, dry=0, sampling=0, turb_prandtl=0.33333333333, km_min=0.001, dt=3.0)
CASES = {  # name: (metric set, seed, input options, settings)
    "smag_implicit": ("terrain", 1, {}, dict(sampling=1)),
    "smag_explicit": ("terrain", 2, {}, dict(vert_scheme_type=EXPLICIT)),
    "smag_flat": ("flat", 3, {}, {}),
    "smag_dry_floor": ("terrain", 4, {}, dict(vert_scheme_type=EXPLICIT, dry=1, turb_prandtl=0.7, km_min=20.0)),
    "smag_rest": ("terrain", 5, dict(rest=True), {}),
    "smag_band": ("terrain", 6, dict(band=True), dict(km_min=1.0)),
    # ground at an Exner pressure of 0.95: in the other cases it is 1, which hides that factor of the surface heat flux
    "smag_high_ground": ("terrain", 11, dict(exner_sfc=0.95), {}),
    "tke_implicit": ("terrain", 7, {}, dict(inwp_turb=IPROG)),
    "tke_explicit": ("terrain", 8, {}, dict(inwp_turb=IPROG, vert_scheme_type=EXPLICIT, sampling=1)),
    # the same case with another value in the level below the TKE tracer: isolates the out-of-bounds read
    "tke_explicit_below": ("terrain", 8, dict(below_seed=80), dict(inwp_turb=IPROG, vert_scheme_type=EXPLICIT, sampling=1)),
    # the first two again, with ICON's own edge winds at half levels in the module arrays that this path never sets (vote C8)
    "tke_implicit_winds": ("terrain", 7, {}, dict(inwp_turb=IPROG, edge_winds=1)),
    "tke_explicit_winds": ("terrain", 8, {}, dict(inwp_turb=IPROG, vert_scheme_type=EXPLICIT, sampling=1, edge_winds=1)),
    # exactly neutral columns (uniform flat layers), cells without TKE, a step long enough for negative TKE
    "tke_edges": ("flat", 9, dict(edges=True), dict(inwp_turb=IPROG, km_min=0.5, dt=60.0)),
    "tke_band": ("terrain", 10, dict(band=True), dict(inwp_turb=IPROG, km_min=52.5)),
}

_C, _E, _V, _K, _H = "c", "e", "v", NLEV, NLEV + 1
METRIC_IN = dict(
    wgtfac_c=(_C, _H), wgtfacq_c=(_C, 3), wgtfacq1_c=(_C, 3), wgtfac_e=(_E, _H), wgtfacq_e=(_E, 3), wgtfacq1_e=(_E, 3),
    mixing_length_sq=(_C, _H), ddqz_z_half=(_C, _H), inv_ddqz_z_half=(_C, _H), inv_ddqz_z_half_e=(_E, _H),
    inv_ddqz_z_half_v=(_V, _H), inv_ddqz_z_full=(_C, _K), inv_ddqz_z_full_e=(_E, _K),
    ddxn_z_full=(_E, _K), ddxn_z_half_e=(_E, _H), ddxt_z_full=(_E, _K), ddxt_z_half_e=(_E, _H))
METRIC_OUT = dict(   # made by ICON's init_vertical_grid_for_les
    ddxn_z_half_c=(_C, _H), ddxt_z_half_c=(_C, _H), ddxn_z_full_c=(_C, _K), ddxt_z_full_c=(_C, _K),
    ddxn_z_full_v=(_V, _K), ddxt_z_full_v=(_V, _K), ddxt_z_half_v=(_V, _H), inv_ddqz_z_full_v=(_V, _K))
STATE = dict(w=(_C, _H), vn=(_E, _K), rho=(_C, _K), exner=(_C, _K), u=(_C, _K), v=(_C, _K), temp=(_C, _K), tempv=(_C, _K),
             qv=(_C, _K), qc=(_C, _K), umfl_s=(_C, 1), vmfl_s=(_C, 1), shfl_s=(_C, 1), lhfl_s=(_C, 1),
             # arrays ICON adds to, clears or sets in part: their values before the call
             profiles=(_H, 5), mech_prod=(_C, _H), bruvais=(_C, _H), ddt_qv=(_C, _K), ddt_qc=(_C, _K))
# tke_tracer: ICON's full-level TKE tracer, plus the level nlev+1 that diffuse_tke reads out of bounds (vote Q4)
STATE_TKE = dict(tke_now=(_C, _H), tke_tracer=(_C, _K + 1), ddt_tke_adv=(_C, _K), km_ic=(_C, _H), kh_ic=(_C, _H))


GRID = dict(   # the ICONGrid fields the scheme needs, with the power of the length scale each one carries
    c2e=0, e2c=0, e2v=0, e2c2v=0, e2c2e=0, c2e2c2e=0, v2e=0, v2c=0, cell_xyz=0, tangent_orientation=0,
    primal_normal_cell_x=0, primal_normal_cell_y=0, primal_normal_vert_x=0, primal_normal_vert_y=0,
    dual_normal_vert_x=0, dual_normal_vert_y=0, c_lin_e=0, e_bln_c_s=0, c_intp=0,
    rbf_vec_coeff_c1=0, rbf_vec_coeff_c2=0, rbf_vec_coeff_e=0, rbf_vec_coeff_v1=0, rbf_vec_coeff_v2=0,
    radius=1, edge_vert_length=1, edge_cell_length=1, cell_area=2,
    inv_primal_edge_length=-1, inv_dual_edge_length=-1, inv_vert_vert_length=-1, geofac_div=-1)


def grid():
    """The Earth-size grid shrunk to RADIUS.  Building it at 800 m does not work: ICON's default width of the RBF
    kernel is a function of the resolution in km and gives coefficients of order 1000 for 450 m on so coarse a sphere."""
    from legoesm.grids.icon_grid import create_icon_grid
    g = create_icon_grid(1)
    s = RADIUS / float(g.radius)
    return {k: np.asarray(getattr(g, k)) * s**p if p else np.asarray(getattr(g, k)) for k, p in GRID.items()}


def _smooth(rng, xyz, n, waves=4):
    """Sum of random plane waves on the unit sphere, one amplitude set per column of the result."""
    return sum(np.sin(xyz @ rng.normal(0.0, 2.0, 3) + rng.uniform(0.0, 6.0))[:, None] * rng.normal(0.0, 1.0, n)
               for _ in range(waves))


def _lagrange(x0, xs):
    w = []
    for i in range(3):
        a, b = (xs[j] for j in range(3) if j != i)
        w.append((x0 - a) * (x0 - b) / ((xs[i] - a) * (xs[i] - b)))
    return np.stack(w, axis=-1)


def _operators(g):
    c, v2c = g["c_lin_e"], np.maximum(g["v2c"], 0)
    return (lambda a: c[:, :1] * a[g["e2c"][:, 0]] + c[:, 1:] * a[g["e2c"][:, 1]],
            lambda a: np.einsum("vk,vkl->vl", g["c_intp"], a[v2c]))


def metrics(g, name):
    """Terrain-following layers and ICON's metric coefficients for them (mo_vertical_grid.f90 definitions)."""
    rng = np.random.default_rng(100)
    to_edge, to_vert = _operators(g)
    if name == "flat":                                    # uniform layers: every weight is an exact binary fraction
        zs, eta = np.zeros((len(g["cell_xyz"]), 1)), np.linspace(1.0, 0.0, NLEV + 1)
    else:
        zs, eta = 40.0 * (4.0 + _smooth(rng, g["cell_xyz"], 1, waves=6)), np.linspace(1.0, 0.0, NLEV + 1) ** 1.5
    zh = zs + (ZTOP - zs) * eta[None, :]
    zf = 0.5 * (zh[:, :-1] + zh[:, 1:])
    dzh = np.empty_like(zh)
    dzh[:, 1:-1] = zf[:, :-1] - zf[:, 1:]
    dzh[:, 0], dzh[:, -1] = 2.0 * (zh[:, 0] - zf[:, 0]), 2.0 * (zf[:, -1] - zh[:, -1])
    wgt = np.full_like(zh, 0.5)
    wgt[:, 1:-1] = (zh[:, 1:-1] - zf[:, :-1]) / (zf[:, 1:] - zf[:, :-1])
    wq = _lagrange(zh[:, -1], [zf[:, -1], zf[:, -2], zf[:, -3]])
    wq1 = _lagrange(zh[:, 0], [zf[:, 0], zf[:, 1], zf[:, 2]])
    zv, e2c, e2v = to_vert(zh), g["e2c"], g["e2v"]
    dn = (zh[e2c[:, 1]] - zh[e2c[:, 0]]) * g["inv_dual_edge_length"][:, None]
    dt = g["tangent_orientation"][:, None] * (zv[e2v[:, 1]] - zv[e2v[:, 0]]) * g["inv_primal_edge_length"][:, None]
    if name == "flat":
        dn, dt = np.zeros_like(dn), np.zeros_like(dt)
    agl = zh - zh[:, -1:]
    les = 0.23 * np.minimum(300.0, (dzh * g["cell_area"][:, None]) ** 0.33333)
    return dict(wgtfac_c=wgt, wgtfacq_c=wq, wgtfacq1_c=wq1, wgtfac_e=to_edge(wgt), wgtfacq_e=to_edge(wq),
                wgtfacq1_e=to_edge(wq1), mixing_length_sq=(les * agl) ** 2 / ((les / 0.4) ** 2 + agl ** 2),
                ddqz_z_half=dzh, inv_ddqz_z_half=1.0 / dzh, inv_ddqz_z_half_e=to_edge(1.0 / dzh),
                inv_ddqz_z_half_v=to_vert(1.0 / dzh), inv_ddqz_z_full=1.0 / (zh[:, :-1] - zh[:, 1:]),
                inv_ddqz_z_full_e=1.0 / to_edge(zh[:, :-1] - zh[:, 1:]),
                ddxn_z_full=0.5 * (dn[:, :-1] + dn[:, 1:]), ddxn_z_half_e=dn,
                ddxt_z_full=0.5 * (dt[:, :-1] + dt[:, 1:]), ddxt_z_half_e=dt), zf - zh[:, -1:]


def band(st, settings, m, g, seed, run):
    """Move inputs next to the switches of the closure, so that stage C has cells inside the smoothing widths.

    ``run(state, settings)`` is one oracle run.  Smagorinsky: the first 40 columns get a theta_v profile whose N2/Pr is
    within 3 % of half the shear term (which does not depend on theta_v); in the others the mixing length puts Km within
    3 % of km_min.  Deardorff: the TKE of the stable cells puts the stability length within 3 % of the grid length.
    """
    rng, st = np.random.default_rng(seed), dict(st)
    if settings["inwp_turb"] == SMAG:
        half, n = 0.5 * run(st, settings)["mech_prod"], 40
        n2 = settings["turb_prandtl"] * half[:n] * rng.uniform(0.97, 1.03, (n, NLEV + 1))
        thv = st["tempv"] / st["exner"]
        for k in range(NLEV - 1, 0, -1):                  # N2 = g (thv[k-1] - thv[k]) / dz / thv_ic[k], solved upwards
            c = G * m["inv_ddqz_z_half"][:n, k]
            thv[:n, k - 1] = thv[:n, k] * (1.0 + n2[:, k] / (c - (1.0 - m["wgtfac_c"][:n, k]) * n2[:, k]))
        ratio = thv * st["exner"] / st["tempv"]
        st["temp"], st["tempv"] = st["temp"] * ratio, st["tempv"] * ratio
        km = np.maximum(run({**st, "mixing_length_sq": np.ones_like(half)}, {**settings, "km_min": 0.0})["km_ic"], 1e-6)
        st["mixing_length_sq"] = m["mixing_length_sq"].copy()
        st["mixing_length_sq"][n:] = (settings["km_min"] * rng.uniform(0.97, 1.03, km.shape) / km)[n:]
        return st
    thv = st["tempv"] / st["exner"]
    dz, w = m["ddqz_z_half"], m["wgtfac_c"]
    ic = np.concatenate([(m["wgtfacq1_c"] * thv[:, :3]).sum(1)[:, None], w[:, 1:-1] * thv[:, 1:] + (1.0 - w[:, 1:-1]) * thv[:, :-1],
                         (m["wgtfacq_c"] * thv[:, :-4:-1]).sum(1)[:, None]], axis=1)
    n2 = G * (ic[:, :-2] - ic[:, 2:]) / (dz[:, 1:-1] + dz[:, 2:]) / ic[:, 1:-1]
    length = (dz[:, 1:-1] * g["cell_area"][:, None]) ** 0.333333 * rng.uniform(0.97, 1.03, n2.shape)
    e = st["tke_now"][:, 1:-1]
    st["tke_now"][:, 1:-1] = np.where(n2 > 0.0, (length / 0.76) ** 2 * np.maximum(n2, 0.0), e)
    return st


def state(g, zagl, seed, tke, rest=False, edges=False, below_seed=None, band=False, exner_sfc=1.0):
    rng = np.random.default_rng(seed)
    nc, xyz = len(g["cell_xyz"]), g["cell_xyz"]
    to_edge, _ = _operators(g)

    def field(amp, n):
        return amp * (_smooth(rng, xyz, n) + 0.05 * rng.normal(size=(nc, n)))
    u, v, w = 6.0 + field(1.5, NLEV), field(1.5, NLEV), field(0.4, NLEV + 1)
    theta = 300.0 + 0.004 * np.maximum(zagl - 800.0, 0.0) - 0.002 * np.minimum(zagl, 400.0) + field(0.25, NLEV)
    exner = exner_sfc - G * zagl / (CPD * 300.0)
    qv = 0.012 * np.exp(-zagl / 1500.0) * (1.0 + field(0.05, NLEV))
    qc = np.where(rng.uniform(size=(nc, NLEV)) < 0.6, 0.0, 5e-4 * rng.uniform(size=(nc, NLEV)))
    temp = theta * exner
    tempv = temp * (1.0 + 0.61 * qv - qc)
    if edges:                                             # neutral columns: exner 1 and Tv = 300 K exactly
        exner[:20], tempv[:20] = 1.0, 300.0
    rho = P0 * exner ** (CPD / RD) / (RD * tempv)
    n_x, n_y = g["primal_normal_cell_x"], g["primal_normal_cell_y"]
    vn_c = u[g["e2c"]] * n_x[..., None] + v[g["e2c"]] * n_y[..., None]
    vn = g["c_lin_e"][:, :1] * vn_c[:, 0] + g["c_lin_e"][:, 1:] * vn_c[:, 1] + rng.normal(0.0, 0.1, (len(n_x), NLEV))
    # as in ICON, the cell winds are the RBF reconstruction of vn: ddt_u = (rbf(vn_new) - u) / dt then is the diffusion only
    u, v = (np.einsum("ck,ckl->cl", g[f"rbf_vec_coeff_c{i}"], vn[g["c2e2c2e"]]) for i in (1, 2))
    st = dict(w=w, vn=vn, rho=rho, exner=exner, u=u, v=v, temp=temp, tempv=tempv, qv=qv, qc=qc,
              umfl_s=field(0.1, 1), vmfl_s=field(0.1, 1), shfl_s=60.0 + field(40.0, 1), lhfl_s=100.0 + field(60.0, 1),   # positive upward: added to the lowest level (:3092)
              profiles=np.random.default_rng(seed + 2000).normal(0.0, 1.0, (NLEV + 1, 5)) * np.array([0.1, 0.1, 50.0, 100.0, 1.0]),
              mech_prod=np.full((nc, NLEV + 1), -999.0), bruvais=np.full((nc, NLEV + 1), -999.0),
              ddt_qv=np.ones((nc, NLEV)), ddt_qc=np.ones((nc, NLEV)))
    if rest:
        for k in ("u", "v", "w", "vn", "umfl_s", "vmfl_s"):
            st[k] = np.zeros_like(st[k])
    if tke:
        e = 0.4 * np.exp(rng.normal(0.0, 1.0, (nc, NLEV + 1)))
        if edges:
            e[::7, 2:6] = 0.0
        full = 0.5 * (e[:, :-1] + e[:, 1:]) * (1.0 + rng.normal(0.0, 0.05, (nc, NLEV)))
        below = np.random.default_rng(below_seed or seed + 1000).uniform(0.0, 3.0, (nc, 1))
        st.update(tke_now=e, tke_tracer=np.concatenate([full, below], axis=1),
                  ddt_tke_adv=rng.normal(0.0, 2e-3, (nc, NLEV)),
                  km_ic=10.0 ** rng.uniform(-3.5, 1.2, (nc, NLEV + 1)), kh_ic=10.0 ** rng.uniform(-3.5, 1.5, (nc, NLEV + 1)))
    return st
