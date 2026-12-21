"""Seeded synthetic column fixtures for the ICON AES TMX oracle (vote V5).

ICON has no standalone TMX driver or reference data, so the inputs are synthetic but
physical: [ncol, nlev] arrays (level 0 = model top, ICON's jk = 1), half levels
[ncol, nlev+1].  Each fixture is a dict of float64 arrays and scalars; the same dict
feeds the compiled oracle (run_oracle.py) and the JAX port (compare_port.py).
"""
import numpy as np

G_ICON, RD_ICON = 9.80665, 287.04  # mo_granules_phys grav, rd (only to build plausible inputs)


def column_grid(rng, ncol, nlev, ztop=30000.0):
    zs = rng.uniform(0.0, 3000.0, ncol)
    eta = np.linspace(1.0, 0.0, nlev + 1) ** 1.6                    # stretched, finest at the ground
    zh = zs[:, None] + (ztop - zs[:, None]) * eta[None, :]          # interfaces, top first
    zf = 0.5 * (zh[:, :-1] + zh[:, 1:])
    dz = zh[:, :-1] - zh[:, 1:]
    dz_ic = np.empty((ncol, nlev + 1))
    dz_ic[:, 1:-1] = zf[:, :-1] - zf[:, 1:]
    dz_ic[:, 0] = 2.0 * (zh[:, 0] - zf[:, 0])
    dz_ic[:, -1] = 2.0 * (zf[:, -1] - zh[:, -1])
    wgtfac = np.full((ncol, nlev + 1), 0.5)
    wgtfac[:, 1:-1] = (zh[:, 1:-1] - zf[:, :-1]) / (zf[:, 1:] - zf[:, :-1])

    def lagrange(x0, xs):
        w = []
        for i in range(3):
            o = [j for j in range(3) if j != i]
            w.append((x0 - xs[o[0]]) * (x0 - xs[o[1]]) / ((xs[i] - xs[o[0]]) * (xs[i] - xs[o[1]])))
        return np.stack(w, axis=-1)
    wq = lagrange(zh[:, -1], [zf[:, -1], zf[:, -2], zf[:, -3]])     # bottom: levels nlev, nlev-1, nlev-2
    wq1 = lagrange(zh[:, 0], [zf[:, 0], zf[:, 1], zf[:, 2]])        # top: levels 1, 2, 3
    return dict(zh=zh, zf=zf, dz=dz, dz_ic=dz_ic, inv_dz_ic=1.0 / dz_ic, wgtfac_c=wgtfac,
                wgtfacq_c=wq, wgtfacq1_c=wq1, geopot_agl_ic=G_ICON * (zh - zh[:, -1:]))


def make(seed=0, ncol=24, nlev=40, dtime=600.0, log10_area=(6.5, 10.5), ice_ramp=False, nan_zero=False):
    rng = np.random.default_rng(seed)
    f = column_grid(rng, ncol, nlev)
    z = f["zf"] - f["zh"][:, -1:]
    t = np.where(z < 11000.0, 288.0 - 6.5e-3 * z, 216.5) + rng.normal(0.0, 1.5, (ncol, nlev))
    t[: ncol // 3, -4:] += np.linspace(0.0, 4.0, 4)                 # superadiabatic surface layers
    qv = 0.015 * np.exp(-z / 2500.0) * rng.uniform(0.5, 1.2, (ncol, nlev))

    def cond(scale):
        q = scale * rng.uniform(0.0, 1.0, (ncol, nlev)) ** 3
        q[rng.uniform(size=(ncol, nlev)) < 0.4] = 0.0
        return q
    qc, qi, qr, qs, qg = (cond(s) for s in (5e-4, 2e-4, 3e-4, 2e-4, 1e-4))
    pres = 1.0e5 * np.exp(-f["zf"] / 8000.0)
    tv = t * (1.0 + 0.61 * qv - qc - qi)
    rho = pres / (RD_ICON * tv)
    mp = 10.0 ** rng.uniform(-8.0, -3.0, (ncol, nlev + 1))
    mp[0] = 0.0                                                     # zero shear column (eps_louis floor)
    mp[1, ::3] = 0.0
    n2 = rng.uniform(-1.0e-3, 1.0e-3, (ncol, nlev + 1))
    n2[2] = 0.0
    # columns 3..5: Ri = 2 N2/mp straddling the classic cut 1 - Ri rPr = 0 (Ri = 1/3) and the
    # Louis crossover 1 - Ri rPr = (1 + b s |Ri|)^-4
    n2[3] = mp[3] * rng.uniform(0.1, 0.25, nlev + 1)
    n2[4] = mp[4] * rng.uniform(-0.2, 0.2, nlev + 1)
    n2[5] = mp[5] * rng.uniform(0.0, 3.0, nlev + 1)
    area = 10.0 ** rng.uniform(*log10_area, ncol)                   # default ~R2B10 .. R2B4 cell areas
    out = dict(
        f, ncol=ncol, nlev=nlev, dtime=dtime, temp=t, qv=qv, qc=qc, qi=qi, qr=qr, qs=qs, qg=qg,
        pres=pres, rho=rho, temp_virt=tv, mair=rho * f["dz"], mech_prod=mp, bruvais_in=n2, area=area,
        fract_land=rng.uniform(0.0, 1.0, ncol), fract_ice=np.clip(rng.uniform(0.3, 0.7, ncol), 0.0, 1.0),
        shfl=rng.uniform(-150.0, 250.0, ncol), ufts=rng.uniform(-150.0, 250.0, ncol),
        ufvs=rng.uniform(-300.0, 600.0, ncol), evapotrans=rng.uniform(-2.0e-5, 1.0e-4, ncol),
        qv_new=qv * (1.0 + rng.normal(0.0, 1e-3, (ncol, nlev))), qc_new=qc, qi_new=qi,
    )
    # Update_energy_tendencies inputs (drawn last: the arrays above are unchanged)
    u = rng.normal(0.0, 10.0, (ncol, nlev))
    v = rng.normal(0.0, 10.0, (ncol, nlev))
    q_snocpymlt = np.where(rng.uniform(size=ncol) < 0.5, 0.0, rng.uniform(0.0, 20.0, ncol))
    out.update(u=u, v=v, u_new=u * (1.0 - rng.uniform(0.0, 0.05, (ncol, nlev))),
               v_new=v * (1.0 - rng.uniform(0.0, 0.05, (ncol, nlev))),
               cvair=out["mair"] * rng.uniform(700.0, 730.0, (ncol, nlev)), q_snocpymlt=q_snocpymlt)
    # updated condensates differ from the old ones (vote V20; drawn last)
    out["qc_new"] = qc * (1.0 + rng.normal(0.0, 1e-3, (ncol, nlev)))
    out["qi_new"] = qi * (1.0 + rng.normal(0.0, 1e-3, (ncol, nlev)))
    if ice_ramp:   # three columns inside the fract_ice > 0.5 smoothing ramp, not land (vote V20)
        out["fract_ice"][6:9] = (0.502, 0.505, 0.509)
        out["fract_land"][6:9] = 0.2
    if nan_zero:   # vote V27: operand order of MIN/MAX on NaN and signed zero, interior half levels
        out["bruvais_in"][10, 5] = np.nan                  # Louis: MIN(1, f(NaN)); both: MAX(km_min, NaN avg)
        out["bruvais_in"][11, 20:22] = np.nan              # classic: MAX(0, NaN)
        out["mech_prod"][12, 3:8] = -0.0                   # classic: x = 0.5 (-0) - rPr (+0) = -0,
        out["bruvais_in"][12, 3:8] = 0.0                   #   MAX(0, -0) = -0 in gfortran 10.2
        out["area"][13] = np.nan                           # MIN(max_turb_scale, NaN) (classic: no Louis factor)
        out["area"][14] = 0.0                              # Louis: s = inf, Ri = 0 -> q = NaN, mls = 0:
        out["bruvais_in"][14, 10:13] = 0.0                 #   MAX(1 - Ri rPr, NaN) order -> km 0 vs NaN
    return out


# (name, make() kwargs, scheme settings).  Defaults = ICON's TMX namelist defaults
# (mo_turb_vdiff_config.f90:143-168): solver_type 2, energy_type 2, Louis on every surface.
DEFAULT = dict(solver_type=2, energy_type=2, use_louis=1, use_louis_land=1, use_louis_ice=1,
               louis_constant_b=4.2, smag_constant=0.23, max_turb_scale=300.0,
               turb_prandtl=0.33333333333, km_min=0.001, use_km_const=0, km_const=1.0,
               use_scale_turb_energy_flux=0, scale_turb_energy_flux=1.0, dissipation_factor=1.0)
CASES = [
    ("default", dict(seed=0), {}),
    ("dt30", dict(seed=1, dtime=30.0), {}),
    ("explicit_static", dict(seed=2, dtime=30.0), dict(solver_type=1, energy_type=1)),
    ("classic", dict(seed=3), dict(use_louis=0)),
    ("louis_land_ice_off", dict(seed=4), dict(use_louis_land=0, use_louis_ice=0)),
    ("km_const_scaled", dict(seed=5), dict(use_km_const=1, km_const=5.0,
                                           use_scale_turb_energy_flux=1, scale_turb_energy_flux=0.7,
                                           dissipation_factor=0.6)),
    # ~R2B11 .. R2B13 cells: (dz_ic*area)**0.33333 below max_turb_scale (vote V17)
    ("fine_grid", dict(seed=6, log10_area=(4.0, 6.5)), {}),
    # the two remaining use_louis_land / use_louis_ice combinations (vote V20)
    ("louis_land_off", dict(seed=7), dict(use_louis_land=0)),
    ("louis_ice_off", dict(seed=8, ice_ramp=True), dict(use_louis_ice=0)),
    # NaN / signed-zero operands at the MIN/MAX call sites (vote V27); hard limit only
    ("nan_signed_zero", dict(seed=9, nan_zero=True), {}),
    ("nan_signed_zero_classic", dict(seed=10, nan_zero=True), dict(use_louis=0)),
]


def stage2_inputs(fx, seed):
    """Append wind and diagnostic inputs without changing the existing draws."""
    rng = np.random.default_rng(seed)
    n, k = fx["ncol"], fx["nlev"]
    w = rng.normal(0.0, 0.2, (n, k + 1))
    w[:, (0, -1)] = 0.0
    # Both the zero and nonzero optional horizontal forcing paths, on existing cases.
    horizontal_w = rng.normal(0.0, 2e-6, (n, k + 1)) if seed else np.zeros_like(w)
    return dict(fx, gradient=rng.normal(0.0, 0.004, (n, k, 3, 3)), w=w, horizontal_w=horizontal_w,
                div_c=rng.normal(0.0, 0.003, (n, k)), inv_dzf=1.0 / fx["dz"],
                rho_e=fx["rho"], km_ie=rng.uniform(0.05, 1.5, (n, k + 1)),
                w_difference=rng.normal(0.0, 0.1, (n, k + 1)),
                inv_dual_edge_length=rng.uniform(1e-5, 1e-3, n),
                flux_dn_e=rng.uniform(-0.1, 0.1, n), tot_tend=rng.normal(0.0, 2e-6, (n, k)),
                v_reconstruction=rng.normal(0.0, 2e-6, (n, k)),
                km_sfc=rng.uniform(0.05, 1.0, n), kh_sfc=rng.uniform(0.05, 1.0, n),
                with_co2=bool(seed % 2), with_horizontal_w=bool(seed),
                co2=fx["qv"] * 0.025, co2flx=fx["evapotrans"] * 0.025)


STAGE2_OUTPUTS = {
    "P1": ("w_tend", "w_new"),
    "P2": ("vn_tend", "vn_new"),
    "P3": ("shear", "div_of_stress"),
    "P4": ("km", "kh"),
    "P5": ("ctgzvi", "dissip_ke_vi", "int_energy_vi_tend"),
    "P6": ("ghf", "ctgz", "theta_v", "rho_ic", "bruvais", "mech_prod", "km_ic", "kh_ic", "km_c"),
    "P7": (
        "step_qv_tend", "step_qv_new", "step_qc_tend", "step_qc_new", "step_qi_tend", "step_qi_new",
        "step_temp_tend", "step_temp_new", "step_vn_tend", "step_vn_new", "step_w_tend", "step_w_new",
        "step_u_tend", "step_u_new", "step_v_tend", "step_v_new", "step_heating", "step_dissip_ke",
    ),
}
STAGE2_CO2_OUTPUTS = ("step_co2_tend", "step_co2_new")
