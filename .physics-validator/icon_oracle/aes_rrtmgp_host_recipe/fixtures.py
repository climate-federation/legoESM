"""Fixture INPUTS of the ICON-AES radiation-host oracle (RULES.md "Fixture design", votes V5, V6, V14).

Everything here builds plain input arrays; nothing here is oracle output.  Synthetic columns are
not a physical atmosphere, only a set of values that reaches every branch of the host routines.
Arrays follow ICON's layout: (column, level[, tracer or band]), level 1 = model top.
"""
import numpy as np

EPS = np.finfo(np.float64).eps
SENTINEL = -7777.0               # pre-fill of every output: a cell that still holds it was not written by ICON
SCALE_HEIGHT_M = 7000.0          # nominal heights z = H ln(p_sfc / p) of the synthetic columns
CASE_SEED = 20261223

# ICON run setup every case states explicitly (mo_aes_rad_config.f90:132: isolrad has no default
# and the model stops without one; tracer indices as mo_aes_phy_init.f90 assigns them).
# Eight tracers in every case (qv, qc, qi, qr, qs, qg and two more); the last two are registered as
# O3 and CO2 (io3, ico2) only in the case that reads them.
RUN = dict(isolrad=2, ntracer=8, iqv=1, iqc=2, iqi=3, iqs=5, iqt=7, ico2=0, io3=0, jks_cloudy=3)

# name -> (configuration overrides, options).  Options: columns (jcs, jce), nproma_sub, spectral.
# All cases run on the SAME columns and library replies (chain_inputs.npz), so two cases differ only
# in the configuration values listed here.
CHAIN = {
    "chain_default": ({}, {}),
    "chain_clrsky_kinne": (dict(lclrsky_lw=1, lclrsky_sw=1, irad_aero=12, lrad_aero_diag=1), {}),
    "chain_aero18": (dict(irad_aero=18, lclrsky_lw=1), {}),
    "chain_aero19": (dict(irad_aero=19, lclrsky_sw=1), {}),
    "chain_shifted": ({}, dict(jcs=3, jce=10, nproma_sub=8)),
    "chain_chunked": (dict(lclrsky_lw=1, lclrsky_sw=1, irad_aero=13), dict(nproma_sub=5)),
    "chain_gas_tracer": (dict(irad_co2=1, irad_o3=1, irad_ch4=3, irad_n2o=3, frad_co2=4.0, frad_o3=0.5,
                              ghg_ch4vmr=1.8e-6, ghg_n2ovmr=3.2e-7, io3=7, ico2=8), {}),
    "chain_gas_scenario_tanh": (dict(irad_co2=3, irad_ch4=13, irad_n2o=12, irad_cfc11=3, irad_cfc12=3,
                                     ghg_co2vmr=4.1e-4, ghg_ch4vmr=1.9e-6, ghg_n2ovmr=3.3e-7,
                                     ghg_cfcvmr1=2.3e-10, ghg_cfcvmr2=5.0e-10), {}),
    "chain_gas_zero": (dict(irad_h2o=0, irad_co2=0, irad_ch4=0, irad_n2o=0, irad_o3=0, irad_o2=0,
                            irad_cfc11=0, irad_cfc12=0), {}),
    "chain_ozone4": (dict(irad_o3=4), {}),
    "chain_ozone5": (dict(irad_o3=5, frad_o3=1.5), {}),
    "chain_ozone6_coupled": (dict(irad_o3=6, coupled_to_o3=1), {}),
    "chain_frad_h2o_0": (dict(frad_h2o=0.0), {}),
    "chain_noblend_land": (dict(cinhoml_sf=0.4, cinhoml_cfo=0.4, cinhoml_cfl=0.6, cinhomi=0.7, jks_cloudy=6), {}),
    "chain_cinhomi_0": (dict(cinhomi=0.0), {}),
    "chain_synthetic_bands": (dict(irad_ch4=12, irad_n2o=13, ghg_n2ovmr=3.1e-7, frad_h2o=0.5),
                              dict(spectral="synthetic")),
}


def columns(ncol, klev, seed, grav, ntracer=8):
    """Synthetic columns with ICON's driver argument names (mo_rte_rrtmgp_radiation.f90:42-126)."""
    rng = np.random.default_rng(seed)
    c = np.arange(ncol)
    p_sfc = 1.0e5 + 3.0e3 * np.sin(1.3 * c)
    p_sfc[1 % ncol] = 1.2e5            # full level above the gas-table pressure maximum
    p_sfc[2 % ncol] = 5.5e4            # high terrain
    p_top = 0.3 + 1.7 * rng.random(ncol)
    f = (np.arange(klev + 1) / klev) ** 3
    pp_hl = p_top[:, None] + (p_sfc - p_top)[:, None] * f[None, :]
    pp_hl[3 % ncol, 0:2] = [0.02, 1.2]  # top full level below the gas-table pressure minimum
    pp_fl = 0.5 * (pp_hl[:, :-1] + pp_hl[:, 1:])
    zh = SCALE_HEIGHT_M * np.log(p_sfc[:, None] / pp_hl)
    dz = zh[:, :-1] - zh[:, 1:]
    zf = 0.5 * (zh[:, :-1] + zh[:, 1:])
    t_sfc = 255.0 + 50.0 * rng.random(ncol)
    tk_fl = np.where(zf < 11.0e3, t_sfc[:, None] - 6.5e-3 * zf, t_sfc[:, None] - 71.5)
    tk_fl = tk_fl + np.clip(zf - 20.0e3, 0.0, 27.0e3) * 2.0e-3 - np.clip(zf - 51.0e3, 0.0, None) * 1.5e-3
    tk_fl = np.maximum(tk_fl, 150.0) + 2.0 * (rng.random((ncol, klev)) - 0.5)
    tk_fl[4 % ncol, 2:4] = [92.0, 97.5]   # below ICON's extended gas-table minimum (100 K)
    tk_fl[5 % ncol, -1] = 358.0           # above the gas-table maximum (355 K)
    tk_sfc = tk_fl[:, -1] + 8.0 * rng.random(ncol) - 3.0
    xm_air = (pp_hl[:, 1:] - pp_hl[:, :-1]) / grav

    sig = pp_fl / p_sfc[:, None]
    xq = np.zeros((ncol, klev, ntracer))
    xq[:, :, 0] = 3.0e-6 + 1.5e-2 * sig ** 3 * (0.3 + 0.7 * rng.random((ncol, klev)))            # qv
    xq[:, :, 1] = np.where((sig > 0.55) & (sig < 0.97), 5.0e-4 * rng.random((ncol, klev)), 0.0)  # qc
    xq[:, :, 2] = np.where((sig > 0.15) & (sig < 0.60), 1.0e-4 * rng.random((ncol, klev)), 0.0)  # qi
    xq[:, :, 3:6] = 1.0e-5 * rng.random((ncol, klev, 3))                                         # qr, qs, qg
    if ntracer >= 8:
        xq[:, :, 6] = 1.0e-8 + 1.5e-5 * np.exp(-((np.log(pp_fl) - np.log(1.0e3)) / 1.5) ** 2)    # O3 mass fraction
        xq[:, :, 7] = 6.1e-4 * (1.0 + 0.02 * (rng.random((ncol, klev)) - 0.5))                   # CO2 mass fraction
        xq[7 % ncol, 5, 6] = -2.0e-9      # negative tracer: MAX(.., 0) in gas_profiles
        xq[8 % ncol, 6, 7] = -1.0e-6
    k = klev - 3
    xq[6 % ncol, :, 1:3] = 0.0            # a clear column
    xq[7 % ncol, k, 1:3] = [1.0e-8, 0.0]                       # qc + qi == cqx exactly
    xq[8 % ncol, k, 1:3] = [np.nextafter(1.0e-8, 0.0), 0.0]    # just below cqx
    xq[9 % ncol, k, 1:3] = [0.5e-8, 0.5e-8]                    # sum == cqx
    xq[10 % ncol, k, 1:3] = [-1.0e-9, 5.0e-5]                  # negative liquid in a cloudy cell
    xq[11 % ncol, k, 1:3] = [3.0e-5, -2.0e-9]                  # negative ice in a cloudy cell
    xq[0, 1, 1:3] = [2.0e-5, 1.0e-5]                           # cloud above jks_cloudy: masked out
    xq[5 % ncol, 7, 0] = -1.0e-7                               # negative vapour: MAX(.., 0) in gas_profiles

    cdnc = 1.0e6 * (20.0 + 160.0 * rng.random((ncol, klev)))
    reff_ice = 8.0e-6 + 1.4e-4 * rng.random((ncol, klev))
    reff_ice[:, 0] = 5.0e-6               # below the ice table minimum (10 micron)
    reff_ice[:, 1] = 2.5e-4               # above the ice table maximum
    reff_ice[0, 8] = 1.0e-5
    reff_ice[1 % ncol, 8] = 1.8e-4
    mu0 = np.array([0.9, 0.5, 0.2, 1.0, 1.0e-3, 1.0e-12, 0.0, -0.0, -0.3, 1.3, 1.0e-300, 0.75])
    # Half-level pressures outside 0 .. 1e6 Pa, set after everything derived from pressure: the clamp of
    # plev (mo_rte_rrtmgp_interface.f90:853-855) then binds at its call site in the whole-driver cases.
    pp_hl[9 % ncol, 0] = -1.0e-3
    pp_hl[10 % ncol, -1] = 1.05e6
    land = np.array([0.0, 1.0, 1.0, 0.0])
    glac = np.array([0.0, 0.0, 1.0, 1.0])
    return dict(
        loland=land[c % 4], loglac=glac[c % 4], pcos_mu0=mu0[c % mu0.size],
        alb_vis_dir=0.04 + 0.8 * rng.random(ncol), alb_nir_dir=0.04 + 0.8 * rng.random(ncol),
        alb_vis_dif=0.04 + 0.8 * rng.random(ncol), alb_nir_dif=0.04 + 0.8 * rng.random(ncol),
        emissivity=0.95 + 0.05 * rng.random(ncol), tk_sfc=tk_sfc, zf=zf, zh=zh, dz=dz, pp_hl=pp_hl,
        pp_fl=pp_fl, tk_fl=tk_fl, xm_air=xm_air, xq_trc=xq, cdnc=cdnc, reff_ice=reff_ice,
        lts=np.full(ncol, SENTINEL), cinhoml=np.full(ncol, SENTINEL))


def replays(ncol, klev, nbndsw, ngptsw, nbndlw, seed):
    """What the library stand-ins hand back, and the inputs other schemes would supply."""
    rng = np.random.default_rng(seed + 1)
    r = {}
    for tag, up, dn in (("lw_clr", 480.0, 420.0), ("lw_all", 470.0, 430.0), ("sw_clr", 300.0, 1361.0),
                        ("sw_all", 350.0, 1300.0)):
        r[f"replay_{tag}_flux_up"] = up * rng.random((ncol, klev + 1))
        r[f"replay_{tag}_flux_dn"] = dn * rng.random((ncol, klev + 1))
    for name in ("up", "dn", "dir"):
        r[f"replay_sw_all_gpt_{name}_sfc"] = 12.0 * rng.random((ncol, ngptsw))
    # Aerosol arrays as the Kinne routine would hand them over (bands in ICON's RRTMG order, levels
    # bottom-up).  The host only reorders and copies them, so each element carries its own index
    # (column + 100 level + 10000 band, plus a marker per field) instead of an optical value.
    def coded(nb, marker):
        i, j, b = np.meshgrid(np.arange(1, ncol + 1), np.arange(1, klev + 1), np.arange(1, nb + 1), indexing="ij")
        return i + 100.0 * j + 10000.0 * b + marker
    r["kinne_tau_sw"] = coded(nbndsw, 0.0)
    r["kinne_ssa_sw"] = coded(nbndsw, 0.25)
    r["kinne_asy_sw"] = coded(nbndsw, 0.5)
    r["kinne_tau_lw"] = coded(nbndlw, 0.75)
    o3 = 1.0e-8 + 8.0e-6 * rng.random((ncol, klev))
    o3[2 % ncol, 4] = -3.0e-9             # negative ozone: MAX(.., 0) in gas_profiles
    r["o3_model_levels"] = o3
    return r


def synthetic_spectral():
    """A 12-band shortwave and 5-band longwave layout unlike the real tables (vote V5)."""
    lo = np.array([820., 2680., 3250., 4000., 5150., 7700., 9000., 12000., 13000., 16000., 22650., 38000.])
    hi = np.append(lo[1:], 50000.)
    ng = np.array([1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3])
    last = np.cumsum(ng)
    rng = np.random.default_rng(CASE_SEED + 7)
    lw_lo = np.array([10., 350., 630., 980., 1390.])
    return dict(
        sw_band_lims_wvn=np.stack([lo, hi]), sw_band2gpt=np.stack([last - ng + 1, last]).astype(float),
        sw_solar_source=5.0 + 40.0 * rng.random(int(last[-1])),
        lw_band_lims_wvn=np.stack([lw_lo, np.append(lw_lo[1:], 3250.)]),
        lw_band2gpt=np.stack([np.arange(1., 6.), np.arange(1., 6.)]),
        lw_press_min=3.0, lw_press_max=1.05e5, lw_temp_min=165.0, lw_temp_max=340.0,
        cld_lw_radliq_lwr=3.0, cld_lw_radliq_upr=20.0, cld_lw_radice_lwr=12.0, cld_lw_radice_upr=150.0,
        cld_sw_radliq_lwr=2.0, cld_sw_radliq_upr=25.0, cld_sw_radice_lwr=8.0, cld_sw_radice_upr=200.0)


def edge_clamp(low, high, n=7):
    """Rows = edge values, columns = levels (clamp_pressure bounds depend on the level)."""
    j = np.arange(n)
    lo, hi = low + j * EPS, high - (n - 1 - j) * EPS      # the level bounds, for exact-threshold rows
    vals = [np.full(n, v) for v in (-1.0, -0.0, 0.0, 1.0e-17, 0.5 * (low + high), high, 2.0 * high, low)]
    vals += [lo, hi, np.nextafter(lo, np.inf), np.nextafter(hi, -np.inf), np.nextafter(lo, -np.inf),
             np.nextafter(hi, np.inf)]
    return np.stack(vals)


def edge_cloud_mass():
    v = np.array([1.0e-7, np.nextafter(1.0e-7, 1.0), np.nextafter(1.0e-7, 0.0), 0.0, -0.0, -1.0e-3, 1.0e-12,
                  0.5, 1.0e-4, 3.0e-7])
    return dict(xm_liq=np.stack([v, v[::-1]]).T.copy(), xm_ice=np.stack([v[::-1], v]).T.copy())


def edge_particle_size(lim):
    """Zero / signed-zero / tiny water paths, both clamps of both radii, all four land masks."""
    relmin, relmax, reimin, reimax = lim
    zl = np.array([0.0, -0.0, 1.0e-300, 1.0e4, 50.0, 1.0e-6, 20.0, 80.0])
    zi = np.array([0.0, -0.0, 5.0, 1.0e-300, 30.0, 0.0, 12.0, -1.0])
    ncol, klev = 4, zl.size
    reff = np.array([reimin, reimax, np.nextafter(reimin, 0.0), np.nextafter(reimax, np.inf), 0.5 * (reimin + reimax),
                     2.0 * reimax, 0.1 * reimin, 40.0]) * 1.0e-6
    cdnc = np.array([1.0e3, 5.0e7, 1.0e8, 2.0e7, 2.0e7, 1.8e8, 4.0e7, 1.0e12])   # column 4: radius above relmax
    return dict(zlwp=np.tile(zl, (ncol, 1)), ziwp=np.tile(zi, (ncol, 1)), cdnc=np.tile(cdnc, (ncol, 1)),
                reff_ice=np.tile(reff, (ncol, 1)), dz=np.tile(np.linspace(120.0, 900.0, klev), (ncol, 1)),
                laland=np.array([0., 1., 1., 0.]), laglac=np.array([0., 0., 1., 1.]),
                relmin=relmin, relmax=relmax, reimin=reimin, reimax=reimax)


def edge_bands():
    """Band limits around the 14500 cm-1 visible / near-infrared boundary (14 bands: frc_par(9:11) exist)."""
    lo = np.array([100., 9000., 12000., 14500., 14000., 14499., 14500. - 1.0e-9, 16000., 30000., 14250., 13000.,
                   1000., 14400., 20000.])
    hi = np.array([2600., 14500., 14500. + 1.0e-9, 16000., 15000., 14501., 14500. + 1.0e-9, 22650., 50000.,
                   14750., 14000., 60000., 14600., 20001.])
    return np.stack([lo, hi])
