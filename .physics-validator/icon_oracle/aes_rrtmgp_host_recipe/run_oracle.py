"""Run the compiled ICON-AES radiation-host oracle on the fixtures, compare two runs, report coverage.

    python run_oracle.py fixtures <liboracle.so> <outdir> <icon data dir>
    python run_oracle.py compare <dirA> <dirB>          # bitwise, every array of every case file
    python run_oracle.py coverage <gcov dir> <report>   # lines / branches the fixtures never reach
    python run_oracle.py selfcheck <dir>                # wiring identities and switch-side counts

A case file holds the resolved configuration (``set_*``), the oracle outputs (``out_*``) and, for the
whole-driver cases, what the host handed to the library (``cap_*``) and the order of the library calls
(``log``).  The whole-driver cases share one set of inputs (``in_*``) and spectral metadata (``spec_*``)
in chain_inputs.npz; a case file repeats only what it replaces (``load_case``).
Nothing here computes scheme arithmetic: arrays go to the compiled ICON routines and come back.
"""
import ctypes
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import fixtures as fx  # noqa: E402

SENTINEL = fx.SENTINEL
NCOL_LEAF, KLEV_LEAF, NCOL_CHAIN, KLEV_CHAIN = 16, 24, 12, 20
BAND_AXIS = ("sfc_emis", "sfc_alb_dir", "sfc_alb_dif")     # (band, column) arrays of the library calls
SCHEME_FILES = ("mo_rte_rrtmgp_radiation", "mo_rte_rrtmgp_interface", "mo_cloud_gas_profiles",
                "mo_fluxes_icon", "mo_radiation_general", "mo_radiation_solar_data")


class Oracle:
    def __init__(self, path):
        self.lib = ctypes.CDLL(str(path))
        if self.lib.oracle_wp_ok() != 1:
            raise SystemExit("oracle working precision is not 64-bit")

    def clear(self):
        self.lib.oracle_clear()

    def put(self, key, value):
        a = np.asfortranarray(np.atleast_1d(np.asarray(value, dtype=np.float64)))
        shp = (ctypes.c_int * a.ndim)(*a.shape)
        self.lib.oracle_put(key.encode(), ctypes.c_int(a.ndim), shp, a.ctypes.data_as(ctypes.c_void_p))

    def dump(self):
        out, buf, rank, shp = {}, ctypes.create_string_buffer(64), ctypes.c_int(), (ctypes.c_int * 3)()
        for i in range(1, self.lib.oracle_nkeys() + 1):
            self.lib.oracle_key(ctypes.c_int(i), ctypes.c_int(64), buf, ctypes.byref(rank), shp)
            a = np.zeros(tuple(shp[:rank.value]), order="F")
            self.lib.oracle_get(ctypes.c_int(i), ctypes.c_int(a.size), a.ctypes.data_as(ctypes.c_void_p))
            out[buf.value.decode()] = a
        return out

    def run(self, name, *dims):
        d = (ctypes.c_int * max(len(dims), 1))(*dims)
        self.lib.oracle_run(name.encode(), ctypes.c_int(len(dims)), d)

    def log(self):
        buf = ctypes.create_string_buffer(16001)
        self.lib.oracle_log(ctypes.c_int(16001), buf)
        return [s for s in buf.value.decode().split(";") if s]

    def call(self, name, dims, inputs):
        """One compiled routine on its own inputs; returns its ``out_*`` arrays."""
        self.clear()
        for k, v in inputs.items():
            self.put(k, v)
        self.run(name, *dims)
        return {k[4:]: v for k, v in self.dump().items() if k.startswith("out_")}

    def cfg(self):
        self.lib.oracle_config(ctypes.c_int(1))
        return {k[4:]: float(v[0]) for k, v in self.dump().items() if k.startswith("cfg_")}

    def configure(self, overrides, vct_a):
        """ICON defaults (init_aes_*_config), the case's values, ICON's own eval_aes_*_config."""
        self.clear()
        self.lib.oracle_config(ctypes.c_int(0))
        cfg = self.cfg()
        if set(overrides) - set(cfg):
            raise SystemExit(f"unknown configuration names {sorted(set(overrides) - set(cfg))}")
        cfg.update(overrides)
        for k, v in cfg.items():
            self.put("cfg_" + k, [float(v)])
        self.put("vct_a", vct_a)
        self.lib.oracle_config(ctypes.c_int(2))
        self.lib.oracle_config(ctypes.c_int(3))
        cfg = self.cfg()
        self.clear()
        return cfg

    def spectral(self, sp):
        self.clear()
        for k, v in sp.items():
            self.put(k, v)
        self.run("spectral", sp["sw_band_lims_wvn"].shape[1], sp["sw_solar_source"].size,
                 sp["lw_band_lims_wvn"].shape[1])
        self.clear()


def icon_spectral(data):
    """Spectral metadata of ICON's own tables at the pinned commit (vote V5); values are banked."""
    import netCDF4

    def rd(ds, name):
        return np.ma.filled(ds.variables[name][...], np.nan).astype(np.float64)

    sp = {}
    with netCDF4.Dataset(data / "rrtmgp-gas-sw-g112.nc") as ds:
        sp["sw_band_lims_wvn"] = rd(ds, "bnd_limits_wavenumber").T.copy()
        sp["sw_band2gpt"] = rd(ds, "bnd_limits_gpt").T.copy()
        name = "solar_source_quiet" if "solar_source_quiet" in ds.variables else "solar_source"
        sp["sw_solar_source"] = rd(ds, name)
    with netCDF4.Dataset(data / "rrtmgp-gas-lw-g128.nc") as ds:
        sp["lw_band_lims_wvn"] = rd(ds, "bnd_limits_wavenumber").T.copy()
        sp["lw_band2gpt"] = rd(ds, "bnd_limits_gpt").T.copy()
        press, temp = rd(ds, "press_ref"), rd(ds, "temp_ref")
        sp.update(lw_press_min=press.min(), lw_press_max=press.max(), lw_temp_min=temp.min(), lw_temp_max=temp.max())
    for band in ("lw", "sw"):
        with netCDF4.Dataset(data / f"rrtmgp-cloud-optics-coeffs-{band}.nc") as ds:
            for name in ("radliq_lwr", "radliq_upr", "radice_lwr", "radice_upr"):
                sp[f"cld_{band}_{name}"] = rd(ds, name).reshape(-1)[0]
    for k, v in sp.items():
        if not np.all(np.isfinite(v)):
            raise SystemExit(f"non-finite spectral metadata {k}")
    return {k: np.asarray(v, dtype=np.float64) for k, v in sp.items()}


def blocks_of(jcs, jce, nproma, nproma_sub):
    """Column ranges of the onBlock calls (mo_rte_rrtmgp_interface.f90:399, :455-456); a wrong split
    makes the library stand-ins stop on a shape mismatch."""
    if jcs == 1 and jce - jcs + 1 == nproma and nproma_sub == nproma:
        return [(1, nproma)]
    return [(a, min(a + nproma_sub - 1, jce)) for a in range(jcs, jce + 1, nproma_sub)]


def check_finite(case, arrays):
    bad = [k for k, v in arrays.items() if v.dtype.kind == "f" and not np.all(np.isfinite(v))]
    if bad:
        raise SystemExit(f"case {case}: non-finite oracle arrays {bad}; no fixture written")


def save(outdir, case, arrays):
    arrays = {k: v if np.ndim(v) == 0 else np.ascontiguousarray(v) for k, v in arrays.items()}
    check_finite(case, arrays)
    np.savez_compressed(outdir / f"{case}.npz", **arrays)
    n_out = sum(k.startswith(("out_", "cap_")) or "_out_" in k for k in arrays)
    print(f"case {case}: {len(arrays)} arrays, {n_out} oracle outputs")


def prefixed(prefix, d):
    return {prefix + k: np.asarray(v) for k, v in d.items()}


def chain_inputs(spectra, tables):
    """The one set of columns and library replies every whole-driver case runs on."""
    n, k = NCOL_CHAIN, KLEV_CHAIN
    col = fx.columns(n, k, fx.CASE_SEED, float(tables["grav"][0]))
    # the 14-band irradiance the caller hands over: the CMIP6 table rotated to RRTMGP band order and
    # scaled (mo_aes_phy_bcs.f90:331-335, not part of this scheme); a plain input here
    col["ssi_radt"] = np.roll(tables["ssi_cmip6_picontrol"], 1) * 1.0325
    col["vct_a"] = col["zh"][0]
    return col, {name: chain_replies(sp) for name, sp in spectra.items()}


def chain_replies(sp):
    return fx.replays(NCOL_CHAIN, KLEV_CHAIN, sp["sw_band_lims_wvn"].shape[1], sp["sw_solar_source"].size,
                      sp["lw_band_lims_wvn"].shape[1], fx.CASE_SEED)


def run_chain(orc, case, overrides, opt, spectra, col, replies):
    n, k = NCOL_CHAIN, KLEV_CHAIN
    layout = opt.get("spectral", "real")
    sp, rep = spectra[layout], replies[layout]
    jcs, jce = opt.get("jcs", 1), opt.get("jce", n)
    cfg = orc.configure(dict(fx.RUN, nproma_sub=opt.get("nproma_sub", n), **overrides), col["vct_a"])
    orc.spectral(sp)
    arrays = prefixed("set_", {**cfg, "jcs": jcs, "jce": jce, "nproma": n, "klev": k})
    if layout != "real":      # this case replaces the spectral layout and the replies of chain_inputs.npz
        arrays.update(prefixed("in_", rep))
        arrays.update(prefixed("spec_", sp))

    # the configuration-dependent leaves on the same columns, called directly
    ntr = int(cfg["ntracer"])
    arrays.update(prefixed("leaf_gas_table_out_", orc.call("init_gas_profiles", (), {})))
    gas_in = {key: col[key] for key in ("pp_hl", "pp_fl", "xq_trc")}
    gas_in["o3_model_levels"] = rep["o3_model_levels"]
    arrays.update(prefixed("leaf_gas_profiles_out_", orc.call("gas_profiles", (n, k, ntr), gas_in)))
    arrays.update(prefixed("leaf_cloud_profiles_out_", orc.call(
        "cloud_profiles", (n, k, ntr), {key: col[key] for key in ("xq_trc", "xm_air")})))

    # the whole driver
    orc.clear()
    put = {key: v for key, v in col.items() if key != "vct_a"}
    put["o3_model_levels"] = rep["o3_model_levels"]
    put.update({key: v for key, v in rep.items() if key.startswith("kinne_")})
    lw = (["clr"] if cfg["lclrsky_lw"] else []) + ["all"]
    sw = (["clr"] if cfg["lclrsky_sw"] else []) + ["all"]
    blocks = blocks_of(jcs, jce, n, int(cfg["nproma_sub"]))
    for b, (a, e) in enumerate(blocks, 1):
        for band, tags in (("lw", lw), ("sw", sw)):
            for i, tag in enumerate(tags, 1):
                for d in ("up", "dn"):
                    put[f"b{b}_rte_{band}{i}_flux_{d}"] = rep[f"replay_{band}_{tag}_flux_{d}"][a - 1:e]
        for name in ("up", "dn", "dir"):
            put[f"b{b}_rte_sw{len(sw)}_gpt_{name}_sfc"] = rep[f"replay_sw_all_gpt_{name}_sfc"][a - 1:e]
    for key, v in put.items():
        orc.put(key, v)
    orc.run("rte_rrtmgp_radiation", jcs, jce, n, k, ntr)
    raw = orc.dump()
    log = orc.log()
    arrays.update({k2: v for k2, v in raw.items() if k2.startswith("out_")})

    aero = cfg["irad_aero"] != 0
    names = {f"rte_{band}{i}": f"{band}_{tag}" for band, tags in (("lw", lw), ("sw", sw)) for i, tag in enumerate(tags, 1)}
    names.update({"increment1": "aer_lw", "increment3": "aer_sw"} if aero else {})
    cap = {}
    for key in raw:
        m = re.fullmatch(r"b(\d+)_(.+)", key)
        if not m or key in put:
            continue
        name = m.group(2)
        if name.startswith("increment") and name.split("_")[0] not in names:
            continue                                   # cloud containers the stand-in never fills
        for old, new in names.items():
            if name.startswith(old + "_"):
                name = new + name[len(old):]
        cap.setdefault(name, {})[int(m.group(1))] = raw[key]
    for name, parts in cap.items():
        if sorted(parts) != list(range(1, len(blocks) + 1)):
            raise SystemExit(f"case {case}: capture {name} missing in a block: {sorted(parts)}")
        axis = 1 if name.endswith(BAND_AXIS) else 0
        arrays["cap_" + name] = np.concatenate([parts[b] for b in sorted(parts)], axis=axis)
    arrays["log"] = np.array(log)
    arrays["blocks"] = np.array(blocks)
    return arrays


def run_leaves(orc, spectra, tables, edge):
    """Every configuration-independent leaf on its own inputs (default columns or edge values)."""
    n, k = NCOL_LEAF, KLEV_LEAF
    sp, out = spectra["real"], {}
    col = fx.columns(n, k, fx.CASE_SEED + 100, float(tables["grav"][0]))
    cfg = orc.configure(dict(fx.RUN, nproma_sub=n), col["zh"][0])
    lim = [float(sp[f"cld_lw_{x}"]) for x in ("radliq_lwr", "radliq_upr", "radice_lwr", "radice_upr")]
    rng = np.random.default_rng(fx.CASE_SEED + 200 + edge)

    def leaf(tag, routine, dims, inputs):
        res = orc.call(routine, dims, inputs)
        out.update(prefixed(f"{tag}__in_", inputs))
        out.update(prefixed(f"{tag}__out_", res))
        return res

    if not edge:
        tp = leaf("temperature_pressure", "calculate_temperature_pressure", (n, k),
                  {key: col[key] for key in ("pp_hl", "pp_fl", "tk_fl", "tk_sfc")})
        leaf("clamp_plev", "clamp_pressure", (n, k + 1), dict(src=col["pp_hl"], low=0.0, high=1.0e6))
        leaf("clamp_play", "clamp_pressure", (n, k),
             dict(src=col["pp_fl"], low=sp["lw_press_min"], high=sp["lw_press_max"]))
        leaf("clamp_tlev", "clamp_temperature", (n, k + 1),
             dict(src=tp["tk_hl"], low=sp["lw_temp_min"], high=sp["lw_temp_max"]))
        leaf("clamp_tlay", "clamp_temperature", (n, k),
             dict(src=col["tk_fl"], low=sp["lw_temp_min"], high=sp["lw_temp_max"]))
        cp = orc.call("cloud_profiles", (n, k, 8), {key: col[key] for key in ("xq_trc", "xm_air")})
        cm = leaf("cloud_mass", "prepare_cloud_mass_for_optics", (n, k), dict(xm_liq=cp["xm_liq"], xm_ice=cp["xm_ice"]))
        size_in = dict(zlwp=cm["zlwp"], ziwp=cm["ziwp"], relmin=lim[0], relmax=lim[1], reimin=lim[2], reimax=lim[3],
                       **{key: col[key] for key in ("cdnc", "reff_ice", "dz")}, laland=col["loland"], laglac=col["loglac"])
        leaf("particle_size", "prepare_cloud_particle_size_for_optics", (n, k), size_in)
        inh = dict(zlwp=cm["zlwp"], ziwp=cm["ziwp"], tk_fl=col["tk_fl"], tk_sfc=col["tk_sfc"], pp_fl=col["pp_fl"],
                   pp_sfc=tp["pp_sfc"], laland=col["loland"], laglac=col["loglac"], lts=col["lts"],
                   **{key: cfg[key] for key in ("cinhomi", "cinhoml_cfo", "cinhoml_cfl", "cinhoml_sf",
                                                "cinhoml_del1", "cinhoml_del2")})
        jk = int(cfg["cinhoml_jk"])
        out["inhomogeneity__dim_cinhoml_jk"] = np.array(jk)
        leaf("inhomogeneity", "modify_hydrometeor_conc_by_inhomogeneity", (n, k, jk), inh)
        gt = orc.call("init_gas_profiles", (), {})
        for gas in ("ch4", "n2o"):
            leaf(f"tanh_{gas}", "tanh_profile", (n, k),
                 dict(pressure=col["pp_fl"], vpp=gt[f"vpp_{gas}"], gas_profile=1.7e-6 * (0.5 + rng.random((n, k)))))
        leaf("set_fractions", "set_fractions", (sp["sw_band_lims_wvn"].shape[1],), dict(band_lims_wvn=sp["sw_band_lims_wvn"]))
        reduce_cases = (("sw_all", 1, 1, 1), ("sw_clr", 1, 0, 1), ("lw_all", 0, 1, 1), ("lw_clr", 0, 0, 1))
        fields = (rng.random((3, 5, 14)), rng.random((2, 4, 16)))
    else:
        for tag, (low, high) in (("clamp_plev", (0.0, 1.0e6)),
                                 ("clamp_play", (float(sp["lw_press_min"]), float(sp["lw_press_max"])))):
            src = fx.edge_clamp(low, high)
            leaf(tag, "clamp_pressure", src.shape, dict(src=src, low=low, high=high))
        low, high = float(sp["lw_temp_min"]), float(sp["lw_temp_max"])
        src = np.array([[low - 1.0, low, np.nextafter(low, np.inf), 0.5 * (low + high)],
                        [np.nextafter(high, 0.0), high, high + 1.0, 0.0], [-0.0, 1.0e-300, -5.0, 1.0e4]])
        leaf("clamp_tlev", "clamp_temperature", src.shape, dict(src=src, low=low, high=high))
        leaf("clamp_tzero", "clamp_temperature", src.shape, dict(src=src, low=0.0, high=high))   # low = +0 vs src = -0
        cm_in = fx.edge_cloud_mass()
        leaf("cloud_mass", "prepare_cloud_mass_for_optics", cm_in["xm_liq"].shape, cm_in)
        ps = fx.edge_particle_size(lim)
        leaf("particle_size", "prepare_cloud_particle_size_for_optics", ps["zlwp"].shape, ps)
        # water content / droplet number = 1 and no clamp: the droplet radius is then the prefactor of
        # mo_rte_rrtmgp_interface.f90:1842 (a constant expression the compiler folds) times the breadth parameter
        unit = dict(zlwp=np.full((4, 3), 250.0), ziwp=np.zeros((4, 3)), cdnc=np.ones((4, 3)), reff_ice=np.full((4, 3), 2.0e-5),
                    dz=np.full((4, 3), 250.0), laland=ps["laland"], laglac=ps["laglac"], relmin=0.0, relmax=1.0e30,
                    reimin=lim[2], reimax=lim[3])
        leaf("particle_size_unit", "prepare_cloud_particle_size_for_optics", (4, 3), unit)
        # inhomogeneity: no blend (lts left unwritten), land /= ocean, level index beyond the column,
        # and the blend argument lts - del2 at exactly zero and of both signs
        m = 8
        base = dict(zlwp=50.0 * rng.random((m, k)), ziwp=20.0 * rng.random((m, k)), tk_fl=col["tk_fl"][:m],
                    tk_sfc=col["tk_sfc"][:m], pp_fl=col["pp_fl"][:m], pp_sfc=col["pp_hl"][:m, -1],
                    laland=col["loland"][:m], laglac=col["loglac"][:m], lts=col["lts"][:m],
                    cinhomi=0.8, cinhoml_cfo=0.4, cinhoml_cfl=0.4, cinhoml_sf=0.8, cinhoml_del1=2.0, cinhoml_del2=20.0)
        base["zlwp"][0, :3] = [0.0, -0.0, 1.0e-300]
        jk = k - 2
        first = leaf("inhomogeneity_blend", "modify_hydrometeor_conc_by_inhomogeneity", (m, k, jk), base)
        variants = (("noblend", dict(cinhoml_sf=0.4), jk), ("noblend_land", dict(cinhoml_sf=0.4, cinhoml_cfl=0.6), jk),
                    ("land", dict(cinhoml_cfl=0.6), jk), ("jk_beyond", {}, k + 5), ("jk_top", {}, 1),
                    ("del2_at_lts", dict(cinhoml_del2=float(first["lts"][0])), jk),
                    ("del1_zero", dict(cinhoml_del1=0.0), jk),     # never with lts - del2 = 0: ATAN2(0, 0) is undefined
                    ("del1_negative", dict(cinhoml_del1=-2.0), jk), ("factors_zero", dict(cinhomi=0.0, cinhoml_cfo=0.0), jk))
        for tag, change, jkv in variants:
            out[f"inhomogeneity_{tag}__dim_cinhoml_jk"] = np.array(jkv)
            leaf(f"inhomogeneity_{tag}", "modify_hydrometeor_conc_by_inhomogeneity", (m, k, jkv), dict(base, **change))
        out["inhomogeneity_blend__dim_cinhoml_jk"] = np.array(jk)
        gt = orc.call("init_gas_profiles", (), {})
        pres = col["pp_fl"][:4].copy()
        pres[0, :2] = gt["vpp_ch4"][1]            # pressure == vpp(2): LOG(1) = 0
        leaf("tanh_ch4", "tanh_profile", pres.shape,
             dict(pressure=pres, vpp=gt["vpp_ch4"], gas_profile=np.where(rng.random(pres.shape) < 0.2, 0.0, 1.8e-6)))
        leaf("tanh_flat", "tanh_profile", pres.shape,
             dict(pressure=pres, vpp=np.array([0.0, 500.0, 2.0]), gas_profile=np.full(pres.shape, 3.0e-7)))
        bands = fx.edge_bands()
        leaf("set_fractions", "set_fractions", (bands.shape[1],), dict(band_lims_wvn=bands))
        reduce_cases = (("sw_all_bottom_up", 1, 1, 0), ("lw_all_bottom_up", 0, 1, 0), ("sw_all_synthetic", 1, 1, 1))
        fields = (rng.random((1, 1, 14)), rng.random((2, 7, 2)), rng.random((2, 2, 1)))

    if edge:
        # configuration-dependent leaves under configurations no whole-driver case uses
        m = 4
        cloud_in = dict(xq_trc=col["xq_trc"][:m], xm_air=col["xm_air"][:m])
        for jks in (1, k, k + 1):                 # first cloudy level at the top, at the bottom, below the column
            orc.configure(dict(fx.RUN, nproma_sub=n, jks_cloudy=jks), col["zh"][0])
            out[f"cloud_profiles_jks{jks}__dim_jks_cloudy"] = np.array(jks)
            leaf(f"cloud_profiles_jks{jks}", "cloud_profiles", (m, k, 8), cloud_in)
        for tag, change in (("index_capped", dict(ico2=99, io3=99)), ("o3_5_coupled", dict(irad_o3=5, coupled_to_o3=1)),
                            ("o3_6", dict(irad_o3=6)), ("o3_4_coupled", dict(irad_o3=4, coupled_to_o3=1))):
            orc.configure(dict(fx.RUN, nproma_sub=n, **change), col["zh"][0])
            out.update(prefixed(f"gas_table_{tag}__in_", change))
            out.update(prefixed(f"gas_table_{tag}__out_", orc.call("init_gas_profiles", (), {})))
        orc.configure(dict(fx.RUN, nproma_sub=n), col["zh"][0])

    for tag, is_sw, is_all, top in reduce_cases:
        s = fx.synthetic_spectral() if edge else sp
        if edge and tag != "sw_all_synthetic":                  # 14 edge bands, one g-point each
            lims = fx.edge_bands()
            b2g = np.stack([np.arange(1., 15.), np.arange(1., 15.)])
        else:
            lims, b2g = s["sw_band_lims_wvn"], s["sw_band2gpt"]
        ngpt, m, nlev = int(b2g.max()), 6, 5
        ins = dict(band_lims_wvn=lims, band2gpt=b2g, flux_up=400.0 * rng.random((m, nlev)),
                   flux_dn=900.0 * rng.random((m, nlev)))
        sfc = {name: 9.0 * rng.random((m, ngpt)) for name in ("gpt_flux_up", "gpt_flux_dn", "gpt_flux_dn_dir")}
        full = {}
        for name, v in sfc.items():      # only the surface level is given; a read elsewhere would return NaN
            a = np.full((m, nlev, ngpt), np.nan)
            if is_sw and is_all:         # the only call that reads g-point fluxes (mo_fluxes_icon.f90:142)
                a[:, nlev - 1 if top else 0, :] = v
                ins[name + "_sfc"] = v
            full[name] = a
        res = orc.call("reduce_icon", (m, nlev, ngpt, lims.shape[1], is_sw, is_all, top),
                       {**full, **{key: v for key, v in ins.items() if not key.endswith("_sfc")}})
        out.update(prefixed(f"reduce_{tag}__in_", ins))
        out.update(prefixed(f"reduce_{tag}__out_", res))
        out[f"reduce_{tag}__dim_flags"] = np.array([is_sw, is_all, top])
    for i, field in enumerate(fields):
        leaf(f"reorient_{i}", "reorient_3d_wrt2", field.shape, dict(field=field))
        leaf(f"rearrange_{i}", "rearrange_bands2rrtmgp", field.shape, dict(field=field))
    return out


def fixtures_mode(lib_path, outdir, data):
    orc, outdir, data = Oracle(lib_path), pathlib.Path(outdir), pathlib.Path(data)
    outdir.mkdir(parents=True, exist_ok=True)
    tables = orc.call("tables", (), {})
    save(outdir, "tables", prefixed("out_", tables))
    spectra = {"real": icon_spectral(data), "synthetic": {k: np.asarray(v, dtype=np.float64)
                                                         for k, v in fx.synthetic_spectral().items()}}
    save(outdir, "leaf_default", run_leaves(orc, spectra, tables, 0))
    save(outdir, "leaf_edge", run_leaves(orc, spectra, tables, 1))
    col, replies = chain_inputs(spectra, tables)
    save(outdir, "chain_inputs", {**prefixed("in_", {**col, **replies["real"]}), **prefixed("spec_", spectra["real"])})
    for case, (overrides, opt) in fx.CHAIN.items():
        save(outdir, case, run_chain(orc, case, overrides, opt, spectra, col, replies))
    size = sum(f.stat().st_size for f in outdir.glob("*.npz"))
    print(f"RESULT fixtures {len(fx.CHAIN) + 4} files written to {outdir}, {size} bytes")


# Every category of switch-side counts the self-check must produce, with every side: a missing category, a
# missing side, a side with no fixture point, or a category not listed here fails the job.
GASES = ("h2o", "co2", "ch4", "n2o", "o3", "o2", "cfc11", "cfc12")
REQUIRED = {
    "clamp_pressure": ("raised", "lowered", "unchanged", "zero_sign_changed"),
    "clamp_temperature": ("raised", "lowered", "unchanged", "zero_sign_changed"),
    "mu0 = MAX(1e-10, MIN(1, pcos_mu0))": ("floored", "capped", "unchanged"),
    "day / night factor (pcos_mu0 > 0)": ("day", "night", "zero_or_negative_zero"),
    "cloud mask (qc + qi >= cqx, level >= jks_cloudy, frad_h2o /= 0)":
        ("cloudy", "below_cqx", "exactly_cqx", "above_jks_cloudy", "switched_off"),
    "cloud mass MAX(q m frad, 0)": ("negative_clipped", "kept"),
    "water path threshold (xm > 1e-7 kg/m2)": ("above", "not_above", "exactly_at"),
    "droplet radius (zlwp > 0; MAX(relmin, MIN(relmax, r)))": ("no_liquid", "at_min", "at_max", "inside"),
    "ice radius (ziwp > 0; MAX(reimin, MIN(reimax, 1e6 reff)))": ("no_ice", "at_min", "at_max", "inside"),
    "breadth parameter (land and not glacier)": ("continental", "maritime"),
    "gas MAX(vmr frad, 0), vap from a tracer": ("clipped", "kept"),
    "gas MAX(vmr frad, 0), co2 from a tracer": ("clipped", "kept"),
    "gas MAX(vmr frad, 0), o3 from a tracer": ("clipped", "kept"),
    "gas MAX(vmr frad, 0), o3 from the ozone input": ("clipped", "kept"),
    "visible fraction of a band MAX(0, MIN(1, x))": ("zero", "one", "between"),
    "stability blend of the liquid factor (cinhoml_sf /= cinhoml_cfo)": ("on", "off"),
    "leaf inhomogeneity: stability blend": ("on", "off"),
    "leaf inhomogeneity: atan2 argument lts - del2": ("negative", "zero", "positive"),
    "leaf inhomogeneity: level index MIN(cinhoml_jk, nlay)": ("limited", "not_limited"),
    "leaf inhomogeneity: land factor used (land and not glacier)": ("land", "other"),
    "reduce_icon: surface partition (SW and all-sky only)": ("computed", "skipped"),
    "reduce_icon: top_at_1": ("true", "false"),
    "driver: play limited at the call site": ("raised", "lowered", "unchanged"),
    "driver: plev limited at the call site": ("raised", "lowered", "unchanged"),
    "driver: tlay limited at the call site": ("raised", "lowered", "unchanged"),
    "driver: tlev limited at the call site": ("raised", "lowered", "unchanged"),
    "driver: cells where a droplet radius from the SCALED path would differ": ("cells",),
    "driver: cells where an ice radius from the SCALED path would differ (cinhomi = 0)": ("cells",),
    "driver: radius for SW = for LW": ("checked", "table_limits_differ"),
    "driver: bands with a fractional visible share in the albedo": ("fractional", "zero_or_one"),
    "driver: gas source options": tuple(f"{g}={v}" for g, vs in zip(GASES, (
        (0, 1), (0, 1, 2, 3), (0, 2, 3, 12, 13), (0, 2, 3, 12, 13), (0, 1, 4, 5, 6), (0, 2), (0, 2, 3), (0, 2, 3))) for v in vs),
    "driver: aerosol option": ("0", "12", "13", "18", "19"),
    "driver: clear-sky fluxes (lw, sw)": ("off_off", "on_on", "on_off", "off_on"),
    "driver: column range": ("whole_block", "sub_range", "chunks"),
    "leaf cloud_profiles: first cloudy level": ("at_the_top", "at_the_bottom", "below_the_column"),
    "leaf gas table variant": ("index_capped", "o3_5_coupled", "o3_6", "o3_4_coupled"),
}


def cloud_expected(q, m_air, other, cqx, jks, irad_h2o, frad):
    """mo_cloud_gas_profiles.f90:353-404 for one phase, in ICON's order of operations (a wiring check)."""
    if irad_h2o == 0:
        return np.zeros_like(q)
    xc = (0.0 if frad == 0.0 else 1.0) * np.where(q + other >= cqx, 1.0, 0.0)
    low = (np.arange(q.shape[1]) >= jks - 1)[None, :]
    return np.where(low, xc * np.maximum(q * m_air * frad, 0.0), 0.0)


def load_case(d, case):
    """A whole-driver case = the shared chain_inputs.npz overlaid with the case file."""
    z = dict(np.load(d / "chain_inputs.npz"))
    z.update(np.load(d / f"{case}.npz"))
    return z


def selfcheck_mode(d):
    """Checks of the INSTRUMENT; no banked value ever comes from here.  (1) Identities between banked arrays
    that hold if keys, shapes, column blocks and library replies are wired correctly.  (2) Cross-checks:
    simple host expressions re-evaluated in NumPy in ICON's order (vote V17), bitwise, or within 1e-12
    where a sum of several terms is involved.  (3) How many fixture points fall on each side of every
    MIN / MAX / MERGE / IF of the host (gcov sees no branch in a MIN, MAX or MERGE); every side listed
    in REQUIRED must be reached."""
    d, ok, bad, near, sides = pathlib.Path(d), 0, 0, 0, {}

    def same(case, what, a, b, rtol=None, zero_sign=True):
        """Bitwise equality; ``zero_sign=False`` lets +0 equal -0 (the sign of a MAX(-0, +0) is rule H3, left to
        the port comparison); ``rtol`` for sums of several terms.  Empty comparisons do not count."""
        nonlocal ok, bad, near
        a, b = np.asarray(a), np.asarray(b)
        if a.shape == b.shape and a.size == 0:
            return
        if rtol is not None and a.shape == b.shape and np.all(np.abs(a - b) <= rtol * np.abs(b)):
            near += 1
        elif rtol is None and a.shape == b.shape and (a.tobytes() == b.tobytes() or (not zero_sign and np.array_equal(a, b))):
            ok += 1
        else:
            bad += 1
            print(f"FAILED {case}: {what}")

    def add(name, **kw):
        for k, v in kw.items():
            sides.setdefault(name, {})[k] = sides.get(name, {}).get(k, 0) + int(np.sum(v))

    for case in fx.CHAIN:
        z = load_case(d, case)
        jcs, jce, n = int(z["set_jcs"]), int(z["set_jce"]), int(z["set_nproma"])
        c = slice(jcs - 1, jce)
        outside = np.ones(n, bool)
        outside[c] = False
        for band in ("lw", "sw"):
            up, dn = z[f"in_replay_{band}_all_flux_up"][c], z[f"in_replay_{band}_all_flux_dn"][c]
            for dr in ("up", "dn"):
                same(case, f"{band} all-sky {dr} profile is the library reply", z[f"out_{band}_{dr}w"][c],
                     z[f"in_replay_{band}_all_flux_{dr}"][c])
                x = z[f"out_{band}_{dr}w_clr"][c]
                ref = z[f"in_replay_{band}_clr_flux_{dr}"][c] if z[f"set_lclrsky_{band}"] else np.full_like(x, SENTINEL)
                same(case, f"{band} clear-sky {dr} profile (reply, or unwritten when off)", x, ref)
            for name, ref in (("up_toa", up[:, 0]), ("dn_sfc", dn[:, -1]), ("up_sfc", up[:, -1])):
                same(case, f"{band}_{name} is a pick of the profile", z[f"out_{band}_{name}"][c], ref)
        same(case, "sw_dn_toa is a pick of the profile", z["out_sw_dn_toa"][c], z["in_replay_sw_all_flux_dn"][c][:, 0])
        for key in sorted(z):
            if key.startswith("out_") and key not in ("out_lts", "out_cinhoml", "out_reff_ice"):
                v = z[key][outside]
                same(case, f"{key} unwritten outside jcs:jce", v, np.full_like(v, SENTINEL))
        same(case, "lts unwritten outside jcs:jce", z["out_lts"][outside], z["in_lts"][outside])
        same(case, "cinhoml unwritten outside jcs:jce", z["out_cinhoml"][outside], z["in_cinhoml"][outside])
        same(case, "lts and cinhoml enter as the unwritten mark", np.stack([z["in_lts"], z["in_cinhoml"]]),
             np.full((2, n), SENTINEL))
        same(case, "reff_ice unchanged", z["out_reff_ice"], z["in_reff_ice"])
        same(case, "surface temperature handed to the library", z["cap_lw_tsfc"], z["in_tk_sfc"][c])
        g = "leaf_gas_profiles_out_xvmr_"
        for lib, host in (("h2o", "vap"), ("co2", "co2"), ("ch4", "ch4"), ("o2", "o2"), ("o3", "o3"), ("n2o", "n2o")):
            same(case, f"{lib} handed to the library = gas_profiles called directly", z["cap_vmr_" + lib], z[g + host][c])
        for i, lib in enumerate(("cfc11", "cfc12")):
            same(case, f"{lib} handed to the library = gas_profiles called directly", z["cap_vmr_" + lib], z[g + "cfc"][c][:, :, i])
        same(case, "xv_ozn output = ozone of gas_profiles", z["out_xv_ozn"][c], z[g + "o3"][c])
        for b in range(z["cap_lw_all_sfc_emis"].shape[0]):
            same(case, f"emissivity in LW band {b + 1}", z["cap_lw_all_sfc_emis"][b], z["in_emissivity"][c])
        for name in ("play", "plev", "tlay"):
            same(case, f"{name}: SW gas optics gets what LW gets", z["cap_sw_" + name], z["cap_lw_" + name])
        # Cross-checks of the wiring: pass-through values and expressions of ONE IEEE operation per element are
        # compared bitwise with their NumPy counterpart.  They check the instrument; no banked value comes from them.
        pf, ph, tf, ts = z["in_pp_fl"][c], z["in_pp_hl"][c], z["in_tk_fl"][c], z["in_tk_sfc"][c]
        pmin, pmax, tmin, tmax = (z["spec_lw_" + x] for x in ("press_min", "press_max", "temp_min", "temp_max"))
        eps, nl = fx.EPS, pf.shape[1]
        j = np.arange(nl + 1.0)
        thl = (tf[:, :-1] * pf[:, :-1] * (pf[:, 1:] - ph[:, 1:-1]) + tf[:, 1:] * pf[:, 1:] * (ph[:, 1:-1] - pf[:, :-1])) \
            / (ph[:, 1:-1] * (pf[:, 1:] - pf[:, :-1]))
        top = tf[:, 0] - pf[:, 0] * (tf[:, 0] - thl[:, 0]) / (pf[:, 0] - ph[:, 1])
        thl = np.concatenate([top[:, None], thl, ts[:, None]], axis=1)
        for name, got, src, lo, hi, rtol in (
                ("play", z["cap_lw_play"], pf, pmin + j[:nl] * eps, pmax - (nl - 1 - j[:nl]) * eps, None),
                ("plev", z["cap_lw_plev"], ph, 0.0 + j * eps, 1000000.0 - (nl - j) * eps, None),
                ("tlay", z["cap_lw_tlay"], tf, tmin, tmax, None),
                ("tlev", z["cap_lw_tlev"], thl, tmin, tmax, 1.0e-12)):
            same(case, f"{name} = model value limited to the bounds of its call site", got, np.minimum(hi, np.maximum(lo, src)), rtol)
            near_src = np.isclose(got, src, rtol=1.0e-9, atol=0.0)
            add(f"driver: {name} limited at the call site", raised=(got > src) & ~near_src, lowered=(got < src) & ~near_src,
                unchanged=near_src)
        same(case, "tlev at the surface = limited tk_sfc", z["cap_lw_tlev"][:, -1], np.minimum(tmax, np.maximum(tmin, ts)))
        for band in ("lw", "sw"):
            net = z[f"out_{band}_dnw"][c] - z[f"out_{band}_upw"][c]
            same(case, f"q_r{band} = net flux difference across each layer", z[f"out_q_r{band}"][c], net[:, :-1] - net[:, 1:])
        same(case, "q_rad = q_rlw + q_rsw", z["out_q_rad"][c], z["out_q_rlw"][c] + z["out_q_rsw"][c])
        xl, xi = z["leaf_cloud_profiles_out_xm_liq"][c], z["leaf_cloud_profiles_out_xm_ice"][c]
        same(case, "LW liquid path = 1000 x cloud liquid mass above 1e-7", z["cap_lw_cld_lwp"], np.where(xl > 1.0e-7, xl * 1000.0, 0.0))
        same(case, "LW ice path = 1000 x cloud ice mass above 1e-7", z["cap_lw_cld_iwp"], np.where(xi > 1.0e-7, xi * 1000.0, 0.0))
        fac = z["out_cinhoml"][c][:, None]
        same(case, "SW liquid path = LW liquid path x cinhoml", z["cap_sw_cld_lwp"], z["cap_lw_cld_lwp"] * fac)
        same(case, "SW ice path = LW ice path x cinhomi", z["cap_sw_cld_iwp"], z["cap_lw_cld_iwp"] * z["set_cinhomi"])
        rl, rmin, rmax = z["cap_sw_cld_reliq"], z["spec_cld_sw_radliq_lwr"], z["spec_cld_sw_radliq_upr"]
        equal = all(z[f"spec_cld_sw_{x}"] == z[f"spec_cld_lw_{x}"] for x in ("radliq_lwr", "radliq_upr", "radice_lwr", "radice_upr"))
        add("driver: radius for SW = for LW", checked=equal, table_limits_differ=not equal)
        if equal:
            same(case, "droplet radius for SW = for LW (both from the unscaled path)", rl, z["cap_lw_cld_reliq"])
            same(case, "ice radius for SW = for LW", z["cap_sw_cld_reice"], z["cap_lw_cld_reice"])
        add("driver: cells where a droplet radius from the SCALED path would differ",
            cells=(z["cap_lw_cld_lwp"] > 0.0) & (rl > rmin) & (rl < rmax) & (fac != 1.0))
        add("driver: cells where an ice radius from the SCALED path would differ (cinhomi = 0)",
            cells=(z["cap_lw_cld_iwp"] > 0.0) & (z["set_cinhomi"] == 0.0) & (z["cap_sw_cld_reice"] > z["spec_cld_sw_radice_lwr"]))
        lims = z["spec_sw_band_lims_wvn"]
        frc = np.clip((lims[1] - 14500.0) / (lims[1] - lims[0]), 0.0, 1.0)[:, None]
        add("driver: bands with a fractional visible share in the albedo", fractional=(frc > 0.0) & (frc < 1.0),
            zero_or_one=(frc == 0.0) | (frc == 1.0))
        for kind in ("dif", "dir"):
            same(case, f"band albedo ({kind}) = vis x frc + nir x (1 - frc)", z[f"cap_sw_all_sfc_alb_{kind}"],
                 z[f"in_alb_vis_{kind}"][c][None, :] * frc + z[f"in_alb_nir_{kind}"][c][None, :] * (1.0 - frc))
        inc, b2g, day = z["cap_sw_all_inc_flux"], z["spec_sw_band2gpt"].astype(int), z["in_pcos_mu0"][c] > 0.0
        sums = np.stack([inc[:, a - 1:e].sum(axis=1) for a, e in b2g.T], axis=1)
        same(case, "band sums of the incident flux = ssi_radt in day columns", sums[day],
             np.broadcast_to(z["in_ssi_radt"][:sums.shape[1]], sums[day].shape), rtol=1.0e-12)
        for lib, key, const in (("co2", "co2", "ghg_co2vmr"), ("ch4", "ch4", "ghg_ch4vmr"), ("n2o", "n2o", "ghg_n2ovmr"),
                                ("o2", "o2", None), ("cfc11", "cfc11", "ghg_cfcvmr1"), ("cfc12", "cfc12", "ghg_cfcvmr2")):
            irad, got = int(z["set_irad_" + key]), z["cap_vmr_" + lib]
            if irad in (0, 2, 3):                # a constant: nothing, the namelist value or the scenario value, times frad
                value = 0.0 if irad == 0 else z["set_vmr_" + key] if irad == 2 else z["set_" + const]
                same(case, f"{lib} = constant source x frad", got, np.full_like(got, np.maximum(value * z["set_frad_" + key], 0.0)))
        if z["set_irad_aero"] != 0:      # index-coded aerosol arrays: where does each element end up?
            same(case, "aerosol LW = Kinne array flipped vertically", z["cap_aer_lw_tau"], z["in_kinne_tau_lw"][c][:, ::-1, :])
            for cap, src in (("tau", "tau"), ("ssa", "ssa"), ("g", "asy")):
                same(case, f"aerosol SW {cap} = Kinne array flipped vertically, last band moved first",
                     z[f"cap_aer_sw_{cap}"], np.roll(z[f"in_kinne_{src}_sw"][c][:, ::-1, :], 1, axis=2))
        if z["set_cinhoml_sf"] == z["set_cinhoml_cfo"]:
            same(case, "lts unwritten without the stability blend", z["out_lts"], z["in_lts"])
        add("stability blend of the liquid factor (cinhoml_sf /= cinhoml_cfo)",
            on=z["set_cinhoml_sf"] != z["set_cinhoml_cfo"], off=z["set_cinhoml_sf"] == z["set_cinhoml_cfo"])
        pc, mu = z["in_pcos_mu0"][c], z["cap_sw_all_mu0"]
        add("mu0 = MAX(1e-10, MIN(1, pcos_mu0))", floored=mu > pc, capped=mu < pc, unchanged=mu == pc)
        dark = np.all(z["cap_sw_all_inc_flux"] == 0.0, axis=1)
        same(case, "incident flux is zero in exactly the columns with pcos_mu0 <= 0", dark, ~(pc > 0.0))
        add("day / night factor (pcos_mu0 > 0)", day=~dark, night=dark, zero_or_negative_zero=pc == 0.0)
        qc, qi = z["in_xq_trc"][..., int(z["set_iqc"]) - 1], z["in_xq_trc"][..., int(z["set_iqi"]) - 1]
        low = np.arange(qc.shape[1])[None, :] >= int(z["set_jks_cloudy"]) - 1
        on = (z["set_irad_h2o"] == 1) & (z["set_frad_h2o"] != 0.0)
        liq, ice = z["leaf_cloud_profiles_out_xm_liq"], z["leaf_cloud_profiles_out_xm_ice"]
        cloudy = (qc + qi >= z["set_cqx"]) & low & on
        args = (z["in_xm_air"], z["set_cqx"], int(z["set_jks_cloudy"]), int(z["set_irad_h2o"]), float(z["set_frad_h2o"]))
        same(case, "cloud liquid mass = mask x MAX(qc m_air frad, 0)", liq, cloud_expected(qc, args[0], qi, *args[1:]), zero_sign=False)
        same(case, "cloud ice mass = mask x MAX(qi m_air frad, 0)", ice, cloud_expected(qi, args[0], qc, *args[1:]), zero_sign=False)
        add("cloud mask (qc + qi >= cqx, level >= jks_cloudy, frad_h2o /= 0)", cloudy=cloudy,
            below_cqx=(qc + qi < z["set_cqx"]) & low & on & ((qc > 0.0) | (qi > 0.0)), exactly_cqx=(qc + qi == z["set_cqx"]) & low & on,
            above_jks_cloudy=~low & (qc + qi >= z["set_cqx"]), switched_off=~np.broadcast_to(on, qc.shape))
        add("cloud mass MAX(q m frad, 0)", negative_clipped=cloudy & ((qc < 0.0) | (qi < 0.0)), kept=cloudy & (qc > 0.0))
        table = z["leaf_gas_table_out_mmr2vmr"]
        for gas, lib, idx, pos in (("vap", "h2o", "iqv", 0), ("co2", "co2", "ico2", 1), ("o3", "o3", "io3", 4)):
            irad, frad = int(z["set_irad_" + lib]), z["set_frad_" + lib]
            if irad == 1:          # tracer mass fraction x (amd / am_x) x frad, floored at zero
                v, how = z["in_xq_trc"][..., int(z["set_" + idx]) - 1], "a tracer"
                same(case, f"{gas} = MAX(tracer x mmr2vmr x frad, 0)", z[g + gas], np.maximum(v * table[pos] * frad, 0.0),
                     zero_sign=False)
            elif gas == "o3" and irad in (4, 5, 6):
                v, how = z["in_o3_model_levels"], "the ozone input"
                same(case, "o3 = MAX(ozone input x frad, 0)", z[g + gas], np.maximum(v * frad, 0.0), zero_sign=False)
            else:
                continue
            if frad > 0.0:
                add(f"gas MAX(vmr frad, 0), {gas} from {how}", clipped=v < 0.0, kept=v > 0.0)
        add("driver: gas source options", **{f"{x}={int(z['set_irad_' + x])}": 1 for x in GASES})
        add("driver: aerosol option", **{str(int(z["set_irad_aero"])): 1})
        add("driver: clear-sky fluxes (lw, sw)", **{"_".join("on" if z[f"set_lclrsky_{b}"] else "off" for b in ("lw", "sw")): 1})
        add("driver: column range", **{"whole_block" if len(z["blocks"]) == 1 and not outside.any() else
                                       "sub_range" if len(z["blocks"]) == 1 else "chunks": 1})
        if case in ("chain_default", "chain_clrsky_kinne"):
            print(f"FACT call order {case}: " + " ".join(str(x) for x in z["log"]))
        lw_l, sw_l = z["cap_lw_cld_lwp"], z["cap_sw_cld_lwp"]
        same(case, "LW cloud optics gets zero liquid path exactly where SW does", lw_l == 0.0, sw_l == 0.0)

    for f in ("leaf_default", "leaf_edge"):
        z = np.load(d / f"{f}.npz")
        tags = sorted({k.split("__")[0] for k in z.files})
        for tag in tags:
            if tag.startswith("clamp_"):
                src, tgt = z[f"{tag}__in_src"], z[f"{tag}__out_tgt"]
                add("clamp_pressure" if tag[6] == "p" else "clamp_temperature", raised=tgt > src, lowered=tgt < src,
                    unchanged=(tgt == src) & (np.signbit(tgt) == np.signbit(src)), zero_sign_changed=(tgt == src) & (np.signbit(tgt) != np.signbit(src)))
            elif tag == "cloud_mass":
                for ph, o in (("liq", "zlwp"), ("ice", "ziwp")):
                    x, y = z[f"{tag}__in_xm_{ph}"], z[f"{tag}__out_{o}"]
                    add("water path threshold (xm > 1e-7 kg/m2)", above=y != 0.0, not_above=y == 0.0, exactly_at=x == 1.0e-7)
            elif tag == "particle_size":
                zl, zi = z[f"{tag}__in_zlwp"], z[f"{tag}__in_ziwp"]
                rd, rc = z[f"{tag}__out_re_drop"], z[f"{tag}__out_re_cryst"]
                lo, hi = z[f"{tag}__in_relmin"], z[f"{tag}__in_relmax"]
                add("droplet radius (zlwp > 0; MAX(relmin, MIN(relmax, r)))", no_liquid=~(zl > 0.0), at_min=(zl > 0.0) & (rd == lo),
                    at_max=(zl > 0.0) & (rd == hi), inside=(zl > 0.0) & (rd > lo) & (rd < hi))
                lo, hi = z[f"{tag}__in_reimin"], z[f"{tag}__in_reimax"]
                add("ice radius (ziwp > 0; MAX(reimin, MIN(reimax, 1e6 reff)))", no_ice=~(zi > 0.0), at_min=(zi > 0.0) & (rc == lo),
                    at_max=(zi > 0.0) & (rc == hi), inside=(zi > 0.0) & (rc > lo) & (rc < hi))
                land = (z[f"{tag}__in_laland"] > 0.5) & ~(z[f"{tag}__in_laglac"] > 0.5)
                add("breadth parameter (land and not glacier)", continental=land, maritime=~land)
            elif tag.startswith("inhomogeneity"):
                blend = z[f"{tag}__in_cinhoml_sf"] != z[f"{tag}__in_cinhoml_cfo"]
                add("leaf inhomogeneity: stability blend", on=blend, off=~blend)
                add("leaf inhomogeneity: level index MIN(cinhoml_jk, nlay)",
                    limited=z[f"{tag}__dim_cinhoml_jk"] > z[f"{tag}__in_tk_fl"].shape[1],
                    not_limited=z[f"{tag}__dim_cinhoml_jk"] <= z[f"{tag}__in_tk_fl"].shape[1])
                if blend:
                    x = z[f"{tag}__out_lts"] - z[f"{tag}__in_cinhoml_del2"]
                    same(f, f"{tag}: ATAN2 never gets two zero arguments (undefined in Fortran)",
                         np.any((x == 0.0) & (z[f"{tag}__in_cinhoml_del1"] == 0.0)), np.array(False))
                    add("leaf inhomogeneity: atan2 argument lts - del2", negative=x < 0.0, zero=x == 0.0, positive=x > 0.0)
                else:
                    same(f, f"{tag}: lts unwritten without the blend", z[f"{tag}__out_lts"], z[f"{tag}__in_lts"])
                land = (z[f"{tag}__in_laland"] > 0.5) & ~(z[f"{tag}__in_laglac"] > 0.5)
                add("leaf inhomogeneity: land factor used (land and not glacier)", land=land, other=~land)
            elif tag == "set_fractions":
                v = z[f"{tag}__out_frc_vis"]
                add("visible fraction of a band MAX(0, MIN(1, x))", zero=v == 0.0, one=v == 1.0, between=(v > 0.0) & (v < 1.0))
                same(f, "frc_nir + frc_vis: frc_par is nonzero in bands 9-11 only",
                     np.flatnonzero(z[f"{tag}__out_frc_par"]), np.array([8, 9, 10]))
            elif tag.startswith("reduce_"):
                sw, allsky, top = z[f"{tag}__dim_flags"]
                add("reduce_icon: surface partition (SW and all-sky only)", computed=sw and allsky, skipped=not (sw and allsky))
                add("reduce_icon: top_at_1", true=top, false=not top)
                part = np.stack([z[f"{tag}__out_{a}_{b}_sfc"] for a in ("vis", "par", "nir") for b in ("dn_dir", "dn_dff", "up")])
                if not (sw and allsky):
                    same(f, f"{tag}: partition unwritten", part, np.full_like(part, SENTINEL))
                itoa, isfc = (0, -1) if top else (-1, 0)
                same(f, f"{tag}: TOA / surface picks", np.stack([z[f"{tag}__out_flux_up_toa"], z[f"{tag}__out_flux_dn_sfc"]]),
                     np.stack([z[f"{tag}__in_flux_up"][:, itoa], z[f"{tag}__in_flux_dn"][:, isfc]]))
            elif tag.startswith("cloud_profiles_jks"):
                jks, q, m_air = int(z[f"{tag}__dim_jks_cloudy"]), z[f"{tag}__in_xq_trc"], z[f"{tag}__in_xm_air"]
                nlev = q.shape[1]
                for ph, a, b in (("liq", 1, 2), ("ice", 2, 1)):    # iqc = 2, iqi = 3 (fixtures.RUN); defaults cqx 1e-8, frad 1
                    same(f, f"{tag}: cloud {ph} mass = mask x MAX(q m_air frad, 0)", z[f"{tag}__out_xm_{ph}"],
                         cloud_expected(q[..., a], m_air, q[..., b], 1.0e-8, jks, 1, 1.0), zero_sign=False)
                add("leaf cloud_profiles: first cloudy level", **{"at_the_top" if jks == 1 else "at_the_bottom" if jks == nlev
                                                                  else "below_the_column": 1})
                same(f, f"{tag}: cloud present unless the first cloudy level is below the column",
                     np.any(z[f"{tag}__out_xm_liq"] != 0.0), np.array(jks <= nlev))
            elif tag.startswith("gas_table_"):
                irad, itrac = z[f"{tag}__out_irad"], z[f"{tag}__out_itrac"]
                expect = {"gas_table_index_capped": (itrac[[1, 4]], [8.0, 8.0]), "gas_table_o3_5_coupled": (irad[4], 4.0),
                          "gas_table_o3_6": (irad[4], 6.0), "gas_table_o3_4_coupled": (irad[4], 4.0)}[tag]
                same(f, f"{tag}: table entry read from the source", np.asarray(expect[0]), np.asarray(expect[1]))
                add("leaf gas table variant", **{tag[len("gas_table_"):]: 1})
            elif tag.startswith(("reorient_", "rearrange_")):
                x, y = z[f"{tag}__in_field"], z[f"{tag}__out_field"]
                same(f, f"{tag}: index permutation", y, x[:, ::-1, :] if tag.startswith("reorient_") else np.roll(x, 1, axis=2))

    sp = np.load(d / "chain_inputs.npz")
    lims, frc = sp["spec_sw_band_lims_wvn"], np.load(d / "leaf_default.npz")
    print("FACT ICON SW table (data/rrtmgp-gas-sw-g112.nc) band limits [cm-1] and compiled fractions par / vis / nir:")
    for b in range(lims.shape[1]):
        print(f"FACT   band {b + 1:2d}: {lims[0, b]:7.0f} - {lims[1, b]:7.0f}   par {frc['set_fractions__out_frc_par'][b]:.6f}"
              f"   vis {frc['set_fractions__out_frc_vis'][b]:.6f}   nir {frc['set_fractions__out_frc_nir'][b]:.6f}")
    print("FACT ICON SW bands in mo_radiation_general.f90 order (wavenum1 - wavenum2), for comparison:")
    t = np.load(d / "tables.npz")
    print("FACT   " + "  ".join(f"{i + 1}:{a:.0f}-{b:.0f}" for i, (a, b) in enumerate(zip(t["out_wavenum1"], t["out_wavenum2"]))))
    z, e = load_case(d, "chain_default"), np.load(d / "leaf_edge.npz")
    print("FACT configuration resolved by ICON's init_/eval_aes_*_config for chain_default (isolrad and the run setup are "
          "the fixture's): " + ", ".join(f"{k[4:]}={float(z[k]):.10g}" for k in sorted(z) if k.startswith("set_")))
    print("FACT table limits read by the host: " + ", ".join(f"{k[5:]}={float(z[k]):.10g}" for k in sorted(z)
                                                              if k.startswith("spec_") and np.ndim(z[k]) == 0))
    unit = e["particle_size_unit__out_re_drop"][:, 0]
    print("FACT droplet radius at water content / droplet number = 1 (prefactor x breadth parameter): "
          + ", ".join(f"land={int(a)} glacier={int(b)}: {r!r}" for a, b, r in
                      zip(e["particle_size_unit__in_laland"], e["particle_size_unit__in_laglac"], unit.tolist())))
    print("FACT compiled constants: " + ", ".join(f"{k[4:]}={float(t[k][0])!r}" for k in sorted(t.files) if t[k].size == 1))
    empty = 0
    for name in sorted(sides):
        txt = ", ".join(f"{k}={v}" for k, v in sides[name].items())
        zero = [k for k, v in sides[name].items() if v == 0]
        empty += len(zero)
        print(f"RESULT sides {name}: {txt}" + (f"   NOT REACHED: {zero}" if zero else ""))
    missing = [f"{name}: {k}" for name, keys in REQUIRED.items() for k in keys if sides.get(name, {}).get(k, 0) == 0]
    missing += [f"not registered: {name}" for name in sides if name not in REQUIRED]
    print(f"RESULT selfcheck identities: {ok} bitwise, {near} within 1e-12, {bad} FAILED; switch sides never reached: "
          f"{empty}; required sides missing: {missing}")
    return bad == 0 and empty == 0 and not missing


def compare_mode(a, b):
    a, b = pathlib.Path(a), pathlib.Path(b)
    files, bad, n = sorted(a.glob("*.npz")), 0, 0
    if not files or [f.name for f in files] != sorted(f.name for f in b.glob("*.npz")):
        print(f"RESULT compare FAILED: case files differ ({len(files)} vs {len(list(b.glob('*.npz')))})")
        return False
    for fa in files:
        za, zb = np.load(fa), np.load(b / fa.name)
        if sorted(za.files) != sorted(zb.files):
            bad += 1
            print(f"DIFF {fa.stem}: keys {sorted(set(za.files) ^ set(zb.files))}")
        for k in za.files:
            n += 1
            if k not in zb.files or za[k].shape != zb[k].shape or za[k].dtype != zb[k].dtype:
                bad += 1
                print(f"DIFF {fa.stem}/{k}: missing / shape / dtype")
            elif za[k].tobytes() != zb[k].tobytes():
                bad += 1
                print(f"DIFF {fa.stem}/{k}")
    print(f"RESULT compare {a.name} vs {b.name}: " + (f"BITWISE ({n} arrays in {len(files)} files)" if bad == 0
                                                        else f"{bad} of {n} arrays differ"))
    return bad == 0


def coverage_mode(gcov_dir, report):
    """Never-executed lines and source lines with a branch never taken, per scheme file (gcov -b -c)."""
    gcov_dir, lines = pathlib.Path(gcov_dir), []
    for name in SCHEME_FILES:
        f = gcov_dir / f"{name}.f90.gcov"
        if not f.exists():
            if name.startswith("mo_radiation_"):          # data-only modules: no executable line
                lines.append(f"RESULT coverage {name}.f90: no executable lines (data module)")
                continue
            raise SystemExit(f"coverage: {f} missing")
        never, untaken, src, executable = [], {}, None, 0
        for ln in f.read_text().splitlines():
            m = re.match(r"\s*([^:]+):\s*(\d+):(.*)", ln)
            if m:
                cnt, src = m.group(1).strip(), (int(m.group(2)), m.group(3).strip())
                if cnt != "-" and src[0] > 0:
                    executable += 1
                    if cnt.startswith(("#####", "=====")):
                        never.append(src)
            elif src and re.match(r"branch\s+\d+ (never executed|taken 0(%| |$))", ln):
                untaken[src[0]] = src[1]
        lines.append(f"RESULT coverage {name}.f90: {executable} executable lines, {len(never)} never executed, "
                     f"{len(untaken)} lines with a branch never taken")
        lines += [f"  never-executed {name}:{n}: {t[:110]}" for n, t in never]
        lines += [f"  untaken-branch {name}:{n}: {t[:110]}" for n, t in sorted(untaken.items())
                  if n not in {x for x, _ in never}]
    pathlib.Path(report).write_text("\n".join(lines) + "\n")
    print("\n".join(ln for ln in lines if ln.startswith("RESULT")))


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "fixtures":
        fixtures_mode(*sys.argv[2:5])
    elif mode == "compare":
        sys.exit(0 if compare_mode(sys.argv[2], sys.argv[3]) else 1)
    elif mode == "coverage":
        coverage_mode(sys.argv[2], sys.argv[3])
    elif mode == "selfcheck":
        sys.exit(0 if selfcheck_mode(sys.argv[2]) else 1)
    else:
        raise SystemExit(f"unknown mode {mode!r}")
