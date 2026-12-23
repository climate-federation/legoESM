"""Run the compiled ICON-AES radiation-host oracle on the fixtures, compare two runs, report coverage.

    python run_oracle.py fixtures <liboracle.so> <outdir> <icon data dir>
    python run_oracle.py compare <dirA> <dirB>          # bitwise, every array of every case file
    python run_oracle.py coverage <gcov dir> <report>   # lines / branches the fixtures never reach

A case file holds the inputs (``in_*``), the resolved configuration (``set_*``), the spectral metadata
of the library stand-ins (``spec_*``), the oracle outputs (``out_*``) and, for the whole-driver cases,
what the host handed to the library (``cap_*``) and the order of the library calls (``log``).
Nothing here computes scheme arithmetic: arrays go to the compiled ICON routines and come back.
"""
import ctypes
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import fixtures as fx  # noqa: E402

SENTINEL = -7777.0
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
    arrays = {k: np.ascontiguousarray(v) for k, v in arrays.items()}
    check_finite(case, arrays)
    np.savez_compressed(outdir / f"{case}.npz", **arrays)
    n_out = sum(k.startswith(("out_", "cap_")) or "_out_" in k for k in arrays)
    print(f"case {case}: {len(arrays)} arrays, {n_out} oracle outputs")


def prefixed(prefix, d):
    return {prefix + k: np.asarray(v) for k, v in d.items()}


def run_chain(orc, case, overrides, opt, spectra, tables):
    n, k = NCOL_CHAIN, KLEV_CHAIN
    sp = spectra[opt.get("spectral", "real")]
    nbsw, ngsw, nblw = sp["sw_band_lims_wvn"].shape[1], sp["sw_solar_source"].size, sp["lw_band_lims_wvn"].shape[1]
    jcs, jce = opt.get("jcs", 1), opt.get("jce", n)
    ov = dict(fx.RUN, nproma_sub=opt.get("nproma_sub", n), **overrides)
    seed = fx.CASE_SEED + sorted(fx.CHAIN).index(case)
    col = fx.columns(n, k, seed, float(tables["grav"][0]), ntracer=int(ov["ntracer"]))
    rep = fx.replays(n, k, nbsw, ngsw, nblw, seed)
    # the 14-band irradiance the caller hands over: the CMIP6 table rotated to RRTMGP band order and
    # scaled (mo_aes_phy_bcs.f90:331-335, not part of this scheme); a plain input here
    col["ssi_radt"] = np.roll(tables["ssi_cmip6_picontrol"], 1) * 1.0325
    vct_a = col["zh"][0]
    cfg = orc.configure(ov, vct_a)
    orc.spectral(sp)

    arrays = prefixed("in_", {**col, **rep, "vct_a": vct_a})
    arrays.update(prefixed("set_", {**cfg, "jcs": jcs, "jce": jce, "nproma": n, "klev": k}))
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
    put = dict(col)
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
                    ("del1_zero", dict(cinhoml_del1=0.0, cinhoml_del2=float(first["lts"][1])), jk),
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
            a[:, nlev - 1 if top else 0, :] = v
            full[name] = a
        res = orc.call("reduce_icon", (m, nlev, ngpt, lims.shape[1], is_sw, is_all, top), {**ins, **full})
        out.update(prefixed(f"reduce_{tag}__in_", {**ins, **{name + "_sfc": v for name, v in sfc.items()}}))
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
    for case, (overrides, opt) in fx.CHAIN.items():
        save(outdir, case, run_chain(orc, case, overrides, opt, spectra, tables))
    size = sum(f.stat().st_size for f in outdir.glob("*.npz"))
    print(f"RESULT fixtures {len(fx.CHAIN) + 3} case files written to {outdir}, {size} bytes")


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
    else:
        raise SystemExit(f"unknown mode {mode!r}")
