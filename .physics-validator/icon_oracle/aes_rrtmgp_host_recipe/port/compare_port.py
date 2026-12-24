"""JAX port (radiation/icon_aes_rad_host.py) vs the banked compiled-ICON fixtures, bitwise.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python compare_port.py FIXTURE_DIR [--eager] [--no-libm] [--mutants] [--helpers]

default     every banked oracle array against the port at its hard limit, functions under ``jax.jit``, the
            port's pow / log / tanh / atan2 hooks swapped for glibc's (what gfortran calls)
--eager     the same without ``jax.jit``
--no-libm   XLA's own elementary functions (reports how many arrays then differ; no verdict)
--mutants   control: each entry of MUTANTS changes one operation of the port; every one must be caught
--helpers   how far two existing repo helpers of the same process are from ICON's arithmetic (vote V11)

Every ``out_*`` / ``cap_*`` / ``leaf_*`` array of the bank is compared, or is listed in NOT_PORTED with the
reason, or holds only the oracle's "not written by ICON" sentinel; anything else fails the run.
XLA on x86 flushes subnormal numbers to zero (rule R16 of the ICON ports): cells where port and oracle are both
below the smallest normal double and not both zero are counted and named, never silently accepted.
Exit status 4 = the comparison completed and is not bitwise (or a mutant was not caught).
"""
import argparse
import importlib.util
import inspect
import os
import platform
import textwrap
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics.radiation import icon_aes_rad_host as host

from legoesm import constants

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "aes_compare_port", HERE.parents[1] / "aes_muphys" / "port" / "compare_port.py")
_aes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_aes)
glibc_hook = _aes.glibc_hook

SENTINEL = -7777.0                       # run_oracle.py: cell not written by ICON
MISMATCH_EXIT = 4
HARD = host.ICON_AES_RAD_HOST_HARD_LIMIT
HOOKS = {"_pow": ("pow", 2), "_log": ("log", 1), "_tanh": ("tanh", 1), "_atan2": ("atan2", 2)}
RADII = ("radliq_lwr", "radliq_upr", "radice_lwr", "radice_upr")
XVMR = {"vap": "h2o", "co2": "co2", "o3": "o3", "o2": "o2", "ch4": "ch4", "n2o": "n2o"}
# banked arrays that are not output of a ported routine
NOT_PORTED = {
    "library reply handed back unchanged": tuple(
        f"out_{b}_{d}{c}" for b in ("lw", "sw") for d in ("dnw", "upw") for c in ("", "_clr")),
    "input returned unchanged (finding F6)": ("out_reff_ice",),
    "aerosol diagnostics of another scheme": tuple(
        f"out_aer_{k}" for k in ("aod_533", "ssa_533", "asy_533", "aod_2325", "ssa_2325", "asy_2325",
                                 "aod_9731")),
    "tracer and ozone-source bookkeeping (vote V23)": ("itrac", "irad"),
    "framework query": ("are_desired",),
    "constants the host layer does not use": ("grav", "pressure_scale", "inverse_pressure_scale",
                                              "wavenum1", "wavenum2", "delwave"),
    "solar tables ICON never reads (vote V39)": ("ssi_default", "ssi_amip", "ssi_cmip5_picontrol", "ssi_RCEdiurnOn",
                                                 "ssi_RCEdiurnOFF", "ssi_RCEmip_analytical"),
}
SKIP = {k for names in NOT_PORTED.values() for k in names}


# ---------------------------------------------------------------- fixture -> port arguments
def load_case(fixdir, case):
    """A whole-driver case = the shared chain_inputs.npz overlaid with the case file (run_oracle.py)."""
    z = dict(np.load(Path(fixdir) / "chain_inputs.npz"))
    z.update(np.load(Path(fixdir) / f"{case}.npz"))
    return z


def chain_names(fixdir):
    return sorted(p.stem for p in Path(fixdir).glob("chain_*.npz") if p.stem != "chain_inputs")


def config(z, widths=HARD):
    fields = host.IconAesRadHostConfig._fields
    st = {k[4:]: v for k, v in z.items() if k.startswith("set_") and k[4:] in fields}
    return host.IconAesRadHostConfig(**{k: int(v) if k.startswith("irad_") else float(v) for k, v in st.items()}, **widths)


def spectral(z):
    return host.IconAesSpectral(
        sw_band_lims_wvn=z["spec_sw_band_lims_wvn"], sw_band2gpt=z["spec_sw_band2gpt"],
        sw_solar_source=z["spec_sw_solar_source"], nbndlw=z["spec_lw_band_lims_wvn"].shape[1],
        **{k: float(z[f"spec_lw_{k}"]) for k in ("press_min", "press_max", "temp_min", "temp_max")},
        **{f"{b}_radius_limits": tuple(float(z[f"spec_cld_{b}_{k}"]) for k in RADII) for b in ("lw", "sw")})


def chain_arguments(z):
    """``(traced arrays, static arguments)`` of icon_aes_radiation_inputs on columns jcs:jce."""
    cols = slice(int(z["set_jcs"]) - 1, int(z["set_jce"]))
    q = z["in_xq_trc"][cols]

    def tracer(name):
        return q[:, :, int(z[f"set_{name}"]) - 1]

    a = dict(p_half=z["in_pp_hl"], p_full=z["in_pp_fl"], T_full=z["in_tk_fl"], T_sfc=z["in_tk_sfc"], m_air=z["in_xm_air"],
             dz=z["in_dz"], cdnc=z["in_cdnc"], reff_ice=z["in_reff_ice"], land=z["in_loland"] > 0.5,
             glacier=z["in_loglac"] > 0.5, cos_zenith=z["in_pcos_mu0"], emissivity=z["in_emissivity"],
             **{f"alb_{r}_{d}": z[f"in_alb_{r}_{d}"] for r in ("vis", "nir") for d in ("dir", "dif")})
    a = {k: v[cols] for k, v in a.items()} | dict(qv=tracer("iqv"), qc=tracer("iqc"), qi=tracer("iqi"),
                                                  # 14 values; ICON reads the first nbndsw (12 in one case)
                                                  ssi_radt=z["in_ssi_radt"][:z["spec_sw_band2gpt"].shape[1]])
    if int(z["set_irad_co2"]) == 1:
        a["q_co2"] = tracer("ico2")
    if int(z["set_irad_o3"]) == 1:
        a["q_o3"] = tracer("io3")
    if int(z["set_irad_o3"]) >= 4:
        a["o3_vmr"] = z["in_o3_model_levels"][cols]
    a["ghg_vmr"] = {g: float(z[f"set_ghg_{k}"]) for g, k in (("co2", "co2vmr"), ("ch4", "ch4vmr"), ("n2o", "n2ovmr"),
                                                           ("cfc11", "cfcvmr1"), ("cfc12", "cfcvmr2"))}
    return (jax.tree.map(jnp.asarray, a),
            dict(k_cloudy=int(z["set_jks_cloudy"]) - 1, k_lts=int(z["set_cinhoml_jk"]) - 1))


def run_chain(z, cfg, jit=jax.jit):
    """``{banked name: port array}`` of one whole-driver case."""
    spec, (a, static) = spectral(z), chain_arguments(z)
    cols = slice(int(z["set_jcs"]) - 1, int(z["set_jce"]))
    i = jit(lambda a: host.icon_aes_radiation_inputs(cfg, spec, **a, **static))(a)
    replay = {k[10:]: jnp.asarray(v[cols]) for k, v in z.items() if k.startswith("in_replay_")}
    lw_clear, sw_clear = ((replay[f"{b}_clr_flux_up"], replay[f"{b}_clr_flux_dn"]) if z[f"set_lclrsky_{b}"] else None
                          for b in ("lw", "sw"))
    o = jit(lambda r: host.icon_aes_radiation_outputs(
        spec, lw_up=r["lw_all_flux_up"], lw_dn=r["lw_all_flux_dn"], sw_up=r["sw_all_flux_up"],
        sw_dn=r["sw_all_flux_dn"], sw_gpt_up_sfc=r["sw_all_gpt_up_sfc"], sw_gpt_dn_sfc=r["sw_all_gpt_dn_sfc"],
        sw_gpt_dn_dir_sfc=r["sw_all_gpt_dir_sfc"], lw_clear=lw_clear, sw_clear=sw_clear))(replay)
    out = {f"out_{k}": v for k, v in o.items()}
    out |= {"out_lts": i.lts, "out_cinhoml": i.cinhoml, "out_xv_ozn": i.vmr["o3"]}
    out |= {f"cap_vmr_{g}": v for g, v in i.vmr.items()}
    out |= {f"leaf_gas_profiles_out_xvmr_{k}": i.vmr[g] for k, g in XVMR.items()}
    out["leaf_gas_profiles_out_xvmr_cfc"] = jnp.stack([i.vmr["cfc11"], i.vmr["cfc12"]], axis=2)
    xm = jit(lambda qc, qi, m: host.cloud_profiles(cfg, qc, qi, m, static["k_cloudy"]))(a["qc"], a["qi"], a["m_air"])
    out |= {"leaf_cloud_profiles_out_xm_liq": xm[0], "leaf_cloud_profiles_out_xm_ice": xm[1]}
    for band, cloud in (("lw", i.lw_cloud), ("sw", i.sw_cloud)):
        out |= {f"cap_{band}_play": i.play, f"cap_{band}_plev": i.plev, f"cap_{band}_tlay": i.tlay}
        out |= {f"cap_{band}_cld_{k}": v for k, v in zip(("lwp", "iwp", "reliq", "reice"), cloud)}
    out |= {"cap_lw_tlev": i.tlev, "cap_lw_tsfc": i.tsfc}
    for tag in ("all", "clr"):
        out |= {f"cap_lw_{tag}_sfc_emis": i.lw_sfc_emis, f"cap_sw_{tag}_mu0": i.mu0, f"cap_sw_{tag}_inc_flux": i.toa_flux,
                f"cap_sw_{tag}_sfc_alb_dir": i.albdir, f"cap_sw_{tag}_sfc_alb_dif": i.albdif}
    aer = {"lw_tau": host.reorient_3d_wrt2(jnp.asarray(z["in_kinne_tau_lw"]))}
    for name, key in (("tau", "tau"), ("ssa", "ssa"), ("g", "asy")):
        aer[f"sw_{name}"] = host.reorient_3d_wrt2(host.rearrange_bands2rrtmgp(jnp.asarray(z[f"in_kinne_{key}_sw"])))
    out |= {f"cap_aer_{k}": v[cols] for k, v in aer.items()}
    return out


def chain_reference(z):
    """The banked oracle arrays of a case on the computed columns, plus the static gas table."""
    cols = slice(int(z["set_jcs"]) - 1, int(z["set_jce"]))
    ref = {k: v[cols] for k, v in z.items()
           if k.startswith(("out_", "leaf_gas_profiles_out_", "leaf_cloud_profiles_out_"))}
    for band, clear, level, name in (("lw", "", 0, "dn_toa"), ("lw", "_clr", 0, "dn_toa"), ("lw", "_clr", -1, "up_sfc"),
                                     ("sw", "_clr", 0, "dn_toa")):       # local to ICON's host: the library's own value
        if not clear or z[f"set_lclrsky_{band}"]:
            ref[f"out_{band}_{name}{clear}"] = np.ascontiguousarray(
                z[f"in_replay_{band}_{'clr' if clear else 'all'}_flux_{name[:2]}"][cols][:, level])
    return ref | {k: v for k, v in z.items() if k.startswith("cap_")}


def gas_table(z, cfg, prefix):
    """The static table of init_gas_profiles: the port keeps it as configuration and module constants."""
    port = {"mmr2vmr": [host._MMR2VMR[g] for g in host.GASES], "frad": [getattr(cfg, f"frad_{g}") for g in host.GASES],
            "vmr": [getattr(cfg, f"vmr_{g}", -999999.0) for g in host.GASES],
            "vpp_ch4": host._TANH_VPP["ch4"], "vpp_n2o": host._TANH_VPP["n2o"]}
    ref = {k: v for k, v in z.items() if k.startswith(prefix)}
    return {prefix + k: np.array(v) for k, v in port.items()}, ref


def run_leaf(tag, i, dim, cfg, jit=jax.jit):
    """``{out name: port array}`` of one leaf fixture."""
    a = {k: jnp.asarray(v) for k, v in i.items() if np.ndim(v)}
    c = {k: float(v) for k, v in i.items() if not np.ndim(v)}
    masks = {n: a[k] > 0.5 for n, k in (("land", "laland"), ("glacier", "laglac")) if k in a}
    if tag == "temperature_pressure":
        return dict(zip(("pp_sfc", "tk_hl"), jit(host.calculate_temperature_pressure)(
            a["pp_hl"], a["pp_fl"], a["tk_fl"], a["tk_sfc"])))
    if tag.startswith("clamp_"):
        clamp = host.clamp_pressure if tag.startswith("clamp_p") else host.clamp_temperature
        return {"tgt": jit(lambda x: clamp(cfg, x, c["low"], c["high"]))(a["src"])}
    if tag == "cloud_mass":
        return dict(zip(("zlwp", "ziwp"), jit(lambda x, y: host.prepare_cloud_mass_for_optics(cfg, x, y))(
            a["xm_liq"], a["xm_ice"])))
    if tag.startswith("particle_size"):
        lim = tuple(c[k] for k in ("relmin", "relmax", "reimin", "reimax"))
        return dict(zip(("re_drop", "re_cryst"), jit(lambda a, m: host.prepare_cloud_particle_size_for_optics(
            cfg, lim, a["zlwp"], a["ziwp"], a["cdnc"], a["reff_ice"], a["dz"], **m))(a, masks)))
    if tag.startswith("inhomogeneity"):
        cfg = cfg._replace(**{k: v for k, v in c.items() if k.startswith("cinhom")})
        return dict(zip(("zlwp", "ziwp", "cinhoml", "lts"), jit(
            lambda a, m: host.modify_hydrometeor_conc_by_inhomogeneity(
                cfg, a["zlwp"], a["ziwp"], a["tk_fl"], a["tk_sfc"], a["pp_fl"], a["pp_sfc"], **m,
                k_lts=int(dim["cinhoml_jk"]) - 1))(a, masks)))
    if tag.startswith("tanh_"):
        vpp = tuple(float(x) for x in i["vpp"])
        return {"gas_profile": jit(lambda p, g: host.tanh_profile(p, vpp, g))(a["pressure"], a["gas_profile"])}
    if tag.startswith("cloud_profiles"):
        q = a["xq_trc"]
        return dict(zip(("xm_liq", "xm_ice"), jit(lambda qc, qi, m: host.cloud_profiles(
            cfg, qc, qi, m, int(dim["jks_cloudy"]) - 1))(q[..., 1], q[..., 2], a["xm_air"])))
    if tag == "set_fractions":
        return dict(zip(("frc_par", "frc_vis", "frc_nir"), host.set_fractions(i["band_lims_wvn"])))
    if tag.startswith("reduce_"):
        is_sw, is_allsky, top = (bool(x) for x in dim["flags"])
        out = {f"flux_{k}": v for k, v in jit(lambda u, d: host.reduce_icon(u, d, top_at_1=top))(
            a["flux_up"], a["flux_dn"]).items()}
        if is_sw and is_allsky:
            out |= jit(lambda u, d, s: host.surface_flux_partition(i["band_lims_wvn"], i["band2gpt"], u, d, s))(
                a["gpt_flux_up_sfc"], a["gpt_flux_dn_sfc"], a["gpt_flux_dn_dir_sfc"])
        return out
    if tag.startswith("reorient"):
        return {"field": host.reorient_3d_wrt2(a["field"])}
    if tag.startswith("rearrange"):
        return {"field": host.rearrange_bands2rrtmgp(a["field"])}
    raise SystemExit(f"leaf fixture {tag} has no comparison")


def leaf_fixtures(z):
    """``{tag: (inputs, dimensions, oracle outputs)}`` of a leaf file."""
    out = {}
    for k, v in z.items():
        tag, rest = k.split("__")
        kind, name = rest.split("_", 1)
        out.setdefault(tag, {"in": {}, "dim": {}, "out": {}})[kind][name] = v
    return {t: (d["in"], d["dim"], d["out"]) for t, d in out.items()}


def table_constants():
    """The compiled constants (tables.npz) the port uses, from the port."""
    amount = {"amco2": "co2", "amch4": "ch4", "amn2o": "n2o", "amo2": "o2", "amo3": "o3", "amc11": "cfc11",
              "amc12": "cfc12", "amw": "h2o"}
    return {k: host._MOLAR_MASS[g] for k, g in amount.items()} | {
        "amd": constants.M_air_ecrad, "pi": np.pi, "rhoh2o": constants.rho_water, "rd_o_cpd": host._RD_O_CPD,
        "nir_vis_boundary": host._NIR_VIS_BOUNDARY, "droplet_scale": 1.0e2, "top_at_1": 1.0}


# ---------------------------------------------------------------- comparison
class Tally:
    def __init__(self, verbose=True):
        self.same = self.unwritten = self.skipped = 0
        self.subnormal = []
        self.bad, self.verbose = [], verbose

    def check(self, where, port, ref):
        """Every array of ``ref`` accounted for; every array of ``port`` that ICON wrote compared bitwise."""
        for k in port:
            if k.startswith(("out_", "cap_vmr_")) and k not in ref:
                self.fail(f"{where}/{k}", "an output or a gas of the port without reference")
        for k, r in ref.items():
            name = f"{where}/{k}"
            if k in SKIP or k.split("_out_")[-1] in SKIP or k.removeprefix("out_") in SKIP:
                self.skipped += 1
                continue
            p = port.get(k)
            if np.all(r == SENTINEL):
                self.unwritten += 1
                if p is not None:
                    self.fail(name, "the port gives a value ICON leaves unwritten")
                continue
            if p is None:
                self.fail(name, "missing in the port")
                continue
            p = np.asarray(p)
            if p.shape != r.shape or p.dtype != r.dtype:
                self.fail(name, f"shape/dtype {p.shape} {p.dtype}, oracle {r.shape} {r.dtype}")
            elif not np.isfinite(r).all():
                self.fail(name, "non-finite oracle value")
            elif np.ascontiguousarray(p).tobytes() == np.ascontiguousarray(r).tobytes():
                self.same += 1
            elif self.only_subnormal(p, r):
                self.subnormal.append(name)
                if self.verbose:
                    print(f"SUBNORMAL {name}: {int(np.sum(p != r))} cell(s), oracle {r[p != r]}, port {p[p != r]}")
            else:
                d = np.abs(p - r)
                self.fail(name, f"max abs {np.nanmax(d):.3e} rel {np.nanmax(d / np.maximum(np.abs(r), 1e-300)):.3e} "
                                f"cells {int(np.sum(p != r))}/{r.size} zero signs {int(np.sum((p == r) & (np.signbit(p) != np.signbit(r))))}")

    @staticmethod
    def only_subnormal(p, r):
        differ = (p != r) | (np.signbit(p) != np.signbit(r))
        tiny = np.finfo(np.float64).tiny
        return bool(np.all((np.abs(p) < tiny) & (np.abs(r) < tiny) & ((p != 0.0) | (r != 0.0)) | ~differ))

    def fail(self, name, why):
        self.bad.append(name)
        if self.verbose:
            print(f"DIFF {name}: {why}")


def compare(fixdir, jit=jax.jit, verbose=True, stop_at_first=False):
    t = Tally(verbose)
    fixdir = Path(fixdir)
    tables = {k[4:]: v for k, v in np.load(fixdir / "tables.npz").items()}
    t.check("tables", {k: np.array([v]) for k, v in table_constants().items()}
            | {"ssi_cmip6_picontrol": np.array(host.SSI_CMIP6_PICONTROL)}, tables)
    default = host.IconAesRadHostConfig(**HARD)
    for name in ("leaf_default", "leaf_edge"):
        z = dict(np.load(fixdir / f"{name}.npz"))
        for tag, (i, dim, ref) in leaf_fixtures(z).items():
            if tag.startswith("gas_table"):
                cfg = default._replace(**{k: int(v) for k, v in i.items() if k in default._fields})
                port, ref = gas_table({f"x_out_{k}": v for k, v in ref.items()}, cfg, "x_out_")
            else:
                port = run_leaf(tag, i, dim, default, jit)
            t.check(f"{name}/{tag}", port, ref)
            if stop_at_first and t.bad:
                return t
    for case in chain_names(fixdir):
        z = load_case(fixdir, case)
        t.check(case, run_chain(z, config(z), jit), chain_reference(z))
        t.check(case, *gas_table(z, config(z), "leaf_gas_table_out_"))
        if stop_at_first and t.bad:
            return t
    return t


# ---------------------------------------------------------------- controls
# name -> (function, text, replacement): one operation or one operand order changed.  Three re-orderings were tried
# and cannot be told from ICON on these fixtures (job 11932178): the top half-level product (absorbed in the last
# bit of T), q*(m*frad) (frad_h2o is 0, 0.5 or 1) and (p_sfc/1e5)**(-kappa); there the order rests on the source.
MUTANTS = {
    "half_level_reciprocal": ("calculate_temperature_pressure", " / (ph * (p1 - p0))", " * (1.0 / (ph * (p1 - p0)))"),
    "half_level_top_index": ("calculate_temperature_pressure", "(p_full[:, 0] - p_half[:, 1])",
                             "(p_full[:, 0] - p_half[:, 0])"),
    "tanh_order": ("tanh_profile", "* gas_profile * zx_p * 0.5", "* (gas_profile * zx_p * 0.5)"),
    "gas_floor_operands": ("gas_profiles", "fmax_gf10(0.0, vmr)", "fmax_gf10(vmr, 0.0)"),
    "cloud_mask_strict": ("cloud_profiles", "q_cloud >= cfg.cqx", "q_cloud > cfg.cqx"),
    "cloud_mass_unscaled": ("cloud_profiles", "x = q * m_air * frad", "x = q * m_air"),
    "cloud_floor_operands": ("cloud_profiles", "fmax_gf10(0.0, x)", "fmax_gf10(x, 0.0)"),
    "clamp_no_offsets": ("clamp_pressure", "low + j * eps", "low + 0 * j * eps"),
    "clamp_p_operands": ("clamp_pressure", "fmax_gf10(src, tgt_min)", "fmax_gf10(tgt_min, src)"),
    "clamp_t_operands": ("clamp_temperature", "fmax_gf10(src, low)", "fmax_gf10(low, src)"),
    "mu0_uncapped": ("limit_cos_zenith", "fmin_gf10(cos_zenith, _MU0_MAX)", "cos_zenith"),
    "night_not_strict": ("solar_source", "cos_zenith > 0.0", "cos_zenith >= 0.0"),
    "solar_scale_order": ("solar_source", "toa * scale_gpt", "(toa / jnp.asarray(ssrc_bnd)[band]) * jnp.asarray(ssi_radt)[band]"),
    "albedo_exchanged": ("band_albedo", "alb_vis * frc + alb_nir * (1.0 - frc)", "alb_nir * frc + alb_vis * (1.0 - frc)"),
    "threshold_not_strict": ("prepare_cloud_mass_for_optics", "xm > _CCWMIN", "xm >= _CCWMIN"),
    "droplet_order": ("prepare_cloud_particle_size_for_optics", "dz / jnp.where(liquid & ~infinite, cdnc, 1.0)",
                      "(dz * jnp.where(liquid & ~infinite, cdnc, 1.0))"),
    "glacier_ignored": ("prepare_cloud_particle_size_for_optics", "land & ~glacier", "land"),
    "lts_surface_pressure": ("modify_hydrometeor_conc_by_inhomogeneity", "_P0REF / p_sfc", "_P0REF / p_full[:, -1]"),
    "blend_order": ("modify_hydrometeor_conc_by_inhomogeneity", "lts - cfg.cinhoml_del2) / math.pi",
                    "lts - cfg.cinhoml_del2) * (1.0 / math.pi)"),
    "heating_order": ("radiative_heating", "(flux_dn[:, :-1] - flux_up[:, :-1]) - (flux_dn[:, 1:] - flux_up[:, 1:])",
                      "(flux_dn[:, :-1] - flux_dn[:, 1:]) - (flux_up[:, :-1] - flux_up[:, 1:])"),
    "surface_at_top": ("reduce_icon", "(0, -1) if top_at_1", "(-1, 0) if top_at_1"),
    "diffuse_is_total": ("surface_flux_partition", "gpt_dn - gpt_dn_dir", "gpt_dn"),
    "radii_from_scaled_path": ("icon_aes_radiation_inputs", "sw_radii = radii(spectral.sw_radius_limits)",
                               "sw_radii = prepare_cloud_particle_size_for_optics(cfg, spectral.sw_radius_limits, "
                               "zlwp * cfg.cinhoml_cfo, ziwp * cfg.cinhomi, cdnc, reff_ice, dz, land, glacier)"),
    "gas_icon_does_not_have": ("icon_aes_radiation_inputs", "vmr=vmr, play=", "vmr=vmr | {'co': vmr['o2']}, play="),
    "surface_temperature_clamped": ("icon_aes_radiation_inputs", "tsfc=T_sfc",
                                    "tsfc=clamp_temperature(cfg, T_sfc, spectral.temp_min, spectral.temp_max)"),
}


def mutate(name):
    """Install one mutant; returns the function that restores the port."""
    fn, old, new = MUTANTS[name]
    original = getattr(host, fn)
    src = textwrap.dedent(inspect.getsource(original))
    if src.count(old) != 1:
        raise SystemExit(f"mutant {name}: {old!r} occurs {src.count(old)} times in {fn}")
    exec(compile("from __future__ import annotations\n" + src.replace(old, new), f"<mutant {name}>", "exec"), vars(host))
    return lambda: setattr(host, fn, original)


def run_mutants(fixdir):
    """Without jit, each mutant up to the first fixture that catches it."""
    missed = []
    for name in MUTANTS:
        restore = mutate(name)
        t = compare(fixdir, lambda f: f, verbose=False, stop_at_first=True)
        restore()
        print(f"MUTANT {name}: caught by {', '.join(t.bad[:3]) or 'NOTHING'}", flush=True)
        if not t.bad:
            missed.append(name)
    print(f"RESULT mutants: {len(MUTANTS) - len(missed)}/{len(MUTANTS)} caught; missed: {missed or 'none'}")
    return missed


def helpers(fixdir):
    """Existing repo code of the same process on the banked inputs (vote V11: measured, left unchanged)."""
    from legoesm.atmosphere.physics.radiation.ecrad_ifs.lane import half_level_temperature

    z = dict(np.load(Path(fixdir) / "leaf_default.npz"))
    i = {k[len("temperature_pressure__in_"):]: jnp.asarray(v) for k, v in z.items() if k.startswith("temperature_pressure__in_")}
    got = np.asarray(half_level_temperature(i["tk_fl"], i["pp_fl"], i["pp_hl"], i["tk_sfc"]))
    ref = z["temperature_pressure__out_tk_hl"]
    print(f"RESULT helper half_level_temperature (ecrad_ifs/lane.py): max abs {np.abs(got - ref).max():.3e} K, "
          f"{int((got != ref).sum())}/{ref.size} cells differ in the last bits")

    z = load_case(fixdir, "chain_default")
    first, last = z["spec_sw_band2gpt"].astype(int)
    src, day = z["spec_sw_solar_source"], int(np.argmax(z["in_pcos_mu0"] > 0.0))
    got = np.concatenate([z["in_ssi_radt"][b] * (src[a - 1:e] / src[a - 1:e].sum()) for b, (a, e) in enumerate(zip(first, last))])
    ref = z["cap_sw_all_inc_flux"][day]
    print("RESULT helper _expand_bands_to_gpoints (tools/forcing/external.py:2712, its formula f_b * (s_g / sum s), "
          f"re-evaluated because it reads its table from a file): max relative {np.abs(got / ref - 1.0).max():.3e}, "
          f"{int((got != ref).sum())}/{ref.size} g-points differ in the last bits")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fixdir")
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--no-libm", action="store_true")
    ap.add_argument("--mutants", action="store_true")
    ap.add_argument("--helpers", action="store_true")
    a = ap.parse_args()
    assert jax.config.jax_enable_x64, "run with JAX_ENABLE_X64=1"
    print(f"provenance: jax {jax.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} node {platform.node()} "
          f"eager={a.eager} libm={not a.no_libm}")
    if not a.no_libm:
        for hook, (name, nargs) in HOOKS.items():
            setattr(host, hook, glibc_hook(name, nargs))
    jit = (lambda f: f) if a.eager else jax.jit
    if a.helpers:
        return helpers(a.fixdir)
    if a.mutants:
        return MISMATCH_EXIT if run_mutants(a.fixdir) else 0
    t = compare(a.fixdir, jit)
    total = t.same + len(t.subnormal) + len(t.bad)
    print(f"RESULT hard port vs oracle: {t.same}/{total} arrays BITWISE, {len(t.subnormal)} bitwise except subnormal cells, "
          f"{len(t.bad)} DIFFER; {t.unwritten} arrays ICON leaves unwritten; {t.skipped} not output of a ported routine")
    return 0 if a.no_libm or (t.same and not t.bad) else MISMATCH_EXIT


if __name__ == "__main__":
    raise SystemExit(main())
