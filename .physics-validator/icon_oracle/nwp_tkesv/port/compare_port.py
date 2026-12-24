"""JAX port (turbulence/icon_tkesv.py) vs the banked compiled-oracle outputs, hard form.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python compare_port.py BANK [--no-libm] [--mutant NAME] [--only GROUP]

Compares every compile-time constant (consts.json), the direct calls of the small routines
(kernels.npz) and every call of init_turb_tkesv / turb_tkesv (meta.json), the port jitted.
BITWISE = same shape, dtype and bytes on every element ICON writes; no tolerance, no exemption.
--no-libm  XLA's own exp / log / pow instead of glibc's (sizes the difference, no bitwise claim)
--mutant   control: change ONE site of the port (MUTANTS), or put a repo helper of the same process in
           its place (REUSE); the comparison must then fail, or show that the helper is bitwise.
--only     consts, kernel or one call of meta.json (the short form for the mutant tests; the verdict says SUBSET)
--sweep    K/N: how much of the arithmetic the bank can see.  Every + and - of the port in turn becomes the other one,
           every product a*b*c becomes a*(b*c) and every a*b/c becomes a*(b/c) (part K of N of these sites); lists
           the changes no banked array shows.  Always exit status 0.
Lines starting with RESULT carry the verdict.  Exit status 0 = bitwise, 4 = a completed comparison that
is not, 1 = a crash or a bank that does not have the expected content.
"""
import argparse
import ast
import copy
import functools
import importlib.util
import inspect
import json
import os
import platform
import subprocess
import sys
import textwrap
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from legoesm.atmosphere.physics.microphysics import icon_aes_graupel as ag  # noqa: E402
from legoesm.atmosphere.physics.turbulence import icon_tkesv as tk  # noqa: E402
from legoesm.atmosphere.physics.turbulence import icon_turb_diffusion as itd  # noqa: E402
from legoesm.atmosphere.physics.turbulence import icon_turb_utilities as itu  # noqa: E402

HERE = Path(__file__).resolve().parent


def load(name, path):
    """The file ``path`` as module ``name``, which goes into neither sys.modules nor sys.path: the harnesses of other schemes
    have files of the same names, and one test session imports several."""
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


fx = load("tkesv_fixtures", HERE.parent / "fixtures.py")
ro = load("tkesv_run_oracle", HERE.parent / "run_oracle.py")
aes = load("aes_compare_port", HERE.parents[1] / "aes_muphys" / "port" / "compare_port.py")
SENTINEL_BITS = ro.SENTINEL_BITS
MISMATCH_EXIT = 4

# ICON name -> value of the port; the switches are the ported path (module docstring)
CONST_SWITCHES = dict(impl_tke=1.0, impl_sv=1.0, impl_meansclr=1.0, impl_meanwind=1.0, lz0flag=1.0, i_sgscld=3.0,
                      i_lengthtype=2.0, l_tkesv=1.0, l_timesmth_var=1.0, l_sflight=1.0, l_inilight=0.0, l_qtprog=0.0,
                      l_tclsflx=0.0, l_tkmintro=1.0, l_tkminstr=1.0, l_tkeshshr=1.0, l_tkessso=1.0, l_tvm_sfcflx=0.0)


def port_constants():
    cfg = tk.IconTkesvConfig()
    cl = tk.closure(cfg)
    return dict(
        CONST_SWITCHES, grav=tk._GRAV, cpd=tk._CPD, rd=tk._RD, vtmpc1=tk._VTMPC1, rd_o_cpd=tk._RD_O_CPD,
        alvdcp=tk._ALVDCP, p0ref=tk._P0REF, Rvd=tk._RVD, cpd_o_rd=tk._CPD_O_RD, rdv=ag._ICON_RDV,
        o_m_rdv=ag._ICON_O_M_RDV, tmelt=tk._TMELT, c1es=cl.c1es, c3les=cl.c3les, c4les=cl.c4les, c5les=cl.c5les,
        ftimesmth_var=cfg.ftimesmth_var, ckappa_ts=cfg.ckappa, ctkedif_ts=cfg.ctkedif, ctkediss_ts=cl.c_eps,
        ctkedissssl_ts=cl.c_eps_ssl, cttdif_ts=cfg.cttdif, crtau_ts=cfg.crtau, cptrio_ts=cl.ctt, cptbu_ts=cfg.cptbu,
        clbuo_ts=cfg.clbuo, linfty_ts=cfg.linfty, clc_diag_ts=cfg.clc_diag, q_crit_ts=cfg.q_crit, q_max_ts=cl.q_max,
        q_crit_exp_ts=cfg.q_crit_exp, csmall_ts=tk._SMALL, tkemin_ts=tk._TKEMIN, tkemax_ts=tk._TKEMAX,
        ttvarmax_ts=tk._TTVARMAX, tau_ri_ref=tk._TAU_RI_REF, cn2o3=tk._TWO_THIRDS, cmsfs1_ts=cl.c_u,
        cssfngbu_ts=cl.cb_lt, Ct1_ts=cl.ct1, Ct2_ts=cl.ct2, Ft_ts=cl.ft, Fu_ts=cl.fu, C1_ts=cl.c1, C2_ts=cl.c2,
        D_ts=cl.d, H1_ts=cl.h1,
        c1_lt=cl.c1_lt, c2_lt=cl.c2_lt, cu_lt=cl.cu_lt, cb_lt=cl.cb_lt, cs1_lt=cl.cs1_lt, cs2_lt=cl.cs2_lt,
        cl4S2N2_lt=cl.cl4s2n2_lt, a_m=cfg.a_mom, d_h=cfg.d_heat, d_m=cfg.d_mom, c_tke=cl.c_tke, c_m=cl.c_m, b_m=cl.b_m,
        d_2=cl.d_2, d_4=cl.d_4, d_5=cl.d_5, i_k_st=float(tk._K_ST), i_niter_tke2=float(tk._NITER_TKE2))


# one site each: (function, text, replacement)
MUTANTS = {
    "t1_exponent": ("closure", "cfg.d_mom ** _THIRD_SP", "cfg.d_mom ** _ONE_THIRD"),
    "t2_exner_exponent": ("_pressure", "_CPD_O_RD", "3.5"),
    "dqsat_two_divisions": ("saturation", "q_s / (d * d)", "q_s / d / d"),
    "half_level_weight": ("_half", "(x[:, :-1] - x[:, 1:]) * w", "w * x[:, :-1] - w * x[:, 1:]"),
    "column_gradient_sign": ("_column", "(x[:, :-1] - x[:, 1:]) * rdz", "(x[:, 1:] - x[:, :-1]) * rdz"),
    "deficit_covariance_sign": ("_deficit_variance", "- 2.0 * p_th", "+ 2.0 * p_th"),
    "buoyancy_order": ("_buoyancy_weights", "cover * a_th * col.p_th / col.q_th",
                       "cover * (a_th * col.p_th) / col.q_th"),
    "cloud_tail": ("sgscld_b95", "q1, 0.0) - 1.0)", "q1, 0.0))"),
    "cloud_tie": ("sgscld_b95", "q1 >= q_max", "q1 > q_max"),
    "stabfun_order": ("stabfun_tkesv_light", "cl.cl4s2n2_lt * l2s2 * l2n2", "cl.cl4s2n2_lt * (l2s2 * l2n2)"),
    "stabfun_iterations": ("stabfun_tkesv_light", "range(_NITER_TKE2)", "range(_NITER_TKE2 - 1)"),
    "matrix_order": ("coef_tridiag", "dr_pp * (dt / (dz_back * dz_2)) * k_up",
                     "dr_pp * (dt / (dz_back * dz_2) * k_up)"),
    "neumann_order": ("coef_tridiag", "dr_qq[:, -1] * low_bc * dt / dz_2[:, -1]",
                      "dr_qq[:, -1] * dt * low_bc / dz_2[:, -1]"),
    "t8_last_row": ("tridiag", "icon_tkesv", "icon_tdma"),
    "pstab_term": ("pstab2_5", "cl.ctt * cl.c2 * cl.d * y", "cl.ctt * cl.c1 * cl.d * y"),
    "qstab_term": ("qstab2_5", "+ 4.0 * fu * fu * x * x", "+ 4.0 * fu * (fu * x * x)"),
    "minimum_order": ("minimum_diffusivities", "red_m * _KMIN_SMOOTH_FAC * dz", "red_m * (_KMIN_SMOOTH_FAC * dz)"),
    "minimum_order_ramp": ("minimum_diffusivities", "_min(sw, 1.0, red_h * ramp)",
                           "_min(sw, 1.0, tkred_sfc_h[:, None] * (red_m * ramp))"),
    "step_flux_sign": ("turb_tkesv", "buo_factor * th_l_th_v\n    w_q_t", "-buo_factor * th_l_th_v\n    w_q_t"),
    "step_filter": ("turb_tkesv", "(1.0 - cfg.ftimesmth_var) * old", "old - cfg.ftimesmth_var * old"),
    "step_old_tau_e": ("turb_tkesv", "tau_e_new = length * jnp.sqrt(tke_new) / c_eps_var", "tau_e_new = tau_e"),
    "step_t3_cube": ("turb_tkesv", "shv * shv * shv / hor_scale", "_pow(shv, 3.0) / hor_scale"),
    "step_qv_limit": ("turb_tkesv", "fmax(0.0, qv_new)", "qv_new"),
    "init_filter": ("init_turb_tkesv", "0.25 * x[:, :-2] + 0.5 * x[:, 1:-1] + 0.25 * x[:, 2:]",
                    "0.25 * (x[:, :-2] + x[:, 2:]) + 0.5 * x[:, 1:-1]"),
    "init_discriminant": ("init_turb_tkesv", "(l2 + k1 * ri - a1) * (l2 + k1 * ri - a1)",
                          "(l2 - a1 + k1 * ri) * (l2 - a1 + k1 * ri)"),
}


def _repo_tkv_minimum(cfg, hhl, gz0, l_pat, tkred_sfc, tkred_sfc_h, trop_mask, innertrop_mask, xri):
    c = itu.IconTurbConfig(tkhmin=cfg.tkhmin, tkmmin=cfg.tkmmin, tkhmin_strat=cfg.tkhmin_strat,
                           tkmmin_strat=cfg.tkmmin_strat, **itu.ICON_TURB_HARD_LIMIT)
    zero = jnp.zeros_like(xri)
    return itd.tkv_minimum(c, lini=False, hhl=hhl, gz0=gz0, l_pat=l_pat, tkred_sfc=tkred_sfc, tkred_sfc_h=tkred_sfc_h,
                           xri=xri, trop_mask=trop_mask, innertrop_mask=innertrop_mask, tkvm=zero, tkvh=zero)


def _repo_dqsatdt(cl, temp, pres):
    es = tk.tetens_vapor_pressure(tk._exp, cl.c1es, cl.c3les, cl.c4les, tk._TMELT, temp)
    q_s = tk.icon_aes_specific_humidity(es, pres)
    return q_s, ag.icon_aes_dqsatdT(q_s, temp)


REUSE = {"repo_tkv_minimum": ("minimum_diffusivities", _repo_tkv_minimum),
         "repo_dqsatdT": ("saturation", _repo_dqsatdt)}


def plant(name):
    if name in REUSE:
        fn, new = REUSE[name]
        setattr(tk, fn, new)
        return
    fn, old, new = MUTANTS[name]
    src = textwrap.dedent(inspect.getsource(getattr(tk, fn)))
    assert src.count(old) == 1, (fn, old, src.count(old))
    exec(compile(src.replace(old, new), f"<mutant {name}>", "exec"), vars(tk))


# function -> groups of the bank that see it, tried in this order
SWEEP = {
    "closure": ["consts"], "_pressure": ["init"], "saturation": ["kernel"], "_half": ["init"],
    "_column": ["init", "init_aligned"], "_deficit_variance": ["init"], "_buoyancy_weights": ["init", "sweep_kstart1"],
    "_stratification": ["init", "sweep"], "_theta_v_variance": ["sweep", "edge"],
    "sgscld_b95": ["kernel"], "stabfun_tkesv_light": ["kernel"], "coef_tridiag": ["kernel"], "pstab2_5": ["kernel"],
    "qstab2_5": ["kernel"], "minimum_diffusivities": ["sweep_tkred", "sweep_smooth", "sweep"],
    "turb_tkesv": ["sweep", "step_30", "edge", "sweep_kstart1"],
    "init_turb_tkesv": ["init", "init_ri", "init_aligned"]}


def sweep_changes():
    """(function, description, changed syntax tree) of every site of --sweep"""
    flip = {ast.Add: ast.Sub, ast.Sub: ast.Add}
    for fn in SWEEP:
        tree = ast.parse(textwrap.dedent(inspect.getsource(getattr(tk, fn))))
        index = {id(x) for n in ast.walk(tree) if isinstance(n, ast.Subscript) for x in ast.walk(n.slice)}
        for i, n in enumerate(ast.walk(tree)):
            if not isinstance(n, ast.BinOp) or id(n) in index:
                continue
            new = copy.deepcopy(tree)
            m = next(x for j, x in enumerate(ast.walk(new)) if j == i)
            if type(n.op) in flip:
                m.op = flip[type(n.op)]()
            elif isinstance(n.op, (ast.Mult, ast.Div)) and isinstance(getattr(n.left, "op", None), ast.Mult):
                m.left, m.right, m.op = m.left.left, ast.BinOp(m.left.right, m.op, m.right), ast.Mult()
            else:
                continue
            yield fn, f"{ast.unparse(n)}  ->  {ast.unparse(m)}", ast.fix_missing_locations(new)


def sweep(bank, meta, const, part):
    k, n = map(int, part.split("/"))
    total, stopped, blind = 0, 0, []
    for i, (fn, text, tree) in enumerate(sweep_changes()):
        if i % n != k % n:
            continue
        total, old = total + 1, getattr(tk, fn)
        exec(compile(tree, f"<sweep {fn}>", "exec"), vars(tk))
        try:
            if not any(changed(bank, meta, const, group) for group in SWEEP[fn]):
                blind.append((fn, text))
        except (ValueError, TypeError) as e:                     # a changed array size
            stopped += 1
            print(f"  STOPS {fn}: {text}: {type(e).__name__}")
        setattr(tk, fn, old)
    for fn, text in blind:
        print(f"  NOT SEEN {fn}: {text}")
    print(f"RESULT sweep {part}: {total} changes, {total - stopped - len(blind)} seen by the bank, {stopped} stop with "
          f"an error, {len(blind)} not seen")


def changed(bank, meta, const, group):
    """does the port, called eagerly, differ from the bank on this group?"""
    if group == "consts":
        port = port_constants()
        return any(float.fromhex(v) != port[k] for k, v in const.items())
    pairs = run_kernels(bank) if group == "kernel" else run_case(bank, meta, group)
    return any(np.ascontiguousarray(o).tobytes() != np.ascontiguousarray(p).tobytes() for o, p in pairs.values())


class Tally:
    """Byte comparison of named arrays."""

    def __init__(self):
        self.n, self.bad, self.files = 0, {}, {}

    def check(self, case, name, oracle, port):
        oracle, port = np.ascontiguousarray(oracle), np.ascontiguousarray(port)
        self.n += 1
        self.files.setdefault(case, 0)
        if oracle.shape != port.shape or oracle.dtype != port.dtype:
            raise SystemExit(f"{case}/{name}: oracle {oracle.shape} {oracle.dtype}, port {port.shape} {port.dtype}")
        if (oracle.view(np.uint64) == SENTINEL_BITS).any():
            raise SystemExit(f"{case}/{name}: element ICON did not write among the compared ones")
        if oracle.tobytes() != port.tobytes():
            s = aes.stats(port, oracle)
            self.files[case] += 1
            self.bad[f"{case}/{name}"] = s
            print(f"  {case}/{name}: {s['n_not_bitwise']} of {s['n']} differ, max_abs {s['max_abs']:.3e} max_rel "
                  f"{s['max_rel']:.3e} max_ulp {s['max_ulp']} subnormal_only {s['n_subnormal_only']}")

    def verdict(self, group):
        """one line per constant table, kernel set or call (exact group name, or "kernel" for all of them)"""
        mine = lambda case: case == group or (group == "kernel" and case.startswith("kernel "))  # noqa: E731
        n = sum(v for k, v in self.files.items() if mine(k))
        print(f"RESULT {group}: " + ("BITWISE" if not n else f"{n} arrays differ"))


def config(o, widths=tk.ICON_TKESV_HARD_LIMIT):
    """the configuration of a banked call; ``widths`` = the hard limit unless smooth_gaps.py asks for another one"""
    tk_ = dict(zip(("tkhmin", "tkmmin", "tkhmin_strat", "tkmmin_strat"), o["tk"], strict=True))
    return tk.IconTkesvConfig(itype_satpres=o["satpres"], **tk_, **widths)


@functools.lru_cache(maxsize=None)
def step_fn(cfg, kstart_moist, ltmpcor):
    return jax.jit(lambda a, dt: tk.turb_tkesv(cfg, kstart_moist=kstart_moist, ltmpcor=ltmpcor, dt=dt, **a))


@functools.lru_cache(maxsize=None)
def init_fn(cfg):
    return jax.jit(lambda a: tk.init_turb_tkesv(cfg, **a))


def inputs(bank, meta, name):
    """the in_* arrays of a call; variants store only what they change"""
    a = inputs(bank, meta, meta[name]["inputs"]) if "inputs" in meta[name] else {}
    z = np.load(bank / f"{name}.npz")
    return {**a, **{k[3:]: z[k] for k in z.files if k.startswith("in_")}}


def call(meta, name, a, widths=tk.ICON_TKESV_HARD_LIMIT):
    """the port's result for the inputs ``a`` of a banked call"""
    o, a = meta[name]["opts"], {k: jnp.asarray(v) for k, v in a.items()}
    if meta[name]["kind"] == "step":
        return step_fn(config(o, widths), o["kstart_moist"], bool(o["ltmpcor"]))(a, o["dt"])
    a["tke_sfc"] = a.pop("tke")[:, -1]
    return init_fn(config(o, widths))(a)


def run_case(bank, meta, name):
    """{output: (oracle, port)} on the levels ICON writes"""
    m, a = meta[name], inputs(bank, meta, name)
    o, step = m["opts"], m["kind"] == "step"
    want = ro.STEP_IN if step else [*ro.INIT_IN, "tke"]
    if sorted(a) != sorted(want):
        raise SystemExit(f"{name}: inputs {sorted(set(a) ^ set(want))} missing or unexpected")
    out = call(meta, name, a)
    z = np.load(bank / f"{name}.npz")
    banked = {k[4:]: z[k] for k in z.files if k.startswith("out_")}
    if set(banked) != set(ro.STEP_OUT if step else ro.INIT_OUT) - ro.ABSENT.get((m["kind"], o["omit"]), set()):
        raise SystemExit(f"{name}: unexpected set of banked outputs {sorted(banked)}")
    res = {}
    for k, x in banked.items():
        p, first = np.asarray(getattr(out, k)), int((m["kind"], o["omit"], k) == ("init", 2, "tkvh"))
        skip = {lev % x.shape[1] for lev in ro.UNWRITTEN.get(k, ())}
        x = np.delete(x, sorted(skip), axis=1)
        res[k] = x[:, first:], p[:, first:]                      # :3262: level 1 only if both are present
    return res


def run_kernels(bank):
    """{(call, output): (oracle, port)} of the direct calls"""
    z = np.load(bank / "kernels.npz")
    get = lambda n: {k: jnp.asarray(z[f"in_{n}_{k}"]) for k in ro.KERNELS[n][0]}  # noqa: E731
    cfg, res = tk.IconTkesvConfig(**tk.ICON_TKESV_HARD_LIMIT), {}
    cl = tk.closure(cfg)

    def put(tag, names, values, lev=slice(None)):
        for k, v in zip(names, values, strict=True):
            res[tag, k] = z[f"out_{tag}_{k}"][..., lev], np.asarray(v)

    a = get("thermo")
    for i in (1, 2):
        c = tk.closure(tk.IconTkesvConfig(itype_satpres=i))
        put(f"thermo_sat{i}", ["es", "qs", "dqs"], jax.jit(lambda t, p, c=c: (
            tk.tetens_vapor_pressure(tk._exp, c.c1es, c.c3les, c.c4les, tk._TMELT, t), *tk.saturation(c, t, p)))(**{
                "t": a["temp"], "p": a["pres"]}))
    a, inner = get("stabfun"), slice(1, -1)
    put("stabfun", ro.KERNELS["stabfun"][1], jax.jit(functools.partial(tk.stabfun_tkesv_light, cfg, cl))(
        *(a[k][:, inner] for k in ("c_eps_v", "tke", "length", "s2", "bvf", "pt"))), inner)
    put("cloud", ro.KERNELS["cloud"][1], jax.jit(functools.partial(tk.sgscld_b95, cfg, cl))(**get("cloud")))
    a = get("solve")
    for name, grid, low, kst in fx.SOLVES:
        def solve(a, grid=grid, low=low, kst=kst):
            solved = (a[k][:, kst:] for k in ("field", "source", "lin_term"))
            coefs = tk.coef_tridiag(kst, fx.DT, a["hhl"], a["coef"], *solved, a["rho_fl"], a["rho_hl"], a["low_bc"],
                                    a["upp_bc"], grid=grid, tvm=a["tvm"], low_bc_type=("Dirichlet", "Neumann")[low - 1])
            return *coefs, tk.tridiag(*coefs)
        put(f"solve_{name}", ro.KERNELS["solve"][1], jax.jit(solve)(a), slice(kst, None))
    a = get("stab2_5")
    put("stab2_5", ro.KERNELS["stab2_5"][1], jax.jit(lambda x, y: (tk.pstab2_5(cl, x, y), tk.qstab2_5(cl, x, y)))(**a))
    if len(res) != sum(k.startswith("out_") for k in z.files):
        raise SystemExit(f"kernels.npz holds other outputs than the {len(res)} compared")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bank", type=Path)
    ap.add_argument("--no-libm", action="store_true")
    ap.add_argument("--mutant", choices=sorted([*MUTANTS, *REUSE]))
    ap.add_argument("--only")
    ap.add_argument("--sweep", metavar="K/N")
    a = ap.parse_args()
    if not a.no_libm:
        tk._exp, tk._log, tk._pow = (aes.glibc_hook(n, k) for n, k in (("exp", 1), ("log", 1), ("pow", 2)))
        ag._pow = tk._pow                                        # used by the REUSE measurement only
    if a.mutant:
        plant(a.mutant)
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} "
          f"libm={not a.no_libm} mutant={a.mutant} node {platform.node()}")
    meta = json.loads((a.bank / "meta.json").read_text())
    if not meta or sorted([*meta, "kernels"]) != sorted(
            f.stem for f in a.bank.glob("*.npz") if not f.name.startswith("trace_")):
        raise SystemExit("the .npz files do not match meta.json")
    const, port = json.loads((a.bank / "consts.json").read_text()), port_constants()
    if set(const) != set(port):
        raise SystemExit(f"consts.json: {sorted(set(const) ^ set(port))} missing or unexpected")
    if a.only not in (None, "consts", "kernel", *meta):
        raise SystemExit(f"--only {a.only}: no such group")
    if a.sweep:
        with jax.disable_jit():                                  # one program per operation, reused by all changes
            sweep(a.bank, meta, const, a.sweep)
        return 0
    t = Tally()
    if a.only in (None, "consts"):
        for k, v in const.items():
            t.check("consts", k, np.float64(float.fromhex(v))[None], np.float64(port[k])[None])
        t.verdict("consts")
    if a.only in (None, "kernel"):
        for (tag, k), (o, p) in run_kernels(a.bank).items():
            t.check(f"kernel {tag}", k, o, p)
        t.verdict("kernel")
    for name in meta if a.only is None else {a.only} & set(meta):
        for k, (o, p) in run_case(a.bank, meta, name).items():
            t.check(f"case {name}", k, o, p)
        t.verdict(f"case {name}")
    subset = f", SUBSET {a.only}" if a.only else ""
    verdict = f"NOT BITWISE, first {next(iter(t.bad))}" if t.bad else "ALL BITWISE"
    print(f"RESULT port-vs-oracle (hard, libm={not a.no_libm}, mutant={a.mutant}{subset}): "
          f"{t.n - len(t.bad)}/{t.n} arrays, {verdict}")
    return MISMATCH_EXIT if t.bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
