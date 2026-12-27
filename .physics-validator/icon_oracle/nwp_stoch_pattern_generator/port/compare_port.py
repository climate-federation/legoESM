"""JAX port (atmosphere/physics/icon_stoch_pattern.py) vs the banked compiled-ICON fixtures, hard form.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python compare_port.py FIXTURE_DIR [--mutant NAME] [--no-libm] [--no-ftz] [--case NAME ...]

Every call of a fixture is replayed under ``jax.jit`` with glibc's exp / log / sin / cos, single and double
(host callbacks; ICON at -O0 calls libm), the carry going from call to call.  Every value the port returns
is compared bit for bit, signs of zero included (NaN by position: one value, in kernel_box_muller), in the
port's own type and shape.  The port stores only the modes of the band, so ICON's arrays are read at those
modes, each mode by itself; that they are 0 elsewhere is checked here (``in_band``).
On calls that draw nothing the port gets NaN uniforms.  Cells outside ICON's istart..iend are set to 0 here
after each computed synthesis, as ICON does.

XLA's CPU backend flushes subnormal numbers to zero.  FIXTURE_DIR/ftz/<case>.npz holds the values that change
when the compiled ICON library itself runs in that processor mode (port/ftz_control.py); they are
put into the expected arrays.  --no-ftz compares with the plain bank instead.

--mutant NAME  control: one operation of the port changed (MUTANTS).
Exit 0 = everything bitwise, 4 = at least one DIFF, 1 = shape, type or non-finite error.
"""
import argparse
import ctypes
import inspect
import os
import pathlib
import platform
import subprocess
import textwrap

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics import icon_stoch_pattern as sp

from legoesm import constants

MISMATCH_EXIT = 4
# one-site mutants: (function, exact text, replacement)
MUTANTS = {
    "spectrum_order": ("_degree_spectrum", "* _exp(-(kappa * n * (n + 1))))", "* _exp(-(kappa * (n * (n + 1)))))"),
    "step_phi_single": ("icon_stoch_pattern_spectrum", "_sp(_exp(-(_wp(setup.dtime_s) / _wp(tau) * setup.nstep)))",
                        "_exp(-(_sp(setup.dtime_s) / tau * setup.nstep))"),
    "box_muller_pair": ("icon_box_muller", "_PI2 * second", "_PI2 * jnp.roll(second, 1, axis=-1)"),
    "packing_halves": ("_normals", "return jnp.concatenate(real, axis=1), jnp.concatenate(imag, axis=1)",
                       "return jnp.concatenate(imag, axis=1), jnp.concatenate(real, axis=1)"),
    "packing_length": ("_normals", "normals[:, start + nlen:start + nlen + used]", "normals[:, start + used:start + 2 * used]"),
    "skip_abs": ("icon_stoch_pattern_synthesis", "(real > _SKIP_THRESHOLD) | (imag > _SKIP_THRESHOLD)",
                 "(abs(real) > _SKIP_THRESHOLD) | (abs(imag) > _SKIP_THRESHOLD)"),
    "plm_index": ("icon_stoch_pattern_synthesis", "icon_plm_index(n, m)", "(icon_plm_index(n, m) + 1)"),
    "plmon_factor": ("icon_plmon", "/ sqr[n + m] / sqr[n - m]\n            f2", "/ (sqr[n + m] * sqr[n - m])\n            f2"),
}


def glibc_hook(name):
    """glibc's double and single function, chosen by the type of the argument as in ICON."""
    libm, host = ctypes.CDLL("libm.so.6"), {}
    for dtype, ctype, symbol in ((np.float64, ctypes.c_double, name), (np.float32, ctypes.c_float, name + "f")):
        fn = getattr(libm, symbol)
        fn.restype, fn.argtypes = ctype, [ctype]
        host[np.dtype(dtype)] = np.frompyfunc(fn, 1, 1)

    def hook(x):
        return jax.pure_callback(lambda v: np.asarray(host[v.dtype](v), dtype=v.dtype).reshape(v.shape),
                                 jax.ShapeDtypeStruct(x.shape, x.dtype), x, vmap_method="expand_dims")
    return lambda x: hook(jnp.asarray(x))


def install_glibc():
    sp._exp, sp._log, sp._sin, sp._cos = map(glibc_hook, ("exp", "log", "sin", "cos"))


def plant(name):
    """Redefine the one port function holding the mutant site with that operation changed."""
    fn, old, new = MUTANTS[name]
    src = textwrap.dedent(inspect.getsource(getattr(sp, fn)))
    assert src.count(old) == 1, (fn, old, src.count(old))
    exec(compile(src.replace(old, new), f"<mutant {name}>", "exec"), vars(sp))


def parts(a):
    """Complex arrays as pairs of reals."""
    return np.ascontiguousarray(a).view(a.real.dtype) if a.dtype.kind == "c" else a


class Report:
    def __init__(self):
        self.arrays = self.values = self.bad = self.schema = 0

    def array(self, tag, icon, port, finite=True):
        self.arrays += 1
        icon, port = np.asarray(icon), np.asarray(port)
        if icon.shape != port.shape or icon.dtype != port.dtype or icon.size == 0:
            self.schema += 1
            print(f"{tag}: SHAPE/DTYPE {icon.shape} {icon.dtype} vs {port.shape} {port.dtype}")
            return
        self.values += icon.size
        if finite and not (np.isfinite(icon).all() and np.isfinite(port).all()):
            self.schema += 1
            print(f"{tag}: NON-FINITE (icon {int((~np.isfinite(icon)).sum())}, port {int((~np.isfinite(port)).sum())})")
            return
        raw = np.dtype(f"u{icon.dtype.itemsize}")
        same = icon.view(raw) == port.view(raw)
        if icon.dtype.kind == "f":
            same = np.where(np.isnan(icon), np.isnan(port), same)
        if same.all():
            print(f"{tag}: BITWISE {icon.size}")
        else:
            self.bad += 1
            with np.errstate(invalid="ignore"):
                d = np.abs(icon.astype(np.float64) - port.astype(np.float64))
            print(f"{tag}: DIFF {int((~same).sum())}/{icon.size} max_abs {np.nanmax(d):.3e} max|icon| {np.nanmax(np.abs(icon)):.3e}")


def flushed(directory, case, key, value):
    """The banked array with the values ICON gives in flush-to-zero mode (none banked = none changes)."""
    path = directory / "ftz" / f"{case}.npz"
    if not path.exists():
        return value, 0
    with np.load(path) as z:
        if f"{key}_index" not in z.files:
            return value, 0
        out = parts(value).copy()
        bits = out.view(np.uint32 if out.dtype == np.float32 else np.uint64).reshape(-1)
        bits[z[f"{key}_index"]] = z[f"{key}_bits"]
        return out.view(value.dtype).reshape(value.shape), z[f"{key}_index"].size


def in_band(icon, index):
    """ICON's values at the modes the port stores; ICON holds 0 everywhere else."""
    rest = np.array(icon)
    rest[index] = 0
    if rest.any():
        raise ValueError("ICON holds a value outside the band")
    return icon[index]


def config_of(z, **widths):
    """The namelist of a fixture, at ICON's hard limit unless ``widths`` says otherwise."""
    return sp.IconStochPatternConfig(
        n_patterns=int(z["set_npat"]), length_scale_m=tuple(z["in_plength"].tolist()),
        time_scale_s=tuple(z["in_ptime"].tolist()), variance=tuple(z["in_pvar"].tolist()),
        n_modes=tuple(z["in_pmodes"].tolist()), fourier=bool(z["set_plam"]),
        **{**sp.ICON_STOCH_PATTERN_HARD_LIMIT, **widths})


def run_sequence(name, z, bank, rep, **widths):
    """``bank(key)``: the banked array in the processor mode of the comparison."""
    dtime, config = float(z["in_dtime"]), config_of(z, **widths)
    box = tuple(z["in_box"].tolist()) if "in_box" in z.files else None
    setup = sp.icon_stoch_pattern_setup(config, dtime, limited_area=bool(z["set_limited_area"]), box=box)
    n_scales = len(setup.nstart)
    for key, value in dict(nstart=setup.nstart, nend=setup.nend, nlen=setup.nlen, nstep=setup.nstep, nscales=n_scales,
                           lfourier=setup.fourier).items():
        rep.array(f"{name}/{key}", z[f"out_{key}"].astype(np.int64), np.asarray(value, dtype=np.int64))     # Python integers
    if setup.fourier:
        rep.array(f"{name}/box", z["out_box_centre_length"], np.array(setup.box))
    rep.array(f"{name}/tau_spg", z["out_tau_spg"], np.array(
        [sp._scale_parameters(config, j, dtime, setup.nstep, setup.reference_length_m)[1] for j in range(n_scales)]))
    modes, n0 = sp._modes(setup), int(z["set_n0"])
    scale = np.arange(config.n_patterns)[:, None] * n_scales + modes.scale        # [pattern, mode]
    spectrum = jax.jit(lambda: sp.icon_stoch_pattern_spectrum(setup, config))()
    if setup.fourier:                                     # ICON repeats the scales for every pattern
        for i, icon in enumerate(in_band(bank("out_gcoeff"), (scale, modes.n - n0, modes.m - n0))):
            rep.array(f"{name}/gcoeff[{i}]", icon, spectrum.amplitude)
    else:
        rep.array(f"{name}/sigma", in_band(bank("out_sigma"), (modes.scale, modes.n - n0)), spectrum.amplitude)

    init = jax.jit(sp.icon_stoch_pattern_init, static_argnums=0)
    step = jax.jit(sp.icon_stoch_pattern_step, static_argnums=0)
    synthesis = jax.jit(sp.icon_stoch_pattern_synthesis, static_argnums=0)
    basis = sp.icon_stoch_pattern_basis(setup, z["in_clat"], z["in_clon"])
    outside = np.r_[0:int(z["set_istart"]) - 1, int(z["set_iend"]):z["in_clat"].size]
    carry, pattern, ntime = None, z["in_spg0"], 0
    state = draw = syn = 0
    rcoeff, spg = bank("out_rcoeff"), bank("out_spg")
    for op in z["set_ops"].tolist():
        if op == "syn":
            pattern = np.array(synthesis(setup, basis, carry, pattern))
            if ntime % setup.nstep == 0:
                pattern[:, outside] = 0.0
            rep.array(f"{name}/spg[{syn}]", spg[syn], pattern)
            syn += 1
            continue
        drew = op == "init" or (ntime + 1) % setup.nstep == 0
        rep.array(f"{name}/drew[{state}]", z["out_drew"][state], np.asarray(drew))
        uniforms = np.full((config.n_patterns, sp.icon_stoch_pattern_draws(setup)), np.nan, dtype=np.float32)
        if drew:
            uniforms = z["in_uniforms"][draw].reshape(uniforms.shape)
            draw += 1
        carry = init(setup, spectrum, uniforms, ntime) if op == "init" else step(setup, spectrum, carry, uniforms)
        ntime = int(carry.ntime)
        rep.array(f"{name}/ntime[{state}]", z["out_ntime"][state], carry.ntime)
        icon = in_band(rcoeff[state], (scale, modes.n - n0, modes.m))
        rep.array(f"{name}/rcoeff_real[{state}]", icon.real, carry.real)
        rep.array(f"{name}/rcoeff_imag[{state}]", icon.imag, carry.imag)
        state += 1
    assert (state, draw, syn) == (len(rcoeff), len(z["in_uniforms"]), len(spg)), "a banked call was not replayed"


def run_box_muller(name, z, rep):
    rep.array(f"{name}/normals", z["out_normals"], jax.jit(sp.icon_box_muller, static_argnums=1)(z["in_uniforms"], 0.0), finite=False)
    n = z["out_pack_real"].size                          # 2n numbers: n real, then n imaginary parts
    setup = sp.IconStochPatternSetup(False, 1, 0.0, 1, (10,), (13,), (n,), 0.0, None, 0.0, 0.0)    # degrees 10 to 13 have 50 modes
    real, imag = sp._normals(setup, z["in_pack_uniforms"][None])
    rep.array(f"{name}/pack_real", z["out_pack_real"], real[0])
    rep.array(f"{name}/pack_imag", z["out_pack_imag"], imag[0])


def run_plmon(name, z, rep):
    for key in sorted(k[3:] for k in z.files if k.startswith("in_l")):
        lmax, csphase, cnorm = z[f"set_{key}"].tolist()
        rep.array(f"{name}/{key}", z[f"out_{key}"], sp.icon_plmon(lmax, z[f"in_{key}"], csphase, cnorm).T)
    rep.array(f"{name}/index", z["out_index"] - 1, sp.icon_plm_index(*z["in_index_lm"].T))       # ICON counts from 1


KERNELS = {"kernel_box_muller": run_box_muller, "kernel_plmon": run_plmon}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixdir", type=pathlib.Path)
    ap.add_argument("--mutant", choices=sorted(MUTANTS))
    ap.add_argument("--no-libm", action="store_true", help="XLA's own exp / log / sin / cos (measurement)")
    ap.add_argument("--no-ftz", action="store_true", help="compare with the plain bank (measurement)")
    ap.add_argument("--case", action="append")
    a = ap.parse_args()
    assert jax.config.jax_enable_x64, "run with JAX_ENABLE_X64=1"
    if not a.no_libm:
        install_glibc()
    if a.mutant:
        plant(a.mutant)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=pathlib.Path(__file__).parent)
    print(f"provenance: git {sha.stdout.strip()} jax {jax.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} "
          f"libm={not a.no_libm} ftz={not a.no_ftz} mutant={a.mutant} node {platform.node()}")
    rep, n_flushed = Report(), 0
    names = a.case or sorted(p.stem for p in a.fixdir.glob("*.npz"))
    for name in names:
        z = np.load(a.fixdir / f"{name}.npz")
        for key, value in dict(pi=np.pi, rpi_2=sp._RPI_2, earth_radius=constants.R_earth).items():
            rep.array(f"{name}/const_{key}", z[f"const_{key}"], np.asarray(value))
        if name in KERNELS:
            KERNELS[name](name, z, rep)
            continue
        changed = {}

        def bank(key):
            value, changed[key] = (z[key], 0) if a.no_ftz else flushed(a.fixdir, name, key, z[key])
            return value
        run_sequence(name, z, bank, rep)
        n_flushed += sum(changed.values())
    if rep.schema or not names:
        print(f"RESULT SCHEMA ERROR: {rep.schema} of {rep.arrays} arrays could not be compared ({len(names)} cases)")
        raise SystemExit(1)
    print(f"RESULT port-vs-oracle (hard, libm={not a.no_libm}, ftz={not a.no_ftz}, mutant={a.mutant}): {len(names)} cases, "
          f"{rep.arrays} arrays, {rep.values} values, {rep.arrays - rep.bad} arrays BITWISE, {rep.bad} differ; "
          f"{n_flushed} expected values are ICON's in flush-to-zero mode")
    if rep.bad:
        raise SystemExit(MISMATCH_EXIT)


if __name__ == "__main__":
    main()
