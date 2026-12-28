"""Compare the JAX port of ICON's droplet_number with the banked compiled-oracle fixtures.

    python compare_port.py FIXTURE_DIR [--mutants]

Run with XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'; the port's
``_exp`` is swapped for glibc's (the AES graupel harness's hook).  Bitwise = identical bytes,
no exception for subnormals.  Exit status 4 = completed, not bitwise.

--mutants   one source site of the port changed at a time (vote M10): prints which fixtures
            notice.  Every mutant must be noticed by at least one, else exit status 4.

``get_cvair`` is not ported (vote R2): the relative difference of the repo's
``icon_nh_column.cv_moist * mair`` to ICON's banked ``cvair`` is printed (vote M9).
Decisive lines start with RESULT.
"""
import argparse
import importlib.util
import os
import platform
import subprocess
import types
from pathlib import Path

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.atmosphere.dynamics.gcm.icon_nh_column import cv_moist  # noqa: E402
from legoesm.atmosphere.physics.clouds import icon_aes_droplet_number as adn  # noqa: E402

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "aes_compare_port", HERE.parents[1] / "aes_muphys" / "port" / "compare_port.py")
aes = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(aes)
MISMATCH_EXIT = 4
SPECIES = ("q_v", "q_c", "q_i", "q_r", "q_s", "q_g")      # order of the oracle's iq argument
# name -> (text of the port, replacement): one site each
MUTANTS = {
    "cap removed": ("fmin_gf10(_P_LOW_PA / p, _RATIO_CAP)", "_P_LOW_PA / p"),
    "cap on the square": ("zprat = jnp.square(ratio)",
                          "zprat = fmin_gf10(jnp.square(_P_LOW_PA / p), _RATIO_CAP**2)"),
    "<= for <": ("cgt(p < _P_LOW_PA,", "cgt(p <= _P_LOW_PA,"),
    "glacier test dropped": (" & ~_positive(sftgif)", ""),
    "cn1sea read as cn1lnd": ("config.cn1lnd, config.cn1sea", "config.cn1lnd, config.cn1lnd"),
    "land and sea swapped": ("(_positive(sftlf) & ~_positive(sftgif))", "~(_positive(sftlf) & ~_positive(sftgif))"),
    "flushing mask test": ("(jax.lax.bitcast_convert_type(x, jnp.dtype(f\"int{x.dtype.itemsize * 8}\")) > 0)",
                           "(x > 0)"),
}


def load_port(mutant=None):
    """The port with glibc's exp; ``mutant``: a copy with that one source site replaced."""
    src = Path(adn.__file__).read_text()
    if mutant is not None:
        old, new = MUTANTS[mutant]
        if src.count(old) != 1:
            raise SystemExit(f"mutant {mutant!r}: {src.count(old)} sites match, expected 1")
        src = src.replace(old, new)
    m = types.ModuleType("icon_aes_droplet_number_under_test")
    exec(compile(src, adn.__file__, "exec"), m.__dict__)
    m._exp = aes.glibc_hook("exp", 1)
    return m


def cases(fdir):
    """``(name, arrays)`` of the droplet_number fixtures."""
    for f in sorted(Path(fdir).glob("dn_*.npz")):
        with np.load(f) as z:
            yield f.stem, dict(z)


def run(port, z, **widths):
    """The jitted port on one fixture at the given widths (default: ICON's hard form)."""
    cfg = port.IconAesDropletNumberConfig(*z["set_cn"].tolist())._replace(
        **(widths or port.ICON_AES_DROPLET_NUMBER_HARD_LIMIT))
    fn = jax.jit(lambda p, l, g: port.icon_aes_droplet_number(p, l, g, cfg))
    return np.asarray(fn(*(jnp.asarray(z[k]) for k in ("in_pfull", "in_sftlf", "in_sftgif"))))


def bitwise_failures(port, fdir):
    """``{case: number of cells whose bytes differ}`` of the cases that are not bitwise."""
    bad = {}
    for name, z in cases(fdir):
        got, ref = run(port, z), z["out_acdnc"]
        if got.shape != ref.shape or got.dtype != ref.dtype:
            raise SystemExit(f"{name}: port {got.shape} {got.dtype}, oracle {ref.shape} {ref.dtype}")
        n = int(np.sum(got.view(np.uint64) != ref.view(np.uint64)))
        if n:
            i = tuple(np.argwhere(got.view(np.uint64) != ref.view(np.uint64))[0])
            print(f"  first difference {name}{tuple(map(int, i))}: p {z['in_pfull'][i]!r} "
                  f"port {got[i]!r} oracle {ref[i]!r}")
            bad[name] = n
    return bad


def cvair_difference(fdir):
    for f in sorted(Path(fdir).glob("cv_*.npz")):
        with np.load(f) as z:
            q = z["in_qtrc"][:, :, z["set_iq"] - 1]
            got, ref = np.asarray(cv_moist(jnp.asarray(q), SPECIES)) * z["in_mair"], z["out_cvair"]
        rel = np.abs(got - ref) / np.where(ref == 0.0, 1.0, np.abs(ref))
        air = np.r_[0:30, 46:48]                 # the moist-air columns of fixtures.cvair_inputs
        i = np.unravel_index(np.argmax(rel[air]), rel[air].shape)
        print(f"RESULT cv_moist x mair vs ICON cvair, {f.stem}: largest relative difference {rel.max():.3e} (all "
              f"columns), {rel[air].max():.3e} (moist-air columns, at qv {q[air][i][0]:.3e}, condensate "
              f"{q[air][i][1:].sum():.3e}), {rel[30].max():.3e} (dry column)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixture_dir")
    ap.add_argument("--mutants", action="store_true")
    a = ap.parse_args()
    sha = subprocess.run(["git", "-C", str(HERE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"provenance: git {sha} jax {jax.__version__} XLA_FLAGS={os.environ.get('XLA_FLAGS', '')!r} "
          f"node {platform.node()}")
    names = [n for n, _ in cases(a.fixture_dir)]
    if a.mutants:
        ok = True
        for m in MUTANTS:
            bad = bitwise_failures(load_port(m), a.fixture_dir)
            ok &= bool(bad)
            print(f"RESULT mutant {m!r}: noticed by {bad or 'NO FIXTURE'}")
        return 0 if ok else MISMATCH_EXIT
    bad = bitwise_failures(load_port(), a.fixture_dir)
    for n in names:
        print(f"RESULT {n}: " + (f"DIFF in {bad[n]} cells" if n in bad else "BITWISE"))
    cvair_difference(a.fixture_dir)
    print(f"RESULT port-vs-oracle (hard): {len(names)} fixtures, {'NOT ALL' if bad or not names else 'ALL'} BITWISE")
    return MISMATCH_EXIT if bad or not names else 0


if __name__ == "__main__":
    raise SystemExit(main())
