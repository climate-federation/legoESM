"""RULE 5 gaps of the pattern generator port, per cell of every banked map (vote C6).

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python smooth_gaps.py BANKED_DIR OUT.json
    [JAX_ENABLE_X64=0] python smooth_gaps.py BANKED_DIR --shipped

First form: every banked call sequence is replayed at the default configuration with glibc's exp / log /
sin / cos.  The coefficients and the maps made of spherical harmonics must stay ICON's bit for bit; for the maps
made of Fourier modes ``{case: {"synthesis:pattern:cell": |map - ICON's| / largest |ICON value| of that synthesis}}`` is
written (non-zero entries only).

Second form, a measurement: the hard limit with XLA's own functions and default flags against ICON, the
largest difference of each array over ICON's largest value.
"""
import argparse
import importlib.util
import json
import pathlib

import jax
import numpy as np

_spec = importlib.util.spec_from_file_location("stoch_pattern_compare_port", pathlib.Path(__file__).with_name("compare_port.py"))
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)
DEFAULT = {k: cp.sp.IconStochPatternConfig._field_defaults[k] for k in cp.sp.ICON_STOCH_PATTERN_HARD_LIMIT}


class Gaps(cp.Report):
    """Maps made of Fourier modes: recorded per cell.  Everything else: bitwise, as in the comparison."""

    def __init__(self):
        super().__init__()
        self.gap = {}

    def array(self, tag, icon, port, finite=True):
        _, is_map, synthesis = tag.partition("/spg[")
        if not (is_map and tag.startswith("fou_")):
            return super().array(tag, icon, port, finite)
        largest = np.abs(icon).max()
        gap = np.abs(np.asarray(port) - icon) / (largest if largest > 0.0 else 1.0)
        assert np.isfinite(gap).all(), tag
        self.gap.update({f"{synthesis[:-1]}:{i}:{c}": float(gap[i, c]) for i, c in np.argwhere(gap)})


class Relative(cp.Report):
    """``{array: largest |port - ICON| / largest |ICON value|}``."""

    def __init__(self):
        super().__init__()
        self.error = {}

    def array(self, tag, icon, port, finite=True):
        icon, port = (np.asarray(cp.parts(np.asarray(x)), np.float64) for x in (icon, port))
        assert icon.shape == port.shape and np.isfinite(port).all(), tag
        self.error[tag] = float(np.abs(port - icon).max() / max(np.abs(icon).max(), 1e-300))


def replay(directory, rep, **widths):
    """Every banked call sequence through ``cp.run_sequence``; yields the case names as they are done."""
    for path in sorted(pathlib.Path(directory).glob("*.npz")):
        if path.stem in cp.KERNELS:
            continue
        with np.load(path) as z:
            cp.run_sequence(path.stem, z, lambda key, z=z, c=path.stem: cp.flushed(pathlib.Path(directory), c, key, z[key])[0],
                            rep, **widths)
        yield path.stem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("banked")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--shipped", action="store_true")
    a = ap.parse_args()
    if a.shipped:
        rep = Relative()
        for case in replay(a.banked, rep):
            mine = {tag: e for tag, e in rep.error.items() if tag.startswith(f"{case}/")}
            print(case, " ".join(f"{kind}={max((e for t, e in mine.items() if f'/{kind}' in t), default=0.0):.2e}"
                                 for kind in ("sigma", "gcoeff", "rcoeff", "spg")))
        for kind in ("sigma", "gcoeff", "rcoeff", "spg"):
            tag = max((t for t in rep.error if f"/{kind}" in t), key=rep.error.get)
            print(f"RESULT shipped x64={jax.config.jax_enable_x64} {kind}: {rep.error[tag]:.3e} in {tag}")
        integers = [e for t, e in rep.error.items() if t.rsplit("/")[-1] in ("nstart", "nend", "nlen", "nstep")]
        print(f"RESULT shipped integers equal: {max(integers) == 0.0}")
        return
    assert jax.config.jax_enable_x64, "run with JAX_ENABLE_X64=1"
    cp.install_glibc()
    table, rep = {}, Gaps()
    for case in replay(a.banked, rep, **DEFAULT):
        table[case], rep.gap = rep.gap, {}
        print(f"GAPS {case}: {len(table[case])} cells, largest {max(table[case].values(), default=0.0):.3e}")
    print(f"RESULT smooth_gaps: {rep.arrays} arrays other than Fourier maps, {rep.bad} differ, {rep.schema} not comparable")
    if rep.bad or rep.schema:
        raise SystemExit(1)
    pathlib.Path(a.out).write_text(json.dumps(table, indent=0, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
