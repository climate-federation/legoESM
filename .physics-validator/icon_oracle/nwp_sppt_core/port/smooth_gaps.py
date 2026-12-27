"""RULE 5 gaps of the smooth default of physics/icon_sppt.py (vote D of RULES.md): the clip of the tracers at 0.

The port at its default width against its own hard form, which is ICON bitwise (compare_port.py); x64, the fixed XLA flags of
tests/atmosphere/conftest.py.  One number per tracer and column: the largest |smooth - hard| over the levels, divided by the
column's largest hard value.  Every gap above 0 is stored.  All other results must not change by a bit.  Numbers below 2.2e-308 count as
0, as everywhere in XLA's processor mode (vote B1): in a cell without a change the default hands such a number on, the hard form does not.

Cases: every banked case that updates tracers (``apply*``, ``chain*``; in the chains also through ``icon_sppt_step``), and ``probe``:
SYNTHETIC columns, not ICON output, that sit at chosen places of the band (PROBE_T), because a bank need not hit a 1 % band.

    python smooth_gaps.py BANK/fixtures GAPS_JSON
"""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("nwp_sppt_core_compare_port", HERE / "compare_port.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)

WIDTH = cp.sp.IconSpptConfig._field_defaults["positive_part_rel_width"]
DEFAULT = {"positive_part_rel_width": WIDTH}
PROBE_T = (-0.1, 0.1, 1.0 / 3.0, 0.5, 0.9, 1.1)     # one column each: what is left, as a share of the band; the first and the last lie outside


def probe():
    """A case like the bank's ``apply``: level 0 loses all but the share PROBE_T of the band, 1 loses more than it has, 2 gains, 3 has no change"""
    q, t = 1.0e-3, np.array(PROBE_T)
    left = 2.0 * t * WIDTH * q / (1.0 + t * WIDTH)                  # x = t WIDTH (q + |x - q|)
    change = np.stack([left - q, np.full_like(t, -1.5 * q), np.full_like(t, 0.1 * q), np.zeros_like(t)], axis=1)
    return dict(in_tracer=np.full((*change.shape, 8), q), in_incr=np.repeat(change[..., None] / 20.0, 6, axis=2), set_dt=np.array(20.0),
                set_graupel=np.array(1), set_kstart_moist=np.array(1), set_active=np.ones(t.size, bool))


def cases(fixtures):
    """``(name, case)`` of every case with a clip"""
    for path in sorted(p for p in Path(fixtures).glob("*.npz") if p.stem.startswith(("apply", "chain"))):
        with np.load(path) as f:
            yield path.stem, {k: f[k] for k in f.files}
    yield "probe", probe()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixtures", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    gaps = {}
    for name, z in cases(a.fixtures):
        hard, soft = ({k: cp.flush(np.asarray(v)) for k, v in cp.run_case(name, z, w).items()} for w in (cp.sp.ICON_SPPT_HARD_LIMIT, DEFAULT))
        gaps[name], top = {}, (0.0, "none", 0.0, 0.0)
        for key, icon in hard.items():
            if "added." in key:                                     # new - unclipped: the same gap as the tracer's
                k = key.replace("added.", "tracer.")
                assert (np.abs((soft[key] - icon) - (soft[k] - hard[k])) <= 1.0e-15 * (np.abs(icon) + np.abs(hard[k]) + np.abs(soft[k]))).all(), (name, key)
                continue
            if "tracer." not in key:
                assert icon.tobytes() == soft[key].tobytes(), (name, key)
                continue
            assert np.isfinite(icon).all() and np.isfinite(soft[key]).all(), (name, key)
            gap, peak = np.abs(soft[key] - icon).max(axis=1), icon.max(axis=1)
            for i in np.flatnonzero(gap):
                gaps[name][f"{key}:{i}"] = g = float(gap[i] / peak[i])
                top = max(top, (g, f"{key}:{i}", float(gap[i]), float(peak[i])))
        print(f"RESULT {name}: {len(gaps[name])} columns with a gap, largest {top[0]:.3e} ({top[1]}: change {top[2]:.3e}, ICON's largest value {top[3]:.3e})")
    a.out.write_text(json.dumps(gaps, indent=0, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
