"""RULE 5 gaps of the NWP diagnosis port: the smooth default against the hard limit (bitwise ICON on the same calls, compare_port.py).

    python smooth_gaps.py FIXTURE_DIR OUT.json              (XLA flags of tests/atmosphere/conftest.py, x64)
    python smooth_gaps.py --mutants RECORDED.json FIXTURE_DIR OUT.json

First form: ``{call: {arm: {output: {column: gap}}}}``, |smooth - hard|, the largest over the levels, non-zero gaps only.  Arm "all" = every
width at its default.  The calls band_* (columns inside the bands) also carry one arm per width field with the others at 0, and "gust"
(only the widths of the nested gust config).
Second form: one place of the smooth form is changed at a time (SMOOTH_MUTANTS); ``{mutant: [calls whose gaps leave the recorded table]}``,
of the calls band_* and output_edges_* (the only ones with a start level above 0 C).
"""
import importlib.util
import json
import pathlib
import sys

import numpy as np

_spec = importlib.util.spec_from_file_location("nwp_diagnosis_column_compare_port", pathlib.Path(__file__).with_name("compare_port.py"))
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)

DEFAULT, HARD = cp.nd.IconNwpDiagnosisConfig(), cp.HARD
FIELDS = cp.nd.NWP_DIAGNOSIS_WIDTH_FIELDS
SMOOTH_MUTANTS = {       # what: (text in the port, its replacement); the first two change the hard form too, the gaps are measured against the unchanged one
    "search from the ground up": ("jnp.cumprod(over, axis=1) * (1.0 - below)", "jnp.cumprod(over[:, ::-1], axis=1)[:, ::-1] * (1.0 - below)"),
    "0 C: a warm start level forgotten": ("(frozen + warm) * cold_here, warm", "frozen * cold_here, warm"),
    "0 C: not found not counted": ("height + (frozen + warm) * none", "height + jnp.floor(frozen + warm) * none"),
    "0 C: thin layers divided by themselves": ("smooth_max_c1(rise, 0.5 * width, width)", "smooth_max_c1(rise, 1e-3 * width, 2e-3 * width)"),
    "dry top: not found not counted": ("(1.0 - rising[-1]) * fmin", "jnp.floor(1.0 - rising[-1]) * fmin"),
    "larger of two on both sides": ("return jnp.where(rise >= width * scale, new, old + positive_part_rel(rise, scale, width))", "return Switches({**sw.w, 'limiter_rel_width': width}).max(old, new)"),
    "wrong width for the parcel": ("sw.tgt(buoyancy > 0.0, buoyancy)", "sw.cgt(buoyancy > 0.0, buoyancy, 0.0)"),
    "base pressure averaged, not the factor": ("base = jnp.concatenate([base, pres_sfc[:, None]], axis=1)",
                                               "base = jnp.sum(lowest * jnp.concatenate([base, pres_sfc[:, None]], axis=1), axis=1, keepdims=True)"),
}


def arms(name):
    out = {"all": DEFAULT}
    if name.startswith("band_"):
        out.update({f: HARD._replace(**{f: getattr(DEFAULT, f)}) for f in FIELDS}, gust=HARD._replace(gust=DEFAULT.gust))
    return out


def gaps(bank, module=cp.nd):
    table = {}
    for name, (m, arrays, _) in bank.items():
        hard, table[name] = cp.port_outputs(m, arrays), {}
        for arm, cfg in arms(name).items():
            table[name][arm] = {}
            for k, v in cp.port_outputs(m, arrays, module=module, base=cfg).items():
                a, b = np.asarray(v), np.asarray(hard[k])
                d = np.where(np.isnan(a) & np.isnan(b), 0.0, np.abs(a - b))       # the gust of the starting step is undefined in the bank
                d = d.reshape(d.shape[0], -1).max(axis=1, initial=0.0)
                if (d != 0.0).any():
                    table[name][arm][k] = {str(i): float(d[i]) for i in np.flatnonzero(d != 0.0)}      # a NaN on one side is kept
    return table


def moved(now, recorded):
    """Calls with an arm whose gaps are not the recorded ones, to the tolerance of the tests (1e-6 relative, 1e-12)."""
    flat = lambda t: {(a, k, c): v for a, out in t.items() for k, by in out.items() for c, v in by.items()}  # noqa: E731
    out = []
    for name in now:
        a, b = flat(now[name]), flat(recorded[name])
        if any(not abs(a.get(k, 0.0) - b.get(k, 0.0)) <= 1e-12 + 1e-6 * abs(b.get(k, 0.0)) for k in a.keys() | b.keys()):
            out.append(name)
    return out


def main():
    *opt, fixdir, target = sys.argv[1:]
    bank = cp.load(fixdir)
    if opt:
        recorded, result = json.loads(pathlib.Path(opt[1]).read_text()), {}
        bank = {k: v for k, v in bank.items() if k.startswith(("band_", "output_edges_"))}
        for what, (old, new) in SMOOTH_MUTANTS.items():
            if cp.SOURCE.count(old) != 1:
                raise SystemExit(f"mutant '{what}': text occurs {cp.SOURCE.count(old)} times")
            result[what] = moved(gaps(bank, cp.variant(cp.SOURCE.replace(old, new))), recorded)
            print(f"mutant '{what}': noticed by {result[what]}", flush=True)
    else:
        result = gaps(bank)
        for name, by_arm in result.items():
            for arm, out in by_arm.items():
                print(name, arm, " ".join(f"{k}: {len(v)} columns, max {max(v.values()):.3e};" for k, v in out.items()) or "no gap")
    pathlib.Path(target).write_text(json.dumps(result, indent=0, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
