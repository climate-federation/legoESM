"""RULE 5 gaps of the smooth default (radiation/icon_upatmo_nlte.py) against compiled ICON.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python smooth_gaps.py BANKED_DIR OUT.json

Arms: each width alone at its default (the others 0), and all at their defaults.  Gap = per banked case, result and
column the largest |port - ICON| over the levels, the port with glibc's exp and log as in compare_port.py; heating
rates in K/day, the CO2 column in molecules/cm2, the rest without unit.  Only non-zero gaps are stored.  Not used: heat_probe
(NaN and zero gases, hard limit only) and the cases of the routines without a switch.
"""
import importlib.util
import json
import pathlib
import sys

import numpy as np

_spec = importlib.util.spec_from_file_location("nlte_compare_port", pathlib.Path(__file__).with_name("compare_port.py"))
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)

CASES = ("set_co2", "nir", "nir_bands", *(c for c in cp.CASES if c.startswith("heat_") and c != "heat_probe"))
SECONDS_PER_DAY = 86400.0


def arms(port):
    default, hard = port.IconNlteConfig(), port.IconNlteConfig(**port.ICON_NLTE_HARD_LIMIT)
    return {**{k: hard._replace(**{k: v}) for k, v in default._asdict().items()}, "all_default": default}


def case_gaps(port, directory, name, config):
    """{result: {column: gap}} of one case."""
    z, ref = cp.load(directory, name)
    out = {}
    for k, got in cp.run(port, name, z, config).items():
        got, unit = np.asarray(got), SECONDS_PER_DAY if k in ("phnlte", "hnir") else 1.0
        if not np.isfinite(got).all():
            raise SystemExit(f"{name}/{k}: not finite")
        gap = unit * np.abs(got - ref[k]).reshape(got.shape[0], -1).max(axis=1)
        if gap.any():
            out[k] = {str(i): float(gap[i]) for i in np.flatnonzero(gap)}
    return out


def main():
    directory, out = sys.argv[1:]
    port = cp.load_port()
    table = {arm: {c: case_gaps(port, directory, c, cfg) for c in CASES} for arm, cfg in arms(port).items()}
    for arm, cases in table.items():
        for k in sorted({k for gaps in cases.values() for k in gaps}):
            at = {(c, i): v for c, gaps in cases.items() for i, v in gaps.get(k, {}).items()}
            top = max(at, key=at.get)
            print(f"RESULT gap {arm} {k}: {len(at)} columns, largest {at[top]:.3e} in {top[0]} column {top[1]}")
    pathlib.Path(out).write_text(json.dumps(table, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
