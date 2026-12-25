"""RULE 5 gaps: what each smooth switch of radiation/icon_tegen_aerosol.py changes, per case and column.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python smooth_gaps.py BANKED_DIR OUT.json

Arms: every switch alone at its default width (the others hard), and all switches together.  Gap = largest difference
over the levels between the port with that arm and the all-hard port, divided by the largest value of the column in
the all-hard port; for each of the five aerosol types, or the CAMS mixing ratio.  Only non-zero gaps are stored.

Refuses to write if the all-hard port is not within 1e-12 of compiled ICON (it is bitwise ICON with glibc's functions,
compare_port.py; here it runs with XLA's), if an array that no switch touches changes, or if the un-jitted port with
all switches differs from the jitted one in any bit.  The NaN probes are left out.
"""
import importlib.util
import json
import sys
from pathlib import Path

import jax
import numpy as np

spec = importlib.util.spec_from_file_location("tegen_compare_port", Path(__file__).with_name("compare_port.py"))
cp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cp)
ita = cp.ita

DEFAULT = {field: getattr(ita.IconTegenAerosolConfig(), field) for field in ita.ICON_TEGEN_AEROSOL_HARD_LIMIT}
SWITCH_WIDTHS = ita._switch_widths
ARMS = {**{s: {s} for s in ita._SWITCHES}, "all_default": set(ita._SWITCHES)}
TYPES = ("organics", "sea_salt", "dust", "black_carbon", "sulphate")
HARD_VS_ICON = 1e-12


def arms_of(name, anthro):
    """Arms that can act on a case (the humidity switches exist with i2daero_anthro = 1 only)."""
    if name.startswith("vinterp"):
        return ("cams_level", "all_default")
    return [a for a in ARMS if a != "cams_level" and (anthro or a not in ("saturation", "growth_cap"))]


def run(name, fx, on, jit=jax.jit):
    """``({quantity: (ncol, nlev)}, the other outputs)`` with the switches ``on`` smooth and the others hard."""
    one = {s: DEFAULT[f] if s in on else 0.0 for s, f in ita._SWITCHES.items()}
    ita._switch_widths = SWITCH_WIDTHS if on == ARMS["all_default"] else lambda config: one
    out = {k: np.asarray(v) for k, v in cp.RUNNERS[name.split("_")[0]](fx, widths=DEFAULT, jit=jit).items()}
    if name.startswith("vinterp"):
        return {"cams": out["camsaermr"]}, {}
    zaeq = out.pop("zaeq")
    return {t: zaeq[..., i] for i, t in enumerate(TYPES)}, out


def relative(got, ref, name):
    """Largest |got - ref| of each column over the column's largest |ref|."""
    top = np.max(np.abs(ref), axis=1)
    diff = np.max(np.abs(got - ref), axis=1)
    if not np.isfinite(diff).all() or np.any(diff[top == 0.0] != 0.0):
        raise SystemExit(f"{name}: a value is not finite, or not 0 in a column where ICON has 0")
    return diff / np.where(top == 0.0, 1.0, top)


def main():
    bank, target = map(Path, sys.argv[1:])
    if not jax.config.jax_enable_x64:
        raise SystemExit("run with JAX_ENABLE_X64=1")
    table, largest, distance = {a: {} for a in ARMS}, {}, 0.0
    cases = [n for n in cp.CASES if n.split("_")[0] in ("vinterp", "tegen") and not n.endswith("probe")]
    for name in cases:
        with np.load(bank / f"{name}.npz") as z:
            fx = {k[3:]: z[k] for k in z.files if k.startswith("in_")}
            icon = z["out_camsaermr"] if name.startswith("vinterp") else z["out_zaeq"]
        hard, untouched = run(name, fx, ())
        for i, (k, v) in enumerate(hard.items()):
            distance = max(distance, relative(v, icon if k == "cams" else icon[..., i], name).max())
        for arm in arms_of(name, int(fx.get("i2daero_anthro", 0))):
            got, others = run(name, fx, ARMS[arm])
            if any(others[k].tobytes() != v.tobytes() for k, v in untouched.items()):
                raise SystemExit(f"{name}, {arm}: aerosol or aercl changed")
            if arm == "all_default":
                eager = run(name, fx, ARMS[arm], jit=lambda f: f)[0]
                if any(eager[k].tobytes() != v.tobytes() for k, v in got.items()):
                    raise SystemExit(f"{name}: the un-jitted port differs from the jitted one")
            table[arm][name] = {}
            for k, v in got.items():
                gap = relative(v, hard[k], name)
                table[arm][name][k] = {str(c): float(gap[c]) for c in np.flatnonzero(gap)}
                for c in np.flatnonzero(gap):
                    top = largest.setdefault((arm, k), [0, 0.0, None])
                    top[0] += 1
                    if gap[c] > top[1]:
                        top[1:] = float(gap[c]), f"{name} column {c}"
    if distance > HARD_VS_ICON:
        raise SystemExit(f"the all-hard port is {distance:.1e} from compiled ICON")
    print(f"RESULT all-hard port with XLA's functions: within {distance:.1e} of compiled ICON (relative)")
    for (arm, k), (n, gap, where) in largest.items():
        print(f"RESULT gap {arm} {k}: largest {gap:.2e} ({where}), {n} columns")
    print(f"RESULT un-jitted equals jitted: BITWISE ({len(cases)} cases, all switches)")
    target.write_text(json.dumps(table, indent=1) + "\n")


if __name__ == "__main__":
    main()
