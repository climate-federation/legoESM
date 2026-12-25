"""RULE 5 gaps of the smooth default (radiation/icon_kinne_aerosol.py) against compiled ICON.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python smooth_gaps.py BANK_DIR [--write JSON]

Arms (vote 8 E11): each width field alone at its default (the others 0), and all at their defaults.
Gap = per case and active column, the maximum over dates, levels and bands of |port - ICON| for the
four results and for the two moments radiation uses, tau*piz and tau*piz*cg.  All are dimensionless.
Only non-zero gaps are stored.  Where ICON itself is NaN (cg_sw of nan_piz0) there is no gap; the
number of those places where the port is finite is stored under "finite_where_icon_is_nan".
The jitted port runs on every date; on the first date of each case the un-jitted one must give the
same bytes, else the script stops.
"""
import argparse
import importlib.util
import json
import pathlib

import jax
import numpy as np

_spec = importlib.util.spec_from_file_location("icon_kinne_compare_port",
                                               pathlib.Path(__file__).with_name("compare_port.py"))
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)

PORT = cp.load_port()
DEFAULT = PORT.IconKinneConfig()._asdict()
ARMS = {k: {**PORT.ICON_KINNE_HARD_LIMIT, k: v} for k, v in DEFAULT.items()}
ARMS["all_default"] = DEFAULT


def with_moments(r):
    scattering = r["tau_sw"] * r["piz_sw"]
    return {**r, "tau_piz": scattering, "tau_piz_cg": scattering * r["cg_sw"]}


def case_gaps(case, z, widths):
    """``({quantity: {column: gap}}, places where only ICON is NaN)`` of one case."""
    cols = cp.active_columns(z)
    ref = with_moments({k: z[f"out_{k}"] for k in cp.RESULTS})
    raw = cp.run_port(PORT, z, range(z["out_tau_sw"].shape[0]), widths=widths)
    eager = cp.run_port(PORT, z, [0], jit=False, widths=widths)
    if any(eager[k].tobytes() != raw[k][:1].tobytes() for k in raw):
        cp.refuse(f"{case} {widths}: the un-jitted port differs from the jitted one")
    got = with_moments(raw)
    gaps = {}
    for k in ref:
        no_icon = np.isnan(ref[k])
        diff = np.where(no_icon, 0.0, np.abs(got[k] - ref[k]))
        if not np.isfinite(diff).all():
            cp.refuse(f"{case} {widths} {k}: the port is not finite where ICON is")
        worst = diff.max(axis=(0, 2, 3))
        gaps[k] = {str(i): float(worst[i]) for i in np.flatnonzero(cols & (worst > 0.0))}
    only_icon = np.isnan(ref["cg_sw"]) & np.isfinite(got["cg_sw"])
    return gaps, int(only_icon[:, cols].sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bank", type=pathlib.Path)
    parser.add_argument("--write", type=pathlib.Path)
    args = parser.parse_args()
    if not jax.config.read("jax_enable_x64"):
        cp.refuse("JAX_ENABLE_X64=1 is required: the oracle is real(8)")
    bank = cp.load_bank(args.bank)
    out = {}
    for arm, widths in ARMS.items():
        out[arm] = {}
        for case, z in bank.items():
            gaps, finite = case_gaps(case, z, widths)
            out[arm][case] = {**gaps, "finite_where_icon_is_nan": finite}
        for k in (*cp.RESULTS, "tau_piz", "tau_piz_cg"):
            worst = {(case, col): v for case in bank for col, v in out[arm][case][k].items()}
            top = max(worst, key=worst.get) if worst else None
            where = f"largest {worst[top]:.3e} in {top[0]} column {top[1]}" if top else "none"
            print(f"RESULT gap {arm} {k}: {where}; {len(worst)} columns with a gap")
        print(f"RESULT gap {arm}: finite where ICON is NaN at "
              f"{sum(out[arm][c]['finite_where_icon_is_nan'] for c in bank)} places")
    print(f"RESULT un-jitted equals jitted: BITWISE ({len(ARMS)} arms, {len(bank)} cases, first date)")
    if args.write:
        args.write.write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
