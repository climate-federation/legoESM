"""Conservation harness CLI -- run every dycore conservation probe for a short
fp64 integration (fixers off) and print the MAX relative mass and energy drift
over the run.

The probes live in ``scripts/matrix/conservation_probes.py`` (importable; the
dycore acceptance gate ``tests/dycore_gate/`` runs them against committed
budgets, see ``docs/dycore_acceptance.md``).

Run: ``JAX_ENABLE_X64=1 PYTHONPATH=. python scripts/matrix/check_conservation_all.py``
(``--probe NAME`` for one probe, ``--json`` for machine-readable rows).
"""

from __future__ import annotations

import argparse
import json
import math
import sys


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--probe", default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    from scripts.matrix.conservation_probes import PROBES, require_x64, run_probe
    require_x64()
    names = list(PROBES) if args.probe is None else [args.probe]
    if args.probe is not None and args.probe not in PROBES:
        raise SystemExit(f"unknown probe {args.probe!r}; known: {sorted(PROBES)}")
    rows = []
    if not args.json:
        print(f"{'name':20s}  {'mass_max':>10s}  {'energy_max':>10s}  "
              f"{'mass_end':>10s}  {'energy_end':>10s}  {'wall_s':>7s}  "
              f"status  solver [variant]")
        print("-" * 130)
    for name in names:
        r = run_probe(name)
        rows.append(r.as_dict())
        if not args.json:
            print(f"{r.name:20s}  {r.mass_rel_max:10.3e}  {r.energy_rel_max:10.3e}  "
                  f"{r.mass_rel_end:10.3e}  {r.energy_rel_end:10.3e}  "
                  f"{r.wall:7.2f}  {r.status:6s}  {r.solver} [{r.variant}]"
                  f" E:{r.energy_diagnostic}"
                  + ("" if r.state_changed else " STATE-UNCHANGED")
                  + (f"  {r.notes}" if r.status != "OK" else ""), flush=True)
    if args.json:
        # strict JSON: an unavailable (NaN) measurement is null
        def _clean(v):
            if isinstance(v, float) and not math.isfinite(v):
                return None
            if isinstance(v, (list, tuple)):
                return [_clean(x) for x in v]
            return v
        clean = [{k: _clean(v) for k, v in r.items()} for r in rows]
        json.dump(clean, sys.stdout, indent=1, allow_nan=False)
        print()
    ok = all(r["status"] == "OK" and r["state_changed"]
             and math.isfinite(r["mass_rel_max"])
             and (r["energy_diagnostic"] == "none"
                  or math.isfinite(r["energy_rel_max"])) for r in rows)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
