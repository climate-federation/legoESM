"""Pure checker functions of the dycore acceptance gate.

Kept free of the real packages so the planted-failure tests can drive them
with synthetic inputs (no monkeypatching of the model code).
"""
from __future__ import annotations

import importlib
import math
import pkgutil

from tests.dycore_gate.registry import EXEMPT, EXEMPT_CATEGORIES, GATED, RETIRED, Entry

#: backstop: no budget (legacy or target) may exceed this
CEILING = 1e-5
#: a NEW core's acceptance targets
TARGET_MASS_MAX = 1e-12
TARGET_ENERGY_MAX = 1e-8
KINDS = ("legacy", "target")
ENERGY_DIAGNOSTICS = ("exact", "proxy", "content", "none")


def discover_dycores(roots) -> set[str]:
    """``module.Class`` of every public class with a callable ``step``
    DEFINED in a module under ``roots`` (import errors are fatal)."""
    found: set[str] = set()
    for root in roots:
        pkg = importlib.import_module(root)
        def _fail(name):
            raise ImportError(f"discovery could not import {name}")
        names = [root] + [m.name for m in pkgutil.walk_packages(
            pkg.__path__, root + ".", onerror=_fail)]
        for mod_name in names:
            mod = importlib.import_module(mod_name)
            from scripts.matrix._gate_matrix_shim import module_classes
            for obj in module_classes(mod):
                # canonical key from the class itself (an alias binding
                # ``Alias = Core`` does not demand a second entry); nested
                # classes (``Outer.Core``) included; private names skipped
                if not obj.__qualname__.split(".")[-1].startswith("_") and \
                        callable(getattr(obj, "step", None)) and \
                        not getattr(obj, "_is_protocol", False) and \
                        not getattr(obj.step, "__isabstractmethod__", False):
                    found.add(f"{obj.__module__}.{obj.__qualname__}")
    return found


def _is_function_core(key: str) -> bool:
    import inspect

    from tests.dycore_gate.registry import resolve
    try:
        return inspect.isfunction(resolve(key))
    except LookupError:
        return False


def check_registry(discovered: set[str], registry: dict[str, Entry],
                   probes: set[str], roots) -> list[str]:
    """Registry failures: unregistered or stale classes, malformed entries."""
    errs = []
    for cls in sorted(discovered - set(registry)):
        errs.append(f"unregistered dycore class {cls}: add a GATED entry "
                    f"(probe + target budgets) to tests/dycore_gate/registry.py")
    for key in sorted(set(registry) - discovered):
        if registry[key].status == RETIRED:
            continue                    # deleting a retired class is the goal
        if registry[key].status == GATED and _is_function_core(key):
            continue                    # a function core, not a class
        if any(key.startswith(r + ".") for r in roots):
            errs.append(f"stale registry entry {key}: not found under the "
                        f"discovery roots")
    for key, e in registry.items():
        if e.status == GATED:
            if not e.probes or not all(e.probes.values()):
                errs.append(f"{key}: GATED without conservation probes")
            for names in e.probes.values():
                for p in names:
                    if p not in probes:
                        errs.append(f"{key}: unknown probe {p!r}")
            if e.category is not None or e.wraps is not None:
                errs.append(f"{key}: GATED entry carries an exemption field")
        elif e.status == EXEMPT:
            if e.category not in EXEMPT_CATEGORIES:
                errs.append(f"{key}: exemption category {e.category!r} is "
                            f"not one of {sorted(EXEMPT_CATEGORIES)}")
            if not e.reason.strip():
                errs.append(f"{key}: EXEMPT without a reason")
            if e.probes:
                errs.append(f"{key}: EXEMPT entry lists probes")
            if e.category == "wrapper":
                inner = registry.get(e.wraps or "")
                if inner is None or inner.status != GATED:
                    errs.append(f"{key}: wrapper of {e.wraps!r}, which is "
                                f"not a GATED registry entry")
            elif e.wraps is not None:
                errs.append(f"{key}: `wraps` set on a non-wrapper exemption")
        elif e.status == RETIRED:
            if not e.reason.strip():
                errs.append(f"{key}: RETIRED without a reason")
            if e.probes or e.matrix_grid or e.category or e.no_matrix:
                errs.append(f"{key}: RETIRED entry carries gate fields")
        else:
            errs.append(f"{key}: unknown status {e.status!r}")
    return errs


def probe_owner(registry: dict[str, Entry], probe: str):
    """(registry key, variant prefix) of the entry that lists ``probe``."""
    owners = [(k, v) for k, e in registry.items() if e.status == GATED
              for v, names in e.probes.items() if probe in names]
    if len(owners) != 1:
        raise KeyError(f"probe {probe!r} is listed by {len(owners)} entries")
    return owners[0]


def check_probe_result(result, budget: dict | None,
                       registry: dict[str, Entry],
                       frozen_legacy: dict | None = None) -> list[str]:
    """Failures of one probe run: status, fp64, a real (state-changing) run,
    solver identity (registry AND, for legacy debt, the frozen identity the
    debt was granted to), energy-diagnostic kind, budgets."""
    errs = []
    name = result.name
    if result.status != "OK":
        return [f"{name}: probe status {result.status}: {result.notes}"]
    if not result.x64:
        errs.append(f"{name}: did not run in fp64")
    if not (type(result.n_steps) is int and result.n_steps >= 1):
        errs.append(f"{name}: n_steps={result.n_steps!r}, need >= 1")
    if not result.state_changed:
        errs.append(f"{name}: the step left the state unchanged (no-op)")
    try:
        key, variant = probe_owner(registry, name)
    except KeyError as exc:
        errs.append(str(exc))
    else:
        if result.solver != key:
            errs.append(f"{name}: stepped {result.solver}, registry says {key}")
        if not result.variant.startswith(variant):
            errs.append(f"{name}: variant {result.variant!r} is not the "
                        f"registered {variant!r}")
    if budget is None:
        errs.append(f"{name}: no budget in budgets.json")
        return errs
    deck = budget.get("deck") or {}
    if result.n_steps != deck.get("n_steps") or not isinstance(
            deck.get("dt"), (int, float)) or not math.isclose(
            result.dt, deck["dt"], rel_tol=1e-9):
        errs.append(f"{name}: ran {result.n_steps} x {result.dt} s, the "
                    f"budget's deck is {deck.get('n_steps')} x "
                    f"{deck.get('dt')} s")
    got0 = [result.mass0] + list(result.energy0)
    want0 = [deck.get("mass0")] + list(deck.get("energy0") or [])
    if len(got0) != len(want0) or not all(
            isinstance(w, (int, float)) and math.isfinite(g)
            and math.isclose(g, w, rel_tol=1e-9)
            for g, w in zip(got0, want0)):
        errs.append(f"{name}: initial integrals {got0}, the budget's deck "
                    f"has {want0} (grid/IC changed)")
    if result.energy_diagnostic != budget.get("energy_diagnostic"):
        errs.append(f"{name}: energy diagnostic {result.energy_diagnostic!r} "
                    f"!= budgeted {budget.get('energy_diagnostic')!r}")
    if budget.get("kind") == "target":
        # a target budget is bound to the reviewed full identity too: a
        # scheme switch under the same label is a reviewed re-freeze
        meas = budget.get("measured") or {}
        if (result.solver, result.variant) != \
                (meas.get("solver"), meas.get("variant")):
            errs.append(f"{name}: target budget was reviewed for "
                        f"{meas.get('solver')} [{meas.get('variant')}], this "
                        f"run stepped {result.solver} [{result.variant}]: "
                        f"update the budget's measured identity in review")
    if budget.get("kind") == "legacy" and frozen_legacy is not None:
        frz = frozen_legacy.get(name)
        meas = budget.get("measured") or {}
        if frz is None:
            errs.append(f"{name}: legacy budget without a frozen entry")
        elif (frz[2], frz[3]) != (meas.get("solver"), meas.get("variant")):
            errs.append(f"{name}: the frozen legacy identity disagrees with "
                        f"the budget's measured identity")
        elif (result.solver, result.variant) != (frz[2], frz[3]):
            errs.append(f"{name}: legacy debt was frozen for {frz[2]} "
                        f"[{frz[3]}], this run stepped {result.solver} "
                        f"[{result.variant}]: a changed core is a new core "
                        f"(kind='target')")
    for q in ("mass", "energy"):
        if q == "energy" and budget.get("energy_diagnostic") == "none" \
                and budget.get("energy_rel_max") is None:
            continue                    # no valid diagnostic: not gated
        val = getattr(result, f"{q}_rel_max")
        lim = budget[f"{q}_rel_max"]
        if not (math.isfinite(val) and val <= lim):
            errs.append(f"{name}: max {q} drift {val:.3e} > budget {lim:.3e} "
                        f"({budget['kind']})")
    return errs


#: reviewed minimum deck for a NEW target probe, per probe family (the
#: name prefix): at least ``n_steps`` steps covering ``duration`` model
#: seconds, so a candidate cannot qualify on a shortened, negligible run
TARGET_MIN_DECK = {
    "sw": (20, 6000.0), "pe": (20, 6000.0), "nh": (20, 600.0),
    "ocean": (20, 12000.0),
}


def check_budget_table(budgets: dict, frozen_legacy: dict,
                       probes: set[str]) -> list[str]:
    """Budget-policy failures: kinds, ceiling, targets, the legacy freeze."""
    errs = []
    for name in sorted(set(budgets) - probes):
        errs.append(f"budget for unknown probe {name!r}")
    for name in sorted(probes - set(budgets)):
        errs.append(f"probe {name!r} has no budget")
    for name, b in budgets.items():
        kind = b.get("kind")
        if kind not in KINDS:
            errs.append(f"{name}: kind {kind!r} not in {KINDS}")
            continue
        if not isinstance(b.get("note"), str) or not b["note"].strip():
            errs.append(f"{name}: budget without a note")
        if b.get("energy_diagnostic") not in ENERGY_DIAGNOSTICS:
            errs.append(f"{name}: energy_diagnostic must be one of "
                        f"{ENERGY_DIAGNOSTICS}")
        deck = b.get("deck")
        if not (isinstance(deck, dict) and type(deck.get("n_steps")) is int
                and deck["n_steps"] >= 2
                and isinstance(deck.get("dt"), (int, float))
                and math.isfinite(deck["dt"]) and deck["dt"] > 0):
            errs.append(f"{name}: budget needs deck {{n_steps >= 2, dt > 0}} "
                        f"(a 1-step run never reaches the all-fields "
                        f"liveness check)")
        elif kind == "target":
            fam = name.split("_", 1)[0]
            n_min, t_min = TARGET_MIN_DECK.get(fam, (None, None))
            if n_min is None:
                errs.append(f"{name}: no reviewed TARGET_MIN_DECK for "
                            f"family {fam!r}")
            elif deck["n_steps"] < n_min or \
                    deck["n_steps"] * deck["dt"] < t_min:
                errs.append(f"{name}: target deck {deck['n_steps']} x "
                            f"{deck['dt']} s is shorter than the reviewed "
                            f"minimum ({n_min} steps, {t_min} s)")
        for q in ("mass", "energy"):
            v = b.get(f"{q}_rel_max")
            if q == "energy" and b.get("energy_diagnostic") == "none" \
                    and v is None:
                continue                # ungated (a limit may be added)
            if not (isinstance(v, (int, float)) and math.isfinite(v) and v > 0):
                errs.append(f"{name}: {q}_rel_max {v!r} is not a positive "
                            f"finite number")
                continue
            if v > CEILING:
                errs.append(f"{name}: {q}_rel_max {v:.3e} above the "
                            f"{CEILING:g} ceiling")
        if kind == "target":
            if b.get("mass_rel_max", math.inf) > TARGET_MASS_MAX:
                errs.append(f"{name}: target mass budget above "
                            f"{TARGET_MASS_MAX:g}")
            if b.get("energy_rel_max", math.inf) > TARGET_ENERGY_MAX:
                errs.append(f"{name}: target energy budget above "
                            f"{TARGET_ENERGY_MAX:g}")
            ss = b.get("source_sink")
            if not isinstance(ss, str) or not ss.strip():
                errs.append(f"{name}: target energy budget needs a "
                            f"`source_sink` accounting statement")
            if b.get("energy_diagnostic") != "exact":
                errs.append(f"{name}: a target core needs an exact energy "
                            f"diagnostic, not a proxy")
        if kind == "legacy":
            if name not in frozen_legacy:
                errs.append(f"{name}: new legacy entry -- legacy debt is "
                            f"frozen; a new core must be kind='target'")
                continue
            meas = b.get("measured") or {}
            if tuple(frozen_legacy[name][2:4]) != (meas.get("solver"),
                                                   meas.get("variant")):
                errs.append(f"{name}: frozen legacy identity != the budget's "
                            f"measured identity")
            fm, fe = frozen_legacy[name][:2]
            bm, be = b.get("mass_rel_max"), b.get("energy_rel_max")
            raised = not isinstance(bm, (int, float)) or bm > fm
            if fe is None:
                raised = raised or not (be is None or isinstance(be, (int, float)))
            else:
                raised = raised or not isinstance(be, (int, float)) or be > fe
            if raised:
                errs.append(f"{name}: legacy limit raised above the frozen "
                            f"({fm!r}, {fe!r}); legacy limits may only "
                            f"decrease")
    return errs


def _has_nonfinite(artifacts: dict) -> bool:
    """Any non-finite allowance in an artifact schema (npz ``nbad`` or a
    CSV column's non-finite rows)."""
    for name, sch in artifacts.items():
        if name.endswith(".npz"):
            if any(v[1] for v in sch.values()):
                return True
        elif any(sch.get("nonfinite", {}).values()):
            return True
    return False


def check_ratchet(base: dict, head: dict, what: str,
                  reviewed_new_cases: dict | None = None) -> list[str]:
    """Nothing loosens against the protected base branch: every numeric
    ``*max*`` leaf of ``head`` <= the same leaf in ``base``, and no base key
    (probe / grid / case / budget) disappears.  New keys are allowed (they
    are checked by the policy tests).  ``measured`` sub-trees are records,
    not limits, and are skipped."""
    errs: list[str] = []

    def waivers(b, h, path):
        if not isinstance(h, dict):
            errs.append(f"{what}{path}: malformed range waivers")
            return
        for k in sorted(set(h) - set(b)):
            errs.append(f"{what}{path}/{k}: new range waiver")
        for k in sorted(set(b) & set(h)):
            bw, hw = b[k], h[k]
            if hw.get("bounds") != bw["bounds"] or not (
                    hw.get("min", -math.inf) >= bw["min"]
                    and hw.get("max", math.inf) <= bw["max"]
                    and hw.get("frac", math.inf) <= bw["frac"]):
                errs.append(f"{what}{path}/{k}: waiver widened {bw} -> {hw}")

    def artifacts(b, h, path):
        if not isinstance(h, dict):
            errs.append(f"{what}{path}: malformed artifact schemas")
            return
        for name, bs in b.items():
            hs = h.get(name)
            if hs is None:
                errs.append(f"{what}{path}/{name}: artifact no longer required")
            elif name.endswith(".npz"):
                if set(hs) != set(bs):
                    errs.append(f"{what}{path}/{name}: array set changed")
                for arr, (shape, nbad, dtype, sha) in bs.items():
                    if arr not in hs:
                        continue
                    hshape, hbad, hdtype, hsha = hs[arr]
                    if hshape != shape or hdtype != dtype or hbad > nbad \
                            or (hbad and hsha != sha):
                        errs.append(f"{what}{path}/{name}/{arr}: schema "
                                    f"loosened {bs[arr]} -> {hs[arr]}")
            else:
                if hs.get("columns") != bs["columns"] or \
                        hs.get("rows") != bs["rows"] or \
                        hs.get("ragged_rows", 0) > bs.get("ragged_rows", 0):
                    errs.append(f"{what}{path}/{name}: columns/rows changed")
                for c, rows in hs.get("nonfinite", {}).items():
                    if set(rows) - set(bs["nonfinite"].get(c, [])):
                        errs.append(f"{what}{path}/{name}: column {c} "
                                    f"non-finite allowance raised")

    def walk(b, h, path):
        if path.endswith("/range_waivers") and isinstance(b, dict):
            return waivers(b, h, path)
        if path.endswith("/artifacts") and isinstance(b, dict):
            return artifacts(b, h, path)
        if path.endswith(("/identity", "/snapshot_checks")) or \
                path.endswith("/x0"):
            if h != b:
                errs.append(f"{what}{path}: frozen {path.rsplit('/', 1)[-1]} "
                            f"changed")
            return
        if isinstance(b, dict):
            if not isinstance(h, dict):
                errs.append(f"{what}{path}: was a mapping, now {type(h).__name__}")
                return
            if path.startswith("/grids/") and path.endswith("/cases"):
                # a case that gains its FIRST conservation budget (new case,
                # SKIP -> PASS, no_conservation -> budget) set that limit
                # from the run that must pass it: it needs a reviewed entry
                # (limits, minimum samples, non-finite approval)
                grid = path.split("/")[2]
                rev = reviewed_new_cases or {}
                for k in sorted(h):
                    hc = h[k] or {}
                    cons = hc.get("conservation")
                    if not cons or (b.get(k) or {}).get("conservation"):
                        continue
                    lim = rev.get(f"{grid}:{k}")
                    if lim is None:
                        errs.append(f"{what}{path}/{k}: first conservation "
                                    f"budget has no reviewed entry in "
                                    f"FROZEN_NEW_CASE_LIMITS")
                        continue
                    for q in ("mass", "energy"):
                        hm = (cons.get(q) or {}).get("max")
                        if not isinstance(hm, (int, float)) or \
                                hm > lim.get(q, -math.inf):
                            errs.append(f"{what}{path}/{k}: {q} limit {hm!r} "
                                        f"exceeds the reviewed limit")
                    for q in ("mass", "energy"):
                        if (cons.get(q) or {}).get("mode") != \
                                (lim.get("mode") or {}).get(q):
                            errs.append(f"{what}{path}/{k}: {q} drift mode "
                                        f"differs from the reviewed mode")
                    ts = cons.get("times_days") or [0.0]
                    span = (ts[-1] - ts[0]) if isinstance(ts, list) and \
                        all(isinstance(t, (int, float)) for t in ts) else 0.0
                    if span < lim.get("min_days", math.inf):
                        errs.append(f"{what}{path}/{k}: sampled span (model "
                                    f"time) shorter than the reviewed "
                                    f"minimum")
                    if cons.get("n_samples_baseline", 0) < \
                            lim.get("min_samples", math.inf):
                        errs.append(f"{what}{path}/{k}: run shorter than the "
                                    f"reviewed minimum schedule")
                    if not lim.get("nonfinite_ok") and \
                            _has_nonfinite(hc.get("artifacts") or {}):
                        errs.append(f"{what}{path}/{k}: baseline non-finite "
                                    f"artifact values need explicit approval")
            if path == "/probes":
                for k in sorted(set(h) - set(b)):
                    if (h[k] or {}).get("kind") == "legacy":
                        errs.append(f"{what}/probes/{k}: a NEW probe cannot be "
                                    f"legacy (kind='target')")
            for k in h:
                if k == "allowed_skip" and k not in b:
                    errs.append(f"{what}{path}/{k}: new SKIP allowance "
                                f"(relaxation)")
                if k == "range_waivers" and k not in b:
                    errs.append(f"{what}{path}/{k}: new range waivers")
            for k, bv in b.items():
                if k == "measured":
                    # a LEGACY allowance stays bound to the solver/variant it
                    # was granted to (a replaced core must become target)
                    if h.get("kind") == "legacy":
                        for f in ("solver", "variant"):
                            if (h.get("measured") or {}).get(f) != bv.get(f):
                                errs.append(f"{what}{path}/measured/{f}: "
                                            f"legacy identity changed")
                    continue
                if k not in h:
                    if k == "allowed_skip" and h.get("artifacts"):
                        continue        # SKIP -> registered PASS: tightening
                    if k == "range_waivers":
                        continue        # waivers dropped: tightening
                    if k == "no_conservation" and "conservation" in h:
                        continue        # exception -> real budget
                    errs.append(f"{what}{path}/{k}: removed (relaxation)")
                    continue
                walk(bv, h[k], f"{path}/{k}")
        elif (b is None or isinstance(b, (int, float))) \
                and not isinstance(b, bool) and "max" in path.rsplit("/", 1)[-1]:
            if b is None:
                pass                    # an ungated limit may become gated
            elif not (isinstance(h, (int, float)) and h <= b):
                errs.append(f"{what}{path}: {b!r} -> {h!r} (raised)")
        elif path.endswith("/energy_diagnostic"):
            rank = {"none": 0, "proxy": 1, "content": 1, "exact": 2}
            if rank.get(h, -1) < rank.get(b, 0):
                errs.append(f"{what}{path}: {b!r} -> {h!r} (weaker)")
        elif path.endswith("/kind"):
            if b == "target" and h != "target":
                errs.append(f"{what}{path}: target -> {h!r} (weaker)")
        elif isinstance(b, list) and path.endswith("/deck/energy0") and h != b:
            errs.append(f"{what}{path}: changed deck")
        elif path.endswith(("/deck/n_steps", "/deck/dt", "/deck/mass0",
                            "/t_end_days",
                            "/n_samples_baseline")) and h != b:
            errs.append(f"{what}{path}: {b!r} -> {h!r} (changed schedule)")
        elif isinstance(b, list) and path.endswith("/times_days") and h != b:
            errs.append(f"{what}{path}: changed schedule")
        elif isinstance(b, str) and path.rsplit("/", 1)[-1] in (
                "mode", "skip_note", "resolution") and h != b:
            errs.append(f"{what}{path}: {b!r} -> {h!r} (changed contract)")
    walk(base, head, "")
    return errs
