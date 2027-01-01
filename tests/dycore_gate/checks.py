"""Pure checker functions of the dycore acceptance gate.

Kept free of the real packages so the planted-failure tests can drive them
with synthetic inputs (no monkeypatching of the model code).
"""
from __future__ import annotations

import importlib
import math
import pkgutil
import re

import numpy as np

from tests.dycore_gate.registry import (
    EXEMPT,
    EXEMPT_CATEGORIES,
    GATED,
    MOIST_SCOPE_EXEMPT,
    RETIRED,
    Entry,
)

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
    raw_limit = budget.get("energy_raw_rel_max")
    if raw_limit is not None and not (
            math.isfinite(result.energy_raw_rel_max) and
            result.energy_raw_rel_max <= raw_limit):
        errs.append(f"{name}: raw energy drift {result.energy_raw_rel_max:.3e} "
                    f"> budget {raw_limit:.3e}")
    # separately bounded energy components (order of the deck's energy0)
    comp = budget.get("energy_component_rel_max")
    if comp is not None:
        got = list(getattr(result, "energy_component_rel_max", []) or [])
        if len(got) != len(comp):
            errs.append(f"{name}: {len(got)} energy components measured, the "
                        f"budget bounds {len(comp)}")
        else:
            for j, (v, lim) in enumerate(zip(got, comp)):
                if not (math.isfinite(v) and v <= lim):
                    errs.append(f"{name}: max energy drift of component {j} "
                                f"{v:.3e} > its budget {lim:.3e}")
    return errs


#: reviewed minimum deck for a NEW target probe, per probe family (the
#: name prefix): at least ``n_steps`` steps covering ``duration`` model
#: seconds, so a candidate cannot qualify on a shortened, negligible run
TARGET_MIN_DECK = {
    "sw": (20, 6000.0), "pe": (20, 6000.0), "nh": (20, 600.0),
    "ocean": (20, 12000.0),
}


def check_budget_table(budgets: dict, frozen_legacy: dict,
                       probes: set[str],
                       frozen_pending: dict | None = None) -> list[str]:
    """Budget-policy failures: kinds, ceiling, targets, the legacy freeze.

    ``frozen_pending[probe] = (mass_rel_max, energy_rel_max, solver,
    variant)``: the reviewed PENDING-IMPROVEMENT targets
    (``pending_improvement: true``; a user decision per core): a new core
    whose scheme cannot reach the target (documented attribution in
    ``source_sink``).  Such an entry is exempt from the target values and
    the exact-diagnostic rule only while listed here, and its limits may
    only decrease (below the ceiling as every budget)."""
    frozen_pending = frozen_pending or {}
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
        pending = kind == "target" and b.get("pending_improvement") is True
        if "pending_improvement" in b and not pending:
            errs.append(f"{name}: pending_improvement only as `true` on a "
                        f"target budget")
        if pending:
            frz = frozen_pending.get(name)
            meas = b.get("measured") or {}
            if frz is None:
                errs.append(f"{name}: new pending-improvement target -- the "
                            f"list is frozen (a reviewed user decision per "
                            f"core)")
            elif tuple(frz[2:4]) != (meas.get("solver"), meas.get("variant")):
                errs.append(f"{name}: frozen pending-improvement identity != "
                            f"the budget's measured identity")
            elif not (isinstance(b.get("mass_rel_max"), (int, float))
                      and b["mass_rel_max"] <= frz[0]
                      and isinstance(b.get("energy_rel_max"), (int, float))
                      and b["energy_rel_max"] <= frz[1]):
                errs.append(f"{name}: pending-improvement limit raised above "
                            f"the frozen ({frz[0]!r}, {frz[1]!r}); it may "
                            f"only decrease")
            if frz is not None:
                errs += _component_failures(name, frz, b, "pending-improvement")
            ss = b.get("source_sink")
            if not isinstance(ss, str) or not ss.strip():
                errs.append(f"{name}: a pending-improvement target needs a "
                            f"`source_sink` attribution statement")
        elif kind == "target":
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
            errs += _component_failures(name, frozen_legacy[name], b,
                                        "legacy")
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


def _component_failures(name: str, frz: tuple, b: dict,
                        label: str) -> list[str]:
    """A frozen entry's optional 5th element bounds the budget's
    ``energy_component_rel_max`` (same length, each at or under); without
    it the budget may carry none."""
    fc = frz[4] if len(frz) > 4 else None
    bc = b.get("energy_component_rel_max")
    if fc is not None and not (
            isinstance(bc, list) and len(bc) == len(fc)
            and all(isinstance(x, (int, float)) and x <= y
                    for x, y in zip(bc, fc))):
        return [f"{name}: {label} energy component limits {bc!r} missing "
                f"or raised above the frozen {list(fc)}"]
    if fc is None and bc is not None:
        return [f"{name}: energy component limits without a frozen entry"]
    return []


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


#: the energy leaves an upgrade to the exact diagnostic re-freezes
_UPGRADE_KEYS = ("energy_rel_max", "energy_component_rel_max")


def _energy_upgrade_failures(base: dict, head: dict, what: str,
                             upgrades: dict) -> tuple[dict, list[str]]:
    """Admit the REVIEWED energy-diagnostic upgrades: a probe whose base
    ``energy_diagnostic`` is ``proxy`` / ``content`` / ``none`` and whose head
    is ``exact`` measures a different quantity, so its energy limits and deck
    ``energy0`` are not comparable to the base's.  For a probe listed in
    ``upgrades[probe] = {"base": {...}, "schedule": {...}, "identity":
    [...], "mass0": {"base": m, "head": m'}, "energy0": [...],
    "energy_rel_max": x, "energy_component_rel_max": [...] | None}`` (the
    code-owner-reviewed re-freeze; ``base`` = the reviewed source energy
    fields, which the base must carry exactly), the head must carry
    exactly that ``energy0`` (bitwise) and limits at or under the
    reviewed ones; the base's energy leaves are then
    replaced by the head's before the ordinary walk, so every OTHER leaf
    still ratchets.  An unlisted upgrade, a downgrade, or any other change
    keeps the ordinary rules.  Returns (patched base, failures)."""
    errs: list[str] = []
    bp, hp = (base or {}).get("probes"), (head or {}).get("probes")
    if not (isinstance(bp, dict) and isinstance(hp, dict) and upgrades):
        return base, errs
    out = dict(base)
    out["probes"] = dict(bp)
    for name, rev in upgrades.items():
        b, h = bp.get(name), hp.get(name)
        if not (isinstance(b, dict) and isinstance(h, dict)):
            continue
        if not (b.get("energy_diagnostic") in ("proxy", "content", "none")
                and h.get("energy_diagnostic") == "exact"):
            continue
        where = f"{what}/probes/{name}"
        # bound to the reviewed SOURCE: the base's energy fields must be the
        # ones the review saw (a base tightened since is not waived)
        src = rev.get("base") or {}
        got = {"energy_diagnostic": b.get("energy_diagnostic"),
               "energy_rel_max": b.get("energy_rel_max"),
               "energy_component_rel_max": b.get("energy_component_rel_max"),
               "energy0": (b.get("deck") or {}).get("energy0")}
        if got != {k: src.get(k) for k in got}:
            errs.append(f"{where}: energy-diagnostic upgrade base energy "
                        f"fields {got!r} are not the reviewed source")
            continue
        # ... and to the reviewed schedule (both sides) and the head identity
        # the new limits were calibrated on
        sched = rev.get("schedule") or {}
        ident = list(rev.get("identity") or [])
        rm = rev.get("mass0") or {}
        hm = h.get("measured") or {}
        if not sched or any(
                (x.get("deck") or {}).get(k) != sched.get(k)
                for x in (b, h) for k in ("n_steps", "dt")) or \
                [hm.get("solver"), hm.get("variant")] != ident:
            errs.append(f"{where}: energy-diagnostic upgrade schedule or "
                        f"identity is not the reviewed {sched!r} {ident!r}")
            continue
        # ... and to the reviewed initial mass of both decks (exact)
        if not ("base" in rm and "head" in rm) or \
                (b.get("deck") or {}).get("mass0") != rm["base"] or \
                (h.get("deck") or {}).get("mass0") != rm["head"]:
            errs.append(f"{where}: energy-diagnostic upgrade deck mass0 is "
                        f"not the reviewed {rm!r}")
            continue
        e0 = (h.get("deck") or {}).get("energy0")
        want = rev.get("energy0") or []
        if not (isinstance(e0, list) and len(e0) == len(want) and all(
                isinstance(x, (int, float)) and x == y
                for x, y in zip(e0, want))):
            errs.append(f"{where}: energy-diagnostic upgrade energy0 {e0!r} "
                        f"is not the reviewed {want!r}")
            continue
        lim = h.get("energy_rel_max")
        if not (isinstance(lim, (int, float)) and not isinstance(lim, bool)
                and lim <= rev["energy_rel_max"]):
            errs.append(f"{where}: energy-diagnostic upgrade limit {lim!r} "
                        f"above the reviewed {rev['energy_rel_max']!r}")
            continue
        rc, hc = rev.get("energy_component_rel_max"), \
            h.get("energy_component_rel_max")
        if rc is not None and not (
                isinstance(hc, list) and len(hc) == len(rc) and all(
                    isinstance(x, (int, float)) and not isinstance(x, bool)
                    and x <= y for x, y in zip(hc, rc))):
            errs.append(f"{where}: energy-diagnostic upgrade component "
                        f"limits {hc!r} above the reviewed {rc!r}")
            continue
        # a content base's components (heat, salt) are RETAINED by the
        # exact energy as its components after the first: the base's
        # scalar and per-component limits still bind them, and their
        # initial integrals (energy0 fingerprints) must be the base's
        # (a content upgrade MUST review its components: without them the
        # old scalar heat/salt cap could not bind the retained quantities)
        if b.get("energy_diagnostic") == "content" and rc is None:
            errs.append(f"{where}: a content -> exact upgrade needs reviewed "
                        f"component limits")
            continue
        if b.get("energy_diagnostic") == "content":
            bl = b.get("energy_rel_max")
            bc = b.get("energy_component_rel_max")
            be0 = (b.get("deck") or {}).get("energy0")
            ret = hc[1:] if isinstance(hc, list) else None
            caps = [bl] * len(ret or []) if bc is None else bc
            if not (isinstance(ret, list) and isinstance(bl, (int, float))
                    and len(ret) == len(caps) and all(
                        isinstance(x, (int, float)) and x <= bl and x <= c
                        for x, c in zip(ret, caps))):
                errs.append(f"{where}: energy-diagnostic upgrade retained "
                            f"content component limits {ret!r} above the "
                            f"base content limits ({bl!r}, {bc!r})")
                continue
            # rel 1e-12: the retained integrals agree to summation-order
            # round-off, any real change of the deck moves them far more
            if not (isinstance(be0, list) and len(be0) == len(e0) - 1
                    and all(math.isclose(x, y, rel_tol=1e-12)
                            for x, y in zip(e0[1:], be0))):
                errs.append(f"{where}: energy-diagnostic upgrade retained "
                            f"content energy0 {e0[1:]!r} is not the base's "
                            f"{be0!r}")
                continue
        nb = dict(b)
        for k in _UPGRADE_KEYS:
            if k == "energy_component_rel_max" and rc is None:
                continue        # unreviewed components keep ratcheting
            if k in h:
                nb[k] = h[k]
            else:
                nb.pop(k, None)
        nb["energy_diagnostic"] = h["energy_diagnostic"]
        nb["deck"] = dict(b.get("deck") or {}, energy0=list(e0))
        out["probes"][name] = nb
    return out, errs


def check_ratchet(base: dict, head: dict, what: str,
                  reviewed_new_cases: dict | None = None,
                  reviewed_rebinds: dict | None = None,
                  reviewed_energy_upgrades: dict | None = None) -> list[str]:
    """Nothing loosens against the protected base branch: every numeric
    ``*max*`` leaf of ``head`` <= the same leaf in ``base``, and no base key
    (probe / grid / case / budget) disappears.  New keys are allowed (they
    are checked by the policy tests).  ``measured`` sub-trees are records,
    not limits, and are skipped.  ``reviewed_energy_upgrades`` admits the
    reviewed proxy/content -> exact energy re-freezes
    (:func:`_energy_upgrade_failures`)."""
    base, errs = _energy_upgrade_failures(base, head, what,
                                          reviewed_energy_upgrades or {})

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
                columns_path = path + "/" + name + "/columns"
                pair = (reviewed_rebinds or {}).get(columns_path)
                rebound_columns = (
                    columns_path == "/grids/icosahedral/cases/"
                    "nonhydrostatic/legoesm_mountain_gap/height/artifacts/"
                    "mean_timeseries.csv/columns"
                    and pair is not None
                    and tuple(pair) == (bs["columns"], hs.get("columns")))
                if (hs.get("columns") != bs["columns"] and not rebound_columns) or \
                        hs.get("rows") != bs["rows"] or \
                        hs.get("ragged_rows", 0) > bs.get("ragged_rows", 0):
                    errs.append(f"{what}{path}/{name}: columns/rows changed")
                for c, rows in hs.get("nonfinite", {}).items():
                    if set(rows) - set(bs["nonfinite"].get(c, [])):
                        errs.append(f"{what}{path}/{name}: column {c} "
                                    f"non-finite allowance raised")

    def walk(b, h, path):
        # The authorized TC2 theta statistic is re-frozen as a change
        # detector. Only this exact reviewed contract transition is admitted.
        if path == ("/grids/icosahedral/cases/nonhydrostatic/legoesm_mountain_gap/"
                    "height/conservation/energy"):
            pair = (reviewed_rebinds or {}).get(path)
            if pair is not None and tuple(pair) == (b, h):
                return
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
            if path == "/grids":
                # a NEW grid: its cases' first budgets need the same
                # reviewed entries as a new case on an existing grid
                for g in sorted(set(h) - set(b)):
                    walk({"cases": {}}, h[g], f"{path}/{g}")
            if path.startswith("/probes/") and path.count("/") == 2 and \
                    "pending_improvement" in h and \
                    "pending_improvement" not in b:
                errs.append(f"{what}{path}/pending_improvement: (re)introduced "
                            f"on an existing probe (relaxation)")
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
                    # ``reviewed_rebinds[probe] = (old, new)`` admits ONE
                    # reviewed variant re-bind (same solver, base variant ==
                    # old, head variant == new); anything else still fails
                    pending_target = (h.get("kind") == "target"
                                      and "pending_improvement" in h)
                    if h.get("kind") == "legacy" or pending_target:
                        rb = (reviewed_rebinds or {}).get(
                            path.rsplit("/", 1)[-1])
                        hm = h.get("measured") or {}
                        for f in ("solver", "variant"):
                            if hm.get(f) == bv.get(f):
                                continue
                            if f == "variant" and rb is not None and \
                                    tuple(rb) == (bv.get(f), hm.get(f)):
                                continue
                            debt = "pending target" if pending_target else "legacy"
                            errs.append(f"{what}{path}/measured/{f}: "
                                        f"{debt} identity changed")
                    continue
                if k not in h:
                    if k == "pending_improvement" and \
                            path.startswith("/probes/"):
                        continue        # pending -> plain target: tightening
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
        elif isinstance(b, list) and path.endswith(
                "/energy_component_rel_max"):
            # per-component limits ratchet ELEMENT-WISE (the scalar rule
            # above only sees numbers): same length, no component raised
            if not (isinstance(h, list) and len(h) == len(b) and all(
                    isinstance(y, (int, float)) and not isinstance(y, bool)
                    and y <= x for x, y in zip(b, h))):
                errs.append(f"{what}{path}: {b!r} -> {h!r} (raised or "
                            f"reshaped)")
        elif path.endswith("/energy_diagnostic"):
            # bound to the reviewed kind: only an upgrade to "exact" (or
            # from "none" to a gated kind) is a tightening; a same-rank swap
            # (proxy <-> content) changes what is measured
            rank = {"none": 0, "proxy": 1, "content": 1, "exact": 2}
            if h != b and not (rank.get(h, -1) > rank.get(b, 3)):
                errs.append(f"{what}{path}: {b!r} -> {h!r} (weaker or "
                            f"another kind)")
        elif path.endswith("/kind"):
            if b == "target" and h != "target":
                errs.append(f"{what}{path}: target -> {h!r} (weaker)")
        elif isinstance(b, list) and path.endswith("/deck/energy0") and h != b:
            errs.append(f"{what}{path}: changed deck")
        elif path.endswith("/deck/mass0") and h != b:
            # a reviewed re-bind (``reviewed_rebinds[path] = (old, new)``,
            # exact) admits ONE initial-mass change made by the core's own
            # initializer on main; anything else still fails
            pair = (reviewed_rebinds or {}).get(path)
            if pair is None or tuple(pair) != (b, h):
                errs.append(f"{what}{path}: {b!r} -> {h!r} (changed "
                            f"schedule)")
        elif path.endswith(("/deck/n_steps", "/deck/dt",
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


# ---------------------------------------------------------------------------
# STRICT moist-buoyancy rule (docs/dycore_acceptance.md, Tier 1)
# ---------------------------------------------------------------------------

#: leg kinds every in-scope probe must measure: ``vapour``, one
#: ``condensate:<species>`` leg per production condensate species (every
#: in-scope core carries condensate in a production lane, so loading is
#: required), ``mixed`` (vapour and condensate together)
MOIST_LEG_KINDS = ("vapour", "condensate", "mixed")
#: the moist response's projection on the dry-equivalent (density-
#: temperature) response must lie in [MOIST_RATIO_LO, MOIST_RATIO_HI] and
#: their cosine be >= MOIST_COS_MIN, per gated response field.  A passive
#: core reads ratio 0, a sign error -1, R_v/R_d in place of 1/eps - 1 2.65.
MOIST_RATIO_LO = 0.9
MOIST_RATIO_HI = 1.1
MOIST_COS_MIN = 0.98
MOIST_TRACKING_BRANCH = "work/moist-buoyancy"
#: a held-open non-passive leg must keep its recorded ratio AND cosine to
#: this (a perpendicular spurious response moves the cosine)
MOIST_HELD_TOL = 0.02
#: a held-open dry_bitwise mismatch may not grow beyond this factor of its
#: recorded [max, rms] |diff| (nor appear in a new field); tier 1 runs on
#: CPU, where the step is deterministic
MOIST_HELD_DRY_FACTOR = 2.0


def moist_probe_owner(registry: dict[str, Entry], probe: str):
    """(registry key, variant prefix) of the entry listing moist ``probe``."""
    owners = [(k, v) for k, e in registry.items() if e.status == GATED
              for v, names in e.moist.items() if probe in names]
    if len(owners) != 1:
        raise KeyError(f"moist probe {probe!r} is listed by {len(owners)} "
                       f"entries")
    return owners[0]


def check_moist_legs(name: str, legs) -> list[str]:
    """A probe's legs: vapour, mixed and >= 1 ``condensate:<species>``."""
    legs = set(legs)
    kinds = {leg.split(":", 1)[0] for leg in legs}
    errs = []
    if kinds != set(MOIST_LEG_KINDS) or not {"vapour", "mixed"} <= legs or \
            any(leg.startswith("condensate") and not leg.startswith(
                "condensate:") for leg in legs):
        errs.append(f"{name}: legs {sorted(legs)} must be vapour, mixed and "
                    f"one condensate:<species> per production species")
    return errs


def _held_sig_ok(v) -> bool:
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return v == 0.0
    return (isinstance(v, dict) and bool(v) and all(
        isinstance(rc, (list, tuple)) and len(rc) == 6 and all(
            isinstance(x, (int, float)) and math.isfinite(x) for x in rc)
        for rc in v.values()))


def check_moist_coverage(registry: dict[str, Entry], moist_probes: set,
                         pending: dict, probe_legs: dict) -> list[str]:
    """Every GATED core is in the moist rule's scope (a moist probe per
    conservation-probe variant) or excluded by a MOIST_SCOPE_EXEMPT
    category; MOIST_PENDING names only real in-scope probes and legs, each
    held leg with its failure signature."""
    errs = []
    for key, e in registry.items():
        if e.status != GATED:
            if e.moist or e.moist_exempt is not None:
                errs.append(f"{key}: {e.status} entry carries moist fields")
            continue
        if e.moist_exempt is not None:
            if e.moist_exempt not in MOIST_SCOPE_EXEMPT:
                errs.append(f"{key}: moist exemption {e.moist_exempt!r} is "
                            f"not one of {sorted(MOIST_SCOPE_EXEMPT)}")
            if e.moist:
                errs.append(f"{key}: moist-exempt entry lists moist probes")
            if e.moist_exempt == "ocean" and not key.startswith(
                    "legoesm.ocean."):
                errs.append(f"{key}: 'ocean' moist exemption outside "
                            f"legoesm.ocean")
            if e.moist_exempt == "no_thermodynamics" and not all(
                    p.startswith("sw_") for names in e.probes.values()
                    for p in names):
                errs.append(f"{key}: 'no_thermodynamics' moist exemption "
                            f"on a core probed as more than shallow water")
            continue
        if not e.moist:
            errs.append(f"{key}: in-scope atmosphere core without a "
                        f"moist-buoyancy probe (STRICT rule: add one to "
                        f"scripts/matrix/moist_buoyancy_probes.py)")
            continue
        if set(e.moist) != set(e.probes):
            errs.append(f"{key}: moist probe variants {sorted(e.moist)} != "
                        f"conservation probe variants {sorted(e.probes)}")
        for v, names in e.moist.items():
            if not names:
                errs.append(f"{key}: variant {v!r} has no moist probe")
            for p in names:
                if p not in moist_probes:
                    errs.append(f"{key}: unknown moist probe {p!r}")
    for p, legs in probe_legs.items():
        errs += check_moist_legs(p, legs)
    views = []
    for p, item in pending.items():
        views.append((p, item))
        if item.get("driver_route") is not None:
            views.append((f"{p} (driver route)", route_pending(item)))
    for p, item in views:
        try:
            moist_probe_owner(registry, p.split(" ")[0])
        except KeyError as exc:
            errs.append(f"MOIST_PENDING {p}: {exc}")
        legs = set(probe_legs.get(p.split(" ")[0], ()))
        classes = list(item.get("fails", []))
        # a direct entry may hold no class of its own only while it holds a
        # driver-route class or a driver-state gap (the probe then runs as
        # a plain pass)
        direct_empty_ok = " " not in p and bool(
            (item.get("driver_route") or {}).get("fails")
            or item.get("driver_state"))
        if (not classes and not direct_empty_ok) or \
                set(classes) - legs - {"dry_bitwise"}:
            errs.append(f"MOIST_PENDING {p}: fails {classes!r} must be a "
                        f"non-empty subset of its legs {sorted(legs)} and "
                        f"'dry_bitwise'")
        ds = item.get("driver_state")
        if ds is not None and not (isinstance(ds, dict) and str(
                ds.get("reason", "")).strip() and set(ds) == {"reason"}):
            errs.append(f"MOIST_PENDING {p}: driver_state {ds!r} must be "
                        f"{{'reason': <text>}}")
        held_legs = set(classes) & legs
        hr = item.get("held_ratio", {})
        if not isinstance(hr, dict) or set(hr) != held_legs or not all(
                _held_sig_ok(v) for v in hr.values()):
            errs.append(f"MOIST_PENDING {p}: held_ratio {hr!r} must give, "
                        f"for exactly the held legs {sorted(held_legs)}, "
                        f"0.0 (passive) or {{field: [ratio, cos, ratio2, cos2, "
                        f"ratio_t, cos_t]}}")
        hd = item.get("held_dry")
        if ("dry_bitwise" in classes) != (hd is not None) or (
                hd is not None and not (isinstance(hd, dict) and hd and all(
                    isinstance(v, (list, tuple)) and len(v) == 2 and all(
                        isinstance(x, (int, float)) and math.isfinite(x)
                        and x > 0 for x in v) for v in hd.values()))):
            errs.append(f"MOIST_PENDING {p}: held_dry {hd!r} must give "
                        f"{{field: [max, rms] > 0}} iff dry_bitwise is held")
        if item.get("branch") != MOIST_TRACKING_BRANCH:
            errs.append(f"MOIST_PENDING {p}: tracking branch must be "
                        f"{MOIST_TRACKING_BRANCH!r}")
        if not str(item.get("reason", "")).strip():
            errs.append(f"MOIST_PENDING {p}: no reason")
    return errs


# Largest measured fp64 q=0-vs-dry differences in round4 CI (Ubuntu,
# Python 3.11); local round4 fp64 was bitwise. Author Codex, Claude and GLM
# vote: only this driver route gets 10x these field/step-specific maxima.
# This bounds route parity; it does not relax any conservation budget.
# Spectral PE (2026-12-26, two equal configurations): the global-mean ln p_s
# the mass fixer sets, one ulp (2.0e-15 of the mass), and the temperature it
# reaches one step later; which step shows it depends on how XLA fuses the sum.
# A number bounds max|diff| and rms alike, a pair one each.
DRIVER_DRY_ROUNDOFF = {
    "moist_pe_mpas": {
        "p_s": 2.9103830456733704e-11,
        "p_s@2": 5.820766091346741e-11,
        "u@2": 4.738570861021611e-15,
    },
    "moist_pe_spectral": {
        "lnps_mean": 7.105427357601002e-15,
        "lnps_mean@2": 7.105427357601002e-15,
        "T_hat@2": (1.6155871338926322e-27, 1.1250897028748757e-28),
    },
}
#: probe -> the solver its bound was measured on
_DRY_ROUNDOFF_SOLVER = {
    "moist_pe_mpas": "primitive_eq_mpas.MPASPrimitiveEquationModel",
    "moist_pe_spectral": "spectral_pe.SpectralPrimitiveEquationModel",
}


def driver_dry_failures(probe, differences) -> list[str]:
    bounds = DRIVER_DRY_ROUNDOFF[probe]
    return [field for field, values in differences.items()
            if field not in bounds or len(values) != 2
            or not all(math.isfinite(v) and 0 <= v <= 10 * b for v, b in
                       zip(values, np.broadcast_to(bounds[field], 2)))]


def check_moist_result(result, registry: dict[str, Entry],
                       fields: dict, *, driver_route: bool = False) -> dict:
    """Failures of one moist-buoyancy probe run, by class: one key per
    frozen leg (``fields``: leg -> gated response fields), plus
    ``dry_bitwise`` and ``probe``.  ``probe`` failures (error, identity,
    fp64, legs/fields, degenerate measurement) are never pending-able."""
    out = {c: [] for c in list(fields) + ["dry_bitwise", "probe"]}
    name = result.name
    out["probe"] += check_moist_legs(name, fields)
    if result.status != "OK":
        out["probe"].append(f"{name}: probe status {result.status}: "
                            f"{result.notes}")
        return out
    if not result.x64:
        out["probe"].append(f"{name}: did not run in fp64")
    try:
        key, variant = moist_probe_owner(registry, name)
    except KeyError as exc:
        out["probe"].append(f"{name}: {exc}")
    else:
        if result.solver != key:
            out["probe"].append(f"{name}: stepped {result.solver}, registry "
                                f"says {key}")
        if not result.variant.startswith(variant):
            out["probe"].append(f"{name}: variant {result.variant!r} is not "
                                f"the registry's {variant!r}")
    if not result.resolvable:
        out["probe"].append(f"{name}: the dry-equivalent response is not "
                            f"resolvable (round-off or non-linear): "
                            f"degenerate probe")
    if set(result.legs) != set(fields):
        out["probe"].append(f"{name}: legs {sorted(result.legs)} != frozen "
                            f"{sorted(fields)}")
    for leg, want in fields.items():
        got = result.legs.get(leg)
        if not got:
            out["probe"].append(f"{name}: leg {leg!r} not measured")
            continue
        if sorted(got) != sorted(want):
            out["probe"].append(f"{name}: {leg} gated fields {sorted(got)} "
                                f"!= frozen {sorted(want)}")
        for f, m in sorted(got.items()):
            r, c = m.get("ratio", math.nan), m.get("cos", math.nan)
            if not (math.isfinite(r) and math.isfinite(c)
                    and MOIST_RATIO_LO <= r <= MOIST_RATIO_HI
                    and c >= MOIST_COS_MIN):
                out[leg].append(
                    f"{name}: {leg} {f}: moist response / density-"
                    f"temperature prediction ratio={r:.4g} cos={c:.4g} "
                    f"(need {MOIST_RATIO_LO}..{MOIST_RATIO_HI}, cos >= "
                    f"{MOIST_COS_MIN}){' -- moisture is PASSIVE' if r == 0 else ''}")
            # the same bound after two steps (the second from the first's
            # output); not measured = a probe failure, never pending-able
            if "ratio2" not in m or "cos2" not in m:
                out["probe"].append(f"{name}: {leg} {f}: no two-step "
                                    f"response measured")
                continue
            r2, c2 = m["ratio2"], m["cos2"]
            if not (math.isfinite(r2) and math.isfinite(c2)
                    and MOIST_RATIO_LO <= r2 <= MOIST_RATIO_HI
                    and c2 >= MOIST_COS_MIN):
                out[leg].append(
                    f"{name}: {leg} {f}: TWO-STEP moist response / "
                    f"prediction ratio={r2:.4g} cos={c2:.4g} (need "
                    f"{MOIST_RATIO_LO}..{MOIST_RATIO_HI}, cos >= "
                    f"{MOIST_COS_MIN})")
            # the second transition itself (a common stall of every branch
            # leaves the cumulative comparison intact; it is caught here and
            # by the transition's resolvability)
            if "ratio_t" not in m or "cos_t" not in m:
                out["probe"].append(f"{name}: {leg} {f}: no second-"
                                    f"transition response measured")
                continue
            if not m.get("transition_resolvable"):
                out["probe"].append(f"{name}: {leg} {f}: the dry-equivalent "
                                    f"SECOND transition is not resolvable "
                                    f"(a stalled second step?)")
            rt, ct = m["ratio_t"], m["cos_t"]
            if not (math.isfinite(rt) and math.isfinite(ct)
                    and MOIST_RATIO_LO <= rt <= MOIST_RATIO_HI
                    and ct >= MOIST_COS_MIN):
                out[leg].append(
                    f"{name}: {leg} {f}: SECOND-TRANSITION moist response / "
                    f"prediction ratio={rt:.4g} cos={ct:.4g} (need "
                    f"{MOIST_RATIO_LO}..{MOIST_RATIO_HI}, cos >= "
                    f"{MOIST_COS_MIN})")
    bounded_route = (driver_route and name in DRIVER_DRY_ROUNDOFF and
                     result.solver == "legoesm.atmosphere.dynamics.gcm."
                     + _DRY_ROUNDOFF_SOLVER[name])
    mismatch_keys = []
    for text in result.dry_mismatch:
        match = re.fullmatch(r"(\w+)( \(second step\))?: max\|diff\|=\S+ rms=\S+",
                             text)
        mismatch_keys.append((match[1] + ("@2" if match[2] else ""))
                             if match else None)
    coherent = (len(mismatch_keys) == len(result.dry_maxdiff) and
                set(mismatch_keys) == set(result.dry_maxdiff))
    if not result.dry_bitwise and (not result.dry_maxdiff or not coherent):
        out["probe"].append("zero-moisture mismatch lacks coherent numeric evidence")
    bounded_ok = (bounded_route and bool(result.dry_maxdiff) and
                  coherent and not driver_dry_failures(
                      name, result.dry_maxdiff))
    if not result.dry_bitwise and not bounded_ok:
        out["dry_bitwise"].append(
            f"{name}: zero moisture is not bit-identical to the dry "
            f"configuration: {list(result.dry_mismatch)}")
    return out


def _ratchet_entry(p: str, b: dict, item: dict) -> list[str]:
    errs = []
    if item.get("driver_state") and not b.get("driver_state"):
        errs.append(f"MOIST_PENDING {p}: new driver_state hold (the list "
                    f"may only shrink)")
    extra = set(item.get("fails", [])) - set(b.get("fails", []))
    if extra:
        errs.append(f"MOIST_PENDING {p}: new failure classes "
                    f"{sorted(extra)} (the list may only shrink)")
    bh = b.get("held_ratio", {})
    for leg, sig in item.get("held_ratio", {}).items():
        if leg in bh and sig != bh[leg]:
            errs.append(f"MOIST_PENDING {p}: held_ratio[{leg!r}] "
                        f"changed {bh[leg]!r} -> {sig!r} (re-baselining "
                        f"a held signature is not a shrink)")
    bd = b.get("held_dry") or {}
    for f, v in (item.get("held_dry") or {}).items():
        old = bd.get(f)
        if old is not None and not isinstance(old, (list, tuple)):
            old = [old, math.inf]       # a max-only base value
        if old is None or any(x > y for x, y in zip(v, old)):
            errs.append(f"MOIST_PENDING {p}: held_dry[{f!r}] {v!r} "
                        f"added or raised over {bd.get(f)!r}")
    return errs


def route_pending(item: dict | None) -> dict | None:
    """The MOIST_PENDING entry the DRIVER-ROUTE probe is held to: the
    direct entry plus its ``driver_route`` additions (extra failure
    classes the production factory config shows, its own signatures)."""
    if item is None:
        return None
    dr = item.get("driver_route") or {}
    out = {k: v for k, v in item.items() if k != "driver_route"}
    out["fails"] = list(dict.fromkeys(list(item.get("fails", []))
                                      + list(dr.get("fails", []))))
    out["held_ratio"] = {**item.get("held_ratio", {}),
                         **dr.get("held_ratio", {})}
    hd = {**(item.get("held_dry") or {}), **(dr.get("held_dry") or {})}
    if hd:
        out["held_dry"] = hd
    return out


def check_moist_pending_ratchet(base: dict, head: dict) -> list[str]:
    """MOIST_PENDING may only SHRINK, for the direct probes AND their
    driver routes: no new probe, no new failure class, no changed
    held_ratio signature of a retained leg, no held_dry value raised or
    added."""
    errs = []
    for p, item in head.items():
        if p not in base:
            errs.append(f"MOIST_PENDING: new entry {p!r} (the list may only "
                        f"shrink)")
            continue
        errs += _ratchet_entry(p, base[p], item)
        errs += [e.replace(f"MOIST_PENDING {p}:",
                           f"MOIST_PENDING {p} (driver route):")
                 for e in _ratchet_entry(p, route_pending(base[p]),
                                         route_pending(item))]
    return errs


def moist_gate_verdict(failures: dict, pending: dict | None, result):
    """``("pass" | "xfail" | "fail", messages)`` of one moist probe.

    Without a MOIST_PENDING entry any failure fails.  With one, ``xfail``
    only when EVERY failure is in a held-open class, every held-open class
    still fails, and each keeps its recorded signature (a held leg its
    ``held_ratio``: 0.0 = passive, else per-field ratio and cosine within
    MOIST_HELD_TOL; a held ``dry_bitwise`` its ``held_dry`` fields, none
    grown beyond MOIST_HELD_DRY_FACTOR).  A probe/identity failure, a
    failure outside the entry or a changed signature fails hard; a
    held-open class that now passes fails with "remove it from
    MOIST_PENDING"; a fully fixed core passes (the caller's
    xfail(strict=True) turns that into an XPASS failure)."""
    held = set((pending or {}).get("fails", []))
    hard = list(failures.get("probe", []))
    for cls, msgs in failures.items():
        if cls != "probe" and msgs and cls not in held:
            hard += msgs
    sig = (pending or {}).get("held_ratio", {})
    for leg in sorted(held - {"dry_bitwise"}):
        if not failures.get(leg):
            continue
        want = sig.get(leg)
        for f, m in sorted(result.legs.get(leg, {}).items()):
            if want == 0.0 and not isinstance(want, dict):
                if m.get("moist_rms") != 0.0 or m.get("moist_rms2") != 0.0:
                    hard.append(f"{result.name}: {leg} {f} is held open as "
                                f"PASSIVE but now responds to moisture "
                                f"wrongly (ratio {m.get('ratio'):.4g}): "
                                f"finish the fix (a held signature may not "
                                f"be re-baselined)")
                continue
            # [ratio, cos] after one step, [ratio2, cos2] after two, and
            # [ratio_t, cos_t] of the second transition: all held
            rc = want.get(f) if isinstance(want, dict) else None
            keys = ("ratio", "cos", "ratio2", "cos2", "ratio_t", "cos_t")
            if rc is None or len(rc) != len(keys) or not all(
                    abs(m.get(k, math.nan) - v) <= MOIST_HELD_TOL
                    for k, v in zip(keys, rc)):
                got = [round(m.get(k, math.nan), 4) for k in keys]
                hard.append(f"{result.name}: {leg} {f} ({dict(zip(keys, got))}) "
                            f"left its held failure signature {rc}: finish "
                            f"the fix (a held signature may not be "
                            f"re-baselined)")
    if "dry_bitwise" in held and failures.get("dry_bitwise"):
        hd = (pending or {}).get("held_dry") or {}
        for f, d in sorted(result.dry_maxdiff.items()):
            h = hd.get(f)
            if h is None or not all(x <= MOIST_HELD_DRY_FACTOR * y
                                    for x, y in zip(d, h)):
                hard.append(f"{result.name}: dry_bitwise {f} [max, rms] "
                            f"|diff| {d} outside its held signature {h}: "
                            f"fix it (MOIST_PENDING may only shrink)")
    if hard:
        return "fail", hard
    if not held:
        return "pass", []
    fixed = sorted(c for c in held if not failures.get(c))
    if fixed and len(fixed) < len(held):
        return "fail", [f"{c} now passes: remove it from this probe's "
                        f"MOIST_PENDING 'fails'" for c in fixed]
    if fixed:
        return "pass", []
    return "xfail", [m for c in sorted(held) for m in failures[c]]


# ---- driver route: the production factory's moist selection ---------------

def _config_fields(cfg) -> dict:
    names = getattr(cfg, "_fields", None)
    if names is None:
        raise TypeError(f"factory product config {type(cfg).__name__} is "
                        f"not a NamedTuple")
    return {n: getattr(cfg, n) for n in names}


def driver_route_selection_failures(row, dry_product, moist_product,
                                    selection: dict) -> list[str]:
    """The factory's MOIST product selects the moist arm: every reviewed
    ``selection`` field holds its reviewed ``(dry value, moist value)`` in
    the dry and moist products, and the two configs differ in NO other
    field (a moist physics choice that flips anything else, or stops
    flipping the switch, fails)."""
    errs = []
    if type(dry_product) is not type(moist_product):
        return [f"{row}: dry and moist factory products differ in class "
                f"({type(dry_product).__name__} vs "
                f"{type(moist_product).__name__})"]
    try:
        d = _config_fields(dry_product.config)
        m = _config_fields(moist_product.config)
    except (AttributeError, TypeError) as exc:
        return [f"{row}: {exc}"]
    for f, (vd, vm) in selection.items():
        if f not in m or f not in d:
            errs.append(f"{row}: product config has no {f!r}")
            continue
        if m[f] != vm:
            errs.append(f"{row}: the factory's moist deck does not select "
                        f"the moist arm ({f}={m[f]!r}, reviewed {vm!r})")
        if d[f] != vd:
            errs.append(f"{row}: the factory's dry deck has {f}={d[f]!r}, "
                        f"reviewed {vd!r}")
    diff = sorted(k for k in set(d) | set(m)
                  if repr(d.get(k)) != repr(m.get(k)))
    extra = [k for k in diff if k not in selection]
    if extra:
        errs.append(f"{row}: the moist selection also changed {extra} "
                    f"(reviewed: only {sorted(selection)})")
    return errs


def driver_route_verdict_failures(route_verdict: str,
                                  direct_pending: dict | None,
                                  msgs: list) -> list[str]:
    """The driver-route probe (the factory's moist AND dry configs on the
    direct probe's deck, every leg, zero-moisture parity against the dry
    factory config) must get the verdict the direct probe is held to:
    ``pass`` for a core not in MOIST_PENDING, ``xfail`` (the same held
    failure signatures) for a pending one."""
    want = "xfail" if (route_pending(direct_pending) or {}).get("fails") \
        else "pass"
    if route_verdict == want:
        return []
    return [f"driver route verdict {route_verdict!r} != the direct probe's "
            f"{want!r}: " + "; ".join(msgs)]
