"""Ratchet: no NEW bare ``constants.L_v`` / ``L_s`` / ``L_f`` in production code.

The latent heats are temperature dependent (Kirchhoff) and live as ONE family in
``legoesm.thermo`` (``latent_heat_vaporization`` / ``latent_heat_sublimation`` /
``latent_heat_fusion`` / ``surface_latent_heat``).  A bare constant at a surface
flux, coupler tile or budget ledger re-derives water from heat with the wrong
value (the 2026-09 coupler defect: ~2 % of evaporation lost at warm SST).

Scheme-INTERNAL thermodynamics of ported parameterizations (CLUBB, Bechtold,
CAM6 convection, Morrison/Thompson/P3, ...) keep their oracle's constant by
decision (user 2026-09-28, choice 5a): each such site carries
``# latent-ok: <scheme> oracle constant``.  Numerical changes deferred to #2973
require exactly ``# latent-ok: deferred #2973`` and count against DEFERRED_BUDGET.
Two more reviewed reasons share the oracle budget's exact per-file counts:
``reference energy definition`` (the budgeted energy is defined with constant L,
so L(T) would open the budget) and ``diagnostic conversion`` (a stored or observed
flux changes units).
Unrecognized tags fail even within a bare budget. Untagged reads count
against LATENT_BUDGET. Oracle reads count against ORACLE_BUDGET. Caps may only
shrink, except source-verified deferred-to-oracle transfers of existing reads
that preserve the combined per-file allowance.
``constants.py`` (definition) and ``thermo.py`` (canonical formulas)
are exempt.  Self-tests prove the detector is non-vacuous.
"""
from __future__ import annotations

import ast
import io
import re
import tokenize

import pytest

from tests import _ratchet_audit as ra
from tests._latent_heat_baseline import (
    DEFERRED_BUDGET, LATENT_BUDGET, ORACLE_BUDGET, ORACLE_REASONS,
)

_NAMES = frozenset({"L_v", "L_s", "L_f"})
# Exact tag with a non-empty reason: ``# latent-ok: <scheme> oracle constant``.
# Neither ``# latent-ok`` (no reason), ``# latent-okay: x`` nor ``# not-latent-ok: x``
# exempt a line.
_EXEMPT_RE = re.compile(r"#\s*latent-ok:\s*(.*)")
_DEFERRED = "deferred #2973"
_EXEMPT_FILES = {
    ra.canonical_source_path("packages/core/legoesm/constants.py"),
    ra.canonical_source_path("packages/core/legoesm/thermo.py"),
    ra.canonical_source_path("tests/test_no_bare_latent_heat.py"),
}


def _latent_tags(src: str, rel: str) -> tuple[set[int], set[int]]:
    """Return exempt and deferred lines, ignoring tag-like text in strings."""
    exempt: set[int] = set()
    deferred: set[int] = set()
    allowed = ORACLE_REASONS.get(rel, set())
    for tok in tokenize.generate_tokens(io.StringIO(src).readline):
        if tok.type != tokenize.COMMENT:
            continue
        match = _EXEMPT_RE.match(tok.string)
        if not match:
            continue
        reason = match.group(1).strip()
        if reason == _DEFERRED:
            deferred.add(tok.start[0])
        elif reason not in allowed:
            raise AssertionError(f"{rel}:{tok.start[0]} invalid latent-ok: {reason}")
        exempt.add(tok.start[0])
    return exempt, deferred


def _is_constants_module(node: ast.AST, aliases: set[str]) -> bool:
    """``constants`` / an alias / a dotted chain ending in ``.constants`` (any
    root: a false positive on an unrelated ``foo.constants.L_v`` is the safe side)."""
    if isinstance(node, ast.Name):
        return node.id in aliases
    return isinstance(node, ast.Attribute) and node.attr == "constants"


def _bare_sites(src: str, exempt: set[int]) -> list[tuple[int, int]]:
    """Sorted ``(line, col)`` of every read of ``L_v``/``L_s``/``L_f`` from the
    constants module: ``constants.L_v``, ``<alias>.L_v``, ``legoesm.constants.L_v``
    and a name bound by ``from legoesm.constants import L_v [as x]``; minus reads
    on lines tagged ``# latent-ok: <reason>``.  Counted per READ, not per line,
    so a second read cannot hide behind a budgeted line.  Raises ``SyntaxError``
    on an unparseable file."""
    tree = ast.parse(src)
    aliases = {"constants"}
    bound: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                if a.name.split(".")[-1] == "constants" and a.asname:
                    aliases.add(a.asname)
        elif isinstance(n, ast.ImportFrom):
            if (n.module or "").split(".")[-1] == "constants":
                for a in n.names:
                    if a.name in _NAMES:
                        bound.add(a.asname or a.name)
                    elif a.name == "*":
                        bound |= _NAMES   # star import: every bare L_v/L_s/L_f read counts
            for a in n.names:
                if a.name == "constants" and a.asname:
                    aliases.add(a.asname)
    sites: set[tuple[int, int]] = set()
    for n in ast.walk(tree):
        if (isinstance(n, ast.Attribute) and n.attr in _NAMES
                and _is_constants_module(n.value, aliases)):
            sites.add((n.lineno, n.col_offset))
        elif isinstance(n, ast.Name) and n.id in bound and isinstance(n.ctx, ast.Load):
            sites.add((n.lineno, n.col_offset))
    return sorted(s for s in sites if s[0] not in exempt)


def bare_latent_heat_sites(src: str, rel: str) -> list[tuple[int, int]]:
    exempt, _ = _latent_tags(src, rel)
    return _bare_sites(src, exempt)


def bare_latent_heat_lines(src: str, rel: str) -> list[int]:
    """Distinct lines of :func:`bare_latent_heat_sites` (for messages/self-tests)."""
    return sorted({ln for ln, _ in bare_latent_heat_sites(src, rel)})


_FILES = [p for p in ra.discover_py_files() if not ra.rel(p).startswith("tests/")]


def test_discovery_sane() -> None:
    ra.assert_discovery_sane(ra.discover_py_files())


def test_no_stale_budget_entries() -> None:
    audited = {ra.rel(p) for p in _FILES if p.resolve() not in _EXEMPT_FILES}
    assert ORACLE_BUDGET.keys() == ORACLE_REASONS.keys()
    missing = (LATENT_BUDGET.keys() | DEFERRED_BUDGET.keys() | ORACLE_REASONS.keys()) - audited
    assert not missing, f"Latent budgets name unaudited files: {missing}"


@pytest.mark.parametrize("path", _FILES, ids=ra.rel)
def test_no_new_bare_latent_heat(path) -> None:
    if path.resolve() in _EXEMPT_FILES:
        pytest.skip("definition / canonical / guard file")
    _check_budgets(ra.rel(path), path.read_text())


def _check_budgets(rel: str, src: str) -> None:
    exempt, deferred = _latent_tags(src, rel)
    sites = _bare_sites(src, set())
    oracle = exempt - deferred
    oracle_reads = [site for site in sites if site[0] in oracle]
    assert oracle == {line for line, _ in oracle_reads}, (
        f"{rel}: oracle tag without a latent-heat read")
    cap = ORACLE_BUDGET.get(rel, 0)
    assert len(oracle_reads) == cap, (
        f"{rel}: oracle reads {oracle_reads}, cap {cap}. "
        "Remove new exemptions or lower a stale cap.")
    deferred_reads = [site for site in sites if site[0] in deferred]
    assert deferred == {line for line, _ in deferred_reads}, (
        f"{rel}: deferred #2973 tag without a latent-heat read")
    cap = DEFERRED_BUDGET.get(rel, 0)
    assert len(deferred_reads) == cap, (
        f"{rel}: deferred #2973 reads {deferred_reads}, cap {cap}. "
        "Remove new deferrals or lower a stale cap.")
    hits = [site for site in sites if site[0] not in exempt]
    budget = LATENT_BUDGET.get(rel, 0)
    assert len(hits) <= budget, (
        f"{rel} reads a bare latent-heat constant at {len(hits)} site(s) "
        f"(budget {budget}). Use legoesm.thermo.latent_heat_vaporization / "
        f"latent_heat_sublimation / latent_heat_fusion / surface_latent_heat at "
        f"the temperature of the phase change, or tag a scheme-internal oracle "
        f"constant with ``# latent-ok: <scheme> oracle constant``. Lines: {hits}"
    )


@pytest.mark.parametrize("path", _FILES, ids=ra.rel)
def test_budget_is_tight(path) -> None:
    """A migrated file must also shrink its budget entry (shrink-only ratchet)."""
    rel = ra.rel(path)
    if rel not in LATENT_BUDGET or path.resolve() in _EXEMPT_FILES:
        pytest.skip("no budget entry")
    hits = bare_latent_heat_sites(path.read_text(), rel)
    assert len(hits) == LATENT_BUDGET[rel], (
        f"{rel}: {len(hits)} bare site(s) but LATENT_BUDGET says {LATENT_BUDGET[rel]}; "
        f"lower the entry (keep zero entries)")


def test_detector_flags_each_constant() -> None:
    src = "a = constants.L_v\nb = 2 * constants.L_s\nc = x / constants.L_f\n"
    assert bare_latent_heat_lines(src, "copy.py") == [1, 2, 3]


def test_detector_flags_aliased_module() -> None:
    assert bare_latent_heat_lines("from legoesm import constants as _c\nq = h / _c.L_v\n", "copy.py") == [2]


def test_detector_flags_from_import_of_the_constant_itself() -> None:
    src = "from legoesm.constants import L_v, L_f as LF\nq = h / L_v\nm = e / LF\n"
    assert bare_latent_heat_lines(src, "copy.py") == [2, 3]


def test_detector_flags_dotted_module_chain() -> None:
    assert bare_latent_heat_lines("import legoesm.constants\nq = h / legoesm.constants.L_s\n", "copy.py") == [2]


def test_detector_counts_every_read_on_a_line() -> None:
    assert len(bare_latent_heat_sites("x = constants.L_v + constants.L_f\n", "copy.py")) == 2




def test_detector_ignores_the_canonical_family_and_other_attrs() -> None:
    src = ("from legoesm.thermo import latent_heat_vaporization\n"
           "L = latent_heat_vaporization(T)\ng = constants.g\nx = cfg.L_v\n")
    assert bare_latent_heat_lines(src, "copy.py") == []


def test_inline_exemption_requires_real_comment() -> None:
    assert bare_latent_heat_lines("q = h / constants.L_v  # latent-ok: CAM6 CLUBB oracle constant\n", "scripts/validate/oracle/clubb_glue/build_inputs.py") == []
    assert bare_latent_heat_lines("q = h / constants.L_v; s = \"latent-ok: in a string\"\n", "copy.py") == [1]


@pytest.mark.parametrize("comment", ["# latent-ok", "# latent-okay: x",
                                     "# not-latent-ok: x", "# latent heat of the flux"])
def test_near_miss_tags_do_not_exempt(comment) -> None:
    assert bare_latent_heat_lines(f"q = h / constants.L_v  {comment}\n", "copy.py") == [1]


def test_detector_flags_star_import_reads() -> None:
    assert bare_latent_heat_lines("from legoesm.constants import *\nq = h / L_v\n", "copy.py") == [2]

@pytest.mark.parametrize("tag", ["", "# ordinary", "# latent-ok:", "# latent-ok: deferred", "# latent-ok: deferred #29730",
                                 "# latent-ok: deferred #2974", "# latent-ok: Deferred #2973"])
def test_deferred_requires_exact_issue(tag):
    read = "q = h / constants.L_v"
    expected = "invalid latent-ok" if _EXEMPT_RE.match(tag) else "reads a bare latent-heat"
    with pytest.raises(AssertionError, match=expected):
        _check_budgets("copy.py", f"{read}  {tag}")
    assert bare_latent_heat_lines(f"{read}  # latent-ok: deferred #2973", "copy.py") == []


@pytest.mark.parametrize("copies,cap", [(2, 1), (1, 2)])
def test_deferred_cap_is_tight_in_both_directions(monkeypatch, copies, cap):
    src = "q = h / constants.L_v  # latent-ok: deferred #2973\n" * copies
    monkeypatch.setitem(DEFERRED_BUDGET, "copy.py", cap)
    with pytest.raises(AssertionError, match="deferred #2973 reads"):
        _check_budgets("copy.py", src)


@pytest.mark.parametrize("reason", [
    "", "CAM6 CLUBB oracle constant", "fix later in #2973", "anything",
    "CLUBB oracle constant #2973",
    "CLUBB oracle constant later", "CLUBB oracle constant follow-up", "follow-up",
    "CLUBB oracle constant deferred", "CLUBB oracle constant #42",
])
def test_invalid_reason_fails_even_with_bare_budget(monkeypatch, reason):
    monkeypatch.setitem(LATENT_BUDGET, "copy.py", 1)
    with pytest.raises(AssertionError, match="invalid latent-ok"):
        _check_budgets("copy.py", f"x = constants.L_v  # latent-ok: {reason}")


def test_second_deferred_read_exceeds_cap(monkeypatch):
    monkeypatch.setitem(DEFERRED_BUDGET, "copy.py", 1)
    with pytest.raises(AssertionError, match="deferred #2973"):
        _check_budgets("copy.py", "x = constants.L_v + constants.L_f  # latent-ok: deferred #2973")


def test_stale_deferred_tag_fails():
    with pytest.raises(AssertionError, match="without a latent-heat read"):
        _check_budgets("copy.py", "x = constants.g  # latent-ok: deferred #2973")


@pytest.mark.parametrize("expr", ["constants.L_v + constants.L_f", "constants.g"])
def test_oracle_tag_cannot_hide_extra_reads_or_go_stale(expr):
    rel = "scripts/validate/oracle/clubb_glue/build_inputs.py"
    src = f"x = {expr}  # latent-ok: CAM6 CLUBB oracle constant"
    with pytest.raises(AssertionError, match="oracle"):
        _check_budgets(rel, src)
