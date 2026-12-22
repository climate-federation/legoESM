"""Matrix dispatch guards.

e137cbf996 (#2513) retired the NH cube cases (including their TC2/3
warnings), PE factory flags, SW hyperdiff overrides and cosine-bell
substeps. The remaining cube rows take their settings from FV3 duo.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "matrix"
    / "run_atmosphere_test_matrix.py"
)


def _runner_source() -> str:
    return SCRIPT_PATH.read_text()


def test_sw_w6_wired_for_all_four_grids():
    """iter-24/25 sentinel: SW Williamson 6 (Rossby-Haurwitz wave-4)
    is wired for all 4 grid types in the matrix runner — the
    ``if g in (...):`` gate at the W6 ``matrix.append`` site must
    include ``cubed_sphere`` (iter-24) AND ``latlon`` (iter-25)
    alongside the pre-existing ``icosahedral`` and ``spectral``.
    """
    src = _runner_source()
    # Find the line that gates the W6 grid-type iteration.
    pat = re.search(
        r'if g in \([^)]*\):\s*\n\s*matrix\.append\(\s*TestCase\(\s*\n'
        r'\s*"shallow_water",\s*"williamson6"',
        src,
    )
    assert pat is not None, (
        "Could not locate W6 grid-type gate in matrix runner"
    )
    gate = pat.group(0)
    for grid in ("cubed_sphere", "latlon", "icosahedral", "spectral"):
        assert f'"{grid}"' in gate, (
            f"iter-24/25 regression: W6 grid-type gate no longer "
            f"includes ``{grid}``; that grid will be skipped on W6 "
            f"cross-grid runs."
        )


def test_duo_sw_uses_case6_winds_and_deck_damping():
    adapter = _parse_module(SCRIPT_PATH.with_name("_cube_duo_adapters.py"))
    sw = _find_function_def(adapter, "build_duo_sw")
    assert sw is not None
    case6 = next(node for node in ast.walk(sw) if isinstance(node, ast.If)
                 and ast.unparse(node.test) == "test_num == 6")
    assert "states = case6_six_face_state(ctx)" in map(ast.unparse, case6.body)
    from scripts.matrix._cube_duo_adapters import _SW_DECKS

    assert {case: _SW_DECKS[case]["d4_bg"] for case in (2, 5, 6, 8)} == {
        2: 0.12, 5: 0.12, 6: 0.0, 8: 0.12,
    }
    assert "deck = _SW_DECKS[test_num]" in map(ast.unparse, sw.body)
    from legoesm.core.fv3_native_duo_stepper import SW_CFG_CASE8

    # Zenodo C48 case 8 uses del-6 divergence damping and no vort damping.
    # The matrix overrides only d4_bg for each case, including W6's zero.
    assert (SW_CFG_CASE8["nord"], SW_CFG_CASE8["d2_bg"],
            SW_CFG_CASE8["dddmp"], SW_CFG_CASE8["damp_v"]) == (2, 0.0, 0.0, 0.0)
    assert ("sw_cfg = SWConfig.from_mapping({**SW_CFG_CASE8, 'd4_bg': deck['d4_bg']})"
            in map(ast.unparse, sw.body))
    advance, = (node for node in ast.walk(sw) if isinstance(node, ast.Call)
                and _call_target_name(node) == "advance_duo_outer_step")
    kwargs = {kw.arg: ast.unparse(kw.value) for kw in advance.keywords}
    assert kwargs["sw_cfg"] == "sw_cfg"
    assert kwargs["d_ext"] == "0.0"


def test_duo_hydro_keeps_dissipative_heating_and_rest_initialization():
    from scripts.matrix._cube_duo_adapters import DUO_HYDRO_D_CON

    adapter = _parse_module(SCRIPT_PATH.with_name("_cube_duo_adapters.py"))
    hydro = _find_function_def(adapter, "build_duo_hydro")
    assert hydro is not None
    assert DUO_HYDRO_D_CON == 1.0
    config, = (node for node in ast.walk(hydro) if isinstance(node, ast.Call)
               and _call_target_name(node) == "FV3DuoConfig")
    assert any(kw.arg == "d_con" and ast.unparse(kw.value) == "DUO_HYDRO_D_CON"
               for kw in config.keywords)
    # Pin the actual initializer behind the runner's build_duo_hydro call.
    hs = next(node for node in ast.walk(hydro) if isinstance(node, ast.If)
              and ast.unparse(node.test) == "held_suarez"
              and any(isinstance(stmt, ast.Assign) and ast.unparse(stmt.targets[0]) == "bundle"
                      for stmt in node.body))
    assert "bundle = held_suarez_rest_bundle(model)" in map(ast.unparse, hs.body)


def test_w6_latlon_init_uses_w6_winds_geo():
    """iter-25 sentinel: latlon W6 init in the matrix runner SW
    branch uses ``_w6_winds_geo`` at u-face / v-face coords.

    Whitespace-flexible regex (iter-30): tolerates a reflow /
    reindent of the call site.
    """
    src = _runner_source()
    pat = re.search(
        r"_w6_winds_geo\(\s*_lon_f_full\s*\[\s*None\s*,\s*:\s*\]",
        src,
    )
    assert pat is not None, (
        "iter-25 regression: latlon W6 init no longer evaluates "
        "``_w6_winds_geo`` at u-face coords ``_lon_f_full[None, :]``."
    )


def _parse_module(path: Path) -> ast.Module:
    """Parse a Python source file into an AST module (helper for the
    AST-based source tripwires below).  Keeps the guards robust against
    comment/docstring text that merely *mentions* the pattern being
    pinned (a pure ``str in src`` check is vacuous against that)."""
    return ast.parse(path.read_text(), filename=str(path))


def _find_function_def(
    module: ast.Module, name: str
) -> ast.FunctionDef | None:
    """Return the first top-level ``def <name>`` in ``module`` (or None).

    Recurses into class bodies too, so a method of the same name is also
    found; the iter1009 helper is module-level and the W2 fixture is
    module-level, so the top-level walk suffices, but recursion makes
    the helper reusable.
    """
    for node in ast.walk(module):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    return None


def _arg_default(
    func: ast.FunctionDef, arg_name: str
) -> ast.expr | None:
    """Return the AST default expression for keyword/positional argument
    ``arg_name`` of ``func``, or None if the arg has no default."""
    args = func.args
    # Positional-or-keyword args: defaults align to the TAIL of the list.
    posargs = args.posonlyargs + args.args
    n_def = len(args.defaults)
    defaulted = posargs[len(posargs) - n_def:] if n_def else []
    for a, d in zip(defaulted, args.defaults):
        if a.arg == arg_name:
            return d
    # Keyword-only args have their own (possibly-None) defaults list.
    for a, d in zip(args.kwonlyargs, args.kw_defaults):
        if a.arg == arg_name:
            return d
    return None


def _is_zero_constant(node: ast.expr | None) -> bool:
    """True iff ``node`` is a numeric literal equal to 0 — accepts the
    bare constants ``0`` / ``0.0`` / ``0e0`` AND the unary-signed forms
    ``-0.0`` / ``+0.0`` (which Python parses as ``UnaryOp(USub|UAdd,
    Constant(0.0))``, not a single ``Constant``).  Rejects booleans
    (``True``/``False`` are ``int`` subclasses == 1/0)."""
    # Unwrap a single unary +/- in front of a zero literal.
    if isinstance(node, ast.UnaryOp) and isinstance(
        node.op, (ast.UAdd, ast.USub)
    ):
        node = node.operand
    return (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
        and float(node.value) == 0.0
    )


def _call_target_name(call: ast.Call) -> str | None:
    """Return the *called name* of an ``ast.Call`` for both bare-name
    (``f(...)`` -> ``"f"``) and attribute (``mod.f(...)`` /
    ``pkg.mod.f(...)`` -> ``"f"``) call forms.

    Matching on the trailing attribute (not the full dotted path) keeps
    these source tripwires robust to benign import-style refactors —
    ``from m import f; f()`` vs ``import m; m.f()`` vs
    ``import m as a; a.f()`` all resolve to ``"f"`` — which the
    round-2 review flagged as a false-positive risk when only
    ``ast.Name`` was matched.
    """
    func = call.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _call_has_kwargs_unpack(call: ast.Call) -> bool:
    """True iff ``call`` uses ``**kwargs`` unpacking (a keyword whose
    ``arg`` is None).  Such a call can smuggle a nonzero
    ``hyperdiff_coeff`` past a per-keyword inspection
    (``iter1009_dual_target_config(**{"hyperdiff_coeff": 2.0})``), so
    the W2-test guard treats it as un-verifiable and fails loudly."""
    return any(kw.arg is None for kw in call.keywords)


def test_w2_calibration_baseline_independent_from_matrix_hyperdiff():
    """iter-45 review-driven sentinel (retargeted): pin the independence
    of the W2 calibration baseline from the matrix-runner SW cube
    hyperdiff override gate.

    iter-42 widened the matrix-runner hyperdiff gate (adding W2),
    relying on the invariant that the cube W2 calibration reference
    uses its OWN ``hyperdiff_coeff=0`` config — independent of the
    matrix-runner propagating-wave override (``2.0 * _hyperdiff_cube(n)``
    on ``test_num in (2, 5, 6, 8)``).  Without that independence, the
    iter-1030 dual-target calibration measured by codex
    iter-1009/1021/1030 (cube W2 1-day v_ll_Linf <= 0.119 m/s — the
    cube-imprint / W2 parity protection) would silently shift with the
    matrix-runner damping knobs.

    ORIGINAL form anchored ``tests/test_iter1002_w2_target_met.py`` and
    its private ``_make_iter1009_config(N)`` helper.  That file was
    curated out of the live suite by commit 096349afd ("curate 476
    ralph-loop iter tests -> 57 survivors") and archived (untracked)
    under ``scripts/tmp/dycore_iter_archive/``.  The invariant DID NOT
    go away — it moved to two LIVE, tracked locations, which this
    retargeted sentinel now pins instead of the deleted file.

    Codex-review hardening (round 1): the earlier retarget used
    ``str in src`` / signature-only regex, which can pass on stale
    docstring text or while the helper body ignores the zero default.
    This version parses both files with ``ast`` and asserts EXECUTABLE
    structure, so a docstring/comment that merely mentions the pattern
    cannot satisfy the guard:

      1. ``shallow_water_fv3_cdgrid.iter1009_dual_target_config`` — the
         single source of truth for the iter-1030 calibration — must
         (a) DEFAULT its ``hyperdiff_coeff`` parameter to a zero literal,
         AND (b) actually PASS that parameter (by name, not a recomputed
         nonzero literal) into the ``CDGridShallowWaterConfig(...)`` it
         returns.  (b) closes the "default stays 0.0 but the body hard-
         codes ``hyperdiff_coeff=_hyperdiff_cube(n)``" hole.

      2. The curation-survivor W2 regression test
         ``tests/atmosphere/dycore/regression/test_iter1032_dual_target_full_matrix.py``
         — successor to the deleted iter-1002 sentinel — must (a) call
         ``iter1009_dual_target_config`` with NO nonzero
         ``hyperdiff_coeff`` keyword (so it consumes the zero default; a
         nonzero override would decouple it from the measured
         calibration), AND (b) contain an executable
         ``assert <v_ll_Linf…> <= 0.119`` (the actual cube-imprint / W2
         parity threshold, anchored to an ``assert`` that references a
         ``v_ll``-named operand), not merely the string ``0.119`` in a
         docstring or a ``<= 0.119`` on some unrelated quantity.

    A static guard cannot prove the hyperdiff=0 config flows into that
    assertion (data-flow); that end-to-end guarantee is owned by the
    LIVE regression test, which runs the real dycore and FAILS if W2
    v_ll_Linf actually exceeds 0.119.  This sentinel pins the structural
    preconditions so the live test cannot be silently neutered.

    If a future refactor flips the helper default to nonzero, routes a
    nonzero hyperdiff into either consumer, or weakens the 0.119
    comparison, the cube W2 calibration is no longer measured at
    hyperdiff=0 and these structural assertions FIRE.
    """
    repo = Path(__file__).resolve().parents[1]

    # --- (1) Canonical preset: zero hyperdiff default AND pass-through ---
    pkg_path = (
        repo
        / "packages"
        / "atmosphere"
        / "legoesm"
        / "atmosphere"
        / "dynamics"
        / "gcm"
        / "shallow_water_fv3_cdgrid.py"
    )
    pkg_mod = _parse_module(pkg_path)
    helper = _find_function_def(pkg_mod, "iter1009_dual_target_config")
    assert helper is not None, (
        "iter-45 regression: ``iter1009_dual_target_config`` def not "
        "found in shallow_water_fv3_cdgrid.py — the canonical W2 "
        "calibration preset is the source of truth for the cube W2 "
        "hyperdiff=0 baseline; relocate this sentinel if the helper "
        "moved/renamed."
    )
    # (1a) default of hyperdiff_coeff is a zero literal.
    hd_default = _arg_default(helper, "hyperdiff_coeff")
    assert _is_zero_constant(hd_default), (
        "iter-45/#529 regression: ``iter1009_dual_target_config`` no "
        "longer DEFAULTS ``hyperdiff_coeff`` to a zero literal (parsed "
        f"default AST = {ast.dump(hd_default) if hd_default else None}). "
        "The cube W2 1-day calibration (v_ll_Linf <= 0.119 m/s) was "
        "measured at hyperdiff=0; a nonzero default would silently fold "
        "the matrix-runner propagating-wave override into the W2 baseline."
    )
    # (1b) the body must construct ``CDGridShallowWaterConfig`` passing
    # ``hyperdiff_coeff=hyperdiff_coeff`` (the PARAMETER, by name) — not
    # a recomputed nonzero expression that ignores the zero default.
    #
    # Round-2 review hardening: the existential check ("SOME call passes
    # through") was insufficient — a dead ``if False: CDGrid...(
    # hyperdiff_coeff=hyperdiff_coeff)`` branch alongside a live
    # ``return CDGrid...(hyperdiff_coeff=_hyperdiff_cube(n))`` would have
    # passed.  We now require BOTH:
    #   (i)  at least one ``CDGridShallowWaterConfig(...)`` call passes
    #        ``hyperdiff_coeff=hyperdiff_coeff`` through by name; AND
    #   (ii) NO ``CDGridShallowWaterConfig(...)`` call anywhere in the
    #        helper supplies a NONZERO ``hyperdiff_coeff`` (literal or
    #        otherwise non-pass-through) — so a hardcoded-nonzero return
    #        fails even if a dead pass-through branch also exists.
    # Attribute-form constructors (``mod.CDGridShallowWaterConfig(...)``)
    # are matched via ``_call_target_name`` so an import-style refactor
    # does not false-positive.
    cfg_calls = [
        node
        for node in ast.walk(helper)
        if isinstance(node, ast.Call)
        and _call_target_name(node) == "CDGridShallowWaterConfig"
    ]
    assert cfg_calls, (
        "iter-45 regression: ``iter1009_dual_target_config`` body no "
        "longer constructs ``CDGridShallowWaterConfig(...)`` — cannot "
        "verify the hyperdiff pass-through."
    )
    passes_param_through = False
    for call in cfg_calls:
        # A ``**kwargs`` unpack could smuggle a nonzero hyperdiff past
        # the per-keyword scan; treat it as un-verifiable -> fail.
        assert not _call_has_kwargs_unpack(call), (
            "iter-45 regression: ``iter1009_dual_target_config`` "
            "constructs ``CDGridShallowWaterConfig(**kwargs)`` with "
            "dictionary unpacking, which can hide a nonzero "
            "``hyperdiff_coeff``.  Pass ``hyperdiff_coeff=hyperdiff_coeff`` "
            "explicitly so this structural guard can verify the cube W2 "
            "hyperdiff=0 baseline."
        )
        for kw in call.keywords:
            if kw.arg != "hyperdiff_coeff":
                continue
            is_passthrough = (
                isinstance(kw.value, ast.Name)
                and kw.value.id == "hyperdiff_coeff"
            )
            if is_passthrough:
                passes_param_through = True
            else:
                # Any non-pass-through hyperdiff_coeff value (a literal,
                # a recomputed expression, etc.) in ANY constructor call
                # breaks the baseline unless it is an explicit zero.
                assert _is_zero_constant(kw.value), (
                    "iter-45 regression: ``iter1009_dual_target_config`` "
                    "passes a non-pass-through, nonzero ``hyperdiff_coeff`` "
                    f"into ``CDGridShallowWaterConfig`` (AST = "
                    f"{ast.dump(kw.value)}).  A hardcoded/recomputed "
                    "nonzero hyperdiff (e.g. ``_hyperdiff_cube(n)``) keeps "
                    "the 0.0 default yet breaks the cube W2 hyperdiff=0 "
                    "baseline — exactly the case this structural check "
                    "guards (even if a dead pass-through branch also "
                    "exists)."
                )
    assert passes_param_through, (
        "iter-45 regression: ``iter1009_dual_target_config`` no longer "
        "passes ``hyperdiff_coeff=hyperdiff_coeff`` (the parameter) into "
        "``CDGridShallowWaterConfig(...)``.  The returned config must "
        "thread the zero-default parameter through so the cube W2 "
        "hyperdiff=0 baseline holds."
    )

    # --- (2) Live W2 regression test: zero-default call + 0.119 target ---
    w2_test_path = (
        repo
        / "tests"
        / "atmosphere"
        / "dycore"
        / "regression"
        / "test_iter1032_dual_target_full_matrix.py"
    )
    assert w2_test_path.exists(), (
        "iter-45 regression: the live W2 calibration regression test "
        "``tests/atmosphere/dycore/regression/"
        "test_iter1032_dual_target_full_matrix.py`` (curation-survivor "
        "successor to the deleted iter-1002 sentinel) is missing.  It is "
        "the live owner of the cube W2 ``v_ll_Linf <= 0.119`` invariant; "
        "restore it or relocate this sentinel to its replacement."
    )
    w2_mod = _parse_module(w2_test_path)
    # (2a) at least one EXECUTABLE call to iter1009_dual_target_config,
    # and EVERY such call must omit a nonzero hyperdiff_coeff override
    # (it may omit the kwarg entirely -> zero default, or pass a zero
    # literal explicitly).  A nonzero override decouples the test from
    # the measured hyperdiff=0 calibration.  ``_call_target_name`` matches
    # both bare-name and ``module.helper`` attribute call forms so an
    # import-style refactor does not false-positive (round-2 review).
    helper_calls = [
        node
        for node in ast.walk(w2_mod)
        if isinstance(node, ast.Call)
        and _call_target_name(node) == "iter1009_dual_target_config"
    ]
    assert helper_calls, (
        "iter-45 regression: the live W2 regression test no longer "
        "CALLS ``iter1009_dual_target_config(...)`` (the canonical "
        "hyperdiff=0 preset) in executable code.  The cube W2 "
        "calibration is no longer measured at the iter-1030 baseline.  "
        "(A docstring mention does not count — this is an AST check.)"
    )
    for call in helper_calls:
        # ``**kwargs`` unpacking could smuggle a nonzero hyperdiff past
        # the per-keyword scan -> treat as un-verifiable and fail.
        assert not _call_has_kwargs_unpack(call), (
            "iter-45 regression: the live W2 regression test calls "
            "``iter1009_dual_target_config(**kwargs)`` with dictionary "
            "unpacking, which can hide a nonzero ``hyperdiff_coeff`` "
            "override.  Pass arguments explicitly so this guard can "
            "verify the cube W2 hyperdiff=0 baseline."
        )
        for kw in call.keywords:
            if kw.arg == "hyperdiff_coeff":
                assert _is_zero_constant(kw.value), (
                    "iter-45 regression: the live W2 regression test now "
                    "passes a nonzero ``hyperdiff_coeff`` override to "
                    "``iter1009_dual_target_config`` (AST = "
                    f"{ast.dump(kw.value)}).  The W2 1-day calibration "
                    "was measured at hyperdiff=0; any nonzero value "
                    "silently shifts the v_ll_Linf target away from the "
                    "cube W2 parity baseline."
                )
    # (2b) an EXECUTABLE ``assert <name…v_ll_Linf…> <= 0.119`` must exist
    # — the actual cube-imprint / W2 parity threshold.  Round-2 review
    # hardening: requiring the ``<= 0.119`` compare to live INSIDE an
    # ``assert`` AND reference a ``v_ll_Linf``-named operand rules out
    # (i) a stale docstring ``0.119``, (ii) a dead/unrelated ``<= 0.119``
    # compare that never gates the test, and (iii) a ``0.119`` threshold
    # applied to some unrelated quantity.  We scan only ``ast.Assert``
    # test expressions, and require a ``Name``/``Attribute`` whose
    # identifier contains ``v_ll`` on either side of the ``<=``.
    #
    # NOTE (inherent tripwire limit, surfaced in round-2 review): a
    # static guard cannot fully prove the config returned by the
    # hyperdiff=0 helper call is the SAME object fed into this assertion
    # (data-flow).  That end-to-end guarantee is owned by the LIVE
    # regression test itself — ``test_iter1032_dual_target_full_matrix``
    # runs the real dycore and FAILS if W2 v_ll_Linf actually exceeds
    # 0.119.  This sentinel pins the structural preconditions so the live
    # test cannot be silently neutered (helper deleted/renamed, default
    # flipped nonzero, override injected, threshold loosened).
    def _refs_v_ll(expr: ast.expr) -> bool:
        for sub in ast.walk(expr):
            if isinstance(sub, ast.Name) and "v_ll" in sub.id:
                return True
            if isinstance(sub, ast.Attribute) and "v_ll" in sub.attr:
                return True
        return False

    has_target_assert = False
    for node in ast.walk(w2_mod):
        if not isinstance(node, ast.Assert):
            continue
        test = node.test
        if not isinstance(test, ast.Compare):
            continue
        if not any(isinstance(op, ast.LtE) for op in test.ops):
            continue
        # Operands of a Compare: left + comparators.
        operands = [test.left, *test.comparators]
        has_threshold = any(
            isinstance(o, ast.Constant)
            and isinstance(o.value, (int, float))
            and not isinstance(o.value, bool)
            and abs(float(o.value) - 0.119) < 1e-12
            for o in operands
        )
        has_v_ll = any(_refs_v_ll(o) for o in operands)
        if has_threshold and has_v_ll:
            has_target_assert = True
    assert has_target_assert, (
        "iter-45 regression: the live W2 regression test no longer "
        "contains an executable ``assert <v_ll_Linf…> <= 0.119`` "
        "comparison.  That threshold IS the cube-imprint / W2 parity "
        "protection (iter-1030 measured ~0.1138); do not weaken, raise, "
        "rename the operand away from ``v_ll``, or remove it.  (A "
        "docstring mention of 0.119, or a ``<= 0.119`` on some unrelated "
        "quantity, does not count — this is an AST check on the assert's "
        "comparison node.)"
    )


def test_iter61_cb_latlon_has_anchored_mass_fixer():
    """new_test_dycores iter-61 sentinel: the latlon CB matrix branch
    must apply the cube-style anchored mass fixer (clip-negatives +
    rescale-positives to ``_mass_target_iter61``) at the tail of its
    ``step_fn``.

    Pre-iter-61 the latlon CB step was an intentional raw-FV benchmark
    with no mass correction; the iter-29 matrix-wide tolerance tighten
    (1e-2 -> 1e-4) silently turned it into a persistent FAIL because
    the raw 12-day drift sits at 5.35e-4.  iter-61 imported the cube
    CB fixer (transport_step's clip+rescale logic) and applied it to
    the latlon step_fn, bringing all 4 grids onto the same
    mass-conservation footing (drifts <1e-7) and apples-to-apples
    error norms.

    A refactor that drops the fixer or breaks the rescale call would
    re-introduce a latlon CB FAIL.  We anchor on the constant name
    ``_mass_target_iter61`` (specifically chosen with the iter-61
    tag so it isn't accidentally renamed) and the ``jnp.maximum`` /
    ``mass_target / max(mass_pos, 1.0)`` rescale pattern.
    Whitespace-tolerant.
    """
    src = _runner_source()
    assert "_mass_target_iter61" in src, (
        "iter-61 regression: latlon CB step_fn no longer references "
        "``_mass_target_iter61``.  Re-introduce the anchored mass "
        "fixer (clip negatives, rescale positives) on the latlon CB "
        "step_fn so the 12-day mass drift stays under the iter-29 "
        "1e-4 matrix tolerance."
    )
    assert re.search(
        r"_mass_target_iter61\s*/\s*jnp\.maximum\(\s*mass_pos\s*,\s*1\.0\s*\)",
        src,
    ), (
        "iter-61 regression: latlon CB rescale pattern "
        "``_mass_target_iter61 / jnp.maximum(mass_pos, 1.0)`` missing. "
        "The rescale is what brings 12-day drift from 5e-4 to 2e-8."
    )


def test_iter66_cb_ico_uses_additive_correction():
    """iter-66 negative-result sentinel: matrix runner CB ico branch
    MUST keep its per-step additive uniform mass correction; it must
    NOT be switched to the multiplicative-rescale-to-initial-mass
    scheme used by cube (iter-58) and latlon (iter-61).

    iter-66 attempted that switch in pursuit of cross-grid fixer
    consistency.  Mass drift improved 580× (1.58e-6 → 2.71e-9) but
    Linf REGRESSED 5× (0.561 → 2.83) and L2 +24 % (0.620 → 0.772).
    Root cause: ico mesh is heterogeneous (12 pentagons alongside
    hexagons; cell-area ratio ~83 %); multiplicative rescale of
    clipped-positive cells concentrates mass into the smaller
    pentagons producing peak overshoot.  Reverted.

    This sentinel guards against future iter-66-like attempts.  We
    anchor on the additive-correction pattern:
    ``correction = (mass_old - mass_new) / total_area`` followed by
    ``h_new + correction`` in the ico CB step_fn.
    """
    src = _runner_source()
    # Anchor: the additive correction expression.  Whitespace-tolerant.
    assert re.search(
        r"correction\s*=\s*\(\s*mass_old\s*-\s*mass_new\s*\)\s*/\s*total_area",
        src,
    ), (
        "iter-66 regression: matrix CB ico branch no longer uses the "
        "per-step ADDITIVE correction ``(mass_old - mass_new) / "
        "total_area`` + ``h_new + correction``.  iter-66 NEGATIVE "
        "RESULT showed multiplicative-rescale on the heterogeneous "
        "(hex+pent) ico mesh regresses Linf 5x.  Keep the additive "
        "uniform correction — it is the natural choice on an "
        "unstructured mesh.  See matrix-runner ico CB branch comment "
        "for the full iter-66 lesson."
    )
    # Anchor 2: the ``h_new = h_new + correction`` line that applies
    # the additive correction.  Distinct from the multiplicative
    # ``h_pos * scale`` pattern cube/latlon use.
    assert re.search(
        r"h_new\s*=\s*h_new\s*\+\s*correction",
        src,
    ), (
        "iter-66 regression: matrix CB ico branch is missing the "
        "``h_new = h_new + correction`` additive fixer step.  See "
        "iter-66 lesson in matrix-runner comment."
    )
    # Anti-anchor: the iter-66-attempted multiplicative pattern must
    # NOT appear within the ico CB branch.  Locate the branch by
    # the unique ``thickness_flux`` import + scan only its window
    # (next ~3000 chars).  We look for the iter-66-named constant
    # ``_mass_target_iter66`` which is the smoking-gun of the
    # multiplicative attempt; if it appears in the ico CB branch
    # someone has resurrected the regressed scheme.
    ico_branch_start = src.find("from legoesm.core.operators_voronoi import")
    if ico_branch_start == -1:
        return  # No ico CB branch present (unlikely).
    ico_window = src[ico_branch_start:ico_branch_start + 5000]
    assert "_mass_target_iter66" not in ico_window, (
        "iter-66 regression: matrix CB ico branch contains "
        "``_mass_target_iter66`` — the iter-66-attempted "
        "multiplicative-rescale constant.  This was REVERTED "
        "because it regressed Linf 5x on the heterogeneous ico "
        "mesh.  See iter-66 lesson in matrix-runner comment."
    )


def test_iter118_timeseries_csv_excludes_private_keys():
    """iter-119 sentinel: `_save_timeseries_csv` + `_save_timeseries_plot`
    must exclude private-prefix (`_*`) keys from the csv/plot columns.

    iter-118 discovered that pre-fix the writer included `_blowup_info`
    (a dict value added on FAIL by `_run_timeloop`) in the column keys.
    Indexing `diag["_blowup_info"][i]` crashed silently after writing
    the header, leaving an empty csv that blocked post-mortem
    investigation of the iter-102 TC2 cube full-mode BLOWUP.

    The fix added `and not k.startswith("_")` to BOTH the csv writer
    and the plot writer's key-filter list comprehensions.  This
    sentinel ensures both filters remain in place.
    """
    src = _runner_source()
    # Anchor: distinctive iter-118 comment + 2x ``startswith("_")`` filter.
    assert "iter-118: exclude private-prefix keys" in src, (
        "iter-119 regression: `_save_timeseries_plot` no longer carries "
        "the iter-118 comment explaining the private-key filter.  Either "
        "the comment was deleted or the function moved — verify the "
        "private-key filter is still applied to BOTH "
        "`_save_timeseries_csv` and `_save_timeseries_plot`."
    )
    # Count the ``not k.startswith("_")`` filter occurrences — should be
    # at least 2 (csv + plot).
    n_filter = src.count('not k.startswith("_")')
    assert n_filter >= 2, (
        f"iter-119 regression: matrix runner has only {n_filter} "
        "occurrences of the private-key filter `not k.startswith(\"_\")`.  "
        "Expected at least 2 (`_save_timeseries_csv` + "
        "`_save_timeseries_plot`).  Either filter was removed or the "
        "writers were refactored without preserving the iter-118 fix.  "
        "Pre-iter-118 the missing filter caused FAILed runs to write an "
        "empty header-only csv, blocking blowup post-mortem."
    )
