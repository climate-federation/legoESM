"""Which single changes of the port do the banked cases not see?

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python mutation_sweep.py [--first CASE] [FUNCTION ...]

Takes every function of icon_les_metric.py (or the named ones) and changes one thing at a time: + to -, - to +, * to /, / to *, a unary minus
dropped, a number in an expression times 1.5 (0 becomes 1), an integer index minus 1 (0 becomes 1).  Each mutant runs the cases until one array
of the bank differs in value.  A mutant with a wrong shape or type counts as found; an error of the compiler or the
runtime stops the sweep.  The hard form is swept: what only the smooth form reads must survive.  Survivors are printed with their source line: each
one is either an equivalent change or a gap of the bank, to be explained in RULES.md.  ``--first``: the case to try first.
"""
import argparse
import ast
import copy
import inspect
import sys
import time

import jax
import numpy as np
from compare_port import BANK, c_library_pow, cases, cell_by_cell_sum, compared, les, load

SWAP = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Div, ast.Div: ast.Mult}
NOT_ARITHMETIC = {"validate_config", "_cell_sum"}      # _cell_sum is swapped for ICON's order anyway


def mutate(node, in_index):
    """Change ``node`` in place; the description, or None if there is nothing to change."""
    if isinstance(node, ast.BinOp) and type(node.op) in SWAP:
        old, node.op = type(node.op).__name__, SWAP[type(node.op)]()
        return f"{old} -> {type(node.op).__name__}"
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and not isinstance(node.operand, ast.Constant):
        node.op = ast.UAdd()
        return "minus dropped"
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        old = node.value
        node.value = (old - 1 if old else 1) if in_index else (1.5 * old or 1.0)
        return f"{old} -> {node.value}"
    return None


def sites(fn):
    """``[(position in ast.walk, inside a subscript)]`` of the nodes that ``mutate`` can change."""
    index = {id(n) for s in ast.walk(fn) if isinstance(s, ast.Subscript) for n in ast.walk(s.slice)}
    index |= {id(n) for c in ast.walk(fn) if isinstance(c, ast.Call) for k in c.keywords for n in ast.walk(k)}   # axis=...
    return [(i, id(n) in index) for i, n in enumerate(ast.walk(fn)) if mutate(copy.copy(n), False)]


def main():
    jax.config.update("jax_enable_x64", True)
    les._pow, les._cell_sum = c_library_pow, cell_by_cell_sum
    ap = argparse.ArgumentParser()
    ap.add_argument("functions", nargs="*")
    ap.add_argument("--first", default="smag_dry_floor")
    a = ap.parse_args()
    names = sorted(cases(BANK), key=lambda c: (c != a.first, c))
    data = {c: load(BANK, c) for c in names}

    def differs():
        for c, (cfg, dt, st, m, grid, profiles, i, ref) in data.items():
            try:
                items = compared(les.les_metric_step(cfg, dt, st, m, grid, profiles), i, ref)
            except (TypeError, ValueError, IndexError, ZeroDivisionError) as e:      # not a failure of XLA itself
                return f"{c} {type(e).__name__}"
            for k, a, b in items:
                if not np.array_equal(np.asarray(a), b):
                    return f"{c} {k}"
        return ""
    assert not differs(), "the port itself differs from the bank"
    source = inspect.getsource(les)
    lines, n, survivors, t0 = source.splitlines(), 0, 0, time.time()
    functions = [f for f in ast.parse(source).body if isinstance(f, ast.FunctionDef) and f.name not in NOT_ARITHMETIC]
    assert set(a.functions) <= {f.name for f in functions}
    for fn in [f for f in functions if not a.functions or f.name in a.functions]:
        original, found = les.__dict__[fn.name], 0
        todo = sites(fn)
        for i, (position, in_index) in enumerate(todo):
            if i % 40 == 0:
                jax.clear_caches()                         # one process otherwise runs out of memory for compiled code
            mutant = copy.deepcopy(fn)
            node = list(ast.walk(mutant))[position]
            what = mutate(node, in_index)
            exec(compile(ast.Module([mutant], []), "<mutant>", "exec"), les.__dict__)
            where = differs()
            found += bool(where)
            if not where:
                survivors += 1
                print(f"  SURVIVOR {fn.name}:{node.lineno} {what}, now {ast.unparse(node)} | {lines[node.lineno - 1].strip()}", flush=True)
        les.__dict__[fn.name] = original
        n += len(todo)
        print(f"RESULT {fn.name}: {found}/{len(todo)} mutants found ({time.time() - t0:.0f} s)", flush=True)
    print(f"RESULT sweep: {n - survivors}/{n} mutants found, {survivors} survivors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
