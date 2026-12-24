"""What the banked ICON arrays pin in the hard port: the numbers and selections written in the functions and constants of
icon_radheat.py and icon_zenith.py are changed, one at a time, and the comparison of compare_port.py is repeated in memory.

    JAX_ENABLE_X64=1 XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp' \
        python pin_sweep.py rh|iz [PART OF]        (about 3 s per change; 161 changes for rh, 299 for iz)

The sites come from the syntax tree, not from a list:
  numbers       numeric literals and math.pi, scaled up and down by 1e-9; if the bank does not see that, by 1e-6, 1e-3,
                0.1 and factors 2 and 10; integers + 1 and - 1; 0.0 shifted by the same amounts
  comparisons   strict <-> not strict, and the opposite (one operator; the modules have no chained comparison)
  selections    MAX / MIN / where / if_ / | replaced by each operand (in the shape of the selection); trunc / abs / int dropped
SEEN = an array differs, a shape, constant or helper check fails, or the port refuses the change (ValueError, TypeError,
IndexError; any other exception stops the sweep).  Left out: the contract and spec dictionaries, ICON_RADHEAT_HARD_LIMIT,
classes, annotations, validate_config, the smooth max_rel / min_rel (not called by the hard form) and arithmetic operators
(MUTANTS in compare_port.py has three).
"""
import ast
import contextlib
import copy
import importlib.util
import io
import math
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("compare_port", HERE / "compare_port.py")
cp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cp)

ARRAYS = {"rh": 194, "iz": 232}         # arrays the unchanged port is compared with (426 together)
SKIP = {"__physics_contract__", "__param_spec__", "validate_config", "ICON_RADHEAT_HARD_LIMIT"}
UP, DOWN = (1 + 1e-9, 1 + 1e-6, 1 + 1e-3, 1.1, 2.0, 10.0), (1 - 1e-9, 1 - 1e-6, 1 - 1e-3, 0.9, 0.5, 0.1)
SHIFT = (1e-9, 1e-6, 1e-3, 0.1, 1.0)
OPERANDS = {"where": (1, 2), "if_": (1, 2), "fmax_gf10": (0, 1), "fmin_gf10": (0, 1), "_max": (0, 1), "_min": (0, 1),
            "_max_from_below": (0, 1), "maximum": (0, 1), "minimum": (0, 1), "trunc": (0,), "abs": (0,), "int": (0,)}
SWAP = {ast.Gt: (ast.GtE, ast.LtE), ast.GtE: (ast.Gt, ast.Lt), ast.Lt: (ast.LtE, ast.GtE), ast.LtE: (ast.Lt, ast.Gt),
        ast.Eq: (ast.NotEq,), ast.NotEq: (ast.Eq,), ast.In: (ast.NotIn,), ast.NotIn: (ast.In,),
        ast.Is: (ast.IsNot,), ast.IsNot: (ast.Is,)}


def name_of(top):
    return top.name if isinstance(top, ast.FunctionDef) else top.targets[0].id


def ladders(n):
    """The changes of one node, each a list of growing size (label, new node); [] = not a site."""
    pi = isinstance(n, ast.Attribute) and ast.unparse(n) == "math.pi"
    if pi or (isinstance(n, ast.Constant) and type(n.value) in (int, float)):
        v = math.pi if pi else n.value
        if type(v) is int:
            return [[(str(v + d), ast.Constant(v + d))] for d in (1, -1)]
        if v == 0.0:
            return [[(f"{g * d:+g}", ast.Constant(g * d)) for d in SHIFT] for g in (1, -1)]
        return [[(f"x {f!r}", ast.Constant(v * f)) for f in fs] for fs in (UP, DOWN)]
    if isinstance(n, ast.Compare) and len(n.ops) == 1:
        new = [ast.Compare(n.left, [op()], n.comparators) for op in SWAP[type(n.ops[0])]]
    elif isinstance(n, ast.BinOp) and isinstance(n.op, ast.BitOr):
        return [[(ast.unparse(c), in_shape_of(n, c))] for c in (n.left, n.right)]
    elif isinstance(n, ast.Call):
        f = n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "")
        operands = [n.args[i] for i in OPERANDS.get(f, ())]
        if f not in ("trunc", "abs", "int"):
            return [[(ast.unparse(c), in_shape_of(n, c))] for c in operands]
        new = operands
    else:
        new = []
    return [[(ast.unparse(c), c)] for c in new]


def in_shape_of(selection, operand):
    """The operand as an array of the selection's shape (a bare Python number would only fail on ``.astype``)."""
    return ast.parse(f"jnp.broadcast_to({ast.unparse(operand)}, jnp.shape({ast.unparse(selection)}))", mode="eval").body


def nodes(top):
    """The nodes of a statement in a fixed order, annotations left out."""
    notes = [a for f in ast.walk(top) for a in (getattr(f, "annotation", None), getattr(f, "returns", None)) if a]
    skip = {id(n) for a in notes for n in ast.walk(a)}
    return [(i, n) for i, n in enumerate(ast.walk(top)) if id(n) not in skip]


def replaced(top, i, new):
    top = copy.deepcopy(top)
    target = list(ast.walk(top))[i]
    for parent in ast.walk(top):
        for field, value in ast.iter_fields(parent):
            if value is target:
                setattr(parent, field, copy.deepcopy(new))
            elif isinstance(value, list) and any(v is target for v in value):
                value[[v is target for v in value].index(True)] = copy.deepcopy(new)
    return ast.fix_missing_locations(ast.Module([top], []))


def difference(run, bank, arrays):
    """'' = all ``arrays`` arrays compared and bitwise, every check equal; else what differs."""
    cp.zenith_fn.cache_clear()
    rep, out = cp.Report(), io.StringIO()
    try:
        with contextlib.redirect_stdout(out):
            for name, z in bank:
                cp.check_constants(z, rep)
                run(name, z, rep)
    except (ValueError, TypeError, IndexError) as e:
        return f"raises {type(e).__name__}"
    bad = [line.split(":")[0] for line in out.getvalue().splitlines()
           if any(w in line for w in (": DIFF", "NON-FINITE", "MISMATCH", "SHAPE", "PORT "))]
    if rep.bad or rep.schema or rep.n != arrays:
        return f"{rep.bad} arrays differ, {rep.schema} checks fail, first {bad[:1]}"
    return ""


def main():
    which = sys.argv[1]
    part, of = (int(a) for a in (sys.argv[2:4] or (0, 1)))
    cp.install_glibc()
    mod, run = {"rh": (cp.rh, cp.run_radheat), "iz": (cp.iz, cp.run_zenith)}[which]
    bank = [(f.stem, np.load(f)) for f in sorted((HERE.parent / "banked").glob("*.npz"))]
    bank = [(name, z) for name, z in bank if ("set_kind" in z.files) == (which == "iz")]
    saved, unseen, refused, count = dict(vars(mod)), 0, 0, 0
    if difference(run, bank, ARRAYS[which]):
        raise SystemExit("the unchanged port differs from the bank, or the bank is not whole")
    tree = ast.parse(pathlib.Path(mod.__file__).read_text())
    for top in tree.body:
        if not isinstance(top, (ast.FunctionDef, ast.Assign)) or name_of(top) in SKIP:
            continue
        for i, node in nodes(top):
            for ladder in ladders(node):
                count += 1
                if count % of != part:
                    continue
                missed = seen = ""
                for label, new in ladder:
                    try:
                        exec(compile(replaced(top, i, new), f"<{name_of(top)}>", "exec"), vars(mod))
                        seen = difference(run, bank, ARRAYS[which])
                    finally:
                        vars(mod).clear()
                        vars(mod).update(saved)
                    if seen:
                        break
                    missed = label
                unseen += bool(missed)
                refused += not missed and seen.startswith("raises")
                verdict = (f"NOT SEEN up to {missed[:90]}" + (f"; {label}: {seen}" if seen else "")) if missed else \
                    f"SEEN at {label[:90]}: {seen}"
                print(f"PIN {which} :{node.lineno} {name_of(top)}  {ast.unparse(node)[:90]}  {verdict}", flush=True)
    done = len([c for c in range(1, count + 1) if c % of == part])
    print(f"RESULT {which} part {part} of {of}: {done} changes, {unseen} not seen by the bank at their smallest size, "
          f"{refused} refused by the port")


if __name__ == "__main__":
    main()
