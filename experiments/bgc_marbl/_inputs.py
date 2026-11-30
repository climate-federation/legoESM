"""Input files of the eORCA1 run on a machine other than the one the core was developed on.

``scripts/run/run_omip_core2.py`` and ``legoesm.ocean.coupler.omip2_applicator`` name several
NEMO ORCA1 input files (domain_cfg.nc, the runoff file, the chlorophyll climatology, the
geothermal heat flux, the remapping weights) by an absolute path on the developers' cluster:

    /burg-archive/glab/users/pg2328/nemo_orca1/nemo_5.0.1/cfgs/ORCA1/INPUTS/...

Only some of them have a command-line option.  Rather than edit the core, the launcher
(``run_here.py``) maps that directory to the one named by the environment variable
``NEMO_ORCA1_INPUTS`` (on Levante: /work/bb1596/b384036/diffESM/data/nemo_orca1_inputs):

* in the script it runs, by rewriting the string constants of the parsed source before it is
  compiled (line numbers in error messages are unchanged);
* in every ``legoesm`` and ``scripts`` module, by rewriting module-level strings right after the module is
  imported.

The variable deliberately does not start with ``LEGOESM_``: the run script puts every such
variable into the fingerprint of its restart files.

    python experiments/bgc_marbl/_inputs.py        lists every such file and whether it exists
                                                   (standard library only, runs on a login node)
"""
import ast
import importlib.abc
import os
import sys

OLD = "/burg-archive/glab/users/pg2328/nemo_orca1/nemo_5.0.1/cfgs/ORCA1/INPUTS/"
ENV = "NEMO_ORCA1_INPUTS"
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
SOURCES = ("scripts/run/run_omip_core2.py", "packages/ocean/legoesm/ocean/coupler/omip2_applicator.py")


def new_prefix():
    """The directory that replaces OLD (with a trailing slash), or None if the variable is unset."""
    d = os.environ.get(ENV, "").strip()
    return os.path.join(os.path.abspath(d), "") if d else None


def redirect(value, new=None):
    new = new_prefix() if new is None else new
    if new and isinstance(value, str) and value.startswith(OLD):
        return new + value[len(OLD):]
    return value


class _Rewrite(ast.NodeTransformer):
    def __init__(self, new):
        self.new, self.n = new, 0

    def visit_Constant(self, node):
        if isinstance(node.value, str) and node.value.startswith(OLD):
            self.n += 1
            return ast.copy_location(ast.Constant(redirect(node.value, self.new)), node)
        return node


def compile_redirected(path):
    """Code object of the script ``path`` with its input paths redirected; (code, n_rewritten)."""
    with open(path, encoding="utf8") as fh:
        tree = ast.parse(fh.read(), filename=path)
    rw = _Rewrite(new_prefix())
    if rw.new:
        tree = ast.fix_missing_locations(rw.visit(tree))
    return compile(tree, path, "exec"), rw.n


class _Loader:
    """Delegates to the real loader, then rewrites the module-level strings."""

    def __init__(self, inner):
        self._inner = inner

    def create_module(self, spec):
        return self._inner.create_module(spec)

    def exec_module(self, module):
        self._inner.exec_module(module)
        new = new_prefix()
        for k, v in list(vars(module).items()):
            if isinstance(v, str) and v.startswith(OLD):
                setattr(module, k, redirect(v, new))

    def __getattr__(self, name):
        return getattr(self._inner, name)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] not in ("legoesm", "scripts"):     # the run script imports its siblings
            return None
        for f in sys.meta_path:
            if f is self or not hasattr(f, "find_spec"):
                continue
            spec = f.find_spec(fullname, path, target)
            if spec is not None:
                break
        else:
            return None
        if spec.loader is not None and hasattr(spec.loader, "exec_module"):
            spec.loader = _Loader(spec.loader)
        return spec


def install():
    """Redirect the inputs of every ``legoesm`` module imported from now on.  Returns the new prefix."""
    new = new_prefix()
    if new and not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())
    return new


def listed():
    """[(source file, line, variable or '', original path)] for every hard-coded input file."""
    out = []
    for rel in SOURCES:
        with open(os.path.join(ROOT, rel), encoding="utf8") as fh:
            tree = ast.parse(fh.read())
        consts = {}
        for node in tree.body:                       # module-level NAME = "..." (also NAME = A + "...")
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                v, name = node.value, node.targets[0].id
                if isinstance(v, ast.Constant) and isinstance(v.value, str):
                    consts[name] = v.value
                elif (isinstance(v, ast.BinOp) and isinstance(v.op, ast.Add) and isinstance(v.left, ast.Name)
                      and v.left.id in consts and isinstance(v.right, ast.Constant) and isinstance(v.right.value, str)):
                    consts[name] = consts[v.left.id] + v.right.value
                else:
                    continue
                if consts[name].startswith("/burg-archive/") and not consts[name].endswith("/"):
                    out.append((rel, node.lineno, name, consts[name]))
    return out


def report(stream=sys.stdout):
    """Print the table; return the number of redirected files that do not exist."""
    new = new_prefix()
    print(f"[inputs] {ENV} = {new or '(not set: the paths of the developers cluster are used)'}", file=stream)
    missing = 0
    for rel, line, name, old in listed():
        path = redirect(old, new)
        if path == old and new:
            note = "(other)"         # not under INPUTS: read only if its option is on and no file is given
        else:
            ok = os.path.exists(path)
            missing += 0 if ok else 1
            note = "ok" if ok else "MISSING"
        print(f"[inputs] {note:8s} {name:22s} {path}", file=stream)
    return missing


if __name__ == "__main__":
    n = report()
    print(f"[inputs] {n} file(s) missing" if n else "[inputs] every redirected file exists")
    sys.exit(1 if n else 0)
