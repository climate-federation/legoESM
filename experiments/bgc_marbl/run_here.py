"""Run a script of this checkout with ``legoesm`` taken from this checkout (see _checkout.py)
and, if NEMO_ORCA1_INPUTS is set, with the hard-coded NEMO input paths redirected (see _inputs.py).

    python experiments/bgc_marbl/run_here.py scripts/run/run_omip_core2.py --grid tripole ...
"""
import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _inputs                                   # noqa: E402
from _checkout import ROOT, use_this_checkout   # noqa: E402

if len(sys.argv) < 2:
    sys.exit(__doc__)
use_this_checkout(verbose=True)
target = sys.argv[1] if os.path.isabs(sys.argv[1]) else os.path.join(ROOT, sys.argv[1])
sys.argv = [target] + sys.argv[2:]
sys.path.insert(0, os.path.dirname(target))

_inputs.install()
code, n = _inputs.compile_redirected(target)
if _inputs.new_prefix():
    print(f"[inputs] {n} input paths of {os.path.basename(target)} redirected", flush=True)
    _inputs.report()
    sys.stdout.flush()
main = types.ModuleType("__main__")              # what ``python script.py`` would set up
main.__file__ = target
main.__builtins__ = __builtins__
sys.modules["__main__"] = main
exec(code, main.__dict__)
