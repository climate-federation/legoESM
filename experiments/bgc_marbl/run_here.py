"""Run a script of this checkout with ``legoesm`` taken from this checkout (see _checkout.py).

    python experiments/bgc_marbl/run_here.py scripts/run/run_omip_core2.py --grid tripole ...
"""
import os
import runpy
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _checkout import ROOT, use_this_checkout   # noqa: E402

if len(sys.argv) < 2:
    sys.exit(__doc__)
use_this_checkout(verbose=True)
target = sys.argv[1] if os.path.isabs(sys.argv[1]) else os.path.join(ROOT, sys.argv[1])
sys.argv = [target] + sys.argv[2:]
sys.path.insert(0, os.path.dirname(target))
runpy.run_path(target, run_name="__main__")
