"""ICON turbtran port (icon_turb_transfer) vs the compiled ICON oracle (gfortran 10.2 -O0)
on the six banked turbtran calls in ``.physics-validator/icon_oracle/turbdiff/banked``.
Bitwise needs glibc exp/log/pow and no FMA contraction or quotient reassociation, so the
comparison runs in a subprocess (``compare_port.py --libm --routine turbtran``) with
``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'``.
"""
import inspect
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from legoesm.atmosphere.physics.turbulence import icon_turb_transfer as tt
from legoesm.atmosphere.physics.turbulence import icon_turb_utilities as tu

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "turbdiff"



def _compare(*extra, bank=PV / "banked"):
    env = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu",
               XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp")
    r = subprocess.run([sys.executable, str(PV / "compare_port.py"), str(bank), "--libm",
                        "--routine", "turbtran", *extra],
                       env=env, capture_output=True, text=True, timeout=1200)
    return r, [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT")]


def test_turbtran_bitwise_vs_oracle():
    r, result = _compare()
    assert result == ["RESULT turbtran: BITWISE_EQUAL"], r.stdout + r.stderr
    assert r.returncode == 0


@pytest.mark.parametrize("mutant", ["akt", "rim"])
def test_wrong_turbtran_is_caught(mutant):
    r, result = _compare("--mutant", mutant)
    want = "RESULT turbtran: DIFFER ['00_turbtran.npz:"
    assert len(result) == 1 and result[0].startswith(want), \
        r.stdout + r.stderr
    assert r.returncode == 10


def test_config_defaults_equal_oracle():
    turb = json.loads((PV / "banked" / "calls" / "calls.json").read_text())["cfg"]["turb"]
    cfg = tu.IconTurbConfig()
    icon = [k for k in cfg._fields if k not in tu.WIDTH_FIELDS]
    assert {k: turb[k] for k in icon} == {k: getattr(cfg, k) for k in icon}
    assert {k: turb[k] for k in tt.FIXED_SELECTORS} == tt.FIXED_SELECTORS


def _break_selector(d):
    j = json.loads((d / "calls.json").read_text())
    j["cfg"]["turb"]["it_end"] = 2
    (d / "calls.json").write_text(json.dumps(j))


def _drop_init(d):
    j = json.loads((d / "calls.json").read_text())
    j["calls"] = [c for c in j["calls"] if not (c["routine"] == "turbtran" and c["iini"] == 1)]
    (d / "calls.json").write_text(json.dumps(j))


def _nan_reference(d):
    f = d / "00_turbtran.npz"
    a = dict(np.load(f))
    a["out_t_2m"][0] = np.nan
    np.savez(f, **a)


@pytest.mark.parametrize("tamper", [_break_selector, _drop_init, _nan_reference])
def test_invalid_bank_is_refused(tamper, tmp_path):
    """Each validity gate of compare_port (votes F1, F2) fires: exit 11, not a verdict."""
    shutil.copytree(PV / "banked" / "calls", tmp_path / "calls")
    tamper(tmp_path / "calls")
    r, result = _compare(bank=tmp_path)
    assert len(result) == 1 and result[0].startswith("RESULT turbtran: INVALID"), \
        r.stdout + r.stderr
    assert r.returncode == 11


@pytest.mark.parametrize("nprv,ntur,ntim", [(1, 0, 2), (0, 1, 2), (0, 0, 2)])
def test_unported_time_levels_raise(nprv, ntur, ntim):
    """ICON's turbtran callers pass nprv = ntur = ntim = 1 only (vote Y3); the check runs
    before any array is read, so the other arguments can be absent."""
    sig = inspect.signature(tt.turbtran).parameters
    rest = {k: None for k, p in sig.items()
            if p.kind is p.KEYWORD_ONLY and p.default is p.empty}
    rest.update(iini=0, nprv=nprv, ntur=ntur, tke=np.zeros((1, 3, ntim)))
    with pytest.raises(ValueError, match="nprv = ntur = 0 with one tke time level"):
        tt.turbtran(tu.IconTurbConfig(), **rest)
