"""ICON turbdiff port (icon_turb_diffusion) vs the compiled ICON oracle (gfortran 10.2 -O0)
on the six banked turbdiff calls in ``.physics-validator/icon_oracle/turbdiff/banked``
(subprocess ``compare_port.py --libm --routine turbdiff``, as test_icon_turb_transfer)."""
import inspect
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from legoesm.atmosphere.physics.turbulence import icon_turb_diffusion as td
from legoesm.atmosphere.physics.turbulence import icon_turb_utilities as tu

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "turbdiff"


def _compare(*extra, bank=PV / "banked", routine="turbdiff"):
    env = dict(os.environ, JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu",
               XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp")
    r = subprocess.run([sys.executable, str(PV / "compare_port.py"), str(bank), "--libm",
                        "--routine", routine, *extra],
                       env=env, capture_output=True, text=True, timeout=1200)
    return r, [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT")]


def test_turbdiff_bitwise_vs_oracle():
    r, result = _compare()
    assert result == ["RESULT turbdiff: BITWISE_EQUAL"], r.stdout + r.stderr
    assert r.returncode == 0


def test_vert_smooth_bitwise_vs_oracle():
    bank = PV / "banked" / "smoothing"
    cases = json.loads((bank / "vert_smooth.json").read_text())
    assert [c["file"] for c in cases] == [
        "half_mask.npz", "full_no_optionals.npz", "implicit_mask.npz", "disabled_mask.npz",
        "two_interior.npz", "single_interior.npz",
    ]
    r, result = _compare(bank=bank, routine="vert_smooth")
    assert result == ["RESULT vert_smooth: BITWISE_EQUAL"], r.stdout + r.stderr
    assert r.returncode == 0


@pytest.mark.parametrize("mode", [1, 2])
def test_smoothed_turbdiff_bitwise_vs_oracle(mode):
    bank = PV / "banked" / "smoothing" / f"mode{mode}"
    cases = json.loads((bank / "calls" / "calls.json").read_text())["calls"]
    assert [c["file"] for c in cases] == (
        ["init.npz", "step.npz"] if mode == 1 else ["init.npz", "step.npz", "zero_mask.npz"])
    r, result = _compare("--frcsmot", "0.2", "--imode-frcsmot", str(mode),
                         bank=bank)
    assert result == ["RESULT turbdiff: BITWISE_EQUAL"], r.stdout + r.stderr
    assert r.returncode == 0


def test_wrong_turbdiff_is_caught():
    r, result = _compare("--mutant", "c_diff")
    assert len(result) == 1 and result[0].startswith("RESULT turbdiff: DIFFER"), \
        r.stdout + r.stderr
    assert r.returncode == 10


def _set_c_diff(d):
    j = json.loads((d / "calls.json").read_text())
    j["cfg"]["turb"]["c_diff"] = 0.3
    (d / "calls.json").write_text(json.dumps(j))


def _drop_vel_min(d):
    j = json.loads((d / "calls.json").read_text())
    del j["cfg"]["turb"]["vel_min"]
    (d / "calls.json").write_text(json.dumps(j))


def _drop_tprn(d):
    f = d / "05_turbdiff.npz"
    a = dict(np.load(f))
    del a["out_tprn"]
    np.savez(f, **a)


@pytest.mark.parametrize("tamper", [_set_c_diff, _drop_vel_min, _drop_tprn])
def test_invalid_bank_is_refused(tamper, tmp_path):
    """compare_port's validity gates (votes T2, X3, X4) fire: exit 11, not a verdict."""
    shutil.copytree(PV / "banked" / "calls", tmp_path / "calls")
    tamper(tmp_path / "calls")
    r, result = _compare(bank=tmp_path)
    assert len(result) == 1 and result[0].startswith("RESULT turbdiff: INVALID"), \
        r.stdout + r.stderr
    assert r.returncode == 11


@pytest.mark.parametrize("field,value", [("imode_tkediff", 1), ("ltkecon", True),
                                         ("imode_shshear", 1), ("c_diff", 0.0)])
def test_unported_path_raises(field, value):
    with pytest.raises(ValueError, match="turbdiff port covers only"):
        td.check_path(tu.IconTurbConfig()._replace(**{field: value}))



@pytest.mark.parametrize("nprv,ntur,ntim", [(1, 0, 2), (0, 1, 2), (0, 0, 2)])
def test_unported_time_levels_raise(nprv, ntur, ntim):
    """ICON's callers pass nprv = ntur = ntim = 1 only (vote X1); the check runs before
    any array is read, so the other arguments can be absent."""
    sig = inspect.signature(td.turbdiff).parameters
    rest = {k: None for k, p in sig.items()
            if p.kind is p.KEYWORD_ONLY and p.default is p.empty}
    rest.update(iini=0, dt_var=1.0, k1500m=1, nprv=nprv, ntur=ntur,
                tke=np.zeros((1, 3, ntim)))
    with pytest.raises(ValueError, match="nprv = ntur = 0 with one tke time level"):
        td.turbdiff(tu.IconTurbConfig(), **rest)


def test_init_refuses_step_only_inputs():
    """ICON's init call does not pass the step-only inputs (vote Y2); checked before any
    array is read."""
    sig = inspect.signature(td.turbdiff).parameters
    rest = {k: None for k, p in sig.items()
            if p.kind is p.KEYWORD_ONLY and p.default is p.empty}
    rest.update(iini=1, dt_var=1.0, k1500m=1, nprv=0, ntur=0, tke=np.zeros((1, 3, 1)),
                tket_hshr=np.zeros((1, 3)))
    with pytest.raises(ValueError, match="iini = 1 takes no"):
        td.turbdiff(tu.IconTurbConfig(), **rest)
