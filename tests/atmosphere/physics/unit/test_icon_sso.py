"""ICON sub-grid orography (mo_sso_cosmo) hard-form port vs the compiled ICON oracle.

Fixtures: ``.physics-validator/icon_oracle/sso_cosmo/banked/fixtures`` (inputs before /
outputs after the oracle call, banked by build_run_sso_oracle.sbatch; RULES.md there).
Bitwise needs glibc atan/sin/cos and no FMA contraction, so that comparison runs in a
subprocess with ``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'``
(``port/compare_port.py`` swaps the transcendental hooks for glibc host callbacks).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from legoesm.atmosphere.physics.gravity_wave_drag import icon_sso as isso  # noqa: E402
from legoesm.grids.topography import SSOFields  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "sso_cosmo"
FIX = PV / "banked" / "fixtures"
META = json.loads((FIX / "meta.json").read_text())
CASES = [k for k in META if k != "constants"]
_ENV = dict(os.environ, XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp",
            JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu")


def _compare(*extra):
    return subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(FIX), *extra],
                          capture_output=True, text=True, env=_ENV, timeout=1800)


def test_hard_form_bitwise_vs_oracle():
    r = _compare()
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT port")]
    assert r.returncode == 0 and line, r.stdout[-3000:] + r.stderr[-3000:]
    got, tot = line[-1].split(":")[1].split()[0].split("/")
    assert got == tot and int(tot) == 5 * len(CASES) + 1, line[-1]   # 5 outputs per call + lat mask
    ok, n = line[-1].rsplit(" ", 1)[1].split("/")
    assert ok == n and int(n) == 2 * len(CASES), line[-1]             # gamma floor, pvdis == 0


@pytest.mark.parametrize("mutant", ["phillips", "frcrith"])
def test_mutant_port_is_not_bitwise(mutant):
    r = _compare("--mutant", mutant)
    assert r.returncode == 4, r.stdout[-2000:] + r.stderr[-2000:]


def test_config_defaults_are_icon_namelist():
    c = isso.IconSSOConfig()
    assert (c.gkdrag, c.gkdrag_enh, c.gkwake, c.grcrit, c.grcrit_enh, c.gfrcrit, c.minsso_m,
            c.minsso_gwd_m, c.blockred) == (0.075, 0.075, 1.5, 0.25, 0.25, 0.4, 10.0, 0.0, 100.0)
    prm = META["l90_default"]["params"]
    assert prm == {k: getattr(c, k) for k in prm}
    assert isso.icon_sso_widths(c) == {k: 0.01 for k in isso.WIDTH_FIELDS}
    with pytest.raises(ValueError, match="crossing_rel_width"):
        isso.icon_sso_widths(c._replace(crossing_rel_width=-1.0))


def _inputs(case):
    z = np.load(FIX / f"{case}.npz")
    a = {k[3:]: jnp.asarray(z[k]) for k in z.files if k.startswith("in_")}
    return z, a


def _drag(a, case, cfg=None, **over):
    m, c = META[case], META["constants"]
    cfg = cfg or isso.IconSSOConfig(**m["params"])
    a = dict(a, **over)
    return isso.icon_sso_drag(
        a["p_full"], a["p_half"], a["geo_full"], a["T"], a["u"], a["v"],
        SSOFields(a["std"], a["gamma"], a["theta"], a["sigma"]), geo_sfc=a["geo_sfc"],
        lat_mask=a["lat_mask"], sfcfric_fac=a["sfcfric_fac"], dt=m["dt"], cfg=cfg,
        g=c["g"], R_d=c["R_d"], c_pd=c["c_pd"])


@pytest.mark.parametrize("case", CASES)
def test_column_momentum_budget(case):
    """Sign convention: taux_sfc = -sum(dudt dp)/g (flux 0 at the top), default widths."""
    _, a = _inputs(case)
    out = _drag(a, case)
    dp = np.diff(np.asarray(a["p_half"]), axis=1)
    g = META["constants"]["g"]
    for t, d in ((out.taux_sfc, out.dudt), (out.tauy_sfc, out.dvdt)):
        ref = -(np.asarray(d) * dp).sum(1) / g
        np.testing.assert_allclose(np.asarray(t), ref, rtol=1e-10, atol=1e-14)


def test_eager_matches_jit():
    case = "l90_default"
    _, a = _inputs(case)
    eager = _drag(a, case)
    jitted = jax.jit(lambda a: _drag(a, case))(a)
    for x, y in zip(eager, jitted):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=1e-12, atol=1e-18)


def test_flat_column_has_no_drag_and_envelope_at_surface():
    _, a = _inputs("l90_default")
    out = _drag(a, "l90_default")
    i = META["l90_default"]["columns"].index("flat")       # std 5 m < minsso
    assert not np.any(np.asarray(out.dudt[i])) and float(out.taux_sfc[i]) == 0.0
    assert int(out.k_envelope[i]) == a["T"].shape[1]


def test_too_few_levels_raise():
    _, a = _inputs("l60_enhanced")
    small = {k: (v[:, -5:] if v.ndim == 2 and k != "p_half" else v) for k, v in a.items()}
    small["p_half"] = a["p_half"][:, -6:]
    with pytest.raises(ValueError, match="nlev >= 6"):
        _drag(small, "l60_enhanced")
