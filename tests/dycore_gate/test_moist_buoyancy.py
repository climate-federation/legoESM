"""Tier 1, STRICT moist-buoyancy rule: every in-scope GATED atmosphere core
has a behavioural moist-buoyancy probe and it passes (moisture enters the
dynamics as the density temperature predicts; zero moisture is the dry
result bit for bit).  Open violations live in ``moist_pending.json``
(MOIST_PENDING, shrink-only) and run xfail(strict=True)."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from scripts.matrix.moist_buoyancy_probes import (
    EPS_V,
    MOIST_PROBES,
    density_temperature_rel,
    leg_q,
    measure,
    run_moist_probe,
    solver_id,
)
from tests.dycore_gate.checks import (
    MOIST_RATIO_HI,
    MOIST_RATIO_LO,
    check_moist_coverage,
    check_moist_legs,
    check_moist_pending_ratchet,
    check_moist_result,
    moist_gate_verdict,
    moist_probe_owner,
)
from tests.dycore_gate.registry import GATED, REGISTRY, Entry

HERE = Path(__file__).parent
REPO = HERE.parents[1]
PENDING_FILE = "moist_pending.json"
PENDING = json.loads((HERE / PENDING_FILE).read_text())["pending"]

#: MOIST_PENDING as introduced (2026-12-01): the JSON may only be a SUBSET
#: (entries and failure classes); shrink this with the JSON when a core is
#: fixed, never grow it
_BULK = ("q_c", "q_r", "q_i", "q_s", "q_g")
_KESSLER = ("q_c", "q_r")


def _legs(species):
    return (("vapour",) + tuple(f"condensate:{c}" for c in species)
            + ("mixed",))


FROZEN_MOIST_PENDING = {
    "moist_pe_spectral": _legs(_BULK),
    "moist_pe_latlon": _legs(_BULK),
    "moist_pe_mpas": _legs(_BULK),
    "moist_nh_spectral": _legs(_KESSLER),
    "moist_nh_mpas": _legs(_KESSLER),
    "moist_pe_cubed_sphere": _legs(_KESSLER)[1:],
    "moist_nh_cubed_sphere": _legs(_KESSLER)[1:] + ("dry_bitwise",),
}


def _all(species, *f, condensate=None):
    return {leg: (condensate if condensate and leg.startswith("condensate")
                  else f) for leg in _legs(species)}


#: the legs and gated (directly excited) response fields of every probe: a
#: probe dropping a leg, a species or a field is a gate change
FROZEN_MOIST_FIELDS = {
    "moist_pe_spectral": _all(_BULK, "div_hat"),
    "moist_pe_latlon": _all(_BULK, "u", "v"),
    "moist_pe_mpas": _all(_BULK, "u"),
    "moist_pe_cubed_sphere": _all(_KESSLER, "u", "v"),
    "moist_nh_cubed_sphere": _all(_KESSLER, "u", "v", "w"),
    "moist_nh_spectral": _all(_KESSLER, "div_hat", "w_hat"),
    "moist_nh_mpas": _all(_KESSLER, "u", "w", condensate=("w",)),
    "moist_nh_plane": _all(_BULK, "w"),
    "moist_nh_plane_spectral": _all(_BULK, "w"),
}
_PROBE_LEGS = {p: set(f) for p, f in FROZEN_MOIST_FIELDS.items()}

#: the reviewed moist-rule exclusions (registry key -> category); a new one
#: is a gate change (code-owner review), never a registry edit alone
_G = "legoesm.atmosphere.dynamics.gcm."
_O = "legoesm.ocean.dynamics."
FROZEN_MOIST_EXEMPT = {
    _G + "spectral_sw.SpectralShallowWaterModel": "no_thermodynamics",
    _G + "shallow_water_latlon_cgrid.CGridLatLonShallowWaterModel":
        "no_thermodynamics",
    _G + "shallow_water_mpas.MPASShallowWaterModel": "no_thermodynamics",
    "legoesm.core.fv3_duo_stepper.advance_duo_outer_step": "no_thermodynamics",
    _O + "ocean_model.OceanModel": "ocean",
    _O + "ocean_model_latlon_cgrid.LatLonCGridOceanModel": "ocean",
    _O + "ocean_model_mpas.MPASOceanModel": "ocean",
    _O + "spectral_ocean_pe.SpectralOceanModel": "ocean",
}


class MoistPending(AssertionError):
    """A held-open MOIST_PENDING violation (the only xfail-able failure)."""


# ---- coverage / registry ----------------------------------------------------

def test_every_in_scope_core_has_a_moist_probe():
    errs = check_moist_coverage(REGISTRY, set(MOIST_PROBES), PENDING,
                                _PROBE_LEGS)
    assert not errs, "\n".join(errs)


def test_every_moist_probe_is_owned_by_one_registry_entry():
    for p in MOIST_PROBES:
        moist_probe_owner(REGISTRY, p)
    assert set(FROZEN_MOIST_FIELDS) == set(MOIST_PROBES)


def test_moist_exemptions_are_frozen():
    got = {k: e.moist_exempt for k, e in REGISTRY.items()
           if e.moist_exempt is not None}
    assert got == FROZEN_MOIST_EXEMPT


def test_moist_pending_within_frozen():
    for p, item in PENDING.items():
        assert p in FROZEN_MOIST_PENDING, f"new MOIST_PENDING entry {p!r}"
        extra = set(item["fails"]) - set(FROZEN_MOIST_PENDING[p])
        assert not extra, f"MOIST_PENDING {p}: new classes {sorted(extra)}"


def _base_pending(ref: str):
    rel = f"tests/dycore_gate/{PENDING_FILE}"
    proc = subprocess.run(["git", "show", f"{ref}:{rel}"], cwd=REPO,
                          capture_output=True, text=True)
    if proc.returncode != 0:
        if "exists on disk, but not in" in proc.stderr or \
                "does not exist in" in proc.stderr:
            return None                     # first introduction of the file
        raise RuntimeError(f"git show {ref}:{rel} failed: {proc.stderr}")
    return json.loads(proc.stdout)["pending"]


def test_moist_pending_only_shrinks_against_base():
    ref = os.environ.get("DYCORE_GATE_BASE_REF")
    if not ref:
        pytest.skip("DYCORE_GATE_BASE_REF unset (CI sets it)")
    base = _base_pending(ref)
    if base is None:
        pytest.skip(f"{PENDING_FILE} not on {ref} yet (introducing commit)")
    errs = check_moist_pending_ratchet(base, PENDING)
    assert not errs, "\n".join(errs)


# ---- the probes -------------------------------------------------------------

def _param(name):
    if name in PENDING:
        return pytest.param(name, marks=pytest.mark.xfail(
            strict=True, raises=MoistPending,
            reason=f"MOIST_PENDING ({PENDING[name]['branch']}): "
                   f"{PENDING[name]['reason']}"))
    return name


@pytest.mark.parametrize("name", [_param(n) for n in sorted(MOIST_PROBES)])
def test_moist_probe(name):
    assert jax.config.jax_enable_x64, "run the gate with JAX_ENABLE_X64=1"
    result = run_moist_probe(name)
    print(json.dumps(result.as_dict(), default=str))
    verdict, msgs = moist_gate_verdict(
        check_moist_result(result, REGISTRY, FROZEN_MOIST_FIELDS[name]),
        PENDING.get(name), result)
    if verdict == "xfail":
        raise MoistPending("\n".join(msgs))
    assert verdict == "pass", "\n".join(msgs)


# ---- planted failures ---------------------------------------------------------

_SPECIES = ("q_c", "q_r")


class _FakeConfig(NamedTuple):
    mode: str = "correct"
    moist: bool = True


class _FakeState(NamedTuple):
    T: jax.Array       # (n,) temperature [K]
    q: jax.Array       # (n, nslot) [q_v, q_c, q_r] or (n, 0) dry
    w: jax.Array       # (n,) vertical velocity [m/s]


_T_REF = 280.0      # [K] the toy's fixed buoyancy reference


class FakeMoistCore:
    """A one-row toy 'dycore': w += dt * g * (T_rho - mean T_rho) / T_REF,
    with the density temperature computed per ``config.mode``."""

    def __init__(self, config: _FakeConfig):
        self.config = config

    def step(self, state, dt):
        from legoesm import constants
        T, q = state.T, state.q
        z = jnp.zeros_like(T)
        qv = q[:, 0] if q.shape[1] > 0 else z
        qc = q[:, 1] if q.shape[1] > 1 else z
        qr = q[:, 2] if q.shape[1] > 2 else z
        m = self.config.mode
        if not self.config.moist or m == "passive":
            Tr = T
        elif m in ("correct", "not_bitwise"):
            Tr = T * (1.0 + EPS_V * qv - qc - qr)
        elif m == "wrong_sign":
            Tr = T * (1.0 - EPS_V * qv + qc + qr)
        elif m == "rv_over_rd":        # R_v/R_d where R_v/R_d - 1 belongs
            Tr = T * (1.0 + qv / constants.epsilon - qc - qr)
        elif m == "no_condensate":
            Tr = T * (1.0 + EPS_V * qv)
        elif m == "cloud_only":        # loads q_c, forgets rain
            Tr = T * (1.0 + EPS_V * qv - qc)
        elif m == "cloud_twice":       # slot bug: reads q_c where q_r is
            Tr = T * (1.0 + EPS_V * qv - qc - qc)
        elif m == "drop_loading_when_moist":
            Tr = T * (1.0 + EPS_V * qv
                      - jnp.where(jnp.any(qv > 0.0), 0.0, 1.0) * (qc + qr))
        else:
            raise ValueError(m)
        b = constants.g * (Tr - jnp.mean(Tr)) / _T_REF
        if self.config.moist and m == "not_bitwise":
            b = b + 1e-12            # the moist arm drifts off the dry one
        return state._replace(w=state.w + dt * b, T=T)


_FAKE_KEY = solver_id(FakeMoistCore)
_FAKE_REG = {_FAKE_KEY: Entry(GATED, {"": ("p_fake",)}, None,
                              moist={"": ("moist_fake",)})}
_FAKE_FIELDS = _all(_SPECIES, "w")


def _fake_result(mode, add_bug=False):
    n = 32
    x = np.arange(n) / n
    pat = 0.5 * (np.cos(2 * np.pi * x) + 1.0)
    T0 = 280.0 + 5.0 * np.sin(2 * np.pi * x)
    dry = _FakeState(T=jnp.asarray(T0), q=jnp.zeros((n, 0)),
                     w=jnp.zeros(n))
    base = dry._replace(q=jnp.zeros((n, 3)))

    def add(st, leg):
        qd = leg_q(leg, pat, _SPECIES)
        st = st._replace(q=jnp.asarray(np.stack(
            [qd["q_v"]] + [qd[c] for c in _SPECIES], axis=-1)))
        return st._replace(T=st.T + 0.1) if add_bug else st

    def dry_eq(st, leg, amp):
        rel = density_temperature_rel(leg_q(leg, pat, _SPECIES, amp), _SPECIES)
        return st._replace(T=st.T * (1.0 + jnp.asarray(rel)))

    return measure(
        "moist_fake", model=FakeMoistCore(_FakeConfig(mode=mode)),
        dry_model=FakeMoistCore(_FakeConfig(mode=mode, moist=False)),
        base=base, dry_base=dry, dt=10.0, add_moisture=add,
        dry_equivalent=dry_eq,
        dynamics=lambda s: {"w": s.w, "T": s.T},
        response_fields={"vapour": ("w",), "condensate": ("w",),
                         "mixed": ("w",)},
        condensate=_SPECIES, convention="hydrostatic", variant="toy")


def _failing_classes(mode):
    out = check_moist_result(_fake_result(mode), _FAKE_REG, _FAKE_FIELDS)
    return {c for c, msgs in out.items() if msgs}


def test_planted_correct_fake_core_passes():
    r = _fake_result("correct")
    assert _failing_classes("correct") == set()
    for leg in r.legs.values():
        assert abs(leg["w"]["ratio"] - 1.0) < 1e-9
    assert r.resolvable and r.dry_bitwise


@pytest.mark.parametrize("mode,expect", [
    ("passive", {"vapour", "condensate:q_c", "condensate:q_r", "mixed"}),
    ("wrong_sign", {"vapour", "condensate:q_c", "condensate:q_r", "mixed"}),
    ("rv_over_rd", {"vapour", "mixed"}),
    ("no_condensate", {"condensate:q_c", "condensate:q_r", "mixed"}),
    ("cloud_only", {"condensate:q_r", "mixed"}),
    ("cloud_twice", {"condensate:q_c", "condensate:q_r", "mixed"}),
    ("drop_loading_when_moist", {"mixed"}),
    ("not_bitwise", {"dry_bitwise"}),
])
def test_planted_moist_failures(mode, expect):
    assert _failing_classes(mode) == expect


def test_planted_magnitude_bounds_are_tight_enough():
    # R_v/R_d in place of 1/eps - 1 is the classic factor-2.65 slip
    r = _fake_result("rv_over_rd").legs["vapour"]["w"]["ratio"]
    assert abs(r - (1.0 + EPS_V) / EPS_V) < 0.01 and r > MOIST_RATIO_HI
    assert MOIST_RATIO_LO > 0.0          # passive (ratio 0) can never pass


def test_planted_moisture_builder_touching_dry_state_errors():
    with pytest.raises(RuntimeError, match="changed dry prognostics"):
        _fake_result("passive", add_bug=True)


def test_planted_wrong_solver_identity_or_fields_fails():
    reg = {"legoesm.x.Other": _FAKE_REG[_FAKE_KEY]}
    assert check_moist_result(_fake_result("correct"), reg,
                              _FAKE_FIELDS)["probe"]
    out = check_moist_result(_fake_result("correct"), _FAKE_REG,
                             {**_FAKE_FIELDS, "mixed": ("w", "T")})
    assert out["probe"]
    no_species = {k: v for k, v in _FAKE_FIELDS.items()
                  if k != "condensate:q_r"}
    assert check_moist_result(_fake_result("correct"), _FAKE_REG,
                              no_species)["probe"]
    assert check_moist_legs("x", ("vapour", "mixed"))


def test_planted_nonfinite_or_reshaped_step_errors():
    from scripts.matrix.moist_buoyancy_probes import _finite, _schema
    with pytest.raises(FloatingPointError):
        _finite("x", "a step", {"T": np.array([1.0, np.nan])})
    with pytest.raises(TypeError):
        _finite("x", "a step", {"T": np.ones(3, np.float32)})
    ref = _schema({"T": np.ones(3)})
    with pytest.raises(ValueError):
        _finite("x", "a step", {"T": np.ones((1, 3))}, ref)


def test_planted_missing_probe_fails():
    reg = {"legoesm.atmosphere.dynamics.gcm.new_pe.NewPE":
           Entry(GATED, {"": ("pe_new",)}, "latlon")}
    errs = check_moist_coverage(reg, set(MOIST_PROBES), {}, {})
    assert any("without a moist-buoyancy probe" in e for e in errs)
    reg = {"legoesm.atmosphere.dynamics.gcm.new_pe.NewPE":
           Entry(GATED, {"": ("pe_new",)}, "latlon",
                 moist={"": ("moist_nonexistent",)})}
    errs = check_moist_coverage(reg, set(MOIST_PROBES), {}, {})
    assert any("unknown moist probe" in e for e in errs)


@pytest.mark.parametrize("entry,expect", [
    (Entry(GATED, {"": ("pe_new",)}, None, moist_exempt="no_thermodynamics"),
     "more than shallow water"),
    (Entry(GATED, {"": ("pe_new",)}, None, moist_exempt="ocean"),
     "outside legoesm.ocean"),
    (Entry(GATED, {"": ("pe_new",)}, None, moist_exempt="dry_is_fine"),
     "not one of"),
    (Entry(GATED, {"hydrostatic=True": ("pe_new",),
                   "hydrostatic=False": ("nh_new",)}, None,
           moist={"hydrostatic=True": ("moist_pe_latlon",)}),
     "!= conservation probe variants"),
])
def test_planted_bad_moist_scope_fails(entry, expect):
    errs = check_moist_coverage(
        {"legoesm.atmosphere.dynamics.gcm.new.NewCore": entry},
        set(MOIST_PROBES), {}, {})
    assert any(expect in e for e in errs), errs


def _held(fails, **kw):
    return {"fails": list(fails), "branch": "work/moist-buoyancy",
            "reason": "x", **kw}


_ALL_LEGS = ("vapour", "condensate:q_c", "condensate:q_r", "mixed")


def test_planted_pending_verdicts():
    held = _held(_ALL_LEGS, held_ratio={leg: 0.0 for leg in _ALL_LEGS})
    passive = _fake_result("passive")
    fails = check_moist_result(passive, _FAKE_REG, _FAKE_FIELDS)
    assert moist_gate_verdict(fails, held, passive)[0] == "xfail"
    assert moist_gate_verdict(fails, None, passive)[0] == "fail"
    # a held PASSIVE leg that starts responding wrongly fails hard
    wrong = _fake_result("wrong_sign")
    wfails = check_moist_result(wrong, _FAKE_REG, _FAKE_FIELDS)
    assert moist_gate_verdict(wfails, held, wrong)[0] == "fail"
    # a non-passive held signature (ratio AND cosine) must be kept
    nocond = _fake_result("no_condensate")
    nfails = check_moist_result(nocond, _FAKE_REG, _FAKE_FIELDS)
    m = nocond.legs["mixed"]["w"]
    sig = _held(_ALL_LEGS[1:], held_ratio={
        "condensate:q_c": 0.0, "condensate:q_r": 0.0,
        "mixed": {"w": [m["ratio"], m["cos"]]}})
    assert moist_gate_verdict(nfails, sig, nocond)[0] == "xfail"
    for bad in ([0.5, m["cos"]], [m["ratio"], m["cos"] - 0.5]):
        moved = {**sig, "held_ratio": {**sig["held_ratio"],
                                       "mixed": {"w": bad}}}
        assert moist_gate_verdict(nfails, moved, nocond)[0] == "fail"
    # fixed core -> pass (xfail strict turns it into XPASS = failure)
    ok = _fake_result("correct")
    okf = check_moist_result(ok, _FAKE_REG, _FAKE_FIELDS)
    assert moist_gate_verdict(okf, held, ok)[0] == "pass"
    # half fixed -> fail: the fixed classes must leave MOIST_PENDING
    cloud = _fake_result("cloud_only")
    cf = check_moist_result(cloud, _FAKE_REG, _FAKE_FIELDS)
    assert moist_gate_verdict(cf, held, cloud)[0] == "fail"
    # a probe error or a class not held open is never xfail
    assert moist_gate_verdict({**fails, "probe": ["boom"]}, held,
                              passive)[0] == "fail"
    assert moist_gate_verdict({**fails, "dry_bitwise": ["d"]}, held,
                              passive)[0] == "fail"


def test_planted_pending_dry_bitwise_signature():
    nb = _fake_result("not_bitwise")
    f = check_moist_result(nb, _FAKE_REG, _FAKE_FIELDS)
    d = nb.dry_maxdiff["w"]
    assert min(d) > 0 and set(nb.dry_maxdiff) == {"w"}
    held = _held(["dry_bitwise"], held_ratio={}, held_dry={"w": d})
    assert moist_gate_verdict(f, held, nb)[0] == "xfail"
    for hd in ({"w": [d[0] / 3.0, d[1]]}, {"w": [d[0], d[1] / 3.0]},
               {"T": d}):
        assert moist_gate_verdict(f, {**held, "held_dry": hd}, nb)[0] == "fail"


def test_planted_pending_ratchet():
    base = {"a": {"fails": ["vapour", "mixed", "dry_bitwise"],
                  "held_ratio": {"vapour": 0.0, "mixed": {"u": [-1.5, -1.0]}},
                  "held_dry": {"u": [1e-12, 1e-13]}}}
    assert check_moist_pending_ratchet(base, {}) == []
    assert check_moist_pending_ratchet(base, {"a": {
        "fails": ["vapour"], "held_ratio": {"vapour": 0.0}}}) == []
    assert check_moist_pending_ratchet(base, {"a": {
        **base["a"], "held_dry": {"u": [5e-13, 1e-13]}}}) == []
    assert check_moist_pending_ratchet(
        base, {"b": {"fails": ["vapour"]}})
    assert check_moist_pending_ratchet(
        base, {"a": {**base["a"], "fails": ["vapour", "condensate:q_c"]}})
    assert check_moist_pending_ratchet(base, {"a": {
        **base["a"], "held_ratio": {"vapour": 0.0,
                                    "mixed": {"u": [-1.0, -1.0]}}}})
    assert check_moist_pending_ratchet(base, {"a": {
        **base["a"], "held_dry": {"u": [2e-12, 1e-13]}}})
    assert check_moist_pending_ratchet(base, {"a": {
        **base["a"], "held_dry": {"u": [1e-12, 1e-13], "v": [1.0, 1.0]}}})
    legacy = {"a": {**base["a"], "held_dry": {"u": 1e-12}}}
    assert check_moist_pending_ratchet(legacy, base) == []
    assert check_moist_pending_ratchet(legacy, {"a": {
        **base["a"], "held_dry": {"u": [2e-12, 1e-13]}}})


def test_planted_bad_pending_entry_fails():
    errs = check_moist_coverage(REGISTRY, set(MOIST_PROBES), {
        "moist_pe_latlon": {"fails": ["vapour"], "branch": "main",
                            "reason": "", "held_ratio": {}},
        "moist_nh_mpas": {"fails": ["dry_bitwise"], "branch":
                          "work/moist-buoyancy", "reason": "x",
                          "held_ratio": {}},
        "moist_ghost": {"fails": ["everything"], "branch":
                        "work/moist-buoyancy", "reason": "x"}}, _PROBE_LEGS)
    joined = "\n".join(errs)
    assert "tracking branch" in joined and "no reason" in joined
    assert "moist_ghost" in joined and "non-empty subset" in joined
    assert "held_ratio" in joined
    assert "moist_nh_mpas: held_dry" in joined
    # a dry_bitwise-only entry with its signature and no held leg is valid
    ok = check_moist_coverage(REGISTRY, set(MOIST_PROBES), {
        "moist_nh_mpas": {"fails": ["dry_bitwise"], "branch":
                          "work/moist-buoyancy", "reason": "x",
                          "held_ratio": {}, "held_dry": {"w": [1e-12, 1e-13]}}},
        _PROBE_LEGS)
    assert ok == []
