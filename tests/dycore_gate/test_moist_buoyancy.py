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
    driver_route_selection_failures,
    driver_route_verdict_failures,
    moist_gate_verdict,
    moist_probe_owner,
    mpas_driver_dry_failures,
    route_pending,
)
from tests.dycore_gate.registry import DRIVER_ROWS, GATED, REGISTRY, Entry

HERE = Path(__file__).parent
REPO = HERE.parents[1]
PENDING_FILE = "moist_pending.json"
PENDING = json.loads((HERE / PENDING_FILE).read_text())["pending"]

#: MOIST_PENDING as introduced (2026-12-01): the JSON may only be a SUBSET
#: (entries and failure classes); shrink this with the JSON when a core is
#: fixed, never grow it
_BULK = ("q_c", "q_r", "q_i", "q_s", "q_g", "q_h")
_STANDARD = ("q_c", "q_r", "q_i", "q_s", "q_g")
_KESSLER = ("q_c", "q_r")


def _legs(species):
    return (("vapour",) + tuple(f"condensate:{c}" for c in species)
            + ("mixed",))


#: shrunk 2026-12-13 after #2756 (moisture in buoyancy) merged: the
#: spectral, lat-lon and MPAS PE and the spectral and MPAS NH direct probes
#: pass.  Shrunk 2026-12-22: on float64-built grids the spectral and MPAS PE
#: spectral driver route is bitwise dry too; MPAS driver parity is bounded
#: by measured field/step roundoff, so its machine-dependent hold is gone
FROZEN_MOIST_PENDING = {
    "moist_pe_cubed_sphere": _legs(_KESSLER)[1:],
    "moist_nh_cubed_sphere": _legs(_KESSLER)[1:],
}


def _all(species, *f, condensate=None):
    return {leg: (condensate if condensate and leg.startswith("condensate")
                  else f) for leg in _legs(species)}


#: the legs and gated (directly excited) response fields of every probe: a
#: probe dropping a leg, a species or a field is a gate change
FROZEN_MOIST_FIELDS = {
    "moist_pe_spectral": _all(_BULK, "div_hat"),
    "moist_pe_speedy": _all(_BULK, "div_hat"),
    "moist_pe_latlon": _all(_BULK, "u", "v"),
    "moist_pe_mpas": _all(_BULK, "u"),
    "moist_pe_cubed_sphere": _all(_KESSLER, "u", "v"),
    "moist_nh_cubed_sphere": _all(_KESSLER, "u", "v", "w"),
    "moist_nh_spectral": _all(_KESSLER, "div_hat", "w_hat"),
    "moist_nh_mpas": _all(_KESSLER, "u", "w", condensate=("w",)),
    "moist_nh_icon": _all(_KESSLER, "vn", "w"),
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


#: the driver routes' extra held classes as introduced (shrink only).
#: Emptied 2026-12-22 (see FROZEN_MOIST_PENDING)
FROZEN_ROUTE_PENDING: dict[str, tuple[str, ...]] = {}


#: the driver-state holds as introduced (shrink only).  Emptied
#: 2026-12-14: the lat-lon driver lane now carries its moisture in the
#: dycore state (test_latlon_production_step_moisture_in_buoyancy)
FROZEN_DRIVER_STATE_PENDING: frozenset = frozenset()


def test_moist_pending_within_frozen():
    for p, item in PENDING.items():
        assert p in FROZEN_MOIST_PENDING, f"new MOIST_PENDING entry {p!r}"
        extra = set(item["fails"]) - set(FROZEN_MOIST_PENDING[p])
        assert not extra, f"MOIST_PENDING {p}: new classes {sorted(extra)}"
        dr = set((item.get("driver_route") or {}).get("fails", []))
        extra = dr - set(FROZEN_ROUTE_PENDING.get(p, ()))
        assert not extra, f"MOIST_PENDING {p} route: new {sorted(extra)}"
        assert not item.get("driver_state") or \
            p in FROZEN_DRIVER_STATE_PENDING, \
            f"MOIST_PENDING {p}: new driver_state hold"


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
    if PENDING.get(name, {}).get("fails"):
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


# ---- driver route ------------------------------------------------------------

#: every driver-supported row of an in-scope core -> (its direct moist
#: probe, the reviewed ``{field: (dry deck value, moist deck value)}`` of
#: the factory's dry and moist (Kessler) decks; the two products' configs
#: may differ in NO other field).  Reviewed: FV3 duo flips ``moist``
#: (component_factory: ``moist=(microphysics == "kessler")``); the plane's
#: moist buoyancy is on in both decks (production default); the other
#: cores have no moist switch (moisture handling is intrinsic to the step).
DRIVER_MOIST_ROUTES = {
    ("hydrostatic", "spectral", "gaussian"): ("moist_pe_spectral", {}),
    ("hydrostatic", "speedy", "gaussian"): ("moist_pe_speedy", {}),
    ("hydrostatic", "finite_volume", "latlon"): ("moist_pe_latlon", {}),
    ("hydrostatic", "centered", "latlon"): ("moist_pe_latlon", {}),
    ("hydrostatic", "latlon_cgrid", "latlon"): ("moist_pe_latlon", {}),
    ("hydrostatic", "mpas", "mpas"): ("moist_pe_mpas", {}),
    ("hydrostatic", "fv3_duo", "cubed_sphere"):
        ("moist_pe_cubed_sphere", {"moist": (False, True)}),
    ("nonhydrostatic", "spectral", "gaussian"): ("moist_nh_spectral", {}),
    ("nonhydrostatic", "mpas", "mpas"): ("moist_nh_mpas", {}),
    ("nonhydrostatic", "icon", "mpas"): ("moist_nh_icon", {}),
    ("nonhydrostatic", "plane", "plane"):
        ("moist_nh_plane", {"moist_buoyancy": (True, True)}),
}
#: the direct probes' horizontal decks where they differ from the factory
#: tests' minimal ones (test_factory_products._RES): the route builds the
#: factory products ON the probe's grid, so the resolution-scaled
#: diffusion the factory selects is the one that grid runs with.  Measured
#: 2026-12-13 (with work/moist-buoyancy merged, i.e. non-zero winds after
#: the first step): the MPAS PE product built for the level-2 mesh
#: (nu_del4 1.0e20 m^4/s) and stepped on the probe's level-4 mesh at
#: dt 300 s blows up on the second step (max|u| 2.1e11 m/s, p_s < 0).
#: Gaussian T21 and cube C12 already match.
ROUTE_DECK_RES = {"latlon": 36, "mpas": 4}

#: rows whose moist (Kessler) driver deck carries a different tracer layout
#: than the direct probe: the route re-runs the probe in the driver's
#: layout (the plane's direct probe uses seven bulk slots, including
#: explicitly declared hail; Kessler runs three). PE Kessler products
#: declare the five standard condensates, without an option hail tracer.
DRIVER_ROUTE_LAYOUT = {
    ("nonhydrostatic", "plane", "plane"): "kessler",
    ("hydrostatic", "spectral", "gaussian"): "standard",
    ("hydrostatic", "centered", "latlon"): "standard",
    ("hydrostatic", "finite_volume", "latlon"): "standard",
    ("hydrostatic", "latlon_cgrid", "latlon"): "standard",
    ("hydrostatic", "mpas", "mpas"): "standard",
}

#: in-scope rows the driver REFUSES to run moist (no moist driver route):
#: row -> the refusal text.  If the driver starts accepting one, this test
#: fails and a driver-route probe must be added.
DRIVER_MOIST_REFUSED = {
    ("nonhydrostatic", "fv3_duo", "cubed_sphere"): "hydrostatic-only",
}


def test_every_in_scope_driver_row_has_a_moist_route():
    want = {row for row, (key, _) in DRIVER_ROWS.items()
            if REGISTRY[key].moist}
    assert set(DRIVER_MOIST_ROUTES) | set(DRIVER_MOIST_REFUSED) == want
    assert not set(DRIVER_MOIST_ROUTES) & set(DRIVER_MOIST_REFUSED)
    for row, (probe, _) in DRIVER_MOIST_ROUTES.items():
        key, variant = DRIVER_ROWS[row]
        assert moist_probe_owner(REGISTRY, probe) == (key, variant), row


@pytest.mark.parametrize("row", sorted(DRIVER_MOIST_REFUSED),
                         ids=lambda r: "-".join(r))
def test_driver_refuses_uncovered_moist_rows(row):
    from tests.dycore_gate.test_factory_products import _build
    with pytest.raises(ValueError, match=DRIVER_MOIST_REFUSED[row]):
        _build(row, "kessler")


@pytest.mark.parametrize("row", sorted(DRIVER_MOIST_ROUTES),
                         ids=lambda r: "-".join(r))
def test_driver_route_selects_the_moist_arm(row):
    """The production factory, given a moist physics deck (Kessler),
    builds the registered core with the moist arm selected; that config
    (and the dry deck's, for the zero-moisture parity) run through the
    FULL direct probe on its deck must get the direct probe's verdict
    (pass, or the same held failure signatures)."""
    from tests.dycore_gate.test_factory_products import _build, product_failures
    assert jax.config.jax_enable_x64, "run the gate with JAX_ENABLE_X64=1"
    probe, selection = DRIVER_MOIST_ROUTES[row]
    res = ROUTE_DECK_RES.get(row[2])
    dry, moist = _build(row, "none", res), _build(row, "kessler", res)
    errs = product_failures(row, moist)
    errs += driver_route_selection_failures(row, dry, moist, selection)
    assert not errs, "\n".join(errs)
    kw, fields = {}, FROZEN_MOIST_FIELDS[probe]
    if row in DRIVER_ROUTE_LAYOUT:
        layout = DRIVER_ROUTE_LAYOUT[row]
        if layout == "standard":
            # Fixed expectation, not inferred from whatever the product loads.
            assert moist.config.condensate_species == _STANDARD
            species = _STANDARD
        else:
            assert layout == "kessler" and probe not in PENDING
            species = _KESSLER
        kw = {"layout": layout}
        fields = _all(species, *fields["vapour"])
    result = MOIST_PROBES[probe](cfg=moist.config, dry_cfg=dry.config, **kw)
    print(json.dumps(result.as_dict(), default=str))
    verdict, msgs = moist_gate_verdict(
        check_moist_result(result, REGISTRY, fields, driver_route=True),
        route_pending(PENDING.get(probe)), result)
    errs = driver_route_verdict_failures(verdict, PENDING.get(probe), msgs)
    assert not errs, "\n".join(errs)


# ---- the driver-initialized state (the factory product, the driver's IC) ---

#: in-scope rows whose ``ModelDriver.setup()`` (Kessler deck) yields no state
#: the factory product's class step can consume: row -> (exception, text).
#: Measured 2026-12-02 on main: the driver initializes a HYDROSTATIC state
#: container for the NH spectral and NH MPAS rows (the NH class step reads
#: ``jrho_prime_hat`` / ``rho_prime``), and refuses the plane grid in
#: setup.  Pre-existing driver gaps, outside the gate; if one starts
#: working this test fails until the row is checked like the others.
DRIVER_STATE_UNAVAILABLE = {
    ("nonhydrostatic", "plane", "plane"):
        (ValueError, "unknown grid_type 'plane'"),
    ("nonhydrostatic", "spectral", "gaussian"):
        (AttributeError, "jrho_prime_hat"),
    ("nonhydrostatic", "mpas", "mpas"): (AttributeError, "rho_prime"),
    # #2754: the ModelDriver runs ICON-NH only on its column lane
    # (refuse_unwired_driver_lane); setup refuses the bare core
    ("nonhydrostatic", "icon", "mpas"):
        (NotImplementedError, "only on its column lane"),
}
#: rows whose setup() itself raises the DRIVER_STATE_UNAVAILABLE refusal
DRIVER_SETUP_REFUSED = frozenset({("nonhydrostatic", "plane", "plane"),
                                  ("nonhydrostatic", "icon", "mpas")})
#: rows whose production lane keeps the moisture in its OWN carry and puts
#: it into the dycore state inside the compiled step
#: (``_rebuild_state(advect_moisture=True)``): checked through the
#: production segment (test_latlon_production_step_moisture_in_buoyancy),
#: not through the driver's between-steps state
DRIVER_PRODUCTION_STEP_ROWS = frozenset({
    ("hydrostatic", "finite_volume", "latlon"),
    ("hydrostatic", "centered", "latlon"),
    ("hydrostatic", "latlon_cgrid", "latlon"),
})


def _driver_state_pending(probe) -> bool:
    return bool((PENDING.get(probe) or {}).get("driver_state"))


def _driver_state_param(row):
    probe = DRIVER_MOIST_ROUTES[row][0]
    if _driver_state_pending(probe):
        return pytest.param(row, marks=pytest.mark.xfail(
            strict=True, raises=MoistPending,
            reason=f"MOIST_PENDING ({PENDING[probe]['branch']}): the driver "
                   f"state carries no moisture"))
    return row


def _driver_moisture(row, state, names, grid):
    """The moisture slots the driver-initialized dycore state carries
    (``None``: none), in grid space."""
    if row[1] == "fv3_duo":
        q = state.get("q") if isinstance(state, dict) else None
        if not q:
            return None
        if len(q) != len(names):
            return {f"slot{i}": a for i, a in enumerate(q)}
        n, ng = grid.n, grid.ng
        return {k: q[i][:, ng:ng + n, ng:ng + n, :]
                for i, k in enumerate(names)}
    tr = getattr(state, "tracers", None)
    return None if tr is None else dict(tr)


def _leaves_finite(state) -> list[str]:
    bad = []
    for path, leaf in jax.tree_util.tree_leaves_with_path(state):
        a = np.asarray(getattr(leaf, "data", leaf))
        if a.dtype.kind in "fc" and not np.all(np.isfinite(a)):
            bad.append(jax.tree_util.keystr(path))
    return bad


@pytest.mark.parametrize("row", [_driver_state_param(r)
                                 for r in sorted(DRIVER_MOIST_ROUTES)
                                 if r not in DRIVER_PRODUCTION_STEP_ROWS],
                         ids=lambda r: "-".join(r))
def test_driver_initialized_state_carries_and_keeps_moisture(row, tmp_path, request):
    """``ModelDriver(<Kessler deck>).setup()``: the driver's dycore is the
    factory product (same class, variant and config digest), and its OWN
    initialized state carries the driver's tracer layout
    (``moisture_registry_for("kessler")``: q_v, q_c, q_r).  The product's
    class step, driven twice from that state, keeps every prognostic
    finite and returns the moisture finite, non-negative and not zeroed or
    dropped (``_moisture_checked``)."""
    from legoesm.driver.model_driver import ModelDriver

    from scripts.matrix.conservation_probes import config_digest
    from scripts.matrix.moist_buoyancy_probes import (
        MOIST_RETAIN_TOL,
        MOIST_RETAIN_TOL_FIRST,
        _moisture_checked,
    )
    from tests.dycore_gate.test_factory_products import (
        _build,
        deck_config,
        product_failures,
    )
    assert jax.config.jax_enable_x64, "run the gate with JAX_ENABLE_X64=1"
    model_type, disc, grid_type = row
    # the SAME deck as the factory product (SPEEDY: T30/L8, 2400 s, no
    # fixer); the driver builds its grid and levels from it
    cfg = deck_config(row, "kessler")
    unavailable = DRIVER_STATE_UNAVAILABLE.get(row)
    from legoesm.core.precision import get_policy, set_policy
    # ModelDriver.setup() installs the deck's precision policy process-wide;
    # restore it afterwards so no later test builds under a leaked policy
    prev = get_policy()
    request.addfinalizer(lambda: set_policy(prev))
    d = ModelDriver(cfg, output_dir=str(tmp_path))
    if row in DRIVER_SETUP_REFUSED:
        with pytest.raises(unavailable[0], match=unavailable[1]):
            d.setup()
        return
    d.setup()
    m = d.model
    errs = product_failures(row, m)
    product = _build(row, "kessler")
    if config_digest(getattr(m, "config", None)) != \
            config_digest(getattr(product, "config", None)):
        errs.append(f"{row}: the driver's dycore config differs from the "
                    f"factory product's")
    assert not errs, "\n".join(errs)
    state = d._fv3_duo_fresh_ic() if disc == "fv3_duo" else d.state
    dt = float(d.config.dycore.dt)
    if unavailable is not None:
        with pytest.raises(unavailable[0], match=unavailable[1]):
            type(m).step(m, state, dt)
        return
    names = tuple(d.tracer_registry.names)
    assert names == ("q_v",) + _KESSLER, names
    q0 = _driver_moisture(row, state, names, getattr(m, "grid", None))
    if q0 is None:
        probe = DRIVER_MOIST_ROUTES[row][0]
        msg = (f"{row}: the driver-initialized dycore state carries NO "
               f"moisture (the driver holds {names} outside the dycore "
               f"state): moisture is passive in this lane")
        if _driver_state_pending(probe):
            raise MoistPending(msg)
        pytest.fail(msg)
    assert sorted(q0) == sorted(names), (row, sorted(q0))
    assert float(np.max(np.asarray(getattr(q0["q_v"], "data", q0["q_v"])))) \
        > 0.0, f"{row}: the driver initialized no vapour"
    st, q_prev = state, q0
    for k, tol in ((1, MOIST_RETAIN_TOL_FIRST), (2, MOIST_RETAIN_TOL)):
        st = type(m).step(m, st, dt)
        bad = _leaves_finite(st)
        assert not bad, f"{row}: non-finite {bad} after driver step {k}"
        q = _driver_moisture(row, st, names, getattr(m, "grid", None))
        _moisture_checked(f"driver {row}", f"driver step {k}", q_prev, q,
                          tol)
        q_prev = q


def _production_run(row, tmp_path, n_steps: int, compiled: bool = True):
    """``ModelDriver(<Kessler deck of row>)`` run for ``n_steps`` through
    its production ``run(compiled=...)`` (the compiled-segment lane, or
    the per-step lane), traced afresh (no cached trace of an earlier
    variant).  Returns ``(driver, initial q_v, final state, final
    tracers)``."""
    from legoesm.driver.model_driver import ModelDriver

    from tests.dycore_gate.test_factory_products import deck_config
    jax.clear_caches()
    cfg = deck_config(row, "kessler")
    cfg = cfg._replace(days=n_steps * float(cfg.dycore.dt) / 86400.0)
    d = ModelDriver(cfg, output_dir=str(tmp_path))
    d.setup()
    q0 = np.asarray(d.tracers["q_v"])
    assert d.run(compiled=compiled) == "COMPLETED", row
    return d, q0, d.state, {k: np.asarray(v) for k, v in d.tracers.items()
                            if v is not None}


def _rms_moved(a, b, what):
    """``rms(a - b)`` must exceed :data:`RESOLVE_ULPS` ulps of ``max|a|``
    (both fields finite: a blown-up control is not "movement")."""
    from scripts.matrix.moist_buoyancy_probes import RESOLVE_ULPS
    a, b = np.asarray(a), np.asarray(b)
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(b)), (
        f"{what}: non-finite field")
    diff = float(np.sqrt(np.mean((a - b) ** 2)))
    floor = RESOLVE_ULPS * np.finfo(np.float64).eps * float(np.max(np.abs(a)))
    assert diff > floor, f"{what} (rms change {diff:.3e}, floor {floor:.3e})"


#: (row, compiled) production lanes stepped: the compiled lane on every
#: lat-lon row, the per-step lane on the production C-grid row (the
#: lat-band SPMD lane: tests/parallel serial-vs-SPMD parity)
_PRODUCTION_LANES = sorted(
    [(r, True) for r in DRIVER_PRODUCTION_STEP_ROWS]
    + [(("hydrostatic", "latlon_cgrid", "latlon"), False)])


@pytest.mark.parametrize("row,compiled", _PRODUCTION_LANES,
                         ids=lambda x: "-".join(x) if isinstance(x, tuple)
                         else ("compiled" if x else "per_step"))
def test_latlon_production_step_moisture_in_buoyancy(row, compiled, tmp_path,
                                                     request, monkeypatch):
    """The lat-lon driver lane on its Kessler deck, stepped through the
    FULL production timestep (``ModelDriver.run(compiled=...)``: dynamics
    + microphysics + fixers, two steps of the compiled or the per-step
    lane): the moisture rides the dycore state (``advect_moisture``) --
    with the dycore's tracer transport off q_v ends different -- and
    enters its buoyancy -- with its density temperature forced dry
    (``T_rho := T``) the face winds change -- and comes back finite,
    non-negative and kept.  The lat-band SPMD lane:
    tests/parallel/test_latlon_spmd_moisture.py."""
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_generic as peg
    from legoesm.core.precision import get_policy, set_policy

    from scripts.matrix.moist_buoyancy_probes import MOIST_RETAIN_TOL_FIRST
    assert jax.config.jax_enable_x64, "run the gate with JAX_ENABLE_X64=1"
    prev = get_policy()
    request.addfinalizer(lambda: set_policy(prev))
    request.addfinalizer(jax.clear_caches)
    d, q0, st, tr = _production_run(row, tmp_path / "moist", 2, compiled)
    assert d._moisture_advection_active(), (
        f"{row}: the production lane keeps the moisture out of the dycore "
        f"state (column-locked, passive in the dynamics)")
    assert float(np.max(q0)) > 0.0, f"{row}: the driver initialized no vapour"
    assert sorted(tr) == ["q_c", "q_r", "q_v"], sorted(tr)
    for k, a in tr.items():
        assert a.dtype == np.float64 and np.all(np.isfinite(a)), (row, k)
        assert float(np.min(a)) >= 0.0, (row, k, float(np.min(a)))
    ret = float(np.sqrt(np.mean((tr["q_v"] - q0) ** 2))
                / np.sqrt(np.mean(q0 ** 2)))
    assert ret <= MOIST_RETAIN_TOL_FIRST, (
        f"{row}: q_v changed by {ret:.3g} of its RMS over two steps")
    # transport control: the same production steps with the dycore's
    # tracer transport switched off must leave a different q_v (the
    # moisture is advected, not only buoyant)
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_latlon_cgrid as pl
    with monkeypatch.context() as mp:
        mp.setattr(pl, "latlon_tracer_tendencies",
                   lambda tracers, *a, **k: {n: jnp.zeros_like(v)
                                             for n, v in tracers.items()})
        _, _, _, still = _production_run(row, tmp_path / "still", 2, compiled)
    _rms_moved(tr["q_v"], still["q_v"],
               f"{row}: the production step does not advect q_v")
    # buoyancy control: the same production steps, T_rho forced dry
    monkeypatch.setattr(peg, "moist_density_temperature",
                        lambda T, tracers, condensate=None: T)
    _, _, dry, _ = _production_run(row, tmp_path / "dry", 2, compiled)
    for k in ("u_f", "v_f"):
        _rms_moved(getattr(st, k).data, getattr(dry, k).data,
                   f"{row}: the production step's {k} does not see the "
                   f"moisture with T_rho forced dry: moisture passive")


def test_icon_column_lane_moisture_in_buoyancy(tmp_path, request,
                                               monkeypatch):
    """ICON-NH's production driver lane (``dycore.column_lane``) on its
    Kessler deck, two steps of ``ModelDriver.run``: the moisture enters
    theta_v through the lane's own conversion (``icon_nh_column.tv_factor``
    -> the shared density temperature); with that forced dry
    (``T_rho := T``) the prognostic edge winds and w change."""
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_generic as peg
    from legoesm.core.precision import get_policy, set_policy
    from legoesm.driver.model_driver import ModelDriver

    from tests.dycore_gate.test_factory_products import deck_config
    assert jax.config.jax_enable_x64, "run the gate with JAX_ENABLE_X64=1"
    prev = get_policy()
    request.addfinalizer(lambda: set_policy(prev))
    request.addfinalizer(jax.clear_caches)

    def setup(out):
        cfg = deck_config(("nonhydrostatic", "icon", "mpas"), "kessler")
        cfg = cfg._replace(dycore=cfg.dycore._replace(column_lane=True),
                           days=2 * float(cfg.dycore.dt) / 86400.0)
        d = ModelDriver(cfg, output_dir=str(out))
        d.setup()
        return d

    def run(d):
        jax.clear_caches()          # trace afresh (the control below)
        assert d.run() == "COMPLETED"
        return d.state.native

    # both legs start from the SAME initialized state (setup before the
    # control): only the timestep's moisture -> theta_v coupling differs
    d_moist, d_dry = setup(tmp_path / "moist"), setup(tmp_path / "dry")
    for k in ("vn", "w", "theta_v", "rho", "exner", "tracers"):
        assert np.array_equal(np.asarray(getattr(d_moist.state.native, k)),
                              np.asarray(getattr(d_dry.state.native, k))), k
    moist = run(d_moist)
    q = np.asarray(moist.tracers)
    assert np.all(np.isfinite(q)) and float(np.max(q[..., 0])) > 0.0
    monkeypatch.setattr(peg, "moist_density_temperature",
                        lambda T, tracers, condensate=None: T)
    dry = run(d_dry)
    for k in ("vn", "w"):
        _rms_moved(getattr(moist, k), getattr(dry, k),
                   f"ICON column lane: {k} does not see the moisture with "
                   f"T_rho forced dry: moisture passive")


def test_probe_tracer_layouts_are_the_drivers():
    """The probes' moisture slot layouts are the production driver's
    tracer registries (a probe on the wrong slot would certify nothing)."""
    from legoesm.driver.physics_pipeline import moisture_registry_for

    from scripts.matrix.moist_buoyancy_probes import (
        bulk_species,
        kessler_species,
    )
    assert ("q_v",) + kessler_species() == tuple(
        moisture_registry_for("kessler").names)
    assert bulk_species() == _BULK
    assert bulk_species("standard") == _STANDARD
    with pytest.raises(ValueError, match="bulk tracer layout"):
        bulk_species("unknown")
    for scheme in ("morrison", "thompson"):
        names = tuple(moisture_registry_for(scheme).names)
        assert names[:1 + len(_STANDARD)] == ("q_v",) + _STANDARD
        assert "q_h" not in names  # hail is an option, never a number slot


# ---- planted failures ---------------------------------------------------------

_SPECIES = ("q_c", "q_r")


class _FakeConfig(NamedTuple):
    mode: str = "correct"
    moist: bool = True
    #: a moisture-state bug in the returned state (buoyancy itself correct)
    q_bug: str = "none"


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
        qb = self.config.q_bug
        if q.shape[1] and qb == "zeroed":
            q = jnp.zeros_like(q)
        elif q.shape[1] and qb == "negated":
            q = -q
        elif q.shape[1] and qb == "nan":
            q = q.at[0, 0].set(jnp.nan)
        elif q.shape[1] and qb == "dropped_slot":
            q = q[:, :-1]
        elif q.shape[1] and qb == "fp32":
            q = q.astype(jnp.float32)
        elif q.shape[1] and qb == "nan_on_second_step":
            # the first step's output is fine, stepping it again is not
            q = jnp.where(jnp.any(state.w != 0.0), q.at[0, 0].set(jnp.nan), q)
        elif q.shape[1] > 1 and qb == "creates_cloud":
            # condensate appears in an empty slot (no microphysics here)
            from scripts.matrix.moist_buoyancy_probes import Q_AMP
            q = q.at[:, 1].add(0.1 * Q_AMP)
        elif q.shape[1] > 1 and qb == "creates_cloud_when_dry":
            # water appears only when a ZERO-moisture state is stepped
            # after it started moving (the second zero-moisture step)
            from scripts.matrix.moist_buoyancy_probes import Q_AMP
            q = jnp.where(jnp.all(q == 0.0) & jnp.any(state.w != 0.0),
                          q.at[:, 1].add(0.1 * Q_AMP), q)
        elif q.shape[1] and qb in (
                "small_vapour_when_dry", "small_vapour_on_second_dry_step"):
            # Create water once: after injection this run is no longer dry.
            create = jnp.all(q == 0.0)
            if qb == "small_vapour_on_second_dry_step":
                create = create & jnp.any(state.w != 0.0)
            q = jnp.where(create, q.at[:, 0].add(1e-6), q)
        elif q.shape[1] and qb == "uniform_gain":
            # every slot gains 3 %: each slot's RMS change (0.03) passes
            # the per-slot retention check, the total-water budget fails
            q = q * 1.03
        elif q.shape[1] and qb == "creep":
            # every step gains 0.7 MOIST_WATER_TOL: each step passes a
            # step-to-step check, the cumulative two-step 1.4x fails
            from scripts.matrix.moist_buoyancy_probes import MOIST_WATER_TOL
            q = q * (1.0 + 0.7 * MOIST_WATER_TOL)
        out = state._replace(w=state.w + dt * b, T=T, q=q)
        if qb == "stalls_unless_zero_moisture":
            # the moist AND dry-equivalent runs stall after one step while
            # the zero-moisture run (q == 0, T == the base T) keeps going
            n = T.shape[0]
            x = jnp.arange(n) / n
            T_base = _T_REF + 5.0 * jnp.sin(2 * jnp.pi * x)
            stall = jnp.any(state.w != 0.0) & (
                jnp.any(state.q != 0.0) | jnp.any(T != T_base))
            out = jax.tree_util.tree_map(
                lambda a, o: jnp.where(stall, a, o), state, out)
        if qb in ("stalls_when_moist", "stalls_always"):
            # right first-step buoyancy, then a moist state is handed back
            # unchanged (a dry state keeps stepping) -- or EVERY stepped
            # (moving) state is, moist or dry
            stall = jnp.any(state.w != 0.0)
            if qb == "stalls_when_moist":
                stall = stall & jnp.any(state.q != 0.0)
            out = jax.tree_util.tree_map(
                lambda a, o: jnp.where(stall, a, o), state, out)
        return out


_FAKE_KEY = solver_id(FakeMoistCore)
_FAKE_REG = {_FAKE_KEY: Entry(GATED, {"": ("p_fake",)}, None,
                              moist={"": ("moist_fake",)})}
_FAKE_FIELDS = _all(_SPECIES, "w")


def _fake_result(mode, add_bug=False, q_bug="none"):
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
        "moist_fake", model=FakeMoistCore(_FakeConfig(mode=mode,
                                                       q_bug=q_bug)),
        dry_model=FakeMoistCore(_FakeConfig(mode=mode, moist=False)),
        base=base, dry_base=dry, dt=10.0, add_moisture=add,
        dry_equivalent=dry_eq,
        dynamics=lambda s: {"w": s.w, "T": s.T},
        moisture=lambda s: {k: s.q[:, i] for i, k in
                            enumerate(("q_v",) + _SPECIES)
                            if i < s.q.shape[1]},
        # unit layer mass per cell: total water = sum of every slot
        water_mass=lambda s: float(jnp.sum(s.q)),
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


def test_correct_fake_core_keeps_its_moisture_over_two_steps():
    r = _fake_result("correct")
    assert set(r.moisture) == set(r.legs)
    for steps in r.moisture.values():
        assert set(steps) == {"1", "2"}
        for slots in steps.values():
            assert set(slots) == {"q_v", "q_c", "q_r"}
            assert all(v[1] == 0.0 and v[0] >= 0.0 for v in slots.values())


@pytest.mark.parametrize("q_bug,exc,match", [
    ("zeroed", ValueError, "zeroed, dropped or corrupted"),
    ("negated", ValueError, "negative / corrupted"),
    ("nan", FloatingPointError, "non-finite"),
    ("dropped_slot", RuntimeError, "dropped or renamed"),
    ("fp32", TypeError, "not fp64"),
    ("nan_on_second_step", FloatingPointError, "after the second"),
    ("creates_cloud", ValueError, "water created"),
    ("creates_cloud_when_dry", ValueError,
     "second zero-moisture step.*water created"),
    ("stalls_when_moist", RuntimeError, "stalled integration"),
    ("stalls_unless_zero_moisture", RuntimeError, "stalled integration"),
    ("uniform_gain", ValueError, "global total water changed"),
    ("creep", ValueError, "total water changed by 1.4.*second"),
])
def test_planted_moisture_state_bugs_error(q_bug, exc, match):
    """A core whose buoyancy is right but whose RETURNED moisture is
    zeroed, sign-flipped, non-finite, short a slot, downcast, or breaks on
    the second step fails as a probe error (never pending-able)."""
    with pytest.raises(exc, match=match):
        _fake_result("correct", q_bug=q_bug)
    r = run_moist_probe_fn(lambda: _fake_result("correct", q_bug=q_bug))
    assert r.status == "ERROR"
    assert check_moist_result(r, _FAKE_REG, _FAKE_FIELDS)["probe"]


@pytest.mark.parametrize("q_bug,step", [
    ("small_vapour_when_dry", "the zero-moisture step"),
    ("small_vapour_on_second_dry_step", "the second zero-moisture step"),
])
def test_zero_moisture_global_water_creation_is_rejected(q_bug, step):
    """Uniform 1e-6 kg/kg creation passes the local empty-slot check."""
    with pytest.raises(ValueError, match=f"global total water changed.*{step}"):
        _fake_result("correct", q_bug=q_bug)
    r = run_moist_probe_fn(lambda: _fake_result("correct", q_bug=q_bug))
    assert r.status == "ERROR"
    assert check_moist_result(r, _FAKE_REG, _FAKE_FIELDS)["probe"]


def test_planted_common_second_step_stall_fails():
    """EVERY branch (moist, zero-moisture, dry equivalent) stalls after one
    step: the cumulative two-step differences equal the first step's, so
    only the second-transition check sees it (unresolvable reference)."""
    r = _fake_result("correct", q_bug="stalls_always")
    fails = check_moist_result(r, _FAKE_REG, _FAKE_FIELDS)
    assert any("SECOND transition is not resolvable" in m
               for m in fails["probe"]), fails
    m = r.legs["vapour"]["w"]
    assert abs(m["ratio2"] - 1.0) < 0.1     # the cumulative check is blind


def test_planted_step_two_only_dry_mismatch_on_a_held_route():
    """A held dry_bitwise whose step-two mismatch appears in a field not
    held (keyed "<field>@2") fails: signatures are held per step."""
    import dataclasses
    nb = _fake_result("not_bitwise")
    f = check_moist_result(nb, _FAKE_REG, _FAKE_FIELDS)
    held = _held(["dry_bitwise"], held_ratio={}, held_dry=dict(
        nb.dry_maxdiff))
    assert moist_gate_verdict(f, held, nb)[0] == "xfail"
    extra = dataclasses.replace(nb, dry_maxdiff={**nb.dry_maxdiff,
                                                 "T@2": [1e-15, 1e-16]})
    v, msgs = moist_gate_verdict(f, held, extra)
    assert v == "fail" and any("T@2" in x for x in msgs), msgs


def run_moist_probe_fn(fn):
    """``run_moist_probe`` on an ad-hoc probe function."""
    import scripts.matrix.moist_buoyancy_probes as mbp
    mbp.MOIST_PROBES["moist_fake"] = fn
    try:
        return mbp.run_moist_probe("moist_fake")
    finally:
        mbp.MOIST_PROBES.pop("moist_fake")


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


_SIG = ("ratio", "cos", "ratio2", "cos2", "ratio_t", "cos_t")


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
        "mixed": {"w": [m[k] for k in _SIG]}})
    assert moist_gate_verdict(nfails, sig, nocond)[0] == "xfail"
    full = [m[k] for k in _SIG]
    # each of the six numbers is held; the old two-number form is refused
    bads = [full[:j] + [full[j] + 0.5] + full[j + 1:] for j in range(6)]
    for bad in bads + [full[:2]]:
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
    assert min(d) > 0 and set(nb.dry_maxdiff) == {"w", "w@2"}
    held = _held(["dry_bitwise"], held_ratio={},
                 held_dry={"w": d, "w@2": nb.dry_maxdiff["w@2"]})
    assert moist_gate_verdict(f, held, nb)[0] == "xfail"
    d2 = nb.dry_maxdiff["w@2"]
    for hd in ({"w": [d[0] / 3.0, d[1]], "w@2": d2},
               {"w": [d[0], d[1] / 3.0], "w@2": d2}, {"T": d, "w@2": d2},
               {"w": d}):
        assert moist_gate_verdict(f, {**held, "held_dry": hd}, nb)[0] == "fail"


def test_planted_route_pending_merge_and_ratchet():
    item = {"fails": ["vapour"], "held_ratio": {"vapour": 0.0},
            "driver_route": {"fails": ["dry_bitwise"],
                             "held_dry": {"p_s": [1e-10, 1e-10]}}}
    m = route_pending(item)
    assert m["fails"] == ["vapour", "dry_bitwise"]
    assert m["held_dry"] == {"p_s": [1e-10, 1e-10]}
    assert "driver_route" not in m
    base = {"a": item}
    grown = {"a": {**item, "driver_route": {
        "fails": ["dry_bitwise", "mixed"], "held_dry": {"p_s": [1e-10, 1e-10]}}}}
    assert any("driver route" in e
               for e in check_moist_pending_ratchet(base, grown))
    raised = {"a": {**item, "driver_route": {
        "fails": ["dry_bitwise"], "held_dry": {"p_s": [1e-9, 1e-10]}}}}
    assert check_moist_pending_ratchet(base, raised)
    assert check_moist_pending_ratchet(base, {"a": {
        "fails": ["vapour"], "held_ratio": {"vapour": 0.0}}}) == []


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


_TB = "work/moist-buoyancy"
_ROUTE_ONLY = {"fails": [], "branch": _TB, "reason": "x", "driver_route": {
    "fails": ["dry_bitwise"], "held_dry": {"p_s": [1e-11, 1e-11]},
    "reason": "y"}}
_STATE_ONLY = {"fails": [], "branch": _TB, "reason": "x",
               "driver_state": {"reason": "z"}}


def test_planted_route_or_state_only_pending_entries():
    """An entry with no direct class is valid only while it holds a
    driver-route class or a driver-state gap; a driver_state needs a
    reason; a new driver_state hold fails the ratchet; the route verdict
    a route-only entry expects is xfail, a state-only one pass."""
    reg, probes = REGISTRY, set(MOIST_PROBES)
    assert check_moist_coverage(reg, probes, {
        "moist_pe_mpas": _ROUTE_ONLY, "moist_pe_latlon": _STATE_ONLY},
        _PROBE_LEGS) == []
    bare = {"fails": [], "branch": _TB, "reason": "x"}
    assert any("non-empty subset" in e for e in check_moist_coverage(
        reg, probes, {"moist_pe_latlon": bare}, _PROBE_LEGS))
    bad = dict(_STATE_ONLY, driver_state={"reason": " "})
    assert any("driver_state" in e for e in check_moist_coverage(
        reg, probes, {"moist_pe_latlon": bad}, _PROBE_LEGS))
    assert any("new driver_state" in e for e in check_moist_pending_ratchet(
        {"moist_pe_latlon": bare}, {"moist_pe_latlon": _STATE_ONLY}))
    assert check_moist_pending_ratchet(
        {"moist_pe_latlon": _STATE_ONLY}, {"moist_pe_latlon": _STATE_ONLY}) \
        == []
    assert driver_route_verdict_failures("xfail", _ROUTE_ONLY, []) == []
    assert driver_route_verdict_failures("pass", _ROUTE_ONLY, [])
    assert driver_route_verdict_failures("pass", _STATE_ONLY, []) == []
    assert driver_route_verdict_failures("xfail", _STATE_ONLY, [])


class _SelCfg(NamedTuple):
    moist: bool = False
    nord: int = 2


class _Product:
    def __init__(self, cfg):
        self.config = cfg


def test_planted_factory_that_stops_selecting_the_moist_arm_fails():
    row = ("hydrostatic", "fv3_duo", "cubed_sphere")
    sel = {"moist": (False, True)}
    dry = _Product(_SelCfg())
    assert driver_route_selection_failures(
        row, dry, _Product(_SelCfg(moist=True)), sel) == []
    # the moist deck no longer flips the switch
    errs = driver_route_selection_failures(row, dry, _Product(_SelCfg()), sel)
    assert any("does not select the moist arm" in e for e in errs)
    # ... or flips something else as well
    errs = driver_route_selection_failures(
        row, dry, _Product(_SelCfg(moist=True, nord=3)), sel)
    assert any("also changed ['nord']" in e for e in errs)
    # ... or the dry deck already runs moist
    errs = driver_route_selection_failures(
        row, _Product(_SelCfg(moist=True)), _Product(_SelCfg(moist=True)), sel)
    assert any("dry deck has moist=True" in e for e in errs)
    # ... or a core with no moist switch suddenly changes config
    errs = driver_route_selection_failures(
        row, dry, _Product(_SelCfg(moist=True)), {})
    assert any("also changed ['moist']" in e for e in errs)


def test_planted_driver_route_verdict_mismatch_fails():
    held = {"fails": ["vapour"]}
    assert driver_route_verdict_failures("pass", None, []) == []
    assert driver_route_verdict_failures("xfail", held, []) == []
    # direct passes, route fails (or is merely held): fail
    assert driver_route_verdict_failures("fail", None, ["x"])
    assert driver_route_verdict_failures("xfail", None, ["x"])
    # direct held, route passes or fails differently: fail
    assert driver_route_verdict_failures("pass", held, [])
    assert driver_route_verdict_failures("fail", held, ["x"])


@pytest.mark.parametrize("row", [
    ("hydrostatic", "spectral", "gaussian"),
    ("hydrostatic", "latlon_cgrid", "latlon"),
    ("hydrostatic", "mpas", "mpas"),
], ids=lambda r: "-".join(r))
def test_factory_hail_option_loads_each_bulk_species_once(row, monkeypatch):
    """Certify loading, not zero-moisture bitwise parity, of the hail product."""
    from tests.dycore_gate import test_factory_products as factory

    original = factory.deck_config

    def hail_deck(row, microphysics="none", res=None):
        cfg = original(row, microphysics, res)
        if microphysics == "seifert_beheng":
            cfg = cfg._replace(seifert_beheng_variant="icon_2mom")
        return cfg

    monkeypatch.setattr(factory, "deck_config", hail_deck)
    res = ROUTE_DECK_RES.get(row[2])
    dry = factory._build(row, "none", res)
    moist = factory._build(row, "seifert_beheng", res)
    assert moist.config.condensate_species == _BULK
    probe = DRIVER_MOIST_ROUTES[row][0]
    result = MOIST_PROBES[probe](cfg=moist.config, dry_cfg=dry.config)
    print(json.dumps(result.as_dict(), default=str))
    assert "condensate:q_h" in result.legs
    failures = check_moist_result(result, REGISTRY, FROZEN_MOIST_FIELDS[probe])
    # Keep the independent dry-product comparison visible above: spectral
    # and MPAS currently differ by roundoff on this option lane. Existing
    # strict dry-bitwise gates remain unchanged; this test scores loading.
    assert not {kind: msgs for kind, msgs in failures.items()
                if kind != "dry_bitwise" and msgs}
    assert not hail_option_dry_debt_failures(row, result.dry_maxdiff)


# Raw round-2 measurements of UNRESOLVED option-vs-dry bitwise debt.
# Regression limits below are 10x these repeated measurements, not strict
# bitwise-parity acceptance allowances.
_HAIL_OPTION_DRY_CEILING = {
    ("hydrostatic", "spectral", "gaussian"): {
        "lnps_hat": (7.105427357601002e-15, 4.467143906068795e-16),
        "T_hat@2": (1.6155871338926322e-27, 1.1250897028748757e-28)},
    ("hydrostatic", "latlon_cgrid", "latlon"): {},
}


def hail_option_dry_debt_failures(row, differences):
    if row == ("hydrostatic", "mpas", "mpas"):
        return mpas_driver_dry_failures(differences)
    ceilings = _HAIL_OPTION_DRY_CEILING[row]
    return [field for field, values in differences.items()
            if field not in ceilings or len(values) != 2
            or not all(np.isfinite(v) and 0 <= v <= 10 * bound
                       for v, bound in zip(values, ceilings[field]))]


def test_hail_option_dry_debt_tracker_rejects_growth_and_new_fields():
    row = ("hydrostatic", "spectral", "gaussian")
    baseline = _HAIL_OPTION_DRY_CEILING[row]
    assert not hail_option_dry_debt_failures(row, baseline)
    assert not hail_option_dry_debt_failures(
        row, {k: tuple(10 * v for v in pair) for k, pair in baseline.items()})
    field = "lnps_hat"
    assert baseline[field][0] > 0
    assert hail_option_dry_debt_failures(
        row, {**baseline, field: (11 * baseline[field][0], baseline[field][1])})
    assert hail_option_dry_debt_failures(row, {**baseline, "new_field": (0, 0)})
    for malformed in ((), (0,), (0, 0, 0), (float("nan"), 0)):
        assert hail_option_dry_debt_failures(row, {field: malformed})
    assert hail_option_dry_debt_failures(
        ("hydrostatic", "latlon_cgrid", "latlon"), {field: (0, 0)})


def test_mpas_driver_roundoff_is_bounded_and_scoped():
    from dataclasses import replace

    from tests.dycore_gate.checks import MPAS_DRIVER_DRY_ROUNDOFF

    differences = {k: [10 * v, 10 * v]
                   for k, v in MPAS_DRIVER_DRY_ROUNDOFF.items()}
    assert not mpas_driver_dry_failures(differences)
    row = ("hydrostatic", "mpas", "mpas")
    assert not hail_option_dry_debt_failures(row, differences)
    for field, measured in MPAS_DRIVER_DRY_ROUNDOFF.items():
        assert measured > 0
        for bad in ([11 * measured, measured], [measured, 11 * measured],
                    [float("nan"), 0], [float("inf"), 0], [-1, 0], [0]):
            assert mpas_driver_dry_failures({**differences, field: bad})
    assert mpas_driver_dry_failures({**differences, "u": [0, 0]})
    result = replace(_fake_result("correct"), name="moist_pe_mpas",
                     solver="legoesm.atmosphere.dynamics.gcm."
                            "primitive_eq_mpas.MPASPrimitiveEquationModel",
                     dry_bitwise=False, dry_mismatch=[
                         "p_s: max|diff|=1e-10 rms=1e-10",
                         "p_s (second step): max|diff|=1e-10 rms=1e-10",
                         "u (second step): max|diff|=1e-14 rms=1e-14"],
                     dry_maxdiff=differences)
    def failures(r, route):
        return check_moist_result(r, _FAKE_REG, _FAKE_FIELDS,
                                  driver_route=route)["dry_bitwise"]
    assert not failures(result, True)
    assert failures(result, False)
    assert failures(replace(result, name="moist_pe_spectral"), True)
    assert failures(replace(result, dry_maxdiff={}), True)
    assert failures(replace(result, dry_maxdiff={"u": [1e-30, 0]}), True)
    for mismatch in (result.dry_mismatch[:-1],
                     result.dry_mismatch + ["T: max|diff|=1e-10 rms=1e-10"],
                     result.dry_mismatch + [result.dry_mismatch[0]]):
        incomplete = replace(result, dry_mismatch=mismatch)
        assert failures(incomplete, True)
        assert "zero-moisture mismatch lacks coherent numeric evidence" in check_moist_result(
            incomplete, _FAKE_REG, _FAKE_FIELDS, driver_route=True)["probe"]


def test_mpas_probe_refuses_fp32_geometry(monkeypatch):
    from scripts.matrix import conservation_probes as cp
    from scripts.matrix.moist_buoyancy_probes import probe_moist_pe_mpas
    mesh = cp.probe_mesh(3)
    mesh = mesh._replace(areaCell=mesh.areaCell.astype(jnp.float32))
    assert mesh.areaCell.dtype == jnp.float32
    monkeypatch.setattr(cp, "probe_mesh", lambda level: mesh)
    with pytest.raises(TypeError, match="MPAS PE probe mesh.*non-fp64"):
        probe_moist_pe_mpas()


#: the probes whose zero-moisture parity is checked EAGERLY (the scheme's
#: arithmetic, op by op; jitted, XLA rounds the q = 0 and dry step graphs
#: differently).  Reviewed per probe: a new entry is a gate change.
FROZEN_EAGER_DRY_PARITY = {"probe_moist_nh_mpas"}


def test_eager_dry_parity_is_the_reviewed_scope():
    import ast
    import inspect

    import scripts.matrix.moist_buoyancy_probes as mbp
    tree = ast.parse(inspect.getsource(mbp))
    got = {fn.name for fn in ast.walk(tree)
           if isinstance(fn, ast.FunctionDef) and fn.name != "measure"
           and any(isinstance(k, ast.keyword) and k.arg == "dry_parity_eager"
                   and not (isinstance(k.value, ast.Constant)
                            and k.value.value is False)
                   for k in ast.walk(fn))}
    assert got == FROZEN_EAGER_DRY_PARITY, got


def test_compiled_dry_parity_bound_rejects_a_real_divergence():
    """The per-field compiled bound: the observed fusion round-off passes; a
    planted divergence, a u error far above u's round-off, an unlisted
    field's difference, or a missing field fail."""
    import numpy as np

    import scripts.matrix.moist_buoyancy_probes as mbp
    rel = mbp.DRY_PARITY_COMPILED_REL["moist_nh_mpas"]
    dry = {"w": np.full(8, 1.266e-7), "u": np.full(8, 20.0),
           "theta_prime": np.full(8, 5.512e-4)}
    ok = {"w": dry["w"] + 3.412e-15, "u": dry["u"] + 4.441e-16,
          "theta_prime": dry["theta_prime"] + 2.559e-16}   # observed
    assert mbp._compiled_excess(ok, dry, "", rel) == {}
    bad = {**ok, "w": dry["w"] * (1 + 1e-3)}
    assert list(mbp._compiled_excess(bad, dry, "@2", rel)) == \
        ["w@2 (compiled)"]
    assert mbp._compiled_excess({**ok, "u": dry["u"] + 1e-9}, dry, "", rel)
    assert mbp._compiled_excess({k: ok[k] for k in ("w", "u")}, dry, "", rel)
    odd = {"q": np.ones(8)}
    assert mbp._compiled_excess(odd, {"q": np.ones(8) + 1e-15}, "", rel)


def test_measure_fails_a_compiled_only_dry_divergence(monkeypatch):
    """END TO END: ``measure`` turns a compiled-only mismatch above its
    bound into ``dry_bitwise=False`` while the eager steps agree.  The real
    MPAS NH compiled round-off is planted as "above the bound" by tightening
    the bound to 1e-12 (w: 2.7e-8 / 8.9e-11 at steps 1 / 2)."""
    import scripts.matrix.moist_buoyancy_probes as mbp
    monkeypatch.setitem(mbp.DRY_PARITY_COMPILED_REL, "moist_nh_mpas",
                        {"w": 1e-12, "rho_prime": 1.0, "theta_prime": 1.0,
                         "u": 1.0})
    r = mbp.probe_moist_nh_mpas()
    comp = [m for m in r.dry_mismatch if "(compiled)" in m]
    assert not r.dry_bitwise, r.dry_mismatch
    assert comp and all(m.startswith(("w (compiled)", "w@2 (compiled)"))
                        for m in comp), comp
    # BOTH compiled steps feed the verdict
    assert any(m.startswith("w (compiled)") for m in comp), comp
    assert any(m.startswith("w@2 (compiled)") for m in comp), comp
    # the eager steps themselves are bitwise (only compiled entries)
    assert len(comp) == len(r.dry_mismatch), r.dry_mismatch


#: the REVIEWED compiled dry-parity caps (2026-12-23, ~100x the measured
#: worst; scripts/matrix/moist_buoyancy_probes.py): raising one, or adding a
#: probe/field, is a review change here
FROZEN_DRY_PARITY_COMPILED_REL = {
    "moist_nh_mpas": {"w": 3e-6, "rho_prime": 3e-8, "theta_prime": 1e-10,
                      "u": 1e-14},
}


def test_compiled_dry_parity_caps_are_the_reviewed_ones():
    import scripts.matrix.moist_buoyancy_probes as mbp
    assert mbp.DRY_PARITY_COMPILED_REL == FROZEN_DRY_PARITY_COMPILED_REL
    assert set(mbp.DRY_PARITY_COMPILED_REL) == {
        n.removeprefix("probe_") for n in FROZEN_EAGER_DRY_PARITY}
