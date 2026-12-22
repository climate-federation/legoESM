"""Prognostic liquid water on graupel and hail, with compiled gscp=7 controls."""
import json
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.atmosphere.physics.microphysics import _icon_2mom as m
from legoesm.atmosphere.physics.microphysics import _icon_2mom_lwf as lwf
from legoesm.atmosphere.physics.microphysics.config import MicrophysicsConfig, SeifertBehengConfig
from legoesm.atmosphere.physics.microphysics.icon_switches import Switches
from legoesm.core.conservation import bound_packed_particle_liquid, bound_particle_liquid
from legoesm.core.tracers import PARTICLE_LIQUID_PARENTS, option_tracer_slots

ROOT = Path(__file__).resolve().parents[4]
ORACLE = ROOT / ".physics-validator" / "icon_oracle" / "sb2m"
FIXTURES = ORACLE / "banked" / "fixtures_rem_a_lwf"
PATHS = sorted(FIXTURES.glob("*.npz"))
RECORDED = json.loads(Path(__file__).with_name("icon_2mom_lwf_evidence.json").read_text())
HARD = m.ICON_2MOM_HARD_LIMIT
DEFAULT = m.icon_2mom_widths()
WATER = ("qv", "qc", "qr", "qi", "qs", "qg", "qh")
DIAGNOSTICS_ONLY = ("velocity", "prepare_melting")


@pytest.fixture(scope="module")
def harness():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ORACLE / "port"))
        import compare_port_rem_a

        yield compare_port_rem_a


@pytest.fixture(scope="module")
def coefficients():
    return {k: jnp.asarray(v) for k, v in m.icon_2mom_constants(lprogmelt=True).items()}


def assert_closes(residual, scale):
    np.testing.assert_array_less(np.abs(residual), 1e-12 * scale)


def assert_hard_transfer(actual, expected, a, *, rtol, atol, mass_per_particle=None):
    for key, ref in expected.items():
        value = actual[key]
        if key == "n":
            # Near depletion the subtraction spends the precision of the
            # initial number reservoir, especially with fused CPU operations.
            scale = np.maximum(np.max(np.abs(a["n"]), axis=1, keepdims=True), 1.0)
            if mass_per_particle is not None:
                # The sphere's size limit converts mass roundoff into number.
                mass_scale = np.max(np.abs(a["q"]), axis=1, keepdims=True)
                scale = np.maximum(scale, mass_scale / mass_per_particle)
            np.testing.assert_allclose(
                value / scale, ref / scale, rtol=rtol, atol=64 * np.finfo(float).eps, err_msg=key)
        else:
            np.testing.assert_allclose(value, ref, rtol=rtol, atol=atol, err_msg=key)


@pytest.mark.parametrize("path", PATHS, ids=lambda p: p.stem)
def test_lwf_per_column_evidence_and_water(path, harness, coefficients):
    """Exercise the corrected and raw closure controls on every fixture column."""
    assert {p.stem for p in PATHS} == set(RECORDED) == harness.LWF_CASES
    actual = harness.lwf_column_evidence(path, coefficients)
    recorded = RECORDED[path.stem]
    assert set(actual["sites"]) == set(recorded["sites"])
    comparisons = ("default_vs_corrected_hard", "default_vs_raw_icon", "corrected_hard_vs_raw_icon")
    for key in comparisons:
        np.testing.assert_allclose(actual[key], recorded[key], rtol=1e-6, atol=1e-12)
    for site, gap in actual["sites"].items():
        np.testing.assert_allclose(
            gap, recorded["sites"][site], rtol=1e-6, atol=1e-12, err_msg=site)
    assert actual["subset_overflow_count"] == recorded["subset_overflow_count"]
    for counts in actual["subset_overflow_count"].values():
        assert not any(counts["corrected_hard"])
        assert not any(counts["corrected_default"])

    a, ref, dt, _, opts = harness.read(path)
    raw, scale = harness.lwf_column_budget(a, ref, dt, opts)
    for mode, values in actual["water_residual_kg_m2"].items():
        np.testing.assert_allclose(
            values, recorded["water_residual_kg_m2"][mode], rtol=1e-6, atol=1e-12)
        if mode != "raw_icon":
            assert_closes(values, scale)
    if opts.get("lwf_kind") in DIAGNOSTICS_ONLY:
        # Both arms of diagnostic-only calls leave water untouched.
        assert_closes(raw, scale)
    else:
        with pytest.raises(AssertionError):
            assert_closes(raw, scale)


@pytest.mark.parametrize("path", PATHS, ids=lambda p: p.stem)
def test_hard_lwf_corrected_reference(path, harness, coefficients):
    """Verify the zero-width corrected kernel against independent water transfers."""
    a, raw, dt, length, opts = harness.read(path)
    kind = opts.get("lwf_kind")
    fn = harness.whole if kind is None else harness.lwf_process
    actual = jax.jit(partial(fn, widths=HARD, **opts))(coefficients, a, dt, length)
    if kind in DIAGNOSTICS_ONLY:
        for key in raw:
            np.testing.assert_allclose(actual[key], raw[key], rtol=2e-13, atol=1e-15)
    elif kind == "melting":
        # Raw ICON's excess water in each cell is its shedding amount.
        apparent_shed = np.maximum(raw["q"] - a["q"] + raw["qr"] - a["qr"], 0.)
        used_shed = np.minimum(apparent_shed, raw["ql"])
        x_shed = (float(coefficients["lwf_shed_d"]) / float(coefficients["r_a_geo"])) ** (
            1.0 / float(coefficients["r_b_geo"]))
        expected = {
            "q": raw["q"] - used_shed,
            "ql": raw["ql"] - used_shed,
            "qr": raw["qr"] - (apparent_shed - used_shed),
            "nr": raw["nr"] - (apparent_shed - used_shed) / x_shed,
            "n": raw["n"],
        }
        assert_hard_transfer(actual, expected, a, rtol=3e-13, atol=5e-15)
    elif kind is None:
        # The discrete continuity equation reconstructs qrsflux at every face,
        # including the top zero and the total-only bottom slot.
        if opts["lhn"]:
            delta = sum(actual[k] - a[k] for k in WATER)
            expected = -np.cumsum(np.asarray(delta) * a["rho"] * a["dz"], axis=1) / dt
            np.testing.assert_allclose(actual["qrsflux"], expected, rtol=5e-12, atol=2e-15)
        else:
            np.testing.assert_array_equal(actual["qrsflux"], a["qrsflux"])
    else:
        steps = opts["substeps"]
        if steps == 1:
            # The q and n updates are independent of liquid projection.
            expected = dict(raw, ql=np.clip(raw["ql"], 0.0, raw["q"]))
            expected["prec3d"] = -np.cumsum((raw["q"] - a["q"]) / a["adz"], axis=1) / dt
            expected["prec"] = expected["prec3d"][:, -1]
            expected["amount"] = expected["prec"] * dt
        else:
            # Reproduce the corrected hard substeps from the raw one-step map,
            # projecting the liquid component between calls in NumPy.
            one_step = jax.jit(partial(fn, widths=HARD, raw_icon=True, **(opts | {"substeps": 1})))
            work = dict(a)
            acc = np.zeros(len(a["q"]))
            cmax = np.zeros(len(a["q"]))
            for _ in range(steps):
                remapped = one_step(coefficients, work, dt / steps, length)
                difference = (np.asarray(remapped["q"]) - work["q"]) / a["adz"]
                flux = -np.cumsum(difference, axis=1) / (dt / steps)
                work.update(q=np.asarray(remapped["q"]), n=np.asarray(remapped["n"]),
                            ql=np.clip(remapped["ql"], 0.0, remapped["q"]))
                cmax = np.maximum(cmax, np.asarray(remapped["cmax"]))
                acc += flux[:, -1] * dt / steps
            expected = {key: work[key] for key in ("q", "n", "ql")}
            expected.update(prec=flux[:, -1], prec3d=flux, cmax=cmax, amount=acc)
        x_min = coefficients[f"{opts['lwf_species']}_x_min"] if kind == "sphere" else None
        assert_hard_transfer(actual, expected, a, rtol=3e-12, atol=2e-14, mass_per_particle=x_min)


def site_witnesses():
    cases = {}
    for name, record in RECORDED.items():
        for site, columns in record["sites"].items():
            score = max(columns)
            if score > cases.get(site, (0.0, ""))[0]:
                cases[site] = (score, name)
    return tuple((site, case) for site, (_, case) in sorted(cases.items()))


SITES = site_witnesses()


def test_lwf_uses_all_five_widths():
    assert {site.split("/")[-1].split("@")[0] for site, _ in SITES} == set(DEFAULT)
    assert {site for site, _ in SITES} == {
        site for case in RECORDED.values() for site in case["sites"]
    }


@pytest.mark.parametrize("site,name", SITES, ids=[f"{s}/{n}" for s, n in SITES])
def test_lwf_switch_gradient(site, name, harness, coefficients):
    a, _, dt, length, opts = harness.read(FIXTURES / f"{name}.npz")
    data = {k: jnp.asarray(v) for k, v in a.items()}
    perturb = ("q", "ql", "gta", "n", "qv", "tk", "rho", "pres", "adz", "rhocorr", "vn", "vq", "vl")
    direction = {k: data[k] / (i + 1) for i, k in enumerate(perturb) if k in data}
    if "tk" in data:
        direction["tk"] = 0.002 * data["tk"]

    def run(u, switches=Switches, inputs=data, steps=direction):
        state = inputs | {k: inputs[k] + u * dx for k, dx in steps.items()}
        return harness.lwf_process(coefficients, state, dt, length, switches=switches, **opts)

    origin, tangent = jnp.asarray(0.0), jnp.asarray(1.0)
    values, soft = jax.jvp(run, (origin,), (tangent,))
    seen = set()
    switched = harness.site_switches(seen, site, lwf_only=True)
    _, hard = jax.jvp(partial(run, switches=switched), (origin,), (tangent,))
    assert site in seen
    score = {}
    for k in soft:
        y, ds, dh = map(np.asarray, (values[k], soft[k], hard[k]))
        assert np.isfinite(ds).all()
        magnitude = max(np.max(np.abs(y)), np.max(np.abs(ds)), np.max(np.abs(dh)),
                        np.finfo(float).tiny)
        resolvable = np.abs(ds) > 1024 * np.finfo(float).eps * magnitude
        score[k] = np.abs(ds / magnitude - dh / magnitude) * resolvable
    key = max(score, key=lambda k: np.max(score[k]))
    idx = np.unravel_index(np.argmax(score[key]), score[key].shape)
    assert score[key][idx] > 1e-14, f"{site} has no live tangent in {name}"
    scale = abs(soft[key][idx])
    column = slice(idx[0], idx[0] + 1)
    local_idx = (0, *idx[1:])
    local_state = {k: v[column] for k, v in data.items()}
    local_direction = {k: v[column] for k, v in direction.items()}
    local = partial(run, inputs=local_state, steps=local_direction)
    reference = values[key][idx]

    def objective(u):
        return (local(u)[key][local_idx] - reference) / scale

    objective = jax.jit(objective)
    grad = jax.grad(objective)(origin)
    assert np.isfinite(grad) and abs(grad) > 0.
    check_grads(objective, (origin,), order=1, modes=("fwd", "rev"), eps=1e-6, atol=3e-5, rtol=3e-3)


def test_lwf_option_contract(harness):
    a, _, dt, _, _ = harness.read(FIXTURES / "whole_lwf_explicit.npz")
    a.pop("tke")
    c = m.icon_2mom_constants()
    with pytest.raises(ValueError, match="missing state keys.*qgl"):
        m.icon_2mom({k: v for k, v in a.items() if k != "qgl"}, c, dt, lprogmelt=True)
    with pytest.raises(ValueError, match="qhl must be float64"):
        m.icon_2mom(a | {"qhl": a["qhl"].astype(np.float32)}, c, dt, lprogmelt=True)
    with pytest.raises(ValueError, match="requires zero smoothing widths"):
        m.icon_2mom(a, c, dt, lprogmelt=True, lwf_raw_icon=True, widths=DEFAULT)
    with pytest.raises(ValueError, match="lwf_raw_icon must be a static boolean"):
        m.icon_2mom(a, c, dt, lprogmelt=True, lwf_raw_icon=1)


def test_corrected_subset_uses_same_total_mass():
    q = jnp.array([0., 0.75, 1.])
    liquid = jnp.array([0., 0.8, 0.999])
    result = lwf.liquid_subset(q, liquid, Switches(DEFAULT))
    assert bool(jnp.all((result >= 0.) & (result <= q)))
    assert result[1] < liquid[1]


@pytest.mark.parametrize("solver", (0, 1))
def test_whole_lwf_jvp(solver, harness, coefficients):
    a, _, dt, _, _ = harness.read(FIXTURES / "whole_lwf_explicit.npz")
    a.pop("tke")
    state = {k: jnp.asarray(v[-5:-4, -4 if k in ("hhl", "w") else -3:]) for k, v in a.items()}

    def rain_and_ice_flux(u):
        varied = state | {"qgl": state["qgl"] * (1.0 + u)}
        out = m.icon_2mom(varied, coefficients, dt, lprogmelt=True, i2mom_solver=solver)
        return (out["prec_g"] + out["prec_r"])[0]

    # Keep the relative perturbation inside the physical range of qgl.
    fn = jax.jit(rain_and_ice_flux)
    center = jnp.asarray(0.0)
    _, gradient = jax.jvp(fn, (center,), (jnp.asarray(1.0),))
    dx = 1e-5
    expected = (fn(center + dx) - fn(center - dx)) / (2 * dx)
    assert abs(gradient) > 1e-8
    np.testing.assert_allclose(gradient, expected, rtol=3e-4, atol=1e-9)


BOUND_WIDTH = SeifertBehengConfig().icon_2mom_lwf_bound_width_rel
LANE_EVIDENCE = ORACLE / "banked" / "lwf_bound_violations.json"
PACKED_SLOTS = option_tracer_slots(MicrophysicsConfig(
    scheme="seifert_beheng",
    seifert_beheng=SeifertBehengConfig(variant="icon_2mom", icon_2mom_lprogmelt=True),
))


def _host_bound_outputs(q, ql, width):
    q, ql = jnp.asarray(q), jnp.asarray(ql)
    named = bound_particle_liquid(
        {"q_g": q, "qgl": ql, "q_h": q, "qhl": ql}, width_rel=width)
    packed = jnp.zeros(q.shape + (max(PACKED_SLOTS.values()) + 1,), dtype=q.dtype)
    packed = packed.at[..., 5].set(q).at[..., PACKED_SLOTS["q_h"]].set(q)
    for name in ("qgl", "qhl"):
        packed = packed.at[..., PACKED_SLOTS[name]].set(ql)
    packed = bound_packed_particle_liquid(packed, PACKED_SLOTS, width_rel=width)
    return jnp.stack((named["qgl"], named["qhl"],
                      packed[..., PACKED_SLOTS["qgl"]], packed[..., PACKED_SLOTS["qhl"]]))


@pytest.fixture(scope="module")
def bound_inputs(harness, coefficients):
    """Banked corrected columns and sparse measured pre-bound lane inputs."""
    columns = {}
    for path in PATHS:
        a, _, dt, length, opts = harness.read(path)
        fn = harness.whole if opts.get("lwf") else harness.lwf_process
        out = jax.jit(partial(fn, widths=None, **opts))(coefficients, a, dt, length)
        host = harness.lwf_host_bound_inputs(out)
        pairs = [(host[parent], host[liquid]) for liquid, parent in PARTICLE_LIQUID_PARENTS
                 if liquid in host]
        if pairs:
            columns[path.stem] = pairs
    lanes = json.loads(LANE_EVIDENCE.read_text())["lanes"]
    return columns, lanes


def test_host_lwf_bound_width_zero_is_bitwise_clip(bound_inputs):
    columns, lanes = bound_inputs
    pairs = [pair for group in columns.values() for pair in group]
    pairs += [np.asarray(cells["violating_states"]).T
              for cells in lanes.values() if cells["violating_states"]]
    bound = jax.jit(partial(_host_bound_outputs, width=0.0))
    for q, ql in pairs:
        hard = np.asarray(jnp.clip(ql, 0.0, jnp.maximum(q, 0.0)))
        actual = np.asarray(bound(q, ql))
        assert actual.shape[1:] == hard.shape
        for row in actual:
            np.testing.assert_array_equal(row.view(np.uint64), hard.view(np.uint64))


def test_host_lwf_bound_default_gaps(bound_inputs):
    columns, lanes = bound_inputs
    for name, pairs in columns.items():
        gaps = []
        for q, ql in pairs:
            smooth = _host_bound_outputs(q, ql, BOUND_WIDTH)
            hard = _host_bound_outputs(q, ql, 0.0)
            gaps.append(np.max(np.abs(smooth - hard), axis=2))
        measured = np.maximum.reduce(gaps)
        np.testing.assert_allclose(
            measured, np.broadcast_to(
                RECORDED[name]["host_bound_default"]["max_abs_gap_vs_host_hard"], measured.shape),
            rtol=1e-6, atol=1e-12, err_msg=name)
    assert any(cells["max_abs_gap_vs_hard"] > 1e-12 for cells in lanes.values())
    for lane, cells in lanes.items():
        states = np.asarray(cells["violating_states"]).reshape(-1, 2)
        q, ql = states.T
        smooth = _host_bound_outputs(q, ql, BOUND_WIDTH)
        hard = _host_bound_outputs(q, ql, 0.0)
        np.testing.assert_allclose(
            np.max(np.abs(smooth - hard), axis=1, initial=0.0), cells["max_abs_gap_vs_hard"],
            rtol=1e-6, atol=1e-12, err_msg=lane)


def test_host_lwf_bound_order_two_gradients():
    q = jnp.ones(2, dtype=jnp.float64)
    ql = jnp.array([-BOUND_WIDTH / 4, 1 + BOUND_WIDTH / 4])
    bound = jax.jit(partial(_host_bound_outputs, width=BOUND_WIDTH))
    check_grads(bound, (q, ql), order=2, modes=("fwd", "rev"), eps=1e-5)
    _, slopes = jax.jvp(lambda x: bound(q, x), (ql,), (jnp.ones_like(ql),))
    np.testing.assert_allclose(slopes, 0.75, rtol=1e-12)
    joined = jnp.array([0.0, 0.25, 1.0])
    result = bound(jnp.ones_like(joined), joined)
    np.testing.assert_array_equal(result, np.broadcast_to(joined, result.shape))
    inactive = jnp.array([0.0, -1.0])
    result, tangent = jax.jvp(bound, (inactive, ql), (q, q))
    np.testing.assert_array_equal(result, 0.0)
    assert np.isfinite(tangent).all()

    trace_parent = jnp.full(2, 1e-22, dtype=jnp.float32)
    trace_liquid = trace_parent * ql.astype(trace_parent.dtype)
    dq, dql = jax.grad(lambda q, ql: bound(q, ql).sum(), argnums=(0, 1))(
        trace_parent, trace_liquid)
    assert np.isfinite(dq).all() and np.isfinite(dql).all()


def test_lwf_bound_width_rejects_negative_at_seifert_beheng_entry():
    from legoesm.atmosphere.physics.microphysics.seifert_beheng import seifert_beheng_microphysics

    cfg = SeifertBehengConfig(
        variant="icon_2mom", icon_2mom_lprogmelt=True, icon_2mom_lwf_bound_width_rel=-1.0)
    with pytest.raises(ValueError, match="SeifertBehengConfig.icon_2mom_lwf_bound_width_rel"):
        seifert_beheng_microphysics(None, None, None, None, None, None, None, None, cfg)


def test_seifert_beheng_lwf_accepts_zero_host_bound_width(harness):
    from legoesm.atmosphere.physics.microphysics.output import HydrometeorState
    from legoesm.atmosphere.physics.microphysics.seifert_beheng import seifert_beheng_microphysics

    a, _, dt, _, _ = harness.read(FIXTURES / "whole_lwf_explicit.npz")
    a = {k: jnp.asarray(v[-5:-4, -4 if k in ("hhl", "w") else -3:]) for k, v in a.items()}
    hydro = HydrometeorState(
        **{f"q_{sp}": a[f"q{sp}"] for sp in "crisgh"},
        **{f"N_{sp}": a[f"qn{sp}"] * (a["rho"] if sp in "cr" else 1) for sp in "crisgh"},
        qgl=a["qgl"], qhl=a["qhl"])
    cfg = SeifertBehengConfig(variant="icon_2mom", icon_2mom_lprogmelt=True,
                             icon_2mom_i2mom_solver=0, icon_2mom_lwf_bound_width_rel=0.0)
    out = seifert_beheng_microphysics(
        a["tk"], a["qv"], hydro, a["pres"], None, a["rho"], a["dz"], dt, cfg,
        w_half=a["w"], z_half=a["hhl"], n_inact=a["ninact"])
    assert out.dqgl_dt is not None and out.dqhl_dt is not None
    assert all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(out))
