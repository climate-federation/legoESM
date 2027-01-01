"""NH fixer contract tests; full steps reuse the production DCMIP fixture.

No verified NH consv_te Fortran executable exists in this harness. Analytic
quadrature tests below are formula checks, not a binary-oracle verdict.
"""

import json
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads
from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import (
    FV3DuoConfig,
    FV3DuoDynamicsModel,
    duo_sw_deck,
)
from legoesm.core import fv3_dynamics as dyn
from legoesm.core.fv3_mapz import CONSV_MIN, close_out_pt
from legoesm.core.precision import PrecisionPolicy, set_policy
from legoesm.grids.fv3_native_gridstruct import FV3_CP_AIR, FV3_GRAV, FV3_KAPPA, FV3_RDGAS

from tests.atmosphere.hydrostatic.unit import test_fv3_duo_dynamics as fixtures

bundle = fixtures.bundle
_drop_compiled_graphs = fixtures._drop_compiled_graphs
N, NG, KM = fixtures.N, fixtures.NG, fixtures.KM


CV = FV3_CP_AIR - FV3_RDGAS


def _gate(history):
    """Forward-error envelope: 64 rounding operations per level per step.

    This is a conservative analytic fp64 envelope, not a measured tolerance.
    Finite values are mandatory; the identical gate rejects the off arm.
    """
    h = np.asarray(history, dtype=float)
    assert np.isfinite(h).all()
    count = 64 * KM * np.arange(1, len(h))
    gamma = count * np.finfo(np.float64).eps
    gamma = gamma / (1 - gamma)
    assert np.all(np.abs(h[1:] - h[0]) <= gamma * abs(h[0]))


def _columns(model, state, include_lid=True):
    c = model._ctx_jax

    def stack(k):
        return jnp.stack([g[k] for g in c.gs6])

    hs = jnp.stack(c.hs6)
    return dyn.total_energy_2d_nonhydrostatic_jax(
        state["pt"],
        state["delp"],
        state["u"],
        state["v"],
        state["delz"],
        state["w"],
        hs,
        stack("rsin2"),
        stack("cosa_s"),
        cv=CV,
        grav=FV3_GRAV,
        ptop=model.ptop,
        n=N,
        ng=NG,
        include_lid=include_lid,
    )


def test_analytic_nh_energy_and_lid():
    """Nonzero terrain, nonuniform layers, w and cross-metric KE.

    Three layers of thickness 1,2,3 m, hs=10, g supplied explicitly.
    u=2, v=3, rsin2=2, cosa_s=1/4 -> K_D=10 per mass unit.
    """
    n, ng = 1, 0
    sh = (6, 1, 1, 3)
    dp = jnp.broadcast_to(jnp.array([2.0, 3.0, 4.0]), sh)
    pt = jnp.full(sh, 7.0)
    dz = jnp.broadcast_to(jnp.array([-1.0, -2.0, -3.0]), sh)
    w = jnp.full(sh, 4.0)
    u = jnp.full((6, 1, 2, 3), 2.0)
    v = jnp.full((6, 2, 1, 3), 3.0)
    hs = jnp.full((6, 1, 1), 10.0)
    kw = dict(cv=5.0, grav=2.0, ptop=11.0, n=n, ng=ng)
    # Phi interfaces 22,20,16,10 -> layer means 21,18,13.
    expected = 2 * (35 + 21 + 8 + 10) + 3 * (35 + 18 + 8 + 10) + 4 * (35 + 13 + 8 + 10)
    args = (pt, dp, u, v, dz, w, hs, hs * 0 + 2, hs * 0 + 0.25)
    e = dyn.total_energy_2d_nonhydrostatic_jax(*args, **kw, include_lid=False)
    h = dyn.total_energy_2d_nonhydrostatic_jax(*args, **kw)
    np.testing.assert_array_equal(e, expected)
    np.testing.assert_array_equal(h - e, 11 * 22)
    np.testing.assert_array_equal(
        jax.jit(lambda *a: dyn.total_energy_2d_nonhydrostatic_jax(*a, **kw))(*args), h
    )
    # Planted missing-w defect is resolved at a nonzero value.
    bad = dyn.total_energy_2d_nonhydrostatic_jax(
        pt, dp, u, v, dz, w * 0, hs, args[-2], args[-1], **kw
    )
    assert np.all(np.asarray(h - bad) == 9 * 8)


def test_nonzero_dtmp_response_gradients_and_fixed_lid():
    """Heating changes only T. H response uses cv, not cp, at fixed delz."""
    area = jnp.ones((6, 1, 1))
    dp, pkz = jnp.array([2.0, 3.0, 4.0]), jnp.array([0.3, 0.6, 0.9])
    den = jnp.full((6, 1, 1), jnp.sum(dp * pkz))
    initial = jnp.full((6, 1, 1), 100.0)

    def response(x, heat_capacity=CV):
        dtmp = dyn.energy_fixer_dtmp_jax(initial, initial - x, den, area, consv=1.0, n=1, ng=0)
        pt = jnp.zeros((1, 1, 3))  # isolate the nonzero linear heat response
        out = close_out_pt(
            pt,
            pkz[None, None, :],
            [],
            sphum_index=None,
            r_vir=0.0,
            dtmp=dtmp,
            cp=heat_capacity,
            n=1,
            ng=0,
            fixer_on=True,
        )
        return jnp.sum(CV * dp * (out - pt))

    x = jnp.asarray(7.0)
    np.testing.assert_allclose(response(x), x, rtol=2e-14)
    check_grads(response, (x,), order=2, modes=("fwd", "rev"), atol=1e-6, rtol=1e-6)
    assert float(jax.grad(response)(x)) != 0.0
    # A planted cp application loses R/cp of the injected energy.
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(response(x, FV3_CP_AIR), x, rtol=2e-14)


def test_nh_full_steps_budget_control_and_jit(bundle):
    set_policy(PrecisionPolicy.fp64())
    base = FV3DuoConfig(
        km=KM,
        n_split=2,
        k_split=1,
        hydrostatic=False,
        consv_te=0.0,
        consv_te_adiabatic=True,
        consv_te_include_lid=True,
        conserve_energy=False, conserve_momentum=False,
    )
    off = FV3DuoDynamicsModel(bundle, base, step_face_batched=True)
    on = FV3DuoDynamicsModel(bundle, base._replace(consv_te=1.0), step_face_batched=True)
    start = on.dcmip16_initial_state()
    hydro = FV3DuoDynamicsModel(bundle, base._replace(hydrostatic=True))
    source = hydro.dcmip16_initial_state()
    # make_nh starts from w = 0 whatever the hydrostatic bundle carries.
    source["state"] = {**source["state"], "w": jnp.ones_like(source["state"]["pt"])}
    converted = on.nh_from_hydrostatic_bundle(source)
    for a, b in zip(jax.tree_util.tree_leaves(start), jax.tree_util.tree_leaves(converted)):
        np.testing.assert_array_equal(a, b)

    ci = slice(NG, NG + N)
    area = np.stack([g["area"][ci, ci] for g in bundle.ctx_np["gs6"]])

    def budgets(s):
        e = np.asarray(_columns(on, s, False))
        h = np.asarray(_columns(on, s, True))
        mass = np.asarray(s["delp"])[:, ci, ci].sum(-1)
        return [
            float(np.sum(e * area) / FV3_GRAV),
            float(np.sum((h - e) * area) / FV3_GRAV),
            float(np.sum(h * area) / FV3_GRAV),
            float(np.sum(mass * area) / FV3_GRAV),
        ]

    histories = {}
    one = {}
    for name, model in [("off", off), ("on", on)]:
        b = start
        rows = [budgets(b["state"])]
        for step in range(10):
            b = model.step(b, 60.0)
            rows.append(budgets(b["state"]))
            if step == 0:
                one[name] = b
        histories[name] = rows
    out = os.environ.get("FV3_CONSV_RESULTS")
    if out:
        Path(out).write_text(
            json.dumps(
                {
                    "columns": ["e_J", "lid_J", "H_J", "mass_kg"],
                    "job_id": os.environ.get("SLURM_JOB_ID"),
                    "imported_core": dyn.__file__,
                    "precision": "fp64",
                    "dt_s": 60.0,
                    "N": N,
                    "km": KM,
                    "histories": histories,
                },
                indent=2,
            )
            + "\n"
        )
    _gate(np.asarray(histories["on"])[:, 2])
    with pytest.raises(AssertionError):
        _gate(np.asarray(histories["off"])[:, 2])
    # Fixer itself transfers no mass or momentum: same input, only T differs.
    for k in ("delp", "u", "v", "w", "delz"):
        np.testing.assert_array_equal(one["on"]["state"][k], one["off"]["state"][k])
    for name in ("on", "off"):
        _gate(np.asarray(histories[name])[:, 3])
    assert np.max(np.abs(np.asarray(one["on"]["state"]["pt"] - one["off"]["state"]["pt"]))) > 0.0
    # An active fixer without the opt-in would correct nothing, so it raises.
    silent = FV3DuoDynamicsModel(
        bundle, base._replace(consv_te=1.0, consv_te_adiabatic=False), step_face_batched=True
    )
    with pytest.raises(ValueError, match="consv_te_adiabatic=True"):
        silent.step(start, 60.0)
    # The dead band is fixer-off, with or without the opt-in.
    for strength in (CONSV_MIN, -CONSV_MIN):
        guard = FV3DuoDynamicsModel(
            bundle,
            base._replace(consv_te=strength, consv_te_adiabatic=False),
            step_face_batched=True,
        )
        guarded = guard.step(start, 60.0)
        for k in start["state"]:
            np.testing.assert_array_equal(guarded["state"][k], one["off"]["state"][k])
    # Eager composed step versus the public JIT factory (same state/carry).
    eager = dyn.fv_dynamics_step(
        on._ctx_jax,
        start["state"],
        start["press"],
        q=start["q"],
        omga=start["omga"],
        nh=start["nh"],
        bdt=60.0,
        km=KM,
        k_split=1,
        n_split=2,
        ptop=on.ptop,
        ak=on.ak,
        bk=on.bk,
        akap=FV3_KAPPA,
        cp_air=FV3_CP_AIR,
        kord_mt=base.kord_mt,
        kord_tm=base.kord_tm,
        kord_tr=base.kord_tr,
        hydrostatic=False,
        w_limiter=True,
        batched=True,
        consv_te=1.0,
        consv_te_adiabatic=True,
        cfg=duo_sw_deck(
            nord=base.nord,
            d4_bg=base.d4_bg,
            vtdm4=base.vtdm4,
            sponge_del2_top_layers=base.sponge_del2_top_layers,
            sponge_del2_top_factor=base.sponge_del2_top_factor,
            sponge_d2_top=base.sponge_d2_top,
            d_con=base.d_con,
        ),
    )
    for a, b in zip(
        jax.tree_util.tree_leaves(eager["state"]), jax.tree_util.tree_leaves(one["on"]["state"])
    ):
        np.testing.assert_allclose(a, b, rtol=5e-12, atol=5e-12)


def test_plot_preserves_nonzero_signed_data(tmp_path):
    import importlib.util

    script = Path(__file__).resolve().parents[2] / "scripts/plot/plot_fv3_nh_consv.py"
    spec = importlib.util.spec_from_file_location("fv3_consv_plot", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    data = {
        "N": 1,
        "km": 3,
        "dt_s": 60,
        "kind": "synthetic plot control",
        "histories": {
            "on": [[10, 1, 11, 2], [9, 2, 11, 2]],
            "off": [[10, 1, 11, 2], [8, 2, 10, 2]],
        },
    }
    out = tmp_path / "plot.png"
    mod.plot_results(data, out)
    assert out.stat().st_size > 0


def test_benchmark_contract_flags_required():
    import importlib.util

    script = Path(__file__).resolve().parents[2] / "scripts/bench/bench_fv3_duo_era5_nh_3h.py"
    spec = importlib.util.spec_from_file_location("fv3_consv_bench", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    with pytest.raises(SystemExit) as exc:
        mod.main(
            [
                "--era5-zarr",
                "unused",
                "--resolution",
                "192",
                "--eta",
                "fv3_l64_gfs",
                "--km",
                "64",
                "--dt",
                "150",
                "--k-split",
                "1",
                "--n-split",
                "8",
                "--terrain-filter-iter",
                "4",
            ]
        )
    assert exc.value.code == 2  # missing all three explicit consv choices
    assert mod._finite({"x": jnp.asarray([1.0, 2.0])}, jax)
    assert not mod._finite({"x": jnp.asarray([1.0, float("nan")])}, jax)


def test_pinned_aam_quadrature():
    from legoesm.diagnostics.angular_momentum import aam_column_from_layer_mass

    # Synthetic equatorial columns: r=3, Omega=2, dp=2, A=5, g=5.
    args = (jnp.zeros((2, 3)), jnp.full((2, 3), 2.0), jnp.zeros(2), jnp.full((2,), 5.0), 3.0)
    np.testing.assert_array_equal(aam_column_from_layer_mass(*args, g=5.0, omega=2.0), 108.0)
    changed = aam_column_from_layer_mass(jnp.ones((2, 3)), *args[1:], g=5.0, omega=2.0)
    np.testing.assert_array_equal(changed, 126.0)


def test_benchmark_budget_matches_fixer_integral(bundle):
    import importlib.util

    from legoesm.core.fv3_native_physics_coupling import stack_held_suarez_metrics

    script = Path(__file__).resolve().parents[2] / "scripts/bench/bench_fv3_duo_era5_nh_3h.py"
    spec = importlib.util.spec_from_file_location("fv3_consv_bench", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = FV3DuoDynamicsModel(bundle, FV3DuoConfig(km=KM, n_split=2, hydrostatic=False))
    b = model.dcmip16_initial_state()
    view = mod.make_view(model, stack_held_suarez_metrics(bundle.ctx_np)[0])
    got = mod.budgets(model, b, view)
    ci = slice(NG, NG + N)
    area = np.stack([g["area"][ci, ci] for g in bundle.ctx_np["gs6"]])
    want = float(np.sum(np.asarray(_columns(model, b["state"])) * area) / FV3_GRAV)
    np.testing.assert_allclose(got["closed_energy"], want, rtol=4 * np.finfo(float).eps)
    assert np.isfinite(list(got.values())).all()


@pytest.mark.parametrize("stage", ["C", "D", "both"])
@pytest.mark.parametrize("sign,level,floor,stretch,dt_s", [
    ("loss", 0, 0.97, 1.3, 1.0), ("gain", -1, 1.027, 1.0, 60.0)], ids=["loss", "gain"])
def test_binding_sim1_floor_closed_by_existing_fixer(
        bundle, monkeypatch, stage, sign, level, floor, stretch, dt_s):
    """Actual C/D integration, both work signs, no second correction.

    dH/d(thickness) = hydrostatic pressure - layer pressure, so a floor
    below hydrostatic removes energy and one above it adds energy. Loss: top
    layer stretched 1.3x (p about 0.7 pm), floored at 0.97 pm, 1 s step so the
    layer stays expanded. Gain: lowest layer floored at 1.027 pm.
    All other layers retain the production floor. Synthetic stress test.
    """
    import sys
    import hashlib
    import subprocess
    from datetime import datetime, timezone
    import legoesm.core.fv3_nh_core as nc
    from tests.validate.test_sim1_floor_binding_census import m as census

    set_policy(PrecisionPolicy.fp64())
    real = nc.sim1_solver
    observations = []

    def forced(dt, rgas, gama, kappa, dm, pm, pem, w, dz, pt, ws, p_fac):
        caller = sys._getframe(1).f_code.co_name
        selected = stage == "both" or caller == {
            "C": "riem_solver_c", "D": "riem_solver3"}.get(stage)
        result = real(dt, rgas, gama, kappa, dm, pm, pem, w, dz, pt, ws, p_fac)
        if selected:
            # p_fac is one number per solve and changes thickness only.
            dz_f = real(dt, rgas, gama, kappa, dm, pm, pem, w, dz, pt, ws, floor)[2]
            result = (*result[:2], result[2].at[:, level].set(dz_f[:, level]))
            dz_u = real(dt, rgas, gama, kappa, dm, pm, pem, w, dz, pt, ws, 0.0)[2]
            work = census.floor_work(dm, pt, result[2], dz_u, rgas, kappa, pem[:, 0])
            bound = jnp.sum(result[2] != dz_u)
            jax.debug.callback(lambda w, n: observations.append((float(w), int(n))),
                               jnp.sum(work), bound)
        return result

    monkeypatch.setattr(nc, "sim1_solver", forced)
    cfg = FV3DuoConfig(km=KM, n_split=2, k_split=1, hydrostatic=False,
                       consv_te_adiabatic=True, consv_te_include_lid=True,
                       conserve_energy=False, conserve_momentum=False)
    on = FV3DuoDynamicsModel(bundle, cfg._replace(consv_te=1.0), step_face_batched=True)
    off = FV3DuoDynamicsModel(bundle, cfg._replace(consv_te=0.0), step_face_batched=True)
    start = on.dcmip16_initial_state()
    start["state"]["delz"] = start["state"]["delz"].at[..., level].multiply(stretch)
    ci = slice(NG, NG + N)
    area = np.stack([g["area"][ci, ci] for g in bundle.ctx_np["gs6"]])

    def h(state):
        return float(np.sum(np.asarray(_columns(on, state)) * area) / FV3_GRAV)

    initial = h(start["state"])
    # Counterfactual with the same solver and initial state, without forcing.
    # This prevents ordinary off-fixer drift from masquerading as floor work.
    monkeypatch.setattr(nc, "sim1_solver", real)
    baseline = FV3DuoDynamicsModel(bundle, cfg, step_face_batched=True)
    unforced = baseline.step(start, dt_s)
    h_unforced = h(unforced["state"])
    monkeypatch.setattr(nc, "sim1_solver", forced)
    result_on = on.step(start, dt_s)
    jax.effects_barrier()
    on_observations = list(observations)
    observations.clear()
    result_off = off.step(start, dt_s)
    jax.effects_barrier()
    assert observations and sum(n for _, n in observations) > 0
    # Callbacks are unordered; only commutative statistics define this lane.
    assert sum(n for _, n in observations) == sum(n for _, n in on_observations)
    work = sum(w for w, _ in on_observations)
    h_on, h_off = h(result_on["state"]), h(result_off["state"])
    print("FLOOR_RAW", stage, sign, "work", work, "initial", initial, "on", h_on - initial,
          "off", h_off - initial, "unforced", h_unforced - initial, "[J]", flush=True)
    assert (work < 0) if sign == "loss" else (work > 0)
    _gate([initial, h_on])
    if (stage, sign) != ("C", "loss"):
        # C thickness is scratch; in that 1 s case its effect on the accepted
        # energy (about 3e8 of 7e23 J) is below the gate's rounding envelope.
        with pytest.raises(AssertionError):
            _gate([h_unforced, h_off])
    with pytest.raises(AssertionError):
        _gate([initial, h_off])
    # Reversed correction is a separate planted defect, using the same gate.
    with pytest.raises(AssertionError):
        _gate([initial, h_off - (h_on - h_off)])
    for key in ("delp", "u", "v", "w", "delz"):
        np.testing.assert_array_equal(result_on["state"][key], result_off["state"][key])
    mean_area = float(np.sum(area))
    row = dict(stage=stage, sign=sign, initial_J=initial,
               git_sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
               job_id=os.environ.get("SLURM_JOB_ID"),
               measured_utc=datetime.now(timezone.utc).isoformat(),
               environment={key: os.environ.get(key) for key in (
                   "JAX_PLATFORMS", "JAX_ENABLE_X64", "XLA_FLAGS", "JAX_DEBUG_NANS",
                   "OMP_NUM_THREADS", "SLURM_CPUS_PER_TASK", "SLURM_JOB_NODELIST")},
               test_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               core_sha256=hashlib.sha256(Path(nc.__file__).read_bytes()).hexdigest(),
               config=cfg._asdict(), N=N, dt_s=dt_s, forced_p_fac=floor, stretch=stretch,
               forced_level=level, fixer_strengths=[0.0, 1.0], precision="fp64",
               on_residual_J_m2=(h_on-initial)/mean_area,
               off_residual_J_m2=(h_off-initial)/mean_area,
               unforced_residual_J_m2=(h_unforced-initial)/mean_area,
               floor_induced_J_m2=(h_off-h_unforced)/mean_area,
               projection_sample_sum_J_m2=work,
               binding_count=sum(n for _, n in on_observations))
    print("FLOOR_BUDGET", json.dumps(row), flush=True)
    out = os.environ.get("FV3_FLOOR_RESULTS")
    if out:
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")


@pytest.mark.parametrize("p_fac", [None, 0.05], ids=["default", "FV3"])
def test_the_model_s_default_has_no_floor(bundle, monkeypatch, p_fac):
    """The top layer, stretched 30 times, is solved to 4 % of its hydrostatic pressure: FV3's
    floor shrinks it and takes energy, the model's default does neither (#2769)."""
    import legoesm.core.fv3_nh_core as nc
    from tests.validate.test_sim1_floor_binding_census import m as census

    set_policy(PrecisionPolicy.fp64())
    seen = []
    monkeypatch.setattr(nc, "sim1_solver", census.make_wrapper(nc.sim1_solver, seen, None, 1e-9))
    cfg = FV3DuoConfig(km=KM, n_split=2, k_split=1, hydrostatic=False,
                       **({} if p_fac is None else {"p_fac": p_fac}))
    model = FV3DuoDynamicsModel(bundle, cfg, step_face_batched=True)
    start = model.dcmip16_initial_state()
    start["state"]["delz"] = start["state"]["delz"].at[..., 0].multiply(30.0)
    after = model.step(start, 1.0)
    jax.effects_barrier()
    lowest, floored, _, _, undefined, net, work = map(np.array, list(zip(*seen))[:7])
    print("FLOOR_DEFAULT", p_fac, "lowest", lowest.min(), "floored", floored.sum(), "net", net.sum(), "work", work.sum())
    assert undefined.sum() == 0 and np.isfinite(np.asarray(after["state"]["delz"])).all()
    if p_fac is None:
        assert 0.0 < lowest.min() < 0.05 and floored.sum() == 0 and work.sum() == 0.0
    else:
        assert floored.sum() > 0 and net.sum() < 0.0


@pytest.mark.parametrize("resolution", [24, 48])
def test_production_duo_resolved_core_is_hydrostatic(resolution):
    """The shipped production duo decks do not select the NH core.

    This is distinct from the optional column energy_fixer=True, which is
    not the raw dynamics consv_te flag. Do not equate these two fixers.
    """
    from scripts.run.run_amip import build_arg_parser, build_config_from_args, _postprocess_args
    from legoesm.driver.run_config_yaml import load_yaml_config
    from tests.unit.test_run_amip_cli import _AMIP_DUMMY_PATHS

    deck = Path(__file__).resolve().parents[2] / f"config/amip/amip_production_fv3duo_c{resolution}.yaml"
    parser = build_arg_parser()
    parser.set_defaults(**load_yaml_config(str(deck), parser))
    cfg = build_config_from_args(_postprocess_args(parser.parse_args(_AMIP_DUMMY_PATHS), parser))
    assert cfg.dycore.discretization == "fv3_duo"
    assert cfg.dycore.model_type == "hydrostatic"
    assert cfg.dycore.column_lane
    print("PRODUCTION_CORE", deck.name, cfg.dycore.model_type, flush=True)
