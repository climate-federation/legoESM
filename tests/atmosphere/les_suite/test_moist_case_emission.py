"""End-to-end moist reference emission on tiny grids (CPU, x64): each cloudy case
driver (BOMEX, DYCOMS RF01 / RF02, ASTEX, RICO) runs with Kessler microphysics and
``--emit-suite-artifact``; the artifact must carry the turbulence + moisture
statistics, the realised surface series, the microphysics record the SCM reads,
and the printed column budgets must close to round-off."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_RUN = Path(__file__).resolve().parents[3] / "scripts" / "run"
_TINY = ["--nx", "8", "--ny", "8", "--nz", "12", "--record-frames", "3",
         "--microphysics", "kessler", "--print-every", "100000"]


def _load(name):
    if str(_RUN) not in sys.path:
        sys.path.insert(0, str(_RUN))
    spec = importlib.util.spec_from_file_location(name, _RUN / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _budget_lines(out):
    rows = {}
    for line in out.splitlines():
        if line.strip().startswith("budget "):
            parts = line.split()
            rows[parts[1].rstrip(":")] = {
                k: float(v) for k, v in (t.split("=") for t in parts[2:])}
    return rows


_CASES = [
    ("run_bomex_les", ["--hours", "0.004", "--dt", "1.0"], "bomex_cu"),
    ("run_dycoms_les", ["--case", "dycoms", "--hours", "0.002"], "dycoms_rf01_sc"),
    ("run_dycoms_les", ["--case", "rf02", "--hours", "0.002"], "dycoms_rf02_sc"),
    ("run_dycoms_les", ["--case", "astex", "--hours", "0.002"], "astex_sc"),
    ("run_rico_les", ["--hours", "0.004", "--dt", "1.0"], "rico_cu"),
]


@pytest.mark.parametrize("driver, case", [
    ("run_bomex_les", None), ("run_dycoms_les", "astex"),
    ("run_dycoms_les", "dycoms"), ("run_dycoms_les", "rf02"),
])
@pytest.mark.parametrize("sharpness", [None, 1e30])
def test_kessler_sharpness_reaches_les_adapter(driver, case, sharpness, tmp_path, monkeypatch):
    mod = _load(driver)
    argv = [driver, "--microphysics", "kessler", "--output", str(tmp_path)]
    expected = mod.KesslerConfig()
    if case is not None:
        argv += ["--case", case]
    if case in (None, "astex"):
        expected = expected._replace(autoconversion_rate=0.0)
    if sharpness is not None:
        argv += ["--kessler-saturation-sharpness", str(sharpness)]
        expected = expected._replace(saturation_sharpness=sharpness)
    monkeypatch.setattr(sys, "argv", argv)
    grid = SimpleNamespace(dz=40.0)
    build_result = (grid, None, None, None)
    if driver == "run_bomex_les":
        build_result += (None,)
    monkeypatch.setattr(mod, "build", lambda *_: build_result)

    class AdapterReached(Exception):
        pass

    def check_adapter(config, *_):
        assert config.scheme == "kessler"
        assert config.kessler == expected
        assert mod.microphysics_record(config)["kessler"] == dict(expected._asdict())
        raise AdapterReached

    monkeypatch.setattr(mod, "make_les_microphysics_fn", check_adapter)
    with pytest.raises(AdapterReached):
        mod.main()


@pytest.mark.parametrize("driver", ["run_bomex_les", "run_dycoms_les"])
def test_kessler_sharpness_rejected_for_other_microphysics(driver, monkeypatch, capsys):
    mod = _load(driver)
    monkeypatch.setattr(sys, "argv", [driver, "--microphysics", "morrison",
                                    "--kessler-saturation-sharpness", "1e30"])
    with pytest.raises(SystemExit, match="2"):
        mod.parse_args()
    assert "requires --microphysics kessler" in capsys.readouterr().err


@pytest.mark.parametrize("driver,extra,label", _CASES, ids=[c[2] for c in _CASES])
def test_moist_driver_emits_complete_artifact_and_closes_budgets(
        driver, extra, label, tmp_path, capsys, monkeypatch):
    from legoesm.atmosphere.les_suite.bridge import (
        MOIST_STAT_FIELDS,
        SURFACE_SERIES_FIELDS,
        TURBULENCE_STAT_FIELDS,
        load_artifact,
        surface_flux_fn,
    )
    from legoesm.atmosphere.les_suite.scm_runner import moist_scm_microphysics
    from legoesm.constants import c_pd
    mod = _load(driver)
    reference = None
    p_sfc = None
    grid = None
    upper_sounding = None
    if driver in ("run_bomex_les", "run_dycoms_les"):
        build = mod.build

        def capture_build(*args):
            nonlocal grid, reference, p_sfc, upper_sounding
            result = build(*args)
            grid, _, reference, forcing = result[:4]
            p_sfc = forcing["p_sfc"]
            upper_sounding = forcing.get("upper_boundary_sounding")
            return result

        monkeypatch.setattr(mod, "build", capture_build)
    art_path = tmp_path / f"{label}.npz"
    # the registry name goes in --case-label (the drivers' default labels are the
    # deck names); the scorecard resolves an artifact's regime by that name
    monkeypatch.setattr(sys, "argv", [driver] + _TINY + extra + [
        "--case-label", label, "--output", str(tmp_path / "rec"),
        "--emit-suite-artifact", str(art_path)])
    assert mod.main() == 0
    out = capsys.readouterr().out
    art = load_artifact(art_path)
    if driver in ("run_bomex_les", "run_dycoms_les"):
        pressure = art.les_setup["reference_pressure"]
        assert pressure["p_c_Pa"] == np.asarray(reference.p_c).tolist()
        assert pressure["p_f_Pa"] == np.asarray(reference.p_f).tolist()
        assert pressure["rho_c_kg_m3"] == np.asarray(reference.rho_c).tolist()
        assert isinstance(pressure["p_sfc_Pa"], float)
        assert pressure["p_sfc_Pa"] == p_sfc
        assert pressure["method"]
    from legoesm.atmosphere.les_suite import get_case, list_cases, register_default_catalog
    if not list_cases():
        register_default_catalog()
    assert get_case(art.case_name).driver == f"{driver}.py"
    # --record-frames 3 = initial + two in-loop frames, plus the terminal state
    assert art.is_moist and art.case_name == label and art.nt == 4
    t_s = np.asarray(art.times_s)
    hours = float(extra[extra.index("--hours") + 1])
    assert t_s[0] == 0.0 and t_s[-1] >= hours * 3600.0 and np.all(np.diff(t_s) > 0)
    for name in (TURBULENCE_STAT_FIELDS + SURFACE_SERIES_FIELDS + MOIST_STAT_FIELDS
                 + ("w_qv_s", "w_qv_s_cum", "precip_s", "precip_s_cum",
                    "wqt_sgs", "qc")):
        arr = np.asarray(getattr(art, name))
        assert arr.shape[0] == art.nt and np.all(np.isfinite(arr)), name
    # SGS fluxes are the closure's own, not zeros; the surface face is the applied flux
    assert np.max(np.abs(np.asarray(art.wqt_sgs))) > 0.0
    assert np.max(np.abs(np.asarray(art.wtheta_sgs))) > 0.0
    assert np.asarray(art.w_qv_s_cum)[0] == 0.0 and np.asarray(art.precip_s_cum)[-1] >= 0.0
    # the SCM is driven by the realised moisture-flux series: its interval means
    # integrate to exactly the recorded integral
    fn = surface_flux_fn(art, "w_qv_s")
    t, cum = np.asarray(art.times_s), np.asarray(art.w_qv_s_cum)
    integral = sum(float(fn(0.5 * (t[k] + t[k + 1]))) * (t[k + 1] - t[k])
                   for k in range(art.nt - 1))
    np.testing.assert_allclose(integral, cum[-1], rtol=1e-12)
    # the SCM arm runs the LES's own microphysics, coefficients included
    mp = moist_scm_microphysics(art)
    assert mp.scheme == "kessler"
    assert art.les_setup["microphysics"]["kessler"] == dict(mp.kessler._asdict())
    assert art.les_setup["deck_record_version"] == 4
    if driver == "run_dycoms_les":
        assert art.les_setup["longwave"] == {
            "rule": "SAM rad_simple.f90",
            "density_at_inversion": label != "astex_sc",
            "cp_j_kg_k": 1015.0 if label == "astex_sc" else c_pd,
            "density": "cell centre at face",
        }
    else:
        assert art.les_setup["longwave"] is None
    if label in ("astex_sc", "bomex_cu"):
        theta_l, q_t = np.asarray(upper_sounding[1])[0]
        assert art.les_setup["upper_boundary_nudging"] == {
            "rule": "SAM upperbound.f90 dolargescale",
            "levels": "top two centres",
            "fields": ["theta_l", "q_t"],
            "tau_s": 3600.0,
            "target": "deck snd (time-interpolated)",
            "z_m": np.asarray(grid.z_c)[-2:].tolist(),
            "theta_l_K": theta_l.tolist(),
            "q_t_kg_kg": q_t.tolist(),
            "z_low_face_m": float(grid.z_f[-3]),
            "z_top_m": float(grid.z_f[-1]),
        }
        assert art.les_setup["precipitation_on"] is False
        assert mp.kessler.autoconversion_rate == 0.0
        if label == "astex_sc":
            z = [0.0, 2000.0, 3000.0]
            w = [0.0, -0.010, 0.0]
            stress = {"law": "wall_model_neutral", "z0_m": art.les_setup["z0_m"]}
            noise = {
                "rule": "SAM setperturb.f90 case(0)",
                "seed": 0, "draw": "1-2*uniform(0,1)",
                "theta_increment": "0.02 K * draw * (6-k) / Exner, k=1..5",
            }
        else:
            z = [0.0, 300.0, 500.0, 1500.0, 2100.0, 2500.0]
            w = [0.0, -0.0013, -0.0021, -0.0065, 0.0, 0.0]
            stress = {
                "law": "sam_sfc_tau_fxd", "tau0_m2_s2": 0.0784,
                "wind_floor_m_s": 1.0, "wind_floor_sharpness": 100.0,
            }
            noise = {
                "rule": "SAM setperturb.f90 case(5)",
                "seed": 0, "draw": "1-2*uniform(0,1) for z <= 1600 m",
                "theta_increment": "0.1 K * draw / Exner",
                "q_v_increment": "0.025e-3 kg/kg * same draw",
            }
        assert art.les_setup["subsidence"] == {
            "form": "theta_l_qt", "operator": "sam_local_upwind_interior",
            "momentum": True,
            "fields": ["u", "v", "theta_l", "q_t", "q_c", "q_r", "q_i", "q_s", "q_g",
                       "N_c", "N_r", "N_i"],
            "q_c": "own_gradient", "q_v": "q_t_remainder",
            "lsf_w_table": {"z_m": z, "w_m_s": w, "above_top": "zero"},
        }
        np.testing.assert_allclose(art.subsidence_w, np.interp(art.heights_m, z, w, right=0.0),
                                   rtol=1e-14, atol=1e-16)
        assert art.les_setup["surface_stress"] == stress
        assert art.les_setup["initial_noise"] == noise
        assert art.les_setup["sponge"] == {
            "rule": "SAM damping.f90", "tau_min_s": 60.0, "tau_max_s": 1800.0,
            "damp_depth_fraction": 0.3, "fields": ["u and v fluctuations", "w"],
        }
        assert art.les_setup["subsidence_species"] == ["q_v", "q_c", "q_r", "q_i", "q_s", "q_g"]
        assert "deck_doprecip" not in art.les_setup
        assert "kessler_autoconversion" not in art.les_setup
    else:
        assert art.les_setup["upper_boundary_nudging"] is None
    # subsidence sinks (positive-up convention) wherever it is applied
    assert float(np.min(np.asarray(art.subsidence_w))) < 0.0
    rows = _budget_lines(out)
    assert set(rows) == {"theta", "u", "v", "water", "micro_water",
                         "micro_enthalpy", "positivity_water",
                         "positivity_enthalpy"}, out
    assert art.les_setup["positive_mode"] == "conserving"   # never the water-creating clip
    for lab, r in rows.items():
        assert abs(r["residual"]) <= 1e-13 * abs(r["column"]) + 1e-15, (lab, r)
    assert rows["water"]["sfc_qv_flux"] > 0.0          # evaporation entered the column
    np.testing.assert_allclose(rows["micro_water"]["precip"],
                               -float(np.asarray(art.precip_s_cum)[-1]), rtol=1e-6, atol=1e-30)
    if driver != "run_dycoms_les":
        # theta_adv / qv_adv are what the LES forcing operator applies: one forcing
        # step on a height-uniform state (no subsidence term) changes θ and q_v by
        # exactly dt·theta_adv and dt·qv_adv (tls is a T tendency the LES converts
        # with the reference Exner; the SCM reads theta_adv as dθ/dt)
        import jax.numpy as jnp
        bx = getattr(mod, "bx", mod)
        monkeypatch.setattr(sys, "argv", [driver] + _TINY + extra)
        g, st, ref, forc, _th = bx.build(mod.parse_args(), jnp.float64)
        st0 = st._replace(theta=jnp.full_like(st.theta, 300.0),
                          tracers=st.tracers.at[..., 0].set(0.01))
        dt = 3.0
        st1 = bx.make_forcing_fn(g, ref, forc, jnp.float64)(st0, dt)
        dth = np.asarray((st1.theta - st0.theta).mean((0, 1))) / dt
        dqv = np.asarray((st1.tracers[..., 0] - st0.tracers[..., 0]).mean((0, 1))) / dt
        np.testing.assert_allclose(art.theta_adv, dth, rtol=1e-8, atol=1e-12)
        np.testing.assert_allclose(art.qv_adv, dqv, rtol=1e-8, atol=1e-15)
        assert float(np.max(np.abs(art.theta_adv))) > 0.0
        # A height-varying cloud-water profile exercises species dispatch.
        qc = st0.tracers.at[..., 1].set(1e-4 * jnp.linspace(0.0, 1.0, st0.theta.shape[-1]))
        st2 = bx.make_forcing_fn(g, ref, forc, jnp.float64)(st0._replace(tracers=qc), dt)
        if label == "rico_cu":
            assert g.cfg.fixed_surface_stress is None
            np.testing.assert_array_equal(st2.tracers[..., 1], qc[..., 1])
            assert art.les_setup["subsidence_species"] == ["q_v"]
        else:
            assert np.any(np.asarray(st2.tracers[..., 1] - qc[..., 1]) > 0.0)


def test_rico_records_interactive_surface_fluxes(tmp_path, monkeypatch, capsys):
    from legoesm.atmosphere.les_suite.bridge import load_artifact
    mod = _load("run_rico_les")
    art_path = tmp_path / "rico.npz"
    monkeypatch.setattr(sys, "argv", ["run_rico_les"] + _TINY + [
        "--hours", "0.004", "--dt", "1.0", "--output", str(tmp_path / "rec"),
        "--emit-suite-artifact", str(art_path)])
    assert mod.main() == 0
    art = load_artifact(art_path)
    w = np.asarray(art.w_qv_s)
    assert np.all(w > 0.0) and np.ptp(w) > 0.0          # bulk flux evolves with the state
    assert art.les_setup["surface"].startswith("interactive bulk")


def test_dycoms_theta_adv_is_the_lw_cooling(tmp_path, monkeypatch, capsys):
    from legoesm.atmosphere.les_suite.bridge import load_artifact
    mod = _load("run_dycoms_les")
    arts = []
    # the applied radiative forcing is accumulated every step it fires, so the
    # exchanged profile cannot depend on how often the driver prints (the old
    # print-cadence sample gave zero cooling when nothing was printed)
    for every in ("1", "100000"):
        art_path = tmp_path / f"dycoms_{every}.npz"
        monkeypatch.setattr(sys, "argv", ["run_dycoms_les"] + _TINY + [
            "--case", "dycoms", "--hours", "0.004", "--print-every", every,
            "--output", str(tmp_path / f"rec_{every}"),
            "--emit-suite-artifact", str(art_path)])
        assert mod.main() == 0
        arts.append(load_artifact(art_path))
        rows = _budget_lines(capsys.readouterr().out)
    np.testing.assert_array_equal(arts[0].theta_adv_cum, arts[1].theta_adv_cum)
    art = arts[1]
    # the full time series of the applied cooling, not a late-window average
    assert art.theta_adv is None and art.theta_adv_cum.shape == (art.nt, art.nz)
    cum = np.asarray(art.theta_adv_cum)
    assert np.all(cum[0] == 0.0) and float(np.min(cum[-1])) < 0.0   # cloud-top cooling
    # its column integral is exactly the radiation term of the θ budget
    np.testing.assert_allclose(float(np.sum(cum[-1])) * (art.heights_m[1] - art.heights_m[0]),
                               rows["theta"]["rad_theta"], rtol=1e-6)
    assert art.les_setup["subsidence_species"] == ["q_v", "q_c"]
    assert float(np.max(np.abs(art.qv_adv))) == 0.0    # no prescribed q_v advection
    # the cloudy start is recorded: θ_l below the mean θ where cloud water exists
    assert float(np.max(np.asarray(art.qc)[0])) > 0.0


def test_rain_reaches_the_surface_and_the_microphysics_closes_with_it(
        tmp_path, monkeypatch, capsys):
    """A precipitating run (RF01 with Kessler autoconversion made fast so rain forms
    and falls out within minutes, through Klemp-Wilhelmson evaporation): the surface
    precipitation is nonzero, the microphysics' density-weighted water change
    equals minus that precipitation,
    and every column budget still closes to round-off."""
    from legoesm.atmosphere.les_suite.bridge import load_artifact
    from legoesm.atmosphere.physics.microphysics.config import (
        KesslerConfig,
        MicrophysicsConfig,
    )
    mod = _load("run_dycoms_les")
    fast = KesslerConfig(autoconversion_threshold=1e-4, autoconversion_rate=5e-2)

    def _cfg(**kw):
        if kw.get("scheme") == "kessler":
            kw.setdefault("kessler", fast)
        return MicrophysicsConfig(**kw)

    monkeypatch.setattr(mod, "MicrophysicsConfig", _cfg)
    art_path = tmp_path / "rain.npz"
    monkeypatch.setattr(sys, "argv", ["run_dycoms_les"] + _TINY + [
        "--case", "dycoms", "--hours", "0.08", "--output", str(tmp_path / "rec"),
        "--emit-suite-artifact", str(art_path)])
    assert mod.main() == 0
    rows = _budget_lines(capsys.readouterr().out)
    art = load_artifact(art_path)
    assert art.les_setup["microphysics"]["kessler"]["autoconversion_rate"] == 5e-2
    p_cum = float(np.asarray(art.precip_s_cum)[-1])
    assert p_cum > 1e-6                                     # rain left the column
    assert float(np.max(np.asarray(art.qr))) > 0.0
    np.testing.assert_allclose(rows["micro_water"]["d(column)"], -p_cum, rtol=1e-6)
    # 576 steps, each adding ~7 column-sum differences that round at ~1 ulp of the
    # column: the accumulated round-off bound grows with the step count
    n_steps = 0.08 * 3600.0 / 0.5
    for lab, r in rows.items():
        assert abs(r["residual"]) <= 2e-15 * n_steps * abs(r["column"]) + 1e-15, (lab, r)


def test_emit_requires_record_frames(tmp_path, monkeypatch):
    mod = _load("run_bomex_les")
    monkeypatch.setattr(sys, "argv", ["run_bomex_les"] + [
        "--nx", "8", "--ny", "8", "--nz", "12", "--hours", "0.001",
        "--microphysics", "kessler",
        "--record-frames", "0", "--output", str(tmp_path),
        "--emit-suite-artifact", str(tmp_path / "x.npz")])
    with pytest.raises(SystemExit, match="--record-frames"):
        mod.main()


def test_record_theta_l_derives_thetal_not_theta():
    # The spectral moist LES prognoses ACTUAL θ; recorded frames carry
    # θ_l = θ − (L_v/c_pd)·q_c/Π from θ + cloud q_c (slot 1), rain excluded.
    from legoesm import constants
    mod = _load("run_bomex_les")
    ny, nx, nz = 2, 2, 6
    theta = np.full((ny, nx, nz), 300.0)
    tr = np.zeros((ny, nx, nz, 4))
    tr[..., 1] = 1.0e-3
    tr[..., 2] = 5.0e-4
    exner = np.linspace(1.0, 0.9, nz)
    thl = mod._record_theta_l(SimpleNamespace(theta=theta, tracers=tr),
                              SimpleNamespace(exner_c=exner))
    expect = 300.0 - (constants.L_v / constants.c_pd) * 1.0e-3 / exner
    assert np.allclose(thl[0, 0], expect, rtol=1e-12)
    assert np.all(thl < theta)


def test_moist_cases_resolve_to_registry_regimes():
    from legoesm.atmosphere.les_suite import get_case, list_cases, register_default_catalog
    if not list_cases():
        register_default_catalog()
    assert get_case("dycoms_rf01_sc").regime == "stratocumulus"
    assert get_case("dycoms_rf02_sc").regime == "stratocumulus"
    assert get_case("astex_sc").regime == "stratocumulus"
    assert get_case("rico_cu").regime == "shallow_cumulus"
    assert get_case("bomex_cu").regime == "shallow_cumulus"


# --print-every 1 fills the 2nd-half time means; micro/radiation cadences > 1 make
# the step index matter across a resume (emission needs an RK scheme, so no AB2)
_RESUME_CASES = [
    ("run_bomex_les", ["--hours", f"{4 * 1.0 / 3600}", "--dt", "1.0", "--print-every", "1",
                       "--micro-every", "2"], "bomex_cu"),
    ("run_rico_les", ["--hours", f"{4 * 1.0 / 3600}", "--dt", "1.0", "--print-every", "1"],
     "rico_cu"),
    ("run_dycoms_les", ["--case", "dycoms", "--hours", f"{4 * 0.5 / 3600}",
                        "--print-every", "1", "--rad-every", "2", "--micro-every", "2"],
     "dycoms_rf01_sc"),
]


@pytest.mark.parametrize("driver,extra,label", _RESUME_CASES,
                         ids=[c[2] for c in _RESUME_CASES])
def test_moist_driver_resumed_run_is_bit_identical(driver, extra, label, tmp_path,
                                                   monkeypatch):
    """A run stopped at its wall limit after EVERY step (exit 75) and resumed from
    its checkpoint until done writes exactly the files of an uninterrupted run
    (artifact, recorded frames, final profiles); a checkpoint is refused by a run
    with another configuration, and removed once the run finishes."""
    from legoesm.atmosphere.les_suite.checkpoint import EXIT_CHECKPOINTED
    mod = _load(driver)

    def _run(name, more):
        art = tmp_path / f"{name}.npz"
        monkeypatch.setattr(sys, "argv", [driver] + _TINY + extra + [
            "--case-label", label, "--output", str(tmp_path / name),
            "--emit-suite-artifact", str(art)] + more)
        return mod.main(), art

    rc, ref = _run("whole", [])
    assert rc == 0
    ckpt = tmp_path / "run.ckpt"
    codes = []
    for _ in range(20):
        rc, got = _run("chained", ["--checkpoint", str(ckpt), "--wall-limit-s", "0"])
        codes.append(rc)
        if rc != EXIT_CHECKPOINTED:
            break
        if len(codes) == 1:
            other = ["--hours", str(2 * float(extra[extra.index("--hours") + 1]))]
            with pytest.raises(SystemExit, match="different run"):
                _run("chained", ["--checkpoint", str(ckpt), "--wall-limit-s", "0"]
                     + other)
    assert codes[-1] == 0 and len(codes) >= 3 and set(codes[:-1]) == {EXIT_CHECKPOINTED}
    assert not ckpt.exists()
    pairs = [(ref, got)] + [
        (f, tmp_path / "chained" / f.relative_to(tmp_path / "whole"))
        for f in sorted((tmp_path / "whole").rglob("*.npz"))]
    assert len(pairs) > 2
    for fa, fb in pairs:
        with np.load(fa, allow_pickle=True) as a, np.load(fb, allow_pickle=True) as b:
            assert sorted(a.files) == sorted(b.files), fa.name
            for k in a.files:
                assert np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind in "fc"), \
                    (fa.name, k)


def test_checkpoint_of_another_run_is_refused(tmp_path):
    from legoesm.atmosphere.les_suite.checkpoint import (
        load_checkpoint,
        save_checkpoint,
    )
    path = tmp_path / "c.ckpt"
    x = np.arange(5.0) / 3.0
    save_checkpoint(path, {"x": x, "n": 3}, "run-A")
    got = load_checkpoint(path, "run-A")
    np.testing.assert_array_equal(got["x"], x)
    assert int(got["n"]) == 3
    with pytest.raises(SystemExit, match="different run"):
        load_checkpoint(path, "run-B")
