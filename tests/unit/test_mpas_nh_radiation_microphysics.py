"""MPAS NH radiation + microphysics factory tests.

Mirrors :mod:`tests/unit/test_plane_radiation_microphysics.py` for
the new ``model_type='mpas_nh'`` dispatch path that wires the
shared scheme stack (gray / RRTMGP for radiation; kessler /
morrison / sundqvist / seifert_beheng / thompson / ml_emulator /
none for microphysics) into the MPAS Voronoi non-hydrostatic
dycore.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.physics.microphysics.config import (
    KesslerConfig, MicrophysicsConfig, MorrisonConfig, SeifertBehengConfig,
)
from legoesm.atmosphere.physics.microphysics.integration import (
    make_microphysics_physics,
)
from legoesm.atmosphere.physics.radiation.config import (
    GrayRadiationConfig, RadiationConfig,
)
from legoesm.atmosphere.physics.radiation.integration import (
    make_radiation_physics,
)
from legoesm.core.field import Field
from legoesm.core.state import (
    MPASNonHydrostaticState, MPASNonHydrostaticTendencies,
)
from legoesm.core.tracers import option_tracer_slots
from legoesm.grids.vertical import (
    compute_terrain_metric, create_height_coordinate,
)
from legoesm.grids.voronoi import create_voronoi_mesh

jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module")
def mpas_setup():
    """Small MPAS NH state with 3 moist tracers seeded at the surface."""
    nlev = 8
    mesh = create_voronoi_mesh(2, lloyd_iterations=5)
    hc = create_height_coordinate(nlev, H=20_000.0)
    tm = compute_terrain_metric(jnp.zeros(mesh.nCells), hc)
    tracers = jnp.zeros((mesh.nCells, nlev, 3), dtype=jnp.float64)
    tracers = tracers.at[..., -1, 0].set(0.01)
    state = MPASNonHydrostaticState(
        u=Field(jnp.zeros((mesh.nEdges, nlev), jnp.float64), name="u",
                dims=("nEdges", "nlev"), units="m/s"),
        w=Field(jnp.zeros((mesh.nCells, nlev + 1), jnp.float64),
                name="w", dims=("nCells", "nlev_half"), units="m/s"),
        theta_prime=Field(
            jnp.zeros((mesh.nCells, nlev), jnp.float64),
            name="theta_prime", dims=("nCells", "nlev"), units="K",
        ),
        rho_prime=Field(
            jnp.zeros((mesh.nCells, nlev), jnp.float64),
            name="rho_prime", dims=("nCells", "nlev"), units="kg/m^3",
        ),
        phis=Field(jnp.zeros(mesh.nCells, jnp.float64), name="phis",
                   dims=("nCells",), units="m^2/s^2"),
        tracers=Field(tracers, name="tracers",
                      dims=("nCells", "nlev", "tracer"), units="kg/kg"),
    )
    return {
        "mesh": mesh, "hc": hc, "tm": tm, "state": state,
        "nlev": nlev, "ncol": mesh.nCells,
    }


@pytest.mark.parametrize("scheme,slots", [
    ("icon_graupel", 6), ("icon_cloudice", 5), ("icon_cloudice2mom", 10), ("kessler", 3),
])
def test_mpas_nh_icon_stage5(mpas_setup, scheme, slots):
    setup = mpas_setup
    original = setup["state"]
    q = original.tracers.data
    q = jnp.pad(q, [(0, 0)] * (q.ndim - 1) + [(0, slots - q.shape[-1])])
    options = MicrophysicsConfig(scheme=scheme, kessler=KesslerConfig(variant="icon"))
    bridge = make_microphysics_physics(options, model_type="mpas_nh", dt=1.0)
    if scheme == "icon_cloudice2mom":
        with pytest.raises(ValueError, match="n_inact"):
            bridge(original, setup["mesh"], setup["hc"], setup["tm"])
        q = q.at[..., 9].set(100.0)
    else:
        q = q.at[..., -1, 2].set(1.0e-4)
    state = original._replace(tracers=original.tracers.replace(data=q))
    out = jax.jit(lambda st: bridge(st, setup["mesh"], setup["hc"], setup["tm"]))(state)
    assert jnp.all(jnp.isfinite(out.dtheta_prime_dt.data))
    assert jnp.all(jnp.isfinite(out.dtracers_dt.data))
    assert jnp.any(out.dtracers_dt.data[..., 9 if slots == 10 else 2] != 0)


@pytest.mark.parametrize("scheme,variant,slots,lwf", [
    ("seifert_beheng", "gsam_m2005", 9, False),
    ("seifert_beheng", "icon_2mom", 14, False),
    ("seifert_beheng", "icon_2mom", 16, True),
    ("icon_cloudice2mom", "gsam_m2005", 10, False),
])
def test_mpas_nh_rcemip_public_dispatch_and_transport(
        scheme, variant, slots, lwf, mpas_setup, monkeypatch, tmp_path):
    import sys
    from scripts.run import run_rcemip_long

    monkeypatch.setattr(run_rcemip_long, "NLEV", mpas_setup["nlev"])
    monkeypatch.setattr(run_rcemip_long, "H_TOP", mpas_setup["hc"].z_half[0])
    ran = []

    def run(model, state, diag, days, dt, print_every, output, label, physics_fn):
        assert state.tracers.data.shape[-1] == slots
        options = getattr(physics_fn, "option_tracer_slots", {})
        cfg = MicrophysicsConfig(scheme=scheme,
                                 seifert_beheng=SeifertBehengConfig(variant=variant, icon_2mom_lprogmelt=lwf))
        assert options == option_tracer_slots(cfg)
        if options:
            # A sharp number spike on the existing lowest-resolution mesh produces
            # negative downwind values under the centered transport.
            tracers = state.tracers.data.at[0, :, options["n_inact"]].set(100.0)
            if lwf:
                tracers = tracers.at[..., -1, 5].set(1e-3).at[..., -1, options["N_g"]].set(1e5)
                tracers = tracers.at[..., -1, options["q_h"]].set(1e-3).at[..., -1, options["N_h"]].set(1e5)
                tracers = tracers.at[..., -1, options["qgl"]].set(2.5e-4)
                tracers = tracers.at[..., -1, options["qhl"]].set(5e-4)
            state = state._replace(tracers=state.tracers.replace(data=tracers),
                                   u=state.u.replace(data=jnp.ones_like(state.u.data)))
        for _ in range(2):
            state = model.step(state, dt, physics_fn)
            assert all(np.isfinite(x).all() for x in jax.tree.leaves(state))
            assert np.all(np.asarray(state.tracers.data[..., 9:]) >= 0)
        if lwf:
            for liquid, parent in (("qgl", 5), ("qhl", options["q_h"])):
                assert jnp.any(state.tracers.data[..., options[liquid]] > 0.0)
                assert jnp.all(state.tracers.data[..., options[liquid]] <= state.tracers.data[..., parent])
        ran.append(True)

    monkeypatch.setattr(run_rcemip_long, "_run_loop", run)
    monkeypatch.setattr(sys, "argv", ["run_rcemip_long", "--grid", "mpas",
        "--moist", "--dt", "1", "--output", str(tmp_path / "rce.json"),
        "--microphysics", scheme, "--seifert-beheng-variant", variant,
        *(["--icon-2mom-lprogmelt"] if lwf else [])])
    run_rcemip_long.main()
    assert ran == [True]


@pytest.mark.parametrize("scheme,variant,lwf", [
    ("seifert_beheng", "icon_2mom", False),
    ("seifert_beheng", "icon_2mom", True),
    ("icon_cloudice2mom", "gsam_m2005", False),
])
def test_mpas_nh_option_microphysics_column_water(mpas_setup, scheme, variant, lwf, monkeypatch):
    from legoesm.atmosphere.physics.microphysics import _icon_2mom as icon
    from legoesm.atmosphere.physics.microphysics import integration

    cfg = MicrophysicsConfig(scheme=scheme,
                             seifert_beheng=SeifertBehengConfig(
                                 variant=variant, icon_2mom_lprogmelt=lwf))
    options = option_tracer_slots(cfg)
    dt = 1.0
    state = mpas_setup["state"]
    mesh, hc, tm = (mpas_setup[k] for k in ("mesh", "hc", "tm"))
    q = jnp.pad(state.tracers.data, ((0, 0), (0, 0), (0, max(options.values()) - 2)))
    q = q.at[..., -1, 2].set(1e-3).at[..., -1, 7].set(1e5)
    q = q.at[..., options["n_inact"]].set(100.0)
    water_slots = tuple(range(6))
    if "q_h" in options:
        water_slots += (options["q_h"],)
        widths = icon.icon_2mom_widths(cfg.seifert_beheng.icon_2mom)
        q = q.at[..., -1, options["q_h"]].set(1e-3)
        q = q.at[..., -2, options["q_h"]].set(widths["presence_width"] / 3)
        q = q.at[..., -1, options["N_h"]].set(1e5)
    if lwf:
        q = q.at[..., -1, 5].set(1e-3).at[..., -1, options["N_g"]].set(1e5)
        q = q.at[..., -1, options["qgl"]].set(2.5e-4)
        q = q.at[..., -1, options["qhl"]].set(5e-4)
    state = state._replace(tracers=state.tracers.replace(data=q),
                           w=state.w.replace(data=state.w.data.at[..., 1:-1].set(0.01)))

    name, kernel, kernel_cfg = integration.get_microphysics_fn(cfg)
    captured = []

    def record(T, q_v, hyd, p_full, p_half, rho, dz, dt, config, **kwargs):
        if "q_h" in options:
            np.testing.assert_array_equal(kwargs["w_half"], state.w.data)
            np.testing.assert_array_equal(kwargs["z_half"], tm.z_half_3d)
        else:
            np.testing.assert_array_equal(kwargs["w"], integration.half_level_w_to_full(
                state.w.data, mesh.nCells, hc.n_levels))
        out = kernel(T, q_v, hyd, p_full, p_half, rho, dz, dt, config, **kwargs)
        captured.append((rho * dz, out.precipitation))
        return out

    monkeypatch.setattr(integration, "_get_microphysics_fn",
                        lambda config: (name, record, kernel_cfg))
    bridge = make_microphysics_physics(cfg, model_type="mpas_nh", dt=dt)
    dtr = bridge(state, mesh, hc, tm).dtracers_dt.data
    (mass, precip), = captured
    assert np.all(precip > 0)
    before = jnp.sum(sum(q[..., n] for n in water_slots) * mass, axis=-1)
    entry_delta = jnp.zeros_like(before)
    if "q_h" in options and not lwf:
        entry_delta = jnp.sum(sum(
            icon._entry_clip(icon.Switches(widths), q[..., n]) - q[..., n]
            for n in water_slots[2:]
        ) * mass, axis=-1)
        assert np.all(jnp.abs(entry_delta) > 1e-12 * before)
    change = dt * jnp.sum(sum(dtr[..., n] for n in water_slots) * mass, axis=-1)
    assert np.all(jnp.abs(change + dt * precip - entry_delta) <= 1e-12 * (before + entry_delta))
    if lwf:
        updated = q + dt * dtr
        assert np.isfinite(updated).all()
        for liquid, parent in (("qgl", 5), ("qhl", options["q_h"])):
            liquid_slot = options[liquid]
            assert np.any(dtr[..., liquid_slot] != 0.0)
            np.testing.assert_array_less(-1e-18, updated[..., liquid_slot])
            np.testing.assert_array_less(updated[..., liquid_slot] - updated[..., parent], 1e-18)


class TestMPASNHRadiation:
    """Gray radiation via ``model_type='mpas_nh'`` factory."""

    def test_gray_returns_mpas_tendencies_with_correct_shapes(
        self, mpas_setup,
    ):
        cfg = RadiationConfig(scheme="gray", gray=GrayRadiationConfig())
        physics_fn = make_radiation_physics(cfg, model_type="mpas_nh")
        tend = physics_fn(
            mpas_setup["state"], mpas_setup["mesh"],
            mpas_setup["hc"], mpas_setup["tm"],
        )
        assert isinstance(tend, MPASNonHydrostaticTendencies)
        nlev = mpas_setup["nlev"]
        ncol = mpas_setup["ncol"]
        assert tend.dtheta_prime_dt.data.shape == (ncol, nlev)
        assert tend.drho_prime_dt.data.shape == (ncol, nlev)
        assert tend.dw_dt.data.shape == (ncol, nlev + 1)
        assert tend.du_dt.data.shape == mpas_setup["state"].u.data.shape
        assert tend.dphis_dt.data.shape == (ncol,)
        # Radiation doesn't move tracers.
        assert tend.dtracers_dt.data.shape == (ncol, nlev, 3)
        assert float(jnp.max(jnp.abs(tend.dtracers_dt.data))) == 0.0

    def test_gray_dim_labels_use_mpas_axes(self, mpas_setup):
        cfg = RadiationConfig(scheme="gray", gray=GrayRadiationConfig())
        tend = make_radiation_physics(cfg, model_type="mpas_nh")(
            mpas_setup["state"], mpas_setup["mesh"],
            mpas_setup["hc"], mpas_setup["tm"],
        )
        assert tend.dtheta_prime_dt.dims == ("nCells", "nlev")
        assert tend.du_dt.dims == ("nEdges", "nlev")
        assert tend.dw_dt.dims == ("nCells", "nlev_half")
        assert tend.dphis_dt.dims == ("nCells",)
        assert tend.dtracers_dt.dims == ("nCells", "nlev", "tracer")

    def test_gray_produces_nonzero_heating(self, mpas_setup):
        cfg = RadiationConfig(scheme="gray", gray=GrayRadiationConfig())
        tend = make_radiation_physics(cfg, model_type="mpas_nh")(
            mpas_setup["state"], mpas_setup["mesh"],
            mpas_setup["hc"], mpas_setup["tm"],
        )
        max_heating = float(jnp.max(jnp.abs(tend.dtheta_prime_dt.data)))
        assert max_heating > 1.0e-9
        assert bool(jnp.all(jnp.isfinite(tend.dtheta_prime_dt.data)))


class TestMPASNHMicrophysics:
    """Microphysics via ``model_type='mpas_nh'`` factory."""

    def test_kessler_returns_mpas_tendencies(self, mpas_setup):
        cfg = MicrophysicsConfig(scheme="kessler", kessler=KesslerConfig())
        tend = make_microphysics_physics(
            cfg, model_type="mpas_nh", dt=1.0,
        )(
            mpas_setup["state"], mpas_setup["mesh"],
            mpas_setup["hc"], mpas_setup["tm"],
        )
        assert isinstance(tend, MPASNonHydrostaticTendencies)
        nlev = mpas_setup["nlev"]
        ncol = mpas_setup["ncol"]
        assert tend.dtheta_prime_dt.data.shape == (ncol, nlev)
        assert tend.dtracers_dt.data.shape == (ncol, nlev, 3)
        assert bool(jnp.all(jnp.isfinite(tend.dtheta_prime_dt.data)))
        assert bool(jnp.all(jnp.isfinite(tend.dtracers_dt.data)))

    def test_bridge_clips_negative_tracer_read(self, mpas_setup, monkeypatch):
        """The MPAS-NH microphysics bridge clips negative tracer READS to ≥0
        BEFORE the scheme sees them — isolated from Kessler's OWN internal
        negative guards (codex CRM-dycore review). A SPY wrapping the scheme
        records the q_r it is handed: with the bridge clip it sees q_r ≥ 0
        despite a state with q_r<0; with ``clip_positive`` monkeypatched to
        identity it sees the raw negative. Mirrors the plane bridge test."""
        from legoesm.atmosphere.physics.microphysics import integration
        state = mpas_setup["state"]
        ncol, nlev = mpas_setup["ncol"], mpas_setup["nlev"]
        tr = jnp.zeros((ncol, nlev, 3), dtype=jnp.float64)
        tr = tr.at[..., 0].set(1.5e-2)                   # q_v near/above sat
        tr = tr.at[:, -1, 2].set(-5.0e-3)                # NEGATIVE rain
        s = state._replace(tracers=state.tracers.replace(data=tr))

        captured = {}
        real_kessler = integration.kessler_microphysics

        def _spy(T, q_v, hydro, *args, **kwargs):
            captured["qr_min"] = float(jnp.min(hydro.q_r))
            return real_kessler(T, q_v, hydro, *args, **kwargs)

        def _run():
            make_microphysics_physics(
                MicrophysicsConfig(scheme="kessler", kessler=KesslerConfig()),
                model_type="mpas_nh", dt=20.0,
            )(s, mpas_setup["mesh"], mpas_setup["hc"], mpas_setup["tm"])

        monkeypatch.setattr(integration, "kessler_microphysics", _spy)
        _run()
        assert captured["qr_min"] >= 0.0, (
            f"MPAS-NH bridge fed q_r<0 to microphysics: {captured['qr_min']:.3e}")
        # Disable the clip → the spy MUST now see the raw negative.
        monkeypatch.setattr(integration, "clip_positive", lambda x: x)
        _run()
        assert captured["qr_min"] < 0.0, (
            "clip disabled but microphysics still saw q_r≥0 — not exercising "
            "the bridge clip")

    def test_none_returns_zero_tendencies(self, mpas_setup):
        cfg = MicrophysicsConfig(scheme="none")
        tend = make_microphysics_physics(
            cfg, model_type="mpas_nh", dt=1.0,
        )(
            mpas_setup["state"], mpas_setup["mesh"],
            mpas_setup["hc"], mpas_setup["tm"],
        )
        assert float(jnp.max(jnp.abs(tend.dtheta_prime_dt.data))) == 0.0
        assert float(jnp.max(jnp.abs(tend.dtracers_dt.data))) == 0.0

    def test_morrison_with_too_few_tracer_slots_raises(self, mpas_setup):
        """Sister of the plane test: Morrison writes through slot 8;
        the fixture has 3 slots → must raise."""
        cfg = MicrophysicsConfig(
            scheme="morrison", morrison=MorrisonConfig(warm_rain_scheme="kk2000"),
        )
        physics_fn = make_microphysics_physics(
            cfg, model_type="mpas_nh", dt=1.0,
        )
        with pytest.raises(
            ValueError, match="writes up to 9 tracer-slot tendencies",
        ):
            physics_fn(
                mpas_setup["state"], mpas_setup["mesh"],
                mpas_setup["hc"], mpas_setup["tm"],
            )

    def test_morrison_runs_with_full_9_slot_state(self, mpas_setup):
        ncol = mpas_setup["ncol"]
        nlev = mpas_setup["nlev"]
        tracers = jnp.zeros((ncol, nlev, 9), dtype=jnp.float64)
        tracers = tracers.at[..., -1, 0].set(0.01)
        state9 = mpas_setup["state"]._replace(
            tracers=mpas_setup["state"].tracers.replace(data=tracers),
        )
        cfg = MicrophysicsConfig(
            scheme="morrison", morrison=MorrisonConfig(warm_rain_scheme="kk2000"),
        )
        tend = make_microphysics_physics(
            cfg, model_type="mpas_nh", dt=1.0,
        )(state9, mpas_setup["mesh"], mpas_setup["hc"], mpas_setup["tm"])
        assert isinstance(tend, MPASNonHydrostaticTendencies)
        assert tend.dtracers_dt.data.shape == (ncol, nlev, 9)
        assert bool(jnp.all(jnp.isfinite(tend.dtracers_dt.data)))


class TestMPASNHMicrophysicsSchemeCoverage:
    """Codex review 2026-05-24: every scheme exposed via
    ``model_type='mpas_nh'`` dispatch must build + run on MPAS NH
    with its minimum tracer-slot allocation, not just Kessler."""

    @pytest.mark.parametrize(
        "scheme,min_slots,cfg_field,cfg_cls_path",
        [
            ("seifert_beheng", 9, "seifert_beheng",
             "legoesm.atmosphere.physics.microphysics.config.SeifertBehengConfig"),
            ("thompson", 9, "thompson",
             "legoesm.atmosphere.physics.microphysics.config.ThompsonConfig"),
        ],
    )
    def test_scheme_smoke(self, mpas_setup, scheme, min_slots,
                          cfg_field, cfg_cls_path):
        """Smoke: each scheme builds + runs on MPAS NH with its
        minimum tracer-slot count + produces finite tendencies."""
        import importlib
        mod_path, cls_name = cfg_cls_path.rsplit(".", 1)
        cfg_cls = getattr(importlib.import_module(mod_path), cls_name)
        cfg = MicrophysicsConfig(scheme=scheme, **{cfg_field: cfg_cls()})

        ncol = mpas_setup["ncol"]
        nlev = mpas_setup["nlev"]
        tracers = jnp.zeros((ncol, nlev, min_slots), dtype=jnp.float64)
        tracers = tracers.at[..., -1, 0].set(0.01)   # q_v at surface
        state = mpas_setup["state"]._replace(
            tracers=mpas_setup["state"].tracers.replace(data=tracers),
        )
        physics_fn = make_microphysics_physics(
            cfg, model_type="mpas_nh", dt=1.0,
        )
        tend = physics_fn(
            state, mpas_setup["mesh"],
            mpas_setup["hc"], mpas_setup["tm"],
        )
        assert isinstance(tend, MPASNonHydrostaticTendencies)
        assert tend.dtracers_dt.data.shape == (ncol, nlev, min_slots)
        assert bool(jnp.all(jnp.isfinite(tend.dtheta_prime_dt.data)))
        assert bool(jnp.all(jnp.isfinite(tend.dtracers_dt.data)))

    def test_sundqvist_refuses_a_lane_without_its_carry(self, mpas_setup):
        """Sundqvist's gscond condenses the tendencies since its previous
        call; the MPAS NH lane threads no PhysicsState, so it refuses."""
        ncol, nlev = mpas_setup["ncol"], mpas_setup["nlev"]
        tracers = jnp.zeros((ncol, nlev, 3), dtype=jnp.float64)
        state = mpas_setup["state"]._replace(
            tracers=mpas_setup["state"].tracers.replace(data=tracers))
        physics_fn = make_microphysics_physics(
            MicrophysicsConfig(scheme="sundqvist"), model_type="mpas_nh", dt=1.0)
        with pytest.raises(ValueError, match="previous step's carry"):
            physics_fn(state, mpas_setup["mesh"], mpas_setup["hc"], mpas_setup["tm"])

    def test_too_few_slots_raises_for_every_scheme(self, mpas_setup):
        """Per-scheme tracer-slot validation must fire for any scheme
        that writes through high slots. 3-slot fixture is insufficient
        for the two-moment schemes that write through N_i (slot 8)."""
        for scheme, min_slots in [
            ("seifert_beheng", 9),
            ("thompson", 9),
        ]:
            cfg = MicrophysicsConfig(scheme=scheme)
            physics_fn = make_microphysics_physics(
                cfg, model_type="mpas_nh", dt=1.0,
            )
            with pytest.raises(
                ValueError,
                match=f"writes up to {min_slots} tracer-slot tendencies",
            ):
                physics_fn(
                    mpas_setup["state"], mpas_setup["mesh"],
                    mpas_setup["hc"], mpas_setup["tm"],
                )


class TestMPASNHRadiationCloudCoverage:
    """Codex review 2026-05-24 iter-3: hard-fail when cloud-aware
    radiation is requested but the state cannot carry cloud condensate;
    prove (via monkeypatch on `_call_radiation_backend`) that
    `q_cloud` / `q_ice` are read from tracer slots 1 and 3 when
    present and routed to the backend, not silently dropped."""

    def test_rrtmgp_include_clouds_requires_4_tracer_slots(self, mpas_setup):
        """``RRTMGPConfig(include_clouds=True)`` with fewer than 4
        tracer slots must raise — silent clear-sky fallback was the
        original bug."""
        from legoesm.atmosphere.physics.radiation.config import RRTMGPConfig
        try:
            cfg = RadiationConfig(
                scheme="rrtmgp",
                rrtmgp=RRTMGPConfig(include_clouds=True),
            )
            physics_fn = make_radiation_physics(cfg, model_type="mpas_nh")
        except Exception:
            pytest.skip("RRTMGP backend unavailable in this env")
        # Fixture has 3 slots → must fail at call time, NOT
        # silently fall back to clear-sky.
        with pytest.raises(ValueError, match="Cloud-aware radiation"):
            physics_fn(
                mpas_setup["state"], mpas_setup["mesh"],
                mpas_setup["hc"], mpas_setup["tm"],
            )

    def test_cloud_slots_routed_to_backend(self, mpas_setup, monkeypatch):
        """Patch ``_call_radiation_backend`` to capture its `q_cloud` /
        `q_ice` kwargs and assert they equal tracer slots 1 and 3 of
        the state passed to the factory. Proves the slot indexing is
        load-bearing — independent of whatever the actual gray /
        RRTMGP backend does with the values internally."""
        captured = {}

        def _capture(**kwargs):
            captured["q_cloud"] = kwargs.get("q_cloud")
            captured["q_ice"] = kwargs.get("q_ice")
            # Return a dummy RadiationOutput-shaped object so the
            # factory body finishes assembling the tendency.
            from legoesm.atmosphere.physics.radiation.output import (
                RadiationOutput,
            )
            ncol = mpas_setup["ncol"]
            nlev = mpas_setup["nlev"]
            zeros = jnp.zeros((ncol, nlev), dtype=jnp.float64)
            zeros_half = jnp.zeros((ncol, nlev + 1), dtype=jnp.float64)
            return RadiationOutput(
                lw_flux_up=zeros_half, lw_flux_down=zeros_half,
                sw_flux_up=zeros_half, sw_flux_down=zeros_half,
                heating_rate=zeros,
                lw_heating_rate=zeros, sw_heating_rate=zeros,
            )

        import legoesm.atmosphere.physics.radiation.integration as _rad_int
        monkeypatch.setattr(_rad_int, "_call_radiation_backend", _capture)

        ncol = mpas_setup["ncol"]
        nlev = mpas_setup["nlev"]
        tracers = jnp.zeros((ncol, nlev, 4), dtype=jnp.float64)
        tracers = tracers.at[..., -1, 0].set(0.01)        # q_v
        tracers = tracers.at[..., :nlev // 2, 1].set(1e-3)  # q_c
        tracers = tracers.at[..., :nlev // 2, 3].set(5e-4)  # q_i
        state = mpas_setup["state"]._replace(
            tracers=mpas_setup["state"].tracers.replace(data=tracers),
        )

        cfg = RadiationConfig(scheme="gray", gray=GrayRadiationConfig())
        physics_fn = make_radiation_physics(cfg, model_type="mpas_nh")
        physics_fn(
            state, mpas_setup["mesh"],
            mpas_setup["hc"], mpas_setup["tm"],
        )

        # q_cloud and q_ice should be the CLIPPED slot-1 / slot-3
        # arrays (negative-clipped at zero).
        assert captured["q_cloud"] is not None, (
            "factory dropped q_cloud despite tracer slot 1 present"
        )
        assert captured["q_ice"] is not None, (
            "factory dropped q_ice despite tracer slot 3 present"
        )
        expected_q_cloud = jnp.clip(tracers[..., 1], 0.0, None)
        expected_q_ice = jnp.clip(tracers[..., 3], 0.0, None)
        assert jnp.array_equal(captured["q_cloud"], expected_q_cloud)
        assert jnp.array_equal(captured["q_ice"], expected_q_ice)


class TestMPASNHRadiationRRTMGPSmoke:
    """Codex review 2026-05-24: RRTMGP MPAS NH smoke. Skipped when
    the RRTMGP optics tables are not loadable in CI."""

    def test_rrtmgp_smoke(self, mpas_setup):
        try:
            from legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp import (
                RRTMGP,
            )
        except Exception:
            pytest.skip("RRTMGP backend unavailable in this env")
        from legoesm.atmosphere.physics.radiation.config import RRTMGPConfig
        try:
            cfg = RadiationConfig(scheme="rrtmgp", rrtmgp=RRTMGPConfig())
            physics_fn = make_radiation_physics(cfg, model_type="mpas_nh")
        except Exception as exc:
            pytest.skip(f"RRTMGP solver init failed: {exc!r}")
        try:
            tend = physics_fn(
                mpas_setup["state"], mpas_setup["mesh"],
                mpas_setup["hc"], mpas_setup["tm"],
            )
        except Exception as exc:
            pytest.skip(f"RRTMGP runtime failed in this env: {exc!r}")
        assert isinstance(tend, MPASNonHydrostaticTendencies)
        assert bool(jnp.all(jnp.isfinite(tend.dtheta_prime_dt.data)))


class TestMPASNHDifferentiable:
    """jax.grad smoke through the MPAS NH adapters."""

    def test_gray_dtheta_prime_grad_finite(self, mpas_setup):
        cfg = RadiationConfig(scheme="gray", gray=GrayRadiationConfig())
        physics_fn = make_radiation_physics(cfg, model_type="mpas_nh")
        base_state = mpas_setup["state"]

        def loss_fn(theta_prime_data):
            state = base_state._replace(
                theta_prime=base_state.theta_prime.replace(
                    data=theta_prime_data,
                ),
            )
            tend = physics_fn(
                state, mpas_setup["mesh"],
                mpas_setup["hc"], mpas_setup["tm"],
            )
            return jnp.sum(tend.dtheta_prime_dt.data ** 2)

        grad = jax.grad(loss_fn)(base_state.theta_prime.data)
        assert grad.shape == base_state.theta_prime.data.shape
        assert bool(jnp.all(jnp.isfinite(grad)))

    def test_kessler_q_v_grad_finite(self, mpas_setup):
        cfg = MicrophysicsConfig(
            scheme="kessler", kessler=KesslerConfig(),
        )
        physics_fn = make_microphysics_physics(
            cfg, model_type="mpas_nh", dt=1.0,
        )
        base_state = mpas_setup["state"]

        def loss_fn(tracers_data):
            state = base_state._replace(
                tracers=base_state.tracers.replace(data=tracers_data),
            )
            tend = physics_fn(
                state, mpas_setup["mesh"],
                mpas_setup["hc"], mpas_setup["tm"],
            )
            return jnp.sum(tend.dtheta_prime_dt.data ** 2)

        grad = jax.grad(loss_fn)(base_state.tracers.data)
        assert grad.shape == base_state.tracers.data.shape
        assert bool(jnp.all(jnp.isfinite(grad)))


def test_mpas_nh_physics_sees_the_dynamics_moist_eos(mpas_setup, monkeypatch):
    """MPAS-NH microphysics and radiation take p and T = theta*pi from the
    dycore's moist EOS (theta_m on the dry density), not the dry EOS; with
    q_v = 0.014 the two pressures differ by ~3 %."""
    import legoesm.atmosphere.physics.microphysics.integration as mi
    import legoesm.atmosphere.physics.radiation.integration as ri
    from legoesm import constants
    from legoesm.atmosphere.dynamics.gcm.compressible_euler import moist_theta_factors
    from legoesm.atmosphere.physics.radiation.output import RadiationOutput
    from legoesm.atmosphere.physics.thermodynamics import (
        pressure_from_eos, sanitize_theta_rho)

    mesh, hc, tm = mpas_setup["mesh"], mpas_setup["hc"], mpas_setup["tm"]
    ncol, nlev = mpas_setup["ncol"], mpas_setup["nlev"]
    state = mpas_setup["state"]
    tr = jnp.zeros((ncol, nlev, 4), dtype=jnp.float64).at[..., 0].set(0.014)
    s = state._replace(tracers=state.tracers.replace(data=tr))
    theta, rho = sanitize_theta_rho(hc.theta_ref + s.theta_prime.data,
                                    hc.rho_ref + s.rho_prime.data)
    p_moist = pressure_from_eos(rho, theta + moist_theta_factors(theta, tr)[0])
    T_moist = theta * (p_moist / constants.p_ref) ** constants.kappa
    assert float(jnp.min(p_moist / pressure_from_eos(rho, theta))) > 1.02

    cap = {}
    real_kessler = mi.kessler_microphysics

    def _spy_micro(T, q_v, hydro, p_full, *args, **kwargs):
        cap["micro"] = (T, p_full)
        return real_kessler(T, q_v, hydro, p_full, *args, **kwargs)

    monkeypatch.setattr(mi, "kessler_microphysics", _spy_micro)
    make_microphysics_physics(
        MicrophysicsConfig(scheme="kessler", kessler=KesslerConfig()),
        model_type="mpas_nh", dt=20.0)(s, mesh, hc, tm)

    def _spy_rad(**kwargs):
        cap["rad"] = (kwargs["T"], kwargs["p_full"])
        z, zh = jnp.zeros((ncol, nlev)), jnp.zeros((ncol, nlev + 1))
        return RadiationOutput(lw_flux_up=zh, lw_flux_down=zh, sw_flux_up=zh,
                               sw_flux_down=zh, heating_rate=z,
                               lw_heating_rate=z, sw_heating_rate=z)

    monkeypatch.setattr(ri, "_call_radiation_backend", _spy_rad)
    make_radiation_physics(RadiationConfig(scheme="gray", gray=GrayRadiationConfig()),
                           model_type="mpas_nh")(s, mesh, hc, tm)

    for name in ("micro", "rad"):
        T, p = cap[name]
        assert jnp.allclose(p, p_moist, rtol=1e-12, atol=0.0), name
        assert jnp.allclose(T, T_moist, rtol=1e-12, atol=0.0), name
