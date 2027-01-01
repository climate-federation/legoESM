"""Tests for swappable radiation + microphysics on the plane NH dycore.

Covers the PR5-follow-up that lifts the inlined Newtonian /
no-microphysics placeholder in ``scripts/run/run_rcemip_plane.py`` to
the canonical factory dispatch:

* ``make_radiation_physics(radiation_config, model_type="plane")`` —
  supports the same ``scheme`` literals as the cubed-sphere /
  MPAS NH factories (``"gray"``, ``"rrtmgp"``).
* ``make_microphysics_physics(microphysics_config, model_type="plane", dt=dt)``
  — supports ``"kessler"``, ``"morrison"``, ``"sundqvist"``,
  ``"seifert_beheng"``, ``"thompson"``, ``"ml_emulator"``,
  ``"none"``.

The plane factories share ``_call_radiation_backend``,
``_get_microphysics_fn``, ``HydrometeorState``, the EOS / Exner
machinery, and the column-reshape pattern with the cubed-sphere
factories — these tests pin the plane-side adapter shape and
dispatch behaviour, NOT the per-scheme numerics (those are covered
by the existing scheme-level + nonhydrostatic tests).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.dynamics.gcm.compressible_euler import CompressibleEulerConfig
from legoesm.atmosphere.dynamics.les.compressible_euler_plane import (
    PlaneCompressibleEulerModel,
    make_flat_plane_terrain_metric,
    make_rest_state,
)
from legoesm.atmosphere.physics.microphysics.config import (
    KesslerConfig,
    MicrophysicsConfig,
    MorrisonConfig,
    SeifertBehengConfig,
)
from legoesm.atmosphere.physics.microphysics.integration import (
    make_microphysics_physics,
)
from legoesm.atmosphere.physics.radiation.config import (
    GrayRadiationConfig,
    RadiationConfig,
)
from legoesm.atmosphere.physics.radiation.integration import (
    make_radiation_physics,
)
from legoesm.core.state import PlaneNonHydrostaticTendencies
from legoesm.core.tracers import option_tracer_slots
from legoesm.grids.plane import create_plane_grid
from legoesm.grids.vertical import create_height_coordinate

jax.config.update("jax_enable_x64", True)


# --------------------------------------------------------------------- #
# Fixtures                                                              #
# --------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def plane_setup():
    """Small plane (4x4x10) with three moist tracers (q_v, q_c, q_r)."""
    nx = ny = 4
    nlev = 10
    grid = create_plane_grid(
        nx=nx, ny=ny, nlev=nlev, dx=4_000.0, dy=4_000.0,
        dtype=jnp.float64,
    )
    hc = create_height_coordinate(nlev, H=20_000.0)
    tm = make_flat_plane_terrain_metric(grid, hc)
    rest = make_rest_state(grid, hc, dtype=jnp.float64)
    # Allocate 3 tracers (q_v, q_c, q_r) at q_v = 1e-2 (10 g/kg) at
    # the lowest level, zero elsewhere — gives microphysics + radiation
    # a real moisture field to work with.
    tracers = jnp.zeros((ny, nx, nlev, 3), dtype=jnp.float64)
    tracers = tracers.at[..., -1, 0].set(0.01)
    state = rest._replace(
        tracers=rest.tracers.replace(data=tracers),
    )
    return {
        "grid": grid, "hc": hc, "tm": tm, "state": state,
        "shape_3d": (ny, nx, nlev),
        "shape_w": (ny, nx, nlev + 1),
        "shape_2d": (ny, nx),
    }


# --------------------------------------------------------------------- #
# Radiation                                                             #
# --------------------------------------------------------------------- #


@pytest.mark.parametrize("scheme,slots", [
    ("icon_graupel", 6), ("icon_cloudice", 5), ("icon_cloudice2mom", 10), ("kessler", 3),
])
def test_plane_icon_stage5(plane_setup, scheme, slots):
    setup = plane_setup
    original = setup["state"]
    q = original.tracers.data
    q = jnp.pad(q, [(0, 0)] * (q.ndim - 1) + [(0, slots - q.shape[-1])])
    options = MicrophysicsConfig(scheme=scheme, kessler=KesslerConfig(variant="icon"))
    bridge = make_microphysics_physics(options, model_type="plane", dt=1.0)
    if scheme == "icon_cloudice2mom":
        with pytest.raises(ValueError, match="n_inact"):
            bridge(original, setup["grid"], setup["hc"], setup["tm"])
        q = q.at[..., 9].set(100.0)
    else:
        q = q.at[..., -1, 2].set(1.0e-4)
    state = original._replace(tracers=original.tracers.replace(data=q))
    out = jax.jit(lambda st: bridge(st, setup["grid"], setup["hc"], setup["tm"]))(state)
    assert jnp.all(jnp.isfinite(out.dtheta_prime_dt.data))
    assert jnp.all(jnp.isfinite(out.dtracers_dt.data))
    assert jnp.any(out.dtracers_dt.data[..., 9 if slots == 10 else 2] != 0)


@pytest.mark.parametrize("case", ["rcemip", "gate", "lba"])
@pytest.mark.parametrize("scheme,variant,lwf", [
    ("seifert_beheng", "gsam_m2005", False),
    ("seifert_beheng", "icon_2mom", False),
    ("seifert_beheng", "icon_2mom", True),
    ("icon_cloudice2mom", "gsam_m2005", False),
])
def test_plane_option_tracers_from_public_case_configs(case, scheme, variant, lwf, monkeypatch, tmp_path):
    import sys
    from pathlib import Path
    from legoesm.atmosphere.forcing.sam_case_forcing import resolve_sam_case_dir
    from scripts.run import run_gate_plane, run_lba_plane, run_rcemip_plane

    config = MicrophysicsConfig(scheme=scheme,
                                seifert_beheng=SeifertBehengConfig(variant=variant, icon_2mom_lprogmelt=lwf))
    slots = option_tracer_slots(config)
    expected_count = max(slots.values()) + 1 if slots else (9 if case == "rcemip" else 10)
    step = PlaneCompressibleEulerModel.step
    calls = []

    def record(model, state, dt, physics_fn=None):
        assert state.tracers.data.shape[-1] == expected_count
        assert getattr(physics_fn, "option_tracer_slots", {}) == slots
        if lwf and not calls:
            q = state.tracers.data
            q = q.at[..., -1, 5].set(1e-3).at[..., -1, slots["N_g"]].set(1e5)
            q = q.at[..., -1, slots["q_h"]].set(1e-3).at[..., -1, slots["N_h"]].set(1e5)
            q = q.at[..., -1, slots["qgl"]].set(2.5e-4)
            q = q.at[..., -1, slots["qhl"]].set(5e-4)
            state = state._replace(tracers=state.tracers.replace(data=q))
        out = step(model, state, dt, physics_fn)
        assert all(np.isfinite(x).all() for x in jax.tree.leaves(out))
        for slot in slots.values():
            assert np.all(np.asarray(out.tracers.data[..., slot]) >= 0)
        if lwf:
            for liquid, parent in (("qgl", 5), ("qhl", slots["q_h"])):
                assert jnp.any(out.tracers.data[..., slots[liquid]] > 0.0)
                # the smooth bound may sit half its width above the parent
                # (bound_particle_liquid)
                top = 1.0 + 1e-12 + (
                    0.5 * config.seifert_beheng.icon_2mom_lwf_bound_width_rel)
                assert jnp.all(out.tracers.data[..., slots[liquid]]
                               <= top * out.tracers.data[..., parent])
        calls.append(dt)
        return out

    monkeypatch.setattr(PlaneCompressibleEulerModel, "step", record)
    if case == "rcemip":
        monkeypatch.setattr(sys, "argv", ["run_rcemip_plane", "--nx", "4", "--ny", "4",
            "--nlev", "10", "--dx", "4000", "--dt", "1", "--steps", "2",
            "--semi-implicit", "--radiation", "none", "--precision", "float64", "--output", str(tmp_path),
            "--microphysics", scheme, "--seifert-beheng-variant", variant,
            *(["--icon-2mom-lprogmelt"] if lwf else [])])
        run_rcemip_plane.main()
    else:
        deck = Path(resolve_sam_case_dir("GATE_IDEAL" if case == "gate" else "LBA"))
        if not deck.is_dir():
            pytest.skip(f"Missing SAM deck {deck}")
        runner = run_gate_plane.run_gate_ideal if case == "gate" else run_lba_plane.run_lba
        runner(deck, nx=4, ny=4, nlev=64, H=18000.0, dx=1000.0, dt=2.0, steps=2,
               microphysics=scheme, seifert_beheng_variant=variant, icon_2mom_lprogmelt=lwf, verbose=False,
               radiation="gray" if case == "gate" else "none")
    assert len(calls) == 2


def test_centered_plane_transport_borrows_nuclei(plane_setup):
    cfg = MicrophysicsConfig(scheme="icon_cloudice2mom")
    slot = option_tracer_slots(cfg)["n_inact"]
    grid, hc, tm, state = (plane_setup[k] for k in ("grid", "hc", "tm", "state"))
    tracers = jnp.pad(state.tracers.data, [(0, 0)] * 3 + [(0, slot - 2)])
    tracers = tracers.at[0, 0, :, slot].set(100.0)
    state = state._replace(tracers=state.tracers.replace(data=tracers),
                           u=state.u.replace(data=jnp.ones_like(state.u.data)))
    bridge = make_microphysics_physics(cfg, model_type="plane", dt=1.0)
    model = PlaneCompressibleEulerModel(grid, hc, tm, CompressibleEulerConfig(
        horizontal_advection_scheme="centered"))
    out = model.step(state, 1.0, bridge)
    assert jnp.all(out.tracers.data[..., slot] >= 0)


@pytest.mark.parametrize("mpi_runner", [False, True])
@pytest.mark.parametrize("scheme,variant,lwf", [
    ("seifert_beheng", "icon_2mom", False),
    ("seifert_beheng", "icon_2mom", True),
    ("icon_cloudice2mom", "gsam_m2005", False),
])
def test_plane_option_microphysics_column_water(plane_setup, scheme, variant, lwf, monkeypatch,
                                               mpi_runner):
    from legoesm.atmosphere.physics.microphysics import _icon_2mom as icon
    from legoesm.atmosphere.physics.microphysics import integration

    cfg = MicrophysicsConfig(scheme=scheme,
                             seifert_beheng=SeifertBehengConfig(
                                 variant=variant, icon_2mom_lprogmelt=lwf))
    slots = option_tracer_slots(cfg)
    state = plane_setup["state"]
    grid, hc, tm = (plane_setup[k] for k in ("grid", "hc", "tm"))
    dt = 1.0
    q = jnp.pad(state.tracers.data, [(0, 0)] * 3 + [(0, max(slots.values()) - 2)])
    q = q.at[..., -1, 2].set(1e-3).at[..., -1, 7].set(1e5)
    q = q.at[..., slots["n_inact"]].set(100.0)
    water = tuple(range(6))
    if "q_h" in slots:
        water += (slots["q_h"],)
        widths = icon.icon_2mom_widths(cfg.seifert_beheng.icon_2mom)
        q = q.at[..., -1, slots["q_h"]].set(1e-3)
        q = q.at[..., -2, slots["q_h"]].set(widths["presence_width"] / 3)
        q = q.at[..., -1, slots["N_h"]].set(1e5)
    if lwf:
        q = q.at[..., -1, 5].set(1e-3).at[..., -1, slots["N_g"]].set(1e5)
        q = q.at[..., -1, slots["qgl"]].set(2.5e-4)
        q = q.at[..., -1, slots["qhl"]].set(5e-4)
    state = state._replace(tracers=state.tracers.replace(data=q),
                           w=state.w.replace(data=state.w.data.at[..., 1:-1].set(0.01)))
    name, kernel, kernel_cfg = integration.get_microphysics_fn(cfg)
    captured = []

    def record(T, q_v, hyd, p_full, p_half, rho, dz, dt, config, **kwargs):
        if "q_h" in slots:
            np.testing.assert_array_equal(kwargs["w_half"], state.w.data.reshape(-1, hc.n_levels + 1))
            np.testing.assert_array_equal(kwargs["z_half"], tm.z_half_3d.reshape(-1, hc.n_levels + 1))
        else:
            np.testing.assert_array_equal(kwargs["w"], integration.half_level_w_to_full(
                state.w.data, grid.nx * grid.ny, hc.n_levels))
        out = kernel(T, q_v, hyd, p_full, p_half, rho, dz, dt, config, **kwargs)
        captured.append((rho * dz, out.precipitation))
        return out

    monkeypatch.setattr(integration, "_get_microphysics_fn",
                        lambda config: (name, record, kernel_cfg))
    if mpi_runner:
        from types import SimpleNamespace

        pytest.importorskip("mpi4py.MPI")
        from scripts.run import run_rce_mpi_long as runner

        args = SimpleNamespace(microphysics=scheme, seifert_beheng_variant=variant,
                               icon_2mom_lprogmelt=lwf,
                               dt=dt, n_physics_substeps=1)
        bridge = runner.build_fast_physics_fn(args, grid, hc, tm)
        surface = runner._surface_flux_physics_fn(grid, hc, tm)
        dtr = (bridge(state, grid, hc, tm).dtracers_dt.data
               - surface(state, grid, hc, tm).dtracers_dt.data)
        assert runner.water_mass_slots(dtr.shape[-1], slots) == water
    else:
        bridge = make_microphysics_physics(cfg, model_type="plane", dt=dt)
        dtr = bridge(state, grid, hc, tm).dtracers_dt.data
    (mass, precip), = captured
    assert np.all(precip > 0)
    shape = mass.shape
    before = jnp.sum(sum(q[..., k] for k in water).reshape(shape) * mass, axis=-1)
    entry_delta = jnp.zeros_like(before)
    if "q_h" in slots and not lwf:
        clip = lambda q_pos: icon._entry_clip(icon.Switches(widths), q_pos)
        entry_delta = jnp.sum(sum(clip(q[..., k]) - q[..., k]
                                  for k in water[2:]).reshape(shape) * mass, axis=-1)
        assert np.all(np.abs(entry_delta) > 1e-12 * before)
    change = dt * jnp.sum(sum(dtr[..., k] for k in water).reshape(shape) * mass, axis=-1)
    assert np.all(np.abs(change + dt * precip - entry_delta) <= 1e-12 * (before + entry_delta))
    if lwf:
        updated = q + dt * dtr
        assert np.isfinite(updated).all()
        for liquid, parent in (("qgl", 5), ("qhl", slots["q_h"])):
            liquid_slot = slots[liquid]
            assert np.any(dtr[..., liquid_slot] != 0.0)
            np.testing.assert_array_less(-1e-18, updated[..., liquid_slot])
            np.testing.assert_array_less(updated[..., liquid_slot] - updated[..., parent], 1e-18)


@pytest.mark.parametrize("scheme,variant,nslots,lwf", [
    ("seifert_beheng", "gsam_m2005", 9, False),
    ("seifert_beheng", "icon_2mom", 14, False),
    ("seifert_beheng", "icon_2mom", 16, True),
    ("icon_cloudice2mom", "gsam_m2005", 10, False),
])
def test_mpi_rcemip_public_option_dispatch(plane_setup, scheme, variant, nslots, lwf, monkeypatch):
    pytest.importorskip("mpi4py.MPI")
    from scripts.run import run_rce_mpi_long as runner

    grid = plane_setup["grid"]
    monkeypatch.setattr("sys.argv", [
        "run_rce_mpi_long.py", "--microphysics", scheme,
        "--seifert-beheng-variant", variant, "--nlev", str(grid.nlev), "--dt", "1",
        *(["--icon-2mom-lprogmelt"] if lwf else []),
    ])
    args = runner.parse_args()
    hc, state = runner.build_height_coord_and_state(args, grid)
    options = option_tracer_slots(runner.microphysics_config_for_args(args))
    assert state.tracers.data.shape[-1] == nslots
    assert tuple(options.values()) == tuple(range(9, nslots))
    tm = make_flat_plane_terrain_metric(grid, hc)
    fast = runner.build_fast_physics_fn(args, grid, hc, tm)
    model = PlaneCompressibleEulerModel(grid, hc, tm, CompressibleEulerConfig(
        hail_slot=options.get("q_h")))
    if lwf:
        q = state.tracers.data
        q = q.at[..., -1, 5].set(1e-3).at[..., -1, options["N_g"]].set(1e5)
        q = q.at[..., -1, options["q_h"]].set(1e-3).at[..., -1, options["N_h"]].set(1e5)
        q = q.at[..., -1, options["qgl"]].set(2.5e-4)
        q = q.at[..., -1, options["qhl"]].set(5e-4)
        state = state._replace(tracers=state.tracers.replace(data=q))
    width_rel = SeifertBehengConfig().icon_2mom_lwf_bound_width_rel
    for _ in range(2):
        state = runner.borrow_option_tracers(model.step(state, args.dt), hc, options, width_rel=width_rel)
        tendency = fast(state, grid, hc, tm)
        tracers = state.tracers.data + args.dt * tendency.dtracers_dt.data
        state = runner.borrow_option_tracers(
            state._replace(tracers=state.tracers.replace(data=tracers)), hc, options, width_rel=width_rel)
        assert all(np.isfinite(leaf).all() for leaf in jax.tree.leaves(state))
        for slot in options.values():
            assert jnp.all(state.tracers.data[..., slot] >= 0)
    if lwf:
        water = runner.water_mass_slots(nslots, options)
        before = runner.compute_total_water_mass_plane(
            state, hc, grid, water_slot_indices=water)
        scaled = runner.fix_moist_mass_plane(
            state, hc, grid, target_total_water=0.75 * before, water_slot_indices=water,
            liquid_subset_slots=(options["qgl"], options["qhl"]))
        after = runner.compute_total_water_mass_plane(
            scaled, hc, grid, water_slot_indices=water)
        np.testing.assert_allclose(after, 0.75 * before, rtol=1e-12, atol=0.0)
        for liquid, parent in (("qgl", 5), ("qhl", options["q_h"])):
            slot = options[liquid]
            assert jnp.any(state.tracers.data[..., slot] > 0.0)
            np.testing.assert_allclose(scaled.tracers.data[..., slot],
                                       0.75 * state.tracers.data[..., slot], rtol=1e-12, atol=0.0)
            assert jnp.all(scaled.tracers.data[..., slot] <= scaled.tracers.data[..., parent])



def test_mpi_rcemip_option_borrow_uses_global_sum(plane_setup):
    pytest.importorskip("mpi4py.MPI")
    from legoesm.atmosphere.dynamics.les.compressible_euler_plane import plane_total_density
    from scripts.run.run_rce_mpi_long import borrow_option_tracers

    hc, state = plane_setup["hc"], plane_setup["state"]
    slots = option_tracer_slots(MicrophysicsConfig(scheme="icon_cloudice2mom"))
    slot = slots["n_inact"]
    tracers = jnp.pad(state.tracers.data, [(0, 0)] * 3 + [(0, slot - 2)])
    tracers = tracers.at[..., slot].set(100.0).at[-1, 0, :, slot].set(-100.0)
    state = state._replace(tracers=state.tracers.replace(data=tracers))
    expected = borrow_option_tracers(state, hc, slots, width_rel=0.0).tracers.data
    # The first slab has only positive columns. Its share must pay the
    # second slab's net-negative column through the two scalar sums.
    split = 1
    remote = tracers[split:, ..., slot]
    weight = plane_total_density(state, hc)[split:] * hc.dz
    remote_totals = iter((jnp.sum(jnp.maximum(remote, 0.0) * weight),
                          jnp.sum(jnp.maximum(-remote, 0.0) * weight)))   # what the clip added
    local = jax.tree.map(lambda leaf: leaf[:split], state)
    actual = borrow_option_tracers(local, hc, slots, width_rel=0.0,
                                    sum_fn=lambda x: jnp.sum(x) + next(remote_totals))
    assert np.any(actual.tracers.data[..., slot] < tracers[:split, ..., slot])
    np.testing.assert_allclose(actual.tracers.data, expected[:split], rtol=1e-12, atol=0)


class TestPlaneRadiation:
    """Plane radiation dispatch via ``model_type='plane'``."""

    def test_gray_returns_plane_tendencies_with_correct_shapes(
        self, plane_setup,
    ):
        cfg = RadiationConfig(scheme="gray", gray=GrayRadiationConfig())
        physics_fn = make_radiation_physics(cfg, model_type="plane")
        tend = physics_fn(
            plane_setup["state"], plane_setup["grid"],
            plane_setup["hc"], plane_setup["tm"],
        )
        assert isinstance(tend, PlaneNonHydrostaticTendencies)
        # All tendency shapes match the plane state shapes — not the
        # cubed-sphere 4D shapes the NH factory uses.
        assert tend.dtheta_prime_dt.data.shape == plane_setup["shape_3d"]
        assert tend.drho_prime_dt.data.shape == plane_setup["shape_3d"]
        assert tend.du_dt.data.shape == plane_setup["shape_3d"]
        assert tend.dv_dt.data.shape == plane_setup["shape_3d"]
        assert tend.dw_dt.data.shape == plane_setup["shape_w"]
        assert tend.dphis_dt.data.shape == plane_setup["shape_2d"]
        # Tracer tendency from radiation: zero (radiation doesn't move
        # mass; microphysics + advection do).
        assert tend.dtracers_dt.data.shape == (
            *plane_setup["shape_3d"], 3,
        )
        assert float(jnp.max(jnp.abs(tend.dtracers_dt.data))) == 0.0

    def test_gray_dim_labels_use_plane_axes(self, plane_setup):
        """Plane tendency dims must be ``('y','x','level')`` etc.,
        not the cubed-sphere ``('face','x','y','level')`` labels."""
        cfg = RadiationConfig(scheme="gray", gray=GrayRadiationConfig())
        physics_fn = make_radiation_physics(cfg, model_type="plane")
        tend = physics_fn(
            plane_setup["state"], plane_setup["grid"],
            plane_setup["hc"], plane_setup["tm"],
        )
        # Plane factory dims must match the PlaneNonHydrostaticState
        # convention (z / z_half) so summed tendencies across
        # surface_flux + radiation + microphysics agree on metadata
        # — NOT the cubed-sphere ("face","x","y","level") labels.
        assert tend.dtheta_prime_dt.dims == ("y", "x", "z")
        assert tend.dw_dt.dims == ("y", "x", "z_half")
        assert tend.dphis_dt.dims == ("y", "x")
        assert tend.dtracers_dt.dims == ("y", "x", "z", "tracer")

    def test_gray_produces_nonzero_heating(self, plane_setup):
        """Gray radiation must produce a non-trivial dtheta'/dt — a
        column at T_ref ≈ 300 K under TOA insolation cools in the
        stratosphere and warms in the boundary layer; absolute max
        should be > 1e-9 K/s."""
        cfg = RadiationConfig(scheme="gray", gray=GrayRadiationConfig())
        physics_fn = make_radiation_physics(cfg, model_type="plane")
        tend = physics_fn(
            plane_setup["state"], plane_setup["grid"],
            plane_setup["hc"], plane_setup["tm"],
        )
        max_heating = float(jnp.max(jnp.abs(tend.dtheta_prime_dt.data)))
        assert max_heating > 1.0e-9, (
            f"gray radiation heating tendency too small: {max_heating:.3e}"
        )
        assert bool(jnp.all(jnp.isfinite(tend.dtheta_prime_dt.data)))

    def test_unknown_model_type_raises(self):
        cfg = RadiationConfig(scheme="gray", gray=GrayRadiationConfig())
        with pytest.raises(ValueError, match="Unknown model_type"):
            make_radiation_physics(cfg, model_type="bogus")


# --------------------------------------------------------------------- #
# Microphysics                                                          #
# --------------------------------------------------------------------- #


class TestPlaneMicrophysics:
    """Plane microphysics dispatch via ``model_type='plane'``."""

    def test_kessler_returns_plane_tendencies_with_correct_shapes(
        self, plane_setup,
    ):
        cfg = MicrophysicsConfig(scheme="kessler", kessler=KesslerConfig())
        physics_fn = make_microphysics_physics(
            cfg, model_type="plane", dt=1.0,
        )
        tend = physics_fn(
            plane_setup["state"], plane_setup["grid"],
            plane_setup["hc"], plane_setup["tm"],
        )
        assert isinstance(tend, PlaneNonHydrostaticTendencies)
        assert tend.dtheta_prime_dt.data.shape == plane_setup["shape_3d"]
        assert tend.dtracers_dt.data.shape == (
            *plane_setup["shape_3d"], 3,
        )

    def test_kessler_finite_tendencies_with_moisture(self, plane_setup):
        """Kessler with q_v = 10 g/kg at the surface must yield finite
        tendencies on every leaf."""
        cfg = MicrophysicsConfig(scheme="kessler", kessler=KesslerConfig())
        physics_fn = make_microphysics_physics(
            cfg, model_type="plane", dt=1.0,
        )
        tend = physics_fn(
            plane_setup["state"], plane_setup["grid"],
            plane_setup["hc"], plane_setup["tm"],
        )
        assert bool(jnp.all(jnp.isfinite(tend.dtheta_prime_dt.data)))
        assert bool(jnp.all(jnp.isfinite(tend.dtracers_dt.data)))

    def test_none_returns_zero_tendencies(self, plane_setup):
        cfg = MicrophysicsConfig(scheme="none")
        physics_fn = make_microphysics_physics(
            cfg, model_type="plane", dt=1.0,
        )
        tend = physics_fn(
            plane_setup["state"], plane_setup["grid"],
            plane_setup["hc"], plane_setup["tm"],
        )
        assert float(jnp.max(jnp.abs(tend.dtheta_prime_dt.data))) == 0.0
        assert float(jnp.max(jnp.abs(tend.dtracers_dt.data))) == 0.0

    def test_unknown_microphysics_scheme_raises(self, plane_setup):
        cfg = MicrophysicsConfig(scheme="bogus")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Unknown microphysics scheme"):
            make_microphysics_physics(cfg, model_type="plane", dt=1.0)

    def test_unknown_model_type_raises(self):
        cfg = MicrophysicsConfig(scheme="kessler", kessler=KesslerConfig())
        with pytest.raises(ValueError, match="Unknown model_type"):
            make_microphysics_physics(cfg, model_type="bogus", dt=1.0)

    def test_morrison_with_too_few_tracer_slots_raises(self, plane_setup):
        """Codex review 2026-05-24: schemes that write tendencies into
        high tracer slots (Morrison writes through slot 8 = N_i) MUST
        raise when the state cannot carry every tendency, rather than
        silently dropping ice / snow / number outputs. The fixture
        provides 3 slots; Morrison needs 9."""
        cfg = MicrophysicsConfig(
            scheme="morrison", morrison=MorrisonConfig(warm_rain_scheme="kk2000"),
        )
        physics_fn = make_microphysics_physics(
            cfg, model_type="plane", dt=1.0,
        )
        with pytest.raises(
            ValueError, match="writes up to 9 tracer-slot tendencies",
        ):
            physics_fn(
                plane_setup["state"], plane_setup["grid"],
                plane_setup["hc"], plane_setup["tm"],
            )

    def test_morrison_runs_with_full_9_slot_state(self, plane_setup):
        """Smoke: Morrison runs cleanly when the state carries all 9
        tracer slots. Builds a wider tracer tensor on top of the
        module-level fixture state."""
        ny, nx, nlev = plane_setup["shape_3d"]
        tracers = jnp.zeros((ny, nx, nlev, 9), dtype=jnp.float64)
        tracers = tracers.at[..., -1, 0].set(0.01)
        state9 = plane_setup["state"]._replace(
            tracers=plane_setup["state"].tracers.replace(data=tracers),
        )
        cfg = MicrophysicsConfig(
            scheme="morrison", morrison=MorrisonConfig(warm_rain_scheme="kk2000"),
        )
        physics_fn = make_microphysics_physics(
            cfg, model_type="plane", dt=1.0,
        )
        tend = physics_fn(
            state9, plane_setup["grid"],
            plane_setup["hc"], plane_setup["tm"],
        )
        assert isinstance(tend, PlaneNonHydrostaticTendencies)
        assert tend.dtracers_dt.data.shape == (ny, nx, nlev, 9)
        assert bool(jnp.all(jnp.isfinite(tend.dtracers_dt.data)))


# --------------------------------------------------------------------- #
# Differentiability                                                     #
# --------------------------------------------------------------------- #


class TestPlanePhysicsDifferentiable:
    """``jax.grad`` smoke through the plane adapters.

    Codex review 2026-05-24: the plane radiation + microphysics
    adapters introduce reshape, clipping, Field replacement, and
    backend dispatch — none of which are AD-hostile *by themselves*,
    but the composition was untested. These tests verify
    ``jax.grad(scalar_loss)(theta_prime / q_v)`` returns finite
    arrays of the right shape — they do NOT validate gradient
    correctness against finite differences, which is left to the
    per-scheme tests for gray_radiation, kessler_microphysics, etc.
    """

    def test_gray_dtheta_prime_grad_finite(self, plane_setup):
        cfg = RadiationConfig(scheme="gray", gray=GrayRadiationConfig())
        physics_fn = make_radiation_physics(cfg, model_type="plane")
        base_state = plane_setup["state"]

        def loss_fn(theta_prime_data):
            state = base_state._replace(
                theta_prime=base_state.theta_prime.replace(
                    data=theta_prime_data,
                ),
            )
            tend = physics_fn(
                state, plane_setup["grid"],
                plane_setup["hc"], plane_setup["tm"],
            )
            return jnp.sum(tend.dtheta_prime_dt.data ** 2)

        grad = jax.grad(loss_fn)(base_state.theta_prime.data)
        assert grad.shape == plane_setup["shape_3d"]
        assert bool(jnp.all(jnp.isfinite(grad)))

    def test_kessler_q_v_grad_finite(self, plane_setup):
        cfg = MicrophysicsConfig(
            scheme="kessler", kessler=KesslerConfig(),
        )
        physics_fn = make_microphysics_physics(
            cfg, model_type="plane", dt=1.0,
        )
        base_state = plane_setup["state"]

        def loss_fn(tracers_data):
            state = base_state._replace(
                tracers=base_state.tracers.replace(data=tracers_data),
            )
            tend = physics_fn(
                state, plane_setup["grid"],
                plane_setup["hc"], plane_setup["tm"],
            )
            return jnp.sum(tend.dtheta_prime_dt.data ** 2)

        grad = jax.grad(loss_fn)(base_state.tracers.data)
        assert grad.shape == (*plane_setup["shape_3d"], 3)
        assert bool(jnp.all(jnp.isfinite(grad)))


# --------------------------------------------------------------------- #
# Composition via the RCEMIP harness wrapper                            #
# --------------------------------------------------------------------- #


class TestRCEMIPCompose:
    """``make_rcemip_physics`` from ``scripts/run/run_rcemip_plane.py``
    composes surface_fluxes + radiation + microphysics via field-wise
    tendency summation; verify it stays finite through a few steps."""

    def test_compose_gray_kessler_runs_5_steps(self, plane_setup):
        from scripts.run.run_rcemip_plane import make_rcemip_physics
        from legoesm.atmosphere.dynamics.gcm.compressible_euler import (
            CompressibleEulerConfig,
        )
        from legoesm.atmosphere.dynamics.les.compressible_euler_plane import (
            PlaneCompressibleEulerModel,
        )

        radiation_config = RadiationConfig(
            scheme="gray", gray=GrayRadiationConfig(),
        )
        microphysics_config = MicrophysicsConfig(
            scheme="kessler", kessler=KesslerConfig(),
        )
        physics_fn = make_rcemip_physics(
            plane_setup["grid"], plane_setup["hc"], plane_setup["tm"],
            radiation_config=radiation_config,
            microphysics_config=microphysics_config,
            dt=1.0,
        )
        cfg = CompressibleEulerConfig(
            sponge_coeff=0.0, hyperdiff_coeff=1.0e6,
            hyperdiff_rho_coeff=1.0e6, hyperdiff_w_coeff=1.0e6,
            semi_implicit_acoustic=False, use_coriolis=False,
            fix_mass=False, smagorinsky_cs=0.0,
        )
        model = PlaneCompressibleEulerModel(
            plane_setup["grid"], plane_setup["hc"],
            plane_setup["tm"], cfg,
        )
        state = plane_setup["state"]
        for _ in range(5):
            state = model.step(state, dt=1.0, physics_fn=physics_fn)
        assert bool(jnp.all(jnp.isfinite(state.w.data)))
        assert bool(jnp.all(jnp.isfinite(state.theta_prime.data)))
        assert bool(jnp.all(jnp.isfinite(state.tracers.data)))

    def test_sum_plane_tendencies_empty_raises(self):
        """Codex review 2026-05-24: ``_sum_plane_tendencies()`` with no
        inputs has no canonical empty tendency to return — must raise
        rather than IndexError on ``tendencies[0]`` inside the helper."""
        from legoesm.atmosphere.idealized.land_rce import sum_plane_tendencies
        with pytest.raises(ValueError, match="at least one tendency"):
            sum_plane_tendencies()

    def test_sum_plane_tendencies_field_wise_correctness(self, plane_setup):
        """Summing surface_flux + radiation tendencies must equal the
        element-wise sum on every field's ``.data`` array."""
        from scripts.run.run_rcemip_plane import _make_surface_flux_physics
        from legoesm.atmosphere.idealized.land_rce import sum_plane_tendencies
        rad_cfg = RadiationConfig(
            scheme="gray", gray=GrayRadiationConfig(),
        )
        rad_fn = make_radiation_physics(rad_cfg, model_type="plane")
        sfc_fn = _make_surface_flux_physics(
            plane_setup["grid"], plane_setup["hc"], plane_setup["tm"],
            T_sfc=300.0, p_sfc=1.0e5,
        )
        t_rad = rad_fn(
            plane_setup["state"], plane_setup["grid"],
            plane_setup["hc"], plane_setup["tm"],
        )
        t_sfc = sfc_fn(
            plane_setup["state"], plane_setup["grid"],
            plane_setup["hc"], plane_setup["tm"],
        )
        t_sum = sum_plane_tendencies(t_sfc, t_rad)
        # dtheta_prime_dt: radiation cools/warms aloft; surface heats
        # the lowest level. Sum must equal element-wise.
        assert jnp.allclose(
            t_sum.dtheta_prime_dt.data,
            t_sfc.dtheta_prime_dt.data + t_rad.dtheta_prime_dt.data,
        )
        # du_dt: radiation contributes zero; surface contributes drag
        # at the lowest level.
        assert jnp.allclose(
            t_sum.du_dt.data,
            t_sfc.du_dt.data + t_rad.du_dt.data,
        )

    def test_compose_none_radiation_none_microphysics(self, plane_setup):
        """With both branches set to ``None``, composition collapses to
        surface fluxes only — still a valid physics_fn. Rest state has
        u=v=0 (no drag) and T_lo≈T_sfc (no SHF), so use the latent-heat
        branch: q_lo=0.01 < q_sfc=0.018 deposits q_v at lowest level."""
        from scripts.run.run_rcemip_plane import make_rcemip_physics
        physics_fn = make_rcemip_physics(
            plane_setup["grid"], plane_setup["hc"], plane_setup["tm"],
            radiation_config=None, microphysics_config=None, dt=1.0,
        )
        tend = physics_fn(
            plane_setup["state"], plane_setup["grid"],
            plane_setup["hc"], plane_setup["tm"],
        )
        assert isinstance(tend, PlaneNonHydrostaticTendencies)
        # Surface latent-heat flux deposits q_v at the lowest level.
        dq_v_max = float(jnp.max(jnp.abs(tend.dtracers_dt.data[..., 0])))
        assert dq_v_max > 0.0, (
            f"surface latent flux should deposit q_v at bottom level; "
            f"max|dq_v/dt|={dq_v_max}"
        )


def test_plane_nuclei_checkpoint_preserves_number_and_defaults_old_slot(tmp_path, plane_setup):
    from scripts.run import rce_checkpoint

    state = plane_setup["state"]
    q = jnp.pad(state.tracers.data, [(0, 0)] * 3 + [(0, 7)])
    q = q.at[..., 9].set(100.0)
    state = state._replace(tracers=state.tracers.replace(data=q))
    checkpoint = rce_checkpoint.save(tmp_path, 1, 1.0, state, has_n_inact=True)
    restored, _, _ = rce_checkpoint.load(
        checkpoint, state, has_n_inact=True, has_snow_number=False)
    assert jnp.array_equal(restored.tracers.data, q)

    # Slot 9 in a pre-existing unmarked file is snow number, never nuclei.
    old = rce_checkpoint.save(tmp_path, 2, 2.0, state, has_n_inact=False)
    restored, _, _ = rce_checkpoint.load(
        old, state, has_n_inact=True, has_snow_number=False)
    assert jnp.array_equal(restored.tracers.data[..., :9], q[..., :9])
    assert jnp.all(restored.tracers.data[..., 9] == 0)
