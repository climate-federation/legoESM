"""PR-0 schema-migration tests for ``PhysicsState.conv_prog_profile``.

The convection prognostic carry was renamed from ``conv_prog`` (shape
``(ncol,)``) to ``conv_prog_profile`` (shape ``(ncol, nlev)``) so that
profile-carrying schemes (Tiedtke, Bechtold) and scalar-carrying schemes
(``mass_flux``, ``edmf``) can share the same slot.  These tests pin
that contract:

1. ``init_physics_state`` returns a ``(ncol, nlev)`` shape for every
   scheme.
2. The scalar-carrying ``mass_flux`` and ``edmf`` schemes pack their
   single-scalar initial value at ``[:, -1]`` (cloud-base proxy) with
   zeros aloft.
3. ``update_physics_state`` round-trips through the dict-update
   contract used by the orchestrator.
4. The orchestrator threading (``combined.py``) writes back
   ``conv_prog_profile``-shaped output from the convection bridges.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.physics.combined import PhysicsConfig
from legoesm.atmosphere.physics.physics_state import (
    PhysicsState,
    init_physics_state,
    update_physics_state,
)
from legoesm.atmosphere.physics.convection.config import ConvectionConfig
from legoesm.atmosphere.physics.radiation.config import RadiationConfig
from legoesm.atmosphere.physics.turbulence.config import TurbulenceConfig
from legoesm.atmosphere.physics.microphysics.config import MicrophysicsConfig
from legoesm.atmosphere.physics.gravity_wave_drag.config import GravityWaveDragConfig


NCOL = 24
NLEV = 12


def _make_config(conv_scheme: str = "none") -> PhysicsConfig:
    return PhysicsConfig(
        radiation=RadiationConfig(scheme="none"),
        convection=ConvectionConfig(scheme=conv_scheme),
        turbulence=TurbulenceConfig(scheme="none"),
        microphysics=MicrophysicsConfig(scheme="none"),
        gravity_wave_drag=GravityWaveDragConfig(scheme="none"),
    )


# ---------------------------------------------------------------------------
# 1. init_physics_state shape contract
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "scheme",
    ["none", "sbm", "dca", "kuo", "mass_flux", "edmf"],
)
def test_init_physics_state_conv_prog_profile_shape(scheme):
    cfg = _make_config(scheme)
    ps = init_physics_state(NCOL, NLEV, cfg)
    assert hasattr(ps, "conv_prog_profile"), \
        "PhysicsState must expose conv_prog_profile after PR 0 migration"
    assert ps.conv_prog_profile.shape == (NCOL, NLEV), (
        f"Expected (ncol, nlev) = ({NCOL}, {NLEV}), got "
        f"{ps.conv_prog_profile.shape}"
    )
    # The legacy field name must not still exist.
    assert not hasattr(ps, "conv_prog"), (
        "Stale 'conv_prog' attribute exists; the migration must rename "
        "it to 'conv_prog_profile'"
    )


# ---------------------------------------------------------------------------
# 2. mass_flux / edmf scalar packed at [:, -1]
# ---------------------------------------------------------------------------

def test_mass_flux_init_scalar_at_surface_only():
    """``mass_flux`` packs ``M_c_init`` at the surface-adjacent slot,
    zeros aloft."""
    cfg = _make_config("mass_flux")
    M_c_init = cfg.convection.mass_flux.M_c_init
    ps = init_physics_state(NCOL, NLEV, cfg)
    profile = ps.conv_prog_profile

    # Surface-adjacent slot has the initial value.
    surf_slot = profile[:, -1]
    assert jnp.allclose(surf_slot, M_c_init), (
        f"profile[:, -1] should equal M_c_init={M_c_init}, "
        f"got {jnp.asarray(surf_slot[0])!s}"
    )

    # All slots above the surface are exactly zero.
    aloft = profile[:, :-1]
    assert jnp.all(aloft == 0.0), (
        "Slots above the surface-adjacent index must be zero in the "
        "scalar-carrying scheme convention; got "
        f"max abs = {float(jnp.max(jnp.abs(aloft)))}"
    )


def test_edmf_init_scalar_at_surface_only():
    """``edmf`` packs ``a_u_init`` at ``[:, -1]`` with zeros aloft."""
    cfg = _make_config("edmf")
    a_u_init = cfg.convection.edmf.a_u_init
    ps = init_physics_state(NCOL, NLEV, cfg)
    profile = ps.conv_prog_profile

    assert jnp.allclose(profile[:, -1], a_u_init)
    assert jnp.all(profile[:, :-1] == 0.0)


# ---------------------------------------------------------------------------
# 3. Stateless / "none" schemes initialize to zeros
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("scheme", ["none", "sbm", "dca", "kuo"])
def test_stateless_scheme_init_all_zeros(scheme):
    cfg = _make_config(scheme)
    ps = init_physics_state(NCOL, NLEV, cfg)
    assert jnp.all(ps.conv_prog_profile == 0.0), (
        f"scheme={scheme!r}: stateless scheme must init conv_prog_profile "
        "to all-zeros"
    )


# ---------------------------------------------------------------------------
# 4. update_physics_state round-trip
# ---------------------------------------------------------------------------

def test_update_physics_state_round_trip():
    """The dict-update contract used by ``combined.py`` orchestrator
    correctly threads new values through and preserves untouched fields."""
    cfg = _make_config("mass_flux")
    ps = init_physics_state(NCOL, NLEV, cfg)

    new_profile = jnp.full((NCOL, NLEV), 0.42)
    updates = {"conv_prog_profile": new_profile}
    ps_out = update_physics_state(ps, updates)

    assert isinstance(ps_out, PhysicsState)
    assert jnp.allclose(ps_out.conv_prog_profile, new_profile)
    # Other fields must be carried over unchanged (object identity is
    # not required, but values are).
    assert jnp.allclose(ps_out.tke, ps.tke)
    assert jnp.allclose(ps_out.gwd_spectrum, ps.gwd_spectrum)


def test_update_physics_state_partial_update():
    """A partial update dict (e.g., only TKE) leaves conv_prog_profile
    unchanged."""
    cfg = _make_config("mass_flux")
    ps = init_physics_state(NCOL, NLEV, cfg)
    new_tke = jnp.full((NCOL, NLEV), 0.123)

    ps_out = update_physics_state(ps, {"tke": new_tke})

    assert jnp.allclose(ps_out.tke, new_tke)
    assert jnp.allclose(ps_out.conv_prog_profile, ps.conv_prog_profile)


def test_update_physics_state_none_returns_none():
    """A ``None`` input returns ``None`` (orchestrator-without-carry path)."""
    assert update_physics_state(None, {"tke": jnp.zeros(1)}) is None


# ---------------------------------------------------------------------------
# 5. End-to-end orchestrator threading: conv_prog_profile shape preserved
# ---------------------------------------------------------------------------

def test_orchestrator_returns_conv_prog_profile_shape():
    """A single physics step through ``make_physics`` returns a
    ``PhysicsState`` whose ``conv_prog_profile`` matches the
    ``(ncol, nlev)`` contract."""
    from legoesm.core.field import Field
    from legoesm.grids.cubed_sphere import create_cubed_sphere
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.atmosphere.forcing.idealized.held_suarez import held_suarez_init
    from legoesm.atmosphere.physics.combined import make_physics

    n = 4
    nlev = 8
    grid = create_cubed_sphere(n)
    sigma = create_sigma_coordinate(nlev)
    state = held_suarez_init(grid, sigma)
    tracers = {
        "q_v": Field(
            1e-3 * jnp.ones((6, n, n, nlev)), name="q_v",
            dims=("face", "x", "y", "level"), units="kg/kg",
        ),
        "q_c": Field(
            jnp.zeros((6, n, n, nlev)), name="q_c",
            dims=("face", "x", "y", "level"), units="kg/kg",
        ),
    }
    state = state._replace(tracers=tracers)

    cfg = _make_config("mass_flux")
    ncol = 6 * n * n
    ps_in = init_physics_state(ncol, nlev, cfg)

    physics_fn = make_physics(cfg, model_type="hydrostatic", dt=300.0)
    _, ps_out = physics_fn(state, grid, sigma, phys_state=ps_in)

    assert ps_out is not None
    assert ps_out.conv_prog_profile.shape == (ncol, nlev), (
        f"Orchestrator must preserve (ncol, nlev) shape, got "
        f"{ps_out.conv_prog_profile.shape}"
    )
    # mass_flux scheme keeps writing scalar at [:, -1] only; aloft
    # remains zero.
    assert jnp.all(ps_out.conv_prog_profile[:, :-1] == 0.0), (
        "mass_flux bridge must pack the scalar at [:, -1] with zeros "
        "aloft after the schema migration"
    )


def _default_physics_sample():
    """Inputs shared by the historical fixture and the live regression."""
    from legoesm.atmosphere.forcing.idealized.held_suarez import held_suarez_init
    from legoesm.atmosphere.physics.combined import make_physics
    from legoesm.core.field import Field
    from legoesm.grids.cubed_sphere import create_cubed_sphere
    from legoesm.grids.vertical import create_sigma_coordinate

    grid = create_cubed_sphere(2)
    sigma = create_sigma_coordinate(8)
    state = held_suarez_init(grid, sigma)
    temperature = state.T.data
    state = state._replace(
        u=state.u.replace(data=jnp.broadcast_to(12. * (1. - sigma.sigma_full), temperature.shape)),
        tracers={
            "q_v": Field(data=jnp.broadcast_to(0.012 * sigma.sigma_full, temperature.shape),
                         name="q_v", dims=state.T.dims, units="kg/kg"),
        },
    )
    cfg = PhysicsConfig()
    seeded = init_physics_state(state.p_s.data.size, sigma.n_levels, cfg)
    physics = make_physics(cfg, model_type="hydrostatic", dt=60.)
    tendencies, carried = physics(state, grid, sigma, phys_state=seeded)
    return seeded, tendencies, carried


def _default_physics_arrays(sample):
    import jax

    arrays = {}
    for tag, value in zip(("seed", "tendency", "carry"), sample, strict=True):
        fields = value._asdict()
        fields.pop("icon_turb_state", None)
        fields.pop("qc_sgs", None)
        for path, leaf in jax.tree_util.tree_flatten_with_path(fields)[0]:
            arrays[tag + jax.tree_util.keystr(path)] = np.asarray(leaf)
    return arrays


def test_zarr_checkpoint_refuses_isolated_koe_carry(tmp_path, monkeypatch):
    from legoesm.driver import model_driver
    from legoesm.driver.config import ExperimentConfig, OutputConfig

    driver = model_driver.ModelDriver(
        ExperimentConfig(convection="none", rad_update_steps=1,
                         output=OutputConfig(checkpoint_format="zarr")),
        output_dir=tmp_path)
    driver._carry_aux = {"physstate_qc_sgs": jnp.zeros((NCOL, 4, NLEV))}
    monkeypatch.setattr(driver, "_checkpoint_carry_aux", lambda: driver._carry_aux)
    monkeypatch.setattr(driver, "cell_centre_state", lambda: None)
    monkeypatch.setattr(model_driver, "save_restart",
                        lambda *a, **kw: pytest.fail("writer would drop the KOE carry"))
    with pytest.raises(ValueError, match="zarr.*stateful"):
        driver.save_checkpoint(1, 1.)


def test_gaussian_grid_checkpoint_rejects_missing_icon_turbulence(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from legoesm.driver import model_driver
    from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig

    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="gaussian", nlev=NLEV),
        dycore=DycoreConfig(discretization="sfno"),
        turbulence="icon_turb",
    )
    driver = model_driver.ModelDriver(cfg, output_dir=tmp_path)
    state = SimpleNamespace(
        p_s=SimpleNamespace(data=jnp.ones(NCOL)),
        T=SimpleNamespace(data=jnp.ones((NCOL, NLEV))),
    )
    monkeypatch.setattr(driver, "_check_checkpoint_version_drift", lambda path: None)
    monkeypatch.setattr(model_driver, "load_restart",
                        lambda *a, **kw: (state, None, 1, 1., cfg, None, None, None, {}, {}))
    with pytest.raises(ValueError, match=r"requires PhysicsState\.icon_turb_state"):
        driver.load_checkpoint(tmp_path / "gaussian.npz")


@pytest.mark.usefixtures("float32_policy")
def test_default_physics_matches_pre_icon_bytes():
    """Compare CPU JAX 0.9.1 outputs banked at 015e78f294.

    The fixture mixes float64 physics carries with float32 tendencies.
    Enable x64 array availability while selecting the fp32 precision policy
    explicitly to reproduce those dtype requirements.

    Run _default_physics_sample and _default_physics_arrays against that
    checkout and save the returned arrays with np.savez_compressed.
    Perturbing default Smagorinsky changes the nonzero wind tendency.
    """
    import jax
    from pathlib import Path

    with jax.enable_x64():
        seeded, tendencies, carried = _default_physics_sample()
    assert bool(jnp.any(tendencies.du_dt.data != 0))
    actual = _default_physics_arrays((seeded, tendencies, carried))
    fixture = Path(__file__).with_name("fixtures") / "default_physics_015e78f294.npz"
    with np.load(fixture, allow_pickle=False) as expected:
        assert actual.keys() == set(expected.files)
        for key, array in actual.items():
            assert array.shape == expected[key].shape, key
            assert array.dtype == expected[key].dtype, key
            assert array.tobytes() == expected[key].tobytes(), key

    for state in (seeded, carried):
        for placeholder in (state.icon_turb_state, state.qc_sgs):
            assert placeholder.shape == (24, 1, 1)
            assert np.asarray(placeholder).tobytes() == np.zeros_like(placeholder).tobytes()
