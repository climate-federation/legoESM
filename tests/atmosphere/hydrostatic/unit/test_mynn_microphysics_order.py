"""One physics step replay of the s443_m04 MYNN P archive.

The fixture is the 32-level input to step 139 (600 s, ending 23 h 20 min),
captured by rule7cb/mynnqc/capture_column.py from 262ae94d3e. The failing
level is 30 top-down (216.716 m). It includes regenerated MYNN qke/qsq/el
and prescribed resolved w. The replay uses the native Kessler registry
and native bulk stress, as in the archived main replay's Kessler control.
"""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.forcing.scm.scm import SCMGrid, apply_tendencies
from legoesm.atmosphere.physics import combined
from legoesm.atmosphere.physics.convection.config import BechtoldConfig, ConvectionConfig
from legoesm.atmosphere.physics.microphysics.config import MicrophysicsConfig
from legoesm.atmosphere.physics.physics_state import init_physics_state
from legoesm.atmosphere.physics.radiation.config import RadiationConfig
from legoesm.atmosphere.physics.turbulence.config import (
    MYNN25Config, SurfaceLayerConfig, TurbulenceConfig,
)
from legoesm.core.field import Field
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.core.state import HydrostaticState
from legoesm.diagnostics.column_integrals import column_mass_integral
from legoesm.grids.vertical import create_sigma_coordinate

DT = 600.0
TARGET_LEVEL = 30
WATER = ("q_v", "q_c", "q_r", "q_i", "q_s", "q_g")
CLOUD_FLOOR = -1e-15
ARCHIVE = Path(__file__).resolve().parents[2] / "oracle_fixtures" / "mynn_cloud_overdraw.npz"


@pytest.fixture(autouse=True)
def fp64():
    if not jax.config.x64_enabled:
        pytest.skip("archived overdraw regression requires JAX_ENABLE_X64=1")
    policy = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(policy)


def archived_inputs(layout, turb_scheme="mynn25", micro_scheme="kessler", ch_neutral=0.0):
    with np.load(ARCHIVE) as saved:
        data = {k: jnp.asarray(saved[k]) for k in saved.files}
    dims, shape = {
        "scm": (("face", "x", "y"), (1, 1, 1)),
        "3d": (("face", "x", "y"), (6, 2, 2)),
        "mpas": (("nCells",), (1,)),
    }[layout]
    ncol = int(np.prod(shape))
    nlev = data["T"].shape[-1]

    def field(name):
        profile = name not in ("p_s", "phis")
        trailing_shape = (nlev,) if profile else ()
        return Field(data=jnp.broadcast_to(data[name].reshape(trailing_shape),
                                           shape + trailing_shape),
                     name=name, dims=dims + (("level",) if profile else ()))

    state = HydrostaticState(**{k: field(k) for k in ("T", "u", "v", "p_s", "phis")},
                             tracers={k: field(k) for k in WATER})
    ifs = micro_scheme == "ifs_cloudsc"
    if ifs:
        state.tracers["cloud_fraction_ifs"] = state.tracers["q_c"].replace(
            data=jnp.where(state.tracers["q_c"].data > 0.0, 0.5, 0.0),
            name="cloud_fraction_ifs")
    sigma_half = data["p_half"].reshape(-1) / data["p_s"].item()
    coord = create_sigma_coordinate(nlev, dtype=jnp.float64)._replace(
        sigma_full=data["p_full"].reshape(-1) / data["p_s"].item(),
        sigma_half=sigma_half, dsigma=jnp.diff(sigma_half))
    area = jnp.broadcast_to(data["area"].reshape(()), shape)
    grid = SCMGrid(jnp.zeros_like(area), jnp.zeros_like(area), constants.R_earth,
                   grid_area=area, land_frac=jnp.zeros_like(area))
    cfg = combined.PhysicsConfig(
        radiation=RadiationConfig(scheme="none"), convection=ConvectionConfig(
            scheme="bechtold" if ifs else "none",
            bechtold=BechtoldConfig(use_ifs_ascent=True, dx_m=1.0e5)),
        turbulence=TurbulenceConfig(scheme=turb_scheme, mynn25=MYNN25Config(
            surface=SurfaceLayerConfig(z0=0.001, Cd_neutral=0.0015, Ch_neutral=ch_neutral,
                                       bulk_scheme="constant", z_ref_model_level=True))),
        microphysics=MicrophysicsConfig(scheme=micro_scheme))
    phys = init_physics_state(ncol, nlev, cfg, dtype=jnp.float64)._replace(
        dyn_w_ls=jnp.broadcast_to(data["dyn_w_ls"].reshape(nlev), state.T.data.shape),
        surface_T_sfc_override=jnp.broadcast_to(data["skin"], (ncol,)))
    if turb_scheme == "mynn25":
        phys = phys._replace(qke=jnp.broadcast_to(data["qke"], (ncol, 3, nlev)))
    return state, grid, coord, cfg, phys


def host(cfg, layout):
    return combined.make_physics(
        cfg, model_type="mpas" if layout == "mpas" else "hydrostatic", dt=DT,
        mynn_initflag=False if cfg.turbulence.scheme == "mynn25" else None)


def column_integral(values, state, coord):
    ps = state.p_s.data
    return column_mass_integral(values, ps, coord.dsigma, dp=coord.layer_thickness_dp(ps))


@pytest.mark.parametrize("layout", ["scm", "3d", "mpas"])
def test_archived_cloud_stays_nonnegative(layout):
    state, grid, coord, cfg, phys = archived_inputs(layout)
    tendency, _ = host(cfg, layout)(state, grid, coord, phys_state=phys)
    after = apply_tendencies(state, tendency, DT)
    assert float(after.tracers["q_c"].data.min()) >= CLOUD_FLOOR


@pytest.mark.parametrize("ch_neutral", [0.0, 0.0015])
def test_archived_column_budgets(ch_neutral):
    """Microphysics after MYNN adds nothing to MYNN's own column residual."""
    state, grid, coord, cfg, phys = archived_inputs("scm", ch_neutral=ch_neutral)
    joint, _ = host(cfg, "scm")(state, grid, coord, phys_state=phys)
    mynn, _ = host(cfg._replace(microphysics=MicrophysicsConfig(scheme="none")),
                   "scm")(state, grid, coord, phys_state=phys)
    assert (float(mynn.evap_sfc.data.item()) != 0.0) == (ch_neutral != 0.0)

    def residual(t, rain):
        water = sum(t.tracer_tendencies[k].data for k in WATER if k in t.tracer_tendencies)
        heat = constants.c_pd * t.dT_dt.data + constants.L_v * t.tracer_tendencies["q_v"].data
        evap = t.evap_sfc.data
        return DT * jnp.stack((
            column_integral(water, state, coord) + rain - evap,
            column_integral(heat, state, coord) - t.shflx_sfc.data - constants.L_v * evap,
        )).reshape(2)

    floors = np.array([1e-12, 1e-4])  # kg/m2, J/m2
    added = np.abs(residual(joint, joint.precip.data) - residual(mynn, 0.0))
    print(f"{added=}, mynn alone={residual(mynn, 0.0)}")
    np.testing.assert_array_less(added, floors)
    # The bar is able to fail: one part in a million of the rain breaks it.
    leaky = np.abs(residual(joint, (1 - 1e-6) * joint.precip.data) - residual(mynn, 0.0))
    assert leaky[0] > floors[0]


def test_archived_column_reverse_mode():
    state, grid, coord, cfg, phys = archived_inputs("scm")
    run = host(cfg, "scm")
    qc = state.tracers["q_c"]

    def total_nonprecipitating_water(qc0):
        q = qc.replace(data=qc.data.at[..., TARGET_LEVEL].set(qc0))
        initial = state._replace(tracers={**state.tracers, "q_c": q})
        tendency, _ = run(initial, grid, coord, phys_state=phys)
        final = apply_tendencies(initial, tendency, DT)
        qt = sum(final.tracers[k].data for k in ("q_v", "q_c", "q_i"))
        return column_integral(qt, final, coord).reshape(())

    seed = qc.data.reshape(-1)[TARGET_LEVEL]
    evaluate = jax.jit(total_nonprecipitating_water)
    np.testing.assert_allclose(evaluate(seed), total_nonprecipitating_water(seed), rtol=1e-12)
    ad = jax.jit(jax.grad(total_nonprecipitating_water))(seed)
    f0, step = evaluate(seed), 1e-8

    def slopes(h):
        up, down = (evaluate(seed + h) - f0) / h, (f0 - evaluate(seed - h)) / h
        return up, down, 0.5 * (up + down)

    # One-sided slopes agree, so no Kessler switch lies inside +/- step, and
    # halving the step leaves the difference quotient unchanged.
    up, down, fd = slopes(step)
    half = slopes(0.5 * step)[2]
    print(f"{ad=}, {fd=}, {half=}, {up=}, {down=}")
    assert np.isfinite(ad) and ad != 0
    np.testing.assert_allclose(up, down, rtol=1e-3, atol=0)
    np.testing.assert_allclose([fd, half], ad, rtol=1e-5, atol=0)


def test_cloudsc_reads_mynn_and_convection_increments(monkeypatch):
    """MPAS IFS lane: MYNN reads the step's input state, CLOUDSC reads that
    state after both the CUMASTRN and MYNN increments, with the hand-off."""
    import functools

    seen = {}

    def spy(name):
        build = getattr(combined, name)

        def make(*a, **k):
            fn = build(*a, **k)

            @functools.wraps(fn)
            def run(state, *args, **kw):
                out = fn(state, *args, **kw)
                seen[name] = (state, out if hasattr(out, "dT_dt") else out[0], kw)
                return out
            return run
        monkeypatch.setattr(combined, name, make)

    names = ("make_convection_physics", "make_turbulence_physics", "make_microphysics_physics")
    for name in names:
        spy(name)
    state, grid, coord, cfg, phys = archived_inputs("mpas", micro_scheme="ifs_cloudsc",
                                                    ch_neutral=0.0015)
    # Representative oceanic fluxes [W/m2]; the CUMASTRN trigger requires them.
    forcing = {"shflx_sfc": jnp.full(1, 10.0), "lhflx_sfc": jnp.full(1, 100.0)}
    cfg = cfg._replace(module_checkpoint=False)  # the spies need concrete arrays
    joint, _ = host(cfg, "mpas")(state, grid, coord, phys_state=phys, forcing=forcing)
    conv, mynn, micro = (seen[n] for n in names)
    assert "ifs_cloudsc_conv" in micro[2]["forcing"]
    np.testing.assert_array_equal(mynn[0].tracers["q_c"].data, state.tracers["q_c"].data)

    def tend(t, k):
        if k == "T":
            return t.dT_dt.data
        return t.tracer_tendencies[k].data if k in t.tracer_tendencies else 0.0

    def value(s, k):
        return s.T.data if k == "T" else s.tracers[k].data

    for k in ("T", "q_v"):
        assert float(jnp.abs(tend(conv[1], k)).max()) > 0.0
    for k in ("T", "q_v", "q_c"):
        assert float(jnp.abs(tend(mynn[1], k)).max()) > 0.0
        np.testing.assert_allclose(
            value(micro[0], k), value(state, k) + DT * (tend(conv[1], k) + tend(mynn[1], k)),
            rtol=1e-13, atol=1e-18)
        np.testing.assert_allclose(
            tend(joint, k), tend(conv[1], k) + tend(mynn[1], k) + tend(micro[1], k),
            rtol=1e-12, atol=1e-20)
