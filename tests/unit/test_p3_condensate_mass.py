"""P3 reuses the snow slot for its rime MASS (already inside its total ice)
and the graupel slot for its rime VOLUME [m^3/kg]: neither is condensate
mass, so neither may load the density nor move p_s.  Each microphysics
scheme declares its condensate-mass species and the dycores read it."""
from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics.microphysics.config import (  # noqa: E402
    condensate_mass_slots, condensate_mass_species)
from legoesm.core.conservation import CONDENSATE_TRACERS  # noqa: E402
from legoesm.core.field import Field  # noqa: E402
from legoesm.grids.vertical import create_sigma_coordinate  # noqa: E402


def test_declaration():
    assert condensate_mass_species("p3") == ("q_c", "q_r", "q_i")
    assert condensate_mass_slots("p3") == (1, 2, 3)
    for s in ("kessler", "morrison", "thompson", "none"):
        # Hail is an option tracer, not a slot in the standard layout.
        assert condensate_mass_species(s) == ("q_c", "q_r", "q_i", "q_s", "q_g")
    for bad in ("p4", "scheme"):          # "scheme" is the selector field, not a scheme
        with pytest.raises(ValueError):
            condensate_mass_species(bad)


def test_density_temperature_ignores_rime_slots():
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import (
        moist_density_temperature)
    T = jnp.full((2, 3), 280.0)
    q = {k: jnp.full((2, 3), 1e-3)
         for k in ("q_v",) + condensate_mass_species("none")}
    p3 = moist_density_temperature(T, q, condensate_mass_species("p3"))
    rime_free = moist_density_temperature(
        T, {**q, "q_s": jnp.zeros((2, 3)), "q_g": jnp.zeros((2, 3))})
    np.testing.assert_allclose(p3, rime_free, rtol=1e-15)


def _riming_physics(rate, b_rate):
    """P3 riming: cloud liquid -> ice at ``rate`` (water-neutral), the rime
    mass slot gains ``rate`` and the rime volume slot ``b_rate``."""
    from legoesm.core.state import MPASHydrostaticTendencies

    def physics(state, mesh, sigma, forcing=None, phys_state=None):
        nc, nl = state.T.data.shape
        z = jnp.zeros((nc, nl))
        f = lambda a, nm, dims, u: Field(data=a, name=nm, dims=dims, units=u)  # noqa: E731
        cell = ("nCells", "level")
        return MPASHydrostaticTendencies(
            du_dt=f(jnp.zeros_like(state.u.data), "du_dt", ("nEdges", "level"), "m/s^2"),
            dT_dt=f(z, "dT_dt", cell, "K/s"),
            dp_s_dt=f(jnp.zeros((nc,)), "dp_s_dt", ("nCells",), "Pa/s"),
            dphis_dt=f(jnp.zeros((nc,)), "dphis_dt", ("nCells",), "m^2/s^3"),
            tracer_tendencies={
                "q_c": f(z - rate, "dq_c_dt", cell, "kg/kg/s"),
                "q_i": f(z + rate, "dq_i_dt", cell, "kg/kg/s"),
                "q_s": f(z + rate, "dq_s_dt", cell, "kg/kg/s"),
                "q_g": f(z + b_rate, "dq_g_dt", cell, "m^3/kg/s"),
            },
        )
    return physics


def _p3_step_budget(species, fix):
    """(total-mass change, water change, water) over one MPAS step with the
    riming physics; ``species`` = the dycore's condensate declaration."""
    pytest.importorskip("scipy")
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
        MPASPrimitiveEquationConfig, MPASPrimitiveEquationModel)
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.atmosphere.idealized.baroclinic_wave import baroclinic_wave_init_mpas

    mesh = create_voronoi_mesh(subdivision_level=1)
    sigma = create_sigma_coordinate(10, dtype=jnp.float64)
    st = baroclinic_wave_init_mpas(mesh, sigma, perturbed=False, moist=True)
    qc = st.tracers["q_c"]
    # the moist IC carries q_v/q_c/q_r only: add the P3 ice slots
    st = st._replace(tracers={
        **st.tracers, "q_c": qc.replace(data=jnp.full_like(qc.data, 1e-3)),
        **{k: qc.replace(data=jnp.zeros_like(qc.data), name=k)
           for k in ("q_i", "q_s", "q_g")}})
    assert all(k in st.tracers for k in ("q_v",) + condensate_mass_species("none"))
    model = MPASPrimitiveEquationModel(mesh, sigma, MPASPrimitiveEquationConfig(
        fix_mass=fix, anchor_mass_to_initial=False, condensate_species=species))
    area = np.asarray(mesh.areaCell, dtype=np.float64)
    water = ("q_v",) + condensate_mass_species("p3")

    def budgets(s):
        dp = sigma.layer_thickness_dp(s.p_s.data)
        w = jnp.sum(dp * sum(s.tracers[k].data for k in water), axis=-1)
        return (np.asarray(s.p_s.data) * area).sum(), (np.asarray(w) / constants.g * area).sum()

    m0, w0 = budgets(st)
    s1 = model.step(st, 60.0, physics_fn=_riming_physics(1e-7, 2.5e-10))
    s1 = s1 if hasattr(s1, "p_s") else s1[0]
    m1, w1 = budgets(s1)
    return m1 - m0, w1 - w0, m0, w0


@pytest.mark.parametrize("fix", [False, True])
@pytest.mark.usefixtures("float64")
def test_p3_riming_moves_no_mass(fix):
    """in - out - d(storage) = 0 with in = out = 0 (riming is a phase
    change): total air mass unchanged to round-off, with and without the
    dry-mass fixer (which must then have nothing to do).  The water line
    checks transport + physics application only: the riming tendencies sum
    to zero over the P3 water by construction."""
    dm, dw, m0, w0 = _p3_step_budget(condensate_mass_species("p3"), fix)
    assert abs(dm) <= 1e-13 * m0, dm / m0
    assert abs(dw) <= 1e-12 * w0, dw / w0


@pytest.mark.parametrize("fix", [False, True])
@pytest.mark.usefixtures("float64")
def test_standard_species_count_rime_as_mass(fix):
    """Control: the pre-fix declaration (rime slots as condensate) moves
    p_s by the rime tendencies, far above round-off -- the instrument above
    resolves the defect."""
    dm, _, m0, _ = _p3_step_budget(CONDENSATE_TRACERS, fix)
    assert abs(dm) > 1e-8 * m0, dm / m0


def test_plane_and_les_refuse_p3():
    """The plane/LES cores still count slots 1-5 as condensate mass (vote
    2026-12-03: refuse until threaded)."""
    from legoesm.atmosphere.dynamics.les.spectral_les_moist import (
        make_les_microphysics_fn)
    from legoesm.atmosphere.physics.microphysics.config import MicrophysicsConfig
    from legoesm.atmosphere.physics.microphysics.integration import (
        make_microphysics_physics)
    cfg = MicrophysicsConfig(scheme="p3")
    with pytest.raises(ValueError, match="rime"):
        make_microphysics_physics(cfg, model_type="plane", dt=10.0)
    with pytest.raises(ValueError, match="rime"):
        make_les_microphysics_fn(cfg, None, 50.0, 10.0)


def test_fv3_moist_update_excludes_rime_slots():
    """FV3 fv_update_phys: rime tendencies move no layer mass and enter
    moist_cp as zero; the default (all six water slots) is unchanged."""
    from legoesm.core.fv3_native_physics_coupling import (
        fv_update_phys_moist_duo_jax)
    from legoesm.grids.fv3_native_gridstruct import (
        FV3_C_ICE, FV3_C_LIQ, FV3_CP_AIR, FV3_CP_VAPOR)
    m, km = 3, 2
    one = jnp.ones((m, m, km))
    q = [one * 1e-2] + [one * 1e-4] * 5
    r = 1e-7
    q_dt = [0 * one, -r * one, 0 * one, r * one, r * one, 2.5e-10 * one]
    kw = dict(n=m, ng=0, cp_air=FV3_CP_AIR, cp_vapor=FV3_CP_VAPOR,
              c_liq=FV3_C_LIQ, c_ice=FV3_C_ICE, nwat=6)
    args = (one * 280.0, one * 1e3, q, 0 * one, q_dt, 60.0)  # coeff-ok: test state
    _, delp_p3, _, ps_dt = fv_update_phys_moist_duo_jax(
        *args, water_mass=(0, 1, 2, 3), **kw)
    np.testing.assert_array_equal(ps_dt, 1.0)       # riming: no mass change
    np.testing.assert_array_equal(delp_p3, args[1])
    _, delp_all, _, ps_all = fv_update_phys_moist_duo_jax(*args, **kw)
    assert float(jnp.max(jnp.abs(ps_all - 1.0))) > 1e-6  # control: old count
    # with rain leaving (dq_r = -p) the mass change is the rain only
    p = 3e-7
    q_dt_rain = list(q_dt)
    q_dt_rain[2] = -p * one
    _, _, _, ps_rain = fv_update_phys_moist_duo_jax(
        args[0], args[1], q, args[3], q_dt_rain, args[5],
        water_mass=(0, 1, 2, 3), **kw)
    np.testing.assert_allclose(ps_rain, 1.0 - 60.0 * p, rtol=1e-14, atol=0)
