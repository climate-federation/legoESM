"""`freshwater_closure="real_freshwater"`: keep the volume channel, drop the VSF.

WHY THIS EXISTS (measured, 2026-08-04/05).  Our tripole OMIP run gains Arctic
(>=66N) column-integrated salt at **+16.829 psu.m** over model days 30->90;
NEMO ORCA1 on the same mesh, same forcing, same 5,164-cell mask, instantaneous
endpoints both sides, gains **+6.720** -- a **+10.109 psu.m** excess.

Cause, confirmed in code: the tracer step already uses a moving z-star
thickness, so with no transport

    hS_new = h_old*S - dt*div ;  S_new = hS_new/h_new

**preserves h*S while the column stretches** -- freshwater dilution is already
handled conservatively.  On top of that the model applied a virtual salt flux
`-S_ref*F_fw/(rho_0*dz_0)`, a SEPARATE salt-content source.  NEMO runs variable
volume (`dom_qco_init : Variable volume activated`) and has no such term.

`real_freshwater` keeps the eta/volume channel and skips ONLY the VSF block.
The genuine `surface_forcing.salt_flux` pathway is deliberately untouched: an
earlier draft of this fix proposed adding `sfx=(S_o-S_i)*m_ice`, which review
showed was wrong in THREE ways (sign inverted, 1000x unit error, and a double
count of an already-existing channel).  See
`docs/dev-notes/ocean_real_freshwater_design.md`.

The A/B that motivated the mode is recorded too: switching
`--freshwater-salinity s_ref -> local` (both VIRTUAL closures) moved the gain
only +16.829 -> +15.331, missing its pre-registered +12.583 bar.  A knob that
rescales the VSF cannot fix a defect whose cause is the VSF existing at all.
"""
from __future__ import annotations

import inspect

import numpy as np
import pytest

from legoesm.ocean.state import LatLonCGridOceanConfig
from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import (
    LatLonCGridOceanModel,
)


class TestLatLonDispatch:
    def test_accepts_real_freshwater(self):
        LatLonCGridOceanModel._validate_config(
            LatLonCGridOceanConfig(freshwater_closure="real_freshwater"))

    def test_still_rejects_unknown_closure(self):
        # Dispatch hardening must survive adding a member: a typo still raises
        # rather than silently selecting a default closure.
        cfg = LatLonCGridOceanConfig(freshwater_closure="real_freshwter")
        with pytest.raises(ValueError, match="freshwater_closure"):
            LatLonCGridOceanModel._validate_config(cfg)

    def test_real_freshwater_exempt_from_local_normalize_guard(self):
        # `local` + normalize is rejected for the VIRTUAL closure because
        # the zero-mean correction no longer gives zero global salt.  Under
        # real_freshwater NO salinity multiplies the freshwater flux at all
        # (the VSF block is skipped), so the combination is inert, not
        # unsound -- it must NOT be rejected.
        LatLonCGridOceanModel._validate_config(
            LatLonCGridOceanConfig(freshwater_closure="real_freshwater",
                                   freshwater_salinity="local",
                                   normalize_freshwater=True))
        # ...while the virtual closure still rejects it where it has a salt
        # flux, on a fixed volume.
        from types import SimpleNamespace
        with pytest.raises(ValueError, match="normalize_freshwater"):
            LatLonCGridOceanModel._validate_config(
                LatLonCGridOceanConfig(freshwater_closure="virtual_salt_flux",
                                       freshwater_salinity="local",
                                       normalize_freshwater=True),
                SimpleNamespace(linear_free_surface=True))


class TestMPASDispatch:
    def test_accepts_real_freshwater_and_rejects_unknown(self):
        from legoesm.ocean.mpas_config import MPASOceanConfig
        from legoesm.ocean.dynamics.ocean_model_mpas import MPASOceanModel
        src = inspect.getsource(MPASOceanModel)
        assert '"real_freshwater"' in src, (
            "MPAS validator must admit real_freshwater")
        assert '_valid_fw = ("none", "virtual_salt_flux", "real_freshwater")' \
            in src
        # the unknown-value raise must still be present
        assert "freshwater_closure must be one of" in src
        _ = MPASOceanConfig  # imported to prove the config module loads


class TestVolumeChannelUntouched:
    def test_eta_channel_still_gated_only_on_none(self):
        # real_freshwater must KEEP the eta/volume channel -- that channel is
        # already correct and already matches NEMO's variable volume.  If this
        # ever becomes `not in ("none", "real_freshwater")` the mode would stop
        # adding freshwater volume entirely, which is a different (and wrong)
        # model, so pin it.
        from legoesm.ocean.dynamics import ocean_model_latlon_cgrid as m
        whole = inspect.getsource(m)
        i = whole.index("F_slow_eta = freshwater_eta_tendency")
        window = whole[max(0, i - 400):i]
        assert 'freshwater_closure != "none"' in window, (
            "the eta/volume channel must remain gated ONLY on 'none' so "
            "real_freshwater keeps applying freshwater volume")

    def test_real_salt_flux_pathway_not_removed(self):
        # The genuine ice/surface salt flux is a SEPARATE channel that this
        # change must not disturb (review found an earlier draft would have
        # double-counted it).
        from legoesm.ocean import freshwater as fw
        src = inspect.getsource(fw)
        assert "salt_flux" in src


class TestSaltMassConservation:
    """THE test that proves the physics, not just the wiring.

    Everything above is dispatch/source tripwires: they would still pass if the
    gate did nothing.  This one steps the actual model and asserts the salt
    MASS budget, which is what the closure changes.

        M_s = rho0 * 1e-3 * sum_ik A_i h_ik S_ik      [kg salt]

    With pure-water P/E/R forcing and no real salt flux, M_s must be INVARIANT:
    freshwater changes volume (eta -> h), and the z-star tracer step already
    preserves h*S.  Under `real_freshwater` that holds.  Under
    a virtual flux on top the VSF adds -1e-3*S_ref*dt*sum(A*F) of salt, so the
    SAME assertion FAILS -- which is what makes this non-vacuous.

    ANTI-VACUITY CONDITIONS (codex: this test can pass trivially without them):
      * normalize_freshwater=False -- a normalized scalar-S_ref flux integrates
        to zero globally and both closures then look conservative;
      * a NONZERO area-integrated freshwater flux (asserted below);
      * no restoring, no ice, no real salt flux, no conservation fixer.
    """

    @staticmethod
    def _setup(closure, fix_eta_drift=True, **flat):
        import jax.numpy as jnp
        # codex YELLOW, and decisive: the salt-mass baseline is ~1.72e15 kg
        # while the VSF signal is ~6.72e7 kg.  One FP32 ULP near that baseline
        # is ~1.34e8 kg -- LARGER THAN THE SIGNAL -- so in fp32 this test's
        # pass/fail is reduction-rounding noise.  JAX_ENABLE_X64=1 alone does
        # NOT fix it: legoESM constructors cast to get_policy().control, which
        # defaults to float32.  Force the policy.
        from legoesm.core.precision import PrecisionPolicy, set_policy
        set_policy(PrecisionPolicy.fp64())
        from legoesm.grids.latlon import create_beta_plane_cgrid_geometry
        from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import (
            LatLonCGridOceanModel,
        )
        from legoesm.ocean.init_latlon_cgrid import (
            rest_state_latlon_cgrid_ocean,
        )
        from legoesm.ocean.state import LatLonCGridOceanConfig
        from legoesm.ocean.vertical import create_ocean_z_star

        g = create_beta_plane_cgrid_geometry(8, 8, dx_m=50e3, f0=1e-4, beta=0.0)
        z = create_ocean_z_star(3, H_max=300.0)
        st = rest_state_latlon_cgrid_ocean(g, z, land_lat_threshold=90.0)
        cfg = LatLonCGridOceanConfig.from_flat(
            freshwater_closure=closure,
            normalize_freshwater=False,      # anti-vacuity
            use_conservation_fixer=False,    # no fixer masking the budget
            fix_salt=False, fix_volume=False, fix_eta_drift=fix_eta_drift,
            frictional_heating=False,        # mixing pays for the water it lifts with heat
            enable_runtime_checks=False,
            n_barotropic_substeps=20,
            **flat,
        )
        return g, z, st, LatLonCGridOceanModel(g, z, cfg), cfg

    @staticmethod
    def _salt_mass(state, cfg, g, z):
        import jax.numpy as jnp
        from legoesm.ocean.vertical import compute_layer_thickness
        h = compute_layer_thickness(
            state.eta.data, state.H_bathy.data, z,
            min_water_column_m=cfg.min_water_column_m)
        m = state.land_mask.data
        return float(cfg.rho_0 * 1e-3 * jnp.sum(
            (g.area_T * m)[..., None] * h * state.S.data))

    def _run(self, closure, fix_eta_drift=True, heat=False):
        import jax.numpy as jnp
        from legoesm.ocean.freshwater import FreshwaterForcing
        g, z, st, model, cfg = self._setup(closure, fix_eta_drift)
        shp = st.eta.data.shape
        # Net freshwater INTO the ocean: P + R > E, pure water, no ice.
        fw = FreshwaterForcing(
            precip=jnp.full(shp, 4.0e-5), evap=jnp.full(shp, 1.0e-5),
            runoff=jnp.full(shp, 1.0e-5), ice_fw=jnp.zeros(shp))
        F_int = float(jnp.sum(g.area_T * st.land_mask.data
                              * (fw.precip - fw.evap + fw.runoff)))
        dt = 300.0
        m0 = self._salt_mass(st, cfg, g, z)
        s1 = model.step(st, dt, freshwater=fw)
        m1 = self._salt_mass(s1, cfg, g, z)
        # Volume actually added, so a bug that silently DROPS the eta/volume
        # channel cannot masquerade as "conserves salt" (codex YELLOW).
        dV = float(jnp.sum(g.area_T * st.land_mask.data
                           * (s1.eta.data - st.eta.data)))
        if not heat:
            return m0, m1, F_int, dt, cfg, dV
        # h*T gained [K m3] and the part the river water brings (at 0 degC or above)
        from legoesm.ocean.vertical import compute_layer_thickness
        c0, c1 = (float(jnp.sum((g.area_T * x.land_mask.data)[..., None] * x.T.data
                  * compute_layer_thickness(x.eta.data, x.H_bathy.data, z,
                                            min_water_column_m=cfg.min_water_column_m)))
                  for x in (st, s1))
        rivers = float(jnp.sum(g.area_T * st.land_mask.data * fw.runoff
                               * st.T.data[..., 0])) * dt / cfg.rho_0
        return m0, m1, F_int, dt, cfg, dV, c1 - c0, rivers, c0

    def test_real_freshwater_conserves_salt_mass(self):
        m0, m1, F_int, dt, cfg, dV = self._run("real_freshwater")
        assert F_int > 0.0, "vacuous: zero net freshwater forcing"
        expected_vsf = -1e-3 * cfg.S_ref * dt * F_int
        assert abs(expected_vsf) > 0.0, "vacuous: no VSF signal to detect"
        # salt mass must be invariant to far better than the VSF signal
        assert abs(m1 - m0) < 1e-3 * abs(expected_vsf), (
            f"real_freshwater changed salt mass by {m1 - m0:.6e} kg; the VSF "
            f"signal it must avoid is {expected_vsf:.6e} kg")
        # ...and the freshwater VOLUME budget must CLOSE.
        #
        # This assertion used to accept dV/expected anywhere in [0.3, 1.15] and
        # recorded 0.55 as "the Crank-Nicolson implicit weight". That reading
        # was wrong twice over (codex #1484): this configuration is
        # SPLIT-EXPLICIT, and 0.55 is the cosine filter's average over n=20
        # substeps, not an implicit theta. Accepting it made this a smoke test
        # for a channel that was losing 45% of the source.
        #
        # With fix_eta_drift ON -- which real_freshwater now REQUIRES, because
        # that projection is what puts the full source into eta -- the budget
        # closes: in - out - dV/dt == 0 to solver tolerance.
        expected_dV = dt * F_int / cfg.rho_0
        assert expected_dV > 0.0, "vacuous: no volume source"
        rel = abs(dV - expected_dV) / expected_dV
        assert rel < 1.0e-6, (
            f"freshwater volume budget does not close: dV={dV:.6e} m^3 vs "
            f"expected {expected_dV:.6e} m^3 (relative residual {rel:.3e}). "
            f"in - out - dV/dt must vanish under real_freshwater -- there is "
            f"no virtual-salt term left to mask a volume defect.")

    def test_real_freshwater_refuses_the_non_conserving_combinations(self):
        """Each guarded combination must RAISE, not run non-conserving."""
        import pytest
        # fix_eta_drift off: the filtered substep delivers only the filter
        # average of the source (measured 0.55 at n=20), so the budget cannot
        # close and nothing compensates chemically.
        with pytest.raises(ValueError, match="fix_eta_drift"):
            self._setup("real_freshwater", fix_eta_drift=False)
        # The default closure is there without water too: refused when water arrives.
        self._setup("virtual_salt_flux", fix_eta_drift=False)
        with pytest.raises(ValueError, match="needs fix_eta_drift=True"):
            self._run("virtual_salt_flux", fix_eta_drift=False)

    def test_nemo_literal_continuity_admits_the_unprojected_real_closure(self):
        """Decision 35: NEMO adds emp locally (sshwzv.f90:137) and never
        projects eta globally, so a NEMO-identity card must be able to run
        real_freshwater WITHOUT fix_eta_drift.  The exemption is keyed on the
        continuity statement that makes the delivery NEMO's own
        (dynspg_ts.f90:553); the generic lane above still refuses."""
        _g, _z, _st, model, cfg = self._setup(
            "real_freshwater", fix_eta_drift=False,
            barotropic_continuity_evaluation="nemo_literal")
        assert cfg.fix_eta_drift is False
        assert cfg.barotropic.barotropic_continuity_evaluation == "nemo_literal"
        assert model is not None

    def test_virtual_salt_flux_keeps_salt_and_heat_on_a_free_surface(self, monkeypatch):
        """The water stretches the layers, which keeps h*S and h*T; the virtual
        flux and its temperature twin on top made salt and heat."""
        from legoesm.ocean.dynamics import ocean_model_latlon_cgrid as core
        ref = self._run("real_freshwater", heat=True)
        got = self._run("virtual_salt_flux", heat=True)
        m0, m1, F_int, dt, cfg, dV = got[:6]
        signal = 1e-3 * cfg.S_ref * dt * F_int
        assert abs(m1 - m0) < 1e-6 * signal
        assert abs(dV * cfg.rho_0 / (dt * F_int) - 1.0) < 1e-6
        # rain and evaporation carry their heat in q_net (none here); the river
        # water enters at the surface temperature; round-off of the total
        assert abs(got[6] - got[7]) < 1e-14 * got[8] < 1e-4 * got[7]
        assert got[:4] + got[5:] == ref[:4] + ref[5:]
        # what it did before
        monkeypatch.setattr(core, "volume_is_fixed", lambda *a: True)
        old = self._run("virtual_salt_flux", heat=True)
        assert abs(old[1] - old[0]) > 0.9 * signal
        assert abs(old[6] - old[7]) > got[7]


    @pytest.mark.parametrize("closure", ["virtual_salt_flux", "real_freshwater"])
    def test_ocean_and_ice_keep_their_heat_when_water_freezes_and_melts(self, closure):
        """The ice holds ``-L_f`` per kg from liquid water at 0 degC, exchanged in ``q_net``:
        its water must change the thickness and no heat, at any surface temperature."""
        import jax.numpy as jnp
        from legoesm.ocean.freshwater import FreshwaterForcing
        from legoesm.ocean.vertical import compute_layer_thickness
        g, z, st, model, cfg = self._setup(closure)
        w = g.area_T * st.land_mask.data

        def heat(x):
            h = compute_layer_thickness(x.eta.data, x.H_bathy.data, z,
                                        min_water_column_m=cfg.min_water_column_m)
            return float(jnp.sum(w[..., None] * x.T.data * h)), float(jnp.sum(w * h.sum(-1)))

        o = jnp.zeros(st.eta.data.shape)
        for melt in (1e-3, -1e-3):
            new = model.step(st, 300.0, freshwater=FreshwaterForcing(o, o, o, o + melt))
            (h0, v0), (h1, v1) = heat(st), heat(new)
            water = 300.0 * melt / cfg.rho_0 * float(jnp.sum(w))
            assert v1 - v0 == pytest.approx(water, rel=1e-6)
            sst = float(st.T.data[..., 0].mean())
            assert abs(h1 - h0) < 1e-13 * h0 < 1e-3 * abs(water * sst)

    @pytest.mark.parametrize("fix_eta_drift", [True, False])
    def test_the_volume_fixer_leaves_the_water(self, monkeypatch, fix_eta_drift):
        """It holds the OLD volume: left on, it deletes the rain and the freshening."""
        import jax.numpy as jnp
        from legoesm.ocean.dynamics import ocean_model_latlon_cgrid as core
        from legoesm.ocean.freshwater import FreshwaterForcing
        g, z, st, _, cfg = self._setup("virtual_salt_flux")
        cfg = cfg._replace(use_conservation_fixer=True, fix_volume=True, fix_salt=True, fix_heat=True)
        if not fix_eta_drift:      # this solver delivers all the water itself
            cfg = cfg.replace_flat(fix_eta_drift=False, barotropic_solver="implicit_cn")
        o = jnp.zeros(st.eta.data.shape)
        w = g.area_T * st.land_mask.data

        def run():
            s1 = core.LatLonCGridOceanModel(g, z, cfg).step(
                st, 300.0, freshwater=FreshwaterForcing(o + 4.0e-5, o, o, o))
            return (float(jnp.sum(w * (s1.eta.data - st.eta.data)) / jnp.sum(w)),
                    self._salt_mass(s1, cfg, g, z) - self._salt_mass(st, cfg, g, z))
        rain = 4.0e-5 * 300.0 / cfg.rho_0
        signal = 1e-3 * cfg.S_ref * 4.0e-5 * 300.0 * float(jnp.sum(w))
        level, salt = run()
        assert abs(level / rain - 1.0) < 1e-6 and abs(salt) < 1e-6 * signal
        monkeypatch.setattr(core, "fixer_config", lambda config, *a: config)
        assert abs(run()[0]) < 1e-6 * rain

    def test_linear_free_surface_still_dilutes(self):
        """Layers that do not follow the sea surface need the virtual flux."""
        import jax.numpy as jnp
        from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import LatLonCGridOceanModel
        from legoesm.ocean.freshwater import FreshwaterForcing, volume_is_fixed
        g, z, st, _, cfg = self._setup("virtual_salt_flux")
        fixed = z._replace(linear_free_surface=True)
        assert volume_is_fixed(cfg, fixed) and not volume_is_fixed(cfg, z)
        with pytest.raises(ValueError, match="linear_free_surface"):
            LatLonCGridOceanModel(g, fixed, cfg._replace(freshwater_closure="real_freshwater"))
        shp = st.eta.data.shape
        o = jnp.zeros(shp)
        s1 = LatLonCGridOceanModel(g, fixed, cfg).step(
            st, 300.0, freshwater=FreshwaterForcing(jnp.full(shp, 4.0e-5), o, o, o))
        from legoesm.ocean.vertical import compute_layer_thickness
        h = compute_layer_thickness(st.eta.data, st.H_bathy.data, fixed)
        column = np.sum(np.asarray((s1.S.data - st.S.data) * h), axis=-1)[2:-2, 2:-2]
        want = -cfg.S_ref * 4.0e-5 * 300.0 / cfg.rho_0      # mixing spreads it below the top cell
        np.testing.assert_allclose(column, want, rtol=1e-3)


@pytest.mark.parametrize("fixer", [False, True])
@pytest.mark.parametrize("closure", ["virtual_salt_flux", "real_freshwater"])
def test_mpas_keeps_salt_and_the_heat_of_the_rivers(closure, fixer):
    """Rain brings nothing (its heat is in q_net), river water its temperature;
    the conservation fixer must not take that heat away again."""
    import jax.numpy as jnp
    from legoesm.core.precision import PrecisionPolicy, set_policy
    set_policy(PrecisionPolicy.fp64())
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.ocean.dynamics.ocean_model_mpas import MPASOceanModel
    from legoesm.ocean.freshwater import FreshwaterForcing
    from legoesm.ocean.init_mpas import rest_state_mpas_ocean
    from legoesm.ocean.mpas_config import MPASOceanConfig
    from legoesm.ocean.vertical import compute_layer_thickness, create_ocean_z_star
    mesh, z = create_voronoi_mesh(2), create_ocean_z_star(4, H_max=400.0)
    st = rest_state_mpas_ocean(mesh, z)
    # real_freshwater refuses a volume fixer; the default option ignores it here
    cfg = MPASOceanConfig(freshwater_closure=closure, use_conservation_fixer=fixer,
                          fix_volume=closure == "virtual_salt_flux")
    o = jnp.zeros(mesh.nCells)
    fw = FreshwaterForcing(precip=o + 4.0e-5, evap=o + 1.0e-5, runoff=o + 2.0e-5, ice_fw=o)
    s1 = MPASOceanModel(mesh, z, cfg).step(st, 300.0, freshwater=fw)
    w = np.asarray(mesh.areaCell * st.land_mask.data)[:, None]

    def total(x, name):
        h = compute_layer_thickness(x.eta.data, x.H_bathy.data, z,
                                    min_water_column_m=cfg.min_water_column_m)
        return float(np.sum(w * np.asarray(h * getattr(x, name).data)))

    volume = 300.0 / cfg.rho_0 * float(w.sum())
    rivers = 2.0e-5 * volume * float((w[:, 0] * np.asarray(st.T.data[:, 0])).sum() / w.sum())
    assert rivers > 0
    np.testing.assert_allclose(total(s1, "T") - total(st, "T"), rivers, rtol=1e-3)
    assert abs(total(s1, "S") - total(st, "S")) < 1e-5 * cfg.S_ref * 5.0e-5 * volume
    level = float((w[:, 0] * np.asarray(s1.eta.data - st.eta.data)).sum())
    assert abs(level / (5.0e-5 * volume) - 1.0) < 1e-6


def test_mpas_tendency_entrypoint_refuses_an_unknown_closure():
    """#1484: a typo at the PUBLIC MPAS entrypoint must RAISE, not fall
    through the `not in ("none", "real_freshwater")` test and silently run the
    virtual-salt closure. Behavioural, not a source-string search: the previous
    MPAS coverage only grepped the module text.
    """
    import inspect

    import pytest

    from legoesm.ocean.dynamics import ocean_pe_mpas

    fn = ocean_pe_mpas.mpas_ocean_baroclinic_tendencies
    # The guard fires on the config literal before any array work, so the call
    # can be made with placeholders; assert we get the VALIDATION error rather
    # than a downstream TypeError.
    class _Cfg:
        freshwater_closure = "typo_not_a_closure"

    sig = inspect.signature(fn)
    kwargs = {name: None for name in sig.parameters}
    kwargs["config"] = _Cfg()
    with pytest.raises(ValueError, match="freshwater_closure must be one of"):
        fn(**kwargs)


def test_volume_fixer_combination_is_refused_on_the_cgrid():
    """codex round-2 HIGH: the C-grid reaches the same volume-resetting fixer.

    Behavioural, replacing a source-string check that would have passed with a
    broken condition as long as both identifiers still appeared in __init__.
    """
    import pytest

    from legoesm.grids.latlon import create_beta_plane_cgrid_geometry
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import (
        LatLonCGridOceanModel,
    )
    from legoesm.ocean.state import LatLonCGridOceanConfig
    from legoesm.ocean.vertical import create_ocean_z_star

    g = create_beta_plane_cgrid_geometry(8, 8, dx_m=50e3, f0=1e-4, beta=0.0)
    z = create_ocean_z_star(3, H_max=300.0)

    def _cfg(closure, fix_volume):
        return LatLonCGridOceanConfig.from_flat(
            freshwater_closure=closure, use_conservation_fixer=True,
            fix_volume=fix_volume, enable_runtime_checks=False)

    with pytest.raises(ValueError, match="fix_volume"):
        LatLonCGridOceanModel(g, z, _cfg("real_freshwater", True))
    # fix_volume=False is safe for VOLUME -- the fixer only mutates eta inside
    # that branch -- so it must stay allowed.
    LatLonCGridOceanModel(g, z, _cfg("real_freshwater", False))
    # ...and the virtual closure keeps the combination it always had.
    LatLonCGridOceanModel(g, z, _cfg("virtual_salt_flux", True))
