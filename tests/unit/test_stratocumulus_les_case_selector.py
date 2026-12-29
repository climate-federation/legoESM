"""``run_dycoms_les.py`` drives TWO stratocumulus decks, not one.

DYCOMS_RF01 and ASTEX209 both set ``dolongwave = .true., doradsimple = .true.``
so both are driven by the same Stevens (2005) simple longwave with the same
hardcoded constants. What differs is per deck, and getting any of it wrong is
a silent mis-forcing rather than an error:

* ASTEX sets ``docoriolis = .false.``, so its LES has no Coriolis at all.
* The SUBSIDENCE divergence is not the longwave's. gSAM hardcodes
  ``f0 = 3.75e-6`` in rad_simple's clear-sky term for every deck, while the
  subsidence comes from the lsf file. They coincide for DYCOMS and differ for
  ASTEX.

These tests pin that the DYCOMS defaults are unchanged and that ASTEX gets its
own values.
"""
from __future__ import annotations

import importlib.util
import math
import sys
from itertools import chain
from pathlib import Path

import numpy as np
import pytest

_SCRIPT = (Path(__file__).resolve().parents[2]
           / "scripts" / "run" / "run_dycoms_les.py")


@pytest.fixture(scope="module")
def drv():
    spec = importlib.util.spec_from_file_location("_strato_les", _SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_strato_les"] = mod
    spec.loader.exec_module(mod)
    return mod


def _args(drv, argv):
    old = sys.argv
    sys.argv = ["run_dycoms_les.py", *argv]
    try:
        return drv.parse_args()
    finally:
        sys.argv = old


def test_dycoms_defaults_are_unchanged(drv):
    """The historical hardcoded values, now reached through the case table."""
    a = _args(drv, [])
    assert a.case == "dycoms"
    assert a.f_cor == pytest.approx(0.376e-4)
    assert a.subsidence_divergence_s == pytest.approx(3.75e-6)
    assert a.Lz == pytest.approx(1500.0)
    assert a.n_c_m3 == pytest.approx(140.0e6)
    assert "DYCOMS_RF01" in str(a.case_dir)


def test_astex_gets_its_own_forcing(drv):
    a = _args(drv, ["--case", "astex"])
    assert a.f_cor == 0.0                      # docoriolis = .false.
    assert a.subsidence_divergence_s == pytest.approx(5.0e-6)
    assert a.Lz == pytest.approx(2500.0)
    assert "ASTEX209" in str(a.case_dir)


def test_subsidence_divergence_is_not_the_longwave_divergence(drv):
    """The conflation this separation exists to prevent.

    They are equal for DYCOMS, which is exactly why substituting one for the
    other would have gone unnoticed until ASTEX ran.
    """
    dy = _args(drv, [])
    ax = _args(drv, ["--case", "astex"])
    lw_div = drv._SIMPLE_LW.divergence_s
    assert dy.subsidence_divergence_s == pytest.approx(lw_div)
    assert ax.subsidence_divergence_s != pytest.approx(lw_div)
    # the longwave constant is deck-independent: one config serves both
    assert drv._SIMPLE_LW.divergence_s == pytest.approx(3.75e-6)


def test_explicit_flags_override_the_case_defaults(drv):
    a = _args(drv, ["--case", "astex", "--Lz", "1800"])
    assert a.Lz == pytest.approx(1800.0)
    assert a.subsidence_divergence_s == pytest.approx(5.0e-6)


def test_unknown_case_is_rejected(drv):
    """Dispatch hardening: a typo must not silently run DYCOMS."""
    with pytest.raises(SystemExit):
        _args(drv, ["--case", "dycomsII"])


def test_every_registered_case_has_a_deck_on_disk(drv):
    """A case in the table with no deck would fail only at run time."""
    root = Path(__file__).resolve().parents[2] / "data" / "les_cases"
    if not root.is_dir():
        pytest.skip("no local les_cases cache")
    for name, spec in drv._STRATOCUMULUS_CASES.items():
        deck = root / spec["gsam_dir"]
        assert deck.is_dir(), f"{name}: no deck at {deck}"
        for f in ("snd", "lsf", "sfc", "prm"):
            assert (deck / f).exists(), f"{name}: deck is missing {f}"


# --- DYCOMS-II RF02 ---------------------------------------------------------

def test_rf02_gets_its_own_forcing(drv):
    """RF02 is the DRIZZLING flight of the same campaign, not a relabelled RF01.

    Every number here is read off ``data/les_cases/DYCOMS_RF02`` rather than
    inherited: the deck's prm carries no ``fcor`` (RF01's does), so gSAM
    derives f from ``latitude0 = 31.5``; its lsf gives w = -0.00598 m/s at
    1595 m, i.e. D = 3.75e-6; and its ``&MICRO_DRIZZLE Nc0`` is 55 cm^-3
    against RF01's 140.
    """
    from legoesm import constants

    a = _args(drv, ["--case", "rf02"])
    assert "DYCOMS_RF02" in str(a.case_dir)
    assert a.f_cor == pytest.approx(
        2.0 * constants.Omega * float(np.sin(np.deg2rad(31.5))))
    assert a.subsidence_divergence_s == pytest.approx(3.75e-6)
    assert a.Lz == pytest.approx(1500.0)
    assert a.n_c_m3 == pytest.approx(55.0e6)
    assert a.case_label == "rf02"


def test_rf02_does_not_inherit_rf01_coriolis(drv):
    """The guard is not vacuous: the two flights really do differ, by 2.03x."""
    rf01 = _args(drv, ["--case", "dycoms"])
    rf02 = _args(drv, ["--case", "rf02"])
    assert not np.isclose(rf01.f_cor, rf02.f_cor, rtol=0.05)
    assert rf02.f_cor / rf01.f_cor == pytest.approx(2.03, abs=0.02)


def test_perturbation_is_seeded_below_the_case_inversion(drv):
    """RF02's inversion is at 795 m; RF01's literal 840 m would seed noise in
    air the case does not perturb."""
    assert _args(drv, ["--case", "rf02"]).perturb_z_m == pytest.approx(795.0)
    # unchanged for the decks that were already running
    assert _args(drv, []).perturb_z_m == pytest.approx(840.0)
    assert _args(drv, ["--case", "astex"]).perturb_z_m == pytest.approx(840.0)


def test_les_and_scm_arms_agree_on_rf02_coriolis(drv):
    """The LES driver and its SCM twin compute f separately; a drift between
    them is a rotation mismatch the tuner would charge to turbulence."""
    from legoesm.atmosphere.forcing.scm.sam_case_scm import SAM_SCM_CASES
    for case in ("dycoms", "rf02", "astex"):
        les = _args(drv, ["--case", case]).f_cor
        assert les == pytest.approx(SAM_SCM_CASES[case].les_f_c, rel=1e-12), case


def test_every_stratocumulus_case_has_an_scm_twin(drv):
    """A deck the LES can run but the SCM cannot is a case with no comparison."""
    from legoesm.atmosphere.forcing.scm.sam_case_scm import SAM_SCM_CASES
    for name, spec in drv._STRATOCUMULUS_CASES.items():
        assert name in SAM_SCM_CASES, f"{name} has no SCM twin"
        assert SAM_SCM_CASES[name].gsam_dir == spec["gsam_dir"]


def test_rf02_droplet_concentration_actually_drives_its_drizzle(drv):
    """RF02's defining feature is drizzle, and the only knob the case sets for
    it is the droplet concentration.

    Controlled A/B on the SAME RF02 initial column with the SAME Morrison
    scheme, one field changed: dropping N_c from RF01's 140 cm^-3 to RF02's 55
    must RAISE the rain production, by roughly the KK2000-type N_c^-1.79 of the
    autoconversion (2.55^1.79 = 5.4x). If the case's N_c were inert -- wired in
    but not reaching the scheme -- the two arms would be identical here.
    """
    pytest.importorskip("jax")
    import jax.numpy as jnp
    from legoesm.atmosphere.dynamics.les.spectral_les_moist import (
        make_les_microphysics_fn,
    )
    from legoesm.atmosphere.physics.microphysics.config import (
        MicrophysicsConfig, MorrisonConfig,
    )

    args = _args(drv, ["--case", "rf02", "--nx", "4", "--ny", "4",
                       "--nz", "48", "--Lx", "200", "--Ly", "200", "--f32"])
    if not Path(args.case_dir).is_dir():
        pytest.skip("DYCOMS_RF02 gSAM deck not cached")
    g, st, ref, _ = drv.build(args, jnp.float32)
    assert float(jnp.max(st.tracers[..., 1])) > 1.0e-4, (
        "RF02's sub-inversion layer must be saturated in the initial state, or "
        "there is no cloud for the drizzle comparison to act on")

    rain = {}
    for n_c in (55.0e6, 140.0e6):
        cfg = MicrophysicsConfig(
            scheme="morrison",
            morrison=MorrisonConfig(morrison_flavor="sam", Nc_0=n_c))
        micro = make_les_microphysics_fn(cfg, ref, g.dz, 0.5)
        _, dtr, _ = micro(st.theta, st.tracers)
        rain[n_c] = float(jnp.max(jnp.abs(dtr[..., 2])))   # slot 2 = q_r

    assert rain[55.0e6] > 0.0, "RF02 must produce rain; it is a drizzling case"
    ratio = rain[55.0e6] / rain[140.0e6]
    assert 3.0 < ratio < 9.0, (
        f"N_c must drive the drizzle: 55 vs 140 cm^-3 gave {ratio:.2f}x, "
        "expected the ~5x of an N_c^-1.79 autoconversion")


@pytest.mark.parametrize("flags", [["--budget"], ["--rad-every", "2"],
                                    ["--micro-every", "2"]])
def test_lagrangian_refuses_ignored_options(drv, flags):
    with pytest.raises(SystemExit, match="2"):
        _args(drv, ["--lagrangian-sdm", *flags])


@pytest.mark.parametrize("perturb", ["gaussian", "sam"])
def test_sdm_initialization_conserves_water_and_enthalpy(drv, perturb):
    import jax.numpy as jnp
    from legoesm import constants
    from legoesm.atmosphere.physics.microphysics.sdm.particles import represented_water_mass

    args = _args(drv, ["--case", "rf02", "--nx", "4", "--ny", "4", "--nz", "24",
                       "--sdm-sd-per-cell", "2", "--perturb", perturb])
    g, st, ref, _ = drv.build(args, jnp.float64)
    qt0 = st.tracers[..., :3].sum(-1)
    h0 = constants.c_pd * ref.exner_c * st.theta + constants.L_v * st.tracers[..., 0]
    st1, sdm, cfg = drv._initialize_sdm_cloud(args, jnp.float64, g, st, ref)
    volume = g.dx * g.dy * g.dz

    def water_mass(tracers, sdm):
        """Vapour + particles + rain on the ground [kg], summed exactly."""
        return math.fsum(chain(
            np.asarray(tracers[..., 0] * ref.rho_c * volume).flat,
            np.asarray(represented_water_mass(sdm.droplets)).flat,
            np.asarray(sdm.surface_precip * g.dx * g.dy).flat))

    water0 = math.fsum(np.asarray(qt0 * ref.rho_c * volume).flat)
    vapor = np.asarray(st1.tracers[..., 0] * ref.rho_c * volume)
    liquid = np.asarray(represented_water_mass(sdm.droplets))
    assert np.all(np.asarray(sdm.surface_precip) == 0)
    inventory = water_mass(st1.tracers, sdm)
    water1 = float(drv.total_water_mass(sdm, st1.tracers, g, ref.rho_c))
    print(f"{perturb} init water residual={inventory - water0:.17e} kg, "
          f"reduction error={water1 - inventory:.17e} kg")
    ql, qr_all = drv.diagnose_liquid_mixing_ratios(
        sdm, g, ref.rho_c, cfg.r_rain, r_cloud=0.0,
        assignment=cfg.lagrangian_diagnostic_assignment)
    np.testing.assert_allclose(st1.tracers[..., 0] + ql + qr_all,
                               qt0, rtol=0, atol=4e-18)
    # Keep the four-spacing conservation gate on accurately summed masses.
    assert abs(inventory - water0) <= 4 * np.spacing(water0)
    # lagrangian.total_water_mass uses separate jnp.sum reductions with
    # backend-dependent trees. Even sequential addition takes at most n-1
    # additions per branch, then one to combine (zero precip is exact).
    # Include the final rounding of the independent fsum reference.
    u = np.finfo(np.float64).eps / 2
    depth = max(vapor.size, liquid.size) + 1
    gamma = depth * u / (1 - depth * u)
    assert abs(water1 - inventory) <= gamma * (
        math.fsum(np.abs(vapor).flat) + math.fsum(np.abs(liquid).flat))
    np.testing.assert_allclose(constants.c_pd * ref.exner_c * st1.theta
                               + constants.L_v * st1.tracers[..., 0], h0,
                               rtol=0, atol=2e-10)
    assert float(jnp.min(st1.tracers[..., 0])) > 0
    # Exercise the actual driver SDM configuration, with transport/forcing off
    # to isolate its two-way vapor/liquid exchange and sedimentation budget.
    from legoesm.atmosphere.physics.microphysics.sdm.lagrangian import (
        apply_lagrangian_sdm_to_les_state,
    )
    st1 = st1._replace(u=jnp.zeros_like(st1.u), v=jnp.zeros_like(st1.v),
                      w=jnp.zeros_like(st1.w))
    out, sdm1, diag = apply_lagrangian_sdm_to_les_state(st1, sdm, g, ref, 0.1, cfg)
    change = water_mass(out.tracers, sdm1) - inventory
    print(f"{perturb} SDM step water residual={change:.17e} kg")
    assert abs(change) <= 4 * np.spacing(inventory)
    # the driver's own diagnostic counts the same water, up to its summation error
    np.testing.assert_allclose(drv.total_water_mass(sdm1, out.tracers, g, ref.rho_c),
                               inventory, rtol=1e-12)
    # Radiation's input must be freshly binned after each particle update.
    qc, qr = drv.diagnose_liquid_mixing_ratios(
        sdm1, g, ref.rho_c, cfg.r_rain, r_cloud=cfg.r_cloud,
        assignment=cfg.lagrangian_diagnostic_assignment)
    np.testing.assert_array_equal(out.tracers[..., 1], qc)
    np.testing.assert_array_equal(out.tracers[..., 2], qr)
    assert float(jnp.max(jnp.abs(qc - st1.tracers[..., 1]))) > 1e-12


def test_first_budget_window_closes(drv, monkeypatch, tmp_path):
    import jax.numpy as jnp
    frames = []

    def record(*a, **kw):
        frames.append((np.mean(a[8], axis=(0, 1)),
                       np.mean(kw["qv3"] + kw["qc3"], axis=(0, 1))))

    monkeypatch.setattr(drv.les_record, "record_frame", record)
    monkeypatch.setattr(sys, "argv", ["run_dycoms_les.py", "--case", "rf02",
        "--nx", "4", "--ny", "4", "--nz", "24", "--dt", "0.1",
        "--hours", str(0.2 / 3600), "--record-frames", "2", "--budget",
        "--output", str(tmp_path)])
    assert drv.main() == 0
    assert len(frames) == 3
    for i, path in enumerate(sorted((tmp_path / "budget").glob("*.npz"))):
        with np.load(path) as b:
            span = float(b["t1_hours"] - b["t0_hours"]) * 3600
            delta = np.asarray(frames[i + 1]) - np.asarray(frames[i])
            np.testing.assert_allclose(b["tendency"].sum(0) * span, delta,
                                       rtol=0, atol=2e-13)


@pytest.mark.parametrize("module_name", ["run_bomex_les", "run_dycoms_les"])
@pytest.mark.parametrize("flags", [
    ["--microphysics", "kessler", "--kessler-variant", "icon"],
    ["--microphysics", "icon_cloudice"],
    ["--microphysics", "icon_cloudice2mom"],
    ["--microphysics", "seifert_beheng", "--seifert-beheng-variant", "icon_2mom"],
])
def test_lagrangian_refuses_eulerian_icon_selection(module_name, flags, tmp_path, monkeypatch):
    from importlib import import_module

    driver = import_module(f"scripts.run.{module_name}")

    def unexpected_grid(*args, **kwargs):
        pytest.fail("LES built a grid before rejecting the Eulerian selection")

    monkeypatch.setattr(driver, "build", unexpected_grid)
    monkeypatch.setattr(sys, "argv", [module_name, "--lagrangian-sdm",
                                      "--output", str(tmp_path), *flags])
    with pytest.raises(ValueError, match="lagrangian-sdm replaces the Eulerian ICON"):
        driver.main()


@pytest.mark.parametrize("driver_name", ["run_dycoms_les", "run_rico_les", "run_bomex_les"])
@pytest.mark.parametrize("scheme,variant,slots,lwf", [
    ("seifert_beheng", "gsam_m2005", 9, False),
    ("seifert_beheng", "icon_2mom", 14, False),
    ("seifert_beheng", "icon_2mom", 16, True),
    ("icon_cloudice2mom", "gsam_m2005", 10, False),
])
def test_les_option_dispatch_and_transport(driver_name, scheme, variant, slots, lwf,
                                           tmp_path, monkeypatch):
    from importlib import import_module
    import jax
    import jax.numpy as jnp
    from legoesm.atmosphere.physics.microphysics import _icon_2mom as icon
    from legoesm.core.tracers import option_tracer_slots

    driver = import_module(f"scripts.run.{driver_name}")
    grids = []
    transported = []
    final_states = []
    builder = driver.bx if driver_name == "run_rico_les" else driver
    make_grid_and_state = builder.build
    make_microphysics = driver.make_les_microphysics_fn

    def build(*args, **kwargs):
        out = make_grid_and_state(*args, **kwargs)
        grid, state = out[:2]
        assert grid.cfg.n_tracers == state.tracers.shape[-1] == slots
        grids.append(grid)
        if lwf:
            q = (state.tracers.at[..., 0, 5].set(1e-3).at[..., 0, 10].set(1e5)
                 .at[..., 0, 11].set(1e-3).at[..., 0, 12].set(1e5)
                 .at[..., 0, 14].set(2.5e-4).at[..., 0, 15].set(5e-4))
            return (grid, state._replace(tracers=q), *out[2:])
        return out

    def make_micro(cfg, ref, dz, dt, **kwargs):
        extra_slots = option_tracer_slots(cfg)
        assert list(extra_slots.values()) == list(range(9, slots))
        micro = make_microphysics(cfg, ref, dz, dt, **kwargs)
        mass = ref.rho_c * dz
        water_slots = tuple(range(6))
        if "q_h" in extra_slots:
            water_slots += (extra_slots["q_h"],)
            switches = icon.Switches(icon.icon_2mom_widths(cfg.seifert_beheng.icon_2mom))

        def record(theta, tracers, *args, **kwargs):
            dtheta, dtr, precip = micro(theta, tracers, *args, **kwargs)
            if extra_slots:
                assert kwargs["w_half"].shape == theta.shape[:-1] + (theta.shape[-1] + 1,)
                before = jnp.sum(sum(tracers[..., k] for k in water_slots) * mass, axis=-1)
                entry_delta = jnp.zeros_like(before)
                if "q_h" in extra_slots and not lwf:
                    entry_delta = jnp.sum(sum(
                        icon._entry_clip(switches, tracers[..., k]) - tracers[..., k]
                        for k in water_slots[2:]
                    ) * mass, axis=-1)
                change = dt * jnp.sum(sum(dtr[..., k] for k in water_slots) * mass, axis=-1)
                residual = change + dt * precip - entry_delta
                jax.debug.callback(lambda *x: transported.append(tuple(map(np.asarray, x))),
                                   tracers[..., 9:], residual, before + entry_delta)
            return dtheta, dtr, precip

        record.scheme_name = micro.scheme_name
        return record

    monkeypatch.setattr(builder, "build", build)
    monkeypatch.setattr(driver, "make_les_microphysics_fn", make_micro)
    flags = ["--save-state"] if driver_name == "run_dycoms_les" else []
    if not flags:
        moist_profiles = builder.moist_profiles

        def capture_final(state, *args, **kwargs):
            final_states.append(state)
            return moist_profiles(state, *args, **kwargs)

        monkeypatch.setattr(builder, "moist_profiles", capture_final)
    option_flags = ["--icon-2mom-lprogmelt"] if lwf else []
    monkeypatch.setattr(sys, "argv", [driver_name, "--nx", "4", "--ny", "4",
        "--nz", "24", "--dt", "0.1", "--hours", str(0.2 / 3600),
        "--record-frames", "0", "--microphysics", scheme, "--seifert-beheng-variant",
        variant, "--output", str(tmp_path), *flags, *option_flags])
    assert driver.main() == 0
    jax.effects_barrier()
    assert len(grids) == 1
    assert len(transported) == (2 if slots > 9 else 0)
    for values, residual, entry_water in transported:
        assert np.isfinite(values).all() and (values >= 0).all()
        assert (np.abs(residual) <= 1e-12 * entry_water).all()
    if flags:
        with np.load(tmp_path / "final_state.npz") as saved:
            assert all(np.isfinite(saved[key]).all() for key in ("u", "v", "w", "theta"))
            state = saved["tracers"]
        assert state.shape[-1] == (slots if slots > 9 else 3)
    else:
        final = final_states[-1]
        assert all(np.isfinite(x).all() for x in (final.u, final.v, final.w, final.theta))
        state = final.tracers
        assert state.shape[-1] == slots
    assert np.isfinite(state).all() and (state >= 0).all()
    if lwf:
        for liquid, parent in ((14, 5), (15, 11)):
            assert np.any(state[..., liquid] > 0)
            assert np.all(state[..., liquid] <= state[..., parent])



@pytest.mark.parametrize("scheme,variant", [
    ("seifert_beheng", "icon_2mom"),
    ("icon_cloudice2mom", "gsam_m2005"),
])
def test_bomex_rejects_free_clip_for_option_tracers(scheme, variant, monkeypatch):
    from scripts.run import run_bomex_les

    def unexpected_grid(*args, **kwargs):
        pytest.fail("BOMEX built a grid before rejecting free clipping")

    monkeypatch.setattr(run_bomex_les, "build", unexpected_grid)
    monkeypatch.setattr(sys, "argv", ["run_bomex_les", "--microphysics", scheme,
        "--seifert-beheng-variant", variant, "--positive-mode", "clip"])
    with pytest.raises(ValueError, match="option tracers require --positive-mode conserving"):
        run_bomex_les.main()
