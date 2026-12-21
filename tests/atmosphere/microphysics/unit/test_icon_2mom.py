"""ICON 2-moment Seifert-Beheng port (whole two_moment_mcrph call) vs the compiled ICON oracle
(gfortran -O0).

Fixtures: ``.physics-validator/icon_oracle/sb2m/banked/fixtures`` (inputs before / outputs
after the oracle calls; see ``banked/MANIFEST.txt``).  Bitwise needs glibc ``exp`` / ``log``
/ ``pow`` / ``tanh`` and no FMA contraction, so that comparison runs in a subprocess with
``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'``.
"""
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.physics.microphysics import _icon_2mom as m
from legoesm.atmosphere.physics.microphysics import seifert_beheng as sb
from legoesm.atmosphere.physics.microphysics.config import (
    MicrophysicsConfig,
    SeifertBehengConfig,
)
from legoesm.atmosphere.physics.microphysics.integration import get_microphysics_fn
from legoesm.atmosphere.physics.microphysics.output import HydrometeorState
from legoesm.core.conservation import is_borrow_eligible_tracer
from legoesm.core.tracers import N_INACT_INFO, needs_n_inact, option_tracers

ROOT = Path(__file__).resolve().parents[4]
PV = ROOT / ".physics-validator" / "icon_oracle" / "sb2m"
FIX = PV / "banked" / "fixtures"


SPECIES_Q = ("qv", "qc", "qr", "qi", "qs", "qg", "qh")
SED = (("rain", "prec_r", "qr"), ("ice", "prec_i", "qi"), ("snow", "prec_s", "qs"),
       ("graupel", "prec_g", "qg"), ("hail", "prec_h", "qh"))


def test_icon_2mom_oracle_bitwise():
    env = dict(os.environ, XLA_FLAGS="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp",
               JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu")
    r = subprocess.run([sys.executable, str(PV / "port" / "compare_port.py"), str(FIX), "--libm"],
                       env=env, capture_output=True, text=True, timeout=3000)
    assert r.returncode == 0 and "ALL BITWISE" in r.stdout, r.stdout[-4000:] + r.stderr[-2000:]


def _fixture_state(fix="mcrph_dt30", **over):
    jax.config.update("jax_enable_x64", True)     # the port is float64-only
    z = np.load(FIX / f"{fix}.npz")
    s = {k[3:]: z[k] for k in z.files if k.startswith("in_")}
    s.update(over)
    return s


def test_dtype_and_timestep_shape_raise():
    s = _fixture_state()
    for bad_dt in (np.array([30.0, 60.0]), np.float32(30.0), True):
        with pytest.raises(ValueError, match="float64 scalar"):
            m.icon_2mom(s, m.icon_2mom_constants(), bad_dt)
    s["tk"] = s["tk"].astype(np.float32)
    with pytest.raises(ValueError, match="must be float64"):
        m.icon_2mom(s, m.icon_2mom_constants(), 30.0)


@pytest.mark.parametrize("field", ["limiter_rel_width", "positive_part_rel_width", "comparison_rel_width"])
def test_relative_width_above_one_raises(field):
    widths = dict(m.icon_2mom_widths(), **{field: np.nextafter(1.0, np.inf)})
    with pytest.raises(ValueError, match=field):
        m.icon_2mom(_fixture_state(), m.icon_2mom_constants(), 30.0, widths=widths)


@pytest.mark.parametrize("key", ["nccn", "ninpot", "qgl", "qhl"])
def test_unported_icon_fields_raise(key):
    with pytest.raises(ValueError, match="not ported"):
        m.icon_2mom(_fixture_state(**{key: np.zeros((1, 1))}), m.icon_2mom_constants(), 30.0)


@pytest.mark.parametrize("key", ["qnh", "ninact", "w"])
def test_missing_state_key_raises(key):
    """Every ICON argument is required (vote V79)."""
    s = _fixture_state()
    del s[key]
    with pytest.raises(ValueError, match=f"missing state keys \\['{key}'\\]"):
        m.icon_2mom(s, m.icon_2mom_constants(), 30.0)


def test_qrsflux_passthrough_without_lhn():
    """ldass_lhn = .FALSE. (ICON default) leaves the INOUT qrsflux untouched (vote V73); the LHN
    arm itself is checked bitwise against mcrph_ice_lhn_dt*.npz by the oracle comparison."""
    s = _fixture_state("mcrph_ice_dt30")
    s["qrsflux"] = np.linspace(-1.0, 1.0, s["tk"].size).reshape(s["tk"].shape)
    o = m.icon_2mom(s, m.icon_2mom_constants(), 30.0)
    assert np.array_equal(np.asarray(o["qrsflux"]), s["qrsflux"])
    assert np.any(np.asarray(m.icon_2mom(s, m.icon_2mom_constants(), 30.0, ldass_lhn=True)["qrsflux"])
                  != s["qrsflux"])


def test_seifert_beheng_icon_entry_clip_sink_bound():
    """V121, one call per species at x = w/3. Level 0 only sees the clips."""
    widths = m.icon_2mom_widths()
    width = widths["presence_width"]
    state = _fixture_state("mcrph_ice_dt30")
    state["rho"][:, 0] = 1.0
    for _, _, key in SED:
        state[key][:, 0] = width / 3
    out = m.icon_2mom(state, m.icon_2mom_constants(), 30.0, widths=widths)
    for _, _, key in SED:
        removed = state[key][:, 0] - np.asarray(out[key])[:, 0]
        assert np.all(removed <= 4 * width / 27), (key, removed)
        np.testing.assert_array_equal(removed, 1.4814814814814817e-10, err_msg=key)


def _sb_inputs(dtype=jnp.float64):
    state = {key: jnp.asarray(value, dtype=dtype)
             for key, value in _fixture_state("mcrph_ice_dt30").items()}
    hydro = HydrometeorState(
        q_c=state["qc"], q_r=state["qr"], q_i=state["qi"], q_s=state["qs"],
        q_g=state["qg"], q_h=state["qh"],
        N_c=state["qnc"] * state["rho"], N_r=state["qnr"] * state["rho"],
        N_i=state["qni"], N_s=state["qns"], N_g=state["qng"], N_h=state["qnh"],
    )
    args = (state["tk"], state["qv"], hydro, state["pres"], None, state["rho"],
            state["dz"], 30.0)
    kwargs = dict(w_half=state["w"], z_half=state["hhl"], n_inact=state["ninact"])
    return args, kwargs


def test_seifert_beheng_public_dispatch(monkeypatch):
    args, kwargs = _sb_inputs()
    gsam_result, icon_result = object(), object()
    monkeypatch.setattr(sb, "apply_sedimentation_poison", lambda *args: gsam_result)
    monkeypatch.setattr(sb, "_icon_2mom_call", lambda *args, **kwargs: icon_result)
    base = MicrophysicsConfig(scheme="seifert_beheng")
    name, fn, cfg = get_microphysics_fn(base)
    assert name == "seifert_beheng" and cfg.variant == "gsam_m2005"
    assert fn(*args, cfg) is gsam_result
    for variant in ("icon_2mom", "unknown"):
        config = base._replace(seifert_beheng=SeifertBehengConfig(variant=variant))
        if variant == "icon_2mom":
            _, fn, cfg = get_microphysics_fn(config)
            assert fn(*args, cfg, **kwargs) is icon_result
        else:
            with pytest.raises(ValueError, match="Unknown Seifert-Beheng variant"):
                get_microphysics_fn(config)
            with pytest.raises(ValueError, match="Unknown Seifert-Beheng variant"):
                sb.seifert_beheng_microphysics(*args, config.seifert_beheng, **kwargs)


def test_seifert_beheng_icon_unit_bridge(monkeypatch):
    args, kwargs = _sb_inputs(jnp.float32)
    T, q_v, hydro, p_full, _, rho, dz, dt = args
    rho64 = np.asarray(rho, dtype=np.float64)
    expected = dict(
        tk=T, qv=q_v, qc=hydro.q_c, qr=hydro.q_r, qi=hydro.q_i, qs=hydro.q_s,
        qg=hydro.q_g, qh=hydro.q_h, qnc=np.asarray(hydro.N_c) / rho64,
        qnr=np.asarray(hydro.N_r) / rho64, qni=hydro.N_i, qns=hydro.N_s,
        qng=hydro.N_g, qnh=hydro.N_h, ninact=kwargs["n_inact"],
        rho=rho, pres=p_full, dz=dz, w=kwargs["w_half"], hhl=kwargs["z_half"],
    )
    width_config = m.Icon2momConfig(**m.ICON_2MOM_HARD_LIMIT)
    increments = {key: i for i, key in enumerate(expected, start=1)}

    def kernel(state, constants, kernel_dt, *, widths, **options):
        assert options == dict(auto_typ=3, nuc_c_typ=7, nuc_typ=6, i2mom_solver=1,
                               lturb_enhc=False, tke=None, turb_len=300.0,
                               lprogmelt=False, luse_mu_Dm_rain=False)
        assert kernel_dt.dtype == jnp.float64 and kernel_dt == dt
        assert widths == m.ICON_2MOM_HARD_LIMIT
        assert state.keys() == expected.keys()
        for key, value in expected.items():
            assert state[key].dtype == jnp.float64, key
            np.testing.assert_array_equal(state[key], value, err_msg=key)
        out = {key: value + increments[key] * kernel_dt for key, value in state.items()}
        for i, (species, flux, _) in enumerate(SED, start=1):
            out[f"{species}_flux_now"] = jnp.full(T.shape[0], i, dtype=jnp.float64)
            out[flux] = 2 * out[f"{species}_flux_now"]
        return out

    monkeypatch.setattr(sb, "icon_2mom", kernel)
    cfg = SeifertBehengConfig(variant="icon_2mom", icon_2mom=width_config)
    out = sb.seifert_beheng_microphysics(*args, cfg, **kwargs)
    for field, key in (
        ("dT_dt", "tk"), ("dq_v_dt", "qv"), ("dq_c_dt", "qc"),
        ("dq_r_dt", "qr"), ("dq_i_dt", "qi"), ("dq_s_dt", "qs"),
        ("dq_g_dt", "qg"), ("dq_h_dt", "qh"), ("dN_c_dt", "qnc"),
        ("dN_r_dt", "qnr"), ("dN_i_dt", "qni"), ("dN_s_dt", "qns"),
        ("dN_g_dt", "qng"), ("dN_h_dt", "qnh"), ("dn_inact_dt", "ninact"),
    ):
        initial = np.asarray(expected[key], dtype=np.float64)
        final = initial + increments[key] * dt
        rate = (final - initial) / dt
        if key in ("qnc", "qnr"):
            rate = rate * rho64
        np.testing.assert_array_equal(getattr(out, field), rate.astype(np.float32),
                                      err_msg=field)
    assert all(value.dtype == T.dtype for value in jax.tree.leaves(out))
    np.testing.assert_array_equal(out.precipitation, 0.5 * 3 * sum(range(1, 6)))
    np.testing.assert_array_equal(out.precip_frozen, 0.5 * 3 * sum(range(2, 6)))
    for i, (_, flux, _) in enumerate(SED, start=1):
        np.testing.assert_array_equal(getattr(out, flux), 2 * i, err_msg=flux)


def test_seifert_beheng_rem_a_config_dispatch(monkeypatch):
    args, kwargs = _sb_inputs()
    tke = jnp.full_like(kwargs["w_half"], 0.25)
    hydro = args[2]
    args = (*args[:2], hydro._replace(qgl=hydro.q_g * 0.25, qhl=hydro.q_h * 0.5), *args[3:])
    icon = SeifertBehengConfig(variant="icon_2mom", icon_2mom_auto_typ=0, icon_2mom_nuc_c_typ=2,
                              icon_2mom_nuc_typ=4, icon_2mom_i2mom_solver=0,
                              icon_2mom_lturb_enhc=True, icon_2mom_turb_len=250.,
                              icon_2mom_lprogmelt=True, icon_2mom_luse_mu_Dm_rain=True)

    def kernel(state, constants, dt, **options):
        assert options.pop("tke") is tke
        assert options == dict(widths=m.icon_2mom_widths(), auto_typ=0, nuc_c_typ=2, nuc_typ=4,
                               i2mom_solver=0, lturb_enhc=True, turb_len=250.,
                               lprogmelt=True, luse_mu_Dm_rain=True)
        np.testing.assert_array_equal(state["qgl"], hydro.q_g * 0.25)
        np.testing.assert_array_equal(state["qhl"], hydro.q_h * 0.5)
        return state | {key: jnp.zeros_like(state["tk"][:, 0])
                        for species, flux, _ in SED for key in (flux, f"{species}_flux_now")}

    monkeypatch.setattr(sb, "icon_2mom", kernel)
    _, fn, cfg = get_microphysics_fn(MicrophysicsConfig(scheme="seifert_beheng", seifert_beheng=icon))
    with pytest.raises(ValueError, match="requires explicit half-level tke"):
        fn(*args, cfg, **kwargs)
    fn(*args, cfg, **kwargs, tke=tke)


@pytest.mark.parametrize("ccn_type", [6, 7, 8, 9])
def test_seifert_beheng_segal_khain_cloud_types(ccn_type, monkeypatch):
    args, kwargs = _sb_inputs()
    setup = m._setup_ext.set_ccn_cloud_type
    selected = []

    def record(**options):
        selected.append(options["ccn_type"])
        return setup(**options)

    monkeypatch.setattr(m._setup_ext, "set_ccn_cloud_type", record)
    config = SeifertBehengConfig(variant="icon_2mom", icon_2mom_nuc_c_typ=ccn_type)
    out = sb.seifert_beheng_microphysics(*args, config, **kwargs)
    assert selected == [ccn_type]
    assert np.all(np.isfinite(out.dN_c_dt))


@pytest.mark.parametrize("field", ("icon_2mom_auto_typ", "icon_2mom_nuc_c_typ",
                                  "icon_2mom_nuc_typ", "icon_2mom_i2mom_solver",
                                  "icon_2mom_lprogmelt", "icon_2mom_luse_mu_Dm_rain"))
def test_seifert_beheng_rejects_unknown_rem_a_selectors(field):
    args, kwargs = _sb_inputs()
    config = SeifertBehengConfig(variant="icon_2mom")._replace(**{field: -1})
    with pytest.raises(ValueError, match=field.removeprefix("icon_2mom_")):
        sb.seifert_beheng_microphysics(*args, config, **kwargs)


@pytest.mark.parametrize("solver", [0, 1])
def test_seifert_beheng_lwf_surface_phase_export(solver):
    """RV31 counts the whole graupel and hail flux as frozen precipitation."""
    args, kwargs = _sb_inputs()
    T, qv, hydro, p_full, p_half, rho, dz, dt = args
    hydro = hydro._replace(qgl=0.25 * hydro.q_g, qhl=0.5 * hydro.q_h)
    cfg = SeifertBehengConfig(variant="icon_2mom", icon_2mom_i2mom_solver=solver,
                             icon_2mom_lprogmelt=True)
    out = sb.seifert_beheng_microphysics(T, qv, hydro, p_full, p_half, rho, dz, dt, cfg, **kwargs)
    water_rate = sum(getattr(out, f"d{key}_dt")
                     for key in ("q_v", "q_c", "q_r", "q_i", "q_s", "q_g", "q_h"))
    residual = jnp.sum(water_rate * rho * dz, axis=-1) + out.precipitation
    assert np.max(np.abs(residual)) < 1e-12
    assert np.any(np.asarray(out.prec_g + out.prec_h) > 0.0)
    assert np.all(np.asarray(out.precip_frozen) >= 0.0)
    frozen = out.prec_i + out.prec_s + out.prec_g + out.prec_h
    np.testing.assert_array_equal(out.precip_frozen, frozen)
    np.testing.assert_array_equal(out.precipitation, out.prec_r + frozen)
    np.testing.assert_allclose(
        out.precipitation - out.precip_frozen, out.prec_r, rtol=1e-12, atol=1e-15)


def test_seifert_beheng_icon_old_checkpoint():
    args, kwargs = _sb_inputs()
    *columns, dt = args
    columns, kwargs = jax.tree.map(lambda x: x[6:9], (columns, kwargs))
    T, q_v, hydro, p_full, p_half, rho, dz = columns
    # Each column has snow, graupel, and hail together below the top level.
    mixed_ice = (hydro.q_s[:, 1:] > 0) & (hydro.q_g[:, 1:] > 0) & (hydro.q_h[:, 1:] > 0)
    assert np.any(mixed_ice, axis=1).all()
    zero = jnp.zeros_like(hydro.q_s)
    hydro = hydro._replace(N_s=zero, N_g=zero, N_h=zero)
    kwargs["n_inact"] = zero
    out = sb.seifert_beheng_microphysics(
        T, q_v, hydro, p_full, p_half, rho, dz, dt,
        SeifertBehengConfig(variant="icon_2mom"), **kwargs,
    )

    state = {key: value for key, value in hydro._asdict().items() if value is not None}
    state.update(q_v=q_v, n_inact=kwargs["n_inact"])
    tendencies = tuple(f"d{field}_dt" for field in state)
    fluxes = ("precipitation", "precip_frozen", *(flux for _, flux, _ in SED))
    for field in ("dT_dt", *tendencies, *fluxes):
        assert np.isfinite(getattr(out, field)).all(), f"non-finite {field}"
    for field, initial in state.items():
        final = initial + dt * getattr(out, f"d{field}_dt")
        assert np.all(final >= 0), f"negative {field} after one step"


def test_seifert_beheng_icon_requires_x64():
    args, kwargs = _sb_inputs(jnp.float32)
    with jax.enable_x64(False), pytest.raises(ValueError, match="requires JAX x64"):
        sb.seifert_beheng_microphysics(*args, SeifertBehengConfig(variant="icon_2mom"), **kwargs)


@pytest.mark.parametrize("missing", ("w_half", "z_half", "n_inact", "N_s", "N_g", "q_h", "N_h",
                                     "qgl", "qhl"))
def test_seifert_beheng_icon_requires_inputs(missing):
    args, kwargs = _sb_inputs()
    lwf = missing in ("qgl", "qhl")
    if lwf:
        hydro = args[2]
        args = (*args[:2], hydro._replace(qgl=jnp.zeros_like(hydro.q_g),
                                         qhl=jnp.zeros_like(hydro.q_h)), *args[3:])
    if missing in kwargs:
        del kwargs[missing]
    else:
        args = (*args[:2], args[2]._replace(**{missing: None}), *args[3:])
    with pytest.raises(ValueError, match=f"requires {missing}"):
        sb.seifert_beheng_microphysics(
            *args, SeifertBehengConfig(variant="icon_2mom", icon_2mom_lprogmelt=lwf), **kwargs)


def test_seifert_beheng_variant_rejects_fields_without_counterpart():
    args, kwargs = _sb_inputs()
    for field, value in (
        ("icon_2mom", m.Icon2momConfig(**m.ICON_2MOM_HARD_LIMIT)),
        ("icon_2mom_lprogmelt", True), ("icon_2mom_luse_mu_Dm_rain", True),
    ):
        with pytest.raises(ValueError, match=f"no counterpart.*{field}"):
            sb.seifert_beheng_microphysics(*args, SeifertBehengConfig(**{field: value}))
    icon = SeifertBehengConfig(variant="icon_2mom", Nc_0=2 * SeifertBehengConfig().Nc_0)
    with pytest.raises(ValueError, match="no counterpart.*Nc_0"):
        sb.seifert_beheng_microphysics(*args, icon, **kwargs)


@pytest.mark.parametrize("scheme, variant, expected", (
    ("seifert_beheng", "gsam_m2005", ()),
    ("seifert_beheng", "icon_2mom",
     (("N_s", "1/kg"), ("N_g", "1/kg"), ("q_h", "kg/kg"),
      ("N_h", "1/kg"), ("n_inact", "1/kg"))),
    ("icon_cloudice2mom", "gsam_m2005", (("n_inact", "1/kg"),)),
    ("morrison", "icon_2mom", ()),
))
@pytest.mark.parametrize("lwf", [False, True])
def test_seifert_beheng_option_tracers(scheme, variant, expected, lwf):
    cfg = MicrophysicsConfig(scheme=scheme, seifert_beheng=SeifertBehengConfig(
        variant=variant, icon_2mom_lprogmelt=lwf))
    if lwf and scheme == "seifert_beheng" and variant == "icon_2mom":
        expected += (("qgl", "kg/kg"), ("qhl", "kg/kg"))
    tracers = option_tracers(cfg)
    mu = cfg.seifert_beheng._replace(icon_2mom_luse_mu_Dm_rain=True)
    assert option_tracers(cfg._replace(seifert_beheng=mu)) == tracers
    assert tuple((t.name, t.units) for t in tracers) == expected
    assert needs_n_inact(cfg) == bool(expected)
    if expected:
        assert any(t is N_INACT_INFO for t in tracers)
        assert all(t.positive_definite and t.transported for t in tracers)
        assert all(is_borrow_eligible_tracer(t.name) for t in tracers)


@pytest.mark.parametrize("hard", [True, False])
@pytest.mark.parametrize("fix", ["mcrph_dt30", "mcrph_dt60", "mcrph_ice_dt30", "mcrph_ice_dt60"])
def test_column_water_closure(fix, hard):
    """dW = -0.5 dt sum_species (F_now + F_new) per column (ICON's time-centred outflow), x64, W
    (vapour, cloud and all five precipitating species) taken after the entry clipping of negative
    q_r / q_i / q_s / q_g / q_h (at the default the smooth entry clip, vote V87).  Tolerance 1e-12
    of the column water at the hard limit and the smooth default: votes V10 / V78 / V92.  Dropping
    the hail F_now term must break it on the ice fixtures (V93)."""
    jax.config.update("jax_enable_x64", True)
    z = np.load(FIX / f"{fix}.npz")
    dt = float(z["dt"])
    widths = m.ICON_2MOM_HARD_LIMIT if hard else m.icon_2mom_widths()
    o = m.icon_2mom({k[3:]: z[k] for k in z.files if k.startswith("in_")},
                    m.icon_2mom_constants(), dt, widths=widths)
    mass = z["in_rho"] * z["in_dz"]
    sw = m.Switches(widths)
    clip = lambda k, a: a if k in ("qv", "qc") else np.asarray(m._entry_clip(sw, a))   # noqa: E731
    w0 = sum(mass * clip(k, z[f"in_{k}"]) for k in SPECIES_Q).sum(1)       # after entry clipping
    w1 = sum(mass * np.asarray(o[k]) for k in SPECIES_Q).sum(1)
    fnow = sum(np.asarray(o[f"{sp}_flux_now"]) for sp, _, _ in SED)
    fnew = sum(np.asarray(o[p]) for _, p, _ in SED)
    res = w1 - w0 + 0.5 * dt * (fnow + fnew)
    assert fnew.max() > 0.0 and np.any(fnow != fnew) and np.any(w1 < w0)   # non-vacuous
    if "ice" in fix:                          # every species sediments out of some column
        assert all(np.asarray(o[p]).max() > 0.0 for _, p, _ in SED)
    assert np.all(np.abs(res) <= 1e-12 * w0), np.abs(res / w0).max()
    if "ice" in fix:
        no_hail = res - 0.5 * dt * np.asarray(o["hail_flux_now"])
        assert np.any(np.abs(no_hail) > 1e-12 * w0)       # the check sees a missing species
        return
    if not hard:
        return
    assert np.any(z["in_qr"] < 0.0)           # the entry clip is exercised (fixture column 12)
    # against the raw state the entry clip (ICON behaviour) adds exactly the clipped negative rain
    added = (mass * np.maximum(-z["in_qr"], 0.0)).sum(1)
    w0_raw = sum(mass * z[f"in_{k}"] for k in SPECIES_Q).sum(1)
    assert added.max() > 0.0
    assert np.all(np.abs(w1 - w0_raw + 0.5 * dt * (fnow + fnew) - added) <= 1e-12 * w0)


def test_phillips_incf_is_icon_verbatim():
    """The vendored Phillips (2010) tables are ICON's phillips_nucleation_2010.incf byte for
    byte (release-2026.10, vote V25); the oracle comparison covers the parsed values."""
    import hashlib

    from legoesm.atmosphere.physics.microphysics import _icon_2mom_tables as t2

    assert hashlib.sha256(t2.PHILLIPS_INCF.read_bytes()).hexdigest() == t2.PHILLIPS_INCF_SHA256
    assert t2.PHILLIPS_INCF_SHA256 == "c382a54704cc3b768c7657bf5efc5baaf00eb1e7084c1f530bcf369e55c6f5be"


def test_dmin_wetgrowth_nc_is_icon_verbatim():
    """The vendored graupel wet-growth D_min table is ICON's release
    dmin_wetgrowth_graupelhail_cosmo5.nc byte for byte (votes V42-V45); the oracle comparison
    (group s2_dmin) covers the resampled ltabdminwgg."""
    import hashlib

    from legoesm.atmosphere.physics.microphysics import _icon_2mom_tables as t2

    assert hashlib.sha256(t2.DMIN_NC.read_bytes()).hexdigest() == t2.DMIN_NC_SHA256
    assert t2.DMIN_NC_SHA256 == "94aaa4bdf9af8588badc881f9078b53cd61416a22861ff8a31dd0f52ec2afc32"
    assert t2.DMIN_WG_GRAUPEL["ltable"].shape == (8, 61, 48, 48)
