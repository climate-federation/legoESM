"""Direct tests for Kessler coupling and snapshot validation in the RCE sweep."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from legoesm.atmosphere.physics._shared import compute_layer_dz, compute_rho
from legoesm.atmosphere.physics.microphysics import kessler
from legoesm.atmosphere.physics.microphysics.config import KesslerConfig
from legoesm.atmosphere.physics.microphysics.output import HydrometeorState

from legoesm import constants
from scripts.plot import plot_rce_3d_snapshots as plot_3d
from scripts.plot import plot_rce_convection_snapshots as plot_profiles
from scripts.run.run_rce_convection_sweep import apply_kessler
from tests.atmosphere.nonhydrostatic.integration._bench_smoke_helpers import REPO_ROOT

_FIXTURE = REPO_ROOT / "tests/atmosphere/oracle_fixtures/kessler.npz"


def test_apply_kessler_matches_leaf_and_carries_rain():
    assert jax.config.x64_enabled
    with np.load(_FIXTURE) as data:
        T, qv, qc, qr, ph = (
            jnp.asarray(data[f"col_{key}"], dtype=jnp.float64)
            for key in ("T", "q_v", "q_c", "q_r", "p_half")
        )
    # Use the sweep's midpoint pressure grid, where rho * dz = dp/g.
    pf = 0.5 * (ph[:, :-1] + ph[:, 1:])
    mass = jnp.diff(ph, axis=-1) / constants.g
    dt = 600.0
    for _ in range(2):
        rho = compute_rho(T, pf, qv)
        dz = compute_layer_dz(T, ph, qv)
        zero = jnp.zeros_like(T)
        hyd = HydrometeorState(q_c=qc, q_r=qr, q_i=zero, q_s=zero, q_g=zero,
                               N_c=zero, N_r=zero, N_i=zero)
        leaf = kessler.kessler_microphysics(T, qv, hyd, pf, ph, rho, dz, dt, KesslerConfig())
        T1, qv1, qc1, qr1, precip = apply_kessler(T, qv, qc, qr, pf, ph, dt)

        assert jnp.any(qr1 > 0), "Kessler must retain rain for the next step"
        assert jnp.any(precip > 0)
        np.testing.assert_array_equal(qr1, qr + dt * leaf.dq_r_dt)
        np.testing.assert_array_equal(qc1, qc + dt * leaf.dq_c_dt)
        np.testing.assert_array_equal(qv1, qv + dt * leaf.dq_v_dt)
        np.testing.assert_array_equal(T1, T + dt * leaf.dT_dt)
        np.testing.assert_array_equal(precip, leaf.precipitation)

        water_before = jnp.sum(mass * (qv + qc + qr), axis=-1)
        water_after = jnp.sum(mass * (qv1 + qc1 + qr1), axis=-1) + dt * precip
        energy_before = jnp.sum(mass * (constants.c_pd * T + constants.L_v * qv), axis=-1)
        energy_after = jnp.sum(mass * (constants.c_pd * T1 + constants.L_v * qv1), axis=-1)
        np.testing.assert_allclose(water_after, water_before, rtol=1e-12, atol=0)
        np.testing.assert_allclose(energy_after, energy_before, rtol=1e-12, atol=0)
        T, qv, qc, qr = T1, qv1, qc1, qr1


@pytest.mark.parametrize(("dtype", "bits"), [(jnp.float32, np.uint32), (jnp.float64, np.uint64)])
def test_moved_saturation_is_bitwise_identical(dtype, bits):
    with np.load(_FIXTURE) as data:
        T, p = (jnp.asarray(data[f"col_{key}"], dtype=dtype) for key in ("T", "p_full"))

    # The original inline KW78 expression from kessler_step_states.
    pk = (p / constants.p_ref) ** (constants.R_d / constants.c_pd)
    xk = constants.c_pd / constants.R_d
    pref_hpa = constants.p_ref / kessler._PA_PER_HPA
    pc = kessler._QVS_P_HPA / ((pk ** xk) * pref_hpa)
    expected = pc * jnp.exp(
        kessler._QVS_A * (T - kessler._QVS_T0_K) / (T - kessler._QVS_T1_K)
    )
    for actual in (
        kessler.kessler_saturation_mixing_ratio(T, p),
        kessler.kessler_saturation_mixing_ratio(np.asarray(T), np.asarray(p)),
        kessler.kessler_saturation_mixing_ratio(T, p, pressure_factor=pc),
    ):
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(
            np.asarray(actual).view(bits), np.asarray(expected).view(bits)
        )


@pytest.mark.parametrize(("load", "prefix", "extra"), [
    (plot_profiles._load_snapshots, "snapshot", {}),
    (plot_3d._load_all, "snapshot3d", {"snap3d_days": 1.0}),
])
@pytest.mark.parametrize("stamp", [{}, {"microphysics": "legacy"}], ids=["missing", "mismatch"])
def test_plotters_reject_incompatible_microphysics(tmp_path, capsys, load, prefix, extra, stamp):
    cfg = dict(days=1.0, N=6, nlev=10, dt=600.0, sst=300.0, T_init=295.0,
               RH_init=0.8, run_id="sweep", **extra)
    # The first candidate is invalid and must never become the reference.
    np.savez(tmp_path / f"{prefix}_sbm.npz", **cfg, **stamp)
    np.savez(tmp_path / f"{prefix}_zhang_mcfarlane.npz", **cfg,
             microphysics=kessler.KESSLER_SCHEME_ID)

    assert set(load(tmp_path, strict=False)) == {"zhang_mcfarlane"}
    assert "microphysics" in capsys.readouterr().err
    with pytest.raises(SystemExit) as exc:
        load(tmp_path, strict=True)
    assert exc.value.code == 2


def test_3d_rh_gate_uses_kessler_and_remains_fatal(tmp_path, monkeypatch, capsys):
    from legoesm.thermo import saturation_mixing_ratio

    with np.load(_FIXTURE) as data:
        T = data["col_T"][None, :1, :]
        p = data["col_p_full"][None, :1, :]
        ps = data["col_p_half"][0, -1]
    sigma = p[0, 0] / ps
    p = ps * sigma
    qsat = np.asarray(kessler.kessler_saturation_mixing_ratio(T, p))
    limit = 1.0 + plot_3d._RH_TOL
    # Find a value between the two curves' gate thresholds in a cell.
    legacy_qsat = np.asarray(saturation_mixing_ratio(T, p))
    below_kessler = legacy_qsat < qsat
    assert np.any(below_kessler)
    qv = np.where(below_kessler, limit * (qsat + legacy_qsat) / 2, qsat)
    cfg = dict(days=1.0, N=6, nlev=T.shape[-1], dt=600.0, sst=300.0, T_init=295.0,
               RH_init=0.8, run_id="sweep", snap3d_days=1.0,
               microphysics=kessler.KESSLER_SCHEME_ID, snap_day=[1.0], sigma_full=sigma,
               T=T[None, ...], p_s=np.full((1, 1, 1), ps), precip=np.zeros((1, 1, 1)))
    path = tmp_path / "snapshot3d_sbm.npz"
    monkeypatch.setattr("sys.argv", [plot_3d.__file__, str(tmp_path)])
    for name in ("_plot_latlon", "_plot_vertlat", "_plot_vertlon"):
        monkeypatch.setattr(plot_3d, name, lambda *args: None)

    np.savez(path, **cfg, q_v=qv[None, ...])
    plot_3d.main()
    np.savez(path, **cfg, q_v=(limit * limit * qsat)[None, ...])
    with pytest.raises(SystemExit) as exc:
        plot_3d.main()
    assert exc.value.code == 1
    assert "RH >" in capsys.readouterr().out
